#!/usr/bin/env python3
"""Evaluate PaRoutes by forcing the hidden gold child after each ranked hit.

Each prediction is matched against the complete canonical precursor multiset.
The next reference node is expanded only after a hit; the route stops at its
first miss.  Route Top-k therefore requires every reference step to rank <= k.
This protocol is intentionally separate from open-stock route discovery.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
import time
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Iterable, Mapping, Sequence

import torch
import yaml
from rdkit import Chem, RDLogger

from retro_planner.agent_tools.enhancements import SearchEnhancementController
from retro_planner.agent_tools.hybrid_expansion import HybridExpansionTool
from retro_planner.common.prepare_utils import (
    handle_one_step_config,
    handle_one_step_path,
    prepare_single_step,
)

PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_DATA_ROOT = Path(
    "/root/1/enzretro/enzretro-master/my_data/PaRoutes_multistep_test"
)
DEFAULT_OUTPUT = PROJECT_ROOT / "results" / "paroutes_teacher_forced"
DEFAULT_DATABASE = PROJECT_ROOT / "retro_planner/data/enzyme_retro.db"
MODEL_NAME = "graphfp_models.USPTO-full_remapped"
TOP_K_VALUES = (1, 3, 5, 10)
CONDITIONS = ("db", "db_memory", "db_repair", "db_memory_repair")
PROTOCOL = "paroutes-chemenzy-reference-path-prefix-topk-v1"


def canonicalize_without_atom_maps(value: str | None) -> str:
    molecule = Chem.MolFromSmiles(str(value or ""))
    if molecule is None:
        raise ValueError(f"Invalid SMILES: {value!r}")
    for atom in molecule.GetAtoms():
        atom.SetAtomMapNum(0)
    return Chem.MolToSmiles(molecule, canonical=True, isomericSmiles=True)


def precursor_key(values: Sequence[str]) -> str:
    """Return an order-independent canonical precursor multiset key."""
    components: list[str] = []
    for value in values:
        canonical = canonicalize_without_atom_maps(value)
        components.extend(item for item in canonical.split(".") if item)
    if not components:
        raise ValueError("A precursor set cannot be empty")
    return ".".join(sorted(components))


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            value = json.loads(line)
            if not isinstance(value, dict):
                raise ValueError(f"{path}:{line_number}: expected an object")
            rows.append(value)
    return rows


def append_jsonl(path: Path, value: Mapping[str, Any]) -> None:
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(value, ensure_ascii=False, allow_nan=False) + "\n")
        handle.flush()


def write_json(path: Path, value: Any) -> None:
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True, default=str)
        + "\n",
        encoding="utf-8",
    )


def load_completed(path: Path) -> dict[str, dict[str, Any]]:
    if not path.exists():
        return {}
    return {str(row["benchmark_id"]): row for row in read_jsonl(path)}


class ReferencePathTool:
    """Rank the same hybrid reaction-AND candidates used by the planner."""

    def __init__(
        self,
        model: Any,
        *,
        stock: set[str],
        database_path: Path,
        database_top_k: int,
        candidate_beam_width: int,
        memory_enabled: bool,
        memory_path: Path,
        local_repair_enabled: bool,
        repair_max_top_k: int,
        repair_rank_scale: float,
        repair_retry_growth: float,
        repair_min_increment: int,
        repair_max_attempts: int,
    ) -> None:
        generator = HybridExpansionTool(
            model,
            starting_mols=stock,
            database_path=str(database_path),
            database_top_k=database_top_k,
            candidate_beam_width=candidate_beam_width,
        )
        self.controller = SearchEnhancementController(
            generator,
            base_top_k=10,
            memory_enabled=memory_enabled,
            memory_path=str(memory_path),
            local_repair_enabled=local_repair_enabled,
            local_repair_max_top_k=repair_max_top_k,
            local_repair_rank_scale=repair_rank_scale,
            local_repair_retry_growth=repair_retry_growth,
            local_repair_min_increment=repair_min_increment,
            local_repair_max_attempts_per_node=repair_max_attempts,
            local_repair_max_total_repairs=100,
            local_repair_root=True,
        )
        self.local_repair_enabled = bool(local_repair_enabled)
        self.repair_max_attempts = int(repair_max_attempts)
        self.initial_top_k = 10
        self._case_steps: list[dict[str, Any]] = []

    def begin_case(self, target: str) -> int:
        self._case_steps = []
        self.initial_top_k = max(10, int(self.controller.begin(target)))
        return self.initial_top_k

    def predict(self, target: str, top_k: int) -> dict[str, Any]:
        output = self.controller.predict(target, top_k=top_k) or {}
        reactants = list(output.get("reactants") or ())
        scores = list(output.get("scores") or ())
        templates = list(output.get("templates", output.get("template")) or ())
        sources = list(output.get("sources") or ())
        database_ids = list(output.get("database_reaction_ids") or ())
        metadata = list(output.get("candidate_metadata") or ())
        seen: set[str] = set()
        predictions: list[dict[str, Any]] = []
        for index, reactant in enumerate(reactants):
            if index >= len(scores):
                break
            key = precursor_key([str(reactant)])
            if key in seen:
                continue
            seen.add(key)
            predictions.append(
                {
                    "position": len(predictions) + 1,
                    "reactants": str(reactant),
                    "canonical_precursor_key": key,
                    "score": float(scores[index]),
                    "template": templates[index] if index < len(templates) else None,
                    "source": sources[index] if index < len(sources) else "MODEL",
                    "database_reaction_ids": (
                        database_ids[index] if index < len(database_ids) else []
                    ),
                    "metadata": metadata[index] if index < len(metadata) else {},
                }
            )
            if len(predictions) >= int(top_k):
                break
        return {"predictions": predictions}

    def record_hit(self, step: Mapping[str, Any], candidate: Mapping[str, Any]) -> None:
        self._case_steps.append(
            {
                "product": canonicalize_without_atom_maps(str(step["product_smiles"])),
                "precursors": [
                    canonicalize_without_atom_maps(str(value))
                    for value in step["precursor_smiles"]
                ],
                "template": candidate.get("template"),
                "source": candidate.get("source") or "MODEL",
                "database_reaction_ids": list(
                    candidate.get("database_reaction_ids") or ()
                ),
                "score": float(candidate.get("score") or 1.0e-12),
            }
        )

    def _reference_route(self) -> SimpleNamespace:
        """Build the small route interface consumed by memory.finish_search."""
        mols: list[str] = []
        children: list[list[int] | None] = []
        templates: list[Any] = []
        sources: list[str] = []
        database_ids: list[list[str]] = []
        costs: dict[int, float] = {}
        for step in self._case_steps:
            product_index = len(mols)
            mols.append(step["product"])
            children.append([])
            templates.append(step["template"])
            sources.append(step["source"])
            database_ids.append(step["database_reaction_ids"])
            costs[product_index] = -math.log(max(1.0e-12, step["score"]))
            for precursor in step["precursors"]:
                child_index = len(mols)
                mols.append(precursor)
                children.append(None)
                templates.append(None)
                sources.append("REFERENCE_LEAF")
                database_ids.append([])
                children[product_index].append(child_index)
        return SimpleNamespace(
            mols=mols,
            children=children,
            templates=templates,
            sources=sources,
            database_reaction_ids=database_ids,
            costs=costs,
        )

    def finish_case(self, success: bool) -> dict[str, Any]:
        route = self._reference_route() if success else None
        return self.controller.finish(success, (route, 0) if route else None)


def _find_hit(
    predictions: Sequence[Mapping[str, Any]], expected: str
) -> tuple[int | None, Mapping[str, Any] | None]:
    for item in predictions:
        if item["canonical_precursor_key"] == expected:
            return int(item["position"]), item
    return None, None


def unattempted_step(step: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "step_id": step.get("step_id"),
        "traversal_index": step.get("traversal_index"),
        "depth": step.get("depth"),
        "product_smiles": step.get("product_smiles"),
        "reference_precursor_smiles": list(step["precursor_smiles"]),
        "attempted": False,
        "hit_rank": None,
        "top_k_hits": {str(k): False for k in TOP_K_VALUES},
        "status": "not_attempted_after_previous_miss",
    }


def evaluate_reference_case(
    tool: ReferencePathTool, reference: Mapping[str, Any]
) -> dict[str, Any]:
    steps = list(reference.get("steps") or ())
    if not steps:
        raise ValueError("Reference route contains no reaction steps")
    initial_width = tool.begin_case(str(reference["target_smiles"]))
    results: list[dict[str, Any]] = []
    stopped_at: int | None = None
    parent_rank: int | None = None
    parent_width: int | None = None
    total_repair_queries = 0

    for position, step in enumerate(steps, 1):
        if stopped_at is not None:
            results.append(unattempted_step(step))
            continue
        product = canonicalize_without_atom_maps(str(step["product_smiles"]))
        expected = precursor_key([str(value) for value in step["precursor_smiles"]])
        started = time.monotonic()
        current_width = initial_width
        predictions = tool.predict(product, current_width)["predictions"]
        initial_hit_rank, candidate = _find_hit(predictions, expected)
        hit_rank = initial_hit_rank
        selected_width = current_width
        repair_events: list[dict[str, Any]] = []

        if hit_rank is None and tool.local_repair_enabled:
            for attempt in range(tool.repair_max_attempts):
                decision = tool.controller.repair_policy.decide(
                    current_top_k=current_width,
                    parent_rank=parent_rank,
                    parent_top_k=parent_width,
                    repair_attempt=attempt,
                    root=position == 1,
                )
                if decision.next_top_k <= current_width:
                    break
                predictions = tool.predict(
                    product, decision.next_top_k
                )["predictions"]
                hit_rank, candidate = _find_hit(predictions, expected)
                event = {
                    **decision.to_dict(),
                    "step_position": position,
                    "product_smiles": product,
                    "gold_hit_rank": hit_rank,
                    "gold_recovered": hit_rank is not None,
                    "candidate_count": len(predictions),
                }
                tool.controller.record_repair_event(event)
                repair_events.append(event)
                total_repair_queries += 1
                current_width = decision.next_top_k
                selected_width = current_width
                if hit_rank is not None:
                    break

        adaptive_hit = hit_rank is not None
        if adaptive_hit and candidate is not None:
            tool.record_hit(step, candidate)
            parent_rank = hit_rank
            parent_width = selected_width
        else:
            stopped_at = position
        results.append(
            {
                "step_id": step.get("step_id"),
                "traversal_index": step.get("traversal_index"),
                "depth": step.get("depth"),
                "product_smiles": product,
                "reference_precursor_smiles": list(step["precursor_smiles"]),
                "reference_precursor_key": expected,
                "terminal_precursors": list(step.get("terminal_precursors") or ()),
                "attempted": True,
                "initial_hit_rank": initial_hit_rank,
                "hit_rank": hit_rank,
                "adaptive_hit": adaptive_hit,
                "repaired": initial_hit_rank is None and adaptive_hit,
                "repair_attempts": repair_events,
                "selected_width": selected_width,
                "top_k_hits": {
                    str(k): hit_rank is not None and hit_rank <= k
                    for k in TOP_K_VALUES
                },
                "status": (
                    "matched_and_continue"
                    if initial_hit_rank is not None
                    else "repaired_and_continue"
                    if adaptive_hit
                    else "missed_and_stop"
                ),
                "prediction_count": len(predictions),
                "time_seconds": time.monotonic() - started,
                "candidates": predictions,
            }
        )

    attempted = [item for item in results if item["attempted"]]
    ranks = [item["hit_rank"] for item in attempted]
    adaptive_complete = stopped_at is None and len(attempted) == len(steps)
    route_top_k = {
        str(k): bool(
            adaptive_complete
            and all(rank is not None and rank <= k for rank in ranks)
        )
        for k in TOP_K_VALUES
    }
    metadata = tool.finish_case(adaptive_complete)
    return {
        "benchmark_id": reference["benchmark_id"],
        "split": reference["split"],
        "target_smiles": reference["target_smiles"],
        "reference_step_count": len(steps),
        "attempted_step_count": len(attempted),
        "matched_prefix_step_count": sum(
            bool(item.get("adaptive_hit")) for item in attempted
        ),
        "unattempted_after_miss": len(steps) - len(attempted),
        "stopped_at_step": stopped_at,
        "first_step_rank": results[0]["hit_rank"],
        "maximum_hit_rank": max(
            (rank for rank in ranks if rank is not None), default=None
        ),
        "adaptive_complete_reference_path": adaptive_complete,
        "route_top_k_hits": route_top_k,
        "step_top_k_hit_counts": {
            str(k): sum(bool(item["top_k_hits"][str(k)]) for item in results)
            for k in TOP_K_VALUES
        },
        "repaired_step_count": sum(
            bool(item.get("repaired")) for item in results
        ),
        "repair_query_count": total_repair_queries,
        "enhancements": metadata,
        "step_results": results,
    }


def fraction(correct: int, total: int) -> dict[str, Any]:
    return {
        "correct": correct,
        "total": total,
        "fraction": f"{correct}/{total}",
        "rate": correct / total if total else 0.0,
        "percent": 100.0 * correct / total if total else 0.0,
    }


def summarize(
    records: Iterable[Mapping[str, Any]],
    *,
    expected: int,
    split: str,
    condition: str,
    references_path: Path,
    device: str,
) -> dict[str, Any]:
    rows = list(records)
    ok_rows = [row for row in rows if row.get("ok")]
    total_steps = sum(int(row.get("reference_step_count") or 0) for row in rows)
    attempted = sum(int(row.get("attempted_step_count") or 0) for row in rows)
    times = [float(row.get("time_seconds") or 0.0) for row in rows]
    failures = Counter(
        str(row.get("stopped_at_step"))
        for row in ok_rows
        if row.get("stopped_at_step") is not None
    )
    summary: dict[str, Any] = {
        "protocol": PROTOCOL,
        "split": split,
        "condition": condition,
        "model": "ChemEnzy GraphFP/DMPNNFP USPTO-full template classifier",
        "candidate_sources": {"model": True, "local_database": True},
        "search_semantics": {
            "representation": "reaction-AND candidates",
            "teacher_forced_gold_child": True,
            "continue_only_after_gold_hit": True,
            "free_mcts_trajectory_selection": False,
        },
        "matching": "exact canonical precursor multiset without atom maps",
        "references_file": str(references_path),
        "references_sha256": file_sha256(references_path),
        "device": device,
        "expected_routes": expected,
        "processed_routes": len(rows),
        "error_routes": len(rows) - len(ok_rows),
        "total_reference_steps": total_steps,
        "attempted_steps": attempted,
        "unattempted_after_miss": total_steps - attempted,
        "matched_prefix_steps": sum(
            int(row.get("matched_prefix_step_count") or 0) for row in ok_rows
        ),
        "adaptive_complete_routes": fraction(
            sum(
                bool(row.get("adaptive_complete_reference_path"))
                for row in ok_rows
            ),
            len(rows),
        ),
        "repaired_steps": sum(
            int(row.get("repaired_step_count") or 0) for row in ok_rows
        ),
        "repair_queries": sum(
            int(row.get("repair_query_count") or 0) for row in ok_rows
        ),
        "failure_step_counts": dict(
            sorted(failures.items(), key=lambda item: int(item[0]))
        ),
        "total_time_seconds": sum(times),
        "mean_time_seconds": statistics.fmean(times) if times else None,
    }
    for k in TOP_K_VALUES:
        summary[f"first_step_top{k}"] = fraction(
            sum(
                row.get("first_step_rank") is not None
                and int(row["first_step_rank"]) <= k
                for row in ok_rows
            ),
            len(rows),
        )
        summary[f"route_top{k}"] = fraction(
            sum(
                bool((row.get("route_top_k_hits") or {}).get(str(k)))
                for row in ok_rows
            ),
            len(rows),
        )
        summary[f"prefix_step_top{k}"] = fraction(
            sum(
                int((row.get("step_top_k_hit_counts") or {}).get(str(k), 0))
                for row in ok_rows
            ),
            total_steps,
        )
    return summary


def condition_flags(condition: str) -> tuple[bool, bool]:
    return "memory" in condition, "repair" in condition


def error_record(reference: Mapping[str, Any], exc: Exception) -> dict[str, Any]:
    total = int(reference.get("total_steps") or len(reference.get("steps") or ()))
    return {
        "benchmark_id": reference["benchmark_id"],
        "split": reference.get("split"),
        "target_smiles": reference.get("target_smiles"),
        "reference_step_count": total,
        "attempted_step_count": 0,
        "matched_prefix_step_count": 0,
        "unattempted_after_miss": total,
        "stopped_at_step": 1,
        "first_step_rank": None,
        "adaptive_complete_reference_path": False,
        "route_top_k_hits": {str(k): False for k in TOP_K_VALUES},
        "step_top_k_hit_counts": {str(k): 0 for k in TOP_K_VALUES},
        "repaired_step_count": 0,
        "repair_query_count": 0,
        "step_results": [],
        "ok": False,
        "error": {"type": type(exc).__name__, "message": str(exc)},
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--splits", nargs="+", choices=("n1", "n5"), default=("n1", "n5")
    )
    parser.add_argument(
        "--conditions", nargs="+", choices=CONDITIONS, default=CONDITIONS
    )
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--database-path", type=Path, default=DEFAULT_DATABASE)
    parser.add_argument("--database-top-k", type=int, default=20)
    parser.add_argument("--candidate-beam-width", type=int, default=40)
    parser.add_argument("--repair-max-top-k", type=int, default=100)
    parser.add_argument("--repair-rank-scale", type=float, default=1.0)
    parser.add_argument("--repair-retry-growth", type=float, default=1.5)
    parser.add_argument("--repair-min-increment", type=int, default=2)
    parser.add_argument("--repair-max-attempts", type=int, default=1)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--progress-every", type=int, default=25)
    parser.add_argument("--fresh", action="store_true")
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    if args.offset < 0 or (args.limit is not None and args.limit < 1):
        parser.error("offset must be non-negative and limit must be positive")
    if args.progress_every < 1 or args.repair_max_attempts < 1:
        parser.error("progress-every and repair-max-attempts must be positive")
    args.data_root = args.data_root.resolve()
    args.output_dir = args.output_dir.resolve()
    args.database_path = args.database_path.resolve()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    RDLogger.DisableLog("rdApp.*")

    config = yaml.safe_load(
        (PROJECT_ROOT / "retro_planner/config/config.yaml").read_text()
    )
    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")
    selected, _, model_types = handle_one_step_config(
        [MODEL_NAME], config["one_step_model_configs"]
    )
    selected = handle_one_step_path(model_types, selected)
    print(json.dumps({"event": "load_model", "device": str(device)}), flush=True)
    model = prepare_single_step(
        one_step_model_type=model_types[0],
        model_configs=selected[0],
        expansion_topk=max(10, args.repair_max_top_k),
        device=device,
        use_filter=False,
        filter_path=None,
        keep_score=True,
    )
    write_json(
        args.output_dir / "run_config.json",
        {
            "protocol": PROTOCOL,
            "splits": list(args.splits),
            "conditions": list(args.conditions),
            "data_root": str(args.data_root),
            "database_path": str(args.database_path),
            "device": str(device),
            "strict_top_k_values": list(TOP_K_VALUES),
            "continuation": "gold precursor hit required at every reference step",
            "database_top_k": args.database_top_k,
            "candidate_beam_width": args.candidate_beam_width,
            "repair_max_top_k": args.repair_max_top_k,
        },
    )

    all_summaries = []
    for condition in args.conditions:
        memory_enabled, repair_enabled = condition_flags(condition)
        for split in args.splits:
            references_path = args.data_root / f"{split}.references.jsonl"
            stock_path = args.data_root / f"{split}-official-stock.txt"
            references = read_jsonl(references_path)[args.offset :]
            if args.limit is not None:
                references = references[: args.limit]
            stock = {
                canonicalize_without_atom_maps(line.strip())
                for line in stock_path.read_text(encoding="utf-8").splitlines()
                if line.strip()
            }
            output_dir = args.output_dir / condition / split
            output_dir.mkdir(parents=True, exist_ok=True)
            cases_path = output_dir / "cases.jsonl"
            summary_path = output_dir / "summary.json"
            memory_path = output_dir / "memory.sqlite"
            if args.fresh and any(
                path.exists() for path in (cases_path, summary_path, memory_path)
            ):
                raise FileExistsError(output_dir)
            completed = load_completed(cases_path)
            tool = ReferencePathTool(
                model,
                stock=stock,
                database_path=args.database_path,
                database_top_k=args.database_top_k,
                candidate_beam_width=args.candidate_beam_width,
                memory_enabled=memory_enabled,
                memory_path=memory_path,
                local_repair_enabled=repair_enabled,
                repair_max_top_k=args.repair_max_top_k,
                repair_rank_scale=args.repair_rank_scale,
                repair_retry_growth=args.repair_retry_growth,
                repair_min_increment=args.repair_min_increment,
                repair_max_attempts=args.repair_max_attempts,
            )
            for position, reference in enumerate(references, 1):
                benchmark_id = str(reference["benchmark_id"])
                if benchmark_id in completed:
                    continue
                started = time.monotonic()
                try:
                    record = {
                        "ok": True,
                        "error": None,
                        **evaluate_reference_case(tool, reference),
                    }
                except Exception as exc:
                    try:
                        tool.finish_case(False)
                    except Exception:
                        pass
                    record = error_record(reference, exc)
                record["time_seconds"] = time.monotonic() - started
                append_jsonl(cases_path, record)
                completed[benchmark_id] = record
                if position % args.progress_every == 0 or position == len(references):
                    rows = [
                        completed[str(item["benchmark_id"])]
                        for item in references
                        if str(item["benchmark_id"]) in completed
                    ]
                    current = summarize(
                        rows,
                        expected=len(references),
                        split=split,
                        condition=condition,
                        references_path=references_path,
                        device=str(device),
                    )
                    write_json(summary_path, current)
                    print(
                        json.dumps(
                            {
                                "event": "progress",
                                "condition": condition,
                                "split": split,
                                "processed": len(rows),
                                "selected": len(references),
                                "route_top10": current["route_top10"],
                            },
                            ensure_ascii=False,
                        ),
                        flush=True,
                    )
            rows = [completed[str(item["benchmark_id"])] for item in references]
            summary = summarize(
                rows,
                expected=len(references),
                split=split,
                condition=condition,
                references_path=references_path,
                device=str(device),
            )
            write_json(summary_path, summary)
            all_summaries.append(summary)
            print(
                json.dumps({"event": "complete", **summary}, ensure_ascii=False),
                flush=True,
            )
            if tool.controller.memory is not None:
                tool.controller.memory.close()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    write_json(args.output_dir / "combined_summary.json", all_summaries)


if __name__ == "__main__":
    main()
