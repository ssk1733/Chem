#!/usr/bin/env python3
"""Benchmark ChemEnzyRetroPlanner MCTS* on a line-delimited target list."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import statistics
import time
from collections import Counter
from pathlib import Path

import torch
import yaml
from rdkit import Chem

from retro_planner.api import dirpath
from retro_planner.common import smiles_to_fp
from retro_planner.common.prepare_utils import (
    handle_one_step_config,
    handle_one_step_path,
    prepare_molstar_planner,
    prepare_single_step,
)
from value_function.value_mlp import MaxDepthValueMLP


PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_TARGETS = Path(
    "/root/autodl-tmp/my_model/chemcrow-public/datasets/"
    "USPTO-all-remapped/USPTO-multistep-190.txt"
)
DEFAULT_STOCK = PROJECT_ROOT / (
    "retro_planner/building_block_dataset/"
    "zinc_stock_2021_10_3_canonical_smiles_total_10312151_add_8546.csv"
)
MODEL_NAME = "graphfp_models.USPTO-full_remapped"
DEFAULT_DATABASE = PROJECT_ROOT / "retro_planner/data/enzyme_retro.db"


class CountingOneStep:
    def __init__(self, backend):
        self.backend = backend
        self.calls = 0
        self.candidates = 0

    def reset(self) -> None:
        self.calls = 0
        self.candidates = 0

    def run(self, target: str, topk=None):
        self.calls += 1
        try:
            result = self.backend.run(target, topk=topk)
        except TypeError as exc:
            if "topk" not in str(exc):
                raise
            result = self.backend.run(target)
        if result is not None:
            self.candidates += len(result.get("scores") or ())
        return result


def canonicalize(smiles: str) -> str:
    molecule = Chem.MolFromSmiles(smiles)
    if molecule is None:
        raise ValueError(f"Invalid SMILES: {smiles}")
    return Chem.MolToSmiles(molecule, canonical=True, isomericSmiles=True)


def read_targets(path: Path) -> list[str]:
    values = [line.strip() for line in path.read_text(encoding="utf-8").splitlines()]
    values = [canonicalize(value) for value in values if value]
    if not values:
        raise ValueError(f"{path}: target file is empty")
    return values


def load_stock(path: Path) -> tuple[set[str], dict]:
    started = time.monotonic()
    digest = hashlib.sha256()
    values: set[str] = set()
    rows = 0
    blanks = 0
    with path.open("rb") as raw:
        header = raw.readline()
        digest.update(header)
        columns = next(csv.reader([header.decode("utf-8-sig").rstrip("\r\n")]))
        if "smiles" not in columns:
            raise ValueError(f"{path}: missing smiles column")
        index = columns.index("smiles")
        for raw_line in raw:
            digest.update(raw_line)
            rows += 1
            row = next(csv.reader([raw_line.decode("utf-8").rstrip("\r\n")]))
            value = row[index].strip() if index < len(row) else ""
            if value:
                values.add(value)
            else:
                blanks += 1
    return values, {
        "path": str(path),
        "rows": rows,
        "unique_smiles": len(values),
        "blank_rows": blanks,
        "duplicate_rows": max(0, rows - blanks - len(values)),
        "sha256": digest.hexdigest(),
        "load_seconds": round(time.monotonic() - started, 6),
        "membership": "exact canonical isomeric SMILES",
    }


def make_value_fn(config: dict, device: torch.device, enabled: bool):
    if not enabled:
        return lambda _: 0.0
    model = MaxDepthValueMLP(
        n_layers=config["n_layers"],
        fp_dim=config["fp_dim"],
        latent_dim=config["depth_value_latent_dim"],
        output_dim=config["depth_output_dim"],
        dropout_rate=0.4,
    ).to(device)
    model_path = Path(dirpath) / config["value_fn_save_folder"] / config["value_model"]
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()

    def value_fn(smiles: str) -> float:
        fp = smiles_to_fp(smiles, fp_dim=config["fp_dim"]).reshape(1, -1)
        with torch.no_grad():
            value = model(torch.as_tensor(fp, dtype=torch.float32, device=device))
        return float(value.argmax(dim=1).item() + 1)

    return value_fn


def load_completed(path: Path) -> dict[int, dict]:
    if not path.exists():
        return {}
    result = {}
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                result[int(row["index"])] = row
            except (ValueError, KeyError, json.JSONDecodeError) as exc:
                raise ValueError(f"Invalid row {path}:{line_number}") from exc
    return result


def finite(value):
    number = float(value)
    return number if math.isfinite(number) else None


def database_counters(plan) -> dict:
    generator = plan.enhancement_controller.one_step
    cache = getattr(generator, "cache_info", None)
    info = cache() if callable(cache) else {}
    return {
        key: int(info.get(key, 0))
        for key in ("database_calls", "database_candidates", "database_failures")
    }

def summarize(rows: list[dict], expected: int, settings: dict) -> dict:
    solved = [row for row in rows if row.get("solved")]
    nontrivial = [row for row in rows if not row.get("target_in_stock")]
    nontrivial_solved = [row for row in nontrivial if row.get("solved")]
    times = [float(row.get("elapsed_seconds") or 0.0) for row in rows]
    lengths = [int(row["route_length"]) for row in solved if row.get("route_length") is not None]
    return {
        "protocol": "line-targets-chemenzy-mcts-star-exact-zinc-stock-v2",
        **settings,
        "expected_targets": expected,
        "processed_targets": len(rows),
        "solved_targets": len(solved),
        "failed_targets": len(rows) - len(solved),
        "route_success_rate": len(solved) / len(rows) if rows else 0.0,
        "target_already_in_stock": sum(bool(row.get("target_in_stock")) for row in rows),
        "nontrivial_targets": len(nontrivial),
        "nontrivial_solved_targets": len(nontrivial_solved),
        "nontrivial_success_rate": len(nontrivial_solved) / len(nontrivial) if nontrivial else 0.0,
        "total_model_calls": sum(int(row.get("model_calls") or 0) for row in rows),
        "total_model_candidates": sum(int(row.get("model_candidates") or 0) for row in rows),
        "candidate_source_counts": {
            source: sum(
                int(row.get("enhancements", {}).get("candidate_sources", {}).get(source, 0))
                for row in rows
            )
            for source in ("MODEL", "DATABASE", "BOTH")
        },
        "total_local_repair_events": sum(
            len(row.get("enhancements", {}).get("local_repair", {}).get("events", ()))
            for row in rows
        ),
        "total_memory_prediction_writes": sum(
            int(row.get("enhancements", {}).get("memory", {}).get("prediction_writes", 0))
            for row in rows
        ),
        "database_synchronous_targets": sum(
            bool(row.get("database_activity", {}).get("database_calls"))
            for row in rows
        ),
        "total_database_calls": sum(
            int(row.get("database_activity", {}).get("database_calls", 0))
            for row in rows
        ),
        "total_database_candidates": sum(
            int(row.get("database_activity", {}).get("database_candidates", 0))
            for row in rows
        ),
        "toolchain_verified_targets": sum(bool(row.get("toolchain_verified")) for row in rows),
        "total_elapsed_seconds": sum(times),
        "mean_elapsed_seconds": statistics.fmean(times) if times else None,
        "median_elapsed_seconds": statistics.median(times) if times else None,
        "mean_solved_route_length": statistics.fmean(lengths) if lengths else None,
        "termination_counts": dict(sorted(Counter(str(row.get("termination")) for row in rows).items())),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--targets", type=Path, default=DEFAULT_TARGETS)
    parser.add_argument("--stock", type=Path, default=DEFAULT_STOCK)
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "results/uspto190_chemenzy")
    parser.add_argument("--iterations", type=int, default=10)
    parser.add_argument("--max-depth", type=int, default=10)
    parser.add_argument("--expansion-topk", type=int, default=20)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--keep-search", action="store_true")
    parser.add_argument("--no-depth-value", action="store_true")
    parser.add_argument("--fresh", action="store_true")
    parser.add_argument("--database", action="store_true")
    parser.add_argument("--memory", action="store_true")
    parser.add_argument("--local-repair", action="store_true")
    parser.add_argument("--database-path", type=Path, default=DEFAULT_DATABASE)
    parser.add_argument("--database-top-k", type=int, default=20)
    parser.add_argument("--candidate-beam-width", type=int, default=40)
    parser.add_argument("--repair-max-top-k", type=int, default=100)
    parser.add_argument("--memory-path", type=Path)
    parser.add_argument("--mcts-exploration-constant", type=float, default=1.4)
    parser.add_argument("--mcts-epsilon", type=float, default=0.10)
    args = parser.parse_args()

    args.targets = args.targets.expanduser().resolve()
    args.stock = args.stock.expanduser().resolve()
    args.output_dir = args.output_dir.expanduser().resolve()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    targets = read_targets(args.targets)
    indices = list(range(args.offset, len(targets)))
    if args.limit is not None:
        indices = indices[: args.limit]
    print(json.dumps({"event": "stock_load_start", "path": str(args.stock)}), flush=True)
    stock, stock_info = load_stock(args.stock)
    print(json.dumps({"event": "stock_loaded", **stock_info}), flush=True)

    config = yaml.safe_load((PROJECT_ROOT / "retro_planner/config/config.yaml").read_text())
    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")
    selected, _, model_types = handle_one_step_config([MODEL_NAME], config["one_step_model_configs"])
    selected = handle_one_step_path(model_types, selected)
    one_step = prepare_single_step(
        one_step_model_type=model_types[0],
        model_configs=selected[0],
        expansion_topk=args.expansion_topk,
        device=device,
        use_filter=False,
        filter_path=None,
        keep_score=True,
    )
    one_step = CountingOneStep(one_step)
    value_fn = make_value_fn(config, device, enabled=not args.no_depth_value)
    plan = prepare_molstar_planner(
        one_step=one_step,
        starting_mols=stock,
        expansion_topk=args.expansion_topk,
        value_fn=value_fn,
        iterations=args.iterations,
        max_depth=args.max_depth,
        exclude_target=False,
        viz=False,
        viz_dir=None,
        search_strategy="MCTS_STAR",
        keep_search=args.keep_search,
        database_enabled=args.database,
        database_path=str(args.database_path),
        database_top_k=args.database_top_k,
        hybrid_candidate_beam_width=args.candidate_beam_width,
        source_aware_selection=True,
        mcts_exploration_constant=args.mcts_exploration_constant,
        mcts_epsilon=args.mcts_epsilon,
        mcts_random_seed=100,
        memory_enabled=args.memory,
        memory_path=str(args.memory_path or (args.output_dir / "memory.sqlite")),
        local_repair_enabled=args.local_repair,
        local_repair_max_top_k=args.repair_max_top_k,
    )
    settings = {
        "target_file": str(args.targets),
        "stock": stock_info,
        "model": MODEL_NAME,
        "model_family": "GraphFP/DMPNNFP reaction-template predictor",
        "search_algorithm": "MCTS_STAR",
        "search_tree": "AND_OR",
        "local_reaction_database_enabled": args.database,
        "database_path": str(args.database_path) if args.database else None,
        "database_top_k": args.database_top_k if args.database else None,
        "candidate_beam_width": args.candidate_beam_width if args.database else None,
        "memory_enabled": args.memory,
        "local_repair_enabled": args.local_repair,
        "repair_max_top_k": args.repair_max_top_k if args.local_repair else None,
        "device": str(device),
        "iterations": args.iterations,
        "max_depth": args.max_depth,
        "expansion_topk": args.expansion_topk,
        "value_model": None if args.no_depth_value else config["value_model"],
        "success_definition": "all route leaves are exact members of the supplied ZINC stock",
        "accuracy_metric": "free-search route success rate (no reference route is available)",
    }
    result_path = args.output_dir / "cases.jsonl"
    summary_path = args.output_dir / "summary.json"
    if args.fresh and result_path.exists():
        raise FileExistsError(result_path)
    completed = load_completed(result_path)
    with result_path.open("a", encoding="utf-8") as output:
        for position, index in enumerate(indices, 1):
            if index in completed:
                continue
            target = targets[index]
            target_in_stock = target in stock
            one_step.reset()
            started = time.monotonic()
            database_before = database_counters(plan)
            print(json.dumps({"event": "case_start", "position": position, "selected": len(indices), "index": index}), flush=True)
            try:
                solved, message = plan(target, index)
                enhancements = dict(getattr(plan, "last_metadata", {}))
                database_after = database_counters(plan)
                database_activity = {
                    key: database_after[key] - database_before[key]
                    for key in database_after
                }
                best_route, used_iterations, all_routes, first_success = message
                row = {
                    "index": index,
                    "target": target,
                    "target_in_stock": target_in_stock,
                    "solved": bool(solved),
                    "elapsed_seconds": round(time.monotonic() - started, 6),
                    "iterations_used": int(used_iterations),
                    "route_length": int(best_route.length) if solved else None,
                    "route": best_route.route_to_dict() if solved else None,
                    "routes_found": len(all_routes) if all_routes is not None else 0,
                    "model_calls": one_step.calls,
                    "model_candidates": one_step.candidates,
                    "toolchain_verified": target_in_stock or one_step.calls > 0,
                    "first_success_seconds": finite(first_success),
                    "enhancements": enhancements,
                    "database_activity": database_activity,
                    "termination": "SOLVED" if solved else "ITERATION_BUDGET_OR_EXHAUSTED",
                    "error": None,
                }
            except Exception as exc:
                database_after = database_counters(plan)
                database_activity = {
                    key: database_after[key] - database_before[key]
                    for key in database_after
                }
                row = {
                    "index": index,
                    "target": target,
                    "target_in_stock": target_in_stock,
                    "solved": False,
                    "elapsed_seconds": round(time.monotonic() - started, 6),
                    "iterations_used": 0,
                    "route_length": None,
                    "route": None,
                    "routes_found": 0,
                    "model_calls": one_step.calls,
                    "model_candidates": one_step.candidates,
                    "toolchain_verified": False,
                    "first_success_seconds": None,
                    "enhancements": dict(getattr(plan, "last_metadata", {})),
                    "database_activity": database_activity,
                    "termination": "ERROR",
                    "error": f"{type(exc).__name__}: {exc}",
                }
            output.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
            output.flush()
            completed[index] = row
            rows = [completed[i] for i in indices if i in completed]
            summary_path.write_text(json.dumps(summarize(rows, len(indices), settings), indent=2, ensure_ascii=False) + "\n")
            print(json.dumps({"event": "case_complete", **row}, ensure_ascii=False), flush=True)
    rows = [completed[i] for i in indices if i in completed]
    summary = summarize(rows, len(indices), settings)
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps({"event": "complete", **summary}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
