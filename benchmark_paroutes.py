#!/usr/bin/env python3
"""Benchmark ChemEnzyRetroPlanner on PaRoutes n1/n5 route test splits.

The evaluator uses the project GraphFP one-step model, optional depth value
function, MCTS* search, and the exact stock file paired with each PaRoutes
split.  Results are appended after every target so long runs can be resumed.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import statistics
import time
from pathlib import Path

import numpy as np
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
DEFAULT_DATA_ROOT = Path("/root/1/enzretro/enzretro-master/my_data/PaRoutes_multistep_test")
MODEL_NAME = "graphfp_models.USPTO-full_remapped"
DEFAULT_DATABASE = PROJECT_ROOT / "retro_planner/data/enzyme_retro.db"


class CountingOneStep:
    """Audit GraphFP calls and returned candidates for each target."""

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
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"Invalid SMILES: {smiles}")
    return Chem.MolToSmiles(mol, isomericSmiles=True)


def load_lines(path: Path, canonical: bool = False) -> list[str]:
    values = [line.strip() for line in path.read_text(encoding="utf-8").splitlines()]
    values = [value for value in values if value]
    return [canonicalize(value) for value in values] if canonical else values


def load_agent_cases(path: Path, split: str) -> list[dict]:
    cases = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            value = json.loads(line)
            if value.get("split") != split:
                raise ValueError(f"{path}:{line_number}: split mismatch")
            payload = value.get("input") or {}
            target = canonicalize(str(payload.get("target_smiles") or ""))
            stock_file = str(payload.get("stock_file") or "")
            if not stock_file:
                raise ValueError(f"{path}:{line_number}: missing stock_file")
            cases.append({
                "benchmark_id": str(value["benchmark_id"]),
                "target": target,
                "stock_file": stock_file,
            })
    return cases


def load_completed(path: Path) -> dict[int, dict]:
    completed: dict[int, dict] = {}
    if not path.exists():
        return completed
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
                completed[int(record["index"])] = record
            except (ValueError, KeyError, json.JSONDecodeError) as exc:
                raise ValueError(f"Invalid result at {path}:{line_number}") from exc
    return completed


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
            prediction = model(torch.as_tensor(fp, dtype=torch.float32, device=device))
        return float(prediction.argmax(dim=1).item() + 1)

    return value_fn


def finite_or_none(value):
    if value is None:
        return None
    value = float(value)
    return value if math.isfinite(value) else None


def database_counters(plan) -> dict:
    generator = plan.enhancement_controller.one_step
    cache = getattr(generator, "cache_info", None)
    info = cache() if callable(cache) else {}
    return {
        key: int(info.get(key, 0))
        for key in ("database_calls", "database_candidates", "database_failures")
    }

def summarize(records: list[dict], expected: int, settings: dict) -> dict:
    solved = [record for record in records if record.get("solved")]
    errors = [record for record in records if record.get("error")]
    times = [float(record["time_seconds"]) for record in records]
    route_lengths = [int(record["route_length"]) for record in solved]
    iterations = [int(record["iterations_used"]) for record in records]
    return {
        **settings,
        "expected_targets": expected,
        "processed_targets": len(records),
        "solved_targets": len(solved),
        "failed_targets": len(records) - len(solved),
        "error_targets": len(errors),
        "toolchain_verified_targets": sum(
            bool(record.get("toolchain_verified")) for record in records
        ),
        "total_model_calls": sum(int(record.get("model_calls") or 0) for record in records),
        "total_model_candidates": sum(
            int(record.get("model_candidates") or 0) for record in records
        ),
        "candidate_source_counts": {
            source: sum(
                int(record.get("enhancements", {}).get("candidate_sources", {}).get(source, 0))
                for record in records
            )
            for source in ("MODEL", "DATABASE", "BOTH")
        },
        "total_local_repair_events": sum(
            len(record.get("enhancements", {}).get("local_repair", {}).get("events", ()))
            for record in records
        ),
        "total_memory_prediction_writes": sum(
            int(record.get("enhancements", {}).get("memory", {}).get("prediction_writes", 0))
            for record in records
        ),
        "database_synchronous_targets": sum(
            bool(record.get("database_activity", {}).get("database_calls"))
            for record in records
        ),
        "total_database_calls": sum(
            int(record.get("database_activity", {}).get("database_calls", 0))
            for record in records
        ),
        "total_database_candidates": sum(
            int(record.get("database_activity", {}).get("database_candidates", 0))
            for record in records
        ),
        "solved_rate": len(solved) / len(records) if records else 0.0,
        "total_time_seconds": sum(times),
        "mean_time_seconds": statistics.fmean(times) if times else None,
        "median_time_seconds": statistics.median(times) if times else None,
        "mean_iterations_used": statistics.fmean(iterations) if iterations else None,
        "mean_solved_route_length": statistics.fmean(route_lengths) if route_lengths else None,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="+", choices=("n1", "n5"), default=("n1", "n5"))
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "results" / "paroutes")
    parser.add_argument("--iterations", type=int, default=10)
    parser.add_argument("--max-depth", type=int, default=10)
    parser.add_argument("--expansion-topk", type=int, default=20)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--keep-search", action="store_true")
    parser.add_argument("--no-depth-value", action="store_true")
    parser.add_argument("--fresh", action="store_true", help="Refuse to reuse an existing JSONL file")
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

    if args.iterations < 1 or args.max_depth < 1 or args.expansion_topk < 1:
        raise ValueError("iterations, max-depth, and expansion-topk must be positive")
    if args.limit is not None and args.limit < 1:
        raise ValueError("limit must be positive")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    config = yaml.safe_load((PROJECT_ROOT / "retro_planner" / "config" / "config.yaml").read_text())
    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")
    selected, _, model_types = handle_one_step_config(
        [MODEL_NAME], config["one_step_model_configs"]
    )
    selected = handle_one_step_path(model_types, selected)

    print(json.dumps({"event": "load_model", "model": MODEL_NAME, "device": str(device)}), flush=True)
    load_started = time.time()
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
    print(json.dumps({"event": "model_loaded", "seconds": time.time() - load_started}), flush=True)

    for dataset in args.datasets:
        target_path = args.data_root / f"{dataset}.agent_inputs.jsonl"
        if not target_path.is_file():
            raise FileNotFoundError(target_path)
        cases = load_agent_cases(target_path, dataset)
        stock_files = {case["stock_file"] for case in cases}
        if len(stock_files) != 1:
            raise ValueError(f"{target_path}: expected one stock file, got {stock_files}")
        stock_path = args.data_root / next(iter(stock_files))
        if not stock_path.is_file():
            raise FileNotFoundError(stock_path)
        if args.limit is not None:
            cases = cases[: args.limit]
        stock = set(load_lines(stock_path, canonical=True))
        result_path = args.output_dir / f"{dataset}.jsonl"
        summary_path = args.output_dir / f"{dataset}.summary.json"
        if args.fresh and result_path.exists():
            raise FileExistsError(result_path)
        completed = load_completed(result_path)

        settings = {
            "protocol": "paroutes-multistep-official-stock-v1",
            "dataset": dataset,
            "input_schema": "paroutes.chemcrow.multistep.v1",
            "target_file": str(target_path),
            "stock_file": str(stock_path),
            "stock_size": len(stock),
            "model": MODEL_NAME,
            "model_family": "GraphFP reaction-template predictor",
            "value_model": config["value_model"] if not args.no_depth_value else None,
            "search_algorithm": "MCTS_STAR",
            "search_tree": "AND_OR",
            "reaction_database_enabled": args.database,
            "database_path": str(args.database_path) if args.database else None,
            "database_top_k": args.database_top_k if args.database else None,
            "candidate_beam_width": args.candidate_beam_width if args.database else None,
            "memory_enabled": args.memory,
            "local_repair_enabled": args.local_repair,
            "repair_max_top_k": args.repair_max_top_k if args.local_repair else None,
            "official_stock_enabled": True,
            "device": str(device),
            "iterations": args.iterations,
            "max_depth": args.max_depth,
            "expansion_topk": args.expansion_topk,
            "keep_search": args.keep_search,
            "use_depth_value": not args.no_depth_value,
        }
        plan = prepare_molstar_planner(
            one_step=one_step,
            starting_mols=stock,
            expansion_topk=args.expansion_topk,
            value_fn=value_fn,
            iterations=args.iterations,
            max_depth=args.max_depth,
            exclude_target=True,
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
            memory_path=str(args.memory_path or (args.output_dir / f"{dataset}.memory.sqlite")),
            local_repair_enabled=args.local_repair,
            local_repair_max_top_k=args.repair_max_top_k,
        )

        with result_path.open("a", encoding="utf-8") as output:
            for index, case in enumerate(cases):
                target = case["target"]
                if index in completed:
                    continue
                one_step.reset()
                started = time.time()
                database_before = database_counters(plan)
                record = {
                    "index": index,
                    "benchmark_id": case["benchmark_id"],
                    "split": dataset,
                    "target": target,
                }
                try:
                    solved, message = plan(target, index)
                    enhancements = dict(getattr(plan, "last_metadata", {}))
                    database_after = database_counters(plan)
                    database_activity = {
                        key: database_after[key] - database_before[key]
                        for key in database_after
                    }
                    best_route, used_iterations, all_routes, first_succ_time = message
                    record.update(
                        {
                            "solved": bool(solved),
                            "time_seconds": time.time() - started,
                            "iterations_used": int(used_iterations),
                            "route_length": int(best_route.length) if solved else None,
                            "route": best_route.route_to_dict() if solved else None,
                            "routes_found": len(all_routes) if all_routes is not None else 0,
                            "model_calls": one_step.calls,
                            "model_candidates": one_step.candidates,
                            "toolchain_verified": one_step.calls > 0,
                            "first_success_seconds": finite_or_none(first_succ_time),
                            "enhancements": enhancements,
                            "database_activity": database_activity,
                            "error": None,
                        }
                    )
                except Exception as exc:
                    database_after = database_counters(plan)
                    database_activity = {
                        key: database_after[key] - database_before[key]
                        for key in database_after
                    }
                    record.update(
                        {
                            "solved": False,
                            "time_seconds": time.time() - started,
                            "iterations_used": 0,
                            "route_length": None,
                            "route": None,
                            "routes_found": 0,
                            "model_calls": one_step.calls,
                            "model_candidates": one_step.candidates,
                            "toolchain_verified": one_step.calls > 0,
                            "first_success_seconds": None,
                            "enhancements": dict(getattr(plan, "last_metadata", {})),
                            "database_activity": database_activity,
                            "error": f"{type(exc).__name__}: {exc}",
                        }
                    )
                output.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
                output.flush()
                completed[index] = record
                current = [completed[i] for i in sorted(completed) if i < len(cases)]
                progress = summarize(current, len(cases), settings)
                summary_path.write_text(json.dumps(progress, indent=2, ensure_ascii=False) + "\n")
                print(json.dumps({"event": "progress", **progress}, ensure_ascii=False), flush=True)

        records = [completed[i] for i in sorted(completed) if i < len(cases)]
        summary = summarize(records, len(cases), settings)
        summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
        print(json.dumps({"event": "complete", **summary}, ensure_ascii=False), flush=True)
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
