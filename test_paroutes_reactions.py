#!/usr/bin/env python3
"""Evaluate ChemEnzyRetroPlanner on EnzRetro's PaRoutes reaction test splits.

This mirrors ``enzretro-master/trainer/test_paroutes.py`` at the evaluation
protocol level: it consumes ``test.x.source`` in file order, produces top-k
predictions, and reports top-1/top-k exact match.  ChemEnzyRetroPlanner emits
reactant SMILES rather than serialized SSREdits, so the matching label is
``test.y.target`` and both sides are canonicalized using the project's own
SMILES matching convention.
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import torch
import yaml

from retro_planner.common.prepare_utils import (
    handle_one_step_config,
    handle_one_step_path,
    prepare_single_step,
)
from retro_planner.common.utils import canonicalize_smiles


PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_DATA_ROOT = Path("/root/1/enzretro/enzretro-master/dataset/PaRoutes/backward")
MODEL_NAME = "graphfp_models.USPTO-full_remapped"


def read_lines(path: Path) -> list[str]:
    with path.open("r", encoding="utf-8") as handle:
        return [line.rstrip("\n") for line in handle]


def load_completed(path: Path) -> dict[int, dict]:
    records: dict[int, dict] = {}
    if not path.exists():
        return records
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
                records[int(record["index"])] = record
            except (json.JSONDecodeError, KeyError, ValueError) as exc:
                raise ValueError(f"Invalid result at {path}:{line_number}") from exc
    return records


def make_summary(dataset: str, records: list[dict], expected: int, topk: int, files: dict) -> dict:
    top1 = sum(bool(record["matches"] and record["matches"][0]) for record in records)
    topk_correct = sum(any(record["matches"]) for record in records)
    errors = sum(record["error"] is not None for record in records)
    elapsed = sum(float(record["time_seconds"]) for record in records)
    processed = len(records)
    return {
        "dataset": dataset,
        "model": MODEL_NAME,
        "source_file": files["source"],
        "target_file": files["target"],
        "matching": "canonical_reactant_smiles_exact_match",
        "expected_test_examples": expected,
        "test_examples": processed,
        "beam_size": topk,
        "top1_correct": top1,
        f"top{topk}_correct": topk_correct,
        "top1_exact_match": top1 / processed if processed else 0.0,
        f"top{topk}_exact_match": topk_correct / processed if processed else 0.0,
        "error_examples": errors,
        "total_time_seconds": elapsed,
        "mean_time_seconds": elapsed / processed if processed else None,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="+", choices=("n1", "n5"), default=("n1", "n5"))
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument(
        "--output-dir", type=Path, default=PROJECT_ROOT / "results" / "paroutes_reactions"
    )
    parser.add_argument("--beam-size", type=int, default=10)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--progress-every", type=int, default=16)
    parser.add_argument("--fresh", action="store_true")
    args = parser.parse_args()

    if args.beam_size < 1 or args.progress_every < 1:
        raise ValueError("beam-size and progress-every must be positive")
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
    model = prepare_single_step(
        one_step_model_type=model_types[0],
        model_configs=selected[0],
        expansion_topk=args.beam_size,
        device=device,
        use_filter=False,
        filter_path=None,
        keep_score=True,
    )
    print(json.dumps({"event": "model_loaded", "seconds": time.time() - load_started}), flush=True)

    for dataset in args.datasets:
        dataset_dir = args.data_root / dataset
        source_path = dataset_dir / "test.x.source"
        target_path = dataset_dir / "test.y.target"
        if not source_path.is_file() or not target_path.is_file():
            raise FileNotFoundError(f"Missing reaction test files under {dataset_dir}")
        sources = read_lines(source_path)
        targets = read_lines(target_path)
        if len(sources) != len(targets):
            raise ValueError(f"source/target line counts differ: {len(sources)} != {len(targets)}")
        if args.limit is not None:
            sources = sources[: args.limit]
            targets = targets[: args.limit]

        jsonl_path = args.output_dir / f"{dataset}.jsonl"
        csv_path = args.output_dir / f"{dataset}.predictions.csv"
        summary_path = args.output_dir / f"{dataset}.summary.json"
        if args.fresh and (jsonl_path.exists() or csv_path.exists()):
            raise FileExistsError(f"Refusing to overwrite existing results for {dataset}")
        completed = load_completed(jsonl_path)
        csv_exists = csv_path.exists() and csv_path.stat().st_size > 0
        files = {"source": str(source_path), "target": str(target_path)}

        with jsonl_path.open("a", encoding="utf-8") as jsonl_handle, csv_path.open(
            "a", encoding="utf-8", newline=""
        ) as csv_handle:
            writer = csv.writer(csv_handle)
            if not csv_exists:
                writer.writerow(
                    ("index", "source", "target", "rank", "prediction", "score", "match")
                )
            for index, (source, target) in enumerate(zip(sources, targets)):
                if index in completed:
                    continue
                started = time.time()
                target_canonical = canonicalize_smiles(target)
                error = None
                predictions: list[str] = []
                scores: list[float] = []
                try:
                    result = model.run(source, topk=args.beam_size)
                    if result is not None:
                        predictions = list(result.get("reactants", []))[: args.beam_size]
                        scores = [float(score) for score in result.get("scores", [])][
                            : args.beam_size
                        ]
                except Exception as exc:
                    error = f"{type(exc).__name__}: {exc}"

                canonical_predictions = [canonicalize_smiles(value) for value in predictions]
                matches = [
                    bool(prediction) and prediction == target_canonical
                    for prediction in canonical_predictions
                ]
                record = {
                    "index": index,
                    "source": source,
                    "target": target,
                    "target_canonical": target_canonical,
                    "predictions": predictions,
                    "canonical_predictions": canonical_predictions,
                    "scores": scores,
                    "matches": matches,
                    "time_seconds": time.time() - started,
                    "error": error,
                }
                jsonl_handle.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
                jsonl_handle.flush()
                if predictions:
                    for rank, prediction in enumerate(predictions, 1):
                        score = scores[rank - 1] if rank <= len(scores) else ""
                        writer.writerow(
                            (index + 1, source, target, rank, prediction, score, int(matches[rank - 1]))
                        )
                else:
                    writer.writerow((index + 1, source, target, "", "", "", 0))
                csv_handle.flush()
                completed[index] = record

                processed = len([i for i in completed if i < len(sources)])
                if processed % args.progress_every == 0 or processed == len(sources):
                    records = [completed[i] for i in sorted(completed) if i < len(sources)]
                    summary = make_summary(dataset, records, len(sources), args.beam_size, files)
                    summary_path.write_text(
                        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
                    )
                    print(json.dumps({"event": "progress", **summary}, ensure_ascii=False), flush=True)

        records = [completed[i] for i in sorted(completed) if i < len(sources)]
        summary = make_summary(dataset, records, len(sources), args.beam_size, files)
        summary_path.write_text(
            json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        print(json.dumps({"event": "complete", **summary}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
