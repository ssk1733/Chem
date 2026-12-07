"""Synchronous GraphFP + local SQLite candidate generator for ChemEnzy."""

from __future__ import annotations

import math
import threading
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from retro_planner.local_database import EnzymeReactionDatabase, ReactionCandidate
from retro_planner.local_database.chem_utils import canonicalize_smiles


class HybridExpansionTool:
    """Query MODEL and DATABASE for every expanded molecule and merge evidence."""

    def __init__(
        self,
        model: Any,
        *,
        starting_mols: Iterable[str],
        database_path: Optional[str] = None,
        database_top_k: int = 20,
        candidate_beam_width: int = 40,
        respect_reaction_direction: bool = True,
        allow_unknown_direction: bool = True,
        consensus_bonus: float = 0.10,
        database_preference_bonus: float = 0.03,
        unknown_direction_penalty: float = 0.20,
        max_precursors_per_step: int = 8,
    ):
        self.model = model
        self.database = EnzymeReactionDatabase(database_path)
        self.starting_mols = starting_mols
        self.database_top_k = max(1, int(database_top_k))
        self.candidate_beam_width = max(1, int(candidate_beam_width))
        self.respect_reaction_direction = bool(respect_reaction_direction)
        self.allow_unknown_direction = bool(allow_unknown_direction)
        self.consensus_bonus = float(consensus_bonus)
        self.database_preference_bonus = float(database_preference_bonus)
        self.unknown_direction_penalty = float(unknown_direction_penalty)
        self.max_precursors_per_step = max(1, int(max_precursors_per_step))
        self._lock = threading.RLock()
        self._stats = {
            "hybrid_calls": 0,
            "model_calls": 0,
            "model_candidates": 0,
            "database_calls": 0,
            "database_candidates": 0,
            "consensus_candidates": 0,
            "database_failures": 0,
            "model_failures": 0,
        }

    @staticmethod
    def _signature(reactants: str) -> Tuple[str, ...]:
        values = []
        for value in str(reactants or "").split("."):
            if not value:
                continue
            values.append(canonicalize_smiles(value) or value)
        return tuple(sorted(values))

    @staticmethod
    def _float(value: Any, default: float = 0.0) -> float:
        if hasattr(value, "item"):
            value = value.item()
        try:
            return float(value)
        except (TypeError, ValueError):
            return float(default)

    def _model_records(self, target: str, top_k: int) -> List[Dict[str, Any]]:
        try:
            result = self.model.run(target, topk=top_k)
        except TypeError as exc:
            if "topk" not in str(exc):
                raise
            result = self.model.run(target)
        self._stats["model_calls"] += 1
        if not result:
            return []
        reactants = list(result.get("reactants") or ())
        scores = list(result.get("scores") or ())
        templates = list(result.get("templates", result.get("template")) or ())
        costs = list(result.get("costs") or ())
        records = []
        for index, reactant in enumerate(reactants):
            if index >= len(scores):
                break
            score = max(1.0e-12, min(0.999999, self._float(scores[index])))
            template = templates[index] if index < len(templates) else None
            cost = (
                self._float(costs[index])
                if index < len(costs)
                else -math.log(score)
            )
            records.append(
                {
                    "reactants": str(reactant),
                    "score": score,
                    "cost": cost,
                    "template": template,
                    "source": "MODEL",
                    "source_rank": index + 1,
                    "source_top_k": int(top_k),
                    "database_reaction_ids": [],
                    "metadata": {"model_rank": index + 1},
                }
            )
        self._stats["model_candidates"] += len(records)
        return records

    def _database_score(self, candidate: ReactionCandidate) -> Tuple[float, Dict[str, float]]:
        precursors = candidate.noncurrency_precursors
        progress = (
            sum(
                1
                for item in precursors
                if item.canonical_smiles in self.starting_mols
            )
            / max(1, len(precursors))
        )
        values = {
            "database_support": candidate.database_support,
            "ec_consistency": 1.0 if candidate.ec_numbers else None,
            "approx_structural_overlap": candidate.approx_structural_overlap,
            "structural_similarity": candidate.structural_similarity,
            "building_block_progress": progress,
        }
        weights = {
            "database_support": 0.25,
            "ec_consistency": 0.10,
            "approx_structural_overlap": 0.10,
            "structural_similarity": 0.10,
            "building_block_progress": 0.05,
        }
        numerator = 0.0
        denominator = 0.0
        used: Dict[str, float] = {}
        for name, value in values.items():
            if value is None:
                continue
            bounded = max(0.0, min(1.0, float(value)))
            numerator += weights[name] * bounded
            denominator += weights[name]
            used[name] = bounded
        score = numerator / denominator if denominator else 1.0e-8
        score += self.database_preference_bonus
        if candidate.direction_uncertain:
            score *= math.exp(-self.unknown_direction_penalty)
        return max(1.0e-8, min(0.999999, score)), used

    def _database_records(self, target: str, top_k: int) -> List[Dict[str, Any]]:
        target_node = self.database.normalize_molecule(target)
        candidates = self.database.backward_candidates(
            target_node,
            limit=top_k,
            respect_direction=self.respect_reaction_direction,
            allow_unknown_direction=self.allow_unknown_direction,
        )
        records = []
        for rank, candidate in enumerate(candidates, 1):
            precursors = [
                item.canonical_smiles
                for item in candidate.noncurrency_precursors
                if item.canonical_smiles and not item.generic
            ]
            if (
                not precursors
                or len(precursors) != len(candidate.noncurrency_precursors)
                or len(precursors) > self.max_precursors_per_step
            ):
                continue
            reactants = ".".join(sorted(precursors))
            score, components = self._database_score(candidate)
            reaction_ids = list(candidate.database_reaction_ids)
            records.append(
                {
                    "reactants": reactants,
                    "score": score,
                    "cost": -math.log(score),
                    "template": "DATABASE:" + ",".join(reaction_ids),
                    "source": "DATABASE",
                    "source_rank": rank,
                    "source_top_k": int(top_k),
                    "database_reaction_ids": reaction_ids,
                    "metadata": {
                        "reaction_name": candidate.reaction_name,
                        "equation": candidate.equation,
                        "direction": candidate.direction,
                        "direction_uncertain": candidate.direction_uncertain,
                        "ec_numbers": list(candidate.ec_numbers),
                        "subsystem": candidate.subsystem,
                        "score_components": components,
                    },
                }
            )
        self._stats["database_calls"] += 1
        self._stats["database_candidates"] += len(records)
        return records

    def query_database(self, target: str, top_k: Optional[int] = None) -> Dict[str, Any]:
        requested = int(top_k or self.database_top_k)
        records = self._database_records(target, requested)
        return {
            "target": target,
            "database_path": self.database.db_path,
            "candidate_count": len(records),
            "candidates": records,
        }

    def run(self, target: str, topk: Optional[int] = None) -> Dict[str, Any]:
        model_top_k = max(1, int(topk or 10))
        database_top_k = max(self.database_top_k, model_top_k)
        with self._lock:
            self._stats["hybrid_calls"] += 1
            try:
                model_records = self._model_records(target, model_top_k)
            except Exception:
                self._stats["model_failures"] += 1
                raise
            try:
                database_records = self._database_records(target, database_top_k)
            except Exception:
                self._stats["database_failures"] += 1
                database_records = []

        model_by_signature = {
            self._signature(item["reactants"]): item for item in model_records
        }
        merged = list(model_records)
        for database_record in database_records:
            signature = self._signature(database_record["reactants"])
            model_record = model_by_signature.get(signature)
            if model_record is None:
                merged.append(database_record)
                continue
            model_record["source"] = "BOTH"
            model_record["score"] = min(
                0.999999,
                max(model_record["score"], database_record["score"])
                + self.consensus_bonus,
            )
            model_record["cost"] = -math.log(model_record["score"])
            model_record["database_reaction_ids"] = database_record[
                "database_reaction_ids"
            ]
            model_record["metadata"] = {
                **model_record["metadata"],
                "database_evidence": database_record["metadata"],
                "database_rank": database_record["source_rank"],
            }
            self._stats["consensus_candidates"] += 1

        merged.sort(
            key=lambda item: (
                item["cost"],
                0 if item["source"] == "BOTH" else 1,
                item["source_rank"],
                item["reactants"],
            )
        )
        # A repair request must be able to widen beyond the default beam.
        # Preserve the configured normal-search beam while honoring a larger
        # dynamic Top-k request from the local-repair policy.
        merged = merged[: max(self.candidate_beam_width, model_top_k)]
        return {
            "reactants": [item["reactants"] for item in merged],
            "scores": [item["score"] for item in merged],
            "costs": [item["cost"] for item in merged],
            "template": [item["template"] for item in merged],
            "sources": [item["source"] for item in merged],
            "source_ranks": [item["source_rank"] for item in merged],
            "source_top_ks": [item["source_top_k"] for item in merged],
            "database_reaction_ids": [
                item["database_reaction_ids"] for item in merged
            ],
            "candidate_metadata": [item["metadata"] for item in merged],
        }

    def cache_info(self) -> Dict[str, Any]:
        return {**self._stats, "database": self.database.cache_info()}


__all__ = ["HybridExpansionTool"]
