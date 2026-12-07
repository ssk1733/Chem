"""Bridge ChemEnzy one-step models, persistent memory, and MCTS* repair."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Any, Dict, Mapping, Optional

from .local_repair import DynamicTopKPolicy
from .memory import RetrosynthesisMemory
from .models import MemoryMolecule, ReactionCandidate


@dataclass
class _MemoryConfig:
    model_top_k: int
    candidate_beam_width: int
    max_model_calls: int
    local_repair_enabled: bool
    local_repair_max_top_k: int
    memory_min_observations: int
    memory_top_k_increment: int
    memory_max_top_k: int


class SearchEnhancementController:
    """Stateful per-planner controller; one ``begin``/``finish`` pair per target."""

    def __init__(
        self,
        one_step: Any,
        *,
        base_top_k: int,
        memory_enabled: bool = False,
        memory_path: Optional[str] = None,
        memory_candidate_weight: float = 0.10,
        memory_min_observations: int = 1,
        memory_top_k_increment: int = 10,
        memory_max_top_k: int = 50,
        local_repair_enabled: bool = False,
        local_repair_max_top_k: Optional[int] = None,
        local_repair_rank_scale: float = 1.0,
        local_repair_retry_growth: float = 1.5,
        local_repair_min_increment: int = 2,
        local_repair_max_attempts_per_node: int = 1,
        local_repair_max_total_repairs: int = 10,
        local_repair_root: bool = True,
    ):
        self.one_step = one_step
        self.base_top_k = int(base_top_k)
        self.memory_enabled = bool(memory_enabled)
        self.memory_candidate_weight = float(memory_candidate_weight)
        self.memory_min_observations = int(memory_min_observations)
        self.memory_top_k_increment = int(memory_top_k_increment)
        self.memory_max_top_k = int(memory_max_top_k)
        self.local_repair_enabled = bool(local_repair_enabled)
        self.local_repair_max_attempts_per_node = int(
            local_repair_max_attempts_per_node
        )
        self.local_repair_max_total_repairs = int(local_repair_max_total_repairs)
        self.local_repair_root = bool(local_repair_root)
        repair_maximum = (
            int(local_repair_max_top_k)
            if local_repair_max_top_k is not None
            else max(50, self.base_top_k * 2)
        )
        self.repair_policy = DynamicTopKPolicy(
            base_top_k=self.base_top_k,
            max_top_k=repair_maximum,
            rank_scale=float(local_repair_rank_scale),
            retry_growth=float(local_repair_retry_growth),
            min_increment=int(local_repair_min_increment),
        )
        self.memory = RetrosynthesisMemory(memory_path) if self.memory_enabled else None
        self.active_search_id: Optional[str] = None
        self.initial_top_k = self.base_top_k
        self.started_at = 0.0
        self._metadata: Dict[str, Any] = {}

    def begin(self, target: str) -> int:
        self.started_at = time.time()
        adjustment = None
        self.initial_top_k = self.base_top_k
        if self.memory is not None:
            config = _MemoryConfig(
                model_top_k=self.base_top_k,
                candidate_beam_width=self.base_top_k,
                max_model_calls=0,
                local_repair_enabled=self.local_repair_enabled,
                local_repair_max_top_k=self.repair_policy.max_top_k,
                memory_min_observations=self.memory_min_observations,
                memory_top_k_increment=self.memory_top_k_increment,
                memory_max_top_k=self.memory_max_top_k,
            )
            adjustment = self.memory.prepare_search(target, config)
            self.initial_top_k = int(
                adjustment.config_overrides.get("model_top_k", self.base_top_k)
            )
            self.active_search_id = self.memory.begin_search(
                target_key=target,
                target_query=target,
                building_blocks=(),
                algorithm="ChemEnzy_MCTS_STAR_AND_OR",
                config_before={
                    "model_top_k": self.base_top_k,
                    "local_repair_enabled": self.local_repair_enabled,
                },
                adjustment=adjustment.to_dict(),
            )
        self._metadata = {
            "memory": {
                "enabled": self.memory is not None,
                "path": self.memory.path if self.memory is not None else None,
                "adjustment": adjustment.to_dict() if adjustment else None,
                "candidate_biases_applied": 0,
                "prediction_writes": 0,
            },
            "local_repair": {
                "enabled": self.local_repair_enabled,
                "formula": (
                    "min(Kmax,max(Kcurrent+delta,ceil(K0*(1+lambda*q)*gamma^attempt)))"
                ),
                "events": [],
            },
            "initial_top_k": self.initial_top_k,
            "model_calls": 0,
            "model_candidates": 0,
            "candidate_sources": {"MODEL": 0, "DATABASE": 0, "BOTH": 0},
        }
        return self.initial_top_k

    @staticmethod
    def _candidate(
        target: str, reactants: str, score: Any, template: Any,
        source: str = "MODEL", metadata: Optional[Mapping[str, Any]] = None,
    ) -> ReactionCandidate:
        precursor_nodes = tuple(
            MemoryMolecule(item)
            for item in sorted(str(reactants).split("."))
            if item
        )
        numeric_score = float(score)
        return ReactionCandidate(
            target=MemoryMolecule(target),
            precursors=precursor_nodes,
            step_score=numeric_score,
            step_cost=-math.log(max(1.0e-12, numeric_score)),
            source=str(source or "MODEL"),
            template=str(template) if template is not None else None,
            metadata=dict(metadata or {}),
        )

    def predict(self, target: str, top_k: Optional[int] = None) -> Optional[Dict[str, Any]]:
        requested = int(top_k or self.initial_top_k)
        self._metadata["model_calls"] += 1
        try:
            result = self.one_step.run(target, topk=requested)
        except TypeError as exc:
            if "topk" not in str(exc):
                raise
            result = self.one_step.run(target)
        if not result:
            if self.memory is not None:
                self.memory.record_candidates(
                    target_key=target,
                    candidates=(),
                    requested_top_k=requested,
                    model=type(self.one_step).__name__,
                    search_id=self.active_search_id,
                    context={"phase": "mcts_expansion"},
                )
                self._metadata["memory"]["prediction_writes"] += 1
            return result

        output = dict(result)
        reactants = list(output.get("reactants") or ())
        scores = list(output.get("scores") or ())
        templates = list(output.get("templates", output.get("template")) or ())
        sources = list(output.get("sources") or ())
        candidate_metadata = list(output.get("candidate_metadata") or ())
        database_ids = list(output.get("database_reaction_ids") or ())
        candidates = []
        for index, reactant in enumerate(reactants):
            if index >= len(scores):
                break
            template = templates[index] if index < len(templates) else None
            source = sources[index] if index < len(sources) else "MODEL"
            metadata = (
                dict(candidate_metadata[index])
                if index < len(candidate_metadata) else {}
            )
            if index < len(database_ids):
                metadata["database_reaction_ids"] = database_ids[index]
            candidates.append(
                self._candidate(
                    target, reactant, scores[index], template, source, metadata))

        if self.memory is not None and candidates:
            records = self.memory.candidate_biases(
                target,
                candidates,
                weight=self.memory_candidate_weight,
                minimum_observations=self.memory_min_observations,
            )
            rows = []
            for index, candidate in enumerate(candidates):
                key = self.memory.reaction_candidate_key(candidate)
                prior = records.get(key)
                score = float(candidate.step_score or 1.0e-12)
                adjusted = max(
                    1.0e-12,
                    min(0.999999, score + float((prior or {}).get("bias", 0.0))),
                )
                if prior and abs(float(prior.get("bias", 0.0))) > 1.0e-12:
                    self._metadata["memory"]["candidate_biases_applied"] += 1
                rows.append((adjusted, index, candidate, prior))
            rows.sort(key=lambda row: (-row[0], row[1]))
            order = [row[1] for row in rows]
            reactants = [".".join(item.key for item in row[2].precursors) for row in rows]
            scores = [row[0] for row in rows]
            templates = [row[2].template for row in rows]
            sources = [row[2].source for row in rows]
            output["reactants"] = reactants
            output["scores"] = scores
            output["template"] = templates
            output["sources"] = sources
            for field, default in (
                ("source_ranks", None),
                ("source_top_ks", requested),
                ("database_reaction_ids", ()),
                ("candidate_metadata", {}),
            ):
                original = list(output.get(field) or ())
                output[field] = [
                    original[index] if index < len(original) else default
                    for index in order
                ]
            output.pop("templates", None)
            output["costs"] = [-math.log(max(1.0e-12, score)) for score in scores]
            candidates = [
                self._candidate(
                    target, reactants[i], scores[i], templates[i], sources[i],
                    output["candidate_metadata"][i])
                for i in range(len(reactants))
            ]

        self._metadata["model_candidates"] += len(candidates)
        for candidate in candidates:
            source = str(candidate.source or "MODEL")
            self._metadata["candidate_sources"].setdefault(source, 0)
            self._metadata["candidate_sources"][source] += 1
        if self.memory is not None:
            self.memory.record_candidates(
                target_key=target,
                candidates=candidates,
                requested_top_k=requested,
                model=type(self.one_step).__name__,
                search_id=self.active_search_id,
                context={"phase": "mcts_expansion"},
            )
            self._metadata["memory"]["prediction_writes"] += 1
        return output

    def record_repair_event(self, event: Mapping[str, Any]) -> None:
        self._metadata["local_repair"]["events"].append(dict(event))

    def finish(self, success: bool, message: Any) -> Dict[str, Any]:
        route = message[0] if message else None
        iterations = int(message[1]) if message else 0
        elapsed = time.time() - self.started_at
        self._metadata["elapsed_seconds"] = elapsed
        cache_info = getattr(self.one_step, "cache_info", None)
        if callable(cache_info):
            self._metadata["candidate_generator"] = cache_info()
        self._metadata["iterations"] = iterations
        self._metadata["success"] = bool(success)
        if self.memory is not None and self.active_search_id:
            steps = []
            if route is not None:
                for index, children in enumerate(route.children):
                    if children is None:
                        continue
                    steps.append(
                        {
                            "target": {"key": route.mols[index]},
                            "precursors": [
                                {"key": route.mols[child]} for child in children
                            ],
                            "template": route.templates[index],
                            "provenance": (
                                route.sources[index]
                                if hasattr(route, "sources") else "MODEL"
                            ),
                            "database_reaction_ids": (
                                route.database_reaction_ids[index]
                                if hasattr(route, "database_reaction_ids") else []
                            ),
                            "score": math.exp(-float(route.costs.get(index, 0.0))),
                        }
                    )
            self.memory.finish_search(
                self.active_search_id,
                {
                    "ok": bool(success),
                    "routes": [{"steps": steps}] if success and steps else [],
                    "stats": {
                        "elapsed_seconds": elapsed,
                        "model_calls": self._metadata["model_calls"],
                        "local_repair_attempts": len(
                            self._metadata["local_repair"]["events"]
                        ),
                    },
                },
            )
            self.active_search_id = None
        return self.metadata()

    def metadata(self) -> Dict[str, Any]:
        value = dict(self._metadata)
        value["local_repair"] = dict(value.get("local_repair", {}))
        value["memory"] = dict(value.get("memory", {}))
        return value


__all__ = ["SearchEnhancementController"]
