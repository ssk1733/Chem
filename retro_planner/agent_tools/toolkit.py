"""Framework-neutral tools exposed by a prepared ChemEnzy ``RSPlanner``."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Callable, Dict, Mapping

from .local_repair import DynamicTopKPolicy


@dataclass(frozen=True)
class AgentTool:
    name: str
    description: str
    handler: Callable[[Mapping[str, Any]], Mapping[str, Any]]

    def invoke(self, payload: Any) -> Dict[str, Any]:
        if isinstance(payload, str):
            payload = json.loads(payload)
        if not isinstance(payload, Mapping):
            raise ValueError("tool input must be a JSON object")
        return dict(self.handler(payload))

    def run(self, payload: Any) -> str:
        return json.dumps(self.invoke(payload), ensure_ascii=False, default=str)


class ChemEnzyAgentToolkit:
    """Expose planning, memory recall, and repair decisions to any agent runtime."""

    def __init__(self, planner: Any):
        self.planner = planner
        self._tools = {
            tool.name: tool
            for tool in (
                AgentTool(
                    "ChemEnzyRetrosynthesisSearch",
                    "Run local GraphFP/DMPNNFP plus MCTS* AND-OR retrosynthesis. "
                    "Input: {\"target_smiles\": \"...\"}.",
                    self._plan,
                ),
                AgentTool(
                    "ChemEnzyRetrosynthesisMemory",
                    "Inspect persistent local search memory. Input action=stats or "
                    "action=recall with target_smiles and optional limit.",
                    self._memory,
                ),
                AgentTool(
                    "ChemEnzyLocalDatabase",
                    "Query the packaged read-only enzymatic reaction SQLite database. "
                    "Input: target_smiles and optional top_k.",
                    self._database,
                ),
                AgentTool(
                    "ChemEnzyLocalRepair",
                    "Calculate the bounded dynamic Top-k repair width from parent "
                    "candidate rank. This is also invoked automatically by search.",
                    self._repair,
                ),
            )
        }

    @property
    def tools(self):
        return list(self._tools.values())

    def invoke(self, name: str, payload: Any) -> Dict[str, Any]:
        if name not in self._tools:
            raise KeyError("unknown ChemEnzy agent tool: %s" % name)
        return self._tools[name].invoke(payload)

    def _controller(self):
        handle = getattr(self.planner, "plan_handle", None)
        if handle is None or not hasattr(handle, "enhancement_controller"):
            raise RuntimeError("call RSPlanner.prepare_plan() before using agent tools")
        return handle.enhancement_controller

    def _plan(self, payload: Mapping[str, Any]) -> Dict[str, Any]:
        target = str(payload.get("target_smiles") or payload.get("target") or "").strip()
        if not target:
            raise ValueError("target_smiles is required")
        result = self.planner.plan(target)
        metadata = dict(getattr(self.planner.plan_handle, "last_metadata", {}))
        if result is None:
            return {"ok": False, "target_smiles": target, "enhancements": metadata}
        return {"ok": True, "target_smiles": target, "result": result, "enhancements": metadata}

    def _memory(self, payload: Mapping[str, Any]) -> Dict[str, Any]:
        memory = self._controller().memory
        if memory is None:
            return {"ok": False, "error": "memory is disabled"}
        action = str(payload.get("action") or "stats").lower()
        if action == "stats":
            return {"ok": True, "memory": memory.stats()}
        if action == "recall":
            target = str(payload.get("target_smiles") or payload.get("target") or "").strip()
            if not target:
                raise ValueError("target_smiles is required for recall")
            return {"ok": True, "memory": memory.recall(target, int(payload.get("limit", 10)))}
        raise ValueError("action must be stats or recall")

    def _database(self, payload: Mapping[str, Any]) -> Dict[str, Any]:
        target = str(
            payload.get("target_smiles") or payload.get("target") or ""
        ).strip()
        if not target:
            raise ValueError("target_smiles is required")
        generator = self._controller().one_step
        query = getattr(generator, "query_database", None)
        if not callable(query):
            return {"ok": False, "error": "local database is disabled"}
        result = query(target, int(payload.get("top_k", 20)))
        return {"ok": True, **result}

    def _repair(self, payload: Mapping[str, Any]) -> Dict[str, Any]:
        controller = self._controller()
        policy = controller.repair_policy
        if any(key in payload for key in ("base_top_k", "max_top_k", "rank_scale", "retry_growth", "min_increment")):
            policy = DynamicTopKPolicy(
                base_top_k=int(payload.get("base_top_k", policy.base_top_k)),
                max_top_k=int(payload.get("max_top_k", policy.max_top_k)),
                rank_scale=float(payload.get("rank_scale", policy.rank_scale)),
                retry_growth=float(payload.get("retry_growth", policy.retry_growth)),
                min_increment=int(payload.get("min_increment", policy.min_increment)),
            )
        decision = policy.decide(
            current_top_k=int(payload.get("current_top_k", policy.base_top_k)),
            parent_rank=payload.get("parent_rank"),
            parent_top_k=payload.get("parent_top_k"),
            repair_attempt=int(payload.get("repair_attempt", 0)),
            root=bool(payload.get("root", False)),
        )
        return {
            "ok": True,
            "decision": decision.to_dict(),
            "formula": "min(Kmax,max(Kcurrent+delta,ceil(K0*(1+lambda*q)*gamma^attempt)))",
        }


__all__ = ["AgentTool", "ChemEnzyAgentToolkit"]
