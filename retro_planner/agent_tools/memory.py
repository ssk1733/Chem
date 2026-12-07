"""Persistent, auditable memory for local retrosynthesis prediction and search."""

from __future__ import annotations

import json
import math
import os
import sqlite3
import threading
import uuid
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Sequence

from .models import ReactionCandidate


DEFAULT_MEMORY_PATH = Path(
    os.getenv("CHEMENZY_RETROSYNTHESIS_MEMORY")
    or Path.home() / ".cache" / "ChemEnzyRetroPlanner"
    / "retrosynthesis_memory.sqlite"
).expanduser()


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, default=str)


@dataclass(frozen=True)
class MemoryAdjustment:
    """One pre-search configuration decision derived from prior searches."""

    target_key: str
    previous_searches: int
    previous_successes: int
    previous_failures: int
    smoothed_failure_rate: float
    config_overrides: Mapping[str, Any]
    candidate_memory_enabled: bool
    reason: str

    def to_dict(self) -> Dict[str, Any]:
        value = asdict(self)
        value["smoothed_failure_rate"] = round(
            float(self.smoothed_failure_rate), 6
        )
        value["config_overrides"] = dict(self.config_overrides)
        return value


class RetrosynthesisMemory:
    """SQLite-backed memory shared by prediction and multistep search tools."""

    def __init__(self, path: Optional[str] = None):
        self.path = str(Path(path or DEFAULT_MEMORY_PATH).expanduser().resolve())
        Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._connection: Optional[sqlite3.Connection] = None
        self._active_search_id: Optional[str] = None
        self._initialize()

    def _connect(self) -> sqlite3.Connection:
        # A search can record thousands of candidate batches. Reusing one
        # lock-protected connection preserves the existing transaction boundary
        # of every `with` block without reopening SQLite for every prediction.
        if self._connection is None:
            connection = sqlite3.connect(
                self.path, timeout=30.0, check_same_thread=False
            )
            connection.row_factory = sqlite3.Row
            connection.execute("PRAGMA foreign_keys = ON")
            connection.execute("PRAGMA busy_timeout = 30000")
            # WAL + NORMAL preserves committed transactions while avoiding a full
            # filesystem sync for every candidate batch in long benchmark runs.
            connection.execute("PRAGMA synchronous = NORMAL")
            connection.execute("PRAGMA temp_store = MEMORY")
            self._connection = connection
        return self._connection

    @contextmanager
    def _connection_scope(self):
        """Serialize access without committing the active search transaction."""
        with self._lock:
            yield self._connect()

    def close(self) -> None:
        with self._lock:
            if self._connection is not None:
                self._connection.close()
                self._connection = None

    def _initialize(self) -> None:
        with self._connection_scope() as connection:
            connection.execute("PRAGMA journal_mode = WAL")
            connection.executescript(
                """
                CREATE TABLE IF NOT EXISTS search_runs (
                    search_id TEXT PRIMARY KEY,
                    created_at TEXT NOT NULL,
                    finished_at TEXT,
                    target_key TEXT NOT NULL,
                    target_query TEXT,
                    building_blocks_json TEXT NOT NULL,
                    algorithm TEXT NOT NULL,
                    status TEXT NOT NULL,
                    success INTEGER,
                    route_count INTEGER,
                    elapsed_seconds REAL,
                    config_before_json TEXT NOT NULL,
                    adjustment_json TEXT NOT NULL,
                    result_summary_json TEXT
                );
                CREATE INDEX IF NOT EXISTS idx_search_target
                    ON search_runs(target_key, status, success);

                CREATE TABLE IF NOT EXISTS prediction_runs (
                    prediction_id TEXT PRIMARY KEY,
                    created_at TEXT NOT NULL,
                    search_id TEXT,
                    target_key TEXT NOT NULL,
                    model TEXT NOT NULL,
                    requested_top_k INTEGER NOT NULL,
                    candidate_count INTEGER NOT NULL,
                    context_json TEXT NOT NULL,
                    FOREIGN KEY(search_id) REFERENCES search_runs(search_id)
                );
                CREATE INDEX IF NOT EXISTS idx_prediction_target
                    ON prediction_runs(target_key, created_at);
                CREATE INDEX IF NOT EXISTS idx_prediction_search
                    ON prediction_runs(search_id);

                CREATE TABLE IF NOT EXISTS prediction_candidates (
                    prediction_id TEXT NOT NULL,
                    target_key TEXT NOT NULL,
                    candidate_key TEXT NOT NULL,
                    position INTEGER NOT NULL,
                    score REAL,
                    source TEXT,
                    template TEXT,
                    payload_json TEXT NOT NULL,
                    PRIMARY KEY(prediction_id, candidate_key, position),
                    FOREIGN KEY(prediction_id)
                        REFERENCES prediction_runs(prediction_id)
                        ON DELETE CASCADE
                );
                CREATE INDEX IF NOT EXISTS idx_candidate_memory
                    ON prediction_candidates(target_key, candidate_key);

                CREATE TABLE IF NOT EXISTS successful_steps (
                    search_id TEXT NOT NULL,
                    target_key TEXT NOT NULL,
                    candidate_key TEXT NOT NULL,
                    template TEXT,
                    source TEXT,
                    route_rank INTEGER NOT NULL,
                    step_index INTEGER NOT NULL,
                    score REAL,
                    PRIMARY KEY(
                        search_id, candidate_key, route_rank, step_index
                    ),
                    FOREIGN KEY(search_id)
                        REFERENCES search_runs(search_id)
                        ON DELETE CASCADE
                );
                CREATE INDEX IF NOT EXISTS idx_successful_candidate
                    ON successful_steps(target_key, candidate_key);
                """
            )
            connection.commit()

    @staticmethod
    def candidate_key(
        target_key: str, precursor_keys: Sequence[str]
    ) -> str:
        return str(target_key) + "<-" + ".".join(sorted(map(str, precursor_keys)))

    @classmethod
    def reaction_candidate_key(cls, candidate: ReactionCandidate) -> str:
        return cls.candidate_key(
            candidate.target.key,
            [item.key for item in candidate.precursors],
        )

    def prepare_search(self, target_key: str, config: Any) -> MemoryAdjustment:
        """Return bounded configuration overrides based on exact-target history."""
        with self._connection_scope() as connection:
            row = connection.execute(
                """
                SELECT
                    COUNT(*) AS total,
                    COALESCE(SUM(CASE WHEN success = 1 THEN 1 ELSE 0 END), 0)
                        AS successes,
                    COALESCE(SUM(CASE WHEN success = 0 THEN 1 ELSE 0 END), 0)
                        AS failures
                FROM search_runs
                WHERE target_key = ? AND status = 'finished'
                """,
                (target_key,),
            ).fetchone()
        total = int(row["total"] or 0)
        successes = int(row["successes"] or 0)
        failures = int(row["failures"] or 0)
        failure_rate = (failures + 1.0) / (total + 2.0)
        minimum = int(getattr(config, "memory_min_observations", 1))
        overrides: Dict[str, Any] = {}
        reason = "no previous completed search for this target"
        if total >= minimum and failures:
            scale = int(getattr(config, "memory_top_k_increment", 10))
            confidence = min(1.0, total / max(1.0, minimum * 3.0))
            increment = max(1, math.ceil(scale * failure_rate * confidence))
            maximum = int(getattr(config, "memory_max_top_k", 50))
            current = int(config.model_top_k)
            model_maximum = (
                maximum - 1 if bool(config.local_repair_enabled) else maximum
            )
            widened = min(model_maximum, current + increment)
            if widened > current:
                overrides["model_top_k"] = widened
                overrides["candidate_beam_width"] = max(
                    int(config.candidate_beam_width), widened
                )
                if bool(config.local_repair_enabled):
                    overrides["local_repair_max_top_k"] = max(
                        int(config.local_repair_max_top_k),
                        min(maximum, widened + max(2, increment)),
                    )
                overrides["max_model_calls"] = int(config.max_model_calls) + max(
                    1, math.ceil(increment / 2)
                )
                reason = (
                    f"{failures}/{total} previous searches failed; "
                    f"model Top-k widened from {current} to {widened}"
                )
        elif total >= minimum:
            reason = "previous searches succeeded; preserve search width"
        return MemoryAdjustment(
            target_key=target_key,
            previous_searches=total,
            previous_successes=successes,
            previous_failures=failures,
            smoothed_failure_rate=failure_rate,
            config_overrides=overrides,
            candidate_memory_enabled=total >= minimum,
            reason=reason,
        )

    def begin_search(
        self,
        *,
        target_key: str,
        target_query: str,
        building_blocks: Sequence[str],
        algorithm: str,
        config_before: Mapping[str, Any],
        adjustment: Mapping[str, Any],
    ) -> str:
        search_id = "search_" + uuid.uuid4().hex
        with self._connection_scope() as connection:
            if connection.in_transaction:
                connection.rollback()
            connection.execute(
                """
                INSERT INTO search_runs(
                    search_id, created_at, target_key, target_query,
                    building_blocks_json, algorithm, status,
                    config_before_json, adjustment_json
                ) VALUES (?, ?, ?, ?, ?, ?, 'running', ?, ?)
                """,
                (
                    search_id,
                    _utc_now(),
                    target_key,
                    target_query,
                    _json(list(building_blocks)),
                    algorithm,
                    _json(dict(config_before)),
                    _json(dict(adjustment)),
                ),
            )
            self._active_search_id = search_id
        return search_id

    def record_candidates(
        self,
        *,
        target_key: str,
        candidates: Sequence[ReactionCandidate],
        requested_top_k: int,
        model: str,
        search_id: Optional[str] = None,
        context: Optional[Mapping[str, Any]] = None,
    ) -> str:
        prediction_id = "prediction_" + uuid.uuid4().hex
        created = _utc_now()
        rows = []
        for position, candidate in enumerate(candidates, 1):
            rows.append(
                (
                    prediction_id,
                    target_key,
                    self.reaction_candidate_key(candidate),
                    position,
                    candidate.step_score,
                    candidate.source,
                    candidate.template,
                    _json(candidate.to_dict()),
                )
            )
        with self._connection_scope() as connection:
            connection.execute(
                """
                INSERT INTO prediction_runs(
                    prediction_id, created_at, search_id, target_key, model,
                    requested_top_k, candidate_count, context_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    prediction_id,
                    created,
                    search_id,
                    target_key,
                    model,
                    int(requested_top_k),
                    len(candidates),
                    _json(dict(context or {})),
                ),
            )
            if rows:
                connection.executemany(
                    """
                    INSERT INTO prediction_candidates(
                        prediction_id, target_key, candidate_key, position,
                        score, source, template, payload_json
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    rows,
                )
            if search_id is None:
                connection.commit()
        return prediction_id

    def record_raw_prediction(
        self,
        *,
        target_key: str,
        predictions: Sequence[Mapping[str, Any]],
        requested_top_k: int,
        model: str,
        context: Optional[Mapping[str, Any]] = None,
    ) -> str:
        """Record a standalone single-step tool result."""
        prediction_id = "prediction_" + uuid.uuid4().hex
        rows = []
        for position, prediction in enumerate(predictions, 1):
            reactants = prediction.get("reactant_smiles")
            if not isinstance(reactants, (list, tuple)):
                reactants = [
                    item
                    for item in str(prediction.get("reactants") or "").split(".")
                    if item
                ]
            precursor_keys = [
                str(item)
                if str(item).startswith(("smi:", "id:"))
                else "smi:" + str(item)
                for item in reactants
            ]
            candidate_key = self.candidate_key(target_key, precursor_keys)
            score_value = prediction.get("step_score")
            if score_value is None:
                score_value = prediction.get("score", prediction.get("scores"))
            try:
                score = float(score_value) if score_value is not None else None
            except (TypeError, ValueError):
                score = None
            rows.append(
                (
                    prediction_id,
                    target_key,
                    candidate_key,
                    position,
                    score,
                    str(prediction.get("source") or "MODEL"),
                    str(
                        prediction.get("template")
                        or prediction.get("templates")
                        or ""
                    )
                    or None,
                    _json(dict(prediction)),
                )
            )
        with self._connection_scope() as connection:
            connection.execute(
                """
                INSERT INTO prediction_runs(
                    prediction_id, created_at, search_id, target_key, model,
                    requested_top_k, candidate_count, context_json
                ) VALUES (?, ?, NULL, ?, ?, ?, ?, ?)
                """,
                (
                    prediction_id,
                    _utc_now(),
                    target_key,
                    model,
                    int(requested_top_k),
                    len(predictions),
                    _json(dict(context or {})),
                ),
            )
            if rows:
                connection.executemany(
                    """
                    INSERT INTO prediction_candidates(
                        prediction_id, target_key, candidate_key, position,
                        score, source, template, payload_json
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    rows,
                )
            connection.commit()
        return prediction_id

    def candidate_biases(
        self,
        target_key: str,
        candidates: Sequence[ReactionCandidate],
        *,
        weight: float,
        minimum_observations: int,
    ) -> Dict[str, Dict[str, Any]]:
        keys = [self.reaction_candidate_key(candidate) for candidate in candidates]
        if not keys:
            return {}
        placeholders = ",".join("?" for _ in keys)
        parameters = [target_key, *keys]
        with self._connection_scope() as connection:
            seen_rows = connection.execute(
                f"""
                SELECT pc.candidate_key,
                       COUNT(DISTINCT pc.prediction_id) AS prediction_seen,
                       COUNT(DISTINCT pr.search_id) AS search_seen,
                       AVG(pc.position) AS mean_position
                FROM prediction_candidates pc
                JOIN prediction_runs pr
                  ON pr.prediction_id = pc.prediction_id
                WHERE pc.target_key = ?
                  AND pc.candidate_key IN ({placeholders})
                GROUP BY pc.candidate_key
                """,
                parameters,
            ).fetchall()
            success_rows = connection.execute(
                f"""
                SELECT candidate_key, COUNT(DISTINCT search_id) AS successes
                FROM successful_steps
                WHERE target_key = ?
                  AND candidate_key IN ({placeholders})
                GROUP BY candidate_key
                """,
                parameters,
            ).fetchall()
        search_seen = {
            str(row["candidate_key"]): int(row["search_seen"] or 0)
            for row in seen_rows
        }
        prediction_seen = {
            str(row["candidate_key"]): int(row["prediction_seen"] or 0)
            for row in seen_rows
        }
        mean_positions = {
            str(row["candidate_key"]): float(row["mean_position"] or 0.0)
            for row in seen_rows
        }
        successes = {
            str(row["candidate_key"]): int(row["successes"])
            for row in success_rows
        }
        result: Dict[str, Dict[str, Any]] = {}
        for key in keys:
            observations = search_seen.get(key, 0)
            prediction_observations = prediction_seen.get(key, 0)
            successful = successes.get(key, 0)
            if max(observations, prediction_observations) < minimum_observations:
                continue
            posterior = (successful + 1.0) / (observations + 2.0)
            outcome_confidence = min(
                1.0, observations / max(1.0, minimum_observations * 3.0)
            )
            outcome_bias = (
                float(weight)
                * (2.0 * posterior - 1.0)
                * outcome_confidence
            )
            mean_position = mean_positions.get(key, 0.0)
            prediction_confidence = min(
                1.0,
                prediction_observations
                / max(1.0, minimum_observations * 3.0),
            )
            rank_prior = (
                max(0.0, (11.0 - mean_position) / 10.0)
                if mean_position > 0
                else 0.0
            )
            familiarity_bias = (
                float(weight) * 0.20 * rank_prior * prediction_confidence
            )
            bias = outcome_bias + familiarity_bias
            result[key] = {
                "observations": observations,
                "prediction_observations": prediction_observations,
                "mean_position": round(mean_position, 6),
                "successful_searches": successful,
                "posterior_success": round(posterior, 6),
                "bias": bias,
            }
        return result

    def finish_search(self, search_id: str, result: Mapping[str, Any]) -> None:
        routes = list(result.get("routes") or ())
        stats = dict(result.get("stats") or {})
        summary = {
            "ok": bool(result.get("ok")),
            "route_count": len(routes),
            "termination_reason": stats.get("termination_reason"),
            "states_expanded": stats.get("states_expanded"),
            "model_calls": stats.get("model_calls"),
            "local_repair_attempts": stats.get("local_repair_attempts"),
        }
        successful_rows = []
        for route_rank, route in enumerate(routes, 1):
            for step_index, step in enumerate(route.get("steps") or (), 1):
                target = step.get("target") or {}
                target_key = str(target.get("key") or "")
                precursor_keys = [
                    str(item.get("key") or item.get("canonical_smiles") or "")
                    for item in step.get("precursors") or ()
                    if item.get("key") or item.get("canonical_smiles")
                ]
                if not target_key or not precursor_keys:
                    continue
                successful_rows.append(
                    (
                        search_id,
                        target_key,
                        self.candidate_key(target_key, precursor_keys),
                        step.get("template"),
                        step.get("provenance"),
                        route_rank,
                        step_index,
                        step.get("score"),
                    )
                )
        with self._connection_scope() as connection:
            connection.execute(
                """
                UPDATE search_runs
                SET finished_at = ?, status = 'finished', success = ?,
                    route_count = ?, elapsed_seconds = ?,
                    result_summary_json = ?
                WHERE search_id = ?
                """,
                (
                    _utc_now(),
                    1 if routes else 0,
                    len(routes),
                    stats.get("elapsed_seconds"),
                    _json(summary),
                    search_id,
                ),
            )
            if successful_rows:
                connection.executemany(
                    """
                    INSERT OR REPLACE INTO successful_steps(
                        search_id, target_key, candidate_key, template, source,
                        route_rank, step_index, score
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    successful_rows,
                )
            connection.commit()
            if self._active_search_id == search_id:
                self._active_search_id = None

    def recall(self, target_key: str, limit: int = 10) -> Dict[str, Any]:
        limit = max(1, min(int(limit), 100))
        with self._connection_scope() as connection:
            searches = connection.execute(
                """
                SELECT search_id, created_at, finished_at, algorithm, status,
                       success, route_count, elapsed_seconds, adjustment_json,
                       result_summary_json
                FROM search_runs
                WHERE target_key = ?
                ORDER BY created_at DESC
                LIMIT ?
                """,
                (target_key, limit),
            ).fetchall()
            candidates = connection.execute(
                """
                SELECT pc.candidate_key,
                       COUNT(DISTINCT pr.search_id) AS search_count,
                       AVG(pc.position) AS mean_position,
                       MAX(pc.score) AS best_score
                FROM prediction_candidates pc
                JOIN prediction_runs pr
                  ON pr.prediction_id = pc.prediction_id
                WHERE pc.target_key = ?
                GROUP BY pc.candidate_key
                ORDER BY search_count DESC, best_score DESC
                LIMIT ?
                """,
                (target_key, limit),
            ).fetchall()
        return {
            "target_key": target_key,
            "searches": [
                {
                    **{
                        key: row[key]
                        for key in (
                            "search_id",
                            "created_at",
                            "finished_at",
                            "algorithm",
                            "status",
                            "success",
                            "route_count",
                            "elapsed_seconds",
                        )
                    },
                    "adjustment": json.loads(row["adjustment_json"] or "{}"),
                    "result_summary": json.loads(
                        row["result_summary_json"] or "{}"
                    ),
                }
                for row in searches
            ],
            "frequent_candidates": [
                {
                    "candidate_key": row["candidate_key"],
                    "search_count": int(row["search_count"] or 0),
                    "mean_position": row["mean_position"],
                    "best_score": row["best_score"],
                }
                for row in candidates
            ],
        }

    def stats(self) -> Dict[str, Any]:
        with self._connection_scope() as connection:
            searches = connection.execute(
                """
                SELECT COUNT(*) AS total,
                       COALESCE(SUM(CASE WHEN status='finished' THEN 1 ELSE 0 END),0)
                           AS finished,
                       COALESCE(SUM(CASE WHEN success=1 THEN 1 ELSE 0 END),0)
                           AS successful
                FROM search_runs
                """
            ).fetchone()
            predictions = connection.execute(
                "SELECT COUNT(*) AS total FROM prediction_runs"
            ).fetchone()
            candidates = connection.execute(
                "SELECT COUNT(*) AS total FROM prediction_candidates"
            ).fetchone()
            targets = connection.execute(
                """
                SELECT COUNT(DISTINCT target_key) AS total
                FROM (
                    SELECT target_key FROM search_runs
                    UNION ALL
                    SELECT target_key FROM prediction_runs
                )
                """
            ).fetchone()
        return {
            "path": self.path,
            "searches": int(searches["total"] or 0),
            "finished_searches": int(searches["finished"] or 0),
            "successful_searches": int(searches["successful"] or 0),
            "prediction_runs": int(predictions["total"] or 0),
            "candidate_records": int(candidates["total"] or 0),
            "distinct_targets": int(targets["total"] or 0),
        }


__all__ = [
    "DEFAULT_MEMORY_PATH",
    "MemoryAdjustment",
    "RetrosynthesisMemory",
]
