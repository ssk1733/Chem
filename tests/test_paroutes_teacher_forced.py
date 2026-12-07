from __future__ import annotations

import importlib.util
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "benchmark_paroutes_teacher_forced.py"
SPEC = importlib.util.spec_from_file_location("paroutes_teacher_forced", SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(MODULE)


class FakeTool:
    local_repair_enabled = False
    repair_max_attempts = 0

    def __init__(self, predictions):
        self.predictions = predictions

    def begin_case(self, target):
        return 10

    def predict(self, target, top_k):
        return {
            "predictions": [
                {
                    "position": rank,
                    "canonical_precursor_key": MODULE.precursor_key([reactants]),
                    "score": 1.0 / rank,
                    "source": "MODEL",
                }
                for rank, reactants in enumerate(
                    self.predictions[target][:top_k], 1
                )
            ]
        }

    def record_hit(self, step, candidate):
        pass

    def finish_case(self, success):
        return {}


def reference():
    return {
        "benchmark_id": "case-1",
        "split": "n1",
        "target_smiles": "CCO",
        "steps": [
            {"product_smiles": "CCO", "precursor_smiles": ["CC", "O"]},
            {"product_smiles": "CC", "precursor_smiles": ["C", "C"]},
            {"product_smiles": "C", "precursor_smiles": ["[H][H]"]},
        ],
    }


def test_route_topk_requires_every_step_and_multiset_matching():
    tool = FakeTool(
        {"CCO": ["N", "O.CC"], "CC": ["C.C"], "C": ["[H][H]"]}
    )
    result = MODULE.evaluate_reference_case(tool, reference())
    assert result["adaptive_complete_reference_path"] is True
    assert result["route_top_k_hits"] == {
        "1": False, "3": True, "5": True, "10": True
    }


def test_first_miss_stops_later_steps():
    tool = FakeTool(
        {"CCO": ["N"], "CC": ["C.C"], "C": ["[H][H]"]}
    )
    result = MODULE.evaluate_reference_case(tool, reference())
    assert result["attempted_step_count"] == 1
    assert result["unattempted_after_miss"] == 2
    assert not any(result["route_top_k_hits"].values())
