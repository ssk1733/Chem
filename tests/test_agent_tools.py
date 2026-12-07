import tempfile
import unittest
from pathlib import Path

from retro_planner.agent_tools.enhancements import SearchEnhancementController
from retro_planner.agent_tools.hybrid_expansion import HybridExpansionTool
from retro_planner.agent_tools.local_repair import DynamicTopKPolicy
from retro_planner.agent_tools.toolkit import ChemEnzyAgentToolkit
from retro_planner.search_frame.mcts_star.molmcts_star import mol_planner


class FakeOneStep:
    def __init__(self):
        self.calls = []

    def run(self, target, topk=None):
        topk = int(topk or 2)
        self.calls.append((target, topk))
        if target == "A":
            return {"reactants": ["B"], "scores": [0.9], "template": ["A>>B"]}
        if target == "B":
            reactants = ["X"]
            scores = [0.8]
            templates = ["B>>X"]
            if topk >= 3:
                reactants.append("D")
                scores.append(0.7)
                templates.append("B>>D")
            return {"reactants": reactants, "scores": scores, "template": templates}
        return None


class AgentToolsTest(unittest.TestCase):
    def test_formula_matches_rank_example(self):
        decision = DynamicTopKPolicy(base_top_k=10, max_top_k=50).decide(
            current_top_k=10, parent_rank=8, parent_top_k=10
        )
        self.assertEqual(decision.next_top_k, 18)

    def test_memory_changes_the_next_search_before_prediction(self):
        with tempfile.TemporaryDirectory() as directory:
            controller = SearchEnhancementController(
                FakeOneStep(),
                base_top_k=2,
                memory_enabled=True,
                memory_path=str(Path(directory) / "memory.sqlite"),
                local_repair_enabled=True,
                local_repair_max_top_k=10,
            )
            self.assertEqual(controller.begin("failed-target"), 2)
            controller.finish(False, (None, 0, None, float("inf")))
            widened = controller.begin("failed-target")
            self.assertGreater(widened, 2)
            controller.finish(False, (None, 0, None, float("inf")))

    def test_repair_memory_and_tool_invocation(self):
        with tempfile.TemporaryDirectory() as directory:
            backend = FakeOneStep()
            controller = SearchEnhancementController(
                backend,
                base_top_k=2,
                memory_enabled=True,
                memory_path=str(Path(directory) / "memory.sqlite"),
                local_repair_enabled=True,
                local_repair_max_top_k=5,
                local_repair_min_increment=1,
                local_repair_max_attempts_per_node=1,
                local_repair_max_total_repairs=5,
            )
            initial = controller.begin("A")
            success, message = mol_planner(
                target_mol="A",
                target_mol_id=0,
                starting_mols={"D"},
                expand_fn=lambda mol, topk=None: controller.predict(mol, topk),
                iterations=10,
                max_depth=5,
                value_fn=lambda _: 0.0,
                keep_search=False,
                expansion_topk=initial,
                repair_policy=controller.repair_policy,
                repair_max_attempts_per_node=1,
                repair_max_total_repairs=5,
                repair_event_callback=controller.record_repair_event,
            )
            metadata = controller.finish(success, message)
            self.assertTrue(success)
            self.assertTrue(any(mol == "B" and topk >= 3 for mol, topk in backend.calls))
            self.assertGreaterEqual(len(metadata["local_repair"]["events"]), 1)
            self.assertEqual(controller.memory.stats()["finished_searches"], 1)

            class FakePlanner:
                pass
            planner = FakePlanner()
            def plan_handle():
                return None
            plan_handle.enhancement_controller = controller
            planner.plan_handle = plan_handle
            toolkit = ChemEnzyAgentToolkit(planner)
            repair = toolkit.invoke(
                "ChemEnzyLocalRepair",
                {"current_top_k": 2, "parent_rank": 2, "parent_top_k": 2},
            )
            self.assertTrue(repair["ok"])
            stats = toolkit.invoke("ChemEnzyRetrosynthesisMemory", {"action": "stats"})
            self.assertEqual(stats["memory"]["finished_searches"], 1)

    def test_packaged_database_fuses_with_model_and_drives_mcts(self):
        target = "CC(=O)C(=O)O"
        database_only_precursor = "CC(O)(CC(=O)C(=O)O)C(=O)O"

        class MatchingModel:
            def run(self, molecule, topk=None):
                self.last_top_k = int(topk or 1)
                return {
                    "reactants": [database_only_precursor, "CC"],
                    "scores": [0.60, 0.55],
                    "template": ["MODEL_MATCH", "MODEL_ONLY"],
                }

        model = MatchingModel()
        hybrid = HybridExpansionTool(
            model,
            starting_mols={database_only_precursor},
            database_top_k=5,
            candidate_beam_width=4,
        )
        candidates = hybrid.run(target, topk=5)
        self.assertIn("BOTH", candidates["sources"])
        both_index = candidates["sources"].index("BOTH")
        self.assertTrue(candidates["database_reaction_ids"][both_index])

        # A larger repair request must not be clipped by the default beam.
        widened = hybrid.run(target, topk=10)
        self.assertEqual(model.last_top_k, 10)
        self.assertGreater(len(widened["reactants"]), 4)

        controller = SearchEnhancementController(hybrid, base_top_k=5)
        initial = controller.begin(target)
        success, message = mol_planner(
            target_mol=target,
            target_mol_id=0,
            starting_mols={database_only_precursor},
            expand_fn=lambda mol, topk=None: controller.predict(mol, topk),
            iterations=5,
            max_depth=3,
            value_fn=lambda _: 0.0,
            keep_search=False,
            expansion_topk=initial,
            source_aware_selection=True,
            mcts_random_seed=100,
        )
        metadata = controller.finish(success, message)
        self.assertTrue(success)
        route = message[0]
        self.assertEqual(route.sources[0], "BOTH")
        self.assertTrue(route.database_reaction_ids[0])
        self.assertGreater(metadata["candidate_sources"]["BOTH"], 0)


if __name__ == "__main__":
    unittest.main()
