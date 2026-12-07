# Local database, memory, and repair tools

ChemEnzyRetroPlanner now contains self-contained tools under
`retro_planner.agent_tools`; they do not import ChemCrow and do not require an
LLM or remote API.

## Enable automatic search integration

Set these values before constructing `RSPlanner` (or add them to
`retro_planner/config/config.yaml`):

```python
config.update({
    # GraphFP/DMPNNFP and the local database are queried synchronously.
    "database_enabled": True,
    "database_path": None,  # packaged retro_planner/data/enzyme_retro.db
    "database_top_k": 20,
    "hybrid_candidate_beam_width": 40,
    "source_aware_selection": True,
    "mcts_exploration_constant": 1.4,
    "mcts_epsilon": 0.10,
    "memory_enabled": True,
    "memory_path": "/root/.cache/ChemEnzyRetroPlanner/memory.sqlite",
    "memory_candidate_weight": 0.10,
    "memory_min_observations": 1,
    "memory_top_k_increment": 10,
    "memory_max_top_k": 50,
    "local_repair_enabled": True,
    "local_repair_max_top_k": 100,
    "local_repair_rank_scale": 1.0,
    "local_repair_retry_growth": 1.5,
    "local_repair_min_increment": 2,
    "local_repair_max_attempts_per_node": 1,
    "local_repair_max_total_repairs": 10,
    "local_repair_root": True,

})
```

The database is opened read-only. MODEL and DATABASE candidates retain separate
provenance, while an exact canonical precursor-set match is fused as `BOTH`
with a consensus bonus. Candidate costs include available database support,
EC evidence, structure overlap/similarity, stock progress, and reaction
direction. MCTS* uses an epsilon/UCB-style source-aware term based on candidate
prior and visit count. With `database_enabled: false`, selection falls back to
the original ChemEnzy behavior.

After the normal `select_stock`, `select_one_step_model`, and `prepare_plan`
calls, planning automatically records predictions and search outcomes. A failed
path is repaired from its deepest failed molecule toward the root. The widening
formula is:

```text
q = (parent_rank - 1) / (parent_top_k - 1)
K_next = min(K_max,
             max(K_current + delta,
                 ceil(K0 * (1 + rank_scale*q) * retry_growth^attempt)))
```

For the example `K0=10`, `parent_rank=8`, `parent_top_k=10`, the first repair
uses `K_next=18`.

## Agent-callable tools

```python
toolkit = planner.get_agent_tools()  # call after planner.prepare_plan(...)

result = toolkit.invoke(
    "ChemEnzyRetrosynthesisSearch",
    {"target_smiles": "CC(=O)Oc1ccccc1C(=O)O"},
)

memory = toolkit.invoke(
    "ChemEnzyRetrosynthesisMemory",
    {"action": "recall", "target_smiles": "CC(=O)Oc1ccccc1C(=O)O"},
)

database = toolkit.invoke(
    "ChemEnzyLocalDatabase",
    {"target_smiles": "CC(=O)C(=O)O", "top_k": 20},
)

repair = toolkit.invoke(
    "ChemEnzyLocalRepair",
    {"current_top_k": 10, "parent_rank": 8, "parent_top_k": 10},
)
```

Each object in `toolkit.tools` provides `name`, `description`, `invoke(dict)`,
and `run(json_string)`. This makes the registry usable by an external Ollama,
LangChain, or other agent loop without adding that framework as a dependency.
The same calls are available as `planner.invoke_agent_tool(name, payload)`.

The default memory file is
`~/.cache/ChemEnzyRetroPlanner/retrosynthesis_memory.sqlite`; override it with
`memory_path` or `CHEMENZY_RETROSYNTHESIS_MEMORY`. For benchmark fairness, use a
new database for each split or test cases in prequential order (predict first,
then update memory) so future labels cannot leak into earlier cases.

## Resumable benchmarks

Use a separate output directory for each ablation:

```text
DB only:          --database
DB + repair:      --database --local-repair
DB + memory:      --database --memory
DB + both:        --database --memory --local-repair
Original baseline: no feature flags
```

Run `benchmark_paroutes.py` for n1/n5 and `benchmark_uspto190.py` for the 190
targets. Both write every case to JSONL and continuously update a summary JSON.
