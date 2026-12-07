import logging
import math
import os
import random
import time
from copy import deepcopy

import numpy as np
from tqdm import tqdm

from retro_planner.search_frame.mcts_star.mol_tree import MolTree


def _call_expand(expand_fn, molecule, top_k):
    try:
        return expand_fn(molecule, topk=int(top_k))
    except TypeError as exc:
        # Backward compatibility for third-party expansion functions that only
        # implement ``fn(smiles)``. Do not hide unrelated TypeErrors.
        if "topk" not in str(exc):
            raise
        return expand_fn(molecule)


def _unpack_result(result):
    if result is None or not result.get("scores"):
        return None
    reactants = list(result.get("reactants") or ())
    scores = list(result.get("scores") or ())
    if not reactants or len(reactants) != len(scores):
        return None
    costs = result.get("costs")
    if costs is None:
        costs = 0.0 - np.log(np.clip(np.asarray(scores, dtype=float), 1e-3, 1.0))
    else:
        costs = np.asarray(costs, dtype=float)
    templates = result.get("templates", result.get("template"))
    templates = list(templates or (None for _ in scores))
    if len(templates) < len(scores):
        templates.extend([None] * (len(scores) - len(templates)))
    reactant_lists = [list(set(value.split("."))) for value in reactants]
    count = len(scores)
    sources = list(result.get("sources") or ["MODEL"] * count)
    source_ranks = list(result.get("source_ranks") or range(1, count + 1))
    source_top_ks = list(result.get("source_top_ks") or [count] * count)
    database_ids = list(result.get("database_reaction_ids") or [()] * count)
    metadata = list(result.get("candidate_metadata") or [{}] * count)
    return (
        reactant_lists, costs, templates, sources, source_ranks,
        source_top_ks, scores, database_ids, metadata,
    )


def _repair_from_node(
    mol_tree,
    failed_node,
    expand_fn,
    max_depth,
    repair_policy,
    repair_state,
    max_attempts_per_node,
    max_total_repairs,
    repair_root,
    event_callback,
):
    """Try the deepest failed OR node, then climb molecule ancestors."""
    if repair_policy is None or repair_state["attempts"] >= max_total_repairs:
        return None
    current = failed_node
    visited = set()
    while current is not None and id(current) not in visited:
        visited.add(id(current))
        is_root = current.parent is None
        if (not is_root or repair_root) and not current.is_known:
            if current.repair_attempts < max_attempts_per_node and not current.repair_exhausted:
                decision = repair_policy.decide(
                    current_top_k=current.expansion_top_k or repair_policy.base_top_k,
                    parent_rank=current.incoming_candidate_rank,
                    parent_top_k=current.incoming_parent_top_k,
                    repair_attempt=current.repair_attempts,
                    root=is_root,
                )
                if decision.next_top_k > (current.expansion_top_k or repair_policy.base_top_k):
                    current.repair_attempts += 1
                    repair_state["attempts"] += 1
                    result = None
                    error = None
                    try:
                        result = _call_expand(expand_fn, current.mol, decision.next_top_k)
                    except Exception as exc:  # model failures are auditable search failures
                        error = str(exc)
                    unpacked = _unpack_result(result)
                    before = len(current.children)
                    if unpacked is not None:
                        (reactants, costs, templates, sources, source_ranks,
                         source_top_ks, priors, database_ids, metadata) = unpacked
                        if current.open:
                            mol_tree.expand(
                                current,
                                reactants,
                                costs,
                                templates,
                                max_depth=max_depth,
                                expansion_top_k=decision.next_top_k,
                                sources=sources, source_ranks=source_ranks,
                                source_top_ks=source_top_ks, priors=priors,
                                database_reaction_ids=database_ids,
                                candidate_metadata=metadata,
                            )
                            added = len(current.children) - before
                        else:
                            added = mol_tree.widen(
                                current,
                                reactants,
                                costs,
                                templates,
                                expansion_top_k=decision.next_top_k,
                                sources=sources, source_ranks=source_ranks,
                                source_top_ks=source_top_ks, priors=priors,
                                database_reaction_ids=database_ids,
                                candidate_metadata=metadata,
                            )
                    else:
                        added = 0
                        current.expansion_top_k = decision.next_top_k
                    current.repair_exhausted = (
                        current.repair_attempts >= max_attempts_per_node
                        or decision.next_top_k >= repair_policy.max_top_k
                    )
                    event = {
                        **decision.to_dict(),
                        "molecule": current.mol,
                        "depth": current.depth,
                        "root_repair": is_root,
                        "added_candidates": int(added),
                        "error": error,
                    }
                    repair_state["events"].append(event)
                    if event_callback is not None:
                        event_callback(event)
                    if added:
                        repair_state["successes"] += 1
                        return current
                    repair_state["ancestors_climbed"] += 1
                    if repair_state["attempts"] >= max_total_repairs:
                        break
            else:
                repair_state["ancestors_climbed"] += 1
        if current.parent is None:
            current = None
        else:
            # molecule <- reaction AND node <- previous molecule OR node
            current = current.parent.parent
    return None


def mol_planner(
    target_mol,
    target_mol_id,
    starting_mols,
    expand_fn,
    iterations,
    max_depth=10,
    viz=False,
    exclude_target=True,
    viz_dir=None,
    value_fn=lambda x: 0,
    keep_search=False,
    expansion_topk=10,
    repair_policy=None,
    repair_max_attempts_per_node=1,
    repair_max_total_repairs=10,
    repair_root=True,
    repair_event_callback=None,
    source_aware_selection=False,
    mcts_exploration_constant=1.4,
    mcts_epsilon=0.10,
    mcts_random_seed=100,
):
    t0 = time.time()
    exclude_flag = False
    starting_mols = deepcopy(starting_mols)
    if exclude_target and target_mol in starting_mols:
        exclude_flag = True
        print("Exclude %s from buyable set." % target_mol)
        starting_mols.discard(target_mol)
    mol_tree = MolTree(
        target_mol=target_mol,
        known_mols=starting_mols,
        value_fn=value_fn,
        max_depth=max_depth,
    )
    repair_state = {
        "attempts": 0,
        "successes": 0,
        "ancestors_climbed": 0,
        "events": [],
        "source_selections": {"MODEL": 0, "DATABASE": 0, "BOTH": 0},
    }
    rng = random.Random(int(mcts_random_seed))

    i = -1
    first_succ_time = np.inf
    if not mol_tree.succ:
        for i in tqdm(range(iterations)):
            open_nodes = [node for node in mol_tree.mol_nodes if node.open]
            values = np.asarray([node.v_target() for node in open_nodes])
            if not open_nodes or np.min(values) == np.inf:
                failed = sorted(
                    (node for node in mol_tree.mol_nodes if not node.succ and not node.is_known),
                    key=lambda node: node.depth,
                    reverse=True,
                )
                repaired = None
                for node in failed:
                    repaired = _repair_from_node(
                        mol_tree,
                        node,
                        expand_fn,
                        max_depth,
                        repair_policy,
                        repair_state,
                        repair_max_attempts_per_node,
                        repair_max_total_repairs,
                        repair_root,
                        repair_event_callback,
                    )
                    if repaired is not None:
                        break
                if repaired is not None:
                    continue
                logging.info("No open nodes!")
                break

            mol_tree.search_status = float(np.min(values))
            if source_aware_selection and rng.random() < float(mcts_epsilon):
                m_next = rng.choice(open_nodes)
            elif source_aware_selection:
                total_visits = sum(node.selection_visits for node in mol_tree.mol_nodes)

                def source_ucb_cost(node):
                    exploration = float(mcts_exploration_constant) * math.sqrt(
                        math.log(total_visits + 2.0) / (node.selection_visits + 1.0))
                    prior_bonus = float(node.incoming_prior or 0.0) / (
                        node.selection_visits + 1.0)
                    return (
                        float(node.v_target()) - exploration - prior_bonus,
                        -float(node.incoming_prior or 0.0),
                        str(node.incoming_source or "MODEL"),
                        node.id,
                    )

                m_next = min(open_nodes, key=source_ucb_cost)
            else:
                m_next = open_nodes[int(np.argmin(values))]
            m_next.selection_visits += 1
            selected_source = str(m_next.incoming_source or "MODEL")
            repair_state["source_selections"].setdefault(selected_source, 0)
            repair_state["source_selections"][selected_source] += 1
            assert m_next.open
            try:
                result = _call_expand(expand_fn, m_next.mol, expansion_topk)
            except Exception as exc:
                logging.warning("Expansion failed for %s: %s", m_next.mol, exc)
                result = None
            unpacked = _unpack_result(result)

            if unpacked is None:
                repaired = _repair_from_node(
                    mol_tree,
                    m_next,
                    expand_fn,
                    max_depth,
                    repair_policy,
                    repair_state,
                    repair_max_attempts_per_node,
                    repair_max_total_repairs,
                    repair_root,
                    repair_event_callback,
                )
                if repaired is None and m_next.open:
                    mol_tree.expand(m_next, None, None, None)
                    logging.info("Expansion fails on %s!", m_next.mol)
                continue

            (reactants, costs, templates, sources, source_ranks,
             source_top_ks, priors, database_ids, metadata) = unpacked
            succ, _ = mol_tree.expand(
                m_next,
                reactants,
                costs,
                templates,
                max_depth=max_depth,
                expansion_top_k=expansion_topk,
                sources=sources, source_ranks=source_ranks,
                source_top_ks=source_top_ks, priors=priors,
                database_reaction_ids=database_ids,
                candidate_metadata=metadata,
            )
            if not m_next.children:
                _repair_from_node(
                    mol_tree,
                    m_next,
                    expand_fn,
                    max_depth,
                    repair_policy,
                    repair_state,
                    repair_max_attempts_per_node,
                    repair_max_total_repairs,
                    repair_root,
                    repair_event_callback,
                )

            if succ:
                if not keep_search:
                    logging.info("Synthesis route found!")
                    break
                if first_succ_time == np.inf:
                    first_succ_time = time.time() - t0

            current_depth = m_next.depth
            rollout_depth = current_depth
            rollout_succ = False
            while (
                not m_next.is_terminal()
                and not rollout_succ
                and rollout_depth - current_depth < 6
            ):
                grandchild = mol_tree._select_promising_grandchild(m_next)
                if grandchild is None:
                    break
                if grandchild.go_back:
                    m_next = grandchild
                    continue
                succ, grandchild_succ = mol_tree.rollout(
                    grandchild,
                    expand_fn=expand_fn,
                    max_depth=max_depth,
                    expansion_top_k=expansion_topk,
                )
                if not grandchild.children and not grandchild.succ:
                    _repair_from_node(
                        mol_tree,
                        grandchild,
                        expand_fn,
                        max_depth,
                        repair_policy,
                        repair_state,
                        repair_max_attempts_per_node,
                        repair_max_total_repairs,
                        repair_root,
                        repair_event_callback,
                    )
                rollout_depth = grandchild.depth
                m_next = grandchild
                rollout_succ = succ if not keep_search else grandchild_succ

            if mol_tree.root.succ_value <= mol_tree.search_status and not keep_search:
                break

        if not keep_search:
            logging.info(
                "Final search status | success value | iter: %s | %s | %d",
                str(mol_tree.search_status),
                str(mol_tree.root.succ_value),
                i + 1,
            )
        else:
            logging.info("Final search status | iter: %s | %d", str(mol_tree.search_status), i + 1)

    best_route = None
    all_routes = None
    if mol_tree.succ:
        best_route = mol_tree.get_best_route()
        all_routes = mol_tree.extract_all_succ_routes()
        assert best_route is not None

    if viz:
        if not os.path.exists(viz_dir):
            os.makedirs(viz_dir)
        if mol_tree.succ:
            suffix = "route_optimal" if best_route.optimal else "route"
            best_route.viz_route("%s/mol_%d_%s" % (viz_dir, target_mol_id, suffix))
        mol_tree.viz_search_tree("%s/mol_%d_search_tree" % (viz_dir, target_mol_id))

    if exclude_flag:
        starting_mols.add(target_mol)
    mol_tree.repair_stats = repair_state
    return mol_tree.succ, (best_route, i + 1, all_routes, first_succ_time)
