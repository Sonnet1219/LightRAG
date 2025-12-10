from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, List, Dict, Tuple

from lightrag.base import BaseGraphStorage
from lightrag.scorers.heuristic_triple_scorer import (
    Triple,
    ScoredTriple,
    score_triples,
)
from lightrag.utils import logger


@dataclass
class CandidateTriple:
    triple: Triple
    edge_props: dict = field(default_factory=dict)


async def _collect_candidate_pairs(
    knowledge_graph_inst: BaseGraphStorage,
    topics: list[str],
    hops: int,
    cap_nodes: int = 2000,
    cap_edges: int = 5000,
) -> tuple[list[CandidateTriple], dict[str, int]]:
    """
    Collect incident edges around topics using a capped multi-hop BFS.
    Returns candidate triples and node->min_hop distance map.
    """
    visited = set()
    frontier = list(topics)
    node_min_hop: dict[str, int] = {}

    for topic in topics:
        visited.add(topic)
        node_min_hop[topic] = 0

    all_pairs: set[tuple[str, str]] = set()

    for hop in range(hops):
        if not frontier:
            break

        next_frontier: list[str] = []
        batch_edges = await knowledge_graph_inst.get_nodes_edges_batch(frontier)

        for node in frontier:
            edges = batch_edges.get(node, []) or []
            for edge in edges:
                src, tgt = edge
                # Maintain original direction where available
                all_pairs.add((src, tgt))
                for neighbor in (src, tgt):
                    if neighbor not in visited and len(visited) < cap_nodes:
                        visited.add(neighbor)
                        node_min_hop[neighbor] = hop + 1
                        next_frontier.append(neighbor)

            if len(all_pairs) >= cap_edges:
                logger.warning(
                    f"[subgraph] Edge cap reached at hop {hop+1}: {len(all_pairs)} edges"
                )
                break

        frontier = next_frontier
        if len(all_pairs) >= cap_edges:
            break

    # Fetch edge properties in batch
    edge_dicts = [{"src": src, "tgt": tgt} for src, tgt in all_pairs]
    edge_props_dict = await knowledge_graph_inst.get_edges_batch(edge_dicts)

    candidates: list[CandidateTriple] = []
    for src, tgt in all_pairs:
        edge_props = edge_props_dict.get((src, tgt))
        if edge_props is None:
            # Try reversed direction for undirected storages
            edge_props = edge_props_dict.get((tgt, src), {})
        relation_text = edge_props.get("keywords") or edge_props.get("description") or ""
        candidates.append(
            CandidateTriple(
                triple=Triple(h=src, r=relation_text, t=tgt),
                edge_props=edge_props,
            )
        )

    logger.info(
        f"[subgraph] Collected {len(candidates)} candidate triples from {len(visited)} nodes within {hops} hops"
    )
    return candidates, node_min_hop


async def retrieve_subgraph_triples(
    query: str,
    topics: list[str],
    knowledge_graph_inst: BaseGraphStorage,
    hops: int,
    top_k: int,
    alpha: float,
    beta: float,
    embedding_func,
    cap_nodes: int = 2000,
    cap_edges: int = 5000,
) -> list[ScoredTriple]:
    """
    Retrieve and score triples around topics using semantic + structural heuristics.
    """
    if not topics:
        logger.warning("[subgraph] No topics provided; skip subgraph retrieval")
        return []

    candidates, node_min_hop = await _collect_candidate_pairs(
        knowledge_graph_inst, topics, hops, cap_nodes=cap_nodes, cap_edges=cap_edges
    )

    triples = [c.triple for c in candidates]
    scored = await score_triples(
        query=query,
        triples=triples,
        topics=topics,
        node_min_hop=node_min_hop,
        hops=hops,
        alpha=alpha,
        beta=beta,
        embedding_func=embedding_func,
    )

    if not scored:
        logger.info("[subgraph] No scored triples produced")
        return []

    # Deduplicate by unordered node pair + normalized relation to avoid mirrored duplicates
    deduped: list[ScoredTriple] = []
    seen: set[tuple[tuple[str, str], str]] = set()
    for st in scored:
        rel_norm = (st.triple.r or "").strip().lower()
        key = (tuple(sorted([st.triple.h, st.triple.t])), rel_norm)
        if key in seen:
            continue
        seen.add(key)
        deduped.append(st)

    scored = deduped[:top_k]

    top_preview = ", ".join(
        f"({st.triple.h}, {st.triple.r}, {st.triple.t})={st.score:.3f}"
        for st in scored[:5]
    )
    logger.info(
        f"[subgraph] Top {min(len(scored),5)} triples: {top_preview if top_preview else 'n/a'}"
    )
    return scored
