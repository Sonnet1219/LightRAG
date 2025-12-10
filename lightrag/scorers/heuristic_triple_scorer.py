from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Dict, Callable

from lightrag.utils import logger


@dataclass
class Triple:
    h: str
    r: str
    t: str
    meta: dict = field(default_factory=dict)


@dataclass
class ScoredTriple:
    triple: Triple
    score_sem: float
    score_struct: float
    score: float
    meta: dict = field(default_factory=dict)


def triple_to_text(triple: Triple) -> str:
    relation = triple.r if triple.r else ""
    return f"{triple.h} {relation} {triple.t}".strip()


def _cosine(u: list[float], v: list[float]) -> float:
    # Handle numpy arrays and plain lists; avoid ambiguous truth-value checks
    if u is None or v is None:
        return 0.0
    try:
        len_u, len_v = len(u), len(v)
    except Exception:
        return 0.0
    if len_u == 0 or len_v == 0 or len_u != len_v:
        return 0.0
    dot = sum(a * b for a, b in zip(u, v))
    norm_u = sum(a * a for a in u) ** 0.5
    norm_v = sum(b * b for b in v) ** 0.5
    if norm_u == 0 or norm_v == 0:
        return 0.0
    return dot / (norm_u * norm_v)


async def score_triples(
    query: str,
    triples: List[Triple],
    topics: List[str],
    node_min_hop: Dict[str, int],
    hops: int,
    alpha: float,
    beta: float,
    embedding_func: Callable[[list[str]], object],
    embedding_cache: dict | None = None,
) -> List[ScoredTriple]:
    """
    Score triples with semantic + structural signals.
    """
    if not triples:
        return []

    if embedding_cache is None:
        embedding_cache = {}

    try:
        query_embeds = await embedding_func([query])
        query_emb = query_embeds[0] if query_embeds is not None and len(query_embeds) > 0 else None
    except Exception as e:
        logger.warning(f"[subgraph] Query embedding failed: {e}")
        query_emb = None

    # Build embedding list with cache
    missing_texts = []
    for triple in triples:
        text = triple_to_text(triple)
        if text not in embedding_cache:
            missing_texts.append(text)

    if missing_texts:
        try:
            embeds = await embedding_func(missing_texts)
            for text, emb in zip(missing_texts, embeds):
                embedding_cache[text] = emb
        except Exception as e:
            logger.warning(f"[subgraph] Triple embedding failed: {e}")

    scored: list[ScoredTriple] = []
    max_penalty = -(hops + 1) * 2
    for triple in triples:
        text = triple_to_text(triple)
        tr_emb = embedding_cache.get(text)
        score_sem = (
            _cosine(query_emb, tr_emb)
            if query_emb is not None and tr_emb is not None
            else 0.0
        )

        d_h = node_min_hop.get(triple.h, hops + 1)
        d_t = node_min_hop.get(triple.t, hops + 1)
        score_struct = -(d_h + d_t)
        score_struct = max(score_struct, max_penalty)

        score = alpha * score_sem + beta * score_struct
        scored.append(
            ScoredTriple(
                triple=triple,
                score_sem=score_sem,
                score_struct=score_struct,
                score=score,
                meta={"d_h": d_h, "d_t": d_t, "topics": topics},
            )
        )

    scored.sort(key=lambda x: x.score, reverse=True)
    return scored
