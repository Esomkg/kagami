"""LLM query rewriting for text search.

SigLIP matches what a frame looks like, so conversational queries ("that sad show where the girl is a ghost")
score poorly. The LLM turns a query into a few short visual descriptions; the original query and the rewrites
are embedded and averaged (original weight 1, rewrites 1 in total), so a bad rewrite can't take over.
"""

from __future__ import annotations

import numpy as np

from kagami.config import settings
from kagami.embeddings import Embedder, l2_normalize
from kagami.llm import LLMGuard, parse_json

# v2 beat v1's "1-{n} phrases" prompt on both eval sets (evals/reports/llm.md): several generic phrases dilute
# the query, one specific image sharpens it. It may also reply [] when the query already describes an image.
SYSTEM = (
    "You help a search engine that matches text against anime key art and trailer frames. "
    "If the request already describes what an image shows, reply []. Otherwise reply with only a JSON array "
    "holding one short English phrase (at most 12 words) describing the single most recognisable image from "
    "a matching anime: who is in it, what they wear or hold, and where. No titles, no moods, no plot."
)
PROMPT_VERSION = "v2"


def rewrite(guard: LLMGuard, query: str, client_ip: str = "", n: int | None = None) -> list[str]:
    n = n or settings.rewrite_max_queries
    q = " ".join(query.split())
    reply = guard.call(f"rewrite:{PROMPT_VERSION}:{n}:{q.lower()}", SYSTEM.format(n=n), q, 120, client_ip)
    if reply is None:
        return []
    parsed = parse_json(reply)
    if not isinstance(parsed, list):
        return []
    out, seen = [], {q.lower()}
    for item in parsed:
        if isinstance(item, str) and (phrase := " ".join(item.split())[:120]) and phrase.lower() not in seen:
            seen.add(phrase.lower())
            out.append(phrase)
    return out[:n]


def fused_vector(
    embedder: Embedder, query: str, rewrites: list[str], template: str = "{q}", weight: float | None = None
) -> np.ndarray:
    """Query embedding plus `weight` x the mean rewrite embedding: the typed words always count most."""
    weight = settings.rewrite_weight if weight is None else weight
    vecs = embedder.embed_texts([template.format(q=t) for t in [query, *rewrites]])
    if not rewrites:
        return vecs[0]
    return l2_normalize((vecs[0] + weight * vecs[1:].mean(0))[None, :])[0]
