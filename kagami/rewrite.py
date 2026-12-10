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

SYSTEM = (
    "You turn anime search requests into what a single frame from a matching anime would show. "
    "Reply with only a JSON array of 1 to {n} short English phrases (at most 12 words each), each describing "
    "concrete visual content: characters, objects, setting, action. No show titles, no explanations."
)
PROMPT_VERSION = "v1"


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


def fused_vector(embedder: Embedder, query: str, rewrites: list[str], template: str = "{q}") -> np.ndarray:
    vecs = embedder.embed_texts([template.format(q=t) for t in [query, *rewrites]])
    if not rewrites:
        return vecs[0]
    return l2_normalize((vecs[0] + vecs[1:].mean(0))[None, :])[0]
