"""Grounded "why this?" explanations for recommendations.

The model only sees facts from the catalogue (titles, genres, tags, synopsis) and must answer as JSON
{"because": <one liked title>, "reason": <one sentence>}. An answer is used only if it names a show the visitor
liked and no other catalogue show; otherwise, or without an LLM, a template built from shared genres/tags is used.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass

import numpy as np

from kagami.llm import LLMGuard, parse_json

log = logging.getLogger(__name__)

SYSTEM = (
    "You explain anime recommendations in one friendly sentence of at most 25 words. Use only the facts given. "
    'Reply with only JSON: {"because": "<exactly one title from LIKED>", "reason": "<the sentence>"}. '
    "Do not mention any show other than the recommended one and that liked title."
)
PROMPT_VERSION = "v1"
MAX_WORDS = 30


def _list(v) -> list[str]:
    if v is None:
        return []
    if isinstance(v, np.ndarray):
        v = v.tolist()
    return [str(x) for x in v] if isinstance(v, list | tuple) else []


@dataclass
class Explanation:
    anime_id: int
    reason: str
    because: str | None
    source: str  # llm | template
    rejected: str | None = None  # why an LLM answer wasn't used: no_reply | unparsable | ungrounded


class Explainer:
    def __init__(self, guard: LLMGuard, catalogue: list[dict]):
        self.guard = guard
        self.shows = {int(a["anime_id"]): a for a in catalogue}
        # titles long enough not to match ordinary words ("K", "Air", "Another")
        titles = {a["title"].lower(): int(a["anime_id"]) for a in catalogue if len(a.get("title") or "") >= 6}
        self.titles = dict(sorted(titles.items(), key=lambda t: -len(t[0])))  # longest first: sequels before originals

    def _facts(self, a: dict, synopsis_chars: int = 0) -> str:
        genres, tags = ", ".join(_list(a.get("genres"))), ", ".join(_list(a.get("tags"))[:8])
        line = f"{a['title']} | genres: {genres} | tags: {tags}"
        if synopsis_chars and a.get("synopsis"):
            line += f" | synopsis: {re.sub(r'<[^>]+>', '', a['synopsis'])[:synopsis_chars]}"
        return line

    def closest_like(self, target: dict, liked: list[dict]) -> tuple[dict, list[str]]:
        def traits(a: dict) -> set[str]:
            return set(_list(a.get("genres"))) | set(_list(a.get("tags"))[:10])

        t = traits(target)
        _, _, best = max(((len(t & traits(a)), -i, a) for i, a in enumerate(liked)), key=lambda x: x[:2])
        shared = [g for g in _list(target.get("genres")) if g in _list(best.get("genres"))]
        shared += [g for g in _list(target.get("tags"))[:10] if g in _list(best.get("tags"))[:10]]
        return best, shared[:3]

    def template(self, target: dict, liked: list[dict]) -> Explanation:
        if not liked:
            reason = f"Popular on Kagami: {', '.join(_list(target.get('genres'))[:2]) or 'a fan favourite'}."
            return Explanation(int(target["anime_id"]), reason, None, "template")
        best, shared = self.closest_like(target, liked)
        reason = (
            f"It shares {', '.join(shared)} with {best['title']}, which you liked."
            if shared
            else f"Picked from your likes, including {best['title']}."
        )
        return Explanation(int(target["anime_id"]), reason, best["title"], "template")

    def grounded(self, reply: dict, target: dict, liked: list[dict]) -> bool:
        liked_titles = {a["title"] for a in liked}
        reason = reply.get("reason")
        if not isinstance(reason, str) or not reason.strip() or len(reason.split()) > MAX_WORDS:
            return False
        if not isinstance(reply.get("because"), str) or reply["because"] not in liked_titles:
            return False
        allowed = {int(target["anime_id"])} | {int(a["anime_id"]) for a in liked}
        text = reason.lower()
        # longest title first, blanking each match, so "My Hero Academia Season 2" is read as itself, not as
        # "My Hero Academia" plus leftovers
        for title, aid in self.titles.items():
            if title in text:
                if aid not in allowed:
                    return False
                text = text.replace(title, " ")
        return True

    def explain(self, anime_id: int, liked_ids: list[int], client_ip: str = "") -> Explanation | None:
        target = self.shows.get(anime_id)
        if target is None:
            return None
        liked = [self.shows[i] for i in dict.fromkeys(liked_ids) if i in self.shows and i != anime_id][:5]
        if not liked or not self.guard.enabled:
            return self.template(target, liked)
        user = "LIKED:\n" + "\n".join(self._facts(a) for a in liked) + "\n\nRECOMMENDED:\n" + self._facts(target, 400)
        key = f"explain:{PROMPT_VERSION}:{anime_id}:{','.join(str(a['anime_id']) for a in liked)}"
        reply = self.guard.call(key, SYSTEM, user, 100, client_ip)
        parsed = parse_json(reply) if reply else None
        if isinstance(parsed, dict) and self.grounded(parsed, target, liked):
            return Explanation(anime_id, " ".join(parsed["reason"].split()), parsed["because"], "llm")
        out = self.template(target, liked)
        out.rejected = "no_reply" if reply is None else "unparsable" if not isinstance(parsed, dict) else "ungrounded"
        if out.rejected == "ungrounded":
            log.info("ungrounded explanation for %s: %s", anime_id, reply)
        return out
