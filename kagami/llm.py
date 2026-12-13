"""LLM access for query rewriting and "why this?" explanations (Amazon Bedrock Nova via the Converse API).

Every call goes through `LLMGuard`, which keeps the LLM optional and cheap:
* a cache, so a query or explanation is generated once;
* a daily token budget shared by the process, and a per-client-IP request limit;
* a short timeout, and a `None` result on any failure, so callers fall back to their non-LLM behaviour.
"""

from __future__ import annotations

import json
import logging
import re
import threading
import time
from collections import OrderedDict, deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Protocol

from kagami.config import settings

log = logging.getLogger(__name__)


@dataclass
class LLMResponse:
    text: str
    input_tokens: int
    output_tokens: int
    latency_ms: float


class LLM(Protocol):
    model_id: str

    def generate(self, system: str, user: str, max_tokens: int) -> LLMResponse: ...


class BedrockLLM:
    """`patient=False` (serving): a single attempt, since a slow answer is worse than the non-LLM fallback.
    `patient=True` (offline eval): waits out throttling, so low default quotas don't turn into fallbacks."""

    def __init__(self, model_id: str, region: str, timeout_s: float, client=None, patient: bool = False):
        if client is None:
            import boto3
            from botocore.config import Config

            retries = {"max_attempts": 10, "mode": "adaptive"} if patient else {"max_attempts": 1, "mode": "standard"}
            cfg = Config(connect_timeout=2, read_timeout=max(timeout_s, 30 if patient else 0), retries=retries)
            client = boto3.client("bedrock-runtime", region_name=region, config=cfg)
        self.model_id, self.client, self.patient = model_id, client, patient

    def generate(self, system: str, user: str, max_tokens: int) -> LLMResponse:
        from botocore.exceptions import ClientError

        for attempt in range(6 if self.patient else 1):
            try:
                return self._converse(system, user, max_tokens)
            except ClientError as err:
                if not self.patient or err.response["Error"]["Code"] != "ThrottlingException" or attempt == 5:
                    raise
                time.sleep(10 * (attempt + 1))  # per-minute quotas outlast botocore's own back-off
        raise AssertionError("unreachable")

    def _converse(self, system: str, user: str, max_tokens: int) -> LLMResponse:
        start = time.perf_counter()
        resp = self.client.converse(
            modelId=self.model_id,
            system=[{"text": system}],
            messages=[{"role": "user", "content": [{"text": user}]}],
            inferenceConfig={"maxTokens": max_tokens, "temperature": 0.2},
        )
        text = "".join(b.get("text", "") for b in resp["output"]["message"]["content"])
        usage = resp.get("usage", {})
        return LLMResponse(
            text, usage.get("inputTokens", 0), usage.get("outputTokens", 0), (time.perf_counter() - start) * 1000
        )


class FakeLLM:
    """Deterministic stand-in for tests and offline development: answers with `reply(system, user)`."""

    model_id = "fake"

    def __init__(self, reply=None):
        self.reply = reply or (lambda system, user: "[]")
        self.calls = 0

    def generate(self, system: str, user: str, max_tokens: int) -> LLMResponse:
        self.calls += 1
        text = self.reply(system, user)
        return LLMResponse(text, len(system + user) // 4, len(text) // 4, 0.0)


def build_llm(provider: str | None = None, patient: bool = False) -> LLM | None:
    provider = provider or settings.llm_provider
    if provider == "bedrock":
        return BedrockLLM(settings.llm_model_id, settings.aws_region, settings.llm_timeout_s, patient=patient)
    if provider == "fake":
        return FakeLLM()
    if provider == "off":
        return None
    raise ValueError(f"unknown KAGAMI_LLM_PROVIDER {provider!r}: bedrock | fake | off")


@dataclass
class Usage:
    day: str = ""
    input_tokens: int = 0
    output_tokens: int = 0
    calls: int = 0
    cache_hits: int = 0
    failures: int = 0
    over_budget: int = 0
    rate_limited: int = 0
    latency_ms: list[float] = field(default_factory=list)

    def cost_usd(self) -> float:
        return (
            self.input_tokens * settings.llm_usd_per_m_input + self.output_tokens * settings.llm_usd_per_m_output
        ) / 1e6


class WindowLimiter:
    """At most `limit` calls per key in any `window_s` seconds (0 disables); bounded to `max_keys` keys."""

    def __init__(self, limit: int, window_s: float, max_keys: int = 10_000):
        self.limit, self.window_s, self.max_keys = limit, window_s, max_keys
        self.hits: dict[str, deque[float]] = {}
        self.lock = threading.Lock()

    def allow(self, key: str, now: float | None = None) -> bool:
        if self.limit <= 0:
            return True
        now = time.monotonic() if now is None else now
        with self.lock:
            if key not in self.hits and len(self.hits) >= self.max_keys:
                self.hits = {k: h for k, h in self.hits.items() if h and h[-1] > now - self.window_s}
                if len(self.hits) >= self.max_keys:
                    self.hits.pop(next(iter(self.hits)))
            hits = self.hits.setdefault(key, deque())
            while hits and hits[0] <= now - self.window_s:
                hits.popleft()
            if len(hits) >= self.limit:
                return False
            hits.append(now)
            return True


class LLMGuard:
    def __init__(
        self,
        llm: LLM | None,
        daily_token_budget: int | None = None,
        requests_per_ip_hour: int | None = None,
        cache_size: int | None = None,
    ):
        self.llm = llm
        self.budget = settings.llm_daily_token_budget if daily_token_budget is None else daily_token_budget
        per_ip = settings.llm_requests_per_ip_hour if requests_per_ip_hour is None else requests_per_ip_hour
        self.limiter = WindowLimiter(per_ip, window_s=3600.0)
        self.cache_size = settings.llm_cache_size if cache_size is None else cache_size
        self.cache: OrderedDict[str, str] = OrderedDict()
        self.usage = Usage()
        self.lock = threading.Lock()

    @property
    def enabled(self) -> bool:
        return self.llm is not None

    def _roll_day(self) -> None:
        today = datetime.now(timezone.utc).date().isoformat()
        if self.usage.day != today:
            self.usage = Usage(day=today)

    def cached(self, key: str) -> str | None:
        with self.lock:
            if key in self.cache:
                self.cache.move_to_end(key)
                self.usage.cache_hits += 1
                return self.cache[key]
        return None

    def call(self, key: str, system: str, user: str, max_tokens: int, client_ip: str = "") -> str | None:
        """The model's answer, from cache when possible; None when disabled, limited, over budget or failing."""
        if self.llm is None:
            return None
        if (hit := self.cached(key)) is not None:
            return hit
        with self.lock:
            self._roll_day()
            if self.budget and self.usage.input_tokens + self.usage.output_tokens >= self.budget:
                self.usage.over_budget += 1
                return None
        if client_ip and not self.limiter.allow(client_ip):
            with self.lock:
                self.usage.rate_limited += 1
            return None
        try:
            resp = self.llm.generate(system, user, max_tokens)
        except Exception as err:  # noqa: BLE001 - any LLM failure means "serve without it"
            log.warning("LLM call failed: %s", err)
            with self.lock:
                self.usage.failures += 1
            return None
        with self.lock:
            u = self.usage
            u.calls += 1
            u.input_tokens += resp.input_tokens
            u.output_tokens += resp.output_tokens
            u.latency_ms = (u.latency_ms + [resp.latency_ms])[-500:]
            self.cache[key] = resp.text
            while len(self.cache) > self.cache_size:
                self.cache.popitem(last=False)
        return resp.text

    def stats(self) -> dict:
        with self.lock:
            self._roll_day()
            u = self.usage
            lat = sorted(u.latency_ms)
            return {
                "provider": getattr(self.llm, "model_id", None) if self.llm else "off",
                "day": u.day,
                "calls": u.calls,
                "cache_hits": u.cache_hits,
                "failures": u.failures,
                "over_budget": u.over_budget,
                "rate_limited": u.rate_limited,
                "tokens": u.input_tokens + u.output_tokens,
                "token_budget": self.budget,
                "cost_usd": round(u.cost_usd(), 5),
                "p95_latency_ms": round(lat[int(0.95 * (len(lat) - 1))], 1) if lat else None,
            }


def parse_json(text: str):
    """The first JSON value in a model reply, tolerating code fences and surrounding prose."""
    text = re.sub(r"```(?:json)?", "", text).strip()
    for opener, closer in (("[", "]"), ("{", "}")):
        start, end = text.find(opener), text.rfind(closer)
        if start != -1 and end > start:
            try:
                return json.loads(text[start : end + 1])
            except json.JSONDecodeError:
                continue
    return None
