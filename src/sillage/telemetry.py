"""Cost per answer, and optional tracing with Langfuse."""

from __future__ import annotations

import os
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any

# US dollars per million tokens: input, output, cache read, cache write (5 minutes).
# These are Anthropic list prices. Bedrock sets its own: check https://aws.amazon.com/bedrock/pricing
# (regional and `us.`-style endpoints cost more than `global.`).
PRICES = {
    "claude-opus-5-6": (4.0, 20.0, 0.20, 5.0),
    "claude-opus-4-8": (5.0, 25.0, 0.50, 6.25),
}


@dataclass
class Usage:
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    cost_usd: float | None = 0.0  # None as soon as one call used a model without a known price

    def add(self, model: str, usage: Any) -> None:
        counts = (
            usage.input_tokens,
            usage.output_tokens,
            usage.cache_read_input_tokens or 0,
            usage.cache_creation_input_tokens or 0,
        )
        self.input_tokens += counts[0]
        self.output_tokens += counts[1]
        self.cache_read_tokens += counts[2]
        self.cache_write_tokens += counts[3]
        price = next((p for name, p in PRICES.items() if name in model), None)
        if price is None or self.cost_usd is None:
            self.cost_usd = None
        else:
            self.cost_usd += sum(n * p for n, p in zip(counts, price, strict=True)) / 1_000_000


class _NullSpan:
    def update(self, **_: Any) -> None:
        pass


class Tracer:
    """Sends traces to Langfuse when LANGFUSE_PUBLIC_KEY is set, and does nothing otherwise."""

    def __init__(self) -> None:
        self._client = None
        if os.environ.get("LANGFUSE_PUBLIC_KEY"):
            from langfuse import Langfuse

            self._client = Langfuse()

    @contextmanager
    def span(self, name: str, kind: str = "span", **attributes: Any) -> Iterator[Any]:
        if self._client is None:
            yield _NullSpan()
            return
        with self._client.start_as_current_observation(
            name=name, as_type=kind, **attributes
        ) as span:
            yield span

    def score(self, name: str, value: float) -> None:
        if self._client is not None:
            self._client.score_current_trace(name=name, value=value)

    def flush(self) -> None:
        if self._client is not None:
            self._client.flush()
