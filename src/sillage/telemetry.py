"""Tokens per answer, and optional tracing with a self-hosted Langfuse."""

from __future__ import annotations

import os
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any


@dataclass
class Usage:
    """The model runs locally, so an answer costs time and tokens, never money."""

    input_tokens: int = 0
    output_tokens: int = 0

    def add(self, input_tokens: int, output_tokens: int) -> None:
        self.input_tokens += input_tokens
        self.output_tokens += output_tokens


class _NullSpan:
    def update(self, **_: Any) -> None:
        pass


class Tracer:
    """Sends traces to Langfuse when it is configured, and does nothing otherwise.

    LANGFUSE_BASE_URL is required because the Langfuse SDK defaults to its cloud service.
    """

    def __init__(self) -> None:
        self._client = None
        if os.environ.get("LANGFUSE_PUBLIC_KEY"):
            if not os.environ.get("LANGFUSE_BASE_URL"):
                raise ValueError("set LANGFUSE_BASE_URL to your own Langfuse server")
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
