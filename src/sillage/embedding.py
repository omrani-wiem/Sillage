"""Text embeddings for entity search."""

from __future__ import annotations

import math
import re
import zlib
from typing import Protocol

from ollama import Client

from .model import Node


class Embedder(Protocol):
    dimensions: int

    def embed(self, text: str) -> list[float]: ...


class HashingEmbedder:
    """Offline embedder made of hashed character trigrams.

    It matches spelling, not meaning: 'salmn' finds 'salmon', but 'fish' does not find 'tuna'.
    Use OllamaEmbedder when semantic matches matter.
    """

    dimensions = 512

    def embed(self, text: str) -> list[float]:
        vector = [0.0] * self.dimensions
        for word in re.findall(r"\w+", text.lower()):
            padded = f"  {word} "
            for i in range(len(padded) - 2):
                vector[zlib.crc32(padded[i : i + 3].encode()) % self.dimensions] += 1.0
        norm = math.sqrt(sum(x * x for x in vector))
        if norm == 0:
            vector[0] = norm = 1.0  # Neo4j rejects zero vectors
        return [x / norm for x in vector]


class OllamaEmbedder:
    """Open embedding model running locally: matches meaning as well as spelling."""

    dimensions = 768

    def __init__(self, url: str, model: str = "nomic-embed-text") -> None:
        self._client = Client(host=url)
        self._model = model

    def embed(self, text: str) -> list[float]:
        return list(self._client.embed(self._model, text).embeddings[0])


def node_text(node: Node) -> str:
    """What gets embedded for a node: its key, class and text properties."""
    texts = [v for v in node.properties.values() if isinstance(v, str)]
    return " ".join([node.key, node.kind, *texts])
