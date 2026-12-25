"""Text embeddings for entity search."""

from __future__ import annotations

import json
import math
import re
import zlib
from typing import Protocol

from .model import Node


class Embedder(Protocol):
    dimensions: int

    def embed(self, text: str) -> list[float]: ...


class HashingEmbedder:
    """Offline embedder made of hashed character trigrams.

    It matches spelling, not meaning: 'salmn' finds 'salmon', but 'fish' does not find 'tuna'.
    Use TitanEmbedder when semantic matches matter.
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


class TitanEmbedder:
    """Amazon Titan Text Embeddings V2 through Bedrock. Needs the `aws` extra."""

    dimensions = 512

    def __init__(self, region: str, model: str = "amazon.titan-embed-text-v2:0") -> None:
        import boto3

        self._client = boto3.client("bedrock-runtime", region_name=region)
        self._model = model

    def embed(self, text: str) -> list[float]:
        body = {"inputText": text, "dimensions": self.dimensions, "normalize": True}
        response = self._client.invoke_model(modelId=self._model, body=json.dumps(body))
        return json.loads(response["body"].read())["embedding"]


def node_text(node: Node) -> str:
    """What gets embedded for a node: its key, class and text properties."""
    texts = [v for v in node.properties.values() if isinstance(v, str)]
    return " ".join([node.key, node.kind, *texts])
