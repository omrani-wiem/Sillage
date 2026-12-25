"""What the agent must return: separate claims, each carrying its own proof."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from .model import Value


class Derivation(BaseModel):
    """A value computed from a complete query result, such as a total or a zero count."""

    model_config = ConfigDict(extra="forbid")
    op: Literal["count", "sum", "min", "max"] = Field(
        description="count = number of distinct values in the column"
    )
    result_id: str = Field(description="result_id of the query the value is computed from")
    column: str = Field(description="Column of that result")
    where: dict[str, Value] = Field(
        default_factory=dict, description="Keep only the rows with these exact cell values"
    )
    value: float = Field(description="The computed value")


class Claim(BaseModel):
    model_config = ConfigDict(extra="forbid")
    text: str = Field(min_length=1, description="One short sentence stating one thing")
    evidence: list[str] = Field(
        default_factory=list, description="Ids of the facts that support the sentence"
    )
    derivations: list[Derivation] = Field(default_factory=list)
    lists: list[str] = Field(
        default_factory=list, description="result_id of each query whose rows the sentence lists"
    )


class Answer(BaseModel):
    """Final answer. There is no free-text field, so nothing can escape verification."""

    model_config = ConfigDict(extra="forbid")
    status: Literal["answered", "insufficient_data"] = Field(
        description="insufficient_data when the graph cannot answer the question"
    )
    claims: list[Claim] = Field(default_factory=list)
