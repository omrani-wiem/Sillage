"""MCP server exposing the query tools. Works with any MCP client, not only the Sillage agent."""

from __future__ import annotations

from collections.abc import Callable
from typing import Annotated, Any

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.types import ToolAnnotations
from pydantic import Field

from .store import GraphStore
from .tools import QueryError, QueryResult, Toolbox

INSTRUCTIONS = (
    "Read-only access to a food-traceability knowledge graph. Every row lists the ids of the facts "
    "behind it, and every result has a result_id that identifies the query."
)
READ_ONLY = ToolAnnotations(read_only_hint=True, idempotent_hint=True, open_world_hint=False)

Key = Annotated[str, Field(description="Entity key, such as L-0007 or B-0010")]


def create_server(store: GraphStore) -> MCPServer:
    server = MCPServer("sillage-graph", instructions=INSTRUCTIONS, log_level="WARNING")
    toolbox = Toolbox(store)

    def answer(query: Callable[[], QueryResult]) -> dict[str, Any]:
        try:
            return query().payload()
        except QueryError as error:
            raise ToolError(str(error)) from error

    @server.tool(annotations=READ_ONLY)
    def describe_ontology() -> dict[str, Any]:
        """Describe the classes, their properties, and the relations of the graph."""
        return toolbox.ontology.model_dump()

    @server.tool(annotations=READ_ONLY)
    def search_entities(
        text: str,
        kind: Annotated[str | None, Field(description="Restrict to one class")] = None,
        limit: int = 5,
    ) -> dict[str, Any]:
        """Find entity keys from a name or an approximate description.

        Returns the closest matches only, so it never proves that something does not exist.
        """
        return answer(lambda: toolbox.search_entities(text, kind, limit))

    @server.tool(annotations=READ_ONLY)
    def get_entity(key: Key) -> dict[str, Any]:
        """Return every property of one entity."""
        return answer(lambda: toolbox.get_entity(key))

    @server.tool(annotations=READ_ONLY)
    def list_relations(key: Key, predicate: str) -> dict[str, Any]:
        """Return all relations of one type touching an entity, in either direction.

        An empty result proves that there are none, for example that no recall TARGETS a batch.
        """
        return answer(lambda: toolbox.list_relations(key, predicate))

    @server.tool(annotations=READ_ONLY)
    def find_entities(
        kind: str,
        where: Annotated[
            dict[str, str | int | float] | None, Field(description="Exact property values")
        ] = None,
    ) -> dict[str, Any]:
        """Return all entities of a class, optionally those matching exact property values."""
        return answer(lambda: toolbox.find_entities(kind, where))

    @server.tool(annotations=READ_ONLY)
    def lab_tests(
        lot: str | None = None, analyte: str | None = None, verdict: str | None = None
    ) -> dict[str, Any]:
        """Return all lab tests with the raw lot tested, filtered on any combination of fields.

        For the lots that failed, pass verdict="non_compliant".
        """
        return answer(lambda: toolbox.lab_tests(lot, analyte, verdict))

    @server.tool(annotations=READ_ONLY)
    def trace_forward(key: Key) -> dict[str, Any]:
        """Follow goods downstream to the stores, from a supplier, raw lot, batch or shipment.

        One row per complete path. Goods that never reached a store do not appear.
        """
        return answer(lambda: toolbox.trace_forward(key))

    @server.tool(annotations=READ_ONLY)
    def trace_back(key: Key) -> dict[str, Any]:
        """Follow goods upstream to the suppliers, from a store, shipment, batch or raw lot.

        One row per complete path.
        """
        return answer(lambda: toolbox.trace_back(key))

    @server.tool(annotations=READ_ONLY)
    def batches_without_recall(lot: Key) -> dict[str, Any]:
        """Return the batches made with a raw lot that no recall covers.

        An empty result means that a recall covers every batch made with the lot.
        """
        return answer(lambda: toolbox.batches_without_recall(lot))

    return server
