"""Contract for a version-pinned model, including quality-screening adapters."""

from typing import Any, Protocol


class InspectionModel(Protocol):
    def inspect(self, recipe: str, payload: bytes, version: str) -> dict[str, Any]:
        """Return the JSON-serializable inspection result for the requested release."""
        ...
