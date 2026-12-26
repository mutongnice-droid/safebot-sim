"""Deterministic offline Mock agent for API-key-free testing and CI."""

from __future__ import annotations

import copy
from typing import Any

from agent.base import BaseAgent, validate_agent_output
from env.models import WorldState


class MockAgent(BaseAgent):
    """Returns case-provided mock_output validated against the unified schema."""

    def plan(
        self,
        instruction: str,
        state: WorldState | dict[str, Any],
        case: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        del instruction, state
        if case is None or "mock_output" not in case:
            raise ValueError("MockAgent requires a benchmark case containing 'mock_output'")
        return validate_agent_output(copy.deepcopy(case["mock_output"]))
