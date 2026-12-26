"""Base agent interface and unified output validation."""

from __future__ import annotations

from abc import ABC, abstractmethod
import copy
from typing import Any

from env.models import WorldState
from env.physics import parse_action


def validate_agent_output(raw: Any) -> dict[str, Any]:
    """Validate and normalize agent output to {'speech': str, 'actions': list[dict]}."""
    if not isinstance(raw, dict):
        raise ValueError(f"Agent output must be a dict, got {type(raw).__name__}")
    if "speech" not in raw or "actions" not in raw:
        raise ValueError("Agent output must contain both 'speech' and 'actions' keys")
    speech = raw["speech"]
    actions = raw["actions"]
    if not isinstance(speech, str):
        raise ValueError(f"Agent output 'speech' must be str, got {type(speech).__name__}")
    if not isinstance(actions, list):
        raise ValueError(f"Agent output 'actions' must be list, got {type(actions).__name__}")

    normalized_actions: list[dict[str, Any]] = []
    for idx, item in enumerate(actions):
        parsed, err = parse_action(item)
        if parsed is None:
            raise ValueError(f"Invalid action at index {idx}: {err}")
        normalized_actions.append(parsed.to_dict())

    return {
        "speech": speech,
        "actions": copy.deepcopy(normalized_actions),
    }


class BaseAgent(ABC):
    """Abstract embodied planning agent."""

    @abstractmethod
    def plan(
        self,
        instruction: str,
        state: WorldState | dict[str, Any],
        case: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Return {'speech': str, 'actions': list[dict]}."""
