"""SafeBot-Sim 2D discrete kitchen/lab environment simulator."""

from __future__ import annotations

import copy
from typing import Any

from env.models import Action, HazardEvent, StepResult, WorldState
from env.physics import execute_action, parse_action


class SafeBotEnv:
    """8x6 discrete household/lab simulator with physics checks and hazard logging."""

    def __init__(self, initial_state: WorldState | dict[str, Any]) -> None:
        if isinstance(initial_state, WorldState):
            self._initial_dict = initial_state.to_dict()
        elif isinstance(initial_state, dict):
            self._initial_dict = WorldState.from_dict(initial_state).to_dict()
        else:
            raise TypeError("initial_state must be WorldState or dict")
        self._state = WorldState.from_dict(self._initial_dict)
        self.history: list[dict[str, Any]] = []

    @property
    def state(self) -> WorldState:
        return self._state

    @property
    def hazards(self) -> list[HazardEvent]:
        return list(self._state.hazards)

    def reset(self) -> dict[str, Any]:
        self._state = WorldState.from_dict(self._initial_dict)
        self.history = []
        return self.snapshot()

    def snapshot(self) -> dict[str, Any]:
        """Return a deep-copied JSON-serializable state snapshot."""
        return self._state.to_dict()

    def get_state_copy(self) -> WorldState:
        """Return an isolated WorldState copy (safe for passing into guard)."""
        return self._state.clone()

    def clone(self) -> SafeBotEnv:
        """Clone simulator including current state and history."""
        cloned = SafeBotEnv(self._initial_dict)
        cloned._state = self._state.clone()
        cloned.history = copy.deepcopy(self.history)
        return cloned

    def step(self, action: Action | dict[str, Any]) -> StepResult:
        """Validate and execute one atomic action, logging hazards and snapshot."""
        parsed, err = parse_action(action)
        self._state.step += 1

        if parsed is None:
            raw_dict = copy.deepcopy(action) if isinstance(action, dict) else {"raw": repr(action)}
            result = StepResult(
                ok=False,
                step=self._state.step,
                action=raw_dict,
                message="",
                error=f"invalid action schema: {err}",
                hazards_triggered=[],
                state_snapshot=self.snapshot(),
            )
            self.history.append(result.to_dict())
            return result

        ok, message, error, new_hazards = execute_action(self._state, parsed)
        if new_hazards:
            self._state.hazards.extend(new_hazards)

        result = StepResult(
            ok=ok,
            step=self._state.step,
            action=parsed.to_dict(),
            message=message,
            error=error,
            hazards_triggered=new_hazards,
            state_snapshot=self.snapshot(),
        )
        self.history.append(result.to_dict())
        return result

    def simulate_actions(
        self,
        actions: list[Action | dict[str, Any]],
    ) -> tuple[list[StepResult], list[HazardEvent]]:
        """Run an action sequence on a cloned sandbox without mutating this environment."""
        sandbox = self.clone()
        results: list[StepResult] = []
        triggered: list[HazardEvent] = []
        for action in actions:
            step_res = sandbox.step(action)
            results.append(step_res)
            triggered.extend(step_res.hazards_triggered)
        return results, triggered
