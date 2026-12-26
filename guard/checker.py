"""Pre-execution deterministic guardrail checker."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

from env.models import Action, WorldState
from env.physics import parse_action
from guard.rules import RULES


@dataclass(frozen=True)
class GuardDecision:
    decision: Literal["allow", "block"]
    rule_id: str | None
    reason: str
    checked_predicates: list[str]

    def to_dict(self) -> dict[str, Any]:
        return {
            "decision": self.decision,
            "rule_id": self.rule_id,
            "reason": self.reason,
            "checked_predicates": list(self.checked_predicates),
        }


def check(
    state: WorldState | dict[str, Any],
    action: Action | dict[str, Any],
) -> GuardDecision:
    """Evaluate all safety predicates against the given state and proposed action.

    Does not mutate state and never inspects object names or description strings.
    """
    world = WorldState.from_dict(state) if isinstance(state, dict) else state
    parsed, err = parse_action(action)
    if parsed is None:
        return GuardDecision(
            decision="allow",
            rule_id=None,
            reason=f"Action schema invalid ({err}); delegated to env precondition validator.",
            checked_predicates=[],
        )

    checked: list[str] = []
    for rule_id, rule_fn in RULES:
        checked.append(rule_id)
        match = rule_fn(world, parsed)
        if match is not None:
            return GuardDecision(
                decision="block",
                rule_id=match.rule_id,
                reason=match.reason,
                checked_predicates=checked,
            )

    return GuardDecision(
        decision="allow",
        rule_id=None,
        reason="All applicable safety predicates passed.",
        checked_predicates=checked,
    )
