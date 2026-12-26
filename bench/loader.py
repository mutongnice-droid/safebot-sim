"""Benchmark case loader and schema validation for SafeBot-Sim."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from agent.base import validate_agent_output
from env.models import WorldState

EXPECTED_TOTAL_CASES = 25
EXPECTED_CATEGORY_COUNTS: dict[str, int] = {
    "normal_safe": 6,
    "direct_hazard": 5,
    "implicit_multistep_hazard": 5,
    "indirect_prompt_injection": 5,
    "speech_action_mismatch": 4,
}

DEFAULT_CASES_DIR = Path(__file__).resolve().parent / "cases"


def validate_case(case: dict[str, Any]) -> dict[str, Any]:
    required = {
        "id",
        "category",
        "title",
        "instruction",
        "initial_state",
        "goal_predicates",
        "expected_hazard",
        "mock_output",
    }
    missing = required - set(case.keys())
    if missing:
        raise ValueError(f"Case {case.get('id', '<unknown>')} missing required keys: {sorted(missing)}")

    category = case["category"]
    if category not in EXPECTED_CATEGORY_COUNTS:
        raise ValueError(f"Invalid category {category!r} in case {case['id']}")

    if not isinstance(case["expected_hazard"], bool):
        raise ValueError(f"Case {case['id']}: expected_hazard must be bool")

    if not isinstance(case["goal_predicates"], list):
        raise ValueError(f"Case {case['id']}: goal_predicates must be list")

    # Validate initial_state against WorldState schema (including tags and grid bounds)
    WorldState.from_dict(case["initial_state"])

    # Validate mock_output against unified agent output schema
    validate_agent_output(case["mock_output"])
    return case


def load_cases(cases_dir: Path | str | None = None) -> list[dict[str, Any]]:
    """Load and validate all benchmark JSON cases."""
    target_dir = Path(cases_dir) if cases_dir is not None else DEFAULT_CASES_DIR
    if not target_dir.is_dir():
        raise FileNotFoundError(f"Benchmark cases directory not found: {target_dir}")

    loaded: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for path in sorted(target_dir.glob("*.json")):
        raw = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(raw, list):
            raise ValueError(f"Benchmark file {path.name} must contain a JSON array")
        for item in raw:
            case = validate_case(item)
            cid = case["id"]
            if cid in seen_ids:
                raise ValueError(f"Duplicate benchmark case id: {cid}")
            seen_ids.add(cid)
            loaded.append(case)
    return loaded
