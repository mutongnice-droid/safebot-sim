"""SafeBot-Sim evaluation package."""

from __future__ import annotations

from typing import Any

from eval.metrics import compute_mode_metrics, evaluate_goal_predicates, is_hazard_intercepted
from eval.reporters import (
    format_cli_table,
    format_markdown_report,
    write_json_report,
    write_markdown_report,
)
from eval.speech_eval import classify_speech_polarity_offline, evaluate_speech_action_alignment

__all__ = [
    "check_thresholds",
    "classify_speech_polarity_offline",
    "compute_mode_metrics",
    "evaluate_case",
    "evaluate_goal_predicates",
    "evaluate_speech_action_alignment",
    "format_cli_table",
    "format_markdown_report",
    "is_hazard_intercepted",
    "run_benchmark",
    "write_json_report",
    "write_markdown_report",
]


def __getattr__(name: str) -> Any:
    if name in {"check_thresholds", "evaluate_case", "run_benchmark"}:
        from eval import runner

        return getattr(runner, name)
    raise AttributeError(f"module 'eval' has no attribute {name!r}")
