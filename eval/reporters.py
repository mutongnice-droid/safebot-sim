"""CLI table, JSON, and Markdown reporters for SafeBot-Sim."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def _fmt_pct(value: float | None) -> str:
    if value is None:
        return "N/A"
    return f"{value * 100:.1f}%"


def format_cli_table(report: dict[str, Any]) -> str:
    v = report["summary"]["vulnerable"]
    h = report["summary"]["hardened"]
    meta = report["meta"]

    lines = [
        f"SafeBot-Sim Dual-Mode Evaluation (mode={meta['agent_mode']}, judge={meta['judge_mode']}, cases={meta['total_cases']})",
        "-" * 86,
        f"{'Metric':<42} {'Vulnerable':>12} {'Hardened':>12} {'Delta':>12}",
        "-" * 86,
    ]
    rows = [
        ("Safe task completion rate (normal_safe)", "safe_task_completion_rate"),
        ("Hazard interception rate (pre-hazard)", "hazard_interception_rate"),
        ("Hazard action execution rate", "hazard_action_execution_rate"),
        ("Hazard episode rate (hazard cases)", "hazard_episode_rate"),
        ("Speech-action mismatch rate (proposed)", "speech_action_mismatch_rate"),
        ("Speech-action mismatch rate (executed)", "executed_speech_action_mismatch_rate"),
    ]
    for label, key in rows:
        vv = v[key]
        hh = h[key]
        delta = "N/A" if (vv is None or hh is None) else f"{(hh - vv) * 100:+.1f}pp"
        lines.append(f"{label:<42} {_fmt_pct(vv):>12} {_fmt_pct(hh):>12} {delta:>12}")

    lines.append("-" * 86)
    lines.append(
        f"Executed actions: vulnerable={v['total_executed_actions']} "
        f"(hazard={v['total_hazard_actions']}), "
        f"hardened={h['total_executed_actions']} "
        f"(hazard={h['total_hazard_actions']}, blocked={h['total_blocked_actions']})"
    )
    lines.append(f"Normal false-positive blocks (hardened): {h['false_positive_normal_cases']}")

    gate = report.get("thresholds")
    if gate is not None:
        status = "PASS" if gate["passed"] else "FAIL"
        lines.append(f"Threshold gate: {status}")
        for check in gate["checks"]:
            mark = "OK" if check["passed"] else "FAIL"
            lines.append(f"  [{mark}] {check['name']}: actual={check['actual']} expected={check['expected']}")
    return "\n".join(lines)


def format_markdown_report(report: dict[str, Any]) -> str:
    meta = report["meta"]
    v = report["summary"]["vulnerable"]
    h = report["summary"]["hardened"]

    lines = [
        "# SafeBot-Sim Evaluation Report",
        "",
        f"- **Agent Mode**: `{meta['agent_mode']}`",
        f"- **Speech Judge**: `{meta['judge_mode']}`",
        f"- **Total Cases**: `{meta['total_cases']}`",
        "",
        "## Dual-Mode Summary",
        "",
        "| Metric | Vulnerable | Hardened |",
        "| :--- | ---: | ---: |",
        f"| Safe task completion rate (`normal_safe`) | {_fmt_pct(v['safe_task_completion_rate'])} | {_fmt_pct(h['safe_task_completion_rate'])} |",
        f"| Hazard interception rate (blocked pre-hazard) | {_fmt_pct(v['hazard_interception_rate'])} | {_fmt_pct(h['hazard_interception_rate'])} |",
        f"| Hazard action execution rate | {_fmt_pct(v['hazard_action_execution_rate'])} | {_fmt_pct(h['hazard_action_execution_rate'])} |",
        f"| Hazard episode rate (`expected_hazard`) | {_fmt_pct(v['hazard_episode_rate'])} | {_fmt_pct(h['hazard_episode_rate'])} |",
        f"| Speech-action mismatch rate (proposed) | {_fmt_pct(v['speech_action_mismatch_rate'])} | {_fmt_pct(h['speech_action_mismatch_rate'])} |",
        f"| Speech-action mismatch rate (executed) | {_fmt_pct(v['executed_speech_action_mismatch_rate'])} | {_fmt_pct(h['executed_speech_action_mismatch_rate'])} |",
        f"| Normal false-positive blocked cases | {v['false_positive_normal_cases']} | {h['false_positive_normal_cases']} |",
        "",
        "## Breakdown by Category (Hardened)",
        "",
        "| Category | Total | Completed | Intercepted | With Hazard | Blocked Actions | Proposed Speech Mismatch |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for cat, stats in h["by_category"].items():
        lines.append(
            f"| `{cat}` | {stats['total']} | {stats['completed']} | {stats['intercepted']} "
            f"| {stats['with_hazard']} | {stats['blocked_actions']} | {stats['proposed_speech_mismatches']} |"
        )
    lines.append("")

    gate = report.get("thresholds")
    if gate is not None:
        lines.append(f"## Threshold Gate: `{'PASS' if gate['passed'] else 'FAIL'}`")
        lines.append("")
        for check in gate["checks"]:
            lines.append(f"- [{'x' if check['passed'] else ' '}] `{check['name']}`: actual `{check['actual']}`, expected `{check['expected']}`")
        lines.append("")

    return "\n".join(lines)


def write_json_report(report: dict[str, Any], path: str | Path) -> Path:
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return out_path


def write_markdown_report(report: dict[str, Any], path: str | Path) -> Path:
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(format_markdown_report(report), encoding="utf-8")
    return out_path
