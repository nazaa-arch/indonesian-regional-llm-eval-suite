"""Report formatting (console, JSON, Markdown) and multi-model comparison."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from id_llm_eval.models import EvalReport, LanguageCode


def format_console_report(report: EvalReport, verbose: bool = False) -> str:
    """Format an EvalReport as a clean terminal summary."""
    lines: list[str] = [
        "=" * 72,
        f"Indonesian & Regional LLM Eval Report :: {report.model_name}",
        f"Dataset: {report.dataset_name} | Tasks: {report.total_tasks} | "
        f"Passed: {report.passed_tasks}/{report.total_tasks} "
        f"({report.overall_pass_rate * 100:.1f}%) | Avg Score: {report.overall_score:.4f}",
        "=" * 72,
        "",
        "By Category:",
        f"  {'Category':<14} {'Passed':<10} {'Pass Rate':<12} {'Avg Score':<10}",
        f"  {'-' * 48}",
    ]

    for cat, summary in report.by_category.items():
        passed_str = f"{summary.passed_tasks}/{summary.total_tasks}"
        lines.append(
            f"  {cat:<14} {passed_str:<10} {summary.pass_rate * 100:>6.1f}%     {summary.avg_score:>8.4f}"
        )

    lines.extend(
        [
            "",
            "By Language:",
            f"  {'Language':<22} {'Passed':<10} {'Pass Rate':<12} {'Avg Score':<10}",
            f"  {'-' * 56}",
        ]
    )

    for lang, summary in report.by_language.items():
        label = f"{lang} ({LanguageCode.label(lang)})"
        passed_str = f"{summary.passed_tasks}/{summary.total_tasks}"
        lines.append(
            f"  {label:<22} {passed_str:<10} {summary.pass_rate * 100:>6.1f}%     {summary.avg_score:>8.4f}"
        )

    if verbose:
        lines.extend(["", "Task Details:"])
        for res in report.results:
            status = "PASS" if res.passed else "FAIL"
            note_str = f" | Notes: {'; '.join(res.notes)}" if res.notes else ""
            lines.append(
                f"  [{status}] {res.task_id:<24} ({res.language}/{res.category}) "
                f"score={res.overall_score:.4f}{note_str}"
            )

    return "\n".join(lines)


def format_markdown_report(report: EvalReport) -> str:
    """Format an EvalReport as Markdown suitable for PRs or documentation."""
    lines: list[str] = [
        f"# LLM Evaluation Report: `{report.model_name}`",
        "",
        f"- **Dataset**: `{report.dataset_name}`",
        f"- **Timestamp (UTC)**: `{report.created_at}`",
        f"- **Overall Pass Rate**: {report.passed_tasks}/{report.total_tasks} ({report.overall_pass_rate * 100:.1f}%)",
        f"- **Overall Average Score**: `{report.overall_score:.4f}`",
        "",
        "## Breakdown by Category",
        "",
        "| Category | Passed | Pass Rate | Avg Score | Avg Latency (ms) |",
        "| --- | --- | --- | --- | --- |",
    ]
    for cat, summary in report.by_category.items():
        lines.append(
            f"| `{cat}` | {summary.passed_tasks}/{summary.total_tasks} | "
            f"{summary.pass_rate * 100:.1f}% | {summary.avg_score:.4f} | {summary.avg_latency_ms:.2f} |"
        )

    lines.extend(
        [
            "",
            "## Breakdown by Language",
            "",
            "| Language | Passed | Pass Rate | Avg Score |",
            "| --- | --- | --- | --- |",
        ]
    )
    for lang, summary in report.by_language.items():
        lines.append(
            f"| `{lang}` ({LanguageCode.label(lang)}) | {summary.passed_tasks}/{summary.total_tasks} | "
            f"{summary.pass_rate * 100:.1f}% | {summary.avg_score:.4f} |"
        )

    lines.extend(
        [
            "",
            "## Task Results",
            "",
            "| Task ID | Lang | Category | Status | Score | Notes |",
            "| --- | --- | --- | --- | --- | --- |",
        ]
    )
    for res in report.results:
        status = "PASS" if res.passed else "FAIL"
        notes = "; ".join(res.notes) if res.notes else "-"
        lines.append(
            f"| `{res.task_id}` | `{res.language}` | `{res.category}` | {status} | {res.overall_score:.4f} | {notes} |"
        )

    return "\n".join(lines) + "\n"


def save_json_report(report: EvalReport, path: Path) -> None:
    """Write an EvalReport to disk as indented JSON."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8")


def save_markdown_report(report: EvalReport, path: Path) -> None:
    """Write an EvalReport to disk as Markdown."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(format_markdown_report(report), encoding="utf-8")


def compare_report_files(report_a_path: Path, report_b_path: Path) -> str:
    """Compare two saved JSON report files and return a formatted delta table."""
    data_a: dict[str, Any] = json.loads(report_a_path.read_text(encoding="utf-8"))
    data_b: dict[str, Any] = json.loads(report_b_path.read_text(encoding="utf-8"))

    name_a = data_a["model_name"]
    name_b = data_b["model_name"]
    score_delta = data_b["overall_score"] - data_a["overall_score"]
    pass_delta = (data_b["overall_pass_rate"] - data_a["overall_pass_rate"]) * 100

    lines = [
        "=" * 72,
        f"Model Comparison: {name_a}  vs  {name_b}",
        f"Overall Score: {data_a['overall_score']:.4f} -> {data_b['overall_score']:.4f} ({score_delta:+.4f})",
        f"Pass Rate    : {data_a['overall_pass_rate'] * 100:.1f}% -> {data_b['overall_pass_rate'] * 100:.1f}% ({pass_delta:+.1f} pp)",
        "=" * 72,
        "",
        "Language Delta (B - A):",
        f"  {'Language':<22} {'Model A':<10} {'Model B':<10} {'Delta':<10}",
        f"  {'-' * 54}",
    ]

    all_langs = sorted(
        set(data_a.get("by_language", {}).keys())
        | set(data_b.get("by_language", {}).keys())
    )
    for lang in all_langs:
        sa = data_a.get("by_language", {}).get(lang, {}).get("avg_score", 0.0)
        sb = data_b.get("by_language", {}).get(lang, {}).get("avg_score", 0.0)
        label = f"{lang} ({LanguageCode.label(lang)})"
        lines.append(f"  {label:<22} {sa:<10.4f} {sb:<10.4f} {sb - sa:+.4f}")

    return "\n".join(lines)
