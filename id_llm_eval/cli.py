"""Command-line interface for the Indonesian & Regional-Language LLM Eval Suite."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Sequence

from id_llm_eval.adapters import (
    BaseModelAdapter,
    FilePredictionsAdapter,
    MockBaselineAdapter,
    OpenAICompatibleAdapter,
)
from id_llm_eval.loader import (
    DatasetValidationError,
    default_dataset_paths,
    load_tasks,
)
from id_llm_eval.models import LanguageCode
from id_llm_eval.reporter import (
    compare_report_files,
    format_console_report,
    save_json_report,
    save_markdown_report,
)
from id_llm_eval.runner import EvalRunner


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="id_llm_eval",
        description=(
            "Evaluate factual accuracy and code quality of LLMs in Indonesian "
            "and regional languages (id, jv, su, min, ban)."
        ),
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # --- run ---
    run_p = sub.add_parser("run", help="Run evaluation benchmark suite.")
    run_p.add_argument(
        "--provider",
        choices=["predictions", "mock-oracle", "mock-noisy", "openai-compat"],
        default="predictions",
        help="Model backend to evaluate (default: predictions).",
    )
    run_p.add_argument(
        "--predictions",
        type=Path,
        help="Path to JSONL predictions file (required for --provider predictions).",
    )
    run_p.add_argument(
        "--model",
        type=str,
        default="",
        help="Model name label or API model identifier.",
    )
    run_p.add_argument(
        "--base-url",
        type=str,
        default="https://api.openai.com/v1",
        help="Base URL for openai-compat provider.",
    )
    run_p.add_argument(
        "--datasets",
        type=Path,
        nargs="+",
        help="Custom JSONL dataset paths (defaults to built-in factual + code datasets).",
    )
    run_p.add_argument(
        "--languages",
        type=str,
        nargs="+",
        help="Filter tasks by language codes (e.g. id jv su min ban).",
    )
    run_p.add_argument(
        "--categories",
        type=str,
        nargs="+",
        choices=["factual", "code"],
        help="Filter tasks by category.",
    )
    run_p.add_argument(
        "--json-out",
        type=Path,
        help="Optional path to write full JSON report.",
    )
    run_p.add_argument(
        "--md-out",
        type=Path,
        help="Optional path to write Markdown report.",
    )
    run_p.add_argument(
        "--verbose",
        action="store_true",
        help="Print per-task breakdown in console output.",
    )

    # --- compare ---
    cmp_p = sub.add_parser("compare", help="Compare two JSON evaluation reports.")
    cmp_p.add_argument("report_a", type=Path, help="Baseline JSON report.")
    cmp_p.add_argument("report_b", type=Path, help="Candidate JSON report.")

    # --- validate ---
    val_p = sub.add_parser("validate", help="Validate JSONL benchmark dataset files.")
    val_p.add_argument("datasets", type=Path, nargs="+", help="Dataset JSONL path(s).")

    # --- list-tasks ---
    list_p = sub.add_parser("list-tasks", help="List available benchmark tasks.")
    list_p.add_argument("--datasets", type=Path, nargs="+", help="Dataset JSONL path(s).")
    list_p.add_argument("--languages", type=str, nargs="+", help="Filter by language.")
    list_p.add_argument(
        "--categories",
        type=str,
        nargs="+",
        choices=["factual", "code"],
        help="Filter by category.",
    )

    return parser


def _resolve_adapter(args: argparse.Namespace) -> BaseModelAdapter:
    if args.provider == "predictions":
        if not args.predictions:
            raise ValueError("--predictions is required when --provider predictions is used.")
        return FilePredictionsAdapter(
            predictions_path=args.predictions,
            model_name=args.model or None,
        )
    if args.provider == "mock-oracle":
        return MockBaselineAdapter(mode="oracle", model_name=args.model or None)
    if args.provider == "mock-noisy":
        return MockBaselineAdapter(mode="noisy", model_name=args.model or None)
    if args.provider == "openai-compat":
        if not args.model:
            raise ValueError("--model is required when --provider openai-compat is used.")
        return OpenAICompatibleAdapter(model=args.model, base_url=args.base_url)
    raise ValueError(f"Unsupported provider: {args.provider}")


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    try:
        if args.command == "validate":
            tasks = load_tasks(args.datasets)
            print(f"Valid dataset(s): {len(tasks)} tasks loaded cleanly.")
            return 0

        if args.command == "compare":
            print(compare_report_files(args.report_a, args.report_b))
            return 0

        if args.command == "list-tasks":
            ds_paths = args.datasets or default_dataset_paths()
            langs = {x.lower() for x in args.languages} if args.languages else None
            cats = {x.lower() for x in args.categories} if args.categories else None
            tasks = load_tasks(ds_paths, languages=langs, categories=cats)
            for t in tasks:
                print(
                    f"{t.task_id:<24} [{t.language:<3} / {LanguageCode.label(t.language):<16}] "
                    f"({t.category.value:<7}) domain={t.domain}"
                )
            print(f"\nTotal: {len(tasks)} task(s).")
            return 0

        if args.command == "run":
            ds_paths = args.datasets or default_dataset_paths()
            langs = {x.lower() for x in args.languages} if args.languages else None
            cats = {x.lower() for x in args.categories} if args.categories else None
            tasks = load_tasks(ds_paths, languages=langs, categories=cats)
            if not tasks:
                print("No tasks matched the given filters.", file=sys.stderr)
                return 1

            adapter = _resolve_adapter(args)
            ds_label = ", ".join(p.name for p in ds_paths)
            report = EvalRunner(adapter).run(tasks, dataset_name=ds_label)
            print(format_console_report(report, verbose=args.verbose))

            if args.json_out:
                save_json_report(report, args.json_out)
                print(f"\nSaved JSON report to {args.json_out}")
            if args.md_out:
                save_markdown_report(report, args.md_out)
                print(f"Saved Markdown report to {args.md_out}")
            return 0

    except (DatasetValidationError, FileNotFoundError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
