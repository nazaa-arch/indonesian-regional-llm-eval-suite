"""Dataset and prediction JSONL loaders with schema validation."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from id_llm_eval.models import CodeSpec, EvalTask, FactualSpec, TaskCategory


class DatasetValidationError(ValueError):
    """Raised when a benchmark dataset or prediction file fails validation."""


def _parse_task(raw: dict[str, Any], line_no: int) -> EvalTask:
    required_top = ("task_id", "language", "category", "prompt")
    for key in required_top:
        if key not in raw or not str(raw[key]).strip():
            raise DatasetValidationError(
                f"Line {line_no}: missing or empty required field '{key}'."
            )

    try:
        category = TaskCategory(str(raw["category"]).lower())
    except ValueError as exc:
        raise DatasetValidationError(
            f"Line {line_no}: invalid category '{raw['category']}' (expected 'factual' or 'code')."
        ) from exc

    factual_spec: FactualSpec | None = None
    code_spec: CodeSpec | None = None

    if category == TaskCategory.FACTUAL:
        spec_raw = raw.get("factual_spec")
        if not isinstance(spec_raw, dict) or not spec_raw.get("reference_answers"):
            raise DatasetValidationError(
                f"Line {line_no}: factual task '{raw['task_id']}' requires 'factual_spec.reference_answers'."
            )
        factual_spec = FactualSpec(
            reference_answers=[str(x) for x in spec_raw["reference_answers"]],
            required_facts=[str(x) for x in spec_raw.get("required_facts", [])],
            forbidden_claims=[str(x) for x in spec_raw.get("forbidden_claims", [])],
            expected_language_markers=[
                str(x) for x in spec_raw.get("expected_language_markers", [])
            ],
            min_f1_threshold=float(spec_raw.get("min_f1_threshold", 0.5)),
        )
    else:
        spec_raw = raw.get("code_spec")
        if not isinstance(spec_raw, dict) or not spec_raw.get("entry_point"):
            raise DatasetValidationError(
                f"Line {line_no}: code task '{raw['task_id']}' requires 'code_spec.entry_point'."
            )
        default_forbidden = ["subprocess", "os.system", "eval", "exec"]
        code_spec = CodeSpec(
            entry_point=str(spec_raw["entry_point"]),
            test_cases=[str(x) for x in spec_raw.get("test_cases", [])],
            require_docstring=bool(spec_raw.get("require_docstring", True)),
            require_type_hints=bool(spec_raw.get("require_type_hints", False)),
            forbidden_imports=[
                str(x)
                for x in spec_raw.get("forbidden_imports", default_forbidden)
            ],
            expected_doc_keywords=[
                str(x) for x in spec_raw.get("expected_doc_keywords", [])
            ],
            timeout_seconds=float(spec_raw.get("timeout_seconds", 3.0)),
        )

    return EvalTask(
        task_id=str(raw["task_id"]),
        language=str(raw["language"]).lower(),
        category=category,
        prompt=str(raw["prompt"]),
        domain=str(raw.get("domain", "general")),
        difficulty=str(raw.get("difficulty", "medium")),
        system_prompt=(
            str(raw["system_prompt"]) if raw.get("system_prompt") is not None else None
        ),
        factual_spec=factual_spec,
        code_spec=code_spec,
        metadata=dict(raw.get("metadata", {})),
    )


def load_tasks(
    paths: list[Path],
    languages: set[str] | None = None,
    categories: set[str] | None = None,
) -> list[EvalTask]:
    """Load and validate EvalTask items from one or more JSONL files."""
    tasks: list[EvalTask] = []
    seen_ids: set[str] = set()

    for path in paths:
        if not path.exists():
            raise FileNotFoundError(f"Dataset file not found: {path}")

        with path.open("r", encoding="utf-8") as handle:
            for line_no, line in enumerate(handle, start=1):
                stripped = line.strip()
                if not stripped or stripped.startswith("#"):
                    continue
                try:
                    raw = json.loads(stripped)
                except json.JSONDecodeError as exc:
                    raise DatasetValidationError(
                        f"{path}:{line_no}: invalid JSON ({exc.msg})"
                    ) from exc
                if not isinstance(raw, dict):
                    raise DatasetValidationError(
                        f"{path}:{line_no}: expected JSON object per line."
                    )

                task = _parse_task(raw, line_no)
                if task.task_id in seen_ids:
                    raise DatasetValidationError(
                        f"{path}:{line_no}: duplicate task_id '{task.task_id}'."
                    )
                seen_ids.add(task.task_id)

                if languages and task.language not in languages:
                    continue
                if categories and task.category.value not in categories:
                    continue
                tasks.append(task)

    return tasks


def load_predictions(path: Path) -> dict[str, tuple[str, float]]:
    """Load pre-generated model predictions from a JSONL file.

    Each line requires {"task_id": "...", "output": "..."} and optional "latency_ms".
    """
    if not path.exists():
        raise FileNotFoundError(f"Predictions file not found: {path}")

    predictions: dict[str, tuple[str, float]] = {}
    with path.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                raw = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise DatasetValidationError(
                    f"{path}:{line_no}: invalid JSON ({exc.msg})"
                ) from exc

            if "task_id" not in raw or "output" not in raw:
                raise DatasetValidationError(
                    f"{path}:{line_no}: prediction requires 'task_id' and 'output'."
                )
            task_id = str(raw["task_id"])
            output = str(raw["output"])
            latency_ms = float(raw.get("latency_ms", 0.0))
            predictions[task_id] = (output, latency_ms)

    return predictions


def default_dataset_paths() -> list[Path]:
    """Return built-in benchmark dataset paths relative to the package root."""
    repo_root = Path(__file__).resolve().parent.parent
    datasets_dir = repo_root / "datasets"
    return [
        datasets_dir / "factual_id_regional.jsonl",
        datasets_dir / "code_id_regional.jsonl",
    ]
