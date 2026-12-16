"""Benchmark runner orchestrating factual and code evaluations."""

from __future__ import annotations

from collections import defaultdict
from datetime import datetime, timezone

from id_llm_eval.adapters import BaseModelAdapter
from id_llm_eval.code_eval import evaluate_code_response
from id_llm_eval.metrics import evaluate_factual_response
from id_llm_eval.models import (
    CategorySummary,
    EvalReport,
    EvalTask,
    TaskCategory,
    TaskResult,
)


def _summarize(results: list[TaskResult]) -> CategorySummary:
    total = len(results)
    if total == 0:
        return CategorySummary(0, 0, 0.0, 0.0, 0.0)
    passed = sum(1 for r in results if r.passed)
    avg_score = sum(r.overall_score for r in results) / total
    avg_latency = sum(r.latency_ms for r in results) / total
    return CategorySummary(
        total_tasks=total,
        passed_tasks=passed,
        pass_rate=round(passed / total, 4),
        avg_score=round(avg_score, 4),
        avg_latency_ms=round(avg_latency, 2),
    )


class EvalRunner:
    """Executes benchmark tasks against a model adapter and aggregates scores."""

    def __init__(self, adapter: BaseModelAdapter) -> None:
        self.adapter = adapter

    def evaluate_task(self, task: EvalTask) -> TaskResult:
        response = self.adapter.generate(task)

        if response.error:
            return TaskResult(
                task_id=task.task_id,
                language=task.language,
                category=task.category.value,
                domain=task.domain,
                passed=False,
                overall_score=0.0,
                metrics={"adapter_error": response.error},
                notes=[f"Adapter error: {response.error}"],
                raw_output=response.output_text,
                latency_ms=response.latency_ms,
            )

        if task.category == TaskCategory.FACTUAL:
            assert task.factual_spec is not None
            passed, score, metrics, notes = evaluate_factual_response(
                response.output_text, task.factual_spec
            )
        else:
            assert task.code_spec is not None
            passed, score, metrics, notes = evaluate_code_response(
                response.output_text, task.code_spec
            )

        return TaskResult(
            task_id=task.task_id,
            language=task.language,
            category=task.category.value,
            domain=task.domain,
            passed=passed,
            overall_score=score,
            metrics=metrics,
            notes=notes,
            raw_output=response.output_text,
            latency_ms=response.latency_ms,
        )

    def run(self, tasks: list[EvalTask], dataset_name: str = "custom") -> EvalReport:
        results = [self.evaluate_task(task) for task in tasks]

        by_cat_groups: dict[str, list[TaskResult]] = defaultdict(list)
        by_lang_groups: dict[str, list[TaskResult]] = defaultdict(list)
        for res in results:
            by_cat_groups[res.category].append(res)
            by_lang_groups[res.language].append(res)

        overall = _summarize(results)
        return EvalReport(
            model_name=self.adapter.name,
            dataset_name=dataset_name,
            created_at=datetime.now(timezone.utc).isoformat(),
            total_tasks=overall.total_tasks,
            passed_tasks=overall.passed_tasks,
            overall_pass_rate=overall.pass_rate,
            overall_score=overall.avg_score,
            by_category={k: _summarize(v) for k, v in sorted(by_cat_groups.items())},
            by_language={k: _summarize(v) for k, v in sorted(by_lang_groups.items())},
            results=results,
        )
