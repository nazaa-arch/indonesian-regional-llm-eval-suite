"""Core data models for the Indonesian & Regional-Language LLM Eval Suite."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any


class LanguageCode(str, Enum):
    """Supported Indonesian and regional language ISO-like codes."""

    INDONESIAN = "id"
    JAVANESE = "jv"
    SUNDANESE = "su"
    MINANGKABAU = "min"
    BALINESE = "ban"

    @classmethod
    def label(cls, code: str) -> str:
        labels = {
            "id": "Bahasa Indonesia",
            "jv": "Basa Jawa",
            "su": "Basa Sunda",
            "min": "Baso Minangkabau",
            "ban": "Basa Bali",
        }
        return labels.get(code, code)


class TaskCategory(str, Enum):
    """Supported evaluation task categories."""

    FACTUAL = "factual"
    CODE = "code"


@dataclass(frozen=True)
class FactualSpec:
    """Ground truth specification for factual and cultural QA tasks."""

    reference_answers: list[str]
    required_facts: list[str] = field(default_factory=list)
    forbidden_claims: list[str] = field(default_factory=list)
    expected_language_markers: list[str] = field(default_factory=list)
    min_f1_threshold: float = 0.5


@dataclass(frozen=True)
class CodeSpec:
    """Specification for code generation and quality evaluation tasks."""

    entry_point: str
    test_cases: list[str]
    require_docstring: bool = True
    require_type_hints: bool = False
    forbidden_imports: list[str] = field(
        default_factory=lambda: ["subprocess", "os.system", "eval", "exec"]
    )
    expected_doc_keywords: list[str] = field(default_factory=list)
    timeout_seconds: float = 3.0


@dataclass(frozen=True)
class EvalTask:
    """A single benchmark task in Indonesian or a regional language."""

    task_id: str
    language: str
    category: TaskCategory
    prompt: str
    domain: str = "general"
    difficulty: str = "medium"
    system_prompt: str | None = None
    factual_spec: FactualSpec | None = None
    code_spec: CodeSpec | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ModelResponse:
    """Normalized response returned by a model adapter."""

    task_id: str
    model_name: str
    output_text: str
    latency_ms: float = 0.0
    error: str | None = None


@dataclass
class TaskResult:
    """Evaluation outcome for a single benchmark task."""

    task_id: str
    language: str
    category: str
    domain: str
    passed: bool
    overall_score: float
    metrics: dict[str, float | bool | int | str]
    notes: list[str] = field(default_factory=list)
    raw_output: str = ""
    latency_ms: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class CategorySummary:
    """Aggregated evaluation summary for a category or language slice."""

    total_tasks: int
    passed_tasks: int
    pass_rate: float
    avg_score: float
    avg_latency_ms: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class EvalReport:
    """Complete benchmark report across all evaluated tasks."""

    model_name: str
    dataset_name: str
    created_at: str
    total_tasks: int
    passed_tasks: int
    overall_pass_rate: float
    overall_score: float
    by_category: dict[str, CategorySummary]
    by_language: dict[str, CategorySummary]
    results: list[TaskResult]

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_name": self.model_name,
            "dataset_name": self.dataset_name,
            "created_at": self.created_at,
            "total_tasks": self.total_tasks,
            "passed_tasks": self.passed_tasks,
            "overall_pass_rate": self.overall_pass_rate,
            "overall_score": self.overall_score,
            "by_category": {k: v.to_dict() for k, v in self.by_category.items()},
            "by_language": {k: v.to_dict() for k, v in self.by_language.items()},
            "results": [r.to_dict() for r in self.results],
        }
