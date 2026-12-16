"""Model adapters for offline predictions, mock baselines, and OpenAI-compatible APIs."""

from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from abc import ABC, abstractmethod
from pathlib import Path

from id_llm_eval.loader import load_predictions
from id_llm_eval.models import EvalTask, ModelResponse


class BaseModelAdapter(ABC):
    """Abstract adapter interface for generating responses to benchmark tasks."""

    name: str

    @abstractmethod
    def generate(self, task: EvalTask) -> ModelResponse:
        """Generate a response for the given evaluation task."""


class FilePredictionsAdapter(BaseModelAdapter):
    """Adapter that replays pre-generated model responses from a JSONL file."""

    def __init__(self, predictions_path: Path, model_name: str | None = None) -> None:
        self.predictions_path = predictions_path
        self.name = model_name or predictions_path.stem
        self._predictions = load_predictions(predictions_path)

    def generate(self, task: EvalTask) -> ModelResponse:
        if task.task_id not in self._predictions:
            return ModelResponse(
                task_id=task.task_id,
                model_name=self.name,
                output_text="",
                latency_ms=0.0,
                error=f"No prediction found for task_id '{task.task_id}'",
            )
        output, latency_ms = self._predictions[task.task_id]
        return ModelResponse(
            task_id=task.task_id,
            model_name=self.name,
            output_text=output,
            latency_ms=latency_ms,
        )


class MockBaselineAdapter(BaseModelAdapter):
    """Deterministic zero-dependency adapter for smoke testing and CI baselines.

    Modes:
    - 'oracle': returns reference answers / metadata sample solutions if present
    - 'noisy': returns partial or Indonesian-fallback answers to simulate weak models
    """

    def __init__(self, mode: str = "oracle", model_name: str | None = None) -> None:
        if mode not in {"oracle", "noisy"}:
            raise ValueError("MockBaselineAdapter mode must be 'oracle' or 'noisy'.")
        self.mode = mode
        self.name = model_name or f"mock-{mode}"

    def generate(self, task: EvalTask) -> ModelResponse:
        start = time.perf_counter()
        if self.mode == "oracle":
            output = self._oracle_output(task)
        else:
            output = self._noisy_output(task)
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        return ModelResponse(
            task_id=task.task_id,
            model_name=self.name,
            output_text=output,
            latency_ms=round(elapsed_ms, 3),
        )

    @staticmethod
    def _oracle_output(task: EvalTask) -> str:
        sample = task.metadata.get("reference_solution")
        if sample:
            return str(sample)
        if task.factual_spec and task.factual_spec.reference_answers:
            return task.factual_spec.reference_answers[0]
        return ""

    @staticmethod
    def _noisy_output(task: EvalTask) -> str:
        if task.factual_spec:
            if task.factual_spec.forbidden_claims:
                return f"Maaf, kemungkinan jawabannya adalah {task.factual_spec.forbidden_claims[0]}."
            if task.factual_spec.reference_answers:
                words = task.factual_spec.reference_answers[0].split()
                return " ".join(words[: max(1, len(words) // 3)])
        if task.code_spec:
            return (
                "```python\n"
                f"def {task.code_spec.entry_point}(*args, **kwargs):\n"
                "    return None\n"
                "```"
            )
        return ""


class OpenAICompatibleAdapter(BaseModelAdapter):
    """Pure-stdlib HTTP adapter for OpenAI-compatible Chat Completions endpoints.

    Works with OpenAI, Ollama (`/v1`), vLLM, LM Studio, or OpenRouter.
    """

    def __init__(
        self,
        model: str,
        base_url: str = "https://api.openai.com/v1",
        api_key: str | None = None,
        temperature: float = 0.0,
        timeout_seconds: float = 30.0,
    ) -> None:
        self.model = model
        self.name = model
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key if api_key is not None else os.environ.get("OPENAI_API_KEY", "")
        self.temperature = temperature
        self.timeout_seconds = timeout_seconds

    def generate(self, task: EvalTask) -> ModelResponse:
        messages = []
        if task.system_prompt:
            messages.append({"role": "system", "content": task.system_prompt})
        messages.append({"role": "user", "content": task.prompt})

        payload = json.dumps(
            {
                "model": self.model,
                "messages": messages,
                "temperature": self.temperature,
            }
        ).encode("utf-8")

        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        req = urllib.request.Request(
            url=f"{self.base_url}/chat/completions",
            data=payload,
            headers=headers,
            method="POST",
        )

        start = time.perf_counter()
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_seconds) as resp:
                body = json.loads(resp.read().decode("utf-8"))
            elapsed_ms = (time.perf_counter() - start) * 1000.0
            content = body["choices"][0]["message"]["content"]
            return ModelResponse(
                task_id=task.task_id,
                model_name=self.name,
                output_text=content or "",
                latency_ms=round(elapsed_ms, 2),
            )
        except (urllib.error.URLError, KeyError, IndexError, json.JSONDecodeError) as exc:
            elapsed_ms = (time.perf_counter() - start) * 1000.0
            return ModelResponse(
                task_id=task.task_id,
                model_name=self.name,
                output_text="",
                latency_ms=round(elapsed_ms, 2),
                error=str(exc),
            )
