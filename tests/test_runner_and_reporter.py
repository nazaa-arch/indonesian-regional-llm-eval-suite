"""Integration tests for EvalRunner and report generation/comparison."""

import json
import tempfile
import unittest
from pathlib import Path

from id_llm_eval.adapters import FilePredictionsAdapter, MockBaselineAdapter
from id_llm_eval.loader import default_dataset_paths, load_tasks
from id_llm_eval.reporter import (
    compare_report_files,
    format_console_report,
    format_markdown_report,
    save_json_report,
    save_markdown_report,
)
from id_llm_eval.runner import EvalRunner


class TestRunnerAndReporter(unittest.TestCase):
    def test_oracle_passes_builtin_suite_and_beats_noisy(self) -> None:
        tasks = load_tasks(default_dataset_paths())

        oracle_report = EvalRunner(MockBaselineAdapter("oracle")).run(
            tasks, dataset_name="builtin"
        )
        noisy_report = EvalRunner(MockBaselineAdapter("noisy")).run(
            tasks, dataset_name="builtin"
        )

        self.assertEqual(oracle_report.total_tasks, len(tasks))
        self.assertEqual(oracle_report.passed_tasks, len(tasks))
        self.assertEqual(oracle_report.overall_pass_rate, 1.0)
        self.assertGreater(oracle_report.overall_score, 0.95)
        self.assertGreater(oracle_report.overall_score, noisy_report.overall_score)

        # Verify regional breakdown exists
        for lang in ("id", "jv", "su", "min", "ban"):
            self.assertIn(lang, oracle_report.by_language)

    def test_sample_predictions_pass_builtin_suite(self) -> None:
        repo_root = Path(__file__).resolve().parent.parent
        tasks = load_tasks(default_dataset_paths())
        adapter = FilePredictionsAdapter(
            repo_root / "datasets" / "sample_predictions.jsonl",
            model_name="id-regional-assistant-v1",
        )
        report = EvalRunner(adapter).run(tasks, dataset_name="builtin")
        self.assertEqual(report.passed_tasks, len(tasks))

        console = format_console_report(report, verbose=True)
        md = format_markdown_report(report)
        self.assertIn("id-regional-assistant-v1", console)
        self.assertIn("By Language:", console)
        self.assertIn("# LLM Evaluation Report", md)

    def test_save_and_compare_reports(self) -> None:
        tasks = load_tasks(default_dataset_paths(), languages={"id", "jv"})
        rep_a = EvalRunner(MockBaselineAdapter("noisy")).run(tasks, dataset_name="subset")
        rep_b = EvalRunner(MockBaselineAdapter("oracle")).run(tasks, dataset_name="subset")

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            path_a = tmp / "a.json"
            path_b = tmp / "b.json"
            path_md = tmp / "b.md"

            save_json_report(rep_a, path_a)
            save_json_report(rep_b, path_b)
            save_markdown_report(rep_b, path_md)

            loaded_b = json.loads(path_b.read_text(encoding="utf-8"))
            self.assertEqual(loaded_b["passed_tasks"], len(tasks))
            self.assertTrue(path_md.exists())

            diff = compare_report_files(path_a, path_b)
            self.assertIn("Model Comparison:", diff)
            self.assertIn("jv (Basa Jawa)", diff)


if __name__ == "__main__":
    unittest.main()
