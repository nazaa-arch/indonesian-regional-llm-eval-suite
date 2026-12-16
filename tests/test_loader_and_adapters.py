"""Unit tests for JSONL dataset loader, validator, and model adapters."""

import tempfile
import unittest
from pathlib import Path

from id_llm_eval.adapters import FilePredictionsAdapter, MockBaselineAdapter
from id_llm_eval.loader import (
    DatasetValidationError,
    default_dataset_paths,
    load_tasks,
)


class TestLoaderAndAdapters(unittest.TestCase):
    def test_default_datasets_load_and_filter(self) -> None:
        paths = default_dataset_paths()
        all_tasks = load_tasks(paths)
        self.assertGreaterEqual(len(all_tasks), 20)

        jv_code = load_tasks(paths, languages={"jv"}, categories={"code"})
        self.assertGreaterEqual(len(jv_code), 2)
        self.assertTrue(all(t.language == "jv" and t.category.value == "code" for t in jv_code))

    def test_loader_rejects_duplicate_ids_and_invalid_json(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            dup_file = tmp / "dup.jsonl"
            line = (
                '{"task_id": "t1", "language": "id", "category": "factual", '
                '"prompt": "Apa?", "factual_spec": {"reference_answers": ["Ya"]}}\n'
            )
            dup_file.write_text(line + line, encoding="utf-8")
            with self.assertRaises(DatasetValidationError):
                load_tasks([dup_file])

            bad_json = tmp / "bad.jsonl"
            bad_json.write_text("{not valid json}\n", encoding="utf-8")
            with self.assertRaises(DatasetValidationError):
                load_tasks([bad_json])

    def test_file_predictions_adapter(self) -> None:
        tasks = load_tasks(default_dataset_paths(), languages={"id"}, categories={"factual"})
        repo_root = Path(__file__).resolve().parent.parent
        pred_path = repo_root / "datasets" / "sample_predictions.jsonl"
        adapter = FilePredictionsAdapter(pred_path, model_name="sample-model")

        resp = adapter.generate(tasks[0])
        self.assertIsNone(resp.error)
        self.assertTrue(len(resp.output_text) > 0)

    def test_mock_baseline_adapters(self) -> None:
        tasks = load_tasks(default_dataset_paths())
        oracle = MockBaselineAdapter(mode="oracle")
        noisy = MockBaselineAdapter(mode="noisy")

        for task in tasks[:3]:
            o_resp = oracle.generate(task)
            n_resp = noisy.generate(task)
            self.assertIsNone(o_resp.error)
            self.assertIsNone(n_resp.error)
            self.assertNotEqual(o_resp.output_text, "")


if __name__ == "__main__":
    unittest.main()
