"""CLI end-to-end tests."""

import contextlib
import io
import tempfile
import unittest
from pathlib import Path

from id_llm_eval.cli import main


class TestCLI(unittest.TestCase):
    def test_cli_validate_and_list_tasks(self) -> None:
        repo_root = Path(__file__).resolve().parent.parent
        ds = repo_root / "datasets" / "factual_id_regional.jsonl"

        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = main(["validate", str(ds)])
        self.assertEqual(rc, 0)
        self.assertIn("Valid dataset(s):", buf.getvalue())

        buf2 = io.StringIO()
        with contextlib.redirect_stdout(buf2):
            rc2 = main(["list-tasks", "--languages", "jv", "su"])
        self.assertEqual(rc2, 0)
        self.assertIn("jv-fact-01", buf2.getvalue())
        self.assertIn("su-code-01", buf2.getvalue())

    def test_cli_run_and_compare(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            rep_a = tmp / "noisy.json"
            rep_b = tmp / "oracle.json"
            rep_md = tmp / "oracle.md"

            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc_a = main(
                    [
                        "run",
                        "--provider",
                        "mock-noisy",
                        "--languages",
                        "id",
                        "jv",
                        "--json-out",
                        str(rep_a),
                    ]
                )
            self.assertEqual(rc_a, 0)
            self.assertTrue(rep_a.exists())

            with contextlib.redirect_stdout(io.StringIO()):
                rc_b = main(
                    [
                        "run",
                        "--provider",
                        "mock-oracle",
                        "--languages",
                        "id",
                        "jv",
                        "--json-out",
                        str(rep_b),
                        "--md-out",
                        str(rep_md),
                    ]
                )
            self.assertEqual(rc_b, 0)
            self.assertTrue(rep_md.exists())

            cmp_buf = io.StringIO()
            with contextlib.redirect_stdout(cmp_buf):
                rc_cmp = main(["compare", str(rep_a), str(rep_b)])
            self.assertEqual(rc_cmp, 0)
            self.assertIn("Model Comparison:", cmp_buf.getvalue())

    def test_cli_missing_predictions_arg_returns_error(self) -> None:
        with contextlib.redirect_stderr(io.StringIO()):
            rc = main(["run", "--provider", "predictions"])
        self.assertEqual(rc, 2)


if __name__ == "__main__":
    unittest.main()
