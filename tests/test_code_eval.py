"""Unit tests for Python code extraction, AST inspection, and execution evaluator."""

import unittest

from id_llm_eval.code_eval import evaluate_code_response, extract_python_code
from id_llm_eval.models import CodeSpec


class TestCodeEval(unittest.TestCase):
    def test_extract_python_code_prefers_longest_block(self) -> None:
        text = (
            "Berikut contoh:\n```python\nx = 1\n```\n"
            "Solusi lengkap:\n```python\ndef tambah(a: int, b: int) -> int:\n    return a + b\n```"
        )
        extracted = extract_python_code(text)
        self.assertIn("def tambah", extracted)
        self.assertNotIn("x = 1", extracted)

    def test_evaluate_valid_indonesian_code_passes(self) -> None:
        spec = CodeSpec(
            entry_point="format_rupiah",
            test_cases=[
                "assert format_rupiah(1000) == 'Rp 1.000'",
                "assert format_rupiah(0) == 'Rp 0'",
            ],
            require_docstring=True,
            require_type_hints=True,
            expected_doc_keywords=["rupiah"],
        )
        output = (
            "```python\n"
            "def format_rupiah(nominal: int) -> str:\n"
            '    """Memformat angka menjadi string Rupiah."""\n'
            "    return f'Rp {nominal:,}'.replace(',', '.')\n"
            "```"
        )
        passed, score, metrics, notes = evaluate_code_response(output, spec)
        self.assertTrue(passed)
        self.assertAlmostEqual(score, 1.0)
        self.assertEqual(metrics["tests_passed"], 2)
        self.assertEqual(notes, [])

    def test_evaluate_forbidden_import_blocked(self) -> None:
        spec = CodeSpec(
            entry_point="halo",
            test_cases=["assert halo() == 'ok'"],
            require_docstring=False,
        )
        output = (
            "```python\n"
            "import subprocess\n"
            "def halo():\n"
            "    return 'ok'\n"
            "```"
        )
        passed, score, metrics, notes = evaluate_code_response(output, spec)
        self.assertFalse(passed)
        self.assertFalse(metrics["safety_ok"])
        self.assertEqual(metrics["tests_passed"], 0)
        self.assertLess(score, 0.5)
        self.assertTrue(any("Forbidden import" in n for n in notes))

    def test_evaluate_missing_type_hints_and_docstring_fails(self) -> None:
        spec = CodeSpec(
            entry_point="kali",
            test_cases=["assert kali(2, 3) == 6"],
            require_docstring=True,
            require_type_hints=True,
        )
        output = "def kali(a, b):\n    return a * b\n"
        passed, _, metrics, notes = evaluate_code_response(output, spec)
        self.assertFalse(passed)
        self.assertFalse(metrics["has_docstring"])
        self.assertFalse(metrics["has_type_hints"])
        self.assertEqual(metrics["tests_passed"], 1)
        self.assertTrue(len(notes) >= 2)

    def test_evaluate_syntax_error_and_timeout(self) -> None:
        spec = CodeSpec(
            entry_point="loop",
            test_cases=["loop()"],
            require_docstring=False,
            timeout_seconds=0.3,
        )
        bad_syntax = "def loop(:\n    pass"
        passed, score, metrics, _ = evaluate_code_response(bad_syntax, spec)
        self.assertFalse(passed)
        self.assertFalse(metrics["syntax_valid"])
        self.assertEqual(score, 0.0)

        infinite = "def loop():\n    while True:\n        pass\n"
        t_passed, _, t_metrics, t_notes = evaluate_code_response(infinite, spec)
        self.assertFalse(t_passed)
        self.assertEqual(t_metrics["tests_passed"], 0)
        self.assertTrue(any("timed out" in n for n in t_notes))


if __name__ == "__main__":
    unittest.main()
