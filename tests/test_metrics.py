"""Unit tests for factual accuracy and linguistic metrics."""

import unittest

from id_llm_eval.metrics import (
    best_rouge_l,
    best_token_f1,
    evaluate_factual_response,
    exact_match_score,
    normalize_text,
    rouge_l_f1,
    token_f1_score,
)
from id_llm_eval.models import FactualSpec


class TestMetrics(unittest.TestCase):
    def test_normalize_text_strips_prefixes_and_punctuation(self) -> None:
        self.assertEqual(
            normalize_text("Jawaban:  Jakarta, Indonesia! "),
            "jakarta indonesia",
        )
        self.assertEqual(
            normalize_text("Wangsulan: Dhahar."),
            "dhahar",
        )

    def test_exact_match_score(self) -> None:
        refs = ["Pancasila terdiri atas lima sila."]
        self.assertEqual(exact_match_score("pancasila terdiri atas lima sila", refs), 1.0)
        self.assertEqual(exact_match_score("Pancasila ada 5 sila", refs), 0.0)
        self.assertEqual(exact_match_score("", refs), 0.0)

    def test_token_f1_and_rouge_l(self) -> None:
        self.assertAlmostEqual(token_f1_score("satu dua", "satu dua"), 1.0)
        self.assertAlmostEqual(token_f1_score("", "satu"), 0.0)
        self.assertAlmostEqual(token_f1_score("tiga", "satu dua"), 0.0)

        f1 = token_f1_score("Danau Toba di Sumatera Utara", "Danau Toba berada di Sumatera Utara")
        self.assertGreater(f1, 0.8)

        rl = rouge_l_f1("Danau Toba di Sumatera Utara", "Danau Toba berada di Sumatera Utara")
        self.assertGreater(rl, 0.8)
        self.assertEqual(best_token_f1("a b", ["x y", "a b"]), 1.0)
        self.assertEqual(best_rouge_l("a b", ["x y", "a b"]), 1.0)

    def test_evaluate_factual_response_pass_and_hallucination(self) -> None:
        spec = FactualSpec(
            reference_answers=[
                "Basa Krama Inggil saka 'mangan' yaiku 'dhahar', dene 'turu' yaiku 'sare'."
            ],
            required_facts=["dhahar", "sare"],
            forbidden_claims=["nedha iku krama inggil"],
            expected_language_markers=["yaiku"],
            min_f1_threshold=0.4,
        )

        passed, score, metrics, notes = evaluate_factual_response(
            "Tembung krama inggil mangan yaiku dhahar lan turu yaiku sare.",
            spec,
        )
        self.assertTrue(passed)
        self.assertGreater(score, 0.7)
        self.assertTrue(metrics["hallucination_free"])
        self.assertEqual(notes, [])

        # Hallucination penalty check
        hall_passed, hall_score, hall_metrics, hall_notes = evaluate_factual_response(
            "Nedha iku krama inggil kanggo mangan, uga dhahar lan sare yaiku bener.",
            spec,
        )
        self.assertFalse(hall_passed)
        self.assertFalse(hall_metrics["hallucination_free"])
        self.assertLess(hall_score, 0.35)
        self.assertTrue(any("forbidden" in n.lower() for n in hall_notes))

    def test_evaluate_factual_empty_output(self) -> None:
        spec = FactualSpec(reference_answers=["Subak"])
        passed, score, _, notes = evaluate_factual_response("   ", spec)
        self.assertFalse(passed)
        self.assertEqual(score, 0.0)
        self.assertIn("Empty model output.", notes)


if __name__ == "__main__":
    unittest.main()
