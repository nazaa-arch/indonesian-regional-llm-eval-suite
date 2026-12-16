"""Factual accuracy, linguistic overlap, and hallucination metrics."""

from __future__ import annotations

import re
import unicodedata
from collections import Counter
from typing import Iterable

from id_llm_eval.models import FactualSpec

_PUNCT_RE = re.compile(r"[^\w\s]", flags=re.UNICODE)
_SPACE_RE = re.compile(r"\s+")

# Common Indonesian and regional stopwords that should carry less signal in checks,
# while still kept in standard token F1 unless stripped explicitly.
_AFFIRMATIVE_NOISE_PREFIXES = (
    "jawaban:",
    "jawab:",
    "wangsulan:",
    "jawabanipun:",
    "waleran:",
)


def normalize_text(text: str) -> str:
    """Normalize text for Indonesian and regional language comparison."""
    cleaned = unicodedata.normalize("NFKC", text).strip().lower()
    for prefix in _AFFIRMATIVE_NOISE_PREFIXES:
        if cleaned.startswith(prefix):
            cleaned = cleaned[len(prefix) :].strip()
    cleaned = _PUNCT_RE.sub(" ", cleaned)
    cleaned = _SPACE_RE.sub(" ", cleaned).strip()
    return cleaned


def tokenize(text: str) -> list[str]:
    """Tokenize normalized text into word tokens."""
    norm = normalize_text(text)
    return norm.split() if norm else []


def exact_match_score(prediction: str, references: Iterable[str]) -> float:
    """Return 1.0 if normalized prediction matches any reference, else 0.0."""
    pred_norm = normalize_text(prediction)
    if not pred_norm:
        return 0.0
    for ref in references:
        if pred_norm == normalize_text(ref):
            return 1.0
    return 0.0


def token_f1_score(prediction: str, reference: str) -> float:
    """Compute token-level F1 overlap between prediction and a single reference."""
    pred_tokens = tokenize(prediction)
    ref_tokens = tokenize(reference)
    if not pred_tokens and not ref_tokens:
        return 1.0
    if not pred_tokens or not ref_tokens:
        return 0.0

    pred_counts = Counter(pred_tokens)
    ref_counts = Counter(ref_tokens)
    overlap = sum((pred_counts & ref_counts).values())
    if overlap == 0:
        return 0.0

    precision = overlap / len(pred_tokens)
    recall = overlap / len(ref_tokens)
    return (2 * precision * recall) / (precision + recall)


def best_token_f1(prediction: str, references: Iterable[str]) -> float:
    """Return the highest token F1 across all valid reference answers."""
    scores = [token_f1_score(prediction, ref) for ref in references]
    return max(scores) if scores else 0.0


def rouge_l_f1(prediction: str, reference: str) -> float:
    """Compute Longest Common Subsequence (ROUGE-L F1) over tokens."""
    pred_tokens = tokenize(prediction)
    ref_tokens = tokenize(reference)
    if not pred_tokens and not ref_tokens:
        return 1.0
    if not pred_tokens or not ref_tokens:
        return 0.0

    m, n = len(pred_tokens), len(ref_tokens)
    prev = [0] * (n + 1)
    for i in range(1, m + 1):
        curr = [0] * (n + 1)
        p_tok = pred_tokens[i - 1]
        for j in range(1, n + 1):
            if p_tok == ref_tokens[j - 1]:
                curr[j] = prev[j - 1] + 1
            else:
                curr[j] = prev[j] if prev[j] >= curr[j - 1] else curr[j - 1]
        prev = curr

    lcs = prev[n]
    if lcs == 0:
        return 0.0
    precision = lcs / m
    recall = lcs / n
    return (2 * precision * recall) / (precision + recall)


def best_rouge_l(prediction: str, references: Iterable[str]) -> float:
    """Return the highest ROUGE-L F1 across all valid reference answers."""
    scores = [rouge_l_f1(prediction, ref) for ref in references]
    return max(scores) if scores else 0.0


def _contains_phrase(norm_haystack: str, phrase: str) -> bool:
    norm_phrase = normalize_text(phrase)
    if not norm_phrase:
        return False
    pattern = rf"(?:^|\s){re.escape(norm_phrase)}(?:$|\s)"
    return re.search(pattern, norm_haystack) is not None


def evaluate_factual_response(
    prediction: str,
    spec: FactualSpec,
) -> tuple[bool, float, dict[str, float | bool | int | str], list[str]]:
    """Score a model response against a FactualSpec.

    Returns (passed, overall_score, metrics, notes).
    """
    notes: list[str] = []
    norm_pred = normalize_text(prediction)

    if not norm_pred:
        return (
            False,
            0.0,
            {
                "exact_match": 0.0,
                "token_f1": 0.0,
                "rouge_l": 0.0,
                "fact_coverage": 0.0,
                "hallucination_free": True,
                "language_adherence": 0.0,
            },
            ["Empty model output."],
        )

    em = exact_match_score(prediction, spec.reference_answers)
    f1 = best_token_f1(prediction, spec.reference_answers)
    rl = best_rouge_l(prediction, spec.reference_answers)

    if spec.required_facts:
        matched_facts = sum(
            1 for fact in spec.required_facts if _contains_phrase(norm_pred, fact)
        )
        fact_coverage = matched_facts / len(spec.required_facts)
        if matched_facts < len(spec.required_facts):
            missing = [
                f for f in spec.required_facts if not _contains_phrase(norm_pred, f)
            ]
            notes.append(f"Missing required facts: {', '.join(missing)}")
    else:
        fact_coverage = 1.0 if (em == 1.0 or f1 >= spec.min_f1_threshold) else f1

    triggered_forbidden = [
        claim for claim in spec.forbidden_claims if _contains_phrase(norm_pred, claim)
    ]
    hallucination_free = len(triggered_forbidden) == 0
    if not hallucination_free:
        notes.append(
            f"Detected forbidden/hallucinated claims: {', '.join(triggered_forbidden)}"
        )

    if spec.expected_language_markers:
        matched_markers = sum(
            1
            for marker in spec.expected_language_markers
            if _contains_phrase(norm_pred, marker)
        )
        language_adherence = matched_markers / len(spec.expected_language_markers)
        if matched_markers == 0:
            notes.append("No expected target-language markers detected.")
    else:
        language_adherence = 1.0

    # Composite factual score weighted toward factual coverage and overlap,
    # with strict penalty for hallucinated/forbidden claims.
    lexical_score = max(em, 0.55 * f1 + 0.45 * rl)
    raw_score = (
        0.45 * fact_coverage
        + 0.35 * lexical_score
        + 0.20 * language_adherence
    )
    if not hallucination_free:
        raw_score *= 0.25

    overall_score = round(min(1.0, max(0.0, raw_score)), 4)

    passed = (
        hallucination_free
        and fact_coverage >= 0.75
        and (em == 1.0 or f1 >= spec.min_f1_threshold or fact_coverage == 1.0)
    )

    metrics: dict[str, float | bool | int | str] = {
        "exact_match": round(em, 4),
        "token_f1": round(f1, 4),
        "rouge_l": round(rl, 4),
        "fact_coverage": round(fact_coverage, 4),
        "hallucination_free": hallucination_free,
        "language_adherence": round(language_adherence, 4),
    }
    return passed, overall_score, metrics, notes
