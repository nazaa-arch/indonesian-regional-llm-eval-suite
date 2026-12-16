"""Code extraction, static AST inspection, and isolated execution evaluator."""

from __future__ import annotations

import ast
import re
import subprocess
import sys
from typing import Any

from id_llm_eval.metrics import normalize_text
from id_llm_eval.models import CodeSpec

_FENCED_CODE_RE = re.compile(
    r"```(?:python|py)?\s*\n(.*?)```",
    flags=re.DOTALL | re.IGNORECASE,
)


def extract_python_code(output_text: str) -> str:
    """Extract Python source code from markdown fences or return stripped raw text."""
    matches = _FENCED_CODE_RE.findall(output_text)
    if matches:
        # Prefer the longest code block if multiple exist (e.g., snippet + solution)
        return max((m.strip() for m in matches), key=len, default="")
    return output_text.strip()


def _analyze_ast(
    source: str, spec: CodeSpec
) -> tuple[bool, list[str], dict[str, Any]]:
    """Parse and inspect Python AST for safety, entry point, docstrings, and types."""
    issues: list[str] = []
    info: dict[str, Any] = {
        "syntax_valid": False,
        "has_entry_point": False,
        "has_docstring": False,
        "has_type_hints": False,
        "doc_keyword_coverage": 0.0,
        "safety_ok": True,
        "branch_count": 0,
    }

    if not source:
        issues.append("No Python code found in output.")
        return False, issues, info

    try:
        tree = ast.parse(source)
    except SyntaxError as exc:
        issues.append(f"SyntaxError at line {exc.lineno}: {exc.msg}")
        return False, issues, info

    info["syntax_valid"] = True
    forbidden_set = set(spec.forbidden_imports)
    collected_docstrings: list[str] = []
    branch_nodes = (ast.If, ast.For, ast.While, ast.Try, ast.With, ast.IfExp)

    for node in ast.walk(tree):
        if isinstance(node, branch_nodes):
            info["branch_count"] += 1

        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                if alias.name in forbidden_set or root in forbidden_set:
                    info["safety_ok"] = False
                    issues.append(f"Forbidden import detected: {alias.name}")

        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            root = mod.split(".")[0]
            if mod in forbidden_set or root in forbidden_set:
                info["safety_ok"] = False
                issues.append(f"Forbidden import detected: {mod}")

        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in forbidden_set:
                info["safety_ok"] = False
                issues.append(f"Forbidden builtin call detected: {node.func.id}")
            elif isinstance(node.func, ast.Attribute):
                dotted = (
                    f"{node.func.value.id}.{node.func.attr}"
                    if isinstance(node.func.value, ast.Name)
                    else node.func.attr
                )
                if dotted in forbidden_set or node.func.attr in forbidden_set:
                    info["safety_ok"] = False
                    issues.append(f"Forbidden attribute call detected: {dotted}")

        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if node.name == spec.entry_point:
                info["has_entry_point"] = True
                doc = ast.get_docstring(node)
                if doc:
                    info["has_docstring"] = True
                    collected_docstrings.append(doc)
                has_arg_ann = any(arg.annotation is not None for arg in node.args.args)
                if has_arg_ann or node.returns is not None:
                    info["has_type_hints"] = True

        elif isinstance(node, ast.ClassDef) and node.name == spec.entry_point:
            info["has_entry_point"] = True
            doc = ast.get_docstring(node)
            if doc:
                info["has_docstring"] = True
                collected_docstrings.append(doc)

    module_doc = ast.get_docstring(tree)
    if module_doc:
        collected_docstrings.append(module_doc)
        if not info["has_docstring"]:
            info["has_docstring"] = True

    if not info["has_entry_point"]:
        issues.append(f"Missing required entry point '{spec.entry_point}'.")

    if spec.require_docstring and not info["has_docstring"]:
        issues.append("Missing docstring on target function/class.")

    if spec.require_type_hints and not info["has_type_hints"]:
        issues.append("Missing type annotations on target function.")

    if spec.expected_doc_keywords:
        combined_doc = normalize_text(" ".join(collected_docstrings))
        # Also check inline comments if docstring didn't cover everything
        comment_lines = [
            line.split("#", 1)[1] for line in source.splitlines() if "#" in line
        ]
        combined_text = f"{combined_doc} {normalize_text(' '.join(comment_lines))}".strip()
        hits = sum(
            1
            for kw in spec.expected_doc_keywords
            if normalize_text(kw) in combined_text
        )
        info["doc_keyword_coverage"] = hits / len(spec.expected_doc_keywords)
        if hits == 0:
            issues.append("Docstring/comments lack expected localized keywords.")
    else:
        info["doc_keyword_coverage"] = 1.0 if info["has_docstring"] else 0.5

    return info["syntax_valid"] and info["safety_ok"], issues, info


def _run_test_cases(
    source: str, test_cases: list[str], timeout_seconds: float
) -> tuple[int, int, list[str]]:
    """Execute each test assertion against candidate source in an isolated subprocess."""
    passed_count = 0
    failures: list[str] = []

    for idx, assertion in enumerate(test_cases, start=1):
        harness = f"{source}\n\n# --- Test Case {idx} ---\n{assertion}\n"
        try:
            proc = subprocess.run(
                [sys.executable, "-I", "-c", harness],
                capture_output=True,
                text=True,
                timeout=timeout_seconds,
                check=False,
            )
            if proc.returncode == 0:
                passed_count += 1
            else:
                err_msg = (proc.stderr or proc.stdout or "").strip().splitlines()
                tail = err_msg[-1] if err_msg else f"Exit code {proc.returncode}"
                failures.append(f"Test {idx} failed: {tail}")
        except subprocess.TimeoutExpired:
            failures.append(f"Test {idx} timed out after {timeout_seconds}s")

    return passed_count, len(test_cases), failures


def evaluate_code_response(
    output_text: str,
    spec: CodeSpec,
) -> tuple[bool, float, dict[str, float | bool | int | str], list[str]]:
    """Evaluate generated Python code for correctness, safety, and quality."""
    source = extract_python_code(output_text)
    can_execute, notes, info = _analyze_ast(source, spec)

    tests_passed = 0
    tests_total = len(spec.test_cases)
    if can_execute and info["has_entry_point"] and tests_total > 0:
        tests_passed, tests_total, test_failures = _run_test_cases(
            source, spec.test_cases, spec.timeout_seconds
        )
        notes.extend(test_failures)
    elif tests_total == 0 and can_execute and info["has_entry_point"]:
        tests_passed = 0

    test_pass_rate = (tests_passed / tests_total) if tests_total > 0 else 1.0

    # Quality rubric score (0..1); unparseable code receives 0.0 overall.
    if not info["syntax_valid"]:
        quality_score = 0.0
        overall_score = 0.0
    else:
        quality_components: list[float] = [
            1.0,  # syntax_valid
            1.0 if info["safety_ok"] else 0.0,
            1.0 if info["has_entry_point"] else 0.0,
        ]
        if spec.require_docstring:
            quality_components.append(1.0 if info["has_docstring"] else 0.0)
        if spec.require_type_hints:
            quality_components.append(1.0 if info["has_type_hints"] else 0.0)
        if spec.expected_doc_keywords:
            quality_components.append(float(info["doc_keyword_coverage"]))

        quality_score = sum(quality_components) / len(quality_components)
        overall_score = round(0.65 * test_pass_rate + 0.35 * quality_score, 4)

    passed = (
        info["syntax_valid"]
        and info["safety_ok"]
        and info["has_entry_point"]
        and (tests_total == 0 or tests_passed == tests_total)
        and (not spec.require_docstring or info["has_docstring"])
        and (not spec.require_type_hints or info["has_type_hints"])
    )

    metrics: dict[str, float | bool | int | str] = {
        "syntax_valid": info["syntax_valid"],
        "safety_ok": info["safety_ok"],
        "has_entry_point": info["has_entry_point"],
        "has_docstring": info["has_docstring"],
        "has_type_hints": info["has_type_hints"],
        "doc_keyword_coverage": round(float(info["doc_keyword_coverage"]), 4),
        "tests_passed": tests_passed,
        "tests_total": tests_total,
        "test_pass_rate": round(test_pass_rate, 4),
        "quality_score": round(quality_score, 4),
        "branch_count": int(info["branch_count"]),
    }
    return passed, overall_score, metrics, notes
