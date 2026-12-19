# Indonesian & Regional-Language LLM Eval Suite

[![CI](https://github.com/nazaa-arch/indonesian-regional-llm-eval-suite/actions/workflows/ci.yml/badge.svg)](https://github.com/nazaa-arch/indonesian-regional-llm-eval-suite/actions/workflows/ci.yml) ![Update](https://img.shields.io/badge/label-update%20%7C%202026--12--19-2ea44f) ![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)

A zero-dependency Python CLI benchmark suite for evaluating **factual accuracy**, **hallucination resistance**, **regional-register adherence**, and **Python code quality** of Large Language Models (LLMs) across **Bahasa Indonesia (`id`)** and Indonesian regional languages: **Basa Jawa (`jv`)**, **Basa Sunda (`su`)**, **Baso Minangkabau (`min`)**, and **Basa Bali (`ban`)**.

---

## Purpose

General multilingual LLM benchmarks rarely test whether a model:
1. Answers Indonesian & regional cultural/civic/linguistic questions accurately without English fallback or hallucinated claims (e.g., Javanese *Krama Inggil* vs *Ngoko*, Sundanese *undak-usuk*, Balinese *Subak* & *Catur Brata Penyepian*).
2. Follows programming specifications written in Indonesian or regional languages while producing safe, typed, well-documented Python code that passes localized unit assertions (e.g., Rupiah formatting, 16-digit NIK validation, Javanese *Dina-Pasaran* calendar calculation).

This toolkit runs completely on the **Python standard library** (no `pip install` required) and works offline against saved model predictions (`.jsonl`), built-in mock baselines, or live OpenAI-compatible HTTP endpoints (OpenAI, Ollama, vLLM, OpenRouter).

---

## Key Features

- **Factual & Linguistic Evaluation (`id_llm_eval.metrics`)**
  - Text normalization aware of Indonesian/regional response prefixes (`Jawaban:`, `Wangsulan:`, `Waleran:`).
  - Exact Match, Token-level F1, and LCS-based ROUGE-L scoring.
  - Required-fact coverage checks + forbidden-claim hallucination penalties.
  - Target-language marker adherence checks.
- **Automated Code Quality & Execution (`id_llm_eval.code_eval`)**
  - Extracts Python solutions from markdown code blocks.
  - AST static analysis: syntax validity, entry-point existence, docstring & type annotation enforcement, localized docstring/comment keyword checks, and forbidden import/builtin blocking (`subprocess`, `os.system`, `eval`, `exec`).
  - Isolated subprocess execution (`python -I`) with per-test timeouts against task assertions.
- **Multi-Provider Model Adapters (`id_llm_eval.adapters`)**
  - `predictions`: Replay JSONL outputs from any model offline.
  - `mock-oracle` / `mock-noisy`: Deterministic smoke-test baselines.
  - `openai-compat`: Pure-stdlib HTTP client for any `/v1/chat/completions` API.
- **Reporting & Comparison (`id_llm_eval.reporter`)**
  - Terminal summary tables broken down by **category** and **language**.
  - Exportable JSON & Markdown reports.
  - Side-by-side `compare` subcommand computing per-language score deltas.

---

## Project Architecture

```text
indonesian-regional-llm-eval-suite/
├── id_llm_eval/
│   ├── __init__.py       # Public exports & package version
│   ├── __main__.py       # `python -m id_llm_eval` entrypoint
│   ├── models.py         # Dataclasses & enums (EvalTask, FactualSpec, CodeSpec, EvalReport)
│   ├── loader.py         # JSONL dataset/prediction loaders & schema validation
│   ├── metrics.py        # Normalization, Token F1, ROUGE-L, fact & hallucination scoring
│   ├── code_eval.py      # Code extraction, AST checks, isolated subprocess test runner
│   ├── adapters.py       # FilePredictions, MockBaseline, and OpenAICompatible adapters
│   ├── runner.py         # EvalRunner orchestrating tasks and aggregating summaries
│   ├── reporter.py       # Console, JSON, Markdown formatters & report comparison
│   └── cli.py            # CLI parser (`run`, `compare`, `validate`, `list-tasks`)
├── datasets/
│   ├── factual_id_regional.jsonl   # 15 factual & cultural QA tasks (id, jv, su, min, ban)
│   ├── code_id_regional.jsonl      # 8 Python coding tasks prompted in id, jv, su, min
│   └── sample_predictions.jsonl    # Ready-to-run offline sample predictions
├── tests/                # Comprehensive stdlib unittest suite
├── pyproject.toml
├── LICENSE
└── README.md
```

---

## Installation

Requires **Python 3.10+** (standard library only, zero external dependencies).

```bash
git clone https://github.com/<your-username>/indonesian-regional-llm-eval-suite.git
cd indonesian-regional-llm-eval-suite
```

Optionally install in editable mode to expose the `id-llm-eval` script:

```bash
pip install -e .
```

---

## Usage Examples

### 1. List Built-in Benchmark Tasks

```bash
python -m id_llm_eval list-tasks
python -m id_llm_eval list-tasks --languages jv su --categories code
```

### 2. Evaluate Sample Model Predictions Offline

```bash
python -m id_llm_eval run \
  --provider predictions \
  --predictions datasets/sample_predictions.jsonl \
  --model id-regional-assistant-v1 \
  --verbose \
  --json-out reports/sample.json \
  --md-out reports/sample.md
```

### 3. Run Smoke Baselines & Compare Reports

```bash
python -m id_llm_eval run --provider mock-noisy --json-out reports/noisy.json
python -m id_llm_eval run --provider mock-oracle --json-out reports/oracle.json
python -m id_llm_eval compare reports/noisy.json reports/oracle.json
```

### 4. Evaluate a Live OpenAI-Compatible Endpoint (e.g., Ollama / OpenAI)

```bash
# Local Ollama example (PowerShell)
python -m id_llm_eval run `
  --provider openai-compat `
  --model qwen2.5:7b `
  --base-url http://localhost:11434/v1 `
  --verbose
```

### 5. Validate Custom JSONL Datasets

```bash
python -m id_llm_eval validate datasets/factual_id_regional.jsonl datasets/code_id_regional.jsonl
```

---

## Running Tests

```bash
python -m unittest discover -s tests -v
```

---

## License

MIT License — see [LICENSE](LICENSE).
