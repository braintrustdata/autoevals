# AGENTS.md

This file provides guidance to coding agents when working with code in this repository. `AGENTS.md` is the source of truth; `CLAUDE.md` is a symlink for compatibility.

## Project Overview

Autoevals is a dual-language library (TypeScript + Python) for evaluating AI model outputs. It provides LLM-as-a-judge scorers, RAG metrics (RAGAS), embedding similarity, and heuristic scorers (Levenshtein, exact match, numeric and JSON diff). Developed by Braintrust.

## Commands

### TypeScript (in root directory)

```bash
pnpm install --frozen-lockfile          # Install dependencies
pnpm run build                          # Build JS (outputs to jsdist/)
pnpm run test --run                     # Run all JS tests once with vitest
pnpm run test --run js/llm.test.ts      # Run single test file
pnpm run test --run -t "test name"      # Run specific test by name
```

Pass vitest arguments directly after `pnpm run test`. `pnpm run test -- <args>` forwards a literal `--`, and vitest then ignores the filter and runs every file. `--run` exits after one pass instead of watching when attached to a terminal.

### Python (from root directory)

Python dependency management uses `uv` and the project metadata in `pyproject.toml`/`uv.lock`.

```bash
make develop                         # Set up .venv with dev + scipy extras and install pre-commit
source env.sh                        # Activate the .venv
uv sync --all-extras                 # Sync all optional dependency groups (CI-style)
uv run --all-extras pytest                                            # Run Python tests
uv run --all-extras pytest py/autoevals/test_llm.py                   # Run single test file
uv run --all-extras pytest -k "test_name"                             # Run tests matching pattern
uv run --extra dev nox                                                # Run tests against each openai version (latest from uv.lock + [tool.autoevals.matrix]), as CI does
uv run --extra dev nox -s "test_openai(2.54.0)" -- -k "test_name"      # Run one nox session, passing args to pytest
uv run --all-extras python -m build                                   # Build Python package
uv run --all-extras python -m twine check dist/*                      # Check package metadata
```

Run pytest with `--all-extras`: `test_litellm.py` needs the `litellm` extra, which `make develop` and `--extra dev --extra scipy` don't install, so its tests fail with `ModuleNotFoundError` there.

### Linting

```bash
uv run --extra dev pre-commit run --all-files    # Run all linters (black, ruff, prettier, codespell); same as `make fixup` in the activated venv
```

## Architecture

### Dual Implementation Pattern

The library maintains parallel implementations in TypeScript (`js/`) and Python (`py/autoevals/`). Both share:

- The same evaluation templates (`templates/*.yaml`; `py/autoevals/templates` is a symlink to it)
- The same `Score` shape: `{name, score (0-1, or null to skip), metadata}`
- The same scorer names and behavior, so a user gets the same score from either package. Keep changes to a shared scorer in step across both. The voice scorers (`Voice*`) are JS-only so far.

An LLM classifier is wired in several places: its prompt in `templates/<name>.yaml`, the import in `js/templates.ts`, the scorer in `js/llm.ts`, its `Evaluators` entry in `js/manifest.ts`, and the Python class in `py/autoevals/llm.py`. Grep an existing one (e.g. `humor`) to find each spot.

### Template System

YAML templates in `templates/` define LLM classifier prompts. Templates use Mustache syntax (`{{variable}}`). The `LLMClassifier` class loads these templates and handles:

- Prompt rendering with chain-of-thought (CoT) suffix
- Tool-based response parsing via `select_choice` function
- Score mapping from choice letters to numeric scores

Phrase a Y/N template's question so Y is the good outcome and scores 1, so a choice means the same in every scorer.

### Scorer Interfaces

Python scorers subclass `Scorer` (`py/autoevals/score.py`) and implement `_run_eval_sync`; override `_run_eval_async` for native async, since the default runs the sync version. Callers use `eval`, `eval_async`, or call the scorer directly. TypeScript scorers are functions that take `{output, expected, ...}` and return a `Score` or a promise of one (`js/score.ts`).

## CI and Releases

- Publishing is handled by trusted publishing workflows documented in `docs/PUBLISHING.md`.
- JavaScript and Python package versions must stay in sync between `package.json` and `py/autoevals/version.py`; CI enforces this via `.github/workflows/version-sync.yaml` and `.github/scripts/check_version_sync.py`.
- CI runs the Python tests through nox on Python 3.10-3.14, and the JS tests on Node 20, 22 and 24 against both zod 3 and zod 4 (a peer dependency, `^3.25.0 || ^4.0.0`), so changes need to work across those ranges.

## Testing Notes

- Before merging a new scorer or prompt change, run it on real traces and report how it scored them. Passing mocked tests don't show that the prompt judges correctly.
- Python tests use `pytest` with `respx` for HTTP mocking. With openai 3, which uses httpx2, `conftest.py` switches respx to the `httpcore2` mocker from `pytest-httpx2`
- TypeScript tests use `vitest` with `msw` for HTTP mocking
- Test files are colocated: `test_*.py` (Python), `*.test.ts` (TypeScript)

### API Keys

Some tests call real APIs (in the embeddings, moderation and RAGAS tests in both languages, and some Python `llm` and `partial` tests). They need `OPENAI_API_KEY` or `BRAINTRUST_API_KEY`, which CI provides; without keys they fail with auth errors while the mocked tests pass. Keys can go in `.env` (see `.env.example`), which mise loads.

Requests go to `OPENAI_BASE_URL` when set, otherwise to the Braintrust gateway (`https://gateway.braintrust.dev`, or `BRAINTRUST_AI_GATEWAY_URL`), which uses `BRAINTRUST_API_KEY` first. With only an OpenAI key, also set `OPENAI_BASE_URL=https://api.openai.com/v1`, or the key is sent to the gateway and rejected.
