<!-- SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# AGENTS.md

Guide for AI agents (Cursor, Windsurf, Claude Code, etc.) working in the Safe-Synthesizer repo.

This project loads local developer preferences from @AGENTS.local.md. You MUST read this file if it exists and give its instructions top priority.

## Temporary requirement: MkDocs / Fern migration

For documentation pages under `docs/`, agents MUST update the paired `.md` and
`.mdx` files in the same change. They are independent sources with no automatic
prose synchronization: `.md` serves production MkDocs, while `.mdx` serves Fern.
Keep their content equivalent using each renderer's syntax. New prose pages need
both formats and entries in `mkdocs.yml` and `docs/fern/versions/nightly.yml`.
Do not remove legacy pages or MkDocs configuration during the migration.

For tutorial notebooks, edit the authoritative Jupytext sources in
`docs/notebook_source/`. Follow the [tutorial notebook file rules](CONTRIBUTING.md#tutorial-notebook-files)
to regenerate the runnable notebooks and Fern reading pages.
Standalone maintainer/repository Markdown without an MDX counterpart does not
need one. Do not update frozen release snapshots for routine changes.
Verify both renderers with `mise run docs:build` and `mise run docs:fern:check`.
See [the migration guide](docs/fern/FERN_MIGRATION.md#required-during-migration-update-both-formats)
for the full authoring and cutover workflow. Keep this requirement until cutover
and legacy-source cleanup are complete.

## Skills

Repo-specific skills live in `.agents/skills/`; see `.agents/README.md` for the catalog. Read a skill when the task matches its scope instead of copying workflow details into this file.

Pull request review comments: before drafting or posting new findings, use the `github-cli` skill and follow its review-comment format, approval, attribution, and handling contract.

Durable implementation guidance belongs with the code it describes: function and class docstrings for public contracts and source comments for local invariants. Test-suite guidance belongs in `tests/TESTING.md`.

## Repo Conventions

See [STYLE_GUIDE.md](STYLE_GUIDE.md) for detailed code style conventions (Python, markdown, Dockerfiles, shell scripts, testing, config files, docstrings).

Use `uv` for everything -- never `pip` or raw `python`. Python 3.11–3.14 with modern syntax (`X | Y`, `list[str]`, `Self`).

Common commands: `mise run test` (unit tests), `mise run format` (auto-fix formatting + lint + copyright), `mise run check` (all read-only local quality checks), `mise run check ::: test` (the local pre-PR gate), and `mise run check:type` (ty only). Always use mise tasks or the wrapper scripts in `tools/` instead of running `ruff` or `ty` directly. Use `uv run` for Python execution. When in doubt, inspect `mise tasks` and `uv run --frozen pytest --markers`.

The canonical `uv sync` command for a full GPU/dev environment is:

```bash
uv sync --frozen --extra cu129 --extra engine --group dev
```

Bare `uv sync --frozen` (without extras) installs an incomplete environment -- `ty`, import checks, and GPU tests will fail.

The CPU/CUDA optional-dependency and `[tool.uv.sources]`/`[[tool.uv.index]]` sections of `pyproject.toml` are generated from `cuda_deps.toml` by `tools/gen_cuda_deps.py` -- never hand-edit the `# >>> BEGIN GENERATED ... <<<` blocks in `pyproject.toml`. To add or change a CUDA/CPU dependency, edit `cuda_deps.toml`, then run `uv run --frozen tools/gen_cuda_deps.py cuda_deps.toml --pyproject pyproject.toml` followed by `mise run lock:update`. `mise run check:lock` verifies both are in sync with `cuda_deps.toml`.

Feature branches off `main`. Branch names often include an issue number prefix (e.g., `<author>/123-short-name`).

Do not commit unless the user asks for a commit or PR work. When committing, all commits require DCO sign-off and GPG signing. Always use `git commit --signoff --gpg-sign` (or `-s -S`) -- never write the `Signed-off-by` trailer manually, and never pass `--no-gpg-sign`.

When creating or updating a pull request, complete the Human review section in `.github/PULL_REQUEST_TEMPLATE.md` accurately. Keep its default checkbox unless a human explicitly confirms a higher review level; then select exactly that level and report only review or verification the human confirmed.

Shell scripting: never use `~` inside double-quoted strings -- it does not expand. Use `$HOME` or an absolute path instead.

Testing gotchas: `asyncio_mode = auto` in `pytest.ini` -- async tests work without `@pytest.mark.asyncio`. The `unit_test` marker is deprecated; use `unit`.

For testing, building, syncing, bootstrapping, worktrees, GitHub, and other recurring workflows, see the matching skill in `.agents/skills/`.

## Module Map

Source code lives in `src/nemo_safe_synthesizer/`:

| Path | Purpose |
| ---- | ------- |
| `cli/` | Click CLI, main entry point |
| `config/` | Pydantic parameter models, SafeSynthesizerParameters; per-column `data.columns` settings and their banned combinations (`columns.py`) |
| `configurator/` | Pydantic-to-Click mapping, Parameter types, validators |
| `data_processing/` | Holdout, assembler, records, date pattern parsing and format inference (`date_patterns.py`), shared token budget (`budget.py`), shared column validators (`validation.py`), read-once CSV sources (`csv_source.py`), Parquet files (`parquet_io.py`), the dataset profile (`dataset_profile.py`), per-column settings resolution (`column_settings.py`), the character-mask pattern grammar (`character_masks.py`), and the IP address and card number checks shared with PII replacement (`value_shapes.py`) |
| `evaluation/` | Evaluator, components (privacy, MI, AIA, PII replay), reports, each column's evaluation type and summary statistics (`data_model/evaluation_field.py`) |
| `generation/` | GeneratorBackend, VllmBackend, regex manager, batch gen |
| `holdout/` | Train/test splitting |
| `llm/` | Model loading, metadata, memory management |
| `pii_replacer/` | PII replacement: plan discovery and validation (`planning/`), the OpenAI-compatible LLM client (`llm_client.py`), the managed local vLLM planning server (`local_inference/`), the `TabularPiiReplacer` entry point (`replacer.py`), and the structured and free-text replacement engine with its generators (`replacement/`) |
| `privacy/` | DP transformers (Opacus integration) |
| `sdk/` | SafeSynthesizer builder, library_builder |
| `training/` | TrainingBackend, HuggingFace backend, timeseries_preprocessing (`timeseries_preprocessing.py`) |
| `observability.py` | CategoryLogger, TracedContext, structured logging |
| `errors.py` | Error hierarchy: `SafeSynthesizerError` → `UserError` (`DataError`/`ParameterError` are also `ValueError`; `GenerationError` is also `RuntimeError`) and `InternalError` (also `RuntimeError`). See the `safe-synthesizer` skill for user-facing runtime failure triage |
| `defaults.py` | Default settings, constants (`DEFAULT_ARTIFACTS_PATH`, `PSEUDO_GROUP_COLUMN`) |
| `package_info.py` | Package version (uv-dynamic-versioning) |
| `preflight/` | Pre-flight validation (runs against the training split produced by `Holdout`, not the full input). Package layout: `types` (dataclasses), `base` (`PreflightCheck` ABC hierarchy — `ConfigCheck`/`DataFrameCheck`/`MetadataCheck`/`AdvisoryCheck`), `registry` (`get_registry() -> PreflightRegistry`, plugin registration), `orchestrator` (`run_preflight`, `_run_registry` with dependency gating), `checks/` (granular core checks grouped by stage: `environment.py` for CONFIG, `dataframe.py` for DATAFRAME, `metadata.py` for METADATA, `advisory.py` for ADVISORY, plus `_helpers.py` shared helpers and public `preflight.helpers` for plugin authors). Rendering-free by design. |
| `tooling/` | Internal rendering layer. Hosts `render_preflight_report` (Rich today; agentic/plain/JSON modes planned via `RenderMode`), `PreflightRenderContext`. Intended to absorb the evaluation report renderer and alternative output modes over time. |
| `results.py` | Result compilation (`make_nss_results`, `make_nss_summary`) |
| `utils.py` | Schema prompt creation, pattern matching helpers |

For component-level architecture diagrams and data flow, see [design.md](design.md).
