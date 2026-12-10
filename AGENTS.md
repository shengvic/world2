# Repository Guidelines

Status: Active | Last updated: 2026-11-23 | Related: `CLAUDE.md`, `README.md`

## Project Structure & Module Organization

`src/world2/` contains the Python pipeline: `capture`, `recon`, `proxy`, `sim`, `render`, `jepa`, `refiner`, `eval`, and Kaggle orchestration; shared utilities live in `common`. YAML settings live in `configs/`. `tests/` contains CPU tests and shared SimRoom fixtures; `tests/gpu/` contains GPU smoke tests. `kaggle/` holds templates and generated kernels. Architecture, runbooks, and result images live in `docs/`; decisions and session history live in `memory/`.

## Build, Test, and Development Commands

Use Python 3.11+ and `uv`:

- `make install`: synchronize core and development dependencies with `uv sync`.
- `make check`: run Ruff lint/format checks, mypy, and CPU pytest tests.
- `make check-fast`: the edit loop; the same checks without the tests marked `slow` (40 to 72 s on 2026-12-07 with the machine loaded; the limit is 2 minutes, NFR-2, ADR-040). Run `make check` before a commit that is to be recorded or merged.
- `make fmt`: format Python and apply Ruff lint fixes.
- `make test`: run the default CPU test suite.
- `make synth`: generate SimRoom assets in `out/simroom`.
- `make e2e-cpu`: exercise the full pipeline with CPU stand-ins in `out/e2e`.
- `uv run pytest tests/test_jepa.py`: run one test module.

See `docs/runbooks/kaggle-run.md` for GPU execution and artifact handling.

## Coding Style & Naming Conventions

Use four-space indentation, 120-character lines, and type annotations on functions. Follow Ruff formatting and import ordering; mypy checks `src/world2`. Use `snake_case` for modules/functions and `PascalCase` for classes. Keep GPU dependencies lazily imported behind backend protocols with CPU stand-ins.

## Testing Guidelines

Use pytest with `test_*.py` files and `test_*` functions. Reuse synthetic fixtures from `tests/conftest.py`; CPU tests require no GPU or model downloads. Mark GPU tests `gpu`; the default suite excludes them. No coverage percentage is configured. Add meaningful regression tests for behavior changes. Before a PR, run `make check` and `make e2e-cpu`; CI runs these checks on Python 3.11 and 3.13. Revalidate GPU dependency changes with the Kaggle smoke kernel.

## Commit & Pull Request Guidelines

History uses descriptive subjects, often with component prefixes such as `Docs:` or `README:`; follow that style. Describe the problem, changes, validation, and relevant issues in PRs. Include comparison images or metrics for rendering/model changes. Update affected specifications in the same commit.

## Architecture, Security & Agent Notes

Read `CLAUDE.md`, the latest session entry, and architecture decisions before work. Preserve OpenCV camera conventions, `wxyz` quaternions, z-up coordinates, and stable scene object IDs. Append decisions and session notes to `memory/`. Keep credentials and real datasets, splats, rollouts, and weights out of Git; use `data/`, `artifacts/`, and `out/`.
