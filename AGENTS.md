# AGENTS.md — molcfg

The single instruction file for every coding agent in this repository (Claude
Code reads it natively; Codex and others read it by name). The repository
carries no `.claude/` tree: stable decisions live here, and step-by-step
procedures live as standard Agent Skills in `.agents/skills/`.

## What this is

`molcfg` is a Python configuration library for the molcrafts ecosystem:
layered loading from dicts / JSON / TOML / YAML / env / CLI, deep-merge with
isolated copies, recursive schema validation, source tracking via
`Config.meta()`, a small registry for resolving config strings into classes,
a thread-safe wrapper, a cross-platform file lock (POSIX and Windows), and `${path}` / `${env:VAR}`
interpolation. Runtime depends only on `pyyaml`.

| Path | What |
|---|---|
| `src/molcfg/` | source: a flat package tree (config, source, merge, validation, registry, concurrency, errors) |
| `tests/` | one `test_<module>.py` per source module plus `test_integration.py` |
| `docs/` | public documentation (Zensical static site) |

## Design preferences

These must never change casually:

- **Runtime deps: only `pyyaml`.** Do not add others, or transitive
  dependencies, without an explicit decision.
- **Public API in `molcfg/__init__.py` is stable.** This is a stable
  library. Renames or removals are breaking changes — schedule them for a
  major release.
- **Source-tracking contract.** Every value loaded must round-trip through
  `Config.meta()` with `source` and `history`.
- **Immutability of merge results.** `merge()` and the `MergeStrategy` family
  always return isolated copies. No in-place mutation of inputs.
- **Python floor: `>=3.12`.** The code uses 3.12 syntax (`tomllib`,
  `type X = …`).

## Testing

Tests live in `tests/`: one `test_<module>.py` per source module plus
`test_integration.py`. The tests in `test_integration.py` protect the
source-tracking contract (`Config.meta()` with `source` and `history`); do
not weaken them.

## Build and gates

```bash
uv sync --extra dev                                   # install
ruff check . && ruff format --check .                 # check
pytest -q                                             # test
pytest {path} -v                                      # single test file
pytest --cov=src/molcfg --cov-report=term-missing     # coverage
ty check src/                                         # type check
```

The checks are in `.github/ci.toml`; `molci check` runs them by hand, and a
push runs every check that it can break (`CONTRIBUTING.md`, "CI").

## Architecture

Single-package, flat module layout under `src/molcfg/`. Modules are layered
by concern, not by technical layer:

- `errors` — exception hierarchy (no internal deps)
- `source` — `Source` protocol and concrete loaders (Dict, Env, Cli,
  Json/Toml/YamlFile)
- `merge` — `MergeStrategy`, `merge()`, `ConfigLoader`, `ProfileLoader`
- `validation` — schema validation, constraints (`Range`, `OneOf`, …),
  `Build`
- `registry` — `Registry` for resolving strings into classes/instances
- `concurrency` — `FileLock`, `ThreadSafeConfig`, `interpolate`
- `config` — `Config` container (attribute/path access, freeze, snapshot,
  meta)

Public surface is re-exported from `molcfg/__init__.py`.

## Documentation

Public documentation is the Zensical static site in `docs/`. Docstrings are
Google style.

## Workflow

Release history lives in git tags / GitHub Releases; there is no
hand-written CHANGELOG.
