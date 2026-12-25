# Contributing

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

If you want to work on the documentation site:

```bash
pip install -e ".[docs]"
```

## Local Checks

Run lint and tests before opening a pull request:

```bash
ruff check .
pytest -q
```

If documentation dependencies are installed, preview docs locally:

```bash
zensical serve
```

## CI

Install the hooks once per clone, and `molci` once per machine:

```bash
uv tool install "molcrafts-ci @ git+https://github.com/MolCrafts/molcrafts-ci@v1"
uvx pre-commit install
```

A commit checks its own files. A push runs the checks of `.github/ci.toml` that
it affects. `master` runs every check on Linux, then on macOS and Windows; a
pull request from a fork gets the push checks on Linux. The scheme is described
in [molcrafts-ci](https://github.com/MolCrafts/molcrafts-ci/blob/dev/docs/ci.md).

`test / result` is the one check the `ci` ruleset requires on `dev` and
`master`. On a pull request from this repository it is skipped, which counts as
passed. A `v*` tag runs `release.yml`: the tests, the build and the upload to
PyPI; `workflow_dispatch` is its dry run.
The `protect-master` ruleset on `master` requires a pull request and blocks
force pushes and deletion. `.github/release.toml` declares the PyPI target.

## Change Expectations

- Keep the runtime package dependency free.
- Add tests for behavior changes and bug fixes.
- Preserve backwards compatibility for public APIs unless the change is explicitly scheduled for a major release.
- Update `README.md` and `docs/` when behavior or public interfaces change.
  Release history lives in git tags / GitHub Releases (no `CHANGELOG.md`).

## Pull Requests

- Keep PRs scoped to one logical change.
- Describe user-visible impact clearly.
- Include migration notes when behavior changes.
