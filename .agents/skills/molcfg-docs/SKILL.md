---
name: molcfg-docs
description: Updates molcfg's Zensical documentation site and docstrings to match a behavior or public API change. Use when a change touches the public API in molcfg/__init__.py, user-visible behavior, or a page under docs/.
---

# molcfg-docs

Documentation rules are in AGENTS.md `## Documentation` (Zensical site in
`docs/`, Google-style docstrings); `CONTRIBUTING.md` "Change Expectations"
asks for `README.md` and `docs/` updates when behavior or public interfaces
change.

## Steps

1. **Find the affected page.** Tutorials are `docs/getting-started.md`,
   `sources.md`, `validation.md`, `merge.md`, `registry.md` and
   `concurrency.md`; `docs/api.md` is the hand-written API reference.
2. **Update prose, examples and `docs/api.md` together.** Every signature
   or default you change in `src/molcfg/` must read the same in the docs,
   in `README.md`, and in the Google-style docstring.
3. **Register new pages.** Add any new page to `nav` in `zensical.toml`.
4. **Do not add a changelog.** History lives in git tags and GitHub
   Releases (AGENTS.md `## Workflow`).
5. **Build strictly.** `uv run --extra docs zensical build --strict`; use
   `zensical serve` to preview.

## Done when

- Docs, `README.md` and docstrings describe the current behavior.
- The strict docs build passes with no warnings.
