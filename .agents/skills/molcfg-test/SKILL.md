---
name: molcfg-test
description: Writes or changes molcfg pytest tests and runs them the way the repository does. Use when adding a feature or bug fix to src/molcfg/ or when a test in tests/ needs to change.
---

# molcfg-test

molcfg tests are plain pytest under `tests/`. Layout and the protected
source-tracking tests are owned by AGENTS.md `## Testing`; the contracts a
test must hold are in `## Design preferences`.

## Steps

1. **Install the dev extra.** Run `uv sync --extra dev`.
2. **Find the mirror file.** `src/molcfg/<module>.py` is tested in
   `tests/test_<module>.py`; behavior that spans modules goes in
   `tests/test_integration.py`; shared fixtures live in `tests/conftest.py`.
3. **Write the failing test first.** For a bug fix, reproduce the bug in a
   test and watch it fail before changing source.
4. **Cover the contract you touch.** A change to loading, merging or
   `Config` must keep the `Config.meta()` source/history and the isolated
   merge copies described in AGENTS.md `## Design preferences`; never
   weaken the tests in `tests/test_integration.py`.
5. **Run the single file, then the suite.** `pytest tests/test_<module>.py -v`,
   then `pytest -q`.

## Done when

- The new test fails without the change and passes with it.
- `pytest -q` passes with no new skips or xfails.
- No assertion in `tests/test_integration.py` was removed or loosened.
