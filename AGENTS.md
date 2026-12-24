# AGENTS.md

Guidance for AI coding agents working in this repository.

## Hard rules

1. **Never commit.** Do not run `git commit`, `git push`, `git tag`,
   `git rebase`, `git reset --hard`, or anything that rewrites history.
   Leave every change in the working tree for the maintainer to review and
   commit. Do not bump `version` in `pyproject.toml`.
2. **Reply in Chinese by default.** Write conversation, analysis, summaries
   and reports in Simplified Chinese unless the maintainer asks otherwise.
   Keep code, identifiers, commands, paths, logs and error messages in their
   original form. Code comments and docstrings stay in English.
3. **Use `uv` for environments.** Create and use the virtual environment with
   `uv` only:

   ```bash
   uv sync --all-groups          # create / update .venv
   uv run pytest                 # run anything inside the env
   ```

   Use `pixi` **only** to refresh `pixi.lock` (`pixi lock`). Do not run
   `pixi install`, `pixi run` or `pixi shell`. Whenever `pyproject.toml`
   changes (including updating `version` or modifying dependencies), update
   both `uv.lock` (`uv lock`) and `pixi.lock` (`pixi lock`) in the same
   change.

## Checks (identical to CI)

Run all of these before reporting work as done:

```bash
uv run ruff check .
uv run ruff format --check .
uv run pyright
uv run pytest
```

Benchmarks are not part of the default test run:

```bash
uv run pytest benchmarks
```

## Repository layout

```
src/graphatoms/      # the package (the only thing shipped in the wheel)
  arrayapi/          # array-API namespace helpers; typing.py is vendored
  base/              # pydantic/numpydantic base models and serialization
  geometry/          # bond list, inner/outer detection, MIC, rotation, ITLEE
  parallel/          # parallel_map, batch facades, Layer-0 _exec & _builtin
  system/            # Structure, BondGraph, SysGraph, System, Cluster, Gas
    database/        # memory, folder, HDF5 and SQLite storage backends
  utils/             # _arrayff probe, bytes/hash, Hydra parser, RDKit, subgraph
tests/               # pytest suite; test data lives in tests/data/
benchmarks/          # performance benchmarks and comparison scripts
```

## Conventions

- Python >= 3.12. Follow the Ruff configuration in `pyproject.toml`
  (line length 80, Google docstrings).
- Every third-party module imported by `src/graphatoms` must be listed in
  `[project].dependencies` (or an optional extra). Do not rely on
  transitive installs.
- `src/graphatoms/arrayapi/typing.py` is vendored from `types-array-api`.
  Do not edit it by hand; it is excluded from Ruff and Pyright.
- Models are frozen pydantic models. Do not mutate them with
  `object.__setattr__` outside validators; build a new instance instead.
- Validate user input with explicit exceptions (`ValueError`, `TypeError`),
  not `assert`.
- Every bug fix comes with a targeted test for the fixed behavior; name test
  files and functions after the feature or invariant under test, without
  specific version numbers or `regression`/`regressions` wording. Performance
  changes come with before/after numbers from `benchmarks/` and a check that
  results are unchanged.
- Keep `README.md` and `CHANGELOG.md` in sync with public API changes.
  Whenever updating `CHANGELOG.md`, check the published releases on PyPI
  (`https://pypi.org/pypi/graphatoms/json`) so released version headings,
  release dates (`YYYY-MM-DD`), and PyPI links
  (`https://pypi.org/project/graphatoms/<version>/`) match actual PyPI
  releases, while pending work stays under the planned next version /
  `Unreleased` heading.
