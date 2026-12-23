# Release & GitHub Pages Guide

This guide documents local bilingual documentation builds, GitHub Pages
activation, the three-workflow CI/CD matrix, and the release checklist for
`GraphAtoms`.

## Local Preview & Strict Build

Install the documentation extra (`graphatoms[docs]`) and run a strict build or
live local server:

```bash
uv sync --extra docs --no-dev --no-install-project
NO_MKDOCS_2_WARNING=1 uv run --no-sync mkdocs build --strict
NO_MKDOCS_2_WARNING=1 uv run --no-sync mkdocs serve
```

To verify a strict build without modifying your active `.venv`:

```bash
NO_MKDOCS_2_WARNING=1 uv run --isolated --frozen --extra docs --no-dev mkdocs build --strict
```

Generated output layout:

- Default English site: `site/index.html`
- Simplified Chinese site: `site/zh/index.html`

!!! tip "Keep English and Chinese documentation symmetric"
    Whenever you add or rename a page under `docs/en/`, create the matching
    Simplified Chinese page under `docs/zh/` and add its translation entry to
    `plugins.i18n.languages[zh].nav_translations` in `mkdocs.yml`.

## Enabling GitHub Pages (One-Time Setup)

1. Open `LiuGaoyong/GraphAtoms` on GitHub and navigate to **Settings → Pages**.
2. Under **Build and deployment → Source**, select **GitHub Actions**.
3. Trigger **Actions → Docs → Run workflow** for the initial deployment (or
   push a `docs/**` update to `main` / push a `vX.Y.Z` tag).

The live documentation will publish to
<https://liugaoyong.github.io/GraphAtoms/>.

## Automated CI/CD Trigger Matrix

`GraphAtoms` separates quality gates, documentation publishing, and package
releases into three non-overlapping workflows:

- **Code Quality & Tests (`ci.yml`)**:
  - Runs on pushes to `main` and pull requests (automatically skipping
    doc-only changes via `paths-ignore`), on manual `workflow_dispatch`, and
    when invoked via `workflow_call` from `publish.yml`.
  - Executes `lint` (`ruff check`, `ruff format --check`, `uv lock --check`),
    `typecheck` (`pyright`), `test` (Ubuntu/macOS × Python 3.12/3.13 with
    coverage on Ubuntu 3.12), and `standalone` (physically zero optional
    `arrayff` installed, asserting built-in MIC and parallel fallbacks pass).
- **Bilingual Documentation (`docs.yml`)**:
  - Runs strict `mkdocs build --strict` validation on PRs touching `docs/**`,
    `mkdocs.yml`, `src/graphatoms/**/*.py`, `pyproject.toml`, or
    `.github/workflows/docs.yml` (build only, no deploy).
  - Automatically builds and deploys GitHub Pages on `main` pushes matching
    those paths, any `v*` tag push, GitHub Release publication, or manual
    `workflow_dispatch`.
- **Build & Release (`publish.yml`)**:
  - Triggered only on `v*` tag pushes and manual `workflow_dispatch` dry-run
    builds.
  - Gates tag releases on the full `ci.yml` suite and `check_tag` (verifying
    tag `vX.Y.Z` matches `[project].version` in `pyproject.toml`), builds
    wheel/sdist (`uv build`) and conda packages (`pixi publish`), uploads to
    PyPI via Trusted Publishing, and creates/updates the GitHub Release via
    `gh release` (automatically flagging PEP 440 pre-releases).

## Release Checklist

1. Update `[project].version` in `pyproject.toml`.
2. Refresh both lockfiles pinned strictly to official PyPI:
   ```bash
   UV_NO_CONFIG=1 uv lock --default-index https://pypi.org/simple
   pixi lock
   UV_NO_CONFIG=1 uv lock --check --default-index https://pypi.org/simple
   pixi lock --check
   ```
3. Verify released PyPI versions (`https://pypi.org/pypi/graphatoms/json`) and
   finalize `CHANGELOG.md` headings, dates, and links.
4. Run full local verification:
   ```bash
   uv run ruff check .
   uv run ruff format --check .
   uv run pyright
   uv run pytest -n auto
   GRAPHATOMS_USE_ARRAYFF=0 uv run pytest -n auto
   NO_MKDOCS_2_WARNING=1 uv run --isolated --frozen --extra docs --no-dev mkdocs build --strict
   ```
5. Push tag `vX.Y.Z`: `publish.yml` runs the `ci.yml` gate, builds PyPI &
   conda artifacts, and publishes the release, while `docs.yml` independently
   refreshes `https://liugaoyong.github.io/GraphAtoms/`.
