# Contributing to worldmodel-dx

Thank you for your interest in contributing to `worldmodel-dx`. We welcome bug fixes,
new environments, model adapters, interpretability instruments, benchmarks, and
documentation improvements.

## Environment setup

`worldmodel-dx` targets Python 3.12 and uses [uv](https://docs.astral.sh/uv/) with a
locked environment:

```bash
uv sync
```

For local runs that read external benchmarks or custom backbone recipes, copy the
environment template and fill in your paths:

```bash
cp .env.example .env
```

## Running checks and tests

Run the fast suite while iterating, and the full non-slow suite plus formatting/linting
before opening a pull request:

```bash
uv run pytest -m "not slow and not train"      # fast suite
uv run pytest -m train                         # required when touching train/ or model loading
uv run pytest -m "not slow"                    # full non-slow suite (matches CI)
uv run pytest -m slow --collect-only -q        # slow suite must always collect
uv run ruff check . && uv run ruff format --check .
```

To rebuild and verify the static documentation site locally:

```bash
uv run python scripts/build_docs.py
uv run pytest tests/test_docs_site.py -q
```

## Architectural invariants

Keep these core design boundaries intact across all contributions:

- **Producers vs. instruments**: producers (`src/worldmodel_dx/core/artifacts/`) are the
  only code that invokes a model or steps an environment; they apply input views and
  declarative interventions consistently. Instruments (`src/worldmodel_dx/instruments/`)
  are pure functions over cached artifact arrays and import no model, environment, or Hydra.
- **Capability protocols and named sites**: models expose capabilities (`Encodes`,
  `Predicts`, `RollsOut`, `Costable`, `Decodes`, `Hookable`) and canonical named sites
  through adapters rather than exposing raw third-party module paths.
- **Content-addressed artifacts and provenance**: artifacts are keyed by deterministic
  identities and cached on disk. Every experiment run requires a non-empty `why:` string
  and writes an indexed record under `outputs/runs/`.
- **Explicit evidence states**: results are reported as `invalid`, `incomplete`,
  `descriptive`, or `certified` rather than unqualified numbers; planning certification
  compares against matched oracle and random controls.
- **Dependencies**: add or update dependencies with `uv add` (never hand-edit `uv.lock`)
  so the lockfile stays reproducible for `uv sync --locked`.
- **Test-first discipline**: enumerate failure modes first and capture them with
  end-to-end or known-answer tests on the synthetic fixture (`src/worldmodel_dx/synthetic/`)
  before implementing. Mark tests that train models with `@pytest.mark.train` and tests
  requiring real checkpoints or datasets with `@pytest.mark.slow`.
- **Language**: write code, docstrings, comments, configuration text, and commit messages
  in English.

## Commit identity and AI-assisted contributions

- **Humans commit as the git author**: every commit in a pull request must carry a human
  git author (`user.name` and `user.email`).
- **AI coding assistants belong only in trailers**: if an AI assistant helped write a
  commit, credit it in a `Co-Authored-By:` trailer—never as the git commit author.
- **CI enforcement**: the `author-check` workflow rejects any pull request containing a
  commit whose git author email is `noreply@anthropic.com`.

## Pull request checklist

1. Explain *what* changed and *why* in the PR description.
2. Include fresh local test and lint output (`pytest`, `ruff check`, `ruff format --check`).
3. Update user-facing documentation (`docs/site/pages/` or `README.md`) when adding or
   changing user-visible behavior, and rebuild the docs site to verify
   `tests/test_docs_site.py`.
4. Ensure every commit has a human git author (plus optional `Co-Authored-By:` trailers).

## Code of Conduct

Participation in this project is governed by our [Code of Conduct](CODE_OF_CONDUCT.md).
