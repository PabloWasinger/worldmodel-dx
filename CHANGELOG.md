# Changelog

All notable changes to `worldmodel-dx` will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.1.0] - 2026-12-17

Initial public release of `worldmodel-dx`: an evaluation and interpretability layer for latent world models built on `stable-worldmodel`.

### Added

- **Core contracts and runner**:
  - Capability-computed `Model` protocols (`Encodes`, `Predicts`, `RollsOut`, `Costable`, `Decodes`, `Hookable`) and `EnvAdapter` protocols (`GoalCriterion`, `Simulates`, `RendersState`, `Symmetric`, `OraclePolicy`).
  - Content-addressed `ArtifactStore` caching `latents`, `rollouts`, `transitions`, `surprise`, `plans`, `activations`, `head`, `jacobian_lens`, `exemplars`, `sae`, `inlp`, and `transformed_pairs`.
  - Append-only run index (`outputs/runs/index.jsonl`) with mandatory `why:` reason, provenance tracking, preflight validation before model/data loading, and explicit evidence states (`invalid`, `incomplete`, `descriptive`, `certified`).
- **Models, worlds, and benchmarks**:
  - LeWM adapter (including `hf:<repo_id>` checkpoint loading) and Lightning training loop (`scripts/train.py`), plus recipe-driven pretrained vision backbones (DINOv2, V-JEPA 2, and optional `worldmodel-dx-levjepa` companion package) in per-frame and clip modes.
  - Known-answer `synthetic` push world and model presets (`perfect`, `noisy`, `layered`, `linear`, `warped`, `stretched`, `invariant`, `partial`) for fast CPU verification.
  - PushT and DMControl Reacher world adapters, plus read-only external benchmark adapter protocol (`BenchmarkAdapter`).
- **Evaluation instruments and suites**:
  - Label-free diagnostics (`prediction/one_step`, `prediction/placebos`, `prediction/rollout_error`, `surprise/voe`, `geometry/alignment`) with controls and clustered episode bootstrap CIs.
  - Certified planning evaluation (`planning/certified_success`, selection vs availability decomposition, calibration gap) with matched oracle/random controls and paired gate.
  - Default label-free evaluation suite (`suites/eval/default.yaml`).
- **Interpretability stack**:
  - Named internal model sites, unified `heads/benchmark` probing across depths and derived targets with shuffled-label controls, and declarative runtime `interventions`.
  - Logit, Jacobian, and tuned lenses, planning goal-error attribution, feature units (exemplars, J-space, TopK SAEs), INLP sequences, C4 encoder equivariance (`symmetry/equivariance_encoder`), and level-0 state-support coverage (`symmetry/state_support`).
- **Tooling, documentation, and templates**:
  - Hydra-composed CLI (`scripts/run.py`, `scripts/collect.py`, `scripts/index.py`, `scripts/report.py`, `scripts/cache.py`, `scripts/train.py`) and study-level comparative reporting (`report/study.py`).
  - Self-contained static documentation site (`scripts/build_docs.py`) with user guides, Showcase overview, and AST-generated API/instrument reference.
  - Runnable end-to-end CPU showcase (`examples/quickstart_showcase.py`) and structured GitHub Issue templates (`.github/ISSUE_TEMPLATE/`).

### Notes

- Equivariance scope in `v0.1.0`: C4 encoder equivariance (`symmetry/equivariance_encoder`) and level-0 state-support coverage (`symmetry/state_support`) ship in `v0.1.0`, while the PushT goal-marker suite and dynamics equivariance are planned for `v0.2.0`.
