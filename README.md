# worldmodel-dx

**A protocol-driven interpretability and evaluation layer for latent world models**, built on [stable-worldmodel](https://github.com/galilai-group/stable-worldmodel).

**[Documentation](https://pablowasinger.github.io/worldmodel-dx/)** · **[Quickstart](https://pablowasinger.github.io/worldmodel-dx/quickstart.html)** · **[Instruments](https://pablowasinger.github.io/worldmodel-dx/instruments.html)** · **[Extending](https://pablowasinger.github.io/worldmodel-dx/extending.html)** · **[License: MIT](LICENSE)**

<p align="center">
  <img src="docs/readme/hero-architecture.gif" width="760" alt="3D animation of a JEPA latent world model: a frame is encoded into a latent, the predictor rolls it forward with the action, and the prediction is compared with the next frame's latent">
</p>

`worldmodel-dx` is a modular toolkit for two core tasks in latent world model research: systematic **interpretability** of internal representations and rigorous **evaluation** of candidate models. Rather than enforcing a single benchmark or fixed research agenda, it provides clean model, environment, and instrument protocols with built-in controls, uncertainty estimation, and content-addressed caching, allowing researchers to assemble reproducible experiments across architectures and tasks.

## Two main tracks

`worldmodel-dx` is organized around two complementary tracks sharing the same models, worlds, artifact cache, and runner. Use either track independently, or connect them to validate and promote new metrics:

| Track | Core question | Requires | Output |
| --- | --- | --- | --- |
| **Interpretability** | What does this model represent, where, how does it transform, and is it causally used? | Model with named sites; offline data or simulator | Layer-wise probes, lenses, causal intervention sweeps, sparse features, symmetry analyses, and verdicts on pre-registered hypotheses |
| **Evaluation** | Is candidate A better than candidate B under matched controls and a fixed budget? | Trajectories with actions; simulator or offline logs | Comparable scores across frozen eval suites and multi-model studies |

### Interpretability

**Probing and steering.** A linear probe reads a variable out of the latent (here, where the agent is), always next to a shuffled-label control. Steering writes it back: the smallest edit that moves the probe's readout to a target, after which the model's own rollout shows whether it follows. The edit is compared against one of the same size in a random direction.

<p align="center">
  <img src="docs/readme/steering.gif" width="900" alt="The probe readout of one frame is moved to a target; the latent moves a little; then the model imagines the next steps from the original and the edited latent, and the agent follows two different paths">
</p>

**Equivariance.** Turn the scene 90°, encode it again, and check whether one linear map explains every quarter turn.

<p align="center">
  <img src="docs/readme/equivariance.gif" width="900" alt="A scene turns 90 degrees at a time. An equivariant encoder turns its latent rigidly and one linear map follows the marked frame; a non-equivariant encoder twists it and the map misses">
</p>

### Evaluation

**Planning: selection versus availability.** When a plan fails, was a good candidate missing, or did the model rank the wrong one first?

<p align="center">
  <img src="docs/readme/planning.gif" width="900" alt="Three cases of candidate plans: the chosen plan reaches the goal; some plans reach it but the chosen one misses; no plan reaches it">
</p>

<sub>The animations illustrate what each instrument measures; they are not results.</sub>

## Capabilities at a glance

| Capability | What it provides |
| --- | --- |
| **Interpretability & interventions** | Canonical named hook sites across architectures; unified linear, MLP, and attentive probes with multi-depth curves and circular derived targets; Iterative Nullspace Projection (INLP) linear-subspace counting (`K*`); logit, Jacobian, and tuned lenses (with `head`, `prediction_loss`, and `planning_cost` readouts); goal-error attribution; declarative runtime interventions (`add`, `project_out`, `ablate`, `scale`, `set_readout`, `scale_units`, `set_code`) across every producer including closed-loop planning; unified `Units`, exemplars, Jacobian clip-space (J-space), and TopK sparse autoencoders (SAEs); discrete quarter-turn (C4) state-support and encoder equivariance analysis. |
| **Models & backbones** | Ships built-in adapters for the **LeWM** latent world model architecture (local checkpoints or Hugging Face Hub), extensible model-family protocols, known-answer synthetic fixtures, frozen pretrained vision and video encoders declared by YAML recipe over reusable skeletons (**DINOv2** with and without registers, **V-JEPA 2** in per-frame and clip modes, **ViT-tiny**, and optional entry-point plugin packages), plus random-weight architecture baselines for any model or backbone. |
| **Worlds & benchmarks (extensible)** | Ships with **PushT**, **Synthetic Push** (with an analytic oracle), and **DeepMind Control Suite (DMControl) Reacher** (built on a reusable `DMControlAdapter` base), plus manifest-backed dataset collection (`scripts/collect.py`) and read-only external clip benchmarks. Extensible to other `stable-worldmodel`, DMControl, or custom environments by implementing the lightweight `EnvAdapter` protocol and optional capabilities (`GoalCriterion`, `Simulates`, `RendersState`, `Symmetric`, `OraclePolicy`). |
| **Planning evaluation** | Closed-loop and fixed-pool Model Predictive Control (MPC) evaluation with goal screening, matched oracle and random controls, `selection_availability`, `calibration_gap`, `control_resolution`, and per-dimension state error. |
| **Dynamics & surprise** | Label-free one-step prediction skill score (`1 - MSE_pred / MSE_copy_last`), action/target placebos, multi-horizon rollout error, latent Gaussianity, and violation-of-expectation (VoE) surprise (`freeze`, `time_reversal`, `target_teleport`, `cross_episode`) with distance-stratified AUROC (area under the ROC curve) and valid-action controls. |
| **Reproducibility** | Content-addressed SHA-256 artifact cache, fail-fast preflight validation before loading weights, mandatory `why` provenance on every run, append-only `index.jsonl`, explicit evidence states (`invalid`, `incomplete`, `descriptive`, `certified`), and automated Markdown/CSV study reports. |

## Motivation & direction

`worldmodel-dx` started from a practical frustration: interpretability and evaluation in latent world models often rely on ad-hoc scripts, correlational probes without controls, and architecture-specific code that cannot transfer across models or worlds. The goal was to build a complete, modular toolkit grounded in scientific rigor: every measurement carries matched null or baseline controls, episode-clustered uncertainty, explicit evidence states, and known-answer synthetic validation; declarative runtime interventions connect internal representations directly to rollouts and closed-loop planning so hypotheses can be tested causally, not just observed; and clean capability protocols keep models, worlds, and instruments decoupled for full research freedom.

**Where this is headed:** inspired by Goodfire's vision in [Accelerating Interpretability](https://www.goodfire.com/blog/accelerating-interpretability), `worldmodel-dx` is intentionally engineered as the verifiable substrate for a future **agentic interpretability layer**. Automated agents can only accelerate scientific discovery if the underlying toolkit enforces fail-fast preflight checks, typed experiment specs, pre-registered hypotheses, matched controls, and content-addressed caching. Otherwise, automation only accelerates noise. Building that rigorous foundation first is the current release; building a robust autonomous research layer on top is the next step.

## Installation

Requires Python 3.12 and [uv](https://docs.astral.sh/uv/):

```bash
git clone https://github.com/PabloWasinger/worldmodel-dx.git
cd worldmodel-dx
uv sync                        # macOS arm64 (MPS)
# uv sync --extra cpu          # Linux CPU-only
# uv sync --extra cu126        # Linux NVIDIA GPU (CUDA 12.6)
```

## Quickstart

Run a first experiment locally on CPU using the built-in synthetic fixture (no checkpoints or external datasets needed):

### Python API

```python
import worldmodel_dx as wmdx

record = wmdx.run(
    {
        "kind": "instrument",
        "name": "state-by-depth",
        "why": "locate where state becomes linearly decodable across encoder blocks",
        "instrument": "heads/benchmark",
        "model": "synthetic:layered",
        "dataset": "synthetic",
        "params": {
            "task": "regression",
            "head": {
                "sites": ["encoder.blocks.0.resid_post", "encoder.blocks.1.resid_post"],
                "tokens": "cls",
                "benchmark": "column:state",
                "kind": "linear",
            },
        },
    },
    outputs_root="outputs",
)

print(wmdx.render_report(record.run_id, "outputs"))
```

Sample rendered output:

```markdown
| Site | Test R² | 95% CI | Control R² (shuffled) |
| --- | --- | --- | --- |
| `encoder.blocks.0.resid_post` | -0.273 | [-0.872, -0.201] | -0.302 |
| `encoder.blocks.1.resid_post` | 1.000 | [1.000, 1.000] | -0.340 |
```

### CLI

```bash
# Single instrument
uv run wmdx run instrument=prediction_one_step \
    model=synthetic data=synthetic why="first look at one-step prediction skill score"

# Full label-free evaluation suite (prediction, surprise, planning)
uv run wmdx run suite=eval_default model=synthetic data=synthetic why="default eval suite"

# Multi-instrument CPU walkthrough (prediction + depth probing + C4 equivariance)
uv run python examples/quickstart_showcase.py --outputs-root outputs/showcase

# Inspect the run index and render a Markdown or CSV report
uv run wmdx index query kind=instrument
uv run wmdx report <run_id>
```

### Evaluate a public PushT checkpoint from Hugging Face

```bash
uv run python scripts/collect.py collect/preset=pusht_demo why="collect 20-episode PushT demo"
uv run wmdx run instrument=prediction_one_step env=pusht \
    model=lewm_hf_pusht dataset=outputs/datasets/pusht_demo_swm__PushT-v1.lance \
    why="evaluate public LeWM PushT checkpoint"
```

To train a local LeWM model on CPU in under two minutes:

```bash
uv run wmdx train why="fixture training" +train/preset=fixture
```

## Citation

If you use `worldmodel-dx` in your research or engineering work, please cite the software repository:

```bibtex
@misc{wasinger2026worldmodeldx,
  title        = {worldmodel-dx: Interpretability and Evaluation for Latent World Models},
  author       = {Wasinger, Pablo and G{\"o}tz, Bel{\'e}n and Tobio, Santiago and Castro, Gast{\'o}n},
  year         = {2026},
  howpublished = {\url{https://github.com/PabloWasinger/worldmodel-dx}}
}
```

If you build on the diagnostic methodology or failure characterization, please also cite our workshop paper:

```bibtex
@inproceedings{wasinger2026detection,
  title     = {Detection Is Free, Diagnosis Is Not: Externally Validated Failure Characterization for Latent World Models},
  author    = {Wasinger, Pablo and G{\"o}tz, Bel{\'e}n and Castro, Gast{\'o}n},
  booktitle = {InterpScience Workshop at NeurIPS},
  year      = {2026}
}
```

## Community

- **Contributing**: see [CONTRIBUTING.md](CONTRIBUTING.md) for environment setup, test suites, architectural invariants, and commit-identity rules.
- **Authors**: see [AUTHORS](AUTHORS).
- **Code of Conduct**: participation is governed by [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md) (Contributor Covenant 2.1).

## License

MIT (see [LICENSE](LICENSE)).
