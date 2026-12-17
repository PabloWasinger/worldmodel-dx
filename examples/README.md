# Examples

Self-contained examples demonstrating `worldmodel-dx` end to end without external checkpoints or dataset downloads.

## `quickstart_showcase.py`

Runs three complementary instruments on CPU against the `synthetic:layered` known-answer model and the `synthetic` push-world dataset:

1. `prediction/one_step` — one-step latent prediction skill against the copy-last baseline.
2. `heads/benchmark` — linear state decodability at `encoder.blocks.0.resid_post` vs. `encoder.blocks.1.resid_post`, paired with a shuffled-label control.
3. `symmetry/equivariance_encoder` — C4 quarter-turn latent equivariance (`generator_residual`, rotating eigenpairs, `h_order`, `orth_defect`) with `shuffled_pairs` and `gaussian_null` controls.

Run it with:

```bash
uv run python examples/quickstart_showcase.py --outputs-root outputs/showcase
```

The script writes three indexed runs under `<outputs-root>/runs/` (and `runs/index.jsonl`) and prints all three `run_id`s along with a combined Markdown summary.
