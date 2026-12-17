"""Symmetry: whether a frozen encoder represents the world's quarter-turn symmetry as a
clean rotation of its latent, and whether the data cover the turned states it is read on
(changes `add-equivariance-encoder` and `add-equivariance-state-support`).

Two instruments, both over the `transformed_pairs` artifact:

- `equivariance_encoder`: an affine generator fitted on each frame's orbit of quarter-turn
  latents, with its residual, group defects, spectrum and orthogonality defect (level 1);
- `state_support`: the Jensen–Shannon divergence between the histograms of the states and
  actions and of their quarter turns, against a `split_half` floor (level 0).
"""
