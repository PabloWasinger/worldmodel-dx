"""instruments.symmetry.state_support: do the data cover the quarter-turned states and actions?
(change `add-equivariance-state-support`, design decisions 4 and 6; level 0 of
`docs/design/2026-10-31-equivarianza.md`).

Per turn, the Jensen–Shannon divergence (bits) between histograms of the original states and
of their turns, on fixed bins shared by both samples: one 2D histogram per `<name>_x`,
`<name>_y` position pair of the state layout, one 1D histogram per angle column over
`[0, 2π)`, no velocity; and the same for the raw 2D actions. Control: `split_half`, the
sampling floor. Reads the `targets` arrays of `transformed_pairs`.
"""
