"""Probing: the H1 battery over the `latents` and `rollouts` artifacts (proposal "Why":
Phase 3 row `port-probing-instruments`).

Three instruments: `static_probe` (ridge/MLP probes, the control task, the baseline trio,
the gate verdict), `mdl` (online-code description length against a shuffled-label control),
`frozen_rollout_probe` (a linear probe frozen on train latents, decoding rollout horizons
into total, floor and drift R²). Shared math lives in `instruments._common.probes`.
"""
