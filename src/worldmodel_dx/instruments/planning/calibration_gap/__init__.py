"""instruments.planning.calibration_gap: per selector `rho_predicted`, `rho_real_latent`,
`calibration_gap` and the SCSA report over `fixed_pool` arrays (proposal.md "What Changes";
design.md "Contracts", decisions 1, 5 and 7; spec `planning-instruments` "Calibration gap").

Control: `shuffled_costs`, the only in-instrument control (design.md decision 9). Ported from
`mpc/audit.py::score_calibration` and `score_scsa` at `2e5abcb` (WMDX_LEGACY_REPO).

Skeleton by task 1.1; tests by task 3.1; implementation by task 3.2.
"""
