"""instruments.planning.selection_availability: availability, argmin and refined-mean
success, Spearman against true cost, regret medians and oracle-best-rank percentile from
`adaptive` arrays, plus the derived selection-failure fraction (proposal.md "What Changes";
design.md "Contracts", decisions 1, 4, 5 and 7; spec `planning-instruments` "Selection versus
availability").

Control: `shuffled_costs`, the only in-instrument control (design.md decision 9). Ported from
`mpc/audit.py::score_adaptive_pool` at `2e5abcb` (WMDX_LEGACY_REPO).

Skeleton by task 1.1; tests by task 3.1; implementation by task 3.2.
"""
