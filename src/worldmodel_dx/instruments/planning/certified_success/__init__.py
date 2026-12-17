"""instruments.planning.certified_success: final and official success rates with clustered
intervals over `episodes`, graded outcomes in threshold units, the oracle ceiling,
`model_over_oracle` and the screened-goal count (proposal.md "What Changes"; design.md
"Contracts", decisions 2 and 3; spec `planning-instruments` "Certified success").

Controls: `random_policy` (floor) and `oracle` (ceiling), both artifacts of the same
contract, not recomputation (design.md decision 9). Ported from `mpc/metrics.py::
summarize_outcomes` at `2e5abcb` (WMDX_LEGACY_REPO).

Skeleton by task 1.1; tests by task 2.1; implementation by task 2.2.
"""
