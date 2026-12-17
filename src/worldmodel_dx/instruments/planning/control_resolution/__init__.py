"""instruments.planning.control_resolution: the graded resolution of the success criterion
-- fractions within 2 and 5 threshold units, the threshold-unit distribution and difficulty
bins over `episodes` arrays (proposal.md "What Changes"; design.md "Contracts", decision 6;
spec `planning-instruments` "Control resolution"). The plan names this instrument without
defining it; design.md decision 6 records the definition: descriptive of the criterion's
resolution, takes `random_policy` as floor.

Control: `random_policy`, an artifact of the same contract, not recomputation (design.md
decision 9). Ported from `mpc/metrics.py::summarize_difficulty_bins` at `2e5abcb`
(WMDX_LEGACY_REPO).

Skeleton by task 1.1; tests by task 2.1; implementation by task 2.2.
"""
