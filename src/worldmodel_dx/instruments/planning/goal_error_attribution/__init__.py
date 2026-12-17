"""instruments.planning.goal_error_attribution: per episode and source site, decomposes the
planner's transported goal error `g = J_lᵀ (ẑ_H - z_goal)` on a linear head's pulled-back
directions, grouped by state group, against certified success (proposal.md "What Changes";
design.md decisions 1, 2, 4; spec `lens-diagnosis` "Goal error decomposed on state
directions").

Controls: `random_subspace` (replaces each site's pulled-back directions with seeded Gaussian
directions of the same shape) and `shuffled_success` (permutes success across episodes with a
seed), both design.md decision 5.

Skeleton, tests and implementation land together by task 1.1.
"""
