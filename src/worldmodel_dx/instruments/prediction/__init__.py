"""instruments.prediction: one-step skill, its placebo controls made citable on their own,
and free-running rollout error per horizon -- three instruments fed by the `transitions` and
`rollouts` artifacts (proposal "What Changes", port-prediction-instruments; design
"Contracts").

`one_step/` reports `mse_pred`, `mse_copy_last`, the derived skill and a clustered bootstrap
interval by episode (design "Decisions" 4: "skill is derived, never stored"); its control is
`copy_last`. `placebos/` reports the `error_summary` of every placebo the `transitions`
producer computed against `real` -- mean, median, standard deviation, 90th percentile, ratios
to `real` and AUROC -- ported from `analysis/checkpoint.py::error_summary`; it is
`one_step`'s own control set made citable on its own (design "Decisions" 7). `rollout_error/`
reduces the `rollouts` artifact into `mse_real`, `mse_copy_last`, skill and an interval per
horizon; its control is also `copy_last`. Each ships its own `requires.yaml`, since a suite
composes the three independently (design "Decisions" 7).

Skeleton created by task 1.2; `measure`, `controls` and `report` of each instrument are
implemented by task 3.2, `requires.yaml` by task 4.2.
"""
