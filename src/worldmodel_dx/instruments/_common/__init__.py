"""instruments._common: helpers shared across instrument families, imported by `measure.py`
modules but not itself an instrument -- no `requires.yaml`, never discovered by
`core.runner.registry.discover`.

`bootstrap.py` holds `clustered_bootstrap_ci`, the episode-clustered percentile interval
every probe (`_common/probes.py`, `heads/benchmark`) and `instruments/prediction/one_step`/
`instruments/prediction/rollout_error` call (design "Decisions" 5, port-prediction-
instruments; `unify-probes` design.md decision 6: the only bootstrap on the probe path).
`controls.py` holds `shuffled_train_labels`, the shuffled-label control `probing/static_probe`
and `probing/mdl` both import (`unify-probes` design.md decision 6).
"""
