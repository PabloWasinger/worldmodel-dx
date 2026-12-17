"""instruments.planning: certified success, selection versus availability, calibration gap
and control resolution over the `plans` artifact (proposal.md "What Changes"; design.md
"Contracts"; spec `planning-instruments`).

Four directories, each `measure.py` (pure over plans arrays, no model, no environment, no
Hydra), `controls.py`, `requires.yaml`, `report.py` (ADR-0005). Shared Spearman and rank
helpers live in `instruments/_common/ranking.py`.

Skeleton by task 1.1; measure and controls by tasks 2.2 and 3.2; runner integration by
task 4.2.
"""
