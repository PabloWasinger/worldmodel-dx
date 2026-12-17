"""Features: instruments over the units contract (`core/model/units.py`) -- what drives one
direction at a site (`add-unit-exemplars` proposal.md "Why"; design.md decision 5).

One instrument so far: `exemplars` (`features/exemplars/measure.py`), a descriptive report
over the `exemplars` producer's own stored windows: one figure per unit, rows in group order
(top, then bottom or quantile), columns are frames, with a block heatmap over the peak frame
when the site is `frame_tokens` with a square patch grid. Later changes add `jspace` and
`sae` units kinds, reusing this same family and instrument unchanged (design.md decision 1's
own "a report ... written once against `Units` therefore works for every kind").
"""
