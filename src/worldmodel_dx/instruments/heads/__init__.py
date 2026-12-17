"""Heads: instruments over the `head` producer's trained readouts (`add-site-heads`
proposal.md "Why").

One instrument so far: `benchmark` (`heads/benchmark/measure.py`), which scores a head's
test predictions against its shuffled-label control (design.md decision 6). Shared math
lives in `instruments._common.probes`.
"""
