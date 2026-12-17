"""Surprise family: violation of expectation over a model's own prediction error (proposal
"Capabilities": `surprise-instrument`; design "Context").

`core/artifacts/surprise.py` produces the real and violated surprises per test window;
`instruments/surprise/voe/` reports their AUROCs against real surprise, with a
distance-matched and a valid-action control. Ported from the previous repository's PR #40,
branch `voe-first-try` (proposal "Why"): freeze, time reversal, target teleport within the
episode, and cross-episode targets.
"""
