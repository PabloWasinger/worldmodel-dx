"""Geometry: the gaussianity ladder over latents (proposal "Why": Phase 3 row
`port-geometry-instrument`).

One instrument so far: `gaussianity` (whitening gap, marginal moments, Shapiro reject
fraction with its effective sample size, sliced Wasserstein distance to a Gaussian,
eigen-spectrum deviation, plus the OU dynamic level over consecutive frames), controlled
against the same ladder run on the state targets stored beside the latents (design decision
3: "a latent that looks less Gaussian than the state it encodes says something about the
encoder, not the world"). Shared math lives in `instruments._common.gaussianity`.
"""
