"""instruments.symmetry.equivariance_encoder: does a quarter turn of the scene act on the
latent as a clean rotation? (change `add-equivariance-encoder`, design decisions 3-5).

Fits `z_k ≈ A_k z + b_k` per turn on train pairs and reports, on test pairs, the residual,
the distance to invariance, the orthogonality defect of `A_k` in the latent's principal
subspace, the group composition defects and the spectrum of the one-turn map. Controls:
`shuffled_pairs` and `gaussian_null`.
"""
