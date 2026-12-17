"""The LeWM model family (design "Contracts"; see `VENDORED.md` for provenance).

`jepa.py` and `module.py` are the vendored, unchanged JEPA encoder/predictor/action-encoder
graph. `vit_hf.py` builds the HuggingFace `ViTModel` encoder from a resolved config.
`loading.py` rebuilds the graph from a run's stored config and loads its checkpoint.
`adapter.py` implements `LewmModel`, the model-protocol adapter over that graph. Populated by
the change `add-model-protocol`.
"""
