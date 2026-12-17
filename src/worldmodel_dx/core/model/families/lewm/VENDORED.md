# Vendored code — attribution

## `jepa.py`, `module.py`

Copied unchanged from `interpretability-JEPA` (this repository's frozen origin,
`WMDX_LEGACY_REPO`, commit `2e5abcb`), where they lived at
`src/jepa_interp/models/{jepa,module}.py`. That repository had in turn copied them,
unchanged at the time, from `le-wm`; see its own `src/jepa_interp/models/VENDORED.md`
for that first copy.

| Field | Value |
|---|---|
| Original repo | https://github.com/lucas-maes/le-wm |
| Original commit | `8edfeb336732b5f3ce7b8b210d0ba370a09e2cac` |
| Via | `interpretability-JEPA` at `2e5abcb`, `src/jepa_interp/models/{jepa,module}.py` |
| Copied into this repository | 2026-09-11 |
| License | MIT |
| Original author | Lucas Maes (2026) |

## `vit_hf.py`

Vendored from `stable-pretraining`, `stable_pretraining/backbone/utils.py::vit_hf` (the
`ViTConfig` / `ViTModel` builder function only, not the rest of the module), because the
LeWM checkpoints' encoder keys are `transformers.ViTModel`'s and depending on
`stable-pretraining` for one function would pull in a training framework the repository does
not otherwise use (design decision 5, owner decision 2026-09-10).

| Field | Value |
|---|---|
| Original repo | https://github.com/rbalestr-lab/stable-pretraining |
| Version | `0.1.7` |
| Original path | `stable_pretraining/backbone/utils.py::vit_hf` |
| License | MIT |
| Original copyright | rbalestr-lab (2024) |

## Original license (MIT)

```
MIT License

Copyright (c) 2026 Lucas Maes

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## stable-pretraining license (MIT)

```
MIT License

Copyright (c) 2024 rbalestr-lab

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```
