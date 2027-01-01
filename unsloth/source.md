# Complete source

Unsloth at commit [`808211931`](https://github.com/unslothai/unsloth/tree/808211931d80a7883d658b6f2928dc0a4028a720), complete and unchanged. Every chapter of this course reads this version.

| | |
|---|---|
| Commit | `808211931d80a7883d658b6f2928dc0a4028a720` |
| Date | 2 January 2024, 03:41 in the author's time zone (1 January 2024, 16:41 UTC) |
| Author | Daniel Han-Chen |
| Message | Update llama.py |
| Next commit | [`353432271`](https://github.com/unslothai/unsloth/commit/353432271d), 5 January 2024, which removed the derivations |

```bash
git clone https://github.com/unslothai/unsloth
cd unsloth
git checkout 808211931d80a7883d658b6f2928dc0a4028a720
```

## Licence

Unsloth is copyright 2023-present Daniel Han-Chen and the Unsloth team, used under the Apache License 2.0. Each file below is copied byte for byte from the commit and keeps its own copyright and licence header at the top. The full licence text is in [`LICENSE-unsloth`](https://github.com/VerySmallBrain/llm-systems/blob/main/LICENSE-unsloth), which is identical to the [`LICENSE`](https://github.com/unslothai/unsloth/blob/808211931/LICENSE) file at this commit. The commit has no NOTICE file.

The README, `.gitignore` and the eight images in `images/` are left out, because they aren't source code. The images are mostly Unsloth's logos.

## Files

The 14 Python files have 2,772 lines. `pyproject.toml` adds 126 more.

| File | Lines | Chapter, or what it does |
|---|---|---|
| {ref}`pyproject.toml <pyproject-toml>` | 126 | Package settings and dependencies |
| {ref}`unsloth/__init__.py <unsloth---init---py>` | 85 | Picks GPU 0 and checks PyTorch, bitsandbytes and Triton on import |
| {ref}`unsloth/models/__init__.py <unsloth-models---init---py>` | 18 | Exports the model classes and `PatchDPOTrainer` |
| {ref}`unsloth/models/loader.py <unsloth-models-loader-py>` | 81 | {doc}`loader.py <loader>` |
| {ref}`unsloth/models/llama.py <unsloth-models-llama-py>` | 897 | {doc}`llama.py <llama>` |
| {ref}`unsloth/models/_utils.py <unsloth-models--utils-py>` | 138 | {doc}`_utils.py <_utils>` |
| {ref}`unsloth/models/mistral.py <unsloth-models-mistral-py>` | 344 | `llama.py` with a sliding window added |
| {ref}`unsloth/models/dpo.py <unsloth-models-dpo-py>` | 74 | Changes how a notebook shows DPO training progress |
| {ref}`unsloth/kernels/__init__.py <unsloth-kernels---init---py>` | 24 | Exports the kernels and `fast_dequantize` |
| {ref}`unsloth/kernels/utils.py <unsloth-kernels-utils-py>` | 93 | {doc}`utils.py <utils>` |
| {ref}`unsloth/kernels/fast_lora.py <unsloth-kernels-fast-lora-py>` | 426 | {doc}`fast_lora.py <fast_lora>` |
| {ref}`unsloth/kernels/swiglu.py <unsloth-kernels-swiglu-py>` | 88 | {doc}`swiglu.py <swiglu>` |
| {ref}`unsloth/kernels/rms_layernorm.py <unsloth-kernels-rms-layernorm-py>` | 149 | {doc}`rms_layernorm.py <rms_layernorm>` |
| {ref}`unsloth/kernels/rope_embedding.py <unsloth-kernels-rope-embedding-py>` | 172 | {doc}`rope_embedding.py <rope_embedding>` |
| {ref}`unsloth/kernels/cross_entropy_loss.py <unsloth-kernels-cross-entropy-loss-py>` | 183 | {doc}`cross_entropy_loss.py <cross_entropy_loss>` |

Line numbers are on GitHub: each heading below links to its file there.

(pyproject-toml)=
## `pyproject.toml`

[On GitHub](https://github.com/unslothai/unsloth/blob/808211931/pyproject.toml)

```{literalinclude} 808211931/pyproject.toml
:language: toml
```

(unsloth---init---py)=
## `unsloth/__init__.py`

[On GitHub](https://github.com/unslothai/unsloth/blob/808211931/unsloth/__init__.py)

```{literalinclude} 808211931/unsloth/__init__.py
:language: python
```

(unsloth-models---init---py)=
## `unsloth/models/__init__.py`

[On GitHub](https://github.com/unslothai/unsloth/blob/808211931/unsloth/models/__init__.py)

```{literalinclude} 808211931/unsloth/models/__init__.py
:language: python
```

(unsloth-models-loader-py)=
## `unsloth/models/loader.py`

[On GitHub](https://github.com/unslothai/unsloth/blob/808211931/unsloth/models/loader.py)

```{literalinclude} 808211931/unsloth/models/loader.py
:language: python
```

(unsloth-models-llama-py)=
## `unsloth/models/llama.py`

[On GitHub](https://github.com/unslothai/unsloth/blob/808211931/unsloth/models/llama.py)

```{literalinclude} 808211931/unsloth/models/llama.py
:language: python
```

(unsloth-models--utils-py)=
## `unsloth/models/_utils.py`

[On GitHub](https://github.com/unslothai/unsloth/blob/808211931/unsloth/models/_utils.py)

```{literalinclude} 808211931/unsloth/models/_utils.py
:language: python
```

(unsloth-models-mistral-py)=
## `unsloth/models/mistral.py`

[On GitHub](https://github.com/unslothai/unsloth/blob/808211931/unsloth/models/mistral.py)

```{literalinclude} 808211931/unsloth/models/mistral.py
:language: python
```

(unsloth-models-dpo-py)=
## `unsloth/models/dpo.py`

[On GitHub](https://github.com/unslothai/unsloth/blob/808211931/unsloth/models/dpo.py)

```{literalinclude} 808211931/unsloth/models/dpo.py
:language: python
```

(unsloth-kernels---init---py)=
## `unsloth/kernels/__init__.py`

[On GitHub](https://github.com/unslothai/unsloth/blob/808211931/unsloth/kernels/__init__.py)

```{literalinclude} 808211931/unsloth/kernels/__init__.py
:language: python
```

(unsloth-kernels-utils-py)=
## `unsloth/kernels/utils.py`

[On GitHub](https://github.com/unslothai/unsloth/blob/808211931/unsloth/kernels/utils.py)

```{literalinclude} 808211931/unsloth/kernels/utils.py
:language: python
```

(unsloth-kernels-fast-lora-py)=
## `unsloth/kernels/fast_lora.py`

[On GitHub](https://github.com/unslothai/unsloth/blob/808211931/unsloth/kernels/fast_lora.py)

```{literalinclude} 808211931/unsloth/kernels/fast_lora.py
:language: python
```

(unsloth-kernels-swiglu-py)=
## `unsloth/kernels/swiglu.py`

[On GitHub](https://github.com/unslothai/unsloth/blob/808211931/unsloth/kernels/swiglu.py)

```{literalinclude} 808211931/unsloth/kernels/swiglu.py
:language: python
```

(unsloth-kernels-rms-layernorm-py)=
## `unsloth/kernels/rms_layernorm.py`

[On GitHub](https://github.com/unslothai/unsloth/blob/808211931/unsloth/kernels/rms_layernorm.py)

```{literalinclude} 808211931/unsloth/kernels/rms_layernorm.py
:language: python
```

(unsloth-kernels-rope-embedding-py)=
## `unsloth/kernels/rope_embedding.py`

[On GitHub](https://github.com/unslothai/unsloth/blob/808211931/unsloth/kernels/rope_embedding.py)

```{literalinclude} 808211931/unsloth/kernels/rope_embedding.py
:language: python
```

(unsloth-kernels-cross-entropy-loss-py)=
## `unsloth/kernels/cross_entropy_loss.py`

[On GitHub](https://github.com/unslothai/unsloth/blob/808211931/unsloth/kernels/cross_entropy_loss.py)

```{literalinclude} 808211931/unsloth/kernels/cross_entropy_loss.py
:language: python
```
