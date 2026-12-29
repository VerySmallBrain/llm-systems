# Unsloth

How a small library fine-tunes a language model quickly on one GPU. This course reads an early version of [Unsloth](https://github.com/unslothai/unsloth), because its comments still derive the gradients by hand.

## The version to read

Commit [`808211931`](https://github.com/unslothai/unsloth/tree/808211931), from 2 January 2024. It has 2,772 lines of Python in 14 files.

```bash
git clone https://github.com/unslothai/unsloth
cd unsloth
git checkout 808211931
```

**Why this one?** It is the last commit before the explanations were cut. Three days later, the [next commit](https://github.com/unslothai/unsloth/commit/353432271) removed the full derivation of $dC/dX$ and many step-by-step comments. In their place it says to see the blog post. The README links to [this one](https://unsloth.ai/blog/mistral-benchmark).

| Version | Lines | Comments | What changed |
|---|---|---|---|
| 30 Nov 2023 | 1,968 | 339 | First upload |
| 11 Dec 2023 | 2,409 | 348 | Mistral support |
| **2 Jan 2024** | **2,772** | **398** | **Most comments before the cut** |
| 5 Jan 2024 | 2,773 | 350 | Derivations removed |
| 19 Jan 2024 | 4,031 | 456 | A much larger release |

Later versions are much larger. Use this one for reading and the current one for training.

## What each part answers

| Part | Question |
|---|---|
| 1. Taking over the model | How does Unsloth replace the forward pass without changing the training loop? |
| 2. Quantised weights | How does a 4-bit weight become usable for one multiplication? |
| 3. LoRA by hand | How are the LoRA gradients derived, and what does that save? |
| 4. GPU kernels | How are the forward and backward passes written in Triton? |
| 5. Loss | How is the gradient of the loss computed without a second tensor the size of the logits? |

The chapters aren't written yet. `models/mistral.py` repeats part 1 for a second model, and `models/dpo.py` only changes how a notebook shows progress, so both can wait.

## The main idea in each part

**1. Taking over the model** ([llama.py](https://github.com/unslothai/unsloth/blob/808211931/unsloth/models/llama.py), [loader.py](https://github.com/unslothai/unsloth/blob/808211931/unsloth/models/loader.py)). `pre_patch()` swaps the `forward` methods of Hugging Face's Llama classes for Unsloth's own. The training loop still calls the same model, but different code runs.

**2. Quantised weights** ([utils.py](https://github.com/unslothai/unsloth/blob/808211931/unsloth/kernels/utils.py)). Each frozen weight is stored in 4 bits, in a format called NF4. The GPU can't multiply it in that form, so `fast_dequantize()` expands one matrix to 16 bits just before it is used.

**3. LoRA by hand** ([fast_lora.py](https://github.com/unslothai/unsloth/blob/808211931/unsloth/kernels/fast_lora.py)). LoRA freezes the large weight $W$ and trains two thin matrices beside it:

$$
Y=XW+s(XA)B
$$

PyTorch would normally record every operation and work out the gradients itself. `LoRA_MLP` treats the whole MLP as one operation and writes its backward pass by hand. It saves only the input, two intermediate results and the small LoRA matrices, then recomputes the rest.

**4. GPU kernels** ([swiglu.py](https://github.com/unslothai/unsloth/blob/808211931/unsloth/kernels/swiglu.py), [rms_layernorm.py](https://github.com/unslothai/unsloth/blob/808211931/unsloth/kernels/rms_layernorm.py), [rope_embedding.py](https://github.com/unslothai/unsloth/blob/808211931/unsloth/kernels/rope_embedding.py)). The activation, the normalisation and the rotary embedding each have their own Triton kernels. All three backward passes write their results over tensors they were given, instead of allocating new ones. In the forward pass, only the rotary embedding does this.

**5. Loss** ([cross_entropy_loss.py](https://github.com/unslothai/unsloth/blob/808211931/unsloth/kernels/cross_entropy_loss.py)). The forward pass keeps one loss and one log-sum-exp value per token. The backward pass then writes the gradient over the logits themselves.

## Where it fits

| Stage | Course |
|---|---|
| What to optimise | {doc}`Post-training <../post-training/index>` |
| How to train it on one GPU | Unsloth |
| How to serve the result | {doc}`nano-vLLM <../nano-vllm/index>` |
| How the kernels work | {doc}`GPU kernel programming <../gpu-kernels/index>` |
| How a compiler writes them | {doc}`Compilers for GPU kernels <../gpu-compilers/index>` |

Two chapters connect directly:

- {doc}`DPO <../post-training/rlhf/dpo>` compares the model being trained with a frozen reference. With LoRA, switching the adapter off gives that reference, so a second copy of the model isn't needed. This version supports that.
- {doc}`loader.py <../nano-vllm/loader>` can load only complete weights. A model trained with LoRA must be merged first: $W_{\text{new}}=W+s\,AB$ in Unsloth's layout.

## Before you start

- **This version supports Llama and Mistral models only.** Qwen3 came out later, so training it needs a current release.
- **The SwiGLU kernel was improved later.** [A fix on 28 January 2024](https://github.com/unslothai/unsloth/commit/e2bbd3819) computes the activation in 32 bits. Compare the two when you reach part 4.

```{toctree}
:hidden:

Overview and links <self>
```

Unsloth is copyright 2023-present Daniel Han-Chen and the Unsloth team, under the [Apache 2.0 licence](https://github.com/unslothai/unsloth/blob/808211931/LICENSE).
