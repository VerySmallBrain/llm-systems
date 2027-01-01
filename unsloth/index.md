# Unsloth

How a small library fine-tunes a language model quickly on one GPU, file by file. The examples train Llama-2-7B in 4 bits, with LoRA adapters of rank 16.

| Part | Question it answers |
|---|---|
| {doc}`Model <llama>` | How does Unsloth replace the forward pass without changing the training loop, and how does it use weights stored in 4 bits? |
| {doc}`LoRA <fast_lora>` | How are the gradients of the adapters worked out by hand, and what does that save? |
| {doc}`Kernels <rms_layernorm>` | How are the normalisation, the rotation and the loss run forwards and backwards on the GPU? |
| {doc}`Trace <trace_training_step>` | What happens to one example in every function of a training step? |

## The version explained here

Commit [`808211931`](https://github.com/unslothai/unsloth/tree/808211931), from 2 January 2024. It has 2,772 lines of Python in 14 files.

```bash
git clone https://github.com/unslothai/unsloth
cd unsloth
git checkout 808211931
```

**Why this one?** It is the last commit before the explanations were cut. Three days later, the [next commit](https://github.com/unslothai/unsloth/commit/353432271) removed the full derivation of $dC/dX$ and many step-by-step comments. In their place it says to see the blog post. The README links to [this one](https://www.unsloth.ai/blog/mistral-benchmark).

| Version | Lines | Comments | What changed |
|---|---|---|---|
| 30 Nov 2023 | 1,968 | 339 | First upload |
| 11 Dec 2023 | 2,409 | 348 | Mistral support |
| **2 Jan 2024** | **2,772** | **398** | **Most comments before the cut** |
| 5 Jan 2024 | 2,773 | 350 | Derivations removed |
| 19 Jan 2024 | 4,031 | 456 | A much larger release |

Use this version for reading and the current one for training. This one supports Llama and Mistral models only. Two files have no chapter. `models/mistral.py` repeats `llama.py` with a sliding window added, and `models/dpo.py` only changes how a notebook shows progress.

## How the chapters were checked

Unsloth needs an NVIDIA GPU. For these chapters its unmodified code was run on a CPU instead, with stand-ins for the parts that need one.

- **Triton kernels** were run by a small interpreter that executes the same kernel code one program at a time.
- **The 4-bit functions** were rewritten in PyTorch and gave exactly the same output as bitsandbytes.
- **The attention library** was replaced by PyTorch's own attention.

On a small Llama model with random weights, the loss matched Hugging Face and PEFT, and all 28 adapter gradients agreed to within $10^{-7}$. The shapes, memory addresses and saved tensors in the chapters come from one Llama layer at full size. Speeds weren't measured. The ones quoted are Unsloth's own.

## Where it fits

| Stage | Course |
|---|---|
| What to optimise | {doc}`Post-training <../post-training/index>` |
| How to train it on one GPU | Unsloth |
| How to serve the result | {doc}`nano-vLLM <../nano-vllm/index>` |
| How the kernels work | {doc}`GPU kernel programming <../gpu-kernels/index>` |
| How a compiler writes them | {doc}`Compilers for GPU kernels <../gpu-compilers/index>` |

A model trained with LoRA has to be merged before nano-vLLM can serve it, because {doc}`loader.py <../nano-vllm/loader>` loads only complete weights. In the notation of these chapters, $W_{\text{new}}=W+s\,AB$.

## Further reading

- [Unsloth's breakdown post](https://www.unsloth.ai/blog/mistral-benchmark) measures 12 changes one at a time. Most of them are in the files explained here.
- [The launch post](https://unsloth.ai/introducing) introduces the hand-written gradients and the order of multiplication.
- [HyperLearn](https://github.com/unslothai/hyperlearn) is Daniel Han's earlier project. Its 2018 PDF, *Modern Big Data Algorithms*, covers SVD and least squares, and already chooses the order of matrix products to save work.

```{toctree}
:hidden:

Papers: FlashAttention <papers>
Complete source at 808211931 <source>
```

```{toctree}
:hidden:
:caption: Part I, Model

llama.py: taking over the model <llama>
utils.py: 4-bit weights <utils>
```

```{toctree}
:hidden:
:caption: Part II, LoRA

fast_lora.py: gradients by hand <fast_lora>
swiglu.py: gated activation <swiglu>
```

```{toctree}
:hidden:
:caption: Part III, Kernels

rms_layernorm.py: RMSNorm <rms_layernorm>
rope_embedding.py: RoPE <rope_embedding>
cross_entropy_loss.py: loss <cross_entropy_loss>
```

```{toctree}
:hidden:
:caption: Trace

One training step <trace_training_step>
```

Unsloth is copyright 2023-present Daniel Han-Chen and the Unsloth team, under the [Apache 2.0 licence](https://github.com/unslothai/unsloth/blob/808211931/LICENSE).
