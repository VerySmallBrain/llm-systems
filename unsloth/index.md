# Unsloth

How a small library fine-tunes a language model quickly on one GPU, file by file. The examples train Llama-2-7B in 4 bits, with LoRA adapters of rank 16.

| Part | Chapters | Question it answers |
|---|---|---|
| {doc}`Loading the model <loader>` | `loader.py`, `llama.py`, `_utils.py` | How does Unsloth replace the forward pass without changing the training loop, and what has to be frozen and checked first? |
| {doc}`One decoder layer <rms_layernorm>` | `rms_layernorm.py`, `utils.py`, `fast_lora.py`, `rope_embedding.py`, attention, `swiglu.py` | What happens to a token inside one layer, forwards and backwards, in the order the layer runs it? |
| {doc}`The loss <cross_entropy_loss>` | `cross_entropy_loss.py` | How do the logits become a loss and their own gradient? |
| {doc}`Trace <trace_training_step>` | All of the above | What happens to one example in every function of a training step? |

{doc}`The FlashAttention notes <papers>` derive attention's backward pass element by element, and the derivations in every chapter follow their form. {doc}`The complete source <source>` prints every file of the version explained here.

## The thread through the files

The chapters follow the path that one training step takes through the code, not the order of the files. That path was recorded by running one step of Unsloth's unmodified code at this commit on a small Llama model, and writing down every Unsloth function as it was first entered.

| Stage | Function, in the order it first runs | File and lines | Chapter |
| --- | --- | --- | --- |
| Load | `FastLanguageModel.from_pretrained()` | `models/loader.py`, 38 to 79 | {doc}`loader.py <loader>` |
| | `FastLlamaModel.from_pretrained()`, then `pre_patch()` | `models/llama.py`, 625 to 718 and 612 to 620 | {doc}`llama.py <llama>` |
| | `patch_tokenizer()` | `models/_utils.py`, 97 to 114 | {doc}`_utils.py <_utils>` |
| | `FastLlamaModel.post_patch()` | `models/llama.py`, 723 to 762 | {doc}`llama.py <llama>` |
| | `check_tokenizer()` | `models/_utils.py`, 118 to 137 | {doc}`_utils.py <_utils>` |
| Adapters | `FastLlamaModel.get_peft_model()` | `models/llama.py`, 767 to 895 | {doc}`llama.py <llama>` |
| | `prepare_model_for_kbit_training()` | `models/_utils.py`, 57 to 93 | {doc}`_utils.py <_utils>` |
| Forward | `PeftModelForCausalLM_fast_forward()`, `LlamaForCausalLM_fast_forward()`, `LlamaModel_fast_forward()`, `LlamaDecoderLayer_fast_forward()` | `models/llama.py`, 582, 511, 337 and 276 | {doc}`llama.py <llama>` |
| | `fast_rms_layernorm()` and its kernel | `kernels/rms_layernorm.py` | {doc}`rms_layernorm.py <rms_layernorm>` |
| | `LlamaAttention_fast_forward()` | `models/llama.py`, 162 to 271 | {doc}`llama.py <llama>`, {doc}`attention <attention>` |
| | `apply_lora_qkv()`, `get_lora_parameters()`, `LoRA_QKV.forward()`, `matmul_lora()` | `kernels/fast_lora.py` | {doc}`fast_lora.py <fast_lora>` |
| | `QUANT_STATE()`, `fast_dequantize()` | `kernels/utils.py` | {doc}`utils.py <utils>` |
| | `fast_rope_embedding()` and its kernel | `kernels/rope_embedding.py` | {doc}`rope_embedding.py <rope_embedding>` |
| | xFormers' `memory_efficient_attention()`, or `flash_attn_func()` | outside Unsloth | {doc}`attention <attention>` |
| | `apply_lora_o()`, `LoRA_W.forward()` | `kernels/fast_lora.py` | {doc}`fast_lora.py <fast_lora>` |
| | `apply_lora_mlp()`, `LoRA_MLP.forward()`, `swiglu_fg_kernel()` | `kernels/fast_lora.py`, `kernels/swiglu.py` | {doc}`fast_lora.py <fast_lora>`, {doc}`swiglu.py <swiglu>` |
| | `fast_cross_entropy_loss()` and its kernel | `kernels/cross_entropy_loss.py` | {doc}`cross_entropy_loss.py <cross_entropy_loss>` |
| Backward | `Fast_CrossEntropyLoss.backward()`, the final norm's backward, then each layer run again and differentiated | all of the above, in reverse | {doc}`Trace <trace_training_step>` |
| Update | `optimizer.step()` | outside Unsloth | {doc}`Trace <trace_training_step>` |

The recorded counts for a model with 2 layers show the shape of the step. The norm ran 5 times in the forward pass, twice per layer and once at the end, and 4 more times in the backward pass, when each layer was run again from its stored input. Attention ran 4 times: twice in the forward pass, and twice more when the backward pass ran each layer again. The optimiser's step entered no Unsloth function at all.

**Why not one chapter per file, in the order of the file table?** Three files are used at several points of the step, and following the step keeps each chapter next to the one that feeds it. The norm comes first because it is the first thing a layer does. `utils.py` comes before `fast_lora.py` because the first projection expands a 4-bit weight before it multiplies anything. Attention gets a chapter of its own although Unsloth doesn't implement it, because it is the one step of the layer that Unsloth hands to a library.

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

Use this version for reading and the current one for training. This one supports Llama and Mistral models only. Six files have no chapter. `pyproject.toml` lists the dependencies, `unsloth/__init__.py` picks GPU 0 and checks PyTorch, bitsandbytes and Triton, and the other two `__init__.py` files only export names. `models/mistral.py` repeats `llama.py` with a sliding window added, and `models/dpo.py` only changes how a notebook shows progress. It is imported every time all the same, and through Transformers it needs IPython, which none of the install options lists. Outside a notebook, `import unsloth` stops with `No module named 'IPython'` until that package is installed. {doc}`The attention chapter <attention>` uses `pyproject.toml` to find out which attention library is installed.

:::{admonition} Bug
:class: bug

**An import that only works in a notebook.** In a plain Python script, `import unsloth` stops with an error.

**What goes wrong, and when.** Without the IPython package, the first import ends with `No module named 'IPython'`. A notebook always has IPython, so the error only shows in a script or on a server. None of Unsloth's install options lists the package.

**The lines at fault.** They are [lines 15–19](https://github.com/unslothai/unsloth/blob/808211931/unsloth/models/dpo.py#L15-L19) of `models/dpo.py`, which is imported with everything else. The Transformers file they name imports IPython on its first lines.

```python
from transformers.utils.notebook import (
    IntervalStrategy,
    NotebookTrainingTracker,
    NotebookProgressCallback,
)
```

**The fix.** Let the import fail. The names are only used inside a notebook.

```python
try:
    from transformers.utils.notebook import (
        IntervalStrategy,
        NotebookTrainingTracker,
        NotebookProgressCallback,
    )
    HAS_NOTEBOOK = True
except ImportError:
    HAS_NOTEBOOK = False
```

Without changing the file, `pip install ipython` also works.

**How sure.** Sure. The import failed with IPython blocked and worked with this change. Unsloth made the same change on 3 March 2024.

Found by Claude.
:::

Three more bugs in this version are boxed on the pages that they belong to. Two are in `llama.py`: [prompts of different lengths get wrong completions](llama.md#leave-the-padding-in) when they run together, and [several new tokens that join a cache at once](llama.md#generate-one-token-at-a-time) get wrong logits. The third is in `utils.py`: [a 4-bit model loaded in 32 bits](utils.md#expand-the-weights) gets wrong weights. Smaller faults stay in the text of the chapters.

## How the chapters were checked

Unsloth needs an NVIDIA GPU. For these chapters its unmodified code was run on a CPU instead, with stand-ins for the parts that need one.

- **Triton kernels** were run by a small interpreter that executes the same kernel code one program at a time.
- **The 4-bit functions** were rewritten in PyTorch for the first three passes below. The fourth ran bitsandbytes' own. An earlier version of this page said that they gave exactly the same output as bitsandbytes. bitsandbytes' 4-bit kernels need a GPU, so those passes couldn't compare the two. What they checked is that the rewrite uses bitsandbytes 0.41.3's own table of 16 values and the same blocks, and that the second level of the block maxima runs bitsandbytes' own CPU code.
- **The attention library** was replaced by PyTorch's own attention.
- **`bfloat16`** was left out of the runs. Triton's interpreter cuts off the extra bits when it stores `bfloat16`, where a GPU rounds to the nearest value, and it multiplies two `bfloat16` values wrongly. So every run in the first three passes used 32 bits. Where the chapters say how a kernel rounds in `bfloat16`, that came from compiling it for an A100 without one and reading its PTX. The fourth pass confirmed it by running the kernels with the right rounding.

On a small Llama model with random weights, in 32 bits, the loss matched Hugging Face and PEFT, and all 28 adapter gradients agreed to within $10^{-7}$. The shapes, memory addresses and saved tensors in the chapters come from one Llama layer at full size. Speeds weren't measured. The ones quoted are Unsloth's own.

**The revision of 1 January 2027** repeated those checks from the start, with the code at this commit run again rather than taken from the earlier runs.

- **Quoted code:** every line inside a code block that names a file was looked up in that file at this commit. None was missing.
- **A whole step:** Unsloth's unmodified code ran one training step on a Llama model with 2 layers, a hidden size of 64 and 4 heads, with the adapters' second matrices set to random values so that no gradient was zero by construction. The loss matched Hugging Face and PEFT exactly, and the largest difference in the 28 adapter gradients was $6\times10^{-8}$. With 2 key and value heads instead of 4, it was $4.5\times10^{-8}$.
- **The check can fail:** with one sign reversed in the norm's backward kernel, the largest difference rose to 0.064.
- **Each kernel:** the norm, the rotation, SwiGLU, the loss and `LoRA_MLP` were run on their own against PyTorch, at P's shapes and at edge shapes such as one token or a row that isn't a power of two. Each chapter ends with the results.
- **The FlashAttention algorithm:** its tiled forward pass and recomputing backward pass were written out and compared with autograd at uneven block sizes. The libraries themselves need an NVIDIA GPU and weren't run.

These runs corrected a memory figure in the norm chapter and the overflow threshold of `float16`. They also found behaviour of the code that no chapter described: `check_tokenizer()` skips special tokens stored as a list, `patch_tokenizer()` has a fallback that can't run and gives the model a different padding ID from the tokenizer, `get_peft_model()` asserts on an argument marked as unused, `loader.py` reads the configuration without the access token, the loss is NaN when every label is ignored, and only some install options bring FlashAttention.

**A second pass** went back over the chapters with the questions from the preface of the {doc}`original nano-vLLM draft <../nano-vllm/draft>`, above all *where was this object originally constructed?* The chapters answered it for Unsloth's own objects, but not for the ones that Transformers, bitsandbytes and PEFT build, and the loading of the weights had the same gap as that draft: one sentence. The pass added three traces, each run with the real library code.

- **The 4-bit weights:** {doc}`llama.py <llama>` follows one weight from the checkpoint through `Params4bit.cuda()`, which converts it to `float16` before rounding. That conversion is why every `quant_state` records `float16` until `post_patch()` changes it.
- **The adapters:** {doc}`llama.py <llama>` shows why PEFT leaves them in `float32` and derives the range of their first values, $\pm1/\sqrt n$.
- **The RoPE tables:** {doc}`rope_embedding.py <rope_embedding>` gives their length, 4096 rather than 2048, and the rounding from storing them in `bfloat16`.

**A third pass** predicted the other kinds of gap from how the nano-vLLM chapters developed, from the first draft to the final files, and from the questions that the preface lists. For each kind it searched every page.

- **The value actually passed.** The draft's stride question was answered in general but not with the number nano-vLLM passes. Here, the norm chapters passed `eps` without saying that P's model gives $10^{-5}$, from `rms_norm_eps` in the checkpoint's configuration. {doc}`rms_layernorm.py <rms_layernorm>` now traces it and works out when it matters: below a root mean square of about 0.022, it shrinks the scale by more than 1%.
- **Numerical precision.** The nano-vLLM RoPE chapter has a section of its own on restoring the original precision. Here, no chapter said where `bfloat16` rounding happens. Compiling the kernels showed that the norm and SwiGLU kernels round once, where Hugging Face rounds twice, so in `bfloat16` they don't give Hugging Face's numbers and are slightly more accurate. The RoPE kernel rounds after each operation, as Hugging Face does, and should give the same bits. {doc}`rms_layernorm.py <rms_layernorm>`, {doc}`swiglu.py <swiglu>` and {doc}`rope_embedding.py <rope_embedding>` show the instructions.
- **Checks that couldn't fail.** The nano-vLLM redline method asks for every check to be tried on a case with a known answer. The norm chapter's `bfloat16` row came from Triton's interpreter, which rounds `bfloat16` wrongly, so it measured the interpreter. The chapter now says so in a box, and this page no longer claims that the 4-bit rewrite matched bitsandbytes exactly.

**A fourth pass**, later on 1 January 2027, read every chapter again against the source and took none of the earlier results on trust. It replaced three of the stand-ins with the real thing. bitsandbytes' CUDA kernels were compiled for the CPU and run. Transformers' own loader, Accelerate's wrappers and Transformers' own `Trainer` ran around Unsloth's code. A second emulator, written separately, ran the Triton kernels with the right `bfloat16` rounding. The derivations, the kernels' results and the numbers in all six tinygrad boxes held. These statements didn't, and the ones that are easy to get wrong again have a Mix-up box.

| Chapter | What it said | What is true |
| --- | --- | --- |
| {doc}`llama.py <llama>` | P's model keeps a length limit of 2048, and a script that loads with 1024 fails | It keeps 4096, the larger of the two limits, and 1024 works |
| {doc}`Attention <attention>` | FlashAttention runs only if `flash-attn` is installed | xFormers runs its own copy of it on any recent GPU |
| {doc}`Attention <attention>` | The running output is already divided by the running sum | In the version that runs here it is divided once, at the end |
| {doc}`llama.py <llama>` | A loaded layer has no `forward` of its own | Accelerate gives it one, so the classes must be patched before the load |
| {doc}`llama.py <llama>` | Without the hook on the embedding, the first layer's adapters don't train | None do, and `backward()` stops with an error |
| {doc}`The loss <cross_entropy_loss>` | The trainer's `outputs.logits` holds the gradient after the backward pass | It holds a 32-bit copy made before it. Only a loop that calls the model directly sees the gradient |
| {doc}`The loss <cross_entropy_loss>` | Hugging Face always copies the logits to drop a row | Only for two or more examples. The table also left out the largest tensor it keeps, the log of every probability |

It also filled gaps: what `bf16 = True` is needed for, why batches of uneven prompts generate wrong completions, when writing over a gradient is safe, why the padding token isn't the end-of-sequence token, how two weights share a byte, and {doc}`a check of the whole step <trace_training_step>` in the types that P really uses.

What is still unchecked needs a GPU: the compiled kernels of FlashAttention and xFormers, the GPU's approximate square root and exponential, and every speed.

## Where it fits

| Stage | Course |
|---|---|
| What to optimise | {doc}`Post-training <../post-training/index>` |
| How to train it on one GPU | Unsloth |
| How to serve the result | {doc}`nano-vLLM <../nano-vllm/index>` |
| How the kernels work | {doc}`GPU kernel programming <../gpu-kernels/index>` |
| How a compiler writes them | {doc}`Compilers for GPU kernels <../gpu-compilers/index>` |

A model trained with LoRA has to be merged before nano-vLLM can serve it, because {doc}`loader.py <../nano-vllm/loader>` loads only complete weights. In the notation of these chapters, $W_{\text{new}}=W+s\,AB$.

**Is Unsloth an add-on to nano-vLLM?** In what each one does, yes. Unsloth trains and nano-vLLM serves, they share no code, and the hand-over between them is a file of merged weights. Three things in the code at these two commits qualify that.

| Question | What the code says |
| --- | --- |
| Is there a model both can run? | No. nano-vLLM at `bb823b3` builds `Qwen3ForCausalLM` for every checkpoint, in `model_runner.py` line 31. Unsloth at `808211931` accepts only Llama and Mistral, and `loader.py` raises `NotImplementedError` for anything else. |
| Does Unsloth write the merged weights? | Not at this commit. `llama.py` has no merge or save function. Merging is left to PEFT, and a 4-bit base weight has to be expanded to 16 bits first. |
| Do they overlap anywhere? | A little. Both compute RMSNorm and RoPE, and Unsloth has its own generation path with a KV cache, `LlamaAttention_fast_forward_inference()`, which {doc}`llama.py <llama>` compares with nano-vLLM's. |

So the two courses fit together as the stages of one pipeline, but with these versions a model trained by Unsloth can't be served by nano-vLLM without changes to one of them.

## Further reading

- [Unsloth's breakdown post](https://www.unsloth.ai/blog/mistral-benchmark) measures 11 changes one at a time. Most of them are in the files explained here.
- [The launch post](https://unsloth.ai/introducing) introduces the hand-written gradients and the order of multiplication.
- [HyperLearn](https://github.com/unslothai/hyperlearn) is Daniel Han's earlier project. Its 2018 PDF, *Modern Big Data Algorithms*, covers SVD and least squares, and already chooses the order of matrix products to save work.

```{toctree}
:hidden:

Papers: FlashAttention <papers>
Complete source at 808211931 <source>
```

```{toctree}
:hidden:
:caption: Part I, Loading the model

loader.py: choosing the model <loader>
llama.py: taking over the model <llama>
_utils.py: freezing the model <_utils>
```

```{toctree}
:hidden:
:caption: Part II, One decoder layer

rms_layernorm.py: RMSNorm <rms_layernorm>
utils.py: 4-bit weights <utils>
fast_lora.py: gradients by hand <fast_lora>
rope_embedding.py: RoPE <rope_embedding>
Attention: xFormers and FlashAttention <attention>
swiglu.py: gated activation <swiglu>
```

```{toctree}
:hidden:
:caption: Part III, The loss

cross_entropy_loss.py: loss <cross_entropy_loss>
```

```{toctree}
:hidden:
:caption: Trace

One training step <trace_training_step>
```

Unsloth is copyright 2023-present Daniel Han-Chen and the Unsloth team, under the [Apache 2.0 licence](https://github.com/unslothai/unsloth/blob/808211931/LICENSE).
