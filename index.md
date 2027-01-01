# LLM Systems

Working notes on how language models are trained, served and run on GPUs, organised as separate courses. Each chapter starts from a question, derives the maths, then shows the code with the tensor shapes written out.

## Courses

| Course | What it covers | Status |
|---|---|---|
| {doc}`GPU kernel programming <gpu-kernels/index>` | How the GPU runs a kernel, and how to write fast ones, following ten Colfax Research articles alongside NVIDIA's own code | 4 pages up, 10 planned |
| {doc}`nano-vLLM <nano-vllm/index>` | How a small inference engine serves a model, file by file | 13 chapters |
| {doc}`Mini-SGLang <mini-sglang/index>` | How a small version of SGLang serves a model, and what it does differently from nano-vLLM | Planned: 7 chapters |
| {doc}`Unsloth <unsloth/index>` | How a small library trains a 4-bit model on one GPU, file by file | 8 chapters |
| {doc}`Compilers for GPU kernels <gpu-compilers/index>` | How tinygrad v0.15.0 turns a line of tensor code into C and GPU kernels, file by file, and what it does with Qwen3 | 15 chapters |
| {doc}`Post-training <post-training/index>` | KL divergence, supervised fine-tuning, reward models, RLHF, DPO and PPO | 17 chapters |

```{toctree}
:hidden:

gpu-kernels/index
nano-vllm/index
mini-sglang/index
unsloth/index
gpu-compilers/index
post-training/index
```
