# LLM Systems

A chess grandmaster knows around ten thousand games by heart, each one playable forwards and backwards. Not the rules of how a bishop moves, but whole games. This site is my attempt to build that library for AI. Each game is one complete idea: the mathematics of RoPE is a game, and RoPE in code is another. Each one becomes a document of its own, with the questions it answers attached, so the whole collection can be searched like a player recalls a position. The field is young, and most of its games are still locked inside companies. Open source is the part anyone can study, and this is my annotated collection of it.

I call each of these a page. A page is one complete idea, in one box, with a label at the top. It is dense, and it assumes some background. It doesn't have to fit on a sheet of paper. When I have 10,000 of them, I will consider myself well studied in this topic.

**To do**

1. **Extend nano-vLLM into a Mini-SGLang web server:** radix cache, chunked prefill, overlap scheduling, an OpenAI-compatible server, and FlashAttention-3 and FlashInfer kernels. Later, speculative decoding from full SGLang.
2. **Run nano-vLLM's Qwen3 on compiler code:** the tinygrad rewrite of the same model, in place of library kernels. In progress.
3. **Extend Unsloth with reinforcement learning:** move to a later Unsloth that trains with RL, and add the RLHF maths derivations to it.
4. **Final project, join them together:** the extended nano-vLLM serving a model that Unsloth trains with RL, as a working website where anyone can type a prompt.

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
