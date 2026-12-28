# LLM Systems

Working notes on how language models are trained, served and run on GPUs, organised as separate courses. Each chapter starts from a question, derives the maths, then shows the code with the tensor shapes written out.

## Courses

| Course | What it covers | Status |
|---|---|---|
| {doc}`Post-training <post-training/index>` | KL divergence, supervised fine-tuning, reward models, RLHF, DPO and PPO | 17 chapters |
| {doc}`nano-vLLM <nano-vllm/index>` | How a small inference engine serves a model, file by file | 13 chapters |
| {doc}`GPU kernel programming <gpu-kernels/index>` | How the GPU runs a kernel, and how to write fast ones | Planned |

```{toctree}
:hidden:

post-training/index
nano-vllm/index
gpu-kernels/index
```
