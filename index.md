# LLM Systems

Working notes on how language models are trained, served and run on GPUs, organised as separate courses. Each chapter starts from a question, derives the maths, then shows the code with the tensor shapes written out.

## Courses

| Course | What it covers | Status |
|---|---|---|
| {doc}`Post-training <post-training/index>` | KL divergence, supervised fine-tuning, reward models, RLHF, DPO and PPO | 17 chapters |
| {doc}`nano-vLLM <nano-vllm/index>` | How a small inference engine serves a model, file by file | 13 chapters |
| {doc}`GPU kernel programming <gpu-kernels/index>` | How the GPU runs a kernel, and how to write fast ones, following ten Colfax Research articles alongside NVIDIA's own code | Planned: 10 pages |
| {doc}`Compilers for GPU kernels <gpu-compilers/index>` | How tinygrad v0.15.0 turns a line of tensor code into C and GPU kernels, file by file, and what it does with Qwen3 | 15 chapters |
| {doc}`Unsloth <unsloth/index>` | How a small library trains a 4-bit model on one GPU, file by file | 8 chapters |

## Next course: GPU kernel programming

One page for each Colfax Research article, followed from top to bottom next to NVIDIA's own code for the same idea. Questions and answers go in at the points that need explaining. None of the pages is written yet.

| | Page | NVIDIA code |
|---|---|---|
| 1 | TMA | `wgmma_tma_sm90.cu` |
| 2 | WGMMA | `wgmma_sm90.cu` |
| 3 | Pipelining | `wgmma_tma_sm90.cu` |
| 4 | Stream-K | `blackwell_gemm_streamk.cu` |
| 5 | Blackwell 1: Tensor Memory | `01_mma_sm100.cu` |
| 6 | Blackwell 2: clusters | `03_mma_tma_multicast_sm100.cu`, `04_mma_tma_2sm_sm100.cu` |
| 7 | Blackwell 3: FP4 and FP6 | `10_minimal_tensor_mma_fp8.py` |
| 8 | Blackwell 4: block scaling | `dense_blockscaled_gemm_persistent.py` |
| 9 | Cluster Launch Control | `dense_gemm_persistent_dynamic.py` |
| 10 | NVFP4 on RTX Pro | `dense_blockscaled_gemm_persistent_cooperative.py` |

Seven walkthroughs of other matrix multiplication kernels go at the back. The {doc}`full plan <gpu-kernels/index>` has the links, the working rules and the points still to settle.

```{toctree}
:hidden:

post-training/index
nano-vllm/index
gpu-kernels/index
gpu-compilers/index
unsloth/index
```
