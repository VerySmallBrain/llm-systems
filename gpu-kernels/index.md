# GPU kernel programming

How the GPU runs a kernel, and how to write fast ones. The course follows ten articles by [Colfax Research](https://research.colfax-intl.com/blog/), one page per article, and matches each one to an example kernel written by NVIDIA.

:::{note}
Nine of the ten pages are up: {doc}`TMA <colfax/tma>`, {doc}`Hopper 1 <colfax/hopper-1>`, {doc}`Hopper 2 <colfax/hopper-2>`, {doc}`Hopper 3 <colfax/hopper-3>`, {doc}`Blackwell 1 <colfax/blackwell-1>`, {doc}`Blackwell 2 <colfax/blackwell-2>`, {doc}`Blackwell 4 <colfax/blackwell-4>`, {doc}`Cluster Launch Control <colfax/cluster-launch-control>` and {doc}`nvfp 1 <colfax/nvfp-1>`, each with the notes woven in. Blackwell 3 waits until it has notes. All seven walkthroughs are up as well.
:::

## The ten pages

| | Article | NVIDIA code to follow | Match |
|---|---|---|---|
| 1 | [TMA](https://research.colfax-intl.com/tutorial-hopper-tma/) | [`wgmma_tma_sm90.cu`](https://github.com/NVIDIA/cutlass/blob/c01754ffdfe8dfb16b5e26b73ffea8028f687a55/examples/cute/tutorial/hopper/wgmma_tma_sm90.cu#L149-L185) for loading, with short excerpts from [`tma_store.py`](https://github.com/NVIDIA/cutlass/blob/c01754ffdfe8dfb16b5e26b73ffea8028f687a55/examples/python/CuTeDSL/experimental/primitives/tma/tma_store.py) and [`tma_multicast.py`](https://github.com/NVIDIA/cutlass/blob/c01754ffdfe8dfb16b5e26b73ffea8028f687a55/examples/python/CuTeDSL/experimental/primitives/tma/tma_multicast.py) for storing and multicast. | Closest |
| 2 | [WGMMA](https://research.colfax-intl.com/cutlass-tutorial-wgmma-hopper/) | [`wgmma_sm90.cu`](https://github.com/NVIDIA/cutlass/blob/c01754ffdfe8dfb16b5e26b73ffea8028f687a55/examples/cute/tutorial/hopper/wgmma_sm90.cu) | Same |
| 3 | [Pipelining](https://research.colfax-intl.com/cutlass-tutorial-design-of-a-gemm-kernel/) | [`wgmma_tma_sm90.cu`](https://github.com/NVIDIA/cutlass/blob/c01754ffdfe8dfb16b5e26b73ffea8028f687a55/examples/cute/tutorial/hopper/wgmma_tma_sm90.cu#L206-L254) for the main loop, where the same threads load and compute. [`dense_gemm_persistent.py`](https://github.com/NVIDIA/cutlass/blob/c01754ffdfe8dfb16b5e26b73ffea8028f687a55/examples/python/CuTeDSL/cute/hopper/kernel/dense_gemm/dense_gemm_persistent.py) shows the second design, where separate threads do each job. | Closest |
| 4 | [Stream-K](https://research.colfax-intl.com/cutlass-tutorial-persistent-kernels-and-stream-k/) | [`blackwell_gemm_streamk.cu`](https://github.com/NVIDIA/cutlass/blob/c01754ffdfe8dfb16b5e26b73ffea8028f687a55/examples/74_blackwell_gemm_streamk/blackwell_gemm_streamk.cu) | Closest |
| 5 | [Blackwell 1: Tensor Memory](https://research.colfax-intl.com/cutlass-tutorial-writing-gemm-kernels-using-tensor-memory-for-nvidia-blackwell-gpus/) | [`01_mma_sm100.cu`](https://github.com/NVIDIA/cutlass/blob/c01754ffdfe8dfb16b5e26b73ffea8028f687a55/examples/cute/tutorial/blackwell/01_mma_sm100.cu) | Same |
| 6 | [Blackwell 2: clusters](https://research.colfax-intl.com/cutlass-tutorial-gemm-with-thread-block-clusters-on-nvidia-blackwell-gpus/) | [`03_mma_tma_multicast_sm100.cu`](https://github.com/NVIDIA/cutlass/blob/c01754ffdfe8dfb16b5e26b73ffea8028f687a55/examples/cute/tutorial/blackwell/03_mma_tma_multicast_sm100.cu). Then [`04_mma_tma_2sm_sm100.cu`](https://github.com/NVIDIA/cutlass/blob/c01754ffdfe8dfb16b5e26b73ffea8028f687a55/examples/cute/tutorial/blackwell/04_mma_tma_2sm_sm100.cu). The article uses both. | Same |
| 7 | [Blackwell 3: FP4 and FP6](https://research.colfax-intl.com/cutlass-tutorial-sub-byte-gemm-on-nvidia-blackwell-gpus/) | [`10_minimal_tensor_mma_fp8.py`](https://github.com/NVIDIA/cutlass/blob/c01754ffdfe8dfb16b5e26b73ffea8028f687a55/examples/python/CuTeDSL/experimental/primitives/tutorial/10_minimal_tensor_mma_fp8.py). It uses the same instruction, but with FP8 values. | Closest |
| 8 | [Blackwell 4: block scaling](https://research.colfax-intl.com/cutlass-tutorial-hardware-supported-block-scaling-with-nvidia-blackwell-gpus/) | [`dense_blockscaled_gemm_persistent.py`](https://github.com/NVIDIA/cutlass/blob/3476ddb7bd6ca4161a0169103ceaa20ce0eb891f/examples/python/CuTeDSL/blackwell/dense_blockscaled_gemm_persistent.py). An earlier version of the file, the one the notes were written from. | Same |
| 9 | [Cluster Launch Control](https://research.colfax-intl.com/dynamic-persistent-tile-scheduling-with-cluster-launch-control-clc-on-nvidia-blackwell-gpus/) | [`dense_gemm_persistent_dynamic.py`](https://github.com/NVIDIA/cutlass/blob/c01754ffdfe8dfb16b5e26b73ffea8028f687a55/examples/python/CuTeDSL/cute/blackwell/kernel/dense_gemm/dense_gemm_persistent_dynamic.py) | Same |
| 10 | [NVFP4 on RTX Pro](https://research.colfax-intl.com/cutlass-tutorial-nvfp4-blockscaled-gemm-on-nvidia-rtx-pro-blackwell-gpus-sm12x/) | [`dense_blockscaled_gemm_persistent_cooperative.py`](https://github.com/NVIDIA/cutlass/blob/c01754ffdfe8dfb16b5e26b73ffea8028f687a55/examples/python/CuTeDSL/cute/blackwell_geforce/kernel/blockscaled_gemm/dense_blockscaled_gemm_persistent_cooperative.py) | Closest |

**Same** means the code in the article or in the notes comes from that file. **Closest** means the article uses its own code, or a changed version, so NVIDIA's file shows the same idea in different lines. All the files are in [CUTLASS](https://github.com/NVIDIA/cutlass), NVIDIA's library of matrix multiplication kernels.

## Inside each page

Each page follows its article from top to bottom. At every point that needs explaining, it has three things:

1. a link to that part of the article
2. the matching lines of NVIDIA's code
3. the notes, beside the passage they clear up: questions in blue, wording in yellow, and points for further learning in grey, like this

:::{admonition} My question
:class: my-q

**Does TMA multicast increase the number of bytes a barrier waits for?**

No. A 16 KB tile sent to two CTAs lands in both, but each CTA has its own barrier in its own shared memory, and that barrier waits for its own 16 KB.
:::

## Working rules

- **The article stays on Colfax's site.** Each page links to it and quotes a few words at most.
- **NVIDIA's code is quoted under its BSD-3 licence**, with the copyright notice.
- **Questions stay as they were first written.** An answer gives the point, then the reason, then one example.
- **Every answer is checked** against a line of code or NVIDIA's documentation. Where the first answer was never clear, it is worked out again from the source.
- **One main file per page.** A second file is only used for something the main one doesn't show.

## The walkthroughs

Seven walkthroughs of matrix multiplication kernels, from plain CUDA to 4-bit numbers on Blackwell Ultra. They are not matched to the articles, but they are in reading order around them. The first three use ordinary CUDA cores, so they come before the articles. The other four use Tensor Cores and TMA, so they come after, with NVIDIA's own CuTe DSL kernel first.

| | Written up from | GPU | Numbers |
|---|---|---|---|
| 1 | [Lei Mao](https://leimao.github.io/article/CUDA-Matrix-Multiplication-Optimization/) | RTX 3090 | FP32 |
| 2 | [Simon Boehm](https://siboehm.com/articles/22/CUDA-MMM) | RTX A6000 | FP32 |
| 3 | [Amanzhol Salykov](https://salykova.github.io/sgemm-gpu) | RTX 3090 | FP32 |
| 4 | [NVIDIA CUTLASS](https://github.com/NVIDIA/cutlass/blob/3476ddb7bd6ca4161a0169103ceaa20ce0eb891f/examples/python/CuTeDSL/blackwell/dense_blockscaled_gemm_persistent.py) | B200 | NVFP4 |
| 5 | [Pranjal Shankhdhar](https://cudaforfun.substack.com/p/outperforming-cublas-on-h100-a-worklog) | H100 | BF16 |
| 6 | [gau-nernst](https://gau-nernst.github.io/tcgen05/) | B200 | BF16 |
| 7 | [Pranjal Shankhdhar](https://cudaforfun.substack.com/p/outperforming-cublas-on-nvfp4) | GB300 | NVFP4 |

Two sets of notes sit beside them:

- **Lei Mao's CUDA GEMM Optimization**, on the same kernels as walkthrough 1: a {doc}`preface on the variable names <cuda-gemm/names>`, then {doc}`the intermediate implementations <cuda-gemm/lead-up>`, with the six earlier kernels on one page, most advanced first, and the {doc}`final version <cuda-gemm/rung-5>`.
- **`dense_blockscaled_gemm_persistent.py`**, the full kernel behind Blackwell 4: its {doc}`complete source <block-scaled/source>`, then four pages: {doc}`sizes <block-scaled/sizes>`, {doc}`tensor trace <block-scaled/tensor_trace>`, {doc}`scheduler <block-scaled/scheduler>` and {doc}`pipelines <block-scaled/pipelines>`.

Walkthroughs 5 to 7 take apart only the last kernel of each article. The steps that lead up to it are in the article itself, linked in the table.

Walkthrough 6 can't quote its own code, because its repository has no licence. Its pages trace NVIDIA's {doc}`dense_gemm_persistent.py <gau-nernst/source>` instead, which has the same design. That file is the plain version of the block-scaled kernel in walkthrough 4.

Walkthrough 4 comes before the other three because it is written in NVIDIA's CuTe DSL: its pages show the library's framework, its layouts, TMA atoms, pipelines and tile scheduler, before the three kernels that do the same by hand. Each of the three also has a page that sets it beside NVIDIA's CuTe DSL version, stage by stage: {doc}`the H100 one <pranjal-h100/cute-dsl>`, {doc}`gau-nernst's B200 one <gau-nernst/cute-dsl>` and {doc}`the GB300 one <pranjal-nvfp4/cute-dsl>`. And each of them starts with the complete source of the NVIDIA file it is set beside: {doc}`the Hopper file <pranjal-h100/source>`, {doc}`the Blackwell one <gau-nernst/source>` and {doc}`the one for the GB300 <pranjal-nvfp4/source>`.

## Still to settle

Points to work out or get right as each page is written.

| Page | Point |
|---|---|
| TMA | What type each `auto` in the kernel is |
| WGMMA | What the permutation of the MMA atom does, and how to read the layout printed for `tCrA` |
| Blackwell 2 | Settled on the page: in `ArithTuple(0,128)`, the 128 is an offset along M, not K |
| Blackwell 3 | There are no notes yet, so this page starts from scratch |
| Blackwell 4 | The block32 layouts are not worked out yet |
| Blackwell 4 | Settled on the page: in the MXF8 diagram, the four columns hold the four groups of 32 rows, and the four bytes in each cell hold the K steps |
| Blackwell 4 | Settled on the page: this kernel's TMA warp starts the next tile's loads as soon as stages are free |

```{toctree}
:hidden:

Course plan <self>
```
```{toctree}
:hidden:
:caption: Lei Mao's CUDA GEMM Optimization

Variable name changes <cuda-gemm/names>
Intermediate implementations <cuda-gemm/lead-up>
Implementation with 2D Block Tiling and 2D Warp Tiling and 2D Thread Tiling and Vectorized Memory Access <cuda-gemm/rung-5>
```
```{toctree}
:hidden:
:caption: Simon Boehm

From naive to warptiling <boehm>
```
```{toctree}
:hidden:
:caption: Amanzhol Salykov

Matching cuBLAS in FP32 <salykov>
```
```{toctree}
:hidden:
:caption: Colfax articles

TMA <colfax/tma>
Hopper 1: WGMMA <colfax/hopper-1>
Hopper 2: pipelining <colfax/hopper-2>
Hopper 3: Stream-K <colfax/hopper-3>
Blackwell 1: Tensor Memory <colfax/blackwell-1>
Blackwell 2: clusters <colfax/blackwell-2>
Blackwell 4 <colfax/blackwell-4>
Cluster Launch Control <colfax/cluster-launch-control>
nvfp 1: NVFP4 on SM12x <colfax/nvfp-1>
```
```{toctree}
:hidden:
:caption: dense_blockscaled_gemm_persistent.py

Complete source <block-scaled/source>
Sizes and buffers <block-scaled/sizes>
Tensor trace <block-scaled/tensor_trace>
Scheduler <block-scaled/scheduler>
Pipelines <block-scaled/pipelines>
```
```{toctree}
:hidden:
:caption: Pranjal Shankhdhar: H100

Complete source <pranjal-h100/source>
From CUDA C++ to wgmma <pranjal-h100/wgmma-chain>
Sizes and buffers <pranjal-h100/sizes>
Tensor trace <pranjal-h100/tensor_trace>
Scheduler <pranjal-h100/scheduler>
Pipelines <pranjal-h100/pipelines>
Beside NVIDIA's CuTe DSL <pranjal-h100/cute-dsl>
```
```{toctree}
:hidden:
:caption: gau-nernst

Complete source <gau-nernst/source>
Sizes and buffers <gau-nernst/sizes>
Tensor trace <gau-nernst/tensor_trace>
Scheduler <gau-nernst/scheduler>
Pipelines <gau-nernst/pipelines>
Beside NVIDIA's CuTe DSL <gau-nernst/cute-dsl>
```
```{toctree}
:hidden:
:caption: Pranjal Shankhdhar: NVFP4

Complete source <pranjal-nvfp4/source>
Sizes and buffers <pranjal-nvfp4/sizes>
Tensor trace <pranjal-nvfp4/tensor_trace>
Scheduler <pranjal-nvfp4/scheduler>
Pipelines <pranjal-nvfp4/pipelines>
Beside NVIDIA's CuTe DSL <pranjal-nvfp4/cute-dsl>
```

The pages of walkthroughs 4 to 7 quote [CUTLASS](https://github.com/NVIDIA/cutlass), and each of their four Complete source pages reproduces one file of it in full, copyright (c) 2025 - 2026 NVIDIA CORPORATION & AFFILIATES, used under its [BSD-3-Clause licence](https://github.com/VerySmallBrain/llm-systems/blob/main/LICENSE-cutlass).
