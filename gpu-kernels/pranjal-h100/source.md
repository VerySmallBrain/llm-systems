# Complete source

NVIDIA's [`dense_gemm_persistent.py`](https://github.com/NVIDIA/cutlass/blob/c01754ffdfe8dfb16b5e26b73ffea8028f687a55/examples/python/CuTeDSL/cute/hopper/kernel/dense_gemm/dense_gemm_persistent.py) for Hopper, complete and unchanged, at CUTLASS commit `c01754f`, with NVIDIA's copyright and BSD-3-Clause licence at the top.

This is NVIDIA's kernel in the CuTe DSL, not Pranjal's. {doc}`Beside NVIDIA's CuTe DSL <cute-dsl>` sets it next to Pranjal's `matmul_11.cuh`, stage by stage. The four pages in between take apart `matmul_11.cuh`, whose full source is [on GitHub](https://github.com/pranjalssh/fast.cu/blob/2dfe5e26aecfd9e5f27bf9d5837deea01acda24b/h100/matmul/matmul_11.cuh).

NVIDIA's Blackwell file on {doc}`gau-nernst's Complete source page <../gau-nernst/source>` has the same name. It is a different kernel: this one multiplies with `wgmma` and keeps its accumulators in registers, that one multiplies with `tcgen05` and keeps them in tensor memory.

```{literalinclude} dense_gemm_persistent.py
:language: python
```
