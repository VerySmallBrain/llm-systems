# Complete source

NVIDIA's [`sm103_dense_blockscaled_gemm_persistent.py`](https://github.com/NVIDIA/cutlass/blob/3476ddb7bd6ca4161a0169103ceaa20ce0eb891f/examples/python/CuTeDSL/blackwell/sm103_dense_blockscaled_gemm_persistent.py) for the GB300, complete and unchanged, at CUTLASS commit `3476ddb`, with NVIDIA's copyright and BSD-3-Clause licence at the top.

This is NVIDIA's kernel in the CuTe DSL, not Pranjal's. {doc}`Beside NVIDIA's CuTe DSL <cute-dsl>` sets it next to Pranjal's `gemm9.cuh`, stage by stage. The four pages in between take apart `gemm9.cuh`, whose full source is [on GitHub](https://github.com/pranjalssh/fast.cu/blob/2dfe5e26aecfd9e5f27bf9d5837deea01acda24b/gb300/nvfp4/gemm9.cuh).

That side-by-side has a third column, NVIDIA's version for the B200. Its {doc}`complete source <../block-scaled/source>` is the first page of its own group.

```{literalinclude} sm103_dense_blockscaled_gemm_persistent.py
:language: python
```
