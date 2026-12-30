# Complete source

Pranjal Shankhdhar's [`gemm9.cuh`](https://github.com/pranjalssh/fast.cu/blob/2dfe5e26aecfd9e5f27bf9d5837deea01acda24b/gb300/nvfp4/gemm9.cuh), complete and unchanged, at fast.cu commit `2dfe5e2`. Copyright (c) 2024 Pranjal Shankhdhar, used under the repository's [MIT licence](https://github.com/VerySmallBrain/llm-systems/blob/main/LICENSE-fast-cu). The file itself has no licence header, so the notice is given here.

It is rung `r9`, the last kernel of the article and the one the next four pages follow. Besides the kernel it holds the host code that probes the two halves of the L2 and builds the schedule. It is included from [`main.cu`](https://github.com/pranjalssh/fast.cu/blob/2dfe5e26aecfd9e5f27bf9d5837deea01acda24b/gb300/nvfp4/main.cu), which sets up the inputs, checks the result against cuBLASLt and times both.

```{literalinclude} gemm9.cuh
:language: cpp
:linenos:
```
