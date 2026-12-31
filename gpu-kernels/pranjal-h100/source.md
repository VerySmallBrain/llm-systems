# Complete source

Pranjal Shankhdhar's [`matmul_11.cuh`](https://github.com/pranjalssh/fast.cu/blob/2dfe5e26aecfd9e5f27bf9d5837deea01acda24b/h100/matmul/matmul_11.cuh), complete and unchanged, at fast.cu commit `2dfe5e2`. Copyright (c) 2024 Pranjal Shankhdhar, used under the repository's [MIT licence](https://github.com/VerySmallBrain/llm-systems/blob/main/LICENSE-fast-cu). The file itself has no licence header, so the notice is given here.

It is the last kernel of the article, and the one the next four pages follow. It is included from [`matmul.cu`](https://github.com/pranjalssh/fast.cu/blob/2dfe5e26aecfd9e5f27bf9d5837deea01acda24b/h100/matmul.cu), which provides `bf16`, `CEIL_DIV`, `cudaCheck` and the CUDA headers.

It has to be compiled with `-DNDEBUG`, as the repository's Makefile does. With asserts on, line 575 stops the build, because it checks a variable `loc` that the file never declares.

```{literalinclude} matmul_11.cuh
:language: cpp
:linenos:
```
