# Implementation with 2D Block Tiling and 2D Thread Tiling

Source: Lei Mao, [CUDA Matrix Multiplication Optimization](https://leimao.github.io/article/CUDA-Matrix-Multiplication-Optimization/). The code on this page is from [CUDA-GEMM-Optimization](https://github.com/leimao/CUDA-GEMM-Optimization) at commit `747e49b`, copyright (c) 2023 Lei Mao, used under its [MIT licence](https://github.com/VerySmallBrain/llm-systems/blob/main/LICENSE-leimao).

Lei Mao's [`04_2d_block_tiling_2d_thread_tiling.cu`](https://github.com/leimao/CUDA-GEMM-Optimization/blob/747e49b418bca18557581969c78333443055fd43/src/04_2d_block_tiling_2d_thread_tiling.cu#L9-L178), with the names from {doc}`Variable name changes <names>`. It uses the loader from [`cuda_gemm_utils.cuh`](https://github.com/leimao/CUDA-GEMM-Optimization/blob/747e49b418bca18557581969c78333443055fd43/include/cuda_gemm_utils.cuh#L8-L97). Article section: [Implementation with 2D Block Tiling and 2D Thread Tiling](https://leimao.github.io/article/CUDA-Matrix-Multiplication-Optimization/#Implementation-with-2D-Block-Tiling-and-2D-Thread-Tiling).

```cuda
#include <cuda_fp16.h>

#include "cuda_gemm.hpp"
#include "cuda_gemm_utils.cuh"
#include "cuda_gemm_utils.hpp"

// GEMM kernel v04.
// Coalesced reads and writes from global memory.
// Each thread computes a TM × TN register tile of C.
template <typename T, size_t BN, size_t BM, size_t BK, size_t TN, size_t TM>
__global__ void gemm_v04(size_t M, size_t N, size_t K, T alpha, T const* A,
                         size_t lda, T const* B, size_t ldb, T beta, T* C,
                         size_t ldc)
{
    size_t const cuda_block_linear_thread_idx{threadIdx.y * blockDim.x + threadIdx.x};
    __shared__ T BMBK_shared[BM][BK];
    __shared__ T BKBN_shared[BK][BN];
    T TMTN_acc[TM][TN] = {static_cast<T>(0)};
    T TM_reg_cache[TM] = {static_cast<T>(0)};
    T TN_reg_cache[TN] = {static_cast<T>(0)};

    size_t const NK{(K + BK - 1) / BK};
    for (size_t NK_iter{0U}; NK_iter < NK; ++NK_iter) {
        load_data_from_global_memory_to_shared_memory
        <T, BN, BM, BK, BN * BM / (TN * TM)>
        (
            A, lda, B, ldb, BMBK_shared, BKBN_shared, NK_iter,
            cuda_block_linear_thread_idx, M, N, K
        );
        __syncthreads();

#pragma unroll
        for (size_t BK_iter{0U}; BK_iter < BK; ++BK_iter) {
#pragma unroll
            for (size_t TM_iter{0U}; TM_iter < TM; ++TM_iter) {
                TM_reg_cache[TM_iter] =
                    BMBK_shared[cuda_block_linear_thread_idx / (BN / TN) * TM + TM_iter][BK_iter];
            }
#pragma unroll
            for (size_t TN_iter{0U}; TN_iter < TN; ++TN_iter) {
                TN_reg_cache[TN_iter] =
                    BKBN_shared[BK_iter][cuda_block_linear_thread_idx % (BN / TN) * TN + TN_iter];
            }

            // Update the thread's TM × TN register tile.
#pragma unroll
            for (size_t TM_iter{0U}; TM_iter < TM; ++TM_iter) {
#pragma unroll
                for (size_t TN_iter{0U}; TN_iter < TN; ++TN_iter) {
                    TMTN_acc[TM_iter][TN_iter] +=
                        TM_reg_cache[TM_iter] * TN_reg_cache[TN_iter];
                }
            }
        }
        __syncthreads();
    }

    // Write the thread's TM × TN output tile to global memory.
#pragma unroll
    for (size_t TM_iter{0U}; TM_iter < TM; ++TM_iter) {
#pragma unroll
        for (size_t TN_iter{0U}; TN_iter < TN; ++TN_iter) {
            size_t const MN_row_idx{
                blockIdx.y*BM + cuda_block_linear_thread_idx / (BN/TN) * TM + TM_iter};

            size_t const MN_col_idx{
                blockIdx.x*BN + cuda_block_linear_thread_idx % (BN/TN) * TN + TN_iter};

            if (MN_row_idx < M && MN_col_idx < N) {
                C[MN_row_idx * ldc + MN_col_idx] =
                    alpha * TMTN_acc[TM_iter][TN_iter] +
                    beta * C[MN_row_idx * ldc + MN_col_idx];
            }
        }
    }
}

template <typename T>
void launch_gemm_kernel_v04(size_t M, size_t N, size_t K,
                            T const* alpha,
                            T const* A,
                            size_t lda,
                            T const* B,
                            size_t ldb,
                            T const* beta,
                            T* C,
                            size_t ldc,
                            cudaStream_t stream)
{
    // Block tile:
    //
    // A: BM × BK
    // B: BK × BN
    // C: BM × BN
    constexpr unsigned int BN{128U};
    constexpr unsigned int BM{128U};
    constexpr unsigned int BK{16U};

    // Each thread computes a TM × TN tile of C.
    constexpr unsigned int TN{8U};
    constexpr unsigned int TM{8U};

    constexpr unsigned int NUM_THREADS_PER_BLOCK{
        BN * BM / (TN * TM)};

    static_assert(BN % TN == 0U);
    static_assert(BM % TM == 0U);
    static_assert(NUM_THREADS_PER_BLOCK % BK == 0U);
    static_assert(NUM_THREADS_PER_BLOCK % BN == 0U);
    static_assert(
        BN * BK % NUM_THREADS_PER_BLOCK == 0U);
    static_assert(
        BK * BM % NUM_THREADS_PER_BLOCK == 0U);

    dim3 const cuda_block{
        NUM_THREADS_PER_BLOCK,
        1U,
        1U};

    dim3 const cuda_grid{
        (static_cast<unsigned int>(N) + BN - 1U) / BN,
        (static_cast<unsigned int>(M) + BM - 1U) / BM,
        1U};

    gemm_v04<T, BN, BM, BK, TN, TM>
        <<<cuda_grid, cuda_block, 0U, stream>>>(
            M,
            N,
            K,
            *alpha,
            A,
            lda,
            B,
            ldb,
            *beta,
            C,
            ldc);

    CHECK_LAST_CUDA_ERROR();
}
```

:::{admonition} My question
:class: my-q

**As `BK_iter` and `NK_iter` advance, why does a thread continue computing the same `TM × TN` output tile instead of moving to a different part of the output matrix?**

The thread's output tile is fixed because its row and column coordinates depend only on `cuda_block_linear_thread_idx`, `TM_iter`, and `TN_iter`. These expressions do **not** depend on `BK_iter` or `NK_iter`. Instead, the K loops determine **which K coordinate is currently contributing** to the dot products. As `BK_iter` advances, the thread moves across the current `BK` columns of A and the corresponding `BK` rows of B, adding the next scalar products to the **same** `TM × TN` register tile. When `NK_iter` advances, the next `BK`-wide K tile is loaded into shared memory, and accumulation continues into the same output tile until the full dot products are complete.
:::

:::{admonition} My question
:class: my-q

**Why are there two K loops (`NK_iter` and `BK_iter`)? Why not simply have a single loop over `BK_iter` from `0` to `K-1`?**

Mathematically, a single loop over the K dimension would produce exactly the same dot products. However, this means that every iteration must fetch the required values of `A[row][k]` and `B[k][col]` directly from global memory. Since each value of A is reused across many output columns, and each value of B is reused across many output rows, the same global memory locations would be loaded repeatedly by different threads.

Instead, the K dimension is partitioned into `BK`-wide tiles. For each `NK_iter`, a `BM × BK` tile of A and a `BK × BN` tile of B are cooperatively loaded **once** from global memory into shared memory. The inner `BK_iter` loop then reuses those cached values to compute all partial dot products for the current K tile before loading the next one. This produces the same mathematical computation while dramatically reducing global memory traffic through shared-memory reuse.
:::

:::{admonition} My question
:class: my-q

**How can the indexing expressions for `BMBK_shared` and `BKBN_shared` be derived from the thread-to-output mapping?**

Each thread owns a `TM × TN` output tile, not a single output element. Therefore, the `cuda_block_linear_thread_idx` cannot correspond directly to an output element—it must correspond to a **thread tile**. Since there are `TM × TN` times more output elements than threads, each thread is responsible for a contiguous tile of output elements.

The thread tiles form a grid of `BM / TM` rows × `BN / TN` columns. Dividing by `BN / TN` removes the thread-tile column from the linear thread index, leaving the **thread-tile row** `cuda_block_linear_thread_idx / (BN / TN)`. Multiplying by `TM` converts this thread-tile row into the starting row within `BMBK_shared` (equivalently, the starting row of the thread's output tile), because each thread tile spans `TM` consecutive rows: `cuda_block_linear_thread_idx / (BN / TN) * TM`. Finally, `TM_iter` selects one of the `TM` rows within that thread tile: `BMBK_shared[cuda_block_linear_thread_idx / (BN / TN) * TM + TM_iter][BK_iter]`.

The same reasoning applies horizontally. Taking the remainder gives the thread-tile column: `cuda_block_linear_thread_idx % (BN / TN)`. Multiplying by `TN` converts it to the starting column within `BKBN_shared`, and `TN_iter` selects one of the `TN` columns: `BKBN_shared[BK_iter][cuda_block_linear_thread_idx % (BN / TN) * TN + TN_iter]`. Thus, both indexing expressions follow directly from the fact that `cuda_block_linear_thread_idx` indexes **thread tiles**, while each thread tile spans `TM × TN` output elements.
:::

:::{admonition} My question
:class: my-q

**Why does the kernel use `ldc` when writing the result instead of simply indexing with `N`?**

The output matrix `C` is stored as a one-dimensional array in memory, so the two-dimensional indices `(MN_row_idx, MN_col_idx)` must be converted into a linear memory address. The expression: `C[MN_row_idx * ldc + MN_col_idx]` computes the address of element `(MN_row_idx, MN_col_idx)`, where `ldc` is the **leading dimension** (the stride between the start of consecutive rows in memory).

Although `ldc` is often equal to `N`, it is not required to be. BLAS libraries allow matrices to have padding or to represent submatrices of larger arrays, in which case the physical row length in memory differs from the logical number of columns.

Therefore, `ldc` is used instead of `N` so the kernel correctly indexes the output matrix regardless of how it is laid out in memory. If `ldc == N`, then `C[MN_row_idx * ldc + MN_col_idx]` is equivalent to indexing `C[MN_row_idx][MN_col_idx]` in a row-major two-dimensional array.
:::

:::{admonition} My question
:class: my-q

**Advanced Q. Suppose two tiled GEMM kernels compute identical results. One updates each accumulator once per K tile, while the other updates each accumulator once per `BK_iter` within the K tile. Explain why both kernels still compute the same `BK`-length partial dot product. What aspect of the loop structure causes the difference in how the computation is exposed?**

Although the two kernels appear to perform different computations, they are mathematically identical. The difference lies only in **the granularity at which the reduction over the K dimension is exposed**.

In every tiled GEMM algorithm, one complete `BK` tile **ultimately** contributes the same `BK`-length partial dot product to each output element. Therefore, after a K tile has been completely processed, every implementation has accumulated exactly the same value into each output element or register accumulator.

The difference lies only in **how that partial dot product is exposed by the implementation**. A 2D register-tiled kernel exposes the computation at a finer granularity. Instead of treating the `BK` tile as a single reduction, it first iterates over the K tiles (`NK_iter`) and then iterates over each individual value within the tile (`BK_iter = 0 ... BK - 1`).

Consequently, at each `BK_iter`, every accumulator receives exactly one scalar contribution:

`TMTN_acc[TM_iter][TN_iter] += TM_reg_cache[TM_iter] * TN_reg_cache[TN_iter]`

After all `BK` iterations have completed, these `BK` scalar contributions together form the same `BK`-length partial dot product computed by the other GEMM implementations. Therefore, **all tiled GEMM kernels compute identical `BK`-length partial dot products**. The difference is that 2D register tiling makes the individual scalar contributions explicit because it is structured as a sequence of `TM × TN` outer-product updates, one for each `BK_iter` within the current K tile.
:::

## Kernel Invariants

:::{admonition} My question
:class: my-q

**Does a thread always compute the same output tile across every `NK_iter`?**

Yes. The thread's output tile is determined solely by `cuda_block_linear_thread_idx`, `TM_iter`, and `TN_iter`. Advancing `NK_iter` changes only the K range being reduced, so every iteration contributes additional dot-product terms to the same output tile.
:::

:::{admonition} My question
:class: my-q

**Can an output element receive contributions from more than one thread?**

No. Each output element belongs to exactly one thread. That thread accumulates every contribution across all `NK_iter` and `BK_iter` iterations before writing the final result to global memory.
:::

:::{admonition} My question
:class: my-q

**Why can each thread accumulate its output entirely in registers without using atomics?**

Because every output element is owned exclusively by a single thread. All contributions across every `NK_iter` and `BK_iter` iteration are accumulated by that thread alone. Since no other thread updates the same output element, the running sum can remain entirely in registers until the final value is written once to global memory.
:::
