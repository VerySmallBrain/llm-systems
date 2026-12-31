# Implementation with 2D Block Tiling and 1D Thread Tiling

Article: Lei Mao, [CUDA Matrix Multiplication Optimization](https://leimao.github.io/article/CUDA-Matrix-Multiplication-Optimization/).

Lei Mao's [`03_2d_block_tiling_1d_thread_tiling.cu`](https://github.com/leimao/CUDA-GEMM-Optimization/blob/747e49b418bca18557581969c78333443055fd43/src/03_2d_block_tiling_1d_thread_tiling.cu#L9-L123), rewritten in the notes with shorter names. It uses the loader from [`cuda_gemm_utils.cuh`](https://github.com/leimao/CUDA-GEMM-Optimization/blob/747e49b418bca18557581969c78333443055fd43/include/cuda_gemm_utils.cuh#L8-L97). Article section: [Implementation with 2D Block Tiling and 1D Thread Tiling](https://leimao.github.io/article/CUDA-Matrix-Multiplication-Optimization/#Implementation-with-2D-Block-Tiling-and-1D-Thread-Tiling).

The code on this page is from [CUDA-GEMM-Optimization](https://github.com/leimao/CUDA-GEMM-Optimization) at commit `747e49b`, copyright (c) 2023 Lei Mao, used under its [MIT licence](https://github.com/VerySmallBrain/llm-systems/blob/main/LICENSE-leimao).

```cuda
#include <cuda_fp16.h>

#include "cuda_gemm.hpp"
#include "cuda_gemm_utils.cuh"
#include "cuda_gemm_utils.hpp"

// GEMM kernel v03.
// Coalesced read and write from global memory.
template <typename T, size_t BN, size_t BM, size_t BK, size_t TM>
__global__ void gemm_v03(size_t M, size_t N, size_t K, T alpha, T const* A,
                         size_t lda, T const* B, size_t ldb, T beta, T* C,
                         size_t ldc)
{
    size_t const linear_thread_id{threadIdx.y * blockDim.x + threadIdx.x};

    __shared__ T A_shared_tile[BM][BK];
    __shared__ T B_shared_tile[BK][BN];

    size_t const num_k_tiles{(K + BK - 1) / BK};

    // Each thread computes a vertical TM × 1 tile of C.
    T C_reg[TM] = {static_cast<T>(0)};

    for (size_t k_tile_idx{0U}; k_tile_idx < num_k_tiles; ++k_tile_idx) {
        load_data_from_global_memory_to_shared_memory
        <T, BN, BM, BK, BN * BM / TM>
        (
            A, lda, B, ldb, A_shared_tile, B_shared_tile, k_tile_idx,
            linear_thread_id, M, N, K
        );
        __syncthreads();

#pragma unroll
        for (size_t k_i{0U}; k_i < BK; ++k_i) {
            // Cache one B value in a register and reuse it across TM outputs.
            T const b_reg{B_shared_tile[k_i][linear_thread_id % BN]};

#pragma unroll
            for (size_t TM_iter{0U}; TM_iter < TM; ++TM_iter) {
                size_t const A_shared_tile_row{linear_thread_id / BN * TM + TM_iter};
                T const a_reg{A_shared_tile[A_shared_tile_row][k_i]};
                C_reg[TM_iter] += a_reg * b_reg;
            }
        }
        __syncthreads();
    }

    // Write results to global memory.
#pragma unroll
    for (size_t TM_iter{0U}; TM_iter < TM; ++TM_iter) {
        size_t const C_row_idx{blockIdx.y * BM + linear_thread_id / BN * TM + TM_iter};
        size_t const C_col_idx{blockIdx.x * BN + linear_thread_id % BN};

        if (C_row_idx < M && C_col_idx < N) {
            C[C_row_idx * ldc + C_col_idx] =
                alpha * C_reg[TM_iter] +
                beta * C[C_row_idx * ldc + C_col_idx];
        }
    }
}

template <typename T>
void launch_gemm_kernel_v03(size_t M, size_t N, size_t K,
                            T const* alpha,
                            T const* A, size_t lda,
                            T const* B, size_t ldb,
                            T const* beta,
                            T* C, size_t ldc,
                            cudaStream_t stream)
{
    // Block-level GEMM tile:
    //
    // A: BM × BK
    // B: BK × BN
    // C: BM × BN
    constexpr unsigned int BN{64U};
    constexpr unsigned int BM{64U};
    constexpr unsigned int BK{8U};

    // Each thread computes a TM × 1 register tile of C.
    constexpr unsigned int TM{8U};
    constexpr unsigned int NUM_THREADS_PER_BLOCK{BN * BM / TM};

    static_assert(BM % TM == 0U);
    static_assert(NUM_THREADS_PER_BLOCK % BK == 0U);
    static_assert(NUM_THREADS_PER_BLOCK % BN == 0U);

    dim3 const cuda_block{NUM_THREADS_PER_BLOCK, 1U, 1U};

    dim3 const cuda_grid{
        (static_cast<unsigned int>(N) + BN - 1U) / BN,
        (static_cast<unsigned int>(M) + BM - 1U) / BM,
        1U};

    gemm_v03<T, BN, BM, BK, TM>
        <<<cuda_grid, cuda_block, 0U, stream>>>(
            M, N, K,
            *alpha,
            A, lda,
            B, ldb,
            *beta,
            C, ldc);

    CHECK_LAST_CUDA_ERROR();
}
```

:::{admonition} My question
:class: my-q

**Why can one thread compute eight outputs after loading only one A and one B element from global memory?**

Because GEMM uses **outer-product accumulation**. The thread's global-memory loads simply help cooperatively fill the shared-memory tiles. Once the block synchronizes, every thread reuses the entire shared-memory tile.

For each `k_i`, a thread loads one **B** value from shared memory, and eight different **A** values from shared memory, and updates its eight register accumulators: A\[row+0\]\[k\] × B\[k\]\[col\], A\[row+1\]\[k\] × B\[k\]\[col\],… , A\[row+7\]\[k\] × B\[k\]\[col\].

This is possible because each `k_i` contributes **one term of the dot product** (equivalently, a rank-1 outer-product update to the output tile). The same `B` value is therefore reused across eight partial sums before moving to the next `k_i`.

**The key insight:** register tiling increases **data reuse from shared memory and registers**, not **global-memory traffic**. One cooperative load of the input tiles is reused to compute many output elements.
:::

:::{admonition} My question
:class: my-q

**If register tiling reduces the number of threads by 8×, how are all the input tiles still loaded into shared memory?**

The number of inputs that must be loaded is much smaller than the number of outputs being computed. For each K tile, the block cooperatively loads a **64 × 8 A tile (512 elements)** and an **8 × 64 B tile (512 elements)** into shared memory. The kernel has 512 threads so each thread can load 1 element of A and 1 element of B from global memory into shared memory.

The block then uses those shared-memory tiles to compute 64 × 64 = 4096 output elements.

The key is that input values are reused across many outputs. Register tiling reduces the number of threads responsible for the outputs, but it does not require proportionally more global-memory traffic.
:::

:::{admonition} My question
:class: my-q

**What is a sensible design order when developing a register-tiled GEMM kernel?**

A natural design progression is:
1. **Choose the output tile size** (e.g., a `64 × 64` tile of `C`).
2. **Determine the corresponding input tile sizes**, which are fixed by matrix multiplication (e.g., `A: 64 × 8`, `B: 8 × 64`).
3. **Choose the number of threads** so they can cooperatively load the input tiles efficiently into shared memory.
4. **Choose the register tile size**, deciding how much of the output tile each thread computes (e.g., an `8 × 1` register tile per thread).

The register tile size is therefore chosen **after** the output tile, input tile, and thread mapping have been established. It is an optimization that improves reuse of the shared-memory tiles, rather than something that determines the tile geometry itself. The exact per-thread output tile (e.g., `8 × 1`) is a design choice chosen to balance register usage, occupancy, and computation efficiency.
:::

:::{admonition} My question
:class: my-q

**At first glance, 1D register tiling seems confusing because the code fixes one `b_reg` and updates several outputs. Is it actually performing a different computation from ordinary tiled matrix multiplication?**

No. It is performing exactly the same computation. Each output element is still computed as a row-column dot product: `C[row][col] += A[row][k]*B[k][col]`. The outer `k_tile_idx` loop advances through successive `BK`-wide tiles of the K dimension, while the inner `k_i` loop computes the scalar products for that tile.

Conceptually, the computation is identical to ordinary tiled GEMM without register tiling:
1. Load the next `BM × BK` and `BK × BN` shared tiles.
2. Compute the partial dot products for every owned output using the current K tile.
3. Advance to the next K tile.
4. Continue accumulating into the same output registers until the dot products are complete.

The only difference introduced by **1D register tiling** is that each thread owns **eight vertically adjacent output elements** instead of one. Consequently, each thread maintains **eight accumulators (`C_reg`),** the row index is adjusted using `TM_iter`,  and the same scalar multiplication is simply performed for **eight rows at a time**.

The mathematical algorithm is unchanged—the register tiling only changes **how the work is assigned to threads and how the row indices are generated**, not the dot-product computation itself.
:::
