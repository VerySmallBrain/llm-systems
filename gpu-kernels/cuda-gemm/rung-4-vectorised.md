# 4\* 2D block tiling 2D thread tiling vectorised

Article: Lei Mao, [CUDA Matrix Multiplication Optimization](https://leimao.github.io/article/CUDA-Matrix-Multiplication-Optimization/).

Lei Mao's [`04_2d_block_tiling_2d_thread_tiling_vectorized_memory_access.cu`](https://github.com/leimao/CUDA-GEMM-Optimization/blob/747e49b418bca18557581969c78333443055fd43/src/04_2d_block_tiling_2d_thread_tiling_vectorized_memory_access.cu#L9-L210), with the names from {doc}`Variable name changes <names>`. Like Lei Mao's version, it still fills shared memory with the scalar loader from [`cuda_gemm_utils.cuh`](https://github.com/leimao/CUDA-GEMM-Optimization/blob/747e49b418bca18557581969c78333443055fd43/include/cuda_gemm_utils.cuh#L8-L97). Lei Mao's article has no section of its own for this version.

The code on this page is from [CUDA-GEMM-Optimization](https://github.com/leimao/CUDA-GEMM-Optimization) at commit `747e49b`, copyright (c) 2023 Lei Mao, used under its [MIT licence](https://github.com/VerySmallBrain/llm-systems/blob/main/LICENSE-leimao).

```cuda
#include <cuda_fp16.h>

#include "cuda_gemm.hpp"
#include "cuda_gemm_utils.cuh"
#include "cuda_gemm_utils.hpp"

// GEMM kernel v04.
// Coalesced read and write from global memory.
template <typename T, size_t BM, size_t BN, size_t BK, size_t TM, size_t TN>
__global__ void gemm_v04_vectorized(size_t M, size_t N, size_t K, T alpha,
                                    T const* A, size_t lda, T const* B,
                                    size_t ldb, T beta, T* C, size_t ldc)
{
    size_t const cuda_block_linear_thread_idx{
        threadIdx.y * blockDim.x + threadIdx.x};

    size_t const cuda_block_row_elem_idx{
        cuda_block_linear_thread_idx / (BN / TN) * TM};

    size_t const cuda_block_col_elem_idx{
        cuda_block_linear_thread_idx % (BN / TN) * TN};

    __shared__ T BMBK_shared_tile[BM][BK];
    __shared__ T BKBN_shared_tile[BK][BN];

    size_t const NK{(K + BK - 1) / BK};

    T TMTN_acc[TM][TN] = {static_cast<T>(0)};
    T TM_reg_cache[TM] = {static_cast<T>(0)};
    T TN_reg_cache[TN] = {static_cast<T>(0)};

    static_assert(sizeof(int4) % sizeof(T) == 0U);
    constexpr size_t NE_PER_VEC{sizeof(int4) / sizeof(T)};

    static_assert(BK % NE_PER_VEC == 0U);
    static_assert(BN % NE_PER_VEC == 0U);
    static_assert(TN % NE_PER_VEC == 0U);

    constexpr size_t NV_PER_TN{TN / NE_PER_VEC};

    for (size_t NK_iter{0U}; NK_iter < NK; ++NK_iter)
    {
        load_data_from_global_memory_to_shared_memory<
            T, BN, BM, BK, BM * BN / (TM * TN)>(
            A, lda, B, ldb,
            BMBK_shared_tile, BKBN_shared_tile,
            NK_iter, cuda_block_linear_thread_idx, M, N, K);

        __syncthreads();

#pragma unroll
        for (size_t BK_iter{0U}; BK_iter < BK; ++BK_iter)
        {
#pragma unroll
            for (size_t TM_iter{0U}; TM_iter < TM; ++TM_iter)
            {
                TM_reg_cache[TM_iter] =
                    BMBK_shared_tile[
                        cuda_block_row_elem_idx + TM_iter]
                                      [BK_iter];
            }

#pragma unroll
            for (size_t TN_vec_iter{0U};
                 TN_vec_iter < NV_PER_TN;
                 ++TN_vec_iter)
            {
                *reinterpret_cast<int4*>(
                    &TN_reg_cache[TN_vec_iter * NE_PER_VEC]) =
                    *reinterpret_cast<int4 const*>(
                        &BKBN_shared_tile[
                            BK_iter]
                            [cuda_block_col_elem_idx +
                             TN_vec_iter * NE_PER_VEC]);
            }

#pragma unroll
            for (size_t TM_iter{0U}; TM_iter < TM; ++TM_iter)
            {
#pragma unroll
                for (size_t TN_iter{0U}; TN_iter < TN; ++TN_iter)
                {
                    TMTN_acc[TM_iter][TN_iter] +=
                        TM_reg_cache[TM_iter] *
                        TN_reg_cache[TN_iter];
                }
            }
        }

        __syncthreads();
    }

    // Vectorized write from each thread's TM x TN accumulator tile to C.
    for (size_t TM_iter{0U}; TM_iter < TM; ++TM_iter)
    {
        for (size_t TN_vec_iter{0U};
             TN_vec_iter < NV_PER_TN;
             ++TN_vec_iter)
        {
            size_t const MN_row_elem_idx{
                blockIdx.y * BM +
                cuda_block_row_elem_idx +
                TM_iter};

            size_t const MN_col_elem_idx{
                blockIdx.x * BN +
                cuda_block_col_elem_idx +
                TN_vec_iter * NE_PER_VEC};

            int4 MN_vec_cache{
                *reinterpret_cast<int4 const*>(
                    &C[MN_row_elem_idx * ldc +
                       MN_col_elem_idx])};

            int4 const TMTN_acc_vec_cache{
                *reinterpret_cast<int4 const*>(
                    &TMTN_acc[
                        TM_iter]
                        [TN_vec_iter * NE_PER_VEC])};

            for (size_t i{0U}; i < NE_PER_VEC; ++i)
            {
                reinterpret_cast<T*>(&MN_vec_cache)[i] =
                    alpha *
                        reinterpret_cast<T const*>(
                            &TMTN_acc_vec_cache)[i] +
                    beta *
                        reinterpret_cast<T const*>(
                            &MN_vec_cache)[i];
            }

            if (MN_row_elem_idx < M &&
                MN_col_elem_idx < N)
            {
                *reinterpret_cast<int4*>(
                    &C[MN_row_elem_idx * ldc +
                       MN_col_elem_idx]) =
                    MN_vec_cache;
            }
        }
    }
}

template <typename T>
void launch_gemm_kernel_v04_vectorized(size_t M, size_t N, size_t K, T const* alpha, T const* A, size_t lda, T const* B, size_t ldb, T const* beta, T* C, size_t ldc, cudaStream_t stream)
{
    constexpr unsigned int BM{128U}, BN{128U}, BK{16U};
    constexpr unsigned int TM{8U}, TN{8U};

    constexpr unsigned int NUM_THREADS_PER_BLOCK{
        BM * BN / (TM * TN)};

    static_assert(BM % TM == 0U);
    static_assert(BN % TN == 0U);
    static_assert(NUM_THREADS_PER_BLOCK % BK == 0U);
    static_assert(NUM_THREADS_PER_BLOCK % BN == 0U);
    static_assert(BN * BK % NUM_THREADS_PER_BLOCK == 0U);
    static_assert(BK * BM % NUM_THREADS_PER_BLOCK == 0U);

    dim3 const block_dim{NUM_THREADS_PER_BLOCK, 1U, 1U};

    dim3 const grid_dim{
        (static_cast<unsigned int>(N) + BN - 1U) / BN,
        (static_cast<unsigned int>(M) + BM - 1U) / BM,
        1U};

    gemm_v04_vectorized<T, BM, BN, BK, TM, TN>
        <<<grid_dim, block_dim, 0U, stream>>>(
            M, N, K, *alpha, A, lda, B, ldb, *beta, C, ldc);

    CHECK_LAST_CUDA_ERROR();
}

// Explicit instantiation.
template void launch_gemm_kernel_v04_vectorized<float>(
    size_t M, size_t N, size_t K, float const* alpha, float const* A,
    size_t lda, float const* B, size_t ldb, float const* beta, float* C,
    size_t ldc, cudaStream_t stream);

template void launch_gemm_kernel_v04_vectorized<double>(
    size_t M, size_t N, size_t K, double const* alpha, double const* A,
    size_t lda, double const* B, size_t ldb, double const* beta, double* C,
    size_t ldc, cudaStream_t stream);

template void launch_gemm_kernel_v04_vectorized<__half>(
    size_t M, size_t N, size_t K, __half const* alpha, __half const* A,
    size_t lda, __half const* B, size_t ldb, __half const* beta, __half* C,
    size_t ldc, cudaStream_t stream);
```

:::{admonition} My question
:class: my-q

**If each accumulator is updated by partial dot products that reduce the K dimension, why must `BK` be divisible by `NE_PER_VEC`?**

The divisibility requirement is **not** caused by the dot-product reduction itself. Instead, it is required by the **vectorized loads** that bring the `BM × BK` tile of `A` from global memory into shared memory. This kernel still fills shared memory with the scalar loader, so here no load depends on it yet; the vectorized loader from rung 4\*\* on carries the same check.

Each vectorized load transfers `NE_PER_VEC = sizeof(int4) / sizeof(T)` consecutive elements. Since the contiguous dimension of the `A` tile is `BK`, each `BK`-element row is partitioned into vectors containing `NE_PER_VEC` elements.

Therefore, `static_assert(BK % NE_PER_VEC == 0U);` guarantees that every row can be divided into complete vectors. Without this requirement, the final vector load would contain fewer than `NE_PER_VEC` elements and would require a separate scalar or masked load.

For example, when `T` is `float`, `NE_PER_VEC = 4`. If `BK = 16`, each row is loaded using `16 / 4 = 4` vector loads. However, if `BK = 14`, the row would be partitioned as `14 = 4 + 4 + 4 + 2`, leaving two elements that cannot be loaded by the existing vectorized loader.

Once the tile has been loaded into shared memory, the reduction proceeds exactly as before. Each iteration of `BK_iter` processes one scalar value from the reduction dimension and updates every accumulator: `TMTN_acc[TM_iter][TN_iter] += TM_reg_cache[TM_iter] * TN_reg_cache[TN_iter]`.

After all `BK_iter` iterations have completed, each accumulator has received one `BK`-length partial dot product.

Therefore, `BK % NE_PER_VEC == 0` is purely a requirement of the **vectorized loading** stage. It is **not** a requirement of the reduction stage, which still processes the `K` dimension one scalar at a time.
:::
