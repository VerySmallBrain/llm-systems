# Implementation with 2D Block Tiling and 2D Warp Tiling and 2D Thread Tiling and Vectorized Memory Access

Article: Lei Mao, [CUDA Matrix Multiplication Optimization](https://leimao.github.io/article/CUDA-Matrix-Multiplication-Optimization/).

Lei Mao's [`06_2d_block_tiling_2d_warp_tiling_2d_thread_tiling_matrix_transpose_vectorized_memory_access.cu`](https://github.com/leimao/CUDA-GEMM-Optimization/blob/747e49b418bca18557581969c78333443055fd43/src/06_2d_block_tiling_2d_warp_tiling_2d_thread_tiling_matrix_transpose_vectorized_memory_access.cu#L7-L297), with the names from {doc}`Variable name changes <names>`, and with its three helper functions written into the kernel. It uses the loader from {doc}`rung 4** <rung-4-transposed>`. Article section: [Implementation with 2D Block Tiling and 2D Warp Tiling and 2D Thread Tiling and Vectorized Memory Access](https://leimao.github.io/article/CUDA-Matrix-Multiplication-Optimization/#Implementation-with-2D-Block-Tiling-and-2D-Warp-Tiling-and-2D-Thread-Tiling-and-Vectorized-Memory-Access).

The code on this page is from [CUDA-GEMM-Optimization](https://github.com/leimao/CUDA-GEMM-Optimization) at commit `747e49b`, copyright (c) 2023 Lei Mao, used under its [MIT licence](https://github.com/VerySmallBrain/llm-systems/blob/main/LICENSE-leimao).

```cuda
// GEMM kernel v06.
// Each thread computes NLM_PER_WM × NLN_PER_WN TM × TN output tiles.
template <typename T, size_t BN, size_t BM, size_t BK, size_t WN, size_t WM,
          size_t TN, size_t TM, size_t NT_PER_WN, size_t NT_PER_WM>
__global__ void gemm_v06_vectorized(
    size_t M, size_t N, size_t K, T alpha, T const* A, size_t lda,
    T const* B, size_t ldb, T beta, T* C, size_t ldc)
{
    static_assert(NT_PER_WN * NT_PER_WM == 32U);
    static_assert(BN % WN == 0U);
    static_assert(BM % WM == 0U);

    constexpr size_t NW_PER_BN{BN / WN};
    constexpr size_t NW_PER_BM{BM / WM};

    constexpr size_t LN{NT_PER_WN * TN};
    constexpr size_t LM{NT_PER_WM * TM};

    static_assert(WN % LN == 0U);
    static_assert(WM % LM == 0U);

    constexpr size_t NLN_PER_WN{WN / LN};
    constexpr size_t NLM_PER_WM{WM / LM};

    __shared__ T BKBM_shared[BK][BM];
    __shared__ T BKBN_shared[BK][BN];

    T TM_reg_cache[NLM_PER_WM][TM] = {static_cast<T>(0)};
    T TN_reg_cache[NLN_PER_WN][TN] = {static_cast<T>(0)};

    size_t const cuda_block_linear_thread_idx{
        threadIdx.y * blockDim.x + threadIdx.x};
    size_t const cuda_block_linear_warp_idx{
        cuda_block_linear_thread_idx / 32U};

    size_t const cuda_block_row_warp_idx{
        cuda_block_linear_warp_idx / NW_PER_BN};
    size_t const cuda_block_col_warp_idx{
        cuda_block_linear_warp_idx % NW_PER_BN};

    size_t const warp_linear_thread_idx{
        cuda_block_linear_thread_idx % 32U};
    size_t const layer_row_thread_idx{
        warp_linear_thread_idx / NT_PER_WN};
    size_t const layer_col_thread_idx{
        warp_linear_thread_idx % NT_PER_WN};

    size_t const NK{(K + BK - 1U) / BK};

    T TMTN_acc[NLM_PER_WM][NLN_PER_WN][TM][TN] = {
        static_cast<T>(0)};

    constexpr size_t NE_PER_VEC{sizeof(int4) / sizeof(T)};

    static_assert(sizeof(int4) % sizeof(T) == 0U);
    static_assert(BK % NE_PER_VEC == 0U);
    static_assert(BN % NE_PER_VEC == 0U);
    static_assert(BM % NE_PER_VEC == 0U);
    static_assert(TN % NE_PER_VEC == 0U);
    static_assert(TM % NE_PER_VEC == 0U);

    constexpr size_t NV_PER_TN{TN / NE_PER_VEC};
    constexpr size_t NV_PER_TM{TM / NE_PER_VEC};

    for (size_t NK_iter{0U}; NK_iter < NK; ++NK_iter) {
        load_data_to_shared_memory_transposed_vectorized<T, BN, BM, BK>(
            A, lda, B, ldb, BKBM_shared, BKBN_shared, NK_iter,
            cuda_block_linear_thread_idx, M, N, K);

        __syncthreads();

#pragma unroll
        for (size_t BK_iter{0U}; BK_iter < BK; ++BK_iter) {
#pragma unroll
            for (size_t NLM_iter{0U}; NLM_iter < NLM_PER_WM; ++NLM_iter) {
                size_t const cuda_block_row_idx{
                    cuda_block_row_warp_idx * WM + NLM_iter * LM +
                    layer_row_thread_idx * TM};

#pragma unroll
                for (size_t TM_vec_iter{0U}; TM_vec_iter < NV_PER_TM;
                     ++TM_vec_iter) {
                    *reinterpret_cast<int4*>(
                        &TM_reg_cache[NLM_iter]
                                     [TM_vec_iter * NE_PER_VEC]) =
                        *reinterpret_cast<int4 const*>(
                            &BKBM_shared[BK_iter]
                                         [cuda_block_row_idx +
                                          TM_vec_iter * NE_PER_VEC]);
                }
            }

#pragma unroll
            for (size_t NLN_iter{0U}; NLN_iter < NLN_PER_WN; ++NLN_iter) {
                size_t const cuda_block_col_idx{
                    cuda_block_col_warp_idx * WN + NLN_iter * LN +
                    layer_col_thread_idx * TN};

#pragma unroll
                for (size_t TN_vec_iter{0U}; TN_vec_iter < NV_PER_TN;
                     ++TN_vec_iter) {
                    *reinterpret_cast<int4*>(
                        &TN_reg_cache[NLN_iter]
                                     [TN_vec_iter * NE_PER_VEC]) =
                        *reinterpret_cast<int4 const*>(
                            &BKBN_shared[BK_iter]
                                         [cuda_block_col_idx +
                                          TN_vec_iter * NE_PER_VEC]);
                }
            }

#pragma unroll
            for (size_t NLM_iter{0U}; NLM_iter < NLM_PER_WM; ++NLM_iter) {
#pragma unroll
                for (size_t NLN_iter{0U}; NLN_iter < NLN_PER_WN;
                     ++NLN_iter) {
#pragma unroll
                    for (size_t TM_iter{0U}; TM_iter < TM; ++TM_iter) {
#pragma unroll
                        for (size_t TN_iter{0U}; TN_iter < TN; ++TN_iter) {
                            TMTN_acc[NLM_iter][NLN_iter][TM_iter][TN_iter] +=
                                TM_reg_cache[NLM_iter][TM_iter] *
                                TN_reg_cache[NLN_iter][TN_iter];
                        }
                    }
                }
            }
        }

        __syncthreads();
    }

#pragma unroll
    for (size_t NLM_iter{0U}; NLM_iter < NLM_PER_WM; ++NLM_iter) {
#pragma unroll
        for (size_t NLN_iter{0U}; NLN_iter < NLN_PER_WN; ++NLN_iter) {
#pragma unroll
            for (size_t TM_iter{0U}; TM_iter < TM; ++TM_iter) {
                size_t const MN_row_idx{
                    blockIdx.y * BM + cuda_block_row_warp_idx * WM +
                    NLM_iter * LM + layer_row_thread_idx * TM + TM_iter};

#pragma unroll
                for (size_t TN_vec_iter{0U}; TN_vec_iter < NV_PER_TN;
                     ++TN_vec_iter) {
                    size_t const MN_col_idx{
                        blockIdx.x * BN + cuda_block_col_warp_idx * WN +
                        NLN_iter * LN + layer_col_thread_idx * TN +
                        TN_vec_iter * NE_PER_VEC};

                    if (MN_row_idx < M && MN_col_idx < N) {
                        int4 MN_vec_cache{
                            *reinterpret_cast<int4 const*>(
                                &C[MN_row_idx * ldc + MN_col_idx])};

                        int4 const TMTN_vec_cache{
                            *reinterpret_cast<int4 const*>(
                                &TMTN_acc[NLM_iter][NLN_iter][TM_iter]
                                         [TN_vec_iter * NE_PER_VEC])};

#pragma unroll
                        for (size_t NE_PER_VEC_iter{0U};
                             NE_PER_VEC_iter < NE_PER_VEC;
                             ++NE_PER_VEC_iter) {
                            reinterpret_cast<T*>(
                                &MN_vec_cache)[NE_PER_VEC_iter] =
                                alpha *
                                    reinterpret_cast<T const*>(
                                        &TMTN_vec_cache)[NE_PER_VEC_iter] +
                                beta *
                                    reinterpret_cast<T const*>(
                                        &MN_vec_cache)[NE_PER_VEC_iter];
                        }

                        *reinterpret_cast<int4*>(
                            &C[MN_row_idx * ldc + MN_col_idx]) =
                            MN_vec_cache;
                    }
                }
            }
        }
    }
}
```

```{image} index-chain.svg
:alt: The whole chain of indices, from the matrix C to the outputs one thread writes. The block tile, the warp, the layer, the thread and the register tile each add one jump to the row and one to the column. In the example they add up to row 202, column 228. The layers are drawn flat by outputs and stacked by threads.
:target: ../../_images/index-chain.svg
```

:::{admonition} My question
:class: my-q

**If CUDA launches threads rather than warps, why does the warp-tiled GEMM kernel still use `cuda_block_linear_thread_idx`?**

CUDA always launches individual threads, so every thread begins with its **linear index within the block**. The kernel then derives the thread's warp index by dividing `cuda_block_linear_thread_idx` by 32 and its position within that warp using the remainder. Thus, warp information is **not supplied separately by CUDA**; it is computed from the block thread index before mapping each thread to its `TM × TN` output tile.
:::

:::{admonition} My question
:class: my-q

**How does thread-tile repetition change the computation performed during each `BK_iter`?**

In the original kernel, each `BK_iter` loads **one** `TM` register cache and **one** `TN` register cache, producing a single `TM × TN` outer product. When thread-tile repetition is introduced, each `BK_iter` instead loads `NUM_THREAD_TILES_PER_WARP_Y` `TM` register caches and `NUM_THREAD_TILES_PER_WARP_X` `TN` register caches. The kernel then computes **every combination** of these register caches, producing `NUM_THREAD_TILES_PER_WARP_Y × NUM_THREAD_TILES_PER_WARP_X` independent `TM × TN` outer products during that same `BK_iter`. The number of `BK_iter` iterations is unchanged; only the amount of work performed within each iteration increases.
:::

:::{admonition} My question
:class: my-q

**Why must both `TM` and `TN` be divisible by `NE_PER_VEC`?**

`TM` and `TN` must both be divisible by `NE_PER_VEC` because they are loaded into the thread's register caches using vectorized memory operations. Additionally, `TN` must be divisible by `NE_PER_VEC` because the thread later reads the `TMTN_acc` accumulators in vector-sized chunks when writing the results back to global memory. Thus, `TM` supports vectorized register-cache loads, while `TN` supports both vectorized register-cache loads and vectorized global-memory writes.
:::

:::{admonition} My question
:class: my-q

**Why is the row index computed as `cuda_block_row_warp_idx * WM + NLM_iter * LM + layer_row_thread_idx * TM` instead of simply `cuda_block_row_warp_idx * WM + layer_row_thread_idx * TM`?**

A warp always contains the same 32 physical threads, but those threads do not necessarily cover the entire warp tile in one pass. If the warp tile is taller than the height covered by the warp's thread rows, the warp tile is divided into multiple **layers**. The loop variable `NLM_iter` selects which layer is currently being processed, and `NLM_iter * LM` moves to the starting row of that layer.

The variable `layer_row_thread_idx` should not be interpreted as the thread's row within the entire warp tile. Instead, it is the thread's row **within the current layer**. This index is obtained by mapping the warp's 32 linear lanes to the logical thread layout of a single layer, so it always begins counting from the layer's starting offset rather than from the top of the warp tile.

Therefore, the row index is formed in three stages: `cuda_block_row_warp_idx * WM` selects the warp tile, `NLM_iter * LM` selects the layer within that warp tile, and `layer_row_thread_idx * TM` selects the thread's `TM` output tile within the current layer. Thinking of `layer_row_thread_idx` as a **layer-relative** index, rather than a **warp-relative** index, makes the indexing much easier to understand.
:::

:::{admonition} My question
:class: my-q

**When a warp tile contains multiple layers, what is the geometric layout of the `TM × TN` output elements updated by one thread during each `BK_iter`?**

The warp's 32 threads are first mapped into an `NT_PER_WM × NT_PER_WN` logical thread layout within a single layer. The thread's `layer_row_thread_idx` and `layer_col_thread_idx` determine the starting position of its `TM × TN` output tile relative to that layer. Every additional M-layer begins `LM` rows lower, while every additional N-layer begins `LN` columns to the right. Therefore, if `NLM_PER_WM > 1` or `NLN_PER_WN > 1`, the thread owns multiple `TM × TN` output tiles whose **top-left coordinates** are separated by `LM` rows and `LN` columns. These distances describe the spacing between the starting coordinates of the thread tiles, **not** the minimum distance between the tiles themselves.

During each `BK_iter`, the thread computes one outer-product contribution for **every element** in all of its owned `TM × TN` output tiles. The output geometry never changes during the K loop: the starting coordinates of the thread's accumulator tiles remain fixed throughout the kernel, and only the A and B values used to update those accumulators change. Consequently, the accumulator array `TMTN_acc[NLM_iter][NLN_iter][TM_iter][TN_iter]` has a one-to-one geometric correspondence with the thread's owned output elements. The nested loops simply iterate over every output element permanently owned by the thread, while the K loop supplies successive scalar contributions to those fixed accumulator locations.
:::
