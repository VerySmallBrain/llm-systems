# Implementation with 2D Block Tiling and 2D Warp Tiling and 2D Thread Tiling and Vectorized Memory Access

Source: Lei Mao, [CUDA Matrix Multiplication Optimization](https://leimao.github.io/article/CUDA-Matrix-Multiplication-Optimization/). The code on this page is from [CUDA-GEMM-Optimization](https://github.com/leimao/CUDA-GEMM-Optimization) at commit [`747e49b`](https://github.com/leimao/CUDA-GEMM-Optimization/blob/747e49b418bca18557581969c78333443055fd43/src/06_2d_block_tiling_2d_warp_tiling_2d_thread_tiling_matrix_transpose_vectorized_memory_access.cu#L7-L297), copyright (c) 2023 Lei Mao, used under its [MIT licence](https://github.com/VerySmallBrain/llm-systems/blob/main/LICENSE-leimao).

<details class="toggle">
<summary>Loader: <code>load_data_to_shared_memory_transposed_vectorized</code></summary>

```cuda
template <typename T, size_t BN, size_t BM, size_t BK,
          size_t BLOCK_TILE_SKEW_SIZE_X = 0U,
          size_t BLOCK_TILE_SKEW_SIZE_Y = 0U, typename VECTOR_TYPE = int4>
__device__ void load_data_to_shared_memory_transposed_vectorized(
    T const* A, size_t lda, T const* B, size_t ldb,
    T BKBM_shared[BK][BM + BLOCK_TILE_SKEW_SIZE_Y],
    T BKBN_shared[BK][BN + BLOCK_TILE_SKEW_SIZE_X],
    size_t NK_iter, size_t cuda_block_linear_thread_idx,
    size_t M, size_t N, size_t K)
{
    size_t const cuda_block_size{static_cast<size_t>(blockDim.x) *
        static_cast<size_t>(blockDim.y) * static_cast<size_t>(blockDim.z)};
    constexpr size_t NE_PER_VEC{sizeof(VECTOR_TYPE) / sizeof(T)};
    static_assert(sizeof(VECTOR_TYPE) % sizeof(T) == 0U);
    static_assert(BK % NE_PER_VEC == 0U); static_assert(BN % NE_PER_VEC == 0U);
    constexpr size_t NV_PER_BK{BK / NE_PER_VEC};
    constexpr size_t NV_PER_BN{BN / NE_PER_VEC};

    // The skew size could affect data alignment in shared memory when
    // vectorized loads are used.
    static_assert(BM * sizeof(T) % sizeof(VECTOR_TYPE) == 0U);
    static_assert(BN * sizeof(T) % sizeof(VECTOR_TYPE) == 0U);
    static_assert(
        (BM + BLOCK_TILE_SKEW_SIZE_Y) * sizeof(T) % sizeof(VECTOR_TYPE) == 0U);
    static_assert(
        (BN + BLOCK_TILE_SKEW_SIZE_X) * sizeof(T) % sizeof(VECTOR_TYPE) == 0U);

    // Load a BM x BK tile of A from global memory and transpose it
    // into the BK x BM shared-memory tile BKBM_shared.
#pragma unroll
    for (size_t A_load_idx{0U};
         A_load_idx < (BM * NV_PER_BK + cuda_block_size - 1U) / cuda_block_size;
         ++A_load_idx) {
        size_t const BMBK_row_idx{
            (cuda_block_linear_thread_idx + A_load_idx * cuda_block_size) /
            NV_PER_BK};
        size_t const BMBK_col_vec_idx{
            (cuda_block_linear_thread_idx + A_load_idx * cuda_block_size) %
            NV_PER_BK};
        size_t const MK_row_idx{blockIdx.y * BM + BMBK_row_idx};
        size_t const MK_col_idx{NK_iter * BK + BMBK_col_vec_idx * NE_PER_VEC};

        VECTOR_TYPE MK_vector_cache{};
        if (MK_row_idx < M && MK_col_idx < K) {
            MK_vector_cache = *reinterpret_cast<VECTOR_TYPE const*>(
                &A[MK_row_idx * lda + MK_col_idx]);
        }
        if (MK_col_idx + NE_PER_VEC > K) {
            size_t const num_invalid_elements{MK_col_idx + NE_PER_VEC - K};
            T* const MK_vector_cache_ptr{
                reinterpret_cast<T*>(&MK_vector_cache)};
#pragma unroll
            for (size_t i{0U}; i < num_invalid_elements; ++i) {
                MK_vector_cache_ptr[NE_PER_VEC - 1U - i] = static_cast<T>(0);
            }
        }
        if (BMBK_row_idx < BM && BMBK_col_vec_idx < NV_PER_BK) {
#pragma unroll
            for (size_t i{0U}; i < NE_PER_VEC; ++i) {
                BKBM_shared[BMBK_col_vec_idx * NE_PER_VEC + i]
                           [BMBK_row_idx] =
                    reinterpret_cast<T const*>(&MK_vector_cache)[i];
            }
        }
    }

    // Load a BK x BN tile of B from global memory into the
    // BK x BN shared-memory tile BKBN_shared.
#pragma unroll
    for (size_t B_load_idx{0U};
         B_load_idx < (BK * NV_PER_BN + cuda_block_size - 1U) / cuda_block_size;
         ++B_load_idx) {
        size_t const BKBN_row_idx{
            (cuda_block_linear_thread_idx + B_load_idx * cuda_block_size) /
            NV_PER_BN};
        size_t const BKBN_col_vec_idx{
            (cuda_block_linear_thread_idx + B_load_idx * cuda_block_size) %
            NV_PER_BN};
        size_t const KN_row_idx{NK_iter * BK + BKBN_row_idx};
        size_t const KN_col_idx{
            blockIdx.x * BN + BKBN_col_vec_idx * NE_PER_VEC};

        VECTOR_TYPE KN_vector_cache{};
        if (KN_row_idx < K && KN_col_idx < N) {
            KN_vector_cache = *reinterpret_cast<VECTOR_TYPE const*>(
                &B[KN_row_idx * ldb + KN_col_idx]);
        }
        if (KN_col_idx + NE_PER_VEC > N) {
            size_t const num_invalid_elements{KN_col_idx + NE_PER_VEC - N};
            T* const KN_vector_cache_ptr{
                reinterpret_cast<T*>(&KN_vector_cache)};
#pragma unroll
            for (size_t i{0U}; i < num_invalid_elements; ++i) {
                KN_vector_cache_ptr[NE_PER_VEC - 1U - i] = static_cast<T>(0);
            }
        }
        if (BKBN_row_idx < BK && BKBN_col_vec_idx < NV_PER_BN) {
            *reinterpret_cast<VECTOR_TYPE*>(
                &BKBN_shared[BKBN_row_idx][BKBN_col_vec_idx * NE_PER_VEC]) =
                KN_vector_cache;
        }
    }
}
```

</details>

<details class="toggle">
<summary>Main code: <code>gemm_v06_vectorized</code></summary>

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
    static_assert(BN % WN == 0U); static_assert(BM % WM == 0U);
    constexpr size_t NW_PER_BN{BN / WN}; constexpr size_t NW_PER_BM{BM / WM};
    constexpr size_t LN{NT_PER_WN * TN}; constexpr size_t LM{NT_PER_WM * TM};
    static_assert(WN % LN == 0U); static_assert(WM % LM == 0U);
    constexpr size_t NLN_PER_WN{WN / LN}; constexpr size_t NLM_PER_WM{WM / LM};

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
    T TMTN_acc[NLM_PER_WM][NLN_PER_WN][TM][TN] = {static_cast<T>(0)};
    constexpr size_t NE_PER_VEC{sizeof(int4) / sizeof(T)};
    static_assert(sizeof(int4) % sizeof(T) == 0U);
    static_assert(BK % NE_PER_VEC == 0U); static_assert(BN % NE_PER_VEC == 0U);
    static_assert(BM % NE_PER_VEC == 0U); static_assert(TN % NE_PER_VEC == 0U);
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
                    cuda_block_row_warp_idx * WM +
                    NLM_iter * LM +
                    layer_row_thread_idx * TM};

#pragma unroll
                for (size_t TM_vec_iter{0U}; TM_vec_iter < NV_PER_TM;
                     ++TM_vec_iter) {
                    *reinterpret_cast<int4*>(
                        &TM_reg_cache[NLM_iter][TM_vec_iter * NE_PER_VEC]) =
                        *reinterpret_cast<int4 const*>(&BKBM_shared[BK_iter]
                            [cuda_block_row_idx + TM_vec_iter * NE_PER_VEC]);
                }
            }
#pragma unroll
            for (size_t NLN_iter{0U}; NLN_iter < NLN_PER_WN; ++NLN_iter) {
                size_t const cuda_block_col_idx{
                    cuda_block_col_warp_idx * WN +
                    NLN_iter * LN +
                    layer_col_thread_idx * TN};

#pragma unroll
                for (size_t TN_vec_iter{0U}; TN_vec_iter < NV_PER_TN;
                     ++TN_vec_iter) {
                    *reinterpret_cast<int4*>(
                        &TN_reg_cache[NLN_iter][TN_vec_iter * NE_PER_VEC]) =
                        *reinterpret_cast<int4 const*>(&BKBN_shared[BK_iter]
                            [cuda_block_col_idx + TN_vec_iter * NE_PER_VEC]);
                }
            }
#pragma unroll
            for (size_t NLM_iter{0U}; NLM_iter < NLM_PER_WM; ++NLM_iter) {
#pragma unroll
                for (size_t NLN_iter{0U}; NLN_iter < NLN_PER_WN; ++NLN_iter) {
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
                    blockIdx.y * BM +
                    cuda_block_row_warp_idx * WM +
                    NLM_iter * LM +
                    layer_row_thread_idx * TM +
                    TM_iter};

#pragma unroll
                for (size_t TN_vec_iter{0U}; TN_vec_iter < NV_PER_TN;
                     ++TN_vec_iter) {
                    size_t const MN_col_idx{
                        blockIdx.x * BN +
                        cuda_block_col_warp_idx * WN +
                        NLN_iter * LN +
                        layer_col_thread_idx * TN +
                        TN_vec_iter * NE_PER_VEC};

                    if (MN_row_idx < M && MN_col_idx < N) {
                        int4 MN_vec_cache{*reinterpret_cast<int4 const*>(
                            &C[MN_row_idx * ldc + MN_col_idx])};
                        int4 const TMTN_vec_cache{
                            *reinterpret_cast<int4 const*>(
                                &TMTN_acc[NLM_iter][NLN_iter][TM_iter]
                                         [TN_vec_iter * NE_PER_VEC])};
#pragma unroll
                        for (size_t NE_PER_VEC_iter{0U};
                             NE_PER_VEC_iter < NE_PER_VEC; ++NE_PER_VEC_iter) {
                            reinterpret_cast<T*>(
                                &MN_vec_cache)[NE_PER_VEC_iter] =
                                alpha * reinterpret_cast<T const*>(
                                    &TMTN_vec_cache)[NE_PER_VEC_iter] +
                                beta * reinterpret_cast<T const*>(
                                    &MN_vec_cache)[NE_PER_VEC_iter];
                        }
                        *reinterpret_cast<int4*>(
                            &C[MN_row_idx * ldc + MN_col_idx]) = MN_vec_cache;
                    }
                }
            }
        }
    }
}
```

</details>

:::{admonition} Bug
:class: bug

Lei Mao's loader can write outside its own buffer. When a matrix ends more than 4 floats before the edge of its block tile, some of the vectors start past the end of the matrix. `num_invalid_elements` is then bigger than `NE_PER_VEC`, so the masking loop keeps going and writes zeroes in front of `MK_vector_cache` or `KN_vector_cache`.

For example, with `N = 120` and `BN = 128`, the last vector of B starts at column `124`. That gives `124 + 4 - 120 = 8` invalid elements, but the buffer only holds 4. What is missing is a check that the vector starts inside the matrix: `MK_col_idx < K` for A, and `KN_col_idx < N` for B.

The code on this page still has the bug. It never shows when the matrix sizes are multiples of the block tile.

Found by Claude.
:::

```{image} index-chain.svg
:alt: The whole chain of indices, from the matrix C to the outputs one thread writes. The block tile, the warp, the layer, the thread and the register tile each add one jump to the row and one to the column. In the example they add up to row 202, column 228. The layers are drawn flat by outputs and stacked by threads.
:target: ../../_images/index-chain.svg
```

:::{admonition} My question
:class: my-q plain

**If CUDA launches threads rather than warps, why does the warp-tiled GEMM kernel still use `cuda_block_linear_thread_idx`?**

CUDA launches individual threads. Each thread is told which block it is in and where it sits in that block, but there is **no built-in variable for its warp**. So the kernel has to work the warp out from the thread's index within the block.

Every warp is 32 threads with consecutive indices, so one division gives both numbers:

- `cuda_block_linear_warp_idx = cuda_block_linear_thread_idx / 32` is **which warp** the thread is in.
- `warp_linear_thread_idx = cuda_block_linear_thread_idx % 32` is **where it sits in that warp**.

In the diagram, thread `101` is thread `5` of warp `3`. Only after this step can the thread be mapped to its `TM × TN` output tiles.
:::

:::{admonition} My question
:class: my-q plain

**Why is the row index computed as `cuda_block_row_warp_idx * WM + NLM_iter * LM + layer_row_thread_idx * TM` instead of simply `cuda_block_row_warp_idx * WM + layer_row_thread_idx * TM`?**

Because the two `_idx` terms only say **which thread this is**. They don't say **which layer it is working on**.

A thread isn't in one layer. It is in all of them. A warp always has the same 32 threads, and with one tile each they cover only `LM × LN` outputs, which is one **layer**. If the warp tile is bigger than that, the same 32 threads cover the other layers too. Picture the layers stacked on top of each other, as in the diagram, with each thread in the same square of every layer.

That is why the middle term is an `_iter`. A name like `NLM_idx` would suggest that each thread has a layer of its own to look up. It doesn't, so within every `BK_iter` it **loops over all of them**. The other two terms are `_idx` because they are **worked out once**, from the thread's own index, and never change for that thread.

The row index is then three jumps:

1. `cuda_block_row_warp_idx * WM` goes to the thread's warp tile (fixed).
2. `NLM_iter * LM` goes to the layer being worked on now (changes with the loop).
3. `layer_row_thread_idx * TM` goes to the thread's own tile (fixed). It counts from the top of that layer, not from the top of the warp tile.

The diagram has four layers along N, so the column index shows it best. For thread `101`, `cuda_block_col_idx = 64 + NLN_iter * 16 + 4`, which gives `68`, `84`, `100` and `116`. Without the middle term it would be `68` every time: the thread would read the same four columns of B for every layer, and layers 1 to 3 would end up with layer 0's sums.

The shorter version only works when there is one layer along that axis, because the `_iter` is then always `0`. That is the case along M in the diagram, and along both axes with Lei Mao's own sizes.
:::

:::{admonition} My question
:class: my-q plain

**When a warp tile contains multiple layers, what is the geometric layout of the `TM × TN` output elements updated by one thread during each `BK_iter`?**

The thread owns `NLM_PER_WM × NLN_PER_WN` separate `TM × TN` tiles: **one in every layer, always at the same place in the layer**.

The warp's 32 threads are first mapped onto an `NT_PER_WM × NT_PER_WN` layout within a single layer. `layer_row_thread_idx` and `layer_col_thread_idx` give the position of the thread's tile in that layer. Each further layer along M starts `LM` rows lower, and each further layer along N starts `LN` columns to the right. So the **top-left corners** of the thread's tiles are `LM` rows and `LN` columns apart.

That is the distance between the corners, **not** the gap between the tiles. The gap is smaller, because each tile fills `TM` of those rows or `TN` of those columns.

In the diagram, thread `101` owns four `8 × 4` tiles. All four start on row `72` of the block tile, at columns `68`, `84`, `100` and `116`. The corners are `16` columns apart, and the gaps are `12` columns wide. The other three threads in its row of the layer fill each gap.

During each `BK_iter`, the thread adds one outer-product contribution to **every element** of all its tiles. The layout never changes during the K loop. The tiles stay where they are, and only the A and B values change. So every accumulator in `TMTN_acc[NLM_iter][NLN_iter][TM_iter][TN_iter]` belongs to exactly one output: the first two indices pick the layer, and the last two pick the row and column inside the tile. The inner loops go over every output the thread owns, and the K loop keeps adding to those same accumulators.
:::

:::{admonition} My question
:class: my-q plain

**How does thread-tile repetition change the computation performed during each `BK_iter`?**

"Thread-tile repetition" means giving each thread more than one `TM × TN` tile. The repeated tiles are its tiles in the different **layers**. Each `BK_iter` then does more work, but the number of `BK_iter` iterations stays the same.

- **Without layers**, as in [the kernel before this one](lead-up.md#implementation-with-2d-block-tiling-and-2d-thread-tiling-and-vectorized-memory-access), each `BK_iter` loads **one** `TM` register cache and **one** `TN` register cache, and computes a single `TM × TN` outer product.
- **With layers**, each `BK_iter` loads `NLM_PER_WM` `TM` register caches and `NLN_PER_WN` `TN` register caches. It then computes **every combination** of them, which is `NLM_PER_WM × NLN_PER_WN` independent `TM × TN` outer products.

The gain is that each loaded value is used more often. With the diagram's sizes, the thread loads `8` values of A and `4 * 4 = 16` of B, and does `4 * 32 = 128` multiply-adds with them, about `5.3` per value. With a single `8 × 4` tile it would load `12` values for `32` multiply-adds, about `2.7` per value.
:::

:::{admonition} My question
:class: my-q plain

**Why must both `TM` and `TN` be divisible by `NE_PER_VEC`?**

Because both are loaded into the thread's register caches as whole vectors, `NE_PER_VEC` values at a time: `TM` values of **A** go into `TM_reg_cache`, and `TN` values of **B** go into `TN_reg_cache`. If either weren't a whole number of vectors, the values left over would never be loaded. With `TM = 6` and `NE_PER_VEC = 4`, `NV_PER_TM` rounds down to `1`, so the thread would load A for only the first 4 of its 6 output rows. The `static_assert`s stop that from compiling.

`TN` has a second reason. The results are written to C as vectors along N, so the thread also reads its `TMTN_acc` accumulators `NE_PER_VEC` at a time along `TN`. `TM` doesn't need this, because each row is written separately. That makes it easy to think that only `TN` matters. It is true for writing C, but not for loading A.

Thus, `TM` supports vectorized register-cache loads, while `TN` supports both vectorized register-cache loads and vectorized global-memory writes.

`TM` only has this rule because A is loaded in vectors too, and the transpose is what makes that possible. Without it, a thread's `TM` values would sit in a column of shared memory and be loaded one at a time, so only `TN` would have to be divisible.
:::
