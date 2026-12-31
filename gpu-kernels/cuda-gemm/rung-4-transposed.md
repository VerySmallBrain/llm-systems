# Implementation with 2D Block Tiling and 2D Thread Tiling and Vectorized Memory Access

Source: Lei Mao, [CUDA Matrix Multiplication Optimization](https://leimao.github.io/article/CUDA-Matrix-Multiplication-Optimization/). The code on this page is from [CUDA-GEMM-Optimization](https://github.com/leimao/CUDA-GEMM-Optimization) at commit `747e49b`, copyright (c) 2023 Lei Mao, used under its [MIT licence](https://github.com/VerySmallBrain/llm-systems/blob/main/LICENSE-leimao).

Lei Mao's [`05_2d_block_tiling_2d_thread_tiling_matrix_transpose_vectorized_memory_access.cu`](https://github.com/leimao/CUDA-GEMM-Optimization/blob/747e49b418bca18557581969c78333443055fd43/src/05_2d_block_tiling_2d_thread_tiling_matrix_transpose_vectorized_memory_access.cu#L9-L207) and its loader, `load_data_from_global_memory_to_shared_memory_transposed_vectorized` in [`cuda_gemm_utils.cuh`](https://github.com/leimao/CUDA-GEMM-Optimization/blob/747e49b418bca18557581969c78333443055fd43/include/cuda_gemm_utils.cuh#L338-L484), with the names from {doc}`Variable name changes <names>`. Two changes from Lei Mao's code: the loader takes the block size from `blockDim` at run time in place of the `NUM_THREADS` template argument, and the kernel also reads A from shared memory in vectors. Article section: [Implementation with 2D Block Tiling and 2D Thread Tiling and Vectorized Memory Access](https://leimao.github.io/article/CUDA-Matrix-Multiplication-Optimization/#Implementation-with-2D-Block-Tiling-and-2D-Thread-Tiling-and-Vectorized-Memory-Access).

## 1 of 2 Load helper function

```cuda
template <typename T, size_t BN, size_t BM, size_t BK,
          size_t BLOCK_TILE_SKEW_SIZE_X = 0U,
          size_t BLOCK_TILE_SKEW_SIZE_Y = 0U,
          typename VECTOR_TYPE = int4>
__device__ void load_data_to_shared_memory_transposed_vectorized(
    T const* A, size_t lda,
    T const* B, size_t ldb,
    T BKBM_shared[BK][BM + BLOCK_TILE_SKEW_SIZE_Y],
    T BKBN_shared[BK][BN + BLOCK_TILE_SKEW_SIZE_X],
    size_t NK_iter,
    size_t cuda_block_linear_thread_idx,
    size_t M, size_t N, size_t K)
{
    size_t const cuda_block_size{
        static_cast<size_t>(blockDim.x) *
        static_cast<size_t>(blockDim.y) *
        static_cast<size_t>(blockDim.z)};

    constexpr size_t NE_PER_VEC{
        sizeof(VECTOR_TYPE) / sizeof(T)};

    static_assert(sizeof(VECTOR_TYPE) % sizeof(T) == 0U);
    static_assert(BK % NE_PER_VEC == 0U);
    static_assert(BN % NE_PER_VEC == 0U);

    constexpr size_t NV_PER_BK{
        BK / NE_PER_VEC};

    constexpr size_t NV_PER_BN{
        BN / NE_PER_VEC};

    // The skew size could affect data alignment in shared memory when
    // vectorized loads are used.
    static_assert(BM * sizeof(T) % sizeof(VECTOR_TYPE) == 0U);
    static_assert(BN * sizeof(T) % sizeof(VECTOR_TYPE) == 0U);

    static_assert(
        (BM + BLOCK_TILE_SKEW_SIZE_Y) *
            sizeof(T) %
            sizeof(VECTOR_TYPE) ==
        0U);

    static_assert(
        (BN + BLOCK_TILE_SKEW_SIZE_X) *
            sizeof(T) %
            sizeof(VECTOR_TYPE) ==
        0U);

    // Load a BM x BK tile of A from global memory and transpose it
    // into the BK x BM shared-memory tile BKBM_shared.
#pragma unroll
    for (size_t A_load_idx{0U};
         A_load_idx <
             (BM * NV_PER_BK + cuda_block_size - 1U) /
                 cuda_block_size;
         ++A_load_idx)
    {
        size_t const BMBK_row_vec_idx{
            (cuda_block_linear_thread_idx +
             A_load_idx * cuda_block_size) /
            NV_PER_BK};

        size_t const BMBK_col_vec_idx{
            (cuda_block_linear_thread_idx +
             A_load_idx * cuda_block_size) %
            NV_PER_BK};

        size_t const MK_row_idx{
            blockIdx.y * BM + BMBK_row_vec_idx};

        size_t const MK_col_idx{
            NK_iter * BK +
            BMBK_col_vec_idx * NE_PER_VEC};

        VECTOR_TYPE MK_vector_cache{};

        if (MK_row_idx < M && MK_col_idx < K)
        {
            MK_vector_cache =
                *reinterpret_cast<VECTOR_TYPE const*>(
                    &A[MK_row_idx * lda + MK_col_idx]);
        }

        if (MK_col_idx + NE_PER_VEC > K)
        {
            size_t const num_invalid_elements{
                MK_col_idx + NE_PER_VEC - K};

            T* const MK_vector_cache_ptr{
                reinterpret_cast<T*>(&MK_vector_cache)};

#pragma unroll
            for (size_t i{0U}; i < num_invalid_elements; ++i)
            {
                MK_vector_cache_ptr[NE_PER_VEC - 1U - i] =
                    static_cast<T>(0);
            }
        }

        if (BMBK_row_vec_idx < BM &&
            BMBK_col_vec_idx < NV_PER_BK)
        {
#pragma unroll
            for (size_t i{0U}; i < NE_PER_VEC; ++i)
            {
                BKBM_shared
                    [BMBK_col_vec_idx * NE_PER_VEC + i]
                    [BMBK_row_vec_idx] =
                        reinterpret_cast<T const*>(
                            &MK_vector_cache)[i];
            }
        }
    }

    // Load a BK x BN tile of B from global memory into the
    // BK x BN shared-memory tile BKBN_shared.
#pragma unroll
    for (size_t B_load_idx{0U};
         B_load_idx <
             (BK * NV_PER_BN + cuda_block_size - 1U) /
                 cuda_block_size;
         ++B_load_idx)
    {
        size_t const BKBN_row_idx{
            (cuda_block_linear_thread_idx +
             B_load_idx * cuda_block_size) /
            NV_PER_BN};

        size_t const BKBN_col_vec_idx{
            (cuda_block_linear_thread_idx +
             B_load_idx * cuda_block_size) %
            NV_PER_BN};

        size_t const KN_row_idx{
            NK_iter * BK + BKBN_row_idx};

        size_t const KN_col_idx{
            blockIdx.x * BN +
            BKBN_col_vec_idx * NE_PER_VEC};

        VECTOR_TYPE KN_vector_cache{};

        if (KN_row_idx < K && KN_col_idx < N)
        {
            KN_vector_cache =
                *reinterpret_cast<VECTOR_TYPE const*>(
                    &B[KN_row_idx * ldb + KN_col_idx]);
        }

        if (KN_col_idx + NE_PER_VEC > N)
        {
            size_t const num_invalid_elements{
                KN_col_idx + NE_PER_VEC - N};

            T* const KN_vector_cache_ptr{
                reinterpret_cast<T*>(&KN_vector_cache)};

#pragma unroll
            for (size_t i{0U}; i < num_invalid_elements; ++i)
            {
                KN_vector_cache_ptr[NE_PER_VEC - 1U - i] =
                    static_cast<T>(0);
            }
        }

        if (BKBN_row_idx < BK &&
            BKBN_col_vec_idx < NV_PER_BN)
        {
            *reinterpret_cast<VECTOR_TYPE*>(
                &BKBN_shared
                    [BKBN_row_idx]
                    [BKBN_col_vec_idx * NE_PER_VEC]) =
                        KN_vector_cache;
        }
    }
}
```

:::{admonition} My question
:class: my-q

**Why does the load helper transpose the A tile after performing vectorized loads? Doesn't the transpose destroy the vectorization?**

No. The transpose does **not** destroy the vectorization. The vectorized loads have already occurred before the transpose takes place.

The load helper first performs vectorized global-memory loads for both the A and B tiles. Since both tiles are stored in row-major global memory, each thread loads `NE_PER_VEC` consecutive elements using a single vectorized load.

For the B tile, no transpose is required. The loaded vector is stored directly into `BKBN_shared`, so both the global-memory load and the shared-memory store remain vectorized.

For the A tile, the vectorized global-memory load is also completed first. The transpose only changes how those already-loaded elements are arranged in shared memory. Instead of storing the vector directly into a row of `BMBK_shared`, each lane is written into its transposed position within `BKBM_shared`.

It is helpful to think of the transpose as changing the **layout** of the shared tile rather than changing the vectorization. The elements themselves are not "de-vectorized." They are simply rearranged so that a different dimension becomes contiguous in memory.

Before transposition, the contiguous dimension of `BMBK_shared` is `BK`. Consequently, each thread's required `TM` values form a **column strip**, preventing vectorized shared-memory-to-register loads.

After transposition, the contiguous dimension of `BKBM_shared` is `BM`. The same `TM` values now form a **row strip**, allowing them to be loaded contiguously into registers.

Therefore, the way to reason about the algorithm is that the load helper first performs vectorized global-memory loads, then transposes the A tile while storing it into shared memory. This transpose does not remove the contiguous storage; it simply changes **which direction** is contiguous. As a result, the later shared-memory-to-register loads can be vectorized because the thread's required A values now lie in a contiguous row rather than a strided column.
:::

:::{admonition} My question
:class: my-q

**Why is the number of loads performed by each thread determined by `A_load_idx < (BM * NV_PER_BK + cuda_block_size - 1U) / cuda_block_size` for A and `B_load_idx < (BK * NV_PER_BN + cuda_block_size - 1U) / cuda_block_size` for B?**

Because each thread cooperatively loads **vectors**, not scalar elements. Therefore, the total work is measured in **vector loads**, and the number of iterations is simply: **(total vectors in the tile) ÷ (threads in the block), rounded up.**

For the A tile, the total number of vectors is `BM * NV_PER_BK` because there are `BM` rows, and each row contains `NV_PER_BK` vector positions.

Therefore, the number of vector-load rounds per thread is: `(BM * NV_PER_BK + cuda_block_size - 1U) / cuda_block_size`. Likewise, for the B tile, there are `BK` rows and `NV_PER_BN` vector positions per row, giving a total of `BK * NV_PER_BN` vectors. Hence each thread performs: `(BK * NV_PER_BN + cuda_block_size - 1U) / cuda_block_size` load rounds.

The addition of `cuda_block_size - 1U` implements **ceiling division**, ensuring that enough rounds are performed even when the number of vectors is not an exact multiple of the number of threads.

For example, if a tile contains `300` vectors and the block contains `256` threads, then: `ceil(300 / 256) = (300 + 256 - 1) / 256 = 2`. Thus every thread executes **two** load rounds. During the second round, only the remaining valid vectors are loaded, while the out-of-range work items are discarded by the subsequent bounds checks.
:::

:::{admonition} My question
:class: my-q

**Why does the transposed vectorized GEMM kernel require compile-time divisibility checks for `BK`, `BN`, `BM`, `TN`, and `TM`?**

Each compile-time check guarantees that one of the vectorized memory operations can partition its contiguous dimension into complete vectors of `NE_PER_VEC` elements.

- `static_assert(BK % NE_PER_VEC == 0U);` ensures that the **A global-memory tile load** can partition each row of the `BM × BK` tile into contiguous vectors.
- `static_assert(BN % NE_PER_VEC == 0U);` ensures that the **B global-memory tile load** can partition each row of the `BK × BN` tile into contiguous vectors.
- `static_assert(BM % NE_PER_VEC == 0U);` ensures that, after transposing A into `BKBM_shared[BK][BM]`, each row of the transposed shared-memory tile can be partitioned into contiguous vectors. Consequently, the A shared-memory-to-register load into `TM_reg_cache` is also structurally vectorizable.
- `static_assert(TN % NE_PER_VEC == 0U);` ensures that each thread's register tile `TN_reg_cache` contains an integer number of vectors when loading from `BKBN_shared`.
- `static_assert(TM % NE_PER_VEC == 0U);` ensures that each thread's register tile `TM_reg_cache` contains an integer number of vectors when loading from `BKBM_shared`.

Therefore, the transposed kernel is designed so that **every contiguous memory access can, in principle, be vectorized.** The transpose changes the contiguous access direction for A from **`BK`** to **`BM`**, which is why the additional requirement `BM % NE_PER_VEC == 0U` appears in the transposed implementation.
:::

:::{admonition} My question
:class: my-q

**If each accumulator is updated by partial dot products that reduce the K dimension, why must `BK` be divisible by `NE_PER_VEC`?**

The divisibility requirement is **not** caused by the dot-product reduction itself. Instead, it is required by the **vectorized loads** that bring the `BM × BK` tile of `A` from global memory into shared memory.

Each vectorized load transfers `NE_PER_VEC = sizeof(int4) / sizeof(T)` consecutive elements. Since the contiguous dimension of the `A` tile is `BK`, each `BK`-element row is partitioned into vectors containing `NE_PER_VEC` elements.

Therefore, `static_assert(BK % NE_PER_VEC == 0U);` guarantees that every row can be divided into complete vectors. Without this requirement, the final vector load would contain fewer than `NE_PER_VEC` elements and would require a separate scalar or masked load.

For example, when `T` is `float`, `NE_PER_VEC = 4`. If `BK = 16`, each row is loaded using `16 / 4 = 4` vector loads. However, if `BK = 14`, the row would be partitioned as `14 = 4 + 4 + 4 + 2`, leaving two elements that cannot be loaded by the existing vectorized loader.

Once the tile has been loaded into shared memory, the reduction proceeds exactly as before. Each iteration of `BK_iter` processes one scalar value from the reduction dimension and updates every accumulator: `TMTN_acc[TM_iter][TN_iter] += TM_reg_cache[TM_iter] * TN_reg_cache[TN_iter]`.

After all `BK_iter` iterations have completed, each accumulator has received one `BK`-length partial dot product.

Therefore, `BK % NE_PER_VEC == 0` is purely a requirement of the **vectorized loading** stage. It is **not** a requirement of the reduction stage, which still processes the `K` dimension one scalar at a time.
:::

## 2 of 2 Main functions

```cuda
// GEMM kernel v05.
// Coalesced read and write from global memory.
template <typename T, size_t BN, size_t BM, size_t BK,
          size_t TN, size_t TM>
__global__ void gemm_v05_vectorized(
    size_t M, size_t N, size_t K,
    T alpha,
    T const* A, size_t lda,
    T const* B, size_t ldb,
    T beta,
    T* C, size_t ldc)
{
    size_t const cuda_block_linear_thread_idx{
        threadIdx.y * blockDim.x + threadIdx.x};

    size_t const cuda_block_row_idx{
        cuda_block_linear_thread_idx / (BN / TN) * TM};

    size_t const cuda_block_col_idx{
        cuda_block_linear_thread_idx % (BN / TN) * TN};

    // Cache tiles of A and B in shared memory for data reuse.
    __shared__ T BKBM_shared[BK][BM];
    __shared__ T BKBN_shared[BK][BN];

    size_t const NK{
        (K + BK - 1U) / BK};

    // Each thread computes a TM x TN output tile.
    T TMTN_acc[TM][TN] = {
        static_cast<T>(0)};

    // Values loaded from A shared memory into registers.
    T TM_reg_cache[TM] = {
        static_cast<T>(0)};

    // Values loaded from B shared memory into registers.
    T TN_reg_cache[TN] = {
        static_cast<T>(0)};

    constexpr size_t NE_PER_VEC{
        sizeof(int4) / sizeof(T)};

    static_assert(sizeof(int4) % sizeof(T) == 0U);
    static_assert(BK % NE_PER_VEC == 0U);
    static_assert(BN % NE_PER_VEC == 0U);
    static_assert(TN % NE_PER_VEC == 0U);
    static_assert(TM % NE_PER_VEC == 0U);

    constexpr size_t NV_PER_TN{
        TN / NE_PER_VEC};

    constexpr size_t NV_PER_TM{
        TM / NE_PER_VEC};

    for (size_t NK_iter{0U}; NK_iter < NK; ++NK_iter)
    {
        load_data_to_shared_memory_transposed_vectorized<
            T, BN, BM, BK>(
                A, lda,
                B, ldb,
                BKBM_shared,
                BKBN_shared,
                NK_iter,
                cuda_block_linear_thread_idx,
                M, N, K);

        __syncthreads();

#pragma unroll
        for (size_t BK_iter{0U}; BK_iter < BK; ++BK_iter)
        {
#pragma unroll
            for (size_t TM_vec_iter{0U}; TM_vec_iter < NV_PER_TM; ++TM_vec_iter) {
                *reinterpret_cast<int4*>(&TM_reg_cache[TM_vec_iter * NE_PER_VEC])
                    = *reinterpret_cast<int4 const*>(
                        &BKBM_shared[BK_iter]
                                    [cuda_block_row_idx + TM_vec_iter * NE_PER_VEC]);
            }

            // The reads from BKBM_shared and BKBN_shared are both vectorized.
#pragma unroll
            for (size_t TN_vec_iter{0U};
                 TN_vec_iter < NV_PER_TN;
                 ++TN_vec_iter)
            {
                *reinterpret_cast<int4*>(
                    &TN_reg_cache
                        [TN_vec_iter * NE_PER_VEC]) =
                    *reinterpret_cast<int4 const*>(
                        &BKBN_shared
                            [BK_iter]
                            [cuda_block_col_idx +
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

    // Vectorized writing of the results to global memory.
#pragma unroll
    for (size_t TM_iter{0U}; TM_iter < TM; ++TM_iter)
    {
#pragma unroll
        for (size_t TN_vec_iter{0U};
             TN_vec_iter < NV_PER_TN;
             ++TN_vec_iter)
        {
            size_t const MN_row_idx{
                blockIdx.y * BM +
                cuda_block_row_idx +
                TM_iter};

            size_t const MN_col_idx{
                blockIdx.x * BN +
                cuda_block_col_idx +
                TN_vec_iter * NE_PER_VEC};

            // Vectorized read from C.
            int4 MN_vec_cache{
                *reinterpret_cast<int4 const*>(
                    &C[MN_row_idx * ldc + MN_col_idx])};

            // Vectorized read from this thread's accumulator tile.
            int4 const TMTN_vec_cache{
                *reinterpret_cast<int4 const*>(
                    &TMTN_acc
                        [TM_iter]
                        [TN_vec_iter * NE_PER_VEC])};

#pragma unroll
            for (size_t i{0U}; i < NE_PER_VEC; ++i)
            {
                reinterpret_cast<T*>(&MN_vec_cache)[i] =
                    alpha *
                        reinterpret_cast<T const*>(
                            &TMTN_vec_cache)[i] +
                    beta *
                        reinterpret_cast<T const*>(
                            &MN_vec_cache)[i];
            }

            if (MN_row_idx < M && MN_col_idx < N)
            {
                // No masking is needed because each C row is aligned
                // sufficiently for the vectorized access.
                *reinterpret_cast<int4*>(
                    &C[MN_row_idx * ldc + MN_col_idx]) =
                        MN_vec_cache;
            }
        }
    }
}

template <typename T>
void launch_gemm_kernel_v05_vectorized(
    size_t M, size_t N, size_t K,
    T const* alpha,
    T const* A, size_t lda,
    T const* B, size_t ldb,
    T const* beta,
    T* C, size_t ldc,
    cudaStream_t stream)
{
    // Feel free to experiment with the tile sizes.
    constexpr unsigned int BN{128U};
    constexpr unsigned int BM{128U};
    constexpr unsigned int BK{16U};

    // Each thread computes a TM x TN tile of C.
    constexpr unsigned int TN{8U};
    constexpr unsigned int TM{8U};

    constexpr unsigned int NUM_THREADS_PER_BLOCK{
        BN * BM / (TN * TM)};

    static_assert(BN % TN == 0U);
    static_assert(BM % TM == 0U);
    static_assert(NUM_THREADS_PER_BLOCK % BK == 0U);
    static_assert(NUM_THREADS_PER_BLOCK % BN == 0U);
    static_assert(BN * BK % NUM_THREADS_PER_BLOCK == 0U);
    static_assert(BK * BM % NUM_THREADS_PER_BLOCK == 0U);

    dim3 const block_dim{
        NUM_THREADS_PER_BLOCK, 1U, 1U};

    dim3 const grid_dim{
        (static_cast<unsigned int>(N) + BN - 1U) / BN,
        (static_cast<unsigned int>(M) + BM - 1U) / BM,
        1U};

    gemm_v05_vectorized<T, BN, BM, BK, TN, TM>
        <<<grid_dim, block_dim, 0U, stream>>>(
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

**Why is the A register-cache load vectorized using `NV_PER_TM` instead of `NV_PER_BK`?**

Because the A tile has already been transposed into `BKBM_shared`, we refer to each fixed `BK_iter` as selecting one **row** of the transposed shared-memory tile. However, each thread does **not** load the entire `BK` row. Instead, it loads only the `TM` values that belong to its own output tile.

For each `BK_iter`, the thread loads: `BKBM_shared[BK_iter][cuda_block_row_idx + 0]`  through `BKBM_shared[BK_iter][cuda_block_row_idx + TM - 1]`  into `TM_reg_cache`. Since the thread loads exactly `TM` contiguous elements, the number of vector loads required is: `NV_PER_TM = TM / NE_PER_VEC`.

Using `NV_PER_BK` would incorrectly assume that each thread loads the entire `BK` row of the transposed shared-memory tile, whereas that row is cooperatively partitioned across all threads in the block. Each thread is responsible only for its own `TM`-element slice.
:::
