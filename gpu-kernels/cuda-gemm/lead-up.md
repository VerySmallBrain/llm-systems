# Intermediate implementations

Source: Lei Mao, [CUDA Matrix Multiplication Optimization](https://leimao.github.io/article/CUDA-Matrix-Multiplication-Optimization/). The code on this page is from [CUDA-GEMM-Optimization](https://github.com/leimao/CUDA-GEMM-Optimization) at commit [`747e49b`](https://github.com/leimao/CUDA-GEMM-Optimization/tree/747e49b418bca18557581969c78333443055fd43), copyright (c) 2023 Lei Mao, used under its [MIT licence](https://github.com/VerySmallBrain/llm-systems/blob/main/LICENSE-leimao).

**Sizes used in the examples.** The examples on this page use the tile sizes from each kernel's own launch code. {doc}`Simon Boehm's kernels <../boehm>` go through the same steps, mostly with the same sizes. The differences are in bold. The last column says whose sizes the examples use.

| Kernel | Lei Mao | Simon Boehm | Used in the examples |
|---|---|---|---|
| 2D block tiling | `BM = BN = 32`, `BK = 32`, 1 output per thread, 1,024 threads | the same | both, the same sizes |
| 1D thread tiling | `BM = BN = 64`, `BK = 8`, `8 × 1` outputs per thread, 512 threads | the same | both, the same sizes |
| 2D thread tiling, and vectorized | `BM = BN = 128`, **`BK = 16`**, `8 × 8` outputs per thread, 256 threads | the same, but **`BK = 8`** | **Lei Mao's**, for the two load rounds |
| Warp tiling, which is {doc}`the final version <rung-5>` | `BM = BN = 128`, `BK = 16`, warp tile **`64 × 32`**, thread tile **`8 × 8`** in **1 layer**, **256 threads** | the same block tile, warp tile **`64 × 64`**, thread tile **`8 × 4`** in **4 layers**, **128 threads** | **Boehm's**, for the 4 layers |

Only the examples on the final version's page use Boehm's sizes. With Lei Mao's there is just one layer, so they couldn't show how the layers are indexed. The vectorized version keeps Lei Mao's `BK = 16`: with Boehm's `BK = 8`, its A tile would be 256 vectors, one per thread, so the examples couldn't show each thread doing two load rounds. The 2D thread tiling kernel uses the same sizes.

`M`, `N` and `K` don't change what a thread loads or computes within its block, unless the block sticks out past the edge of the matrix. They set how many blocks there are (`NB_PER_M * NB_PER_N`) and how many K tiles (`NK`). An example that counts those says which size it uses, for instance `4096`.

## Implementation with 2D Block Tiling and 2D Thread Tiling and Vectorized Memory Access

<details class="toggle">
<summary>Loader: <code>load_data_to_shared_memory_transposed_vectorized</code></summary>

Lei Mao's original: [`cuda_gemm_utils.cuh`](https://github.com/leimao/CUDA-GEMM-Optimization/blob/747e49b418bca18557581969c78333443055fd43/include/cuda_gemm_utils.cuh#L338-L484)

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
<summary>Main code: <code>gemm_v05_vectorized</code></summary>

Lei Mao's original: [`05_2d_block_tiling_2d_thread_tiling_matrix_transpose_vectorized_memory_access.cu`](https://github.com/leimao/CUDA-GEMM-Optimization/blob/747e49b418bca18557581969c78333443055fd43/src/05_2d_block_tiling_2d_thread_tiling_matrix_transpose_vectorized_memory_access.cu#L9-L208)

This version also loads `TM_reg_cache` from `BKBM_shared` in vectors, as his v06 does. His v05 still loads A one value at a time, and his comment there says that read can't be vectorized.

```cuda
// GEMM kernel v05.
// Coalesced read and write from global memory.
template <typename T, size_t BN, size_t BM, size_t BK, size_t TN, size_t TM>
__global__ void gemm_v05_vectorized(
    size_t M, size_t N, size_t K, T alpha, T const* A, size_t lda,
    T const* B, size_t ldb, T beta, T* C, size_t ldc)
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
    size_t const NK{(K + BK - 1U) / BK};

    // Each thread computes a TM x TN output tile.
    T TMTN_acc[TM][TN] = {static_cast<T>(0)};
    // Values loaded from A shared memory into registers.
    T TM_reg_cache[TM] = {static_cast<T>(0)};
    // Values loaded from B shared memory into registers.
    T TN_reg_cache[TN] = {static_cast<T>(0)};

    constexpr size_t NE_PER_VEC{sizeof(int4) / sizeof(T)};
    static_assert(sizeof(int4) % sizeof(T) == 0U);
    static_assert(BK % NE_PER_VEC == 0U); static_assert(BN % NE_PER_VEC == 0U);
    static_assert(TN % NE_PER_VEC == 0U); static_assert(TM % NE_PER_VEC == 0U);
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
            for (size_t TM_vec_iter{0U}; TM_vec_iter < NV_PER_TM;
                 ++TM_vec_iter) {
                *reinterpret_cast<int4*>(
                    &TM_reg_cache[TM_vec_iter * NE_PER_VEC]) =
                    *reinterpret_cast<int4 const*>(&BKBM_shared[BK_iter]
                        [cuda_block_row_idx + TM_vec_iter * NE_PER_VEC]);
            }
            // The reads from BKBM_shared and BKBN_shared are both vectorized.
#pragma unroll
            for (size_t TN_vec_iter{0U}; TN_vec_iter < NV_PER_TN;
                 ++TN_vec_iter) {
                *reinterpret_cast<int4*>(
                    &TN_reg_cache[TN_vec_iter * NE_PER_VEC]) =
                    *reinterpret_cast<int4 const*>(&BKBN_shared[BK_iter]
                        [cuda_block_col_idx + TN_vec_iter * NE_PER_VEC]);
            }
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

    // Vectorized writing of the results to global memory.
#pragma unroll
    for (size_t TM_iter{0U}; TM_iter < TM; ++TM_iter) {
#pragma unroll
        for (size_t TN_vec_iter{0U}; TN_vec_iter < NV_PER_TN; ++TN_vec_iter) {
            size_t const MN_row_idx{
                blockIdx.y * BM +
                cuda_block_row_idx +
                TM_iter};

            size_t const MN_col_idx{
                blockIdx.x * BN +
                cuda_block_col_idx +
                TN_vec_iter * NE_PER_VEC};

            // Vectorized read from C.
            int4 MN_vec_cache{*reinterpret_cast<int4 const*>(
                &C[MN_row_idx * ldc + MN_col_idx])};
            // Vectorized read from this thread's accumulator tile.
            int4 const TMTN_vec_cache{*reinterpret_cast<int4 const*>(
                &TMTN_acc[TM_iter][TN_vec_iter * NE_PER_VEC])};
#pragma unroll
            for (size_t i{0U}; i < NE_PER_VEC; ++i) {
                reinterpret_cast<T*>(&MN_vec_cache)[i] =
                    alpha * reinterpret_cast<T const*>(&TMTN_vec_cache)[i] +
                    beta * reinterpret_cast<T const*>(&MN_vec_cache)[i];
            }
            if (MN_row_idx < M && MN_col_idx < N) {
                // No masking is needed because ldc is padded to a whole
                // number of vectors: a vector that starts before N ends
                // inside the row, and the columns past N land in the padding.
                *reinterpret_cast<int4*>(&C[MN_row_idx * ldc + MN_col_idx]) =
                    MN_vec_cache;
            }
        }
    }
}

template <typename T>
void launch_gemm_kernel_v05_vectorized(
    size_t M, size_t N, size_t K, T const* alpha, T const* A, size_t lda,
    T const* B, size_t ldb, T const* beta, T* C, size_t ldc,
    cudaStream_t stream)
{
    // Feel free to experiment with the tile sizes.
    constexpr unsigned int BN{128U}; constexpr unsigned int BM{128U};
    constexpr unsigned int BK{16U};
    // Each thread computes a TM x TN tile of C.
    constexpr unsigned int TN{8U}; constexpr unsigned int TM{8U};

    constexpr unsigned int NUM_THREADS_PER_BLOCK{BN * BM / (TN * TM)};
    static_assert(BN % TN == 0U); static_assert(BM % TM == 0U);
    static_assert(NUM_THREADS_PER_BLOCK % BK == 0U);
    static_assert(NUM_THREADS_PER_BLOCK % BN == 0U);
    static_assert(BN * BK % NUM_THREADS_PER_BLOCK == 0U);
    static_assert(BK * BM % NUM_THREADS_PER_BLOCK == 0U);

    dim3 const block_dim{NUM_THREADS_PER_BLOCK, 1U, 1U};
    dim3 const grid_dim{(static_cast<unsigned int>(N) + BN - 1U) / BN,
                        (static_cast<unsigned int>(M) + BM - 1U) / BM, 1U};
    gemm_v05_vectorized<T, BN, BM, BK, TN, TM>
        <<<grid_dim, block_dim, 0U, stream>>>(
            M, N, K, *alpha, A, lda, B, ldb, *beta, C, ldc);
    CHECK_LAST_CUDA_ERROR();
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

:::{admonition} Bug
:class: bug

A small bug: the kernel reads C before it checks the row. `MN_vec_cache` is loaded from C for every row of the block tile, and only the write is inside `if (MN_row_idx < M && MN_col_idx < N)`. When `M` isn't a multiple of `BM`, the threads whose rows are past `M` read past the end of C. With `M = 120` and `BM = 128`, rows `120` to `127` are read.

The results are still right, because the write is checked and the values read are thrown away. The only fault is the out-of-range read. His v06 swaps the two steps, reading C inside the check, which fixes it.

Found by Claude.
:::

:::{admonition} My question
:class: my-q plain

**Why is the A tile transposed in shared memory, but not the B tile?**

So that each thread can load its A values into registers in **vectors of `NE_PER_VEC = 4` values rather than one at a time**.

1. A thread computes a `TM × TN` tile of C. In one `BK_iter`, that takes a **column piece of A** (`TM` values) times a **row piece of B** (`TN` values), all at the same position along K.
2. A vector load reads values that are next to each other in memory. Each tile is stored row by row, so a vector load only runs **across a row**.
3. B's piece already lies along a row, so it can be loaded in vectors as it is. A's piece runs down a column, so its values are `BK` apart. Storing the A tile on its side, as `BKBM_shared`, turns that column piece into a row piece.

With the sizes here, `TM = TN = 8`, this is what each thread loads from shared memory in one `BK_iter`:

| | A | B | Total |
|---|---|---|---|
| **Not transposed** | 8 single loads | 2 vector loads | 10 |
| **Transposed** | 2 vector loads | 2 vector loads | 4 |

That saving matters because these loads sit in the innermost part of the kernel. Every thread repeats them in every `BK_iter`.

Only the **copy in shared memory** is transposed. A itself stays as it was in global memory, and the maths doesn't change. The thread multiplies the same values, it just finds them in a different place.
:::

:::{admonition} My question
:class: my-q plain

**Why does the load helper transpose the A tile after performing vectorized loads? Doesn't the transpose destroy the vectorization?**

No. The transpose does **not** destroy the vectorization. The vectorized loads have already occurred before the transpose takes place.

The load helper first performs vectorized global-memory loads for both tiles. A and B are both stored in row-major order in global memory, so each thread loads `NE_PER_VEC` consecutive elements with a single vectorized load.

- **For the B tile**, no transpose is required. The loaded vector goes straight into `BKBN_shared`, so both the global-memory load and the shared-memory store are vectorized.
- **For the A tile**, the global-memory load is vectorized in the same way, and only the **store** changes. Instead of storing the vector into a row of `BMBK_shared`, each lane is written into its transposed position within `BKBM_shared`. Those positions are in different rows, so they take `NE_PER_VEC` separate stores.

It is helpful to think of the transpose as changing the **layout** of the shared tile. The elements are not "de-vectorized", they are rearranged so that a different dimension becomes contiguous. The contiguous storage is still there. Only **which direction** is contiguous has changed:

- **Before**, the contiguous dimension of `BMBK_shared` is `BK`. The `TM` values that a thread needs form a **column strip**, which can't be loaded from shared memory into registers as vectors.
- **After**, the contiguous dimension of `BKBM_shared` is `BM`. The same `TM` values form a **row strip**, so they can.

It is a good trade, because each element of A is stored in shared memory once but loaded from there by `BN / TN` threads.
:::

:::{admonition} My question
:class: my-q plain

**Why is the number of loads performed by each thread determined by `A_load_idx < (BM * NV_PER_BK + cuda_block_size - 1U) / cuda_block_size` for A and `B_load_idx < (BK * NV_PER_BN + cuda_block_size - 1U) / cuda_block_size` for B?**

Because each thread cooperatively loads **vectors**, not scalar elements. Therefore, the total work is measured in **vector loads**, and the number of iterations is simply: **(total vectors in the tile) ÷ (threads in the block), rounded up.**

For the A tile, the total number of vectors is `BM * NV_PER_BK` because there are `BM` rows, and each row contains `NV_PER_BK` vector positions.

Therefore, the number of vector-load rounds per thread is: `(BM * NV_PER_BK + cuda_block_size - 1U) / cuda_block_size`. Likewise, for the B tile, there are `BK` rows and `NV_PER_BN` vector positions per row, giving a total of `BK * NV_PER_BN` vectors. Hence each thread performs: `(BK * NV_PER_BN + cuda_block_size - 1U) / cuda_block_size` load rounds.

The addition of `cuda_block_size - 1U` implements **ceiling division**, ensuring that enough rounds are performed even when the number of vectors is not an exact multiple of the number of threads. The launch code uses `BM = BN = 128`, `BK = 16` and `TM = TN = 8`, with `4` values in a vector. So the A tile has `BM * NV_PER_BK = 128 * 4 = 512` vectors and the B tile has `BK * NV_PER_BN = 16 * 32 = 512`. Each thread computes `TM × TN = 8 × 8` outputs, so the block has `(128 / 8) * (128 / 8) = 256` threads, and each one does two rounds for each tile. Thread `101` loads vectors `101` and `357` of each.

```{image} load-rounds.svg
:alt: The A tile is 128 rows of 4 vectors and the B tile is 16 rows of 32 vectors. In round 1 the 256 threads load vectors 0 to 255 of each tile, which are the top half. In round 2 they load vectors 256 to 511, the bottom half. Thread 101 loads vectors 101 and 357. Zoomed in, vector 101 of A is columns 4 to 7 of row 25.
:width: 520px
```

For example, if a tile contains `300` vectors and the block contains `256` threads, then: `ceil(300 / 256) = (300 + 256 - 1) / 256 = 2`. Thus every thread executes **two** load rounds. During the second round, only the remaining valid vectors are loaded, while the out-of-range work items are discarded by the subsequent bounds checks.

**Without vectors, the real A tile would take eight rounds, not two.** It is `128 * 16 = 2,048` single values, and `2,048 / 256 = 8`. That is what the 2D thread tiling kernel further down does. Either way, each thread copies `8` values from each tile. The vectors only change how many loads that takes: `2` loads of `4` values instead of `8` loads of one.

```{image} loads-with-vectors.svg
:alt: Two copies of the same A tile. Without vectors, thread 101 does 8 rounds and loads one value in each, because the tile is 2,048 values for 256 threads. With vectors it does 2 rounds and loads 4 values in each, because the tile is 512 vectors.
:width: 520px
```
:::

:::{admonition} My question
:class: my-q plain

**Why does the transposed vectorized GEMM kernel require compile-time divisibility checks for `BK`, `BN`, `BM`, `TN`, and `TM`?**

Each compile-time check guarantees that one of the vectorized memory operations can partition its contiguous dimension into complete vectors of `NE_PER_VEC` elements.

- `static_assert(BK % NE_PER_VEC == 0U);` ensures that the **A global-memory tile load** can partition each row of the `BM × BK` tile into contiguous vectors. With `BK = 14`, a row would split as `4 + 4 + 4 + 2`, and this loader has no way to load the last two elements. The dot-product reduction doesn't need this check, because it goes through K one position at a time.
- `static_assert(BN % NE_PER_VEC == 0U);` ensures that the **B global-memory tile load** can partition each row of the `BK × BN` tile into contiguous vectors.
- `static_assert(BM * sizeof(T) % sizeof(VECTOR_TYPE) == 0U);`, in the loader, is the same rule for `BM`. After the transpose, each row of `BKBM_shared[BK][BM]` holds `BM` values, so this ensures that each row is a whole number of vectors. The row splits into `BM / TM` slices of `TM` values. Each thread needs one slice, and its values sit side by side, so they can be loaded into `TM_reg_cache` as vectors.
- `static_assert(TN % NE_PER_VEC == 0U);` ensures that each thread's register tile `TN_reg_cache` contains an integer number of vectors when loading from `BKBN_shared`. The results are also written to C in vectors along `TN`.
- `static_assert(TM % NE_PER_VEC == 0U);` ensures that each thread's register tile `TM_reg_cache` contains an integer number of vectors when loading from `BKBM_shared`.

Therefore, the transposed kernel is designed so that **every contiguous memory access can, in principle, be vectorized.** The transpose changes the contiguous access direction for A from **`BK`** to **`BM`**, which is why the additional requirement on `BM` appears in the transposed implementation.
:::

:::{admonition} My question
:class: my-q plain

**Why is the A register-cache load vectorized using `NV_PER_TM` instead of `NV_PER_BK`?**

Because the A tile has already been transposed into `BKBM_shared`, we refer to each fixed `BK_iter` as selecting one **row** of the transposed shared-memory tile. However, each thread does **not** load the entire row, which holds `BM` values. Instead, it loads only the `TM` values that belong to its own output tile.

For each `BK_iter`, the thread loads: `BKBM_shared[BK_iter][cuda_block_row_idx + 0]`  through `BKBM_shared[BK_iter][cuda_block_row_idx + TM - 1]`  into `TM_reg_cache`. Since the thread loads exactly `TM` contiguous elements, the number of vector loads required is: `NV_PER_TM = TM / NE_PER_VEC`. Thread `101`, for example, loads columns `48` to `55` of the row as two vectors, `48` to `51` and `52` to `55`. The row has `128 / 8 = 16` such slices.

```{image} register-vectors.svg
:alt: BKBM_shared has 16 rows of 128 values, cut into 16 slices of 8 columns. BK_iter goes down the rows. Thread 101 reads columns 48 to 55 in every row. At BK_iter 3 it loads them as two vectors, 48 to 51 and 52 to 55, into TM_reg_cache. Threads 96 to 111 all read this slice.
:width: 520px
```

The rest of the row belongs to other threads. It splits into `BM / TM` slices, and each slice is loaded by the `BN / TN` threads whose output tiles sit on those rows of C.

`NV_PER_BK` counts in the wrong direction. Picture `BKBM_shared` as `BK` rows of `BM` values. `BK_iter` goes **down** the rows, one at a time, and in each row the thread reads **across** its own slice. So the number of vector loads is how many vectors fit across that slice, which is `NV_PER_TM`. `NV_PER_BK` counts vectors along K, and K now runs down the rows. It belongs to the loader, which reads the original A tile from global memory, where K runs across.
:::

## Implementation with 2D Block Tiling and 2D Thread Tiling

<details class="toggle">
<summary>Loader: <code>load_data_to_shared_memory</code></summary>

Lei Mao's original: [`cuda_gemm_utils.cuh`](https://github.com/leimao/CUDA-GEMM-Optimization/blob/747e49b418bca18557581969c78333443055fd43/include/cuda_gemm_utils.cuh#L8-L97)

```cuda
template <typename T, size_t BN, size_t BM, size_t BK, size_t NUM_THREADS,
          size_t BLOCK_TILE_SKEW_SIZE_X = 0U,
          size_t BLOCK_TILE_SKEW_SIZE_K = 0U>
__device__ void load_data_to_shared_memory(
    T const* A, size_t lda, T const* B, size_t ldb,
    T BMBK_shared[BM][BK + BLOCK_TILE_SKEW_SIZE_K],
    T BKBN_shared[BK][BN + BLOCK_TILE_SKEW_SIZE_X],
    size_t NK_iter, size_t cuda_block_linear_thread_idx,
    size_t M, size_t N, size_t K)
{
    // Load data from A on DRAM to BMBK_shared on shared memory.
#pragma unroll
  // unroll is useful when there is register tiling, not too many lines
    for (size_t load_idx{0U};
         load_idx < (BM * BK + NUM_THREADS - 1U) / NUM_THREADS; ++load_idx) {
        // Counts how many loads (of an input elem) a thread performs before
        //   the tile is loaded
        // When the number of input elements in a tile exceeds the number of
        //   threads, it is necessary to write a loop or access the input array
        //   more than once for each thread. The thread doesn't run perpetually.
        //   The threads are spawned in parallel, that's automated. But it is
        //   wrong to assume that threads keep running its function body until
        //   all elems in the tile are loaded.
        size_t const BMBK_row_idx{
            (cuda_block_linear_thread_idx + load_idx * NUM_THREADS) / BK};
        size_t const BMBK_col_idx{
            (cuda_block_linear_thread_idx + load_idx * NUM_THREADS) % BK};
        size_t const MK_row_idx{blockIdx.y * BM + BMBK_row_idx};
        size_t const MK_col_idx{NK_iter * BK + BMBK_col_idx};

        // These boundary checks might slow down the kernel to some extent.
        // But they guarantee the correctness of the kernel for all
        // different GEMM configurations.
        T val{static_cast<T>(0)};
        if (MK_row_idx < M && MK_col_idx < K) {
            val = A[MK_row_idx * lda + MK_col_idx];
        }
        // This if will slow down the kernel.
        // Add static asserts from the host code to guarantee this if is
        // always true.
        static_assert(BK * BM % NUM_THREADS == 0U);
        // if (BMBK_row_idx < BM &&
        //     BMBK_col_idx < BK)
        // {
        //     BMBK_shared[BMBK_row_idx]
        //                [BMBK_col_idx] = val;
        // }
        BMBK_shared[BMBK_row_idx][BMBK_col_idx] = val;
    }
    // Load data from B on DRAM to BKBN_shared on shared memory.
#pragma unroll
    for (size_t load_idx{0U};
         load_idx < (BK * BN + NUM_THREADS - 1U) / NUM_THREADS; ++load_idx) {
        size_t const BKBN_row_idx{
            (cuda_block_linear_thread_idx + load_idx * NUM_THREADS) / BN};
        size_t const BKBN_col_idx{
            (cuda_block_linear_thread_idx + load_idx * NUM_THREADS) % BN};
        size_t const KN_row_idx{NK_iter * BK + BKBN_row_idx};
        size_t const KN_col_idx{blockIdx.x * BN + BKBN_col_idx};

        // These boundary checks might slow down the kernel to some extent.
        // But they guarantee the correctness of the kernel for all
        // different GEMM configurations.
        T val{static_cast<T>(0)};
        if (KN_row_idx < K && KN_col_idx < N) {
            val = B[KN_row_idx * ldb + KN_col_idx];
        }
        // This if will slow down the kernel.
        // Add static asserts from the host code to guarantee this if is
        // always true.
        static_assert(BN * BK % NUM_THREADS == 0U);
        // if (BKBN_row_idx < BK &&
        //     BKBN_col_idx < BN)
        // {
        //     BKBN_shared[BKBN_row_idx]
        //                [BKBN_col_idx] = val;
        // }
        BKBN_shared[BKBN_row_idx][BKBN_col_idx] = val;
    }
}
```

</details>

<details class="toggle">
<summary>Main code: <code>gemm_v04</code></summary>

Lei Mao's original: [`04_2d_block_tiling_2d_thread_tiling.cu`](https://github.com/leimao/CUDA-GEMM-Optimization/blob/747e49b418bca18557581969c78333443055fd43/src/04_2d_block_tiling_2d_thread_tiling.cu#L9-L179)

```cuda
#include <cuda_fp16.h>

#include "cuda_gemm.hpp"
#include "cuda_gemm_utils.cuh"
#include "cuda_gemm_utils.hpp"

// GEMM kernel v04.
// Coalesced reads and writes from global memory.
// Each thread computes a TM × TN register tile of C.
template <typename T, size_t BN, size_t BM, size_t BK, size_t TN, size_t TM>
__global__ void gemm_v04(
    size_t M, size_t N, size_t K, T alpha, T const* A, size_t lda,
    T const* B, size_t ldb, T beta, T* C, size_t ldc)
{
    size_t const cuda_block_linear_thread_idx{
        threadIdx.y * blockDim.x + threadIdx.x};

    __shared__ T BMBK_shared[BM][BK];
    __shared__ T BKBN_shared[BK][BN];
    T TMTN_acc[TM][TN] = {static_cast<T>(0)};
    T TM_reg_cache[TM] = {static_cast<T>(0)};
    T TN_reg_cache[TN] = {static_cast<T>(0)};

    size_t const NK{(K + BK - 1) / BK};
    for (size_t NK_iter{0U}; NK_iter < NK; ++NK_iter) {
        load_data_to_shared_memory<T, BN, BM, BK, BN * BM / (TN * TM)>(
            A, lda, B, ldb, BMBK_shared, BKBN_shared, NK_iter,
            cuda_block_linear_thread_idx, M, N, K);
        __syncthreads();
#pragma unroll
        for (size_t BK_iter{0U}; BK_iter < BK; ++BK_iter) {
#pragma unroll
            for (size_t TM_iter{0U}; TM_iter < TM; ++TM_iter) {
                TM_reg_cache[TM_iter] = BMBK_shared
                    [cuda_block_linear_thread_idx / (BN / TN) * TM + TM_iter]
                    [BK_iter];
            }
#pragma unroll
            for (size_t TN_iter{0U}; TN_iter < TN; ++TN_iter) {
                TN_reg_cache[TN_iter] = BKBN_shared
                    [BK_iter]
                    [cuda_block_linear_thread_idx % (BN / TN) * TN + TN_iter];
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
                blockIdx.y*BM +
                cuda_block_linear_thread_idx / (BN/TN) * TM +
                TM_iter};

            size_t const MN_col_idx{
                blockIdx.x*BN +
                cuda_block_linear_thread_idx % (BN/TN) * TN +
                TN_iter};

            if (MN_row_idx < M && MN_col_idx < N) {
                C[MN_row_idx * ldc + MN_col_idx] =
                    alpha * TMTN_acc[TM_iter][TN_iter] +
                    beta * C[MN_row_idx * ldc + MN_col_idx];
            }
        }
    }
}

template <typename T>
void launch_gemm_kernel_v04(
    size_t M, size_t N, size_t K, T const* alpha, T const* A, size_t lda,
    T const* B, size_t ldb, T const* beta, T* C, size_t ldc,
    cudaStream_t stream)
{
    // Block tile:
    //
    // A: BM × BK
    // B: BK × BN
    // C: BM × BN
    constexpr unsigned int BN{128U}; constexpr unsigned int BM{128U};
    constexpr unsigned int BK{16U};
    // Each thread computes a TM × TN tile of C.
    constexpr unsigned int TN{8U}; constexpr unsigned int TM{8U};
    constexpr unsigned int NUM_THREADS_PER_BLOCK{BN * BM / (TN * TM)};
    static_assert(BN % TN == 0U); static_assert(BM % TM == 0U);
    static_assert(NUM_THREADS_PER_BLOCK % BK == 0U);
    static_assert(NUM_THREADS_PER_BLOCK % BN == 0U);
    static_assert(BN * BK % NUM_THREADS_PER_BLOCK == 0U);
    static_assert(BK * BM % NUM_THREADS_PER_BLOCK == 0U);

    dim3 const cuda_block{NUM_THREADS_PER_BLOCK, 1U, 1U};
    dim3 const cuda_grid{(static_cast<unsigned int>(N) + BN - 1U) / BN,
                         (static_cast<unsigned int>(M) + BM - 1U) / BM, 1U};
    gemm_v04<T, BN, BM, BK, TN, TM><<<cuda_grid, cuda_block, 0U, stream>>>(
        M, N, K, *alpha, A, lda, B, ldb, *beta, C, ldc);
    CHECK_LAST_CUDA_ERROR();
}
```

</details>

:::{admonition} My question
:class: my-q plain

**As `BK_iter` and `NK_iter` advance, why does a thread continue computing the same `TM × TN` output tile instead of moving to a different part of the output matrix?**

The thread's output tile is fixed because its row and column coordinates depend only on `cuda_block_linear_thread_idx`, `TM_iter`, and `TN_iter`. These expressions do **not** depend on `BK_iter` or `NK_iter`. Instead, the K loops determine **which K coordinate is currently contributing** to the dot products. As `BK_iter` advances, the thread moves across the current `BK` columns of A and the corresponding `BK` rows of B, adding the next scalar products to the **same** `TM × TN` register tile. When `NK_iter` advances, the next `BK`-wide K tile is loaded into shared memory, and accumulation continues into the same output tile until the full dot products are complete. Thread `101`, for example, computes rows `48` to `55` and columns `40` to `47` of its block's tile, at every `BK_iter` and every `NK_iter`.

```{image} fixed-output.svg
:alt: Four K tiles of A, side by side, and four of B, one below the other. NK_iter moves across A and down B, and BK_iter takes 16 steps inside each K tile. Thread 101 always uses rows 48 to 55 of A and columns 40 to 47 of B, and always adds to the same 8 by 8 outputs of C.
:width: 520px
```
:::

:::{admonition} My question
:class: my-q plain

**Why are there two K loops (`NK_iter` and `BK_iter`)? Why not simply have a single loop over `BK_iter` from `0` to `K-1`?**

Mathematically, a single loop over the K dimension would produce exactly the same dot products. However, this means that every iteration must fetch the required values of `A[row][k]` and `B[k][col]` directly from global memory. Since each value of A is reused across many output columns, and each value of B is reused across many output rows, the same global memory locations would be loaded repeatedly by different threads.

Instead, the K dimension is partitioned into `BK`-wide tiles. For each `NK_iter`, a `BM × BK` tile of A and a `BK × BN` tile of B are cooperatively loaded **once** from global memory into shared memory. The inner `BK_iter` loop then reuses those cached values to compute all partial dot products for the current K tile before loading the next one. This produces the same mathematical computation while dramatically reducing global memory traffic through shared-memory reuse. With `BK = 16` and `K = 4096`, `NK_iter` runs 256 times. Each time, a thread copies `8` values of A and `8` of B from global memory. It then reads `16 * (8 + 8) = 256` values from shared memory, which other threads mostly copied there. In this kernel, each value is its own 32-bit load instruction, so for each K tile a thread executes `16` global loads and `256` shared loads. The vectorized kernel moves the same number of values with 128-bit `int4` loads, each holding four `float`s. That takes `2 + 2 = 4` global loads and `16 * (2 + 2) = 64` shared loads.

```{image} copied-and-used.svg
:alt: One K tile. Thread 101 copies 8 single values of the A tile, 16 rows apart in column 5, and 8 single values of the B tile, 2 rows apart in column 101. It then uses rows 48 to 55 of A and columns 40 to 47 of B, which is 256 values, to compute its 8 by 8 outputs.
:width: 520px
```
:::

:::{admonition} My question
:class: my-q plain

**How can the indexing expressions for `BMBK_shared` and `BKBN_shared` be derived from the thread-to-output mapping?**

Each thread owns a `TM × TN` output tile, not a single output element. Therefore, the `cuda_block_linear_thread_idx` cannot correspond directly to an output element—it must correspond to a **thread tile**. Since there are `TM × TN` times more output elements than threads, each thread is responsible for a contiguous tile of output elements.

The thread tiles form a grid of `BM / TM` rows × `BN / TN` columns. Dividing by `BN / TN` removes the thread-tile column from the linear thread index, leaving the **thread-tile row** `cuda_block_linear_thread_idx / (BN / TN)`. Multiplying by `TM` converts this thread-tile row into the starting row within `BMBK_shared` (equivalently, the starting row of the thread's output tile), because each thread tile spans `TM` consecutive rows: `cuda_block_linear_thread_idx / (BN / TN) * TM`. Finally, `TM_iter` selects one of the `TM` rows within that thread tile: `BMBK_shared[cuda_block_linear_thread_idx / (BN / TN) * TM + TM_iter][BK_iter]`.

The same reasoning applies horizontally. Taking the remainder gives the thread-tile column: `cuda_block_linear_thread_idx % (BN / TN)`. Multiplying by `TN` converts it to the starting column within `BKBN_shared`, and `TN_iter` selects one of the `TN` columns: `BKBN_shared[BK_iter][cuda_block_linear_thread_idx % (BN / TN) * TN + TN_iter]`. Thus, both indexing expressions follow directly from the fact that `cuda_block_linear_thread_idx` indexes **thread tiles**, while each thread tile spans `TM × TN` output elements. For thread `101`, `BN / TN = 128 / 8 = 16`. Its thread tile is in row `101 / 16 = 6` and column `101 % 16 = 5`, so its rows start at `6 * 8 = 48` and its columns at `5 * 8 = 40`.

```{image} thread-to-tile.svg
:alt: C is a grid of 16 by 16 thread tiles, numbered row by row. Thread 101 is in row 6, which holds threads 96 to 111, and column 5. That gives rows 48 to 55 of A and columns 40 to 47 of B.
:width: 520px
```
:::

:::{admonition} My question
:class: my-q plain

**Why does the kernel use `ldc` when writing the result instead of simply indexing with `N`?**

The output matrix `C` is stored as a one-dimensional array in memory, so the two-dimensional indices `(MN_row_idx, MN_col_idx)` must be converted into a linear memory address. The expression: `C[MN_row_idx * ldc + MN_col_idx]` computes the address of element `(MN_row_idx, MN_col_idx)`, where `ldc` is the **leading dimension** (the stride between the start of consecutive rows in memory).

Although `ldc` is often equal to `N`, it is not required to be. BLAS libraries allow matrices to have padding or to represent submatrices of larger arrays, in which case the physical row length in memory differs from the logical number of columns. For example, C can have `N = 4092` columns with each row padded to `4096` values. Then `ldc = 4096`, and row 1 starts at position `4096`, not `4092`.

```{image} ldc-padding.svg
:alt: C has 4092 columns, and each row is padded to 4096 values. In memory, row 1 starts at position 4096, which is 1 times ldc. Position 4092, which is 1 times N, is in the padding of row 0.
:width: 520px
```

Therefore, `ldc` is used instead of `N` so the kernel correctly indexes the output matrix regardless of how it is laid out in memory. If `ldc == N`, then `C[MN_row_idx * ldc + MN_col_idx]` is equivalent to indexing `C[MN_row_idx][MN_col_idx]` in a row-major two-dimensional array.
:::

:::{admonition} My question
:class: my-q plain

**Advanced Q. Suppose two tiled GEMM kernels compute identical results. One updates each accumulator once per K tile, while the other updates each accumulator once per `BK_iter` within the K tile. Explain why both kernels still compute the same `BK`-length partial dot product. What aspect of the loop structure causes the difference in how the computation is exposed?**

The two kernels are mathematically identical. The difference lies only in **the granularity at which the reduction over the K dimension is exposed**.

In every tiled GEMM algorithm, one complete `BK` tile **ultimately** contributes the same `BK`-length partial dot product to each output element. So after a K tile has been completely processed, every implementation has added the same sum to each accumulator. (In floating point the last bits can differ, because the additions happen in a different order.)

Both kernels loop over the K tiles in the same way. That is the outer loop, `NK_iter`. What differs is what happens **inside** one K tile:

- **The first kernel** treats the `BK` tile as a single reduction. It works out the whole `BK`-length sum and adds it to the accumulator once.
- **A 2D register-tiled kernel** works at a finer granularity. It loops over each position in the tile (`BK_iter = 0 ... BK - 1`), and at each one, every accumulator receives exactly one scalar contribution:

`TMTN_acc[TM_iter][TN_iter] += TM_reg_cache[TM_iter] * TN_reg_cache[TN_iter]`

After all `BK` iterations, these `BK` contributions add up to the same `BK`-length partial dot product. 2D register tiling only makes them visible one by one, because it is structured as a sequence of `TM × TN` outer-product updates, one for each `BK_iter`.
:::

### Kernel Invariants

:::{admonition} My question
:class: my-q plain

**Can an output element receive contributions from more than one thread?**

No. Each output element belongs to exactly one thread. That thread accumulates every contribution across all `NK_iter` and `BK_iter` iterations before writing the final result to global memory.
:::

:::{admonition} My question
:class: my-q plain

**Why can each thread accumulate its output entirely in registers without using atomics?**

Because every output element is owned exclusively by a single thread. All contributions across every `NK_iter` and `BK_iter` iteration are accumulated by that thread alone. Since no other thread updates the same output element, the running sum can remain entirely in registers until the final value is written once to global memory.
:::

## Implementation with 2D Block Tiling and 1D Thread Tiling

<details class="toggle">
<summary>Loader: <code>load_data_to_shared_memory</code></summary>

Lei Mao's original: [`cuda_gemm_utils.cuh`](https://github.com/leimao/CUDA-GEMM-Optimization/blob/747e49b418bca18557581969c78333443055fd43/include/cuda_gemm_utils.cuh#L8-L97)

```cuda
template <typename T, size_t BN, size_t BM, size_t BK, size_t NUM_THREADS,
          size_t BLOCK_TILE_SKEW_SIZE_X = 0U,
          size_t BLOCK_TILE_SKEW_SIZE_K = 0U>
__device__ void load_data_to_shared_memory(
    T const* A, size_t lda, T const* B, size_t ldb,
    T BMBK_shared[BM][BK + BLOCK_TILE_SKEW_SIZE_K],
    T BKBN_shared[BK][BN + BLOCK_TILE_SKEW_SIZE_X],
    size_t NK_iter, size_t cuda_block_linear_thread_idx,
    size_t M, size_t N, size_t K)
{
    // Load data from A on DRAM to BMBK_shared on shared memory.
#pragma unroll
  // unroll is useful when there is register tiling, not too many lines
    for (size_t load_idx{0U};
         load_idx < (BM * BK + NUM_THREADS - 1U) / NUM_THREADS; ++load_idx) {
        // Counts how many loads (of an input elem) a thread performs before
        //   the tile is loaded
        // When the number of input elements in a tile exceeds the number of
        //   threads, it is necessary to write a loop or access the input array
        //   more than once for each thread. The thread doesn't run perpetually.
        //   The threads are spawned in parallel, that's automated. But it is
        //   wrong to assume that threads keep running its function body until
        //   all elems in the tile are loaded.
        size_t const BMBK_row_idx{
            (cuda_block_linear_thread_idx + load_idx * NUM_THREADS) / BK};
        size_t const BMBK_col_idx{
            (cuda_block_linear_thread_idx + load_idx * NUM_THREADS) % BK};
        size_t const MK_row_idx{blockIdx.y * BM + BMBK_row_idx};
        size_t const MK_col_idx{NK_iter * BK + BMBK_col_idx};

        // These boundary checks might slow down the kernel to some extent.
        // But they guarantee the correctness of the kernel for all
        // different GEMM configurations.
        T val{static_cast<T>(0)};
        if (MK_row_idx < M && MK_col_idx < K) {
            val = A[MK_row_idx * lda + MK_col_idx];
        }
        // This if will slow down the kernel.
        // Add static asserts from the host code to guarantee this if is
        // always true.
        static_assert(BK * BM % NUM_THREADS == 0U);
        // if (BMBK_row_idx < BM &&
        //     BMBK_col_idx < BK)
        // {
        //     BMBK_shared[BMBK_row_idx]
        //                [BMBK_col_idx] = val;
        // }
        BMBK_shared[BMBK_row_idx][BMBK_col_idx] = val;
    }
    // Load data from B on DRAM to BKBN_shared on shared memory.
#pragma unroll
    for (size_t load_idx{0U};
         load_idx < (BK * BN + NUM_THREADS - 1U) / NUM_THREADS; ++load_idx) {
        size_t const BKBN_row_idx{
            (cuda_block_linear_thread_idx + load_idx * NUM_THREADS) / BN};
        size_t const BKBN_col_idx{
            (cuda_block_linear_thread_idx + load_idx * NUM_THREADS) % BN};
        size_t const KN_row_idx{NK_iter * BK + BKBN_row_idx};
        size_t const KN_col_idx{blockIdx.x * BN + BKBN_col_idx};

        // These boundary checks might slow down the kernel to some extent.
        // But they guarantee the correctness of the kernel for all
        // different GEMM configurations.
        T val{static_cast<T>(0)};
        if (KN_row_idx < K && KN_col_idx < N) {
            val = B[KN_row_idx * ldb + KN_col_idx];
        }
        // This if will slow down the kernel.
        // Add static asserts from the host code to guarantee this if is
        // always true.
        static_assert(BN * BK % NUM_THREADS == 0U);
        // if (BKBN_row_idx < BK &&
        //     BKBN_col_idx < BN)
        // {
        //     BKBN_shared[BKBN_row_idx]
        //                [BKBN_col_idx] = val;
        // }
        BKBN_shared[BKBN_row_idx][BKBN_col_idx] = val;
    }
}
```

</details>

<details class="toggle">
<summary>Main code: <code>gemm_v03</code></summary>

Lei Mao's original: [`03_2d_block_tiling_1d_thread_tiling.cu`](https://github.com/leimao/CUDA-GEMM-Optimization/blob/747e49b418bca18557581969c78333443055fd43/src/03_2d_block_tiling_1d_thread_tiling.cu#L9-L124)

```cuda
#include <cuda_fp16.h>

#include "cuda_gemm.hpp"
#include "cuda_gemm_utils.cuh"
#include "cuda_gemm_utils.hpp"

// GEMM kernel v03.
// Coalesced read and write from global memory.
template <typename T, size_t BN, size_t BM, size_t BK, size_t TM>
__global__ void gemm_v03(
    size_t M, size_t N, size_t K, T alpha, T const* A, size_t lda,
    T const* B, size_t ldb, T beta, T* C, size_t ldc)
{
    size_t const cuda_block_linear_thread_idx{
        threadIdx.y * blockDim.x + threadIdx.x};

    __shared__ T BMBK_shared[BM][BK];
    __shared__ T BKBN_shared[BK][BN];
    size_t const NK{(K + BK - 1) / BK};
    // Each thread computes a vertical TM × 1 tile of C.
    T TMTN_acc[TM] = {static_cast<T>(0)};

    for (size_t NK_iter{0U}; NK_iter < NK; ++NK_iter) {
        load_data_to_shared_memory<T, BN, BM, BK, BN * BM / TM>(
            A, lda, B, ldb, BMBK_shared, BKBN_shared, NK_iter,
            cuda_block_linear_thread_idx, M, N, K);
        __syncthreads();
#pragma unroll
        for (size_t BK_iter{0U}; BK_iter < BK; ++BK_iter) {
            // Cache one B value in a register and reuse it across TM outputs.
            T const b_reg{
                BKBN_shared[BK_iter][cuda_block_linear_thread_idx % BN]};
#pragma unroll
            for (size_t TM_iter{0U}; TM_iter < TM; ++TM_iter) {
                T const a_reg{BMBK_shared
                    [cuda_block_linear_thread_idx / BN * TM + TM_iter]
                    [BK_iter]};
                TMTN_acc[TM_iter] += a_reg * b_reg;
            }
        }
        __syncthreads();
    }

    // Write results to global memory.
#pragma unroll
    for (size_t TM_iter{0U}; TM_iter < TM; ++TM_iter) {
        size_t const MN_row_idx{
            blockIdx.y * BM +
            cuda_block_linear_thread_idx / BN * TM +
            TM_iter};
        size_t const MN_col_idx{
            blockIdx.x * BN +
            cuda_block_linear_thread_idx % BN};

        if (MN_row_idx < M && MN_col_idx < N) {
            C[MN_row_idx * ldc + MN_col_idx] =
                alpha * TMTN_acc[TM_iter] +
                beta * C[MN_row_idx * ldc + MN_col_idx];
        }
    }
}

template <typename T>
void launch_gemm_kernel_v03(
    size_t M, size_t N, size_t K, T const* alpha, T const* A, size_t lda,
    T const* B, size_t ldb, T const* beta, T* C, size_t ldc,
    cudaStream_t stream)
{
    // Block-level GEMM tile:
    //
    // A: BM × BK
    // B: BK × BN
    // C: BM × BN
    constexpr unsigned int BN{64U}; constexpr unsigned int BM{64U};
    constexpr unsigned int BK{8U};
    // Each thread computes a TM × 1 register tile of C.
    constexpr unsigned int TM{8U};
    constexpr unsigned int NUM_THREADS_PER_BLOCK{BN * BM / TM};
    static_assert(BM % TM == 0U);
    static_assert(NUM_THREADS_PER_BLOCK % BK == 0U);
    static_assert(NUM_THREADS_PER_BLOCK % BN == 0U);

    dim3 const cuda_block{NUM_THREADS_PER_BLOCK, 1U, 1U};
    dim3 const cuda_grid{(static_cast<unsigned int>(N) + BN - 1U) / BN,
                         (static_cast<unsigned int>(M) + BM - 1U) / BM, 1U};
    gemm_v03<T, BN, BM, BK, TM><<<cuda_grid, cuda_block, 0U, stream>>>(
        M, N, K, *alpha, A, lda, B, ldb, *beta, C, ldc);
    CHECK_LAST_CUDA_ERROR();
}
```

</details>

:::{admonition} My question
:class: my-q plain

**What does one thread do in 1D register tiling?**

Take thread `101`, with the sizes here: a `64 × 64` output tile, `BK = 8` and `TM = 8`, which makes 512 threads. For each K tile, it does three things:

1. **It helps to load the tiles.** Each tile has `64 * 8 = 512` values, so each of the 512 threads copies one value of A and one of B from global memory into shared memory.
2. **It waits for the others.** After that it can read both tiles in full, not just the two values it copied.
3. **It computes its register tile**, which is `8 × 1` outputs: rows `8` to `15` of column `37`. For that it needs `8 × BK` values of A and `BK × 1` values of B.

```{image} register-tile.svg
:alt: Thread 101 in one block tile. Its register tile is rows 8 to 15 of column 37 of C. It uses rows 8 to 15 of the A tile, which is 8 by BK values, and column 37 of the B tile, which is BK by 1 values. Zoomed in, BK_iter goes across the piece of A and down the piece of B. At BK_iter 3, each of the 8 outputs adds A[row][3] times B[3][37].
:width: 520px
```

Each `BK_iter` moves one step **across** that piece of A and one step **down** that column of B. At `BK_iter = 3`, for example, the thread loads `A[8][3]` to `A[15][3]` and `B[3][37]` from shared memory into registers, and adds one product to each of its eight running sums: `C[8][37] += A[8][3] * B[3][37]`, and so on down to `C[15][37] += A[15][3] * B[3][37]`.

`B[3][37]` is loaded **once and used eight times**. With one output per thread, eight different threads would each have to load it. That saving is what register tiling gains. (This is the outer-product view of GEMM: each `BK_iter` multiplies a column piece of A by one value of B, and adds one term of the dot product to every output.)

**The key insight:** register tiling increases **data reuse from shared memory and registers**, not **global-memory traffic**. One cooperative load of the input tiles is reused to compute many output elements.

It does cut global-memory loads indirectly, by making room for a **bigger block tile**. With one output per thread, a `64 × 64` tile would need `4,096` threads, but a block can have at most `1,024`. With `8` outputs per thread, it needs only `512`. A tile twice as wide and twice as tall means half as many blocks in each direction, so each value of A and B is loaded half as many times as with the `32 × 32` tiles of 2D block tiling.

```{image} loads-bigger-tile.svg
:alt: With N = 128, C is 4 blocks across with 32 by 32 block tiles, so each value of A is loaded 4 times. With 64 by 64 block tiles it is 2 blocks across, so each value of A is loaded twice. The bigger tile needs only 512 threads, because each one computes 8 outputs.
:width: 520px
```
:::

:::{admonition} My question
:class: my-q plain

**If register tiling reduces the number of threads by 8×, how are all the input tiles still loaded into shared memory?**

The number of inputs that must be loaded is much smaller than the number of outputs being computed. For each K tile, the block cooperatively loads a **64 × 8 A tile (512 elements)** and an **8 × 64 B tile (512 elements)** into shared memory. The kernel has 512 threads so each thread can load 1 element of A and 1 element of B from global memory into shared memory.

The block then uses those shared-memory tiles to compute 64 × 64 = 4096 output elements.

The key is that input values are reused across many outputs. Register tiling reduces the number of threads responsible for the outputs, but it does not require proportionally more global-memory traffic.
:::

:::{admonition} My question
:class: my-q plain

**What is a sensible design order when developing a register-tiled GEMM kernel?**

A natural design progression is:
1. **Choose the output tile size** (e.g., a `64 × 64` tile of `C`).
2. **Determine the corresponding input tile sizes**, which are fixed by matrix multiplication once `BK` is chosen (e.g., with `BK = 8`, `A: 64 × 8`, `B: 8 × 64`).
3. **Choose the number of threads** so they can cooperatively load the input tiles efficiently into shared memory (e.g., 512 threads, one for each of the `64 * 8 = 512` elements of a tile).
4. **Choose the register tile size**, deciding how much of the output tile each thread computes (e.g., an `8 × 1` register tile per thread). The number of threads already fixes its area, `64 * 64 / 512 = 8` outputs, so only its shape is left to choose.

The register tile size is therefore chosen **after** the output tile, input tile, and thread mapping have been established. It is an optimization that improves reuse of the shared-memory tiles, rather than something that determines the tile geometry itself. The exact per-thread output tile (e.g., `8 × 1`) is a design choice chosen to balance register usage, occupancy, and computation efficiency.
:::

:::{admonition} My question
:class: my-q plain

**At first glance, 1D register tiling seems confusing because the code fixes one `b_reg` and updates several outputs. Is it actually performing a different computation from ordinary tiled matrix multiplication?**

No. It is performing exactly the same computation. Each output element is still computed as a row-column dot product: `C[row][col] += A[row][k]*B[k][col]`. The outer `NK_iter` loop advances through successive `BK`-wide tiles of the K dimension, while the inner `BK_iter` loop computes the scalar products for that tile.

Conceptually, the computation is identical to ordinary tiled GEMM without register tiling:
1. Load the next `BM × BK` and `BK × BN` shared tiles.
2. Compute the partial dot products for every owned output using the current K tile.
3. Advance to the next K tile.
4. Continue accumulating into the same output registers until the dot products are complete.

The only difference introduced by **1D register tiling** is that each thread owns **eight vertically adjacent output elements** instead of one. Consequently, each thread maintains **eight accumulators (`TMTN_acc`),** the row index is adjusted using `TM_iter`,  and the same scalar multiplication is simply performed for **eight rows at a time**.

The mathematical algorithm is unchanged—the register tiling only changes **how the work is assigned to threads and how the row indices are generated**, not the dot-product computation itself.
:::

## Implementation with 2D Block Tiling

<details class="toggle">
<summary>Loader: <code>load_data_to_shared_memory</code></summary>

Lei Mao's original: [`cuda_gemm_utils.cuh`](https://github.com/leimao/CUDA-GEMM-Optimization/blob/747e49b418bca18557581969c78333443055fd43/include/cuda_gemm_utils.cuh#L8-L97)

```cuda
template <typename T, size_t BN, size_t BM, size_t BK, size_t NUM_THREADS,
          size_t BLOCK_TILE_SKEW_SIZE_X = 0U,
          size_t BLOCK_TILE_SKEW_SIZE_K = 0U>
__device__ void load_data_to_shared_memory(
    T const* A, size_t lda, T const* B, size_t ldb,
    T BMBK_shared[BM][BK + BLOCK_TILE_SKEW_SIZE_K],
    T BKBN_shared[BK][BN + BLOCK_TILE_SKEW_SIZE_X],
    size_t NK_iter, size_t cuda_block_linear_thread_idx,
    size_t M, size_t N, size_t K)
{
    // Load data from A on DRAM to BMBK_shared on shared memory.
#pragma unroll
  // unroll is useful when there is register tiling, not too many lines
    for (size_t load_idx{0U};
         load_idx < (BM * BK + NUM_THREADS - 1U) / NUM_THREADS; ++load_idx) {
        // Counts how many loads (of an input elem) a thread performs before
        //   the tile is loaded
        // When the number of input elements in a tile exceeds the number of
        //   threads, it is necessary to write a loop or access the input array
        //   more than once for each thread. The thread doesn't run perpetually.
        //   The threads are spawned in parallel, that's automated. But it is
        //   wrong to assume that threads keep running its function body until
        //   all elems in the tile are loaded.
        size_t const BMBK_row_idx{
            (cuda_block_linear_thread_idx + load_idx * NUM_THREADS) / BK};
        size_t const BMBK_col_idx{
            (cuda_block_linear_thread_idx + load_idx * NUM_THREADS) % BK};
        size_t const MK_row_idx{blockIdx.y * BM + BMBK_row_idx};
        size_t const MK_col_idx{NK_iter * BK + BMBK_col_idx};

        // These boundary checks might slow down the kernel to some extent.
        // But they guarantee the correctness of the kernel for all
        // different GEMM configurations.
        T val{static_cast<T>(0)};
        if (MK_row_idx < M && MK_col_idx < K) {
            val = A[MK_row_idx * lda + MK_col_idx];
        }
        // This if will slow down the kernel.
        // Add static asserts from the host code to guarantee this if is
        // always true.
        static_assert(BK * BM % NUM_THREADS == 0U);
        // if (BMBK_row_idx < BM &&
        //     BMBK_col_idx < BK)
        // {
        //     BMBK_shared[BMBK_row_idx]
        //                [BMBK_col_idx] = val;
        // }
        BMBK_shared[BMBK_row_idx][BMBK_col_idx] = val;
    }
    // Load data from B on DRAM to BKBN_shared on shared memory.
#pragma unroll
    for (size_t load_idx{0U};
         load_idx < (BK * BN + NUM_THREADS - 1U) / NUM_THREADS; ++load_idx) {
        size_t const BKBN_row_idx{
            (cuda_block_linear_thread_idx + load_idx * NUM_THREADS) / BN};
        size_t const BKBN_col_idx{
            (cuda_block_linear_thread_idx + load_idx * NUM_THREADS) % BN};
        size_t const KN_row_idx{NK_iter * BK + BKBN_row_idx};
        size_t const KN_col_idx{blockIdx.x * BN + BKBN_col_idx};

        // These boundary checks might slow down the kernel to some extent.
        // But they guarantee the correctness of the kernel for all
        // different GEMM configurations.
        T val{static_cast<T>(0)};
        if (KN_row_idx < K && KN_col_idx < N) {
            val = B[KN_row_idx * ldb + KN_col_idx];
        }
        // This if will slow down the kernel.
        // Add static asserts from the host code to guarantee this if is
        // always true.
        static_assert(BN * BK % NUM_THREADS == 0U);
        // if (BKBN_row_idx < BK &&
        //     BKBN_col_idx < BN)
        // {
        //     BKBN_shared[BKBN_row_idx]
        //                [BKBN_col_idx] = val;
        // }
        BKBN_shared[BKBN_row_idx][BKBN_col_idx] = val;
    }
}
```

</details>

<details class="toggle">
<summary>Main code: <code>gemm_v02</code></summary>

Lei Mao's original: [`02_2d_block_tiling.cu`](https://github.com/leimao/CUDA-GEMM-Optimization/blob/747e49b418bca18557581969c78333443055fd43/src/02_2d_block_tiling.cu#L9-L92)

```cuda
template <typename T, size_t BN, size_t BM, size_t BK>
__global__ void gemm_v02(
    size_t M, size_t N, size_t K, T alpha, T const* A, size_t lda,
    T const* B, size_t ldb, T beta, T* C, size_t ldc)
{
    // Avoid using blockDim.x * blockDim.y as the number of threads per block.
    // Because it is a runtime constant and the compiler cannot optimize the
    // loop unrolling based on that.
    // Use a compile time constant instead.
    constexpr size_t NUM_THREADS{BN * BM};
    size_t const cuda_block_linear_thread_idx{
        threadIdx.y * blockDim.x + threadIdx.x};
    // Linear position of the thread in its own block,
    // not the whole output matrix

    // Compute the row and column of C that this thread is responsible for.
    size_t const MN_col_idx{blockIdx.x * blockDim.x + threadIdx.x};
    size_t const MN_row_idx{blockIdx.y * blockDim.y + threadIdx.y};

    // Cache a tile of A and B in shared memory for data reuse.
    __shared__ T BMBK_shared[BM][BK];
    __shared__ T BKBN_shared[BK][BN];
    // Ceiling count of number of tiles along the shared dimensions
    size_t const NK{(K + BK - 1) / BK};

    T sum{static_cast<T>(0)};
    for (size_t NK_iter{0U}; NK_iter < NK; ++NK_iter) {
        // Loads cooperatively
        load_data_to_shared_memory<T, BN, BM, BK, NUM_THREADS>(
            A, lda, B, ldb, BMBK_shared, BKBN_shared,
            NK_iter, cuda_block_linear_thread_idx, M, N, K);
        __syncthreads();
#pragma unroll
        for (size_t BK_iter{0U}; BK_iter < BK; ++BK_iter) {
            // Doing this results in 2 TOPS.
            // Suppose blockDim.x = blockDim.y = 32.
            // Effectively, for a warp, in one iteration, we read the value from
            // BMBK_shared at the same location on the shared memory
            // resulting in a broadcast, we also read 32 values that have no
            // bank conflicts from BKBN_shared. Even with that, all the
            // values have to be read from the shared memory and consequence is
            // the shared memory instruction runs very intensively just to
            // compute a small number of values using simple arithmetic
            // instructions, which is not efficient.

            // Computes a partial dot product for the output element
            // indexed by the thread
            sum += BMBK_shared[threadIdx.y][BK_iter] *
                   BKBN_shared[BK_iter][threadIdx.x];
        }
        __syncthreads();
    }
    if (MN_row_idx < M && MN_col_idx < N) {
        C[MN_row_idx * ldc + MN_col_idx] =
            alpha * sum + beta * C[MN_row_idx * ldc + MN_col_idx];
    }
}

template <typename T>
void launch_gemm_kernel_v02(
    size_t M, size_t N, size_t K, T const* alpha, T const* A, size_t lda,
    T const* B, size_t ldb, T const* beta, T* C, size_t ldc,
    cudaStream_t stream)
{
    // Feel free to play with the block tile sizes.
    // The algorithm correctness should always be guaranteed.
    constexpr unsigned int BN{32U}; constexpr unsigned int BM{32U};
    constexpr unsigned int BK{32U};
    constexpr unsigned int NUM_THREADS{BN * BM};
    static_assert(BK * BM % NUM_THREADS == 0U);
    static_assert(BN * BK % NUM_THREADS == 0U);
    dim3 const block_dim{BN, BM, 1U};
    dim3 const grid_dim{
        (static_cast<unsigned int>(N) + block_dim.x - 1U) / block_dim.x,
        (static_cast<unsigned int>(M) + block_dim.y - 1U) / block_dim.y, 1U};
    gemm_v02<T, BN, BM, BK><<<grid_dim, block_dim, 0U, stream>>>(
        M, N, K, *alpha, A, lda, B, ldb, *beta, C, ldc);
    CHECK_LAST_CUDA_ERROR();
}
```

</details>

:::{admonition} My question
:class: my-q plain

**When considering the first cooperative loading phase (`NK_iter = 0`) across all CUDA thread blocks executing in parallel, which regions of matrices $A$ and $B$ are loaded? Describe the answer geometrically.**

During the first tile iteration (`NK_iter = 0`), each CUDA thread block loads the A and B tiles required to compute its assigned output tile. Consequently, the distinct A tiles loaded by the entire grid collectively cover **every row tile of A** but only the **first tile column along the shared K dimension**. Similarly, the distinct B tiles loaded cover **every column tile of B** but only the **first tile row along the shared K dimension**. Ignoring the final partial-tile boundary case, the first cooperative loading phase therefore accesses exactly the **leftmost `1 / NK` of A** and the **topmost `1 / NK` of B**, where `NK` is the number of tiles along the reduction dimension.

**Following one output shows why.** Take the output in the bottom-right corner of C. Over the whole run, it is the dot product of the **bottom row** of A and the **rightmost column** of B. The K tiles cut that long dot product into `NK` pieces, and the first phase computes only the first piece, `k = 0` to `BK - 1`. With `4096 × 4096` matrices and the `BK = 32` here, that is `C[4095][4095]`, and its first piece is `k = 0` to `31`.

- In A, `k` counts the **columns**, so the first piece is the **left end** of the bottom row: `A[4095][0]` to `A[4095][31]`.
- In B, `k` counts the **rows**, so the first piece is the **top end** of the rightmost column: `B[0][4095]` to `B[31][4095]`.

```{image} first-k-tile.svg
:alt: A at the bottom left, B at the top right and C at the bottom right, each cut into four by four tiles. The output in the bottom-right corner of C uses the left end of the bottom row of A and the top end of the rightmost column of B. The leftmost tile column of A and the topmost tile row of B are shaded as the regions loaded in the first phase.
:width: 504px
```

So two separate things decide which elements an output uses in each phase:

- **Where the output sits in C** picks the row of A and the column of B.
- **The K tile** picks how far along that row and how far down that column. It is the same for every output.

That is why even the bottom-right output starts at the left edge of A and the top edge of B, like every other output. It only reaches the bottom-right corners of A and B with the last K tile, `k = 4064` to `4095`.
:::

:::{admonition} My question
:class: my-q plain

**How many times is each accessed input element loaded from global memory during a single cooperative loading phase, and how many loads are performed in total?**

The key distinction is that **cooperation eliminates redundancy within a CUDA thread block, whereas CUDA's execution model necessarily introduces redundancy across thread blocks**.

Within a single CUDA thread block, cooperative loading is non-overlapping: each thread is assigned a unique element of the current A and B tiles, so every tile element is loaded exactly once from global memory into shared memory.

Across neighbouring CUDA thread blocks, however, the situation differs because shared memory is private to each block. Blocks computing adjacent output tiles cannot reuse one another's shared-memory tiles, so they independently reload many of the same input elements.

For a fixed tile of A, every block with the same `blockIdx.y` but a different `blockIdx.x` independently loads that tile. Since there are `NB_PER_N` output tiles in the horizontal direction, **every accessed element of A is loaded `NB_PER_N` times**.

Similarly, for a fixed tile of B, every block with the same `blockIdx.x` but a different `blockIdx.y` independently loads that tile. Since there are `NB_PER_M` output tiles in the vertical direction, **every accessed element of B is loaded `NB_PER_M` times**.

The duplication factor is determined by the number of output tiles in the **perpendicular** direction, not by the number of tiles along the shared K dimension.

Therefore, the total number of global-memory loads performed during the first cooperative loading phase is `M * BK * NB_PER_N + N * BK * NB_PER_M`.

This expression counts the **actual** global-memory loads performed by all CUDA thread blocks during a single K-tile iteration, including the unavoidable duplication arising from CUDA's block-local shared-memory model. It should be distinguished from the **distinct** elements accessed, which comprise only the leftmost `1 / NK` of A and the topmost `1 / NK` of B. Although hardware caches may reduce the resulting DRAM traffic, each block logically performs its own independent global-memory loads.

With `4096 × 4096` matrices and the `32 × 32 × 32` tiles here, `NB_PER_M` and `NB_PER_N` (`grid_dim.y` and `grid_dim.x` in the launcher) are both `128`. That makes about 33.6 million actual loads for only 262,144 distinct elements.

That is one phase. Over all `NK` phases, the total is `M * N * K * (1/BN + 1/BM)` loads. The naive kernels load one value of A and one of B for every `k` of every output, which makes `2 * M * N * K`. With `32 × 32` tiles, `1/32 + 1/32 = 1/16`, so **block tiling makes 32 times fewer global-memory loads**: about 4.3 billion instead of 137 billion. `BK` has cancelled out, so what counts is the size of the output tile.

```{image} loads-block-tiling.svg
:alt: With N = 128, the naive kernel has one thread for each output in a row of C, so 128 threads each load the same value of A. With 32 by 32 block tiles there are 4 blocks across, so the value is loaded 4 times, which is 32 times fewer.
:width: 520px
```

**With vectors, the total is 4 times smaller.** Each element is still loaded `NB_PER_N` or `NB_PER_M` times, because that depends only on the number of blocks. But one load now fetches `NE_PER_VEC = 4` values, so both totals are divided by `NE_PER_VEC`. With the same `32 × 32 × 32` tiles, that would be about 8.4 million loads in the first phase instead of 33.6 million, and 1.1 billion over all the phases instead of 4.3 billion. The same values are still copied, so this saves loads, not data.

```{image} loads-block-tiling-vectors.svg
:alt: Four values of A that are side by side, and the 4 blocks across C that need them. With one value per load, that is 4 values times 4 blocks, which is 16 loads. With one vector per load, it is 1 vector times 4 blocks, which is 4 loads.
:width: 520px
```

Putting it all together, with `4096 × 4096` matrices and each kernel's own tile sizes:

| Kernel | Each element is loaded | Values loaded in total | Loads in total | Compared with naive |
|---|---|---|---|---|
| Naive | 4,096 times | 137 billion | 137 billion | |
| 2D block tiling, `32 × 32` | 128 times | 4.3 billion | 4.3 billion | 32 times fewer |
| 1D thread tiling, `64 × 64` | 64 times | 2.1 billion | 2.1 billion | 64 times fewer |
| 2D thread tiling, `128 × 128` | 32 times | 1.1 billion | 1.1 billion | 128 times fewer |
| Vectorized, `128 × 128` | 32 times | 1.1 billion | **0.27 billion** | **512 times fewer** |

The bigger block tiles bring down the number of values. The vectors only bring down the number of loads.
:::

:::{admonition} My question
:class: my-q plain

**If a thread loads multiple elements into shared memory, does it also compute multiple output elements? How are the loading and computation phases related?**

No. The shared-memory loading phase and the output computation phase serve two distinct purposes, even though they are executed by the same CUDA threads. The helper function `load_data_to_shared_memory(...)` does **not** create new threads or modify the thread-to-output mapping. Instead, it temporarily assigns each thread the role of **cooperatively loading** one or more elements from global memory into the shared-memory tiles. When the number of elements in the A or B tiles exceeds the number of threads in the block, each thread simply performs multiple loads (typically by iterating over `load_idx`) until the entire tile has been populated.

Once all threads have finished loading and synchronize using `__syncthreads()`, the loading phase ends. Each thread then resumes its original role as a **compute thread**, calculating the partial dot product for the single output element assigned by its `threadIdx` and `blockIdx`. Consequently, **a thread loads elements for the whole block, not just for its own output element**. Thread `101`, for example, computes the output in row `3`, column `5` of its block. For that it needs 32 values of A and 32 of B in each K tile, but it copies only one of each itself. How many it copies depends only on the size of the tiles and the number of threads sharing the work. A thread may cooperatively load many input values on behalf of the block while still computing exactly one output element. The shared-memory loading routine should therefore be viewed as a cooperative preprocessing stage that prepares data for computation, rather than as part of the thread-to-output mapping.

```{image} load-then-compute.svg
:alt: First, thread 101 copies one value of the A tile and one of the B tile, both at row 3, column 5. The other 1,023 threads copy the rest. Then it reads all 32 values in row 3 of A and all 32 in column 5 of B from shared memory, and computes its one output, row 3, column 5 of C.
:width: 520px
```
:::

:::{admonition} My question
:class: my-q plain

**When the number of elements in an A tile exceeds the number of threads in a CUDA block, how are the additional loads distributed among the threads? Does the loader assign the "right-hand extension" of the tile to specific threads?**

No. The loader does **not** assign loads based on the geometric layout of the tile. Instead, it first **flattens the A tile into a row-major 1D sequence** and partitions that sequence into consecutive chunks of `NUM_THREADS` elements. During loading round `load_idx`, thread `t` is assigned the flattened tile element `linear_tile_idx=t+load_idx*NUM_THREADS` which is then converted back into a `(row, column)` coordinate within the A tile. Consequently, if the tile contains an exact multiple of `NUM_THREADS` elements, every thread performs the same number of loads. If the final chunk is incomplete (in the general case with boundary checks), only the first `remaining_elements` threads perform an additional valid load, while the remaining threads store nothing in that loading round. With the `32 × 32` tile here there is a single round, and thread `101` loads element `101` of the A tile, which is row `101 / 32 = 3`, column `101 % 32 = 5`. Thus, extra loads are assigned according to **row-major linear order**, not according to the visual right-hand extension of the tile.

**The number of cooperative loads each thread performs increases linearly with the K-tile size.** If the tile had fewer values than the block has threads, the spare threads would get a row past the end of the tile. The check that would make them skip the store is commented out, because it slows the kernel down. The `static_assert` replaces it by refusing to compile those sizes.

```{image} load-order.svg
:alt: The A tile is filled row by row. With BK = 32, threads 0 to 31 load row 0, and thread 101 loads row 3, column 5. With BK = 64 there are two rounds. The first fills rows 0 to 15 and the second rows 16 to 31, and thread 101 loads row 1 and row 17, both at column 37. With BK = 16, threads 0 to 511 fill the tile, and threads 512 to 1023 would get rows 32 to 63, past its end.
:width: 520px
```
:::

:::{admonition} My question
:class: my-q plain

**Suppose the tile dimensions along the non-shared matrix dimensions do not match the output tile dimensions (for example, the A tile has fewer or more than `BM` rows, or the B tile has fewer or more than `BN` columns). How would you modify the thread-to-tile index mapping to correctly load the shared-memory tiles?**

The question is based on a false premise. There is **no alternative thread-to-tile mapping** that can correct such a mismatch, because the input tile dimensions along the non-shared matrix dimensions are determined by the mathematics of matrix multiplication, not by the indexing scheme.

For an output tile of dimensions `BM × BN`, the corresponding input tiles must have dimensions `BM × BK` for A and `BK × BN` for B. The A tile must span exactly the same rows as the output tile, while the B tile must span exactly the same columns as the output tile. Otherwise, the input tiles would either omit values required to compute the output tile or include values belonging to neighbouring output tiles. Consequently, **no modification of the thread indices can compensate for an incorrectly sized matrix tile**.

The only flexibility lies in **how the output tile is partitioned among the CUDA threads**. For example, the per-thread tile size need not evenly divide `BM` or `BN`; a partially filled thread tile can be handled using boundary checks. However, **the matrix tiles themselves must always align with the output tile along the non-shared dimensions**, since this alignment is a mathematical property of tiled matrix multiplication rather than an implementation choice.
:::

## Naive Implementation with Coalesced Memory Access

<details class="toggle">
<summary>Main code: <code>gemm_v01</code></summary>

Lei Mao's original: [`01_coalesced_global_memory_access.cu`](https://github.com/leimao/CUDA-GEMM-Optimization/blob/747e49b418bca18557581969c78333443055fd43/src/01_coalesced_global_memory_access.cu#L8-L30)

```cuda
template <typename T>
__global__ void gemm_v01(
    size_t M, size_t N, size_t K, T alpha, T const* A, size_t lda,
    T const* B, size_t ldb, T beta, T* C, size_t ldc)
{
    // Compute the row and column of C that this thread is responsible for.
    size_t const MN_col_idx{blockIdx.x * blockDim.x + threadIdx.x};
    size_t const MN_row_idx{blockIdx.y * blockDim.y + threadIdx.y};

    // Each thread compute
    // C[MN_row_idx, MN_col_idx] =
    // alpha * A[MN_row_idx, :] * B[:, MN_col_idx] +
    // beta * C[MN_row_idx, MN_col_idx].
    if (MN_row_idx < M && MN_col_idx < N) {
        T sum{static_cast<T>(0)};
        for (size_t k_idx{0U}; k_idx < K; ++k_idx) {
            sum += A[MN_row_idx * lda + k_idx] * B[k_idx * ldb + MN_col_idx];
        }
        C[MN_row_idx * ldc + MN_col_idx] =
            alpha * sum + beta * C[MN_row_idx * ldc + MN_col_idx];
    }
}
```

</details>

To fix the memory coalescing in [the non-coalesced version](#naive-implementation-with-non-coalesced-memory-access), simply swap what the fastest thread index, `threadIdx.x`, picks: the column instead of the row.

```{image} warp-coalesced.svg
:alt: One warp at the same k, in the coalesced kernel. Its 32 threads share one value of A, read 32 values in one row of B, and write 32 outputs in one row of C. In memory, the 32 values of B are side by side.
:width: 520px
```

## Naive Implementation with Non-Coalesced Memory Access

<details class="toggle">
<summary>Main code: <code>gemm_v00</code></summary>

Lei Mao's original: [`00_non_coalesced_global_memory_access.cu`](https://github.com/leimao/CUDA-GEMM-Optimization/blob/747e49b418bca18557581969c78333443055fd43/src/00_non_coalesced_global_memory_access.cu)

```cuda
#include <cuda_fp16.h>

#include "cuda_gemm.hpp"
#include "cuda_gemm_utils.hpp"

// GEMM kernel v00.
// Non-coalesced read and write from global memory.
template <typename T>
__global__ void gemm_v00(
    size_t M, size_t N, size_t K, T alpha, T const* A, size_t lda,
    T const* B, size_t ldb, T beta, T* C, size_t ldc)
{
    // Index of the output element
    size_t const MN_row_idx{blockIdx.x * blockDim.x + threadIdx.x};
    size_t const MN_col_idx{blockIdx.y * blockDim.y + threadIdx.y};

    // Check if the current thread updates an output element
    // that is within range
    // Grid dims are ceilings, so there are threads that aren't active
    if (MN_row_idx < M && MN_col_idx < N) {
        T sum{static_cast<T>(0)}; // static_cast<T> avoids any ambiguity
        // lda, ldb  are the strides of matrix A, B respectively
        // ldc is the output stride of matrix C
        for (size_t k_idx{0U}; k_idx < K; ++k_idx) {
            sum += A[MN_row_idx * lda + k_idx] * B[k_idx * ldb + MN_col_idx];
        }
        C[MN_row_idx * ldc + MN_col_idx] =
            alpha * sum + beta * C[MN_row_idx * ldc + MN_col_idx];
    }
}

template <typename T>
void launch_gemm_kernel_v00(
    size_t M, size_t N, size_t K, T const* alpha, T const* A, size_t lda,
    T const* B, size_t ldb, T const* beta, T* C, size_t ldc,
    cudaStream_t stream)
{
    dim3 const block_dim{32U, 32U, 1U};
    dim3 const grid_dim{
        (static_cast<unsigned int>(M) + block_dim.x - 1U) / block_dim.x,
        (static_cast<unsigned int>(N) + block_dim.y - 1U) / block_dim.y, 1U};
    gemm_v00<T><<<grid_dim, block_dim, 0U, stream>>>(
        M, N, K, *alpha, A, lda, B, ldb, *beta, C, ldc);
    CHECK_LAST_CUDA_ERROR();
}

// Explicit instantiation.
template void launch_gemm_kernel_v00<float>(
    size_t M, size_t N, size_t K, float const* alpha, float const* A,
    size_t lda, float const* B, size_t ldb, float const* beta, float* C,
    size_t ldc, cudaStream_t stream);
template void launch_gemm_kernel_v00<double>(
    size_t M, size_t N, size_t K, double const* alpha, double const* A,
    size_t lda, double const* B, size_t ldb, double const* beta, double* C,
    size_t ldc, cudaStream_t stream);
template void launch_gemm_kernel_v00<__half>(
    size_t M, size_t N, size_t K, __half const* alpha, __half const* A,
    size_t lda, __half const* B, size_t ldb, __half const* beta, __half* C,
    size_t ldc, cudaStream_t stream);
```

</details>

“The major problem with this implementation is that `threadIdx.x`, the fastest-changing thread index within a warp, is mapped to the matrix row rather than the column. Consequently, threads in the same warp access different rows of `A` and `C` while keeping the column fixed. Since the matrices use row-major storage, these addresses are separated by the leading dimension and are therefore non-consecutive and poorly coalesced. By contrast, every thread in the warp reads the same element of `B` during each iteration, producing a broadcast access that is not negatively affected by this mapping.” (ChatGPT)

Accesses to A are not memory coalesced, nor are accesses to C. This is because `threadIdx.x` is the fastest changing dimension, and this indexes rows. So threads in a warp access elements in the same column of memory, as opposed to row, hence the accesses aren’t contiguous. The accesses to B are constantly requesting the same memory address per column of output.

```{image} warp-non-coalesced.svg
:alt: One warp at the same k, in the non-coalesced kernel. Its 32 threads read 32 values in one column of A, share one value of B, and write 32 outputs in one column of C. In memory, the values of A are lda values apart.
:width: 520px
```
