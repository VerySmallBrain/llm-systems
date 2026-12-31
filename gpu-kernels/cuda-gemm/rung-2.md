# Implementation with 2D Block Tiling

Article: Lei Mao, [CUDA Matrix Multiplication Optimization](https://leimao.github.io/article/CUDA-Matrix-Multiplication-Optimization/).

Lei Mao's [`02_2d_block_tiling.cu`](https://github.com/leimao/CUDA-GEMM-Optimization/blob/747e49b418bca18557581969c78333443055fd43/src/02_2d_block_tiling.cu#L9-L91) and its loader, `load_data_from_global_memory_to_shared_memory` in [`cuda_gemm_utils.cuh`](https://github.com/leimao/CUDA-GEMM-Optimization/blob/747e49b418bca18557581969c78333443055fd43/include/cuda_gemm_utils.cuh#L8-L97), here named `load_data_to_shared_memory`, with comments from the notes. Article section: [Implementation with 2D Block Tiling](https://leimao.github.io/article/CUDA-Matrix-Multiplication-Optimization/#Implementation-with-2D-Block-Tiling).

The code on this page is from [CUDA-GEMM-Optimization](https://github.com/leimao/CUDA-GEMM-Optimization) at commit `747e49b`, copyright (c) 2023 Lei Mao, used under its [MIT licence](https://github.com/VerySmallBrain/llm-systems/blob/main/LICENSE-leimao).

```cuda
template <typename T, size_t BLOCK_TILE_SIZE_X, size_t BLOCK_TILE_SIZE_Y,
          size_t BLOCK_TILE_SIZE_K, size_t NUM_THREADS, size_t BLOCK_TILE_SKEW_SIZE_X = 0U, size_t BLOCK_TILE_SKEW_SIZE_K = 0U>
__device__ void load_data_to_shared_memory(T const* A, size_t lda,
                                           T const* B, size_t ldb,
                                           T A_thread_block_tile[BLOCK_TILE_SIZE_Y][BLOCK_TILE_SIZE_K + BLOCK_TILE_SKEW_SIZE_K],
                                           T B_thread_block_tile[BLOCK_TILE_SIZE_K][BLOCK_TILE_SIZE_X + BLOCK_TILE_SKEW_SIZE_X],
                                           size_t thread_block_tile_idx,
                                           size_t thread_linear_idx,
                                           size_t m, size_t n,
                                           size_t k)
{
    // Load data from A on DRAM to A_thread_block_tile on shared memory.
#pragma unroll
  // unroll is useful when there is register tiling, not too many lines
    for (size_t load_idx{0U};
         load_idx <
         (BLOCK_TILE_SIZE_Y * BLOCK_TILE_SIZE_K + NUM_THREADS - 1U) /
             NUM_THREADS;
         ++load_idx)
    // Counts how many loads (of an input elem) a thread performs before the tile is loaded
    // When the number of input elements in a tile exceeds the number of threads,
    //   it is necessary to write a loop or access the input array more than once
    //   for each thread. The thread doesn't run perpetually.
    //   The threads are spawned in parallel, that's automated. But it is wrong to
    //   assume that threads keep running its function body until all elems in the tile
    //   are loaded.
    {
        size_t const A_thread_block_tile_row_idx{
            (thread_linear_idx + load_idx * NUM_THREADS) /
            BLOCK_TILE_SIZE_K};
        size_t const A_thread_block_tile_col_idx{
            (thread_linear_idx + load_idx * NUM_THREADS) %
            BLOCK_TILE_SIZE_K};
        size_t const A_row_idx{blockIdx.y * BLOCK_TILE_SIZE_Y +
                               A_thread_block_tile_row_idx};
        size_t const A_col_idx{thread_block_tile_idx * BLOCK_TILE_SIZE_K +
                               A_thread_block_tile_col_idx};

        // These boundary checks might slow down the kernel to some extent.
        // But they guarantee the correctness of the kernel for all
        // different GEMM configurations.
        T val{static_cast<T>(0)};
        if (A_row_idx < m && A_col_idx < k)
        {
            val = A[A_row_idx * lda + A_col_idx];
        }
        // This if will slow down the kernel.
        // Add static asserts from the host code to guarantee this if is
        // always true.
        static_assert(BLOCK_TILE_SIZE_K * BLOCK_TILE_SIZE_Y % NUM_THREADS ==
                      0U);
        // if (A_thread_block_tile_row_idx < BLOCK_TILE_SIZE_Y &&
        //     A_thread_block_tile_col_idx < BLOCK_TILE_SIZE_K)
        // {
        //     A_thread_block_tile[A_thread_block_tile_row_idx]
        //                        [A_thread_block_tile_col_idx] = val;
        // }
        A_thread_block_tile[A_thread_block_tile_row_idx]
                           [A_thread_block_tile_col_idx] = val;
    }
// Load data from B on DRAM to B_thread_block_tile on shared memory.
#pragma unroll
    for (size_t load_idx{0U};
         load_idx <
         (BLOCK_TILE_SIZE_K * BLOCK_TILE_SIZE_X + NUM_THREADS - 1U) /
             NUM_THREADS;
         ++load_idx)
    {
        size_t const B_thread_block_tile_row_idx{
            (thread_linear_idx + load_idx * NUM_THREADS) /
            BLOCK_TILE_SIZE_X};
        size_t const B_thread_block_tile_col_idx{
            (thread_linear_idx + load_idx * NUM_THREADS) %
            BLOCK_TILE_SIZE_X};
        size_t const B_row_idx{thread_block_tile_idx * BLOCK_TILE_SIZE_K +
                               B_thread_block_tile_row_idx};
        size_t const B_col_idx{blockIdx.x * BLOCK_TILE_SIZE_X +
                               B_thread_block_tile_col_idx};

        // These boundary checks might slow down the kernel to some extent.
        // But they guarantee the correctness of the kernel for all
        // different GEMM configurations.
        T val{static_cast<T>(0)};
        if (B_row_idx < k && B_col_idx < n)
        {
            val = B[B_row_idx * ldb + B_col_idx];
        }
        // This if will slow down the kernel.
        // Add static asserts from the host code to guarantee this if is
        // always true.
        static_assert(BLOCK_TILE_SIZE_X * BLOCK_TILE_SIZE_K % NUM_THREADS ==
                      0U);
        // if (B_thread_block_tile_row_idx < BLOCK_TILE_SIZE_K &&
        //     B_thread_block_tile_col_idx < BLOCK_TILE_SIZE_X)
        // {
        //     B_thread_block_tile[B_thread_block_tile_row_idx]
        //                        [B_thread_block_tile_col_idx] = val;
        // }
        B_thread_block_tile[B_thread_block_tile_row_idx]
                           [B_thread_block_tile_col_idx] = val;
    }
}

template <typename T, size_t BLOCK_TILE_SIZE_X, size_t BLOCK_TILE_SIZE_Y,
          size_t BLOCK_TILE_SIZE_K>
__global__ void gemm_v02(size_t m, size_t n, size_t k, T alpha, T const* A,
                         size_t lda, T const* B, size_t ldb, T beta, T* C,
                         size_t ldc)
{
    // Avoid using blockDim.x * blockDim.y as the number of threads per block.
    // Because it is a runtime constant and the compiler cannot optimize the
    // loop unrolling based on that.
    // Use a compile time constant instead.
    constexpr size_t NUM_THREADS{BLOCK_TILE_SIZE_X * BLOCK_TILE_SIZE_Y};
    size_t const thread_linear_idx{threadIdx.y * blockDim.x + threadIdx.x};
    // Linear position of the thread in its own block, not the whole output matrix

    // Compute the row and column of C that this thread is responsible for.
    size_t const C_col_idx{blockIdx.x * blockDim.x + threadIdx.x};
    size_t const C_row_idx{blockIdx.y * blockDim.y + threadIdx.y};

    // Cache a tile of A and B in shared memory for data reuse.
    __shared__ T A_thread_block_tile[BLOCK_TILE_SIZE_Y][BLOCK_TILE_SIZE_K];
    __shared__ T B_thread_block_tile[BLOCK_TILE_SIZE_K][BLOCK_TILE_SIZE_X];

    // Ceiling count of number of tiles along the shared dimensions
    size_t const num_thread_block_tiles{(k + BLOCK_TILE_SIZE_K - 1) /
                                        BLOCK_TILE_SIZE_K};

    T sum{static_cast<T>(0)};
    for (size_t thread_block_tile_idx{0U};
         thread_block_tile_idx < num_thread_block_tiles;
         ++thread_block_tile_idx)
    {
        // Loads cooperatively
        load_data_to_shared_memory<T, BLOCK_TILE_SIZE_X, BLOCK_TILE_SIZE_Y,
                                   BLOCK_TILE_SIZE_K, NUM_THREADS>(
            A, lda, B, ldb, A_thread_block_tile, B_thread_block_tile,
            thread_block_tile_idx, thread_linear_idx, m, n, k);
        __syncthreads();

#pragma unroll
        for (size_t k_i{0U}; k_i < BLOCK_TILE_SIZE_K; ++k_i)
        {
            // Doing this results in 2 TOPS.
            // Suppose blockDim.x = blockDim.y = 32.
            // Effectively, for a warp, in one iteration, we read the value from
            // A_thread_block_tile at the same location on the shared memory
            // resulting in a broadcast, we also read 32 values that have no
            // bank conflicts from B_thread_block_tile. Even with that, all the
            // values have to be read from the shared memory and consequence is
            // the shared memory instruction runs very intensively just to
            // compute a small number of values using simple arithmetic
            // instructions, which is not efficient.

            // Computes a partial dot product for the output element indexed by the thread
            sum += A_thread_block_tile[threadIdx.y][k_i] *
                   B_thread_block_tile[k_i][threadIdx.x];
        }
        __syncthreads();
    }
    if (C_row_idx < m && C_col_idx < n)
    {
        C[C_row_idx * ldc + C_col_idx] =
            alpha * sum + beta * C[C_row_idx * ldc + C_col_idx];
    }
}

template <typename T>
void launch_gemm_kernel_v02(size_t m, size_t n, size_t k, T const* alpha,
                            T const* A, size_t lda, T const* B, size_t ldb,
                            T const* beta, T* C, size_t ldc,
                            cudaStream_t stream)
{
    // Feel free to play with the block tile sizes.
    // The algorithm correctness should always be guaranteed.
    constexpr unsigned int BLOCK_TILE_SIZE_X{32U};
    constexpr unsigned int BLOCK_TILE_SIZE_Y{32U};
    constexpr unsigned int BLOCK_TILE_SIZE_K{32U};
    constexpr unsigned int NUM_THREADS{BLOCK_TILE_SIZE_X * BLOCK_TILE_SIZE_Y};
    static_assert(BLOCK_TILE_SIZE_K * BLOCK_TILE_SIZE_Y % NUM_THREADS == 0U);
    static_assert(BLOCK_TILE_SIZE_X * BLOCK_TILE_SIZE_K % NUM_THREADS == 0U);
    dim3 const block_dim{BLOCK_TILE_SIZE_X, BLOCK_TILE_SIZE_Y, 1U};
    dim3 const grid_dim{
        (static_cast<unsigned int>(n) + block_dim.x - 1U) / block_dim.x,
        (static_cast<unsigned int>(m) + block_dim.y - 1U) / block_dim.y, 1U};
    gemm_v02<T, BLOCK_TILE_SIZE_X, BLOCK_TILE_SIZE_Y, BLOCK_TILE_SIZE_K>
        <<<grid_dim, block_dim, 0U, stream>>>(m, n, k, *alpha, A, lda, B, ldb,
                                              *beta, C, ldc);
    CHECK_LAST_CUDA_ERROR();
}
```

:::{admonition} My question
:class: my-q

**How does global-memory traffic differ within a single CUDA thread block compared with across multiple CUDA thread blocks during cooperative loading?**

The key distinction is that **cooperation eliminates redundancy within a CUDA thread block, whereas CUDA's execution model necessarily introduces redundancy across thread blocks**.

Within a single CUDA thread block, cooperative loading is non-overlapping: each thread is assigned a unique element of the current A and B tiles, so every tile element is loaded exactly once from global memory into shared memory. Consequently, there is no redundant loading within the block, and the threads cooperate to populate a single shared-memory copy of each input tile.

Across neighbouring CUDA thread blocks, however, the situation differs because shared memory is private to each block. Blocks computing adjacent output tiles cannot reuse one another's shared-memory tiles, so they independently reload many of the same input elements. Horizontally adjacent blocks reload the same A tile but different B tiles, while vertically adjacent blocks reload the same B tile but different A tiles. Therefore, **cooperation removes redundant loading only within a thread block; redundancy across thread blocks is an unavoidable consequence of CUDA's block-local shared-memory model**. Although hardware caches may reduce the resulting DRAM traffic, each block logically performs its own independent global-memory loads.
:::

:::{admonition} My question
:class: my-q

**When considering the first cooperative loading phase (`thread_block_tile_idx = 0`) across all CUDA thread blocks executing in parallel, which regions of matrices $A$ and $B$ are loaded? Describe the answer geometrically.**

During the first tile iteration (`thread_block_tile_idx = 0`), each CUDA thread block $(by,bx)$ loads the tiles $A_{by,0}$ and $B_{0,b_x}$ required to compute its assigned output tile. Consequently, the distinct $A$ tiles loaded by the entire grid are $A_{0,0},A_{1,0}, \ldots, A_{T_A-1,0}$ which collectively cover **every row tile of** $A$ but only the **first tile column along the shared $K$-dimension**. Similarly, the distinct B tiles loaded are $B_{0,0}, B_{0,1}, \ldots, B_{0,T_B-1}$ which cover **every column tile of** $B$ but only the **first tile row along the shared $K$-dimension**. Ignoring the final partial-tile boundary case, the first cooperative loading phase therefore accesses exactly the **leftmost $1/T_K$ of** $A$ and the **topmost $1/T_K$ of** $B$, where $T_K$ is the number of tiles along the reduction dimension.
:::

:::{admonition} My question
:class: my-q

**How many times is each accessed input element loaded from global memory during a single cooperative loading phase?**

Although the first cooperative loading phase accesses only the **leftmost $1/T_K$ of** $A$ and the **topmost $1/T_K$ of** $B$, these elements are **not** loaded only once. Because shared memory is private to each CUDA thread block, neighbouring blocks cannot reuse one another's shared-memory tiles.

For a fixed tile $A_{b_y,0}$, every block with the same `blockIdx.y` but a different `blockIdx.x` independently loads that tile. Since there are $T_B$ output tiles in the horizontal direction, **every accessed element of $A$ is loaded $T_B$ times**.

Similarly, for a fixed tile $B_{0,b_x}$, every block with the same `blockIdx.x` but a different `blockIdx.y` independently loads that tile. Since there are $T_A$ output tiles in the vertical direction, **every accessed element of $B$ is loaded $T_A$ times**.

The duplication factor is determined by the number of output tiles in the **perpendicular** direction, not by the number of tiles along the shared $K$-dimension.
:::

:::{admonition} My question
:class: my-q

**How many global-memory loads are performed in total during the first cooperative loading phase?**

During the first cooperative loading phase, the grid accesses the distinct regions consisting of $M \times B_K$ elements of $A$ and $N \times B_K$ elements of $B$, corresponding to the leftmost $1/T_K$ of $A$ and the topmost $1/T_K$ of $B$. However, each accessed element is independently loaded by multiple CUDA thread blocks because shared memory is private to each block.

Consequently, every accessed element of $A$ is loaded $T_B$ times, while every accessed element of $B$ is loaded $T_A$ times. Therefore, the total number of global-memory loads performed during the first cooperative loading phase is $M B_K T_B + N B_K T_A$.

This expression counts the **actual** global-memory loads performed by all CUDA thread blocks during a single $K$-tile iteration, including the unavoidable duplication arising from CUDA's block-local shared-memory model. It should be distinguished from the **distinct** elements accessed, which comprise only the leftmost $1/T_K$ of $A$ and the topmost $1/T_K$ of $B$.
:::

:::{admonition} My question
:class: my-q

**If a thread loads multiple elements into shared memory, does it also compute multiple output elements? How are the loading and computation phases related?**

No. The shared-memory loading phase and the output computation phase serve two distinct purposes, even though they are executed by the same CUDA threads. The helper function `load_data_to_shared_memory(...)` does **not** create new threads or modify the thread-to-output mapping. Instead, it temporarily assigns each thread the role of **cooperatively loading** one or more elements from global memory into the shared-memory tiles. When the number of elements in the A or B tiles exceeds the number of threads in the block, each thread simply performs multiple loads (typically by iterating over `load_idx`) until the entire tile has been populated.

Once all threads have finished loading and synchronize using `__syncthreads()`, the loading phase ends. Each thread then resumes its original role as a **compute thread**, calculating the partial dot product for the single output element assigned by its `threadIdx` and `blockIdx`. Consequently, **the number of elements a thread loads into shared memory has no relationship to the number of output elements it computes**. A thread may cooperatively load many input values on behalf of the block while still computing exactly one output element. The shared-memory loading routine should therefore be viewed as a cooperative preprocessing stage that prepares data for computation, rather than as part of the thread-to-output mapping.
:::

:::{admonition} My question
:class: my-q

**Assuming the CUDA thread block dimensions equal the output tile dimensions (i.e. `blockDim.x = B_X` and `blockDim.y = B_Y`), how does the K-tile size determine the number of cooperative loads each thread performs?**

In this kernel, each thread computes one output element, so the number of threads in a block is $B_Y B_X$.

The A tile has dimensions $B_YB_K$, sharing its row dimension with the thread block, while the B tile has dimensions $B_KB_X$, sharing its column dimension with the thread block. Assuming the A and B tile sizes are exact multiples of `NUM_THREADS`, the cooperative loads performed by each thread are $\frac{B_YB_K}{B_YB_X}=\frac{B_K}{B_X}$ for $A$ and $\frac{B_KB_X}{B_YB_X}=\frac{B_K}{B_Y}$ for $B$.

Therefore, **the number of cooperative loads each thread performs increases linearly with the K-tile size**. For the A tile, the loads per thread are inversely proportional to the output tile width $B_X$; for the B tile, they are inversely proportional to the output tile height $B_Y$. This relationship directly explains how increasing $B_K$ redistributes the loading work among the threads while leaving the number of output threads unchanged.
:::

:::{admonition} My question
:class: my-q

**When the number of elements in an A tile exceeds the number of threads in a CUDA block, how are the additional loads distributed among the threads? Does the loader assign the "right-hand extension" of the tile to specific threads?**

No. The loader does **not** assign loads based on the geometric layout of the tile. Instead, it first **flattens the A tile into a row-major 1D sequence** and partitions that sequence into consecutive chunks of `NUM_THREADS` elements. During loading round `load_idx`, thread `t` is assigned the flattened tile element `linear_tile_idx=t+load_idx*NUM_THREADS` which is then converted back into a `(row, column)` coordinate within the A tile. Consequently, if the tile contains an exact multiple of `NUM_THREADS` elements, every thread performs the same number of loads. If the final chunk is incomplete (in the general case with boundary checks), only the first `remaining_elements` threads perform an additional valid load, while the remaining threads are inactive during that loading round. Thus, extra loads are assigned according to **row-major linear order**, not according to the visual right-hand extension of the tile.
:::

:::{admonition} My question
:class: my-q

**Suppose the tile dimensions along the non-shared matrix dimensions do not match the output tile dimensions (for example, the $A$ tile has fewer or more than $B_Y$ rows, or the $B$ tile has fewer or more than $B_X$ columns). How would you modify the thread-to-tile index mapping to correctly load the shared-memory tiles?**

The question is based on a false premise. There is **no alternative thread-to-tile mapping** that can correct such a mismatch, because the input tile dimensions along the non-shared matrix dimensions are determined by the mathematics of matrix multiplication, not by the indexing scheme.

For an output tile of dimensions $B_Y \times B_X$, the corresponding input tiles must have dimensions $A_{\text{tile}} : B_Y \times B_K$ and $B_{\text{tile}} : B_K \times B_X$. The A tile must span exactly the same rows as the output tile, while the B tile must span exactly the same columns as the output tile. Otherwise, the input tiles would either omit values required to compute the output tile or include values belonging to neighbouring output tiles. Consequently, **no modification of the thread indices can compensate for an incorrectly sized matrix tile**.

The only flexibility lies in **how the output tile is partitioned among the CUDA threads**. For example, the per-thread tile size need not evenly divide $B_Y$ or $B_X$; a partially filled thread tile can be handled using boundary checks. However, **the matrix tiles themselves must always align with the output tile along the non-shared dimensions**, since this alignment is a mathematical property of tiled matrix multiplication rather than an implementation choice.
:::
