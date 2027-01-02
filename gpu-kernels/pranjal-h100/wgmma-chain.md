# From CUDA C++ to `wgmma`

<p class="map-key page-tabs"><a href="#page-1">1. Drawing: one wgmma</a> <a class="shade-pink" href="#page-2">2. Its code</a> <a href="#page-3">3. Drawing: 8 wgmma and TMA</a> <a class="shade-pink" href="#page-4">4. Multiplying</a> <a class="shade-blue" href="#page-5">5. Loading</a> <a href="#page-6">6. The swizzle</a> <a class="shade-orange" href="#page-7">7. The cluster</a> <a class="shade-green" href="#page-8">8. The pipeline</a> <a class="shade-yellow" href="#page-9">9. The schedule</a> <a class="shade-teal" href="#page-10">10. The epilogue</a> <a href="#page-11">11. Drawing: backpressure</a> <a href="#page-12">12. The gaps</a> <a href="#page-13">13. The whole kernel</a></p>

:::{page} One warpgroup: from CUDA C++ to `wgmma`
:number: 1
:intro: The chain follows thread `101` of block `(24, 5)`. In the CUDA C++ column, one piece is coloured at each step: the one that thread is in. In the `wgmma` column, every piece is coloured, because one instruction does them all.

```{image} wgmma-chain.svg
:alt: Two columns zoom in side by side, from the matrix C to the outputs one thread writes. On the left is CUDA C++, where thread 101 finds its block tile, warp, layer, place in the layer and row of its register tile, and the five jumps add up to row 1546, column 1508. Beside it, the 64 by 16 tile of A and the 16 by 256 tile of B meet at the block tile of C, sharing the side K. On the right is one wgmma m64n256k16 instruction, which covers the whole 64 by 256 block tile, so every warp, layer, thread and register tile is coloured.
:target: ../../_images/wgmma-chain.svg
```
:::

:::{page} One warpgroup in code: one `wgmma` replaces the `BK_iter` loop
:number: 2
:shade: pink
:intro: The first block is {doc}`gemm_v06_vectorized <../cuda-gemm/rung-5>`, at page 1's sizes. Its pink lines are what one `wgmma` replaces. The second block is the same kernel with `wgmma`, and its pink lines are what takes their place. The `wgmma` does all 16 values of K for the whole 64 × 256 block tile. The loader and the shared tiles are the same in both. A comment marks each part that is left out.

**CUDA C++**

```{code-block} cuda
:emphasize-lines: 11,20-69

template <typename T, size_t BN, size_t BM, size_t BK, size_t WN, size_t WM,
          size_t TN, size_t TM, size_t NT_PER_WN, size_t NT_PER_WM>
__global__ void gemm_v06_vectorized(
    size_t M, size_t N, size_t K, T alpha, T const* A, size_t lda,
    T const* B, size_t ldb, T beta, T* C, size_t ldc)
{
    // ... sizes and thread indices

    __shared__ T BKBM_shared[BK][BM];
    __shared__ T BKBN_shared[BK][BN];
    T TMTN_acc[NLM_PER_WM][NLN_PER_WN][TM][TN] = {static_cast<T>(0)};
    // ... the register caches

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

    // ... write TMTN_acc to C
}
```

**With `wgmma`**

```{code-block} cuda
:emphasize-lines: 11,19-22

template <typename T, size_t BN, size_t BM, size_t BK, size_t WN, size_t WM,
          size_t TN, size_t TM, size_t NT_PER_WN, size_t NT_PER_WM>
__global__ void gemm_v06_vectorized(
    size_t M, size_t N, size_t K, T alpha, T const* A, size_t lda,
    T const* B, size_t ldb, T beta, T* C, size_t ldc)
{
    // ... sizes and thread indices

    __shared__ T BKBM_shared[BK][BM];
    __shared__ T BKBN_shared[BK][BN];
    float TMTN_acc[BN/16][8] = {0.0f};

    for (size_t NK_iter{0U}; NK_iter < NK; ++NK_iter) {
        load_data_to_shared_memory_transposed_vectorized<T, BN, BM, BK>(
            A, lda, B, ldb, BKBM_shared, BKBN_shared, NK_iter,
            cuda_block_linear_thread_idx, M, N, K);
        __syncthreads();

        warpgroup_arrive();
        wgmma<BN, 1, 1, 1, 1, 1>(TMTN_acc, &BKBM_shared[0][0], &BKBN_shared[0][0]);
        warpgroup_commit_batch();
        warpgroup_wait();

        __syncthreads();
    }

    // ... write TMTN_acc to C
}
```

```{notes}
__shared__ T BKBM_shared[BK][BM]; | **A and B are BF16, but the accumulators are still FP32.** BF16 takes 2 bytes instead of 4, so the tiles are half the size to load and to keep in shared memory. But it is too coarse for a running total: if you keep adding 1 in BF16, the total gets stuck at 256. Each output here adds up 4096 products, one for each value of K, so the total is kept in FP32 and only rounded to BF16 when C is written.
float TMTN_acc[BN/16][8] = {0.0f}; | **The accumulators keep their size but not their layout.** `TMTN_acc[1][4][8][4]` becomes `TMTN_acc[16][8]`. Both are 128 floats per thread, but the hardware decides which outputs they are. In CUDA C++, each warp gets a 64 × 64 square of the block tile. With `wgmma`, each warp gets a strip of 16 × 256, and every thread holds 8 outputs in each of the 16 layers. So writing C needs a different index formula, which is on page 10.
load_data_to_shared_memory_transposed_vectorized<T, BN, BM, BK>( | **Both kernels load and store the tiles the same way.** This is a step between your CUDA C++ kernel and Pranjal's, so only the multiplying changes. The loader still fills `BKBM_shared[BK][BM]` and `BKBN_shared[BK][BN]`, with the values for M or N side by side, and `wgmma` can read them like that. The last two numbers in `wgmma<BN, 1, 1, 1, 1, 1>` say how each tile is stored, one for A and one for B: 1 means M or N side by side, and 0 means K side by side. In Pranjal's kernel, TMA stores both tiles the other way round, as `BMBK_shared` and `BNBK_shared`, so he has 0 for both. `wgmma` also needs the pieces of each tile in a set order, the swizzle on page 6, and this loader doesn't do that. So this step shows what gets replaced, but it wouldn't run as it is.
wgmma<BN, 1, 1, 1, 1, 1> | **Every `wgmma` here adds to `TMTN_acc`, so `TMTN_acc` has to start at zero.** The second number in `wgmma<BN, 1, 1, 1, 1, 1>` says what happens to the old values. With 1, it adds to them, like the `+=` in CUDA C++. So the first K tile needs nothing special, because `TMTN_acc` is set to zero at the top.

  **Pranjal's kernel never sets it to zero.** Instead, the first `wgmma` of each block tile has a 0 there, which overwrites the old values. That is why he writes the first K tile out separately (page 4).

  **He could have set it to zero, like here.** It would give the same answer. Here, a block computes only one tile of C, so it is set once, at the top. His blocks compute several, so he would have to set all 128 totals back to zero before each one. The 0 does that as part of the `wgmma`, for free. What it costs is longer code.
```
:::

:::{page} Two warpgroups: from CUDA C++ to TMA and `wgmma`
:number: 3
:intro: The chain follows thread `229` of block `(12, 5)`. In the CUDA C++ column, one piece is coloured at each step: the one that thread is in. In the last column, blue is what TMA loads and pink is what one `wgmma` multiplies. `C` is the output. `A` and `B` are the two inputs, and K is the side they share.

```{image} tma-chain.svg
:alt: The index chain for a 128 by 256 block tile with BK = 64, in 6 steps. On the left, CUDA C++ follows thread 229 through the block tile, the K tile it helps to load, its warp, layer, register tile and row. On the right, TMA loads the whole K tile, and 2 warpgroups issue 4 wgmma each, one for every 16 values of K.
:target: ../../_images/tma-chain.svg
```

**How many threads load the K tile in CUDA C++?** Start from page 1, where one warpgroup of 128 threads covers a 64 × 256 block tile. Here M has doubled, so there are 2 warpgroups, which is 8 warps, or 256 threads. `BK` has gone up 4 times, but that adds more passes, not more threads.

**The sizes give the same answer.** The block tile has $128 \times 256 = 2^{15}$ outputs. The register tile is $8 \times 4 = 2^5$, but each thread holds 4 layers of it, so that's $2^7$ outputs per thread. $2^{15} / 2^7 = 2^8 = 256$ threads.

**What does each thread load?** The A tile has $128 \times 64 = 8192$ values. Shared between 256 threads, that's 32 values each, or 8 vectors of 4. In each round, every thread loads one vector, so a thread's next vector is 256 vectors further on. That's 1024 values, or 16 rows down the A tile. The B tile is twice as big, so each thread loads 16 vectors.
:::

:::{page} Two warpgroups in code: 8 `wgmma` multiply
:number: 4
:shade: pink
:intro: On page 2, with `BM = 64` and `BK = 16`, the K tile took one `wgmma`. Here `BM = 128` and `BK = 64`, so it takes 8 of the same `wgmma`: 2 down M and 4 along K. `cuda_block_row_warp_idx` is now 0 or 1, and picks the upper or lower 64 rows. This page is only the multiplying, in pink. Pranjal's code uses your names where there is one, such as `NK_iter` and `TMTN_acc` ({doc}`all the changes <source>`). A comment marks each part that is left out.

**CUDA C++**

```{code-block} cuda
:emphasize-lines: 19-22

template <typename T, size_t BN, size_t BM, size_t BK, size_t WN, size_t WM,
          size_t TN, size_t TM, size_t NT_PER_WN, size_t NT_PER_WM>
__global__ void gemm_v06_vectorized(
    size_t M, size_t N, size_t K, T alpha, T const* A, size_t lda,
    T const* B, size_t ldb, T beta, T* C, size_t ldc)
{
    // ... sizes and thread indices

    __shared__ T BKBM_shared[BK][BM];
    __shared__ T BKBN_shared[BK][BN];
    // ... TMTN_acc and the register caches

    for (size_t NK_iter{0U}; NK_iter < NK; ++NK_iter) {
        load_data_to_shared_memory_transposed_vectorized<T, BN, BM, BK>(
            A, lda, B, ldb, BKBM_shared, BKBN_shared, NK_iter,
            cuda_block_linear_thread_idx, M, N, K);
        __syncthreads();

#pragma unroll
        for (size_t BK_iter{0U}; BK_iter < BK; ++BK_iter) {
            // ... copy A and B into registers, then multiply and add
        }
        __syncthreads();
    }

    // ... write TMTN_acc to C
}
```

**Pranjal's kernel, with your names** (lines [343–533](https://github.com/pranjalssh/fast.cu/blob/2dfe5e26aecfd9e5f27bf9d5837deea01acda24b/h100/matmul/matmul_11.cuh#L343-L533))

```{code-block} cuda
:emphasize-lines: 30,36-40,46-49,54-55,60,67-70,75-76

template<int BM, int BN, int BK, int NUM_THREADS, int QSIZE, int NUM_SM, int CLUSTER_M, int CLUSTER_N>
__global__  __launch_bounds__(NUM_THREADS) void  __cluster_dims__(CLUSTER_M * CLUSTER_N, 1, 1)
matmulKernel11(int M, int N, int K, const __grid_constant__ CUtensorMap tensorMapC,
               const __grid_constant__ CUtensorMap tensorMapA,
               const __grid_constant__ CUtensorMap tensorMapB, int* dspace) {
    constexpr int WGMMA_M = 64, WGMMA_K = 16, WGMMA_N=BN;
    constexpr int num_consumers = (NUM_THREADS / 128) - 1;
    constexpr int WGM = BM / num_consumers;
    // ... the cluster, and pointers into shared memory

    const int NK = K / BK;
    int wg_idx = threadIdx.x / 128;
    int warpgroup_linear_thread_idx = threadIdx.x % 128;

    // ... the barriers and the schedule

    // Producer
    if (wg_idx == 0) {
        // ... load the K tiles
    } else {
        // ... take more registers
        float TMTN_acc[WGM/WGMMA_M][WGMMA_N/16][8];
        --wg_idx;
        // ... set up qidx and p
        int grid_row_cuda_block_idx, grid_col_cuda_block_idx;
        while (schedule.next(grid_row_cuda_block_idx, grid_col_cuda_block_idx)) {
            // ... go from the pair's tile to this block's own
            {
                // ... wait until this K tile has arrived
                warpgroup_arrive();
                #pragma unroll
                for (int m_it = 0; m_it < WGM/WGMMA_M; ++m_it) {
                    bf16 *wgmma_BMBK_shared = BMBK_shared + qidx*BK*BM + 64*(m_it + wg_idx*WGM/WGMMA_M)*WGMMA_M;
                    bf16 *wgmma_BNBK_shared = BNBK_shared + qidx*BK*BN;
                    {
                        wgmma<WGMMA_N, 0, 1, 1, 0, 0>(TMTN_acc[m_it], &wgmma_BMBK_shared[0], &wgmma_BNBK_shared[0]);
                        #pragma unroll
                        for (int BK_wgmma_iter = 1; BK_wgmma_iter < 64/WGMMA_K; ++BK_wgmma_iter) {
                            wgmma<WGMMA_N, 1, 1, 1, 0, 0>(TMTN_acc[m_it], &wgmma_BMBK_shared[BK_wgmma_iter*WGMMA_K], &wgmma_BNBK_shared[BK_wgmma_iter*WGMMA_K]);
                        }
                        wgmma_BMBK_shared += 64*BM;
                        wgmma_BNBK_shared += 64*BN;
                    }
                    #pragma unroll
                    for (int bk = 64; bk < BK; bk += 64) {
                        #pragma unroll
                        for (int BK_wgmma_iter = 0; BK_wgmma_iter < 64/WGMMA_K; ++BK_wgmma_iter) {
                            wgmma<WGMMA_N, 1, 1, 1, 0, 0>(TMTN_acc[m_it], &wgmma_BMBK_shared[BK_wgmma_iter*WGMMA_K], &wgmma_BNBK_shared[BK_wgmma_iter*WGMMA_K]);
                        }
                        wgmma_BMBK_shared += 64*BM;
                        wgmma_BNBK_shared += 64*BN;
                    }
                }
                warpgroup_commit_batch();
                warpgroup_wait();
                // ... say that this K tile is finished with
            }
            for (int NK_iter = 1; NK_iter < NK; ++NK_iter, ++qidx) {
                // ... wait until this K tile has arrived
                warpgroup_arrive();
                #pragma unroll
                for (int m_it = 0; m_it < WGM/WGMMA_M; ++m_it) {
                    bf16 *wgmma_BMBK_shared = BMBK_shared + qidx*BK*BM + 64*(m_it + wg_idx*WGM/WGMMA_M)*WGMMA_M;
                    bf16 *wgmma_BNBK_shared = BNBK_shared + qidx*BK*BN;
                    #pragma unroll
                    for (int bk = 0; bk < BK; bk += 64) {
                        #pragma unroll
                        for (int BK_wgmma_iter = 0; BK_wgmma_iter < 64/WGMMA_K; ++BK_wgmma_iter) {
                            wgmma<WGMMA_N, 1, 1, 1, 0, 0>(TMTN_acc[m_it], &wgmma_BMBK_shared[BK_wgmma_iter*WGMMA_K], &wgmma_BNBK_shared[BK_wgmma_iter*WGMMA_K]);
                        }
                        wgmma_BMBK_shared += 64*BM;
                        wgmma_BNBK_shared += 64*BN;
                    }
                }
                warpgroup_commit_batch();
                warpgroup_wait();
                // ... say that this K tile is finished with
            }
            // ... write the finished block tile to C
        }
    }
}
```

```{notes}
int wg_idx = threadIdx.x / 128; | **Two warpgroups multiply.** Warpgroup 0 goes into the `if`, and only loads. Warpgroups 1 and 2 go into the `else`, and run the same code at the same time. That is 256 threads, as many as CUDA C++ uses for this block tile. Page 8 explains why Pranjal adds a third warpgroup for the loading.
while (schedule.next(grid_row_cuda_block_idx, grid_col_cuda_block_idx)) | **If `TMTN_acc` were set to zero, it would be here, just inside this loop.** The loop goes round once for each of the block's 4 tiles of C (page 9), and the totals have to start fresh each time:

  | Where it could be set to zero | How often that runs | Result |
  |---|---|---|
  | at the top, where `TMTN_acc` is made, as on page 2 | once for the whole block | wrong: tiles 2, 3 and 4 would still have the old totals in them |
  | **just inside the `while`, above the first K tile** | once for each tile of C | **right** |
  | inside the `NK_iter` loop | once for each of the 64 K tiles | wrong: it would wipe the total before it's finished |

  **It would be one line:** `memset(TMTN_acc, 0, sizeof(TMTN_acc));`. NVIDIA's version of this kernel does set its totals to zero here, with [`accumulators.fill(0.0)`](https://github.com/NVIDIA/cutlass/blob/c01754ffdfe8dfb16b5e26b73ffea8028f687a55/examples/python/CuTeDSL/cute/hopper/kernel/dense_gemm/dense_gemm_persistent.py#L856). Pranjal leaves it out because [it is work that the kernel can skip](https://cudaforfun.substack.com/p/outperforming-cublas-on-h100-a-worklog). The first `wgmma` under it has a 0, which does the same job at the same moment.

  **The price is longer code.** With the `memset`, every `wgmma` could have a 1. Then the first K tile wouldn't have to be written out separately, because `NK_iter` could start at 0.

  **Having two warpgroups changes nothing here.** `TMTN_acc` is in registers, so each of the 256 multiplying threads has its own. They would all run the same line, and each one would set its own 128 totals to zero. No loop over warps or warpgroups is needed.
warpgroup_arrive(); | **This line protects an old total until it has been saved.** Say one place in `TMTN_acc` holds 5, which is a finished total of the first block tile. Now the second block tile starts:

  | Step | Who | What happens to the 5 |
  |---|---|---|
  | 1 | the thread | copies it into `sC` (page 10) |
  | 2 | `warpgroup_arrive()` | step 1 has to be over before step 3 can begin |
  | 3 | the first `wgmma` | writes a new value over it |

  Without this line, nothing promises that order. Step 3 could write over the 5 before it has been copied.

  **Why does that need its own line?** In CUDA C++, one thread would do steps 1 and 3 itself, one after the other. Here the thread only starts the `wgmma`, and separate hardware writes into `TMTN_acc`. So the two have to be told who goes first.

  **The name is misleading.** It doesn't arrive at a barrier, as `arrive_cluster` does. It is one instruction, `wgmma.fence`.

  **Only the first K tile of each block tile needs it.** For the other 63, no thread touches `TMTN_acc` in between. It is one `wgmma` after another, and [PTX](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html) says that those stay in order by themselves. Pranjal runs the line for every K tile anyway. [NVIDIA's version](https://github.com/NVIDIA/cutlass/blob/c01754ffdfe8dfb16b5e26b73ffea8028f687a55/examples/python/CuTeDSL/cute/hopper/kernel/dense_gemm/dense_gemm_persistent.py#L858) runs it once for each block tile.
64*(m_it + wg_idx*WGM/WGMMA_M)*WGMMA_M | **This is the starting index of each warpgroup's `wgmma` in the A tile.** The brackets count how many `wgmma` come before this one down M. `WGMMA_M` turns that count into rows, and the 64 in front turns the rows into values.

  | Part | What it gives | Here |
  |---|---|---|
  | `wg_idx*WGM/WGMMA_M` | how many `wgmma` cover the warpgroup above | 0 or 1 |
  | `m_it` | how many this warpgroup has already done | 0 |
  | `*WGMMA_M` | the rows to skip, 64 for each `wgmma` | row 0 or 64 |
  | `64*` | the values to skip, 64 for each row | value 0 or 4096 |

  **`wg_idx` picks the rows, just like `cuda_block_row_warp_idx`.** In CUDA C++, a thread reads A starting at row `cuda_block_row_warp_idx * WM + NLM_iter * LM + layer_row_thread_idx * TM`. Only the first of those three jumps is left. The other two are gone because one `wgmma` covers all 64 rows, and the hardware shares them out between the threads. The loader has taken number 0, so `--wg_idx` turns 1 and 2 back into 0 and 1, for the upper and lower 64 rows. Both run the same `else` code at the same time, each on its own rows.

  **`m_it` is only ever 0.** `WGMMA_M` is the hardware's number: one `wgmma` always covers 64 rows. `WGM` is user-defined: it is the number of output values each warpgroup gets along the M axis, here `BM / 2` = 64. So one `wgmma` covers all of a warpgroup's rows, and `WGM/WGMMA_M` is 1. With `BM` = 256, each warpgroup would have 128 rows, so `WGM/WGMMA_M` would be 2 and `m_it` would run 0 and 1: one warpgroup doing both halves in turn.

  **The 64 in front comes from the swizzle.** It is a 128-byte swizzle (page 6), and 128 bytes is 64 `bf16` values, so the tile must be stored in shared memory as rows of 64 values.
BNBK_shared + qidx*BK*BN; | **Each warpgroup does 4 of the 8 `wgmma`, and both use all of B.** Both warpgroups read from the one copy in shared memory. One uses the upper 64 rows of A, the other uses the lower 64. `wgmma_BNBK_shared` doesn't use `wg_idx`, because both warpgroups need all 256 columns.
wgmma<WGMMA_N, 0, 1, 1, 0, 0> | **`ScaleD = 0` replaces setting `TMTN_acc` to zero.** `ScaleD` is the second number in `wgmma<WGMMA_N, 0, 1, 1, 0, 0>`. With 1, the `wgmma` adds to `TMTN_acc`, like `+=`. With 0, it overwrites it, like `=`. Only the first `BK_wgmma_iter` step of the first K tile needs the 0. In his `wgmma` function, the number is fixed when the code is compiled, so a loop can't change it partway. That is why the first K tile is written out separately: one `wgmma` with the 0, then a loop from `BK_wgmma_iter = 1` that adds the other 3. Every later K tile adds all 4.
wgmma_BMBK_shared += 64*BM; | **This skips to the next chunk of the tile, when `BK` is more than 64.** The `bk` loop below says what the chunks are. At the end of a pass, `wgmma_BMBK_shared += 64*BM` skips the whole chunk, `BM` rows of 64 values, and lands on the same rows of the chunk below. `wgmma_BNBK_shared += 64*BN` does the same for B. Choosing `BK` = 64 keeps this much cleaner: each tile is a single chunk, so there is nothing to skip to.
for (int bk = 64; bk < BK; bk += 64) | **With the 128-byte swizzle, a row in shared memory holds 64 values.** That is 128 bytes of BF16 along K, and it is how TMA writes a tile and how `wgmma` reads it (page 6). A tile that is longer than 64 along K doesn't fit in one row. So it is cut into chunks of 64, and the chunks are stacked, one below the other. This is the A tile, with `BM` = 128:

  | If `BK` is | Chunks | How A sits in shared memory | Passes of this loop |
  |---|---|---|---|
  | 64 | 1 | rows 0 to 127 hold all 64 values of K | none |
  | 128 | 2 | rows 0 to 127 hold K 0 to 63, and rows 128 to 255 hold K 64 to 127 | 1 |

  **This loop goes through the chunks after the first.** The first one is written out above, because its first `wgmma` has the 0. B is stored the same way, with `BN` = 256 rows in each chunk. Pranjal's TMA load is already written for that: its box for A is `{64, BM, BK/64}`, so one load brings all the chunks. He explains it in [a comment](https://github.com/pranjalssh/fast.cu/blob/2dfe5e26aecfd9e5f27bf9d5837deea01acda24b/h100/matmul/matmul_11.cuh#L218-L223) in `load_async`.

  **Here, the loop never runs.** `BK` is 64, as it is in all his numbered H100 kernels that use `wgmma`. With `BK` = 128, shared memory would only have room for 1 K tile instead of 3, so the loader couldn't load ahead.
for (int BK_wgmma_iter = 0; BK_wgmma_iter < 64/WGMMA_K; ++BK_wgmma_iter) | **`BK_wgmma_iter` takes the place of `BK_iter`.** `BK_iter` goes through the K tile 1 value at a time, in 64 passes. `BK_wgmma_iter` goes through it 16 values at a time, in 4 passes, and each pass is one `wgmma`. `warpgroup_commit_batch()` puts all 4 in one group, so there is one `warpgroup_wait()` for all of them. The `bk` loop around `BK_wgmma_iter` is for K tiles longer than 64. Here `BK` is 64, so it runs once, and the two `+=` lines have no second pass to move on to.
for (int NK_iter = 1; NK_iter < NK; ++NK_iter, ++qidx) | **`NK_iter` goes through the whole K dimension for one block tile.** Remember that the schedule (page 9) has already chosen which block tile of C to compute. That only settles its `BM` rows and `BN` columns, so we still go through the whole K dimension for that one block tile, one K tile at a time, using `NK_iter`. It starts at 1, because the first K tile is written out just above.
```
:::

:::{page} Loading in code: TMA loads the K tile
:number: 5
:shade: blue
:intro: In CUDA C++, all 256 threads load the K tile together. Here one thread asks TMA to do it. This page is only the loading, in blue. It shows one block loading for itself: on page 7, two blocks share the work. A comment marks each part that is left out.

**CUDA C++**

```{code-block} cuda
:emphasize-lines: 14-17

template <typename T, size_t BN, size_t BM, size_t BK, size_t WN, size_t WM,
          size_t TN, size_t TM, size_t NT_PER_WN, size_t NT_PER_WM>
__global__ void gemm_v06_vectorized(
    size_t M, size_t N, size_t K, T alpha, T const* A, size_t lda,
    T const* B, size_t ldb, T beta, T* C, size_t ldc)
{
    // ... sizes and thread indices

    __shared__ T BKBM_shared[BK][BM];
    __shared__ T BKBN_shared[BK][BN];
    // ... TMTN_acc and the register caches

    for (size_t NK_iter{0U}; NK_iter < NK; ++NK_iter) {
        load_data_to_shared_memory_transposed_vectorized<T, BN, BM, BK>(
            A, lda, B, ldb, BKBM_shared, BKBN_shared, NK_iter,
            cuda_block_linear_thread_idx, M, N, K);
        __syncthreads();

#pragma unroll
        for (size_t BK_iter{0U}; BK_iter < BK; ++BK_iter) {
            // ... multiply
        }
        __syncthreads();
    }

    // ... write TMTN_acc to C
}
```

**Pranjal's `SMem` and kernel, with your names** (lines [334–341](https://github.com/pranjalssh/fast.cu/blob/2dfe5e26aecfd9e5f27bf9d5837deea01acda24b/h100/matmul/matmul_11.cuh#L334-L341) and [343–533](https://github.com/pranjalssh/fast.cu/blob/2dfe5e26aecfd9e5f27bf9d5837deea01acda24b/h100/matmul/matmul_11.cuh#L343-L533))

```{code-block} cuda
:emphasize-lines: 32,36,42

template <int BM, int BN, int BK, int QSIZE>
struct SMem {
    alignas(128) bf16 A[BM*BK*QSIZE];
    alignas(128) bf16 B[BK*BN*QSIZE];
    alignas(128) bf16 C[BN*BM];
    alignas(8) uint64_t full[QSIZE], empty[QSIZE];
    int space[SPACE_LEN];
};

template<int BM, int BN, int BK, int NUM_THREADS, int QSIZE, int NUM_SM, int CLUSTER_M, int CLUSTER_N>
__global__  __launch_bounds__(NUM_THREADS) void  __cluster_dims__(CLUSTER_M * CLUSTER_N, 1, 1)
matmulKernel11(int M, int N, int K, const __grid_constant__ CUtensorMap tensorMapC,
               const __grid_constant__ CUtensorMap tensorMapA,
               const __grid_constant__ CUtensorMap tensorMapB, int* dspace) {
    // ... sizes and the cluster

    extern __shared__ __align__(128) uint8_t smem[];
    SMem<BM, BN, BK, QSIZE> &s = *reinterpret_cast<SMem<BM, BN, BK, QSIZE>*>(smem);
    bf16 *BMBK_shared = s.A, *BNBK_shared = s.B, *sC = s.C;
    uint64_t *full = s.full, *empty = s.empty;

    // ... thread indices, the barriers and the schedule

    // Producer
    if (wg_idx == 0) {
        // ... give registers back
        if (warpgroup_linear_thread_idx == 0) {
            // ... set up qidx and p, then loop over the tiles of C
                for (int NK_iter = 0; NK_iter < NK; ++NK_iter, ++qidx) {
                    // ... wait until tile qidx is free

                    expect_bytes(&full[qidx], (BK*BN+BK*BM)*sizeof(bf16));
                    if constexpr (CLUSTER_N > 1) {
                        // ... send one tile of A to several blocks
                    } else {
                        load_async(&BMBK_shared[qidx*BK*BM], &tensorMapA, &full[qidx], NK_iter*BK, grid_row_cuda_block_idx*BM);
                    }

                    if constexpr (CLUSTER_M > 1) {
                        // ... send one tile of B to both blocks of a pair
                    } else {
                        load_async(&BNBK_shared[qidx*BK*BN], &tensorMapB, &full[qidx], NK_iter*BK, grid_col_cuda_block_idx*BN);
                    }
                }
        }
    } else {
        // ... multiply the K tiles
    }
}
```

```{notes}
struct SMem | **`SMem` is everything that one block keeps in shared memory.** In CUDA C++, that is the two `__shared__` arrays, one tile of A and one of B. Here one struct holds all of this:

  | Part | What it holds | Size of one | Bytes |
  |---|---|---|---|
  | `A` | 3 tiles of A | 128 × 64 values, 2 bytes each = 16,384 | 49,152 |
  | `B` | 3 tiles of B | 64 × 256 values, 2 bytes each = 32,768 | 98,304 |
  | `C` | 1 finished block tile of C (page 10) | 128 × 256 values, 2 bytes each = 65,536 | 65,536 |
  | `full` and `empty` | 6 barriers, 2 for each `qidx` (page 8) | 8 | 48 |
  | `space` | the list: 4 cluster tile indices, then `-1` to fill the other 124 places (pages 7 and 9) | 4 | 512 |
  | padding | rounds the struct up to a multiple of 128 bytes | | 80 |
  | **Total** | | | **213,632** |

  **That is nearly all a block can have.** The limit on an H100 is 232,448 bytes. A fourth tile of A and B would take another 49,152, so 3 is as many as fit.

  **None of this is registers.** The running totals in `TMTN_acc` are in registers, which are counted separately (page 8).
for (int NK_iter = 0; NK_iter < NK; ++NK_iter, ++qidx) | **This loop only needs the starting index of each tile.** One thread of the loading warpgroup runs it. In CUDA C++, every thread works out an index for each vector it loads: the start of the tile, plus an offset of its own. [TMA](../colfax/tma.md) copies a whole tile at once, so the code only has to give it the tile's top left index. The A tile starts at `grid_row_cuda_block_idx * BM` down M and `NK_iter * BK` along K, where `grid_row_cuda_block_idx` plays the part of `blockIdx.y`. The B tile starts at `NK_iter * BK` along K and `grid_col_cuda_block_idx * BN` across N.
expect_bytes(&full[qidx], (BK*BN+BK*BM)*sizeof(bf16)); | **One pass of that loop feeds all 8 `wgmma`.** It loads the whole 128 × 64 A tile and the whole 64 × 256 B tile, and both warpgroups read from that one copy in shared memory. The copy runs on its own, so a `__syncthreads()` couldn't tell you when the tiles have arrived: it waits for threads, and no thread is copying. Instead, `expect_bytes` keeps the barrier `full[qidx]` shut until all 49152 bytes are there.
BMBK_shared[qidx*BK*BM] | **`qidx` is the index of an A or B tile in the CUDA block's shared memory.** In CUDA C++, each block's shared memory holds one tile of A and one tile of B. Here it holds `QSIZE = 3` of each, the tiles of A end to end in `BMBK_shared` and the tiles of B end to end in `BNBK_shared`. One tile of A is `BM * BK` = 128 × 64 = 8192 values, so the 3 tiles start at 0, 8192 and 16384. To get to tile `qidx`, you skip `qidx` whole tiles: `qidx * BM * BK` for A and `qidx * BK * BN` for B, before any of the jumps on page 4. The code writes A's as `qidx*BK*BM`, which is the same number. `qidx` is not the number of the K tile. `NK_iter` is: it counts from 0 to 63, and starts again for the next block tile. `qidx` goes back to 0 after 2, and carries on from one block tile to the next.
load_async(&BNBK_shared[qidx*BK*BN] | **With the pair switched on, B is loaded by the branch above instead.** Here each block loads its own B, as in CUDA C++. That is the line that runs with `CLUSTER_M` = 1. Pranjal uses 2, so one block loads B for both, and page 7 shows how. A always comes through its own `load_async`, because `CLUSTER_N` is 1.
```
:::

:::{page} The swizzle: how TMA lays out A and B in shared memory
:number: 6
:intro: TMA loads one tile of `A` and one tile of `B` at a time, and swizzles both. Without the swizzle, the same part of every row would sit in the same banks of shared memory, and reading down the rows would queue for them. It is the same problem as the bank conflicts in CUDA C++, solved by the layout.

```{image} swizzle-tile.svg
:alt: The K tile, with row 43 of the 128 by 64 A tile and column 150 of the 64 by 256 B tile marked. Each is pulled out as 8 pieces, in order and then as it lands in shared memory. In row 43, piece k goes to place k XOR 3. In column 150, it goes to place k XOR 6. The block tile of C is not swizzled.
:target: ../../_images/swizzle-tile.svg
```

**What is in one piece?** Pranjal's values are BF16, so each one is 2 bytes. A piece is 8 values next to each other along K, and 8 × 2 = 16 bytes. The swizzle moves whole pieces: the 8 values inside a piece stay together, in the same order. A row has 64 values, so it has 64 / 8 = 8 pieces, and 8 × 16 = 128 bytes.

**Why 128 bytes?** Shared memory has 32 banks, each 4 bytes wide, so 32 × 4 = 128 bytes is one full lap of the banks. A row of the tile is also 128 bytes, so every row starts again at bank 0. One piece covers 16 / 4 = 4 banks. Moving a piece to another place moves it to another 4 banks.

**The order changes from row to row.** It is different in each of 8 rows, and then the pattern starts again. Here are 8 rows of A, one under the other. 8 columns of B look the same, with `n` in place of `m`:

```{image} swizzle.svg
:alt: Two grids of 8 rows by 8 places, with the banks of shared memory along the top. Without the swizzle, piece 0 is in banks 0 to 3 in every row. With it, piece k of row m goes to place k XOR (m % 8), so piece 0 runs down the diagonal and the 8 rows use all 32 banks.
:target: ../../_images/swizzle.svg
```

**Nothing in the loops changes.** The swizzle is set in two other places. For TMA, it is a setting in the tensor maps. The CPU makes `tensorMapA` and `tensorMapB` before the kernel starts, in [`create_tensor_map`](https://github.com/pranjalssh/fast.cu/blob/2dfe5e26aecfd9e5f27bf9d5837deea01acda24b/h100/matmul/matmul_11.cuh#L32-L50), and the setting is `CU_TENSOR_MAP_SWIZZLE_128B`. C's tensor map has `CU_TENSOR_MAP_SWIZZLE_NONE`. For `wgmma`, it is one bit in the descriptor, which tells the hardware how a tile is laid out. The `wgmma` function builds it in [`make_smem_desc`](https://github.com/pranjalssh/fast.cu/blob/2dfe5e26aecfd9e5f27bf9d5837deea01acda24b/h100/matmul/matmul_11.cuh#L10-L18), just before it issues the instruction, and the line `desc |= 1llu << 62` switches the bit on. The two have to agree, so that `wgmma` undoes the shuffle TMA made.
:::

:::{page} The cluster: two blocks share one tile of B
:number: 7
:shade: orange
:intro: So far, each block worked on its own, as in CUDA C++. Pranjal runs them in pairs, called clusters, so that B is loaded once for two blocks. He can switch this off with `CLUSTER_M = 1`. He uses 2, and these are the lines that it adds, in orange. Each time round the `while` loop, `schedule.next` gives the pair a tile of C, which is page 9. A comment marks each part that is left out.

**Pranjal's kernel, with your names** (lines [343–533](https://github.com/pranjalssh/fast.cu/blob/2dfe5e26aecfd9e5f27bf9d5837deea01acda24b/h100/matmul/matmul_11.cuh#L343-L533))

```{code-block} cuda
:emphasize-lines: 2,7-9,13-14,19-20,24-26,33-36,39-40,44-48,53-56,68-69

template<int BM, int BN, int BK, int NUM_THREADS, int QSIZE, int NUM_SM, int CLUSTER_M, int CLUSTER_N>
__global__  __launch_bounds__(NUM_THREADS) void  __cluster_dims__(CLUSTER_M * CLUSTER_N, 1, 1)
matmulKernel11(int M, int N, int K, const __grid_constant__ CUtensorMap tensorMapC,
               const __grid_constant__ CUtensorMap tensorMapA,
               const __grid_constant__ CUtensorMap tensorMapB, int* dspace) {
    // ... sizes
    constexpr int CLUSTERS = CLUSTER_M * CLUSTER_N;
    assert((M / BM) % CLUSTER_M == 0);
    assert((N / BN) % CLUSTER_N == 0);

    // ... pointers into shared memory

    uint32_t rank;
    asm volatile("mov.u32 %0, %clusterid.x;\n" : "=r"(rank) :);
    // ... copy the pair's list of tiles into shared memory

    // ... thread indices, and set up the barriers

    asm volatile("barrier.cluster.arrive;\n" : :);
    asm volatile("barrier.cluster.wait;\n" : :);

    // ... the schedule

    asm volatile("mov.u32 %0, %cluster_ctarank;\n" : "=r"(rank) :);
    uint32_t rank_m = rank / CLUSTER_N;
    uint32_t rank_n = rank % CLUSTER_N;

    // Producer
    if (wg_idx == 0) {
        // ... give registers back
        if (warpgroup_linear_thread_idx == 0) {
            // ... set up qidx and p
            uint32_t col_mask = 0;
            for (int i = 0; i < CLUSTER_M; ++i) {
                col_mask |= (1 << (i * CLUSTER_N));
            }
            int grid_row_cuda_block_idx, grid_col_cuda_block_idx;
            while (schedule.next(grid_row_cuda_block_idx, grid_col_cuda_block_idx)) {
                grid_col_cuda_block_idx = grid_col_cuda_block_idx * CLUSTER_N + rank_n;
                grid_row_cuda_block_idx = grid_row_cuda_block_idx * CLUSTER_M + rank_m;

                for (int NK_iter = 0; NK_iter < NK; ++NK_iter, ++qidx) {
                    // ... wait until tile qidx is free, and expect the bytes
                    if constexpr (CLUSTER_N > 1) {
                        uint32_t mask = ((1 << CLUSTER_N) - 1) << (rank_m * CLUSTER_N);
                        if (rank_n == 0) {
                            load_async_multicast(&BMBK_shared[qidx*BK*BM], &tensorMapA, &full[qidx], NK_iter*BK, grid_row_cuda_block_idx*BM, mask);
                        }
                    } else {
                        load_async(&BMBK_shared[qidx*BK*BM], &tensorMapA, &full[qidx], NK_iter*BK, grid_row_cuda_block_idx*BM);
                    }

                    if constexpr (CLUSTER_M > 1) {
                        if (rank_m == 0) {
                            load_async_multicast(&BNBK_shared[qidx*BK*BN], &tensorMapB, &full[qidx], NK_iter*BK, grid_col_cuda_block_idx*BN, col_mask << rank_n);
                        }
                    } else {
                        load_async(&BNBK_shared[qidx*BK*BN], &tensorMapB, &full[qidx], NK_iter*BK, grid_col_cuda_block_idx*BN);
                    }
                }
            }
        }
    } else {
        // ... take more registers, and set up TMTN_acc and wg_idx
        // ... arrive on every empty barrier, and set up qidx and p
        int grid_row_cuda_block_idx, grid_col_cuda_block_idx;
        while (schedule.next(grid_row_cuda_block_idx, grid_col_cuda_block_idx)) {
            grid_col_cuda_block_idx = grid_col_cuda_block_idx * CLUSTER_N + rank_n;
            grid_row_cuda_block_idx = grid_row_cuda_block_idx * CLUSTER_M + rank_m;
            {
                // ... multiply the first K tile
                ++qidx;
            }
            for (int NK_iter = 1; NK_iter < NK; ++NK_iter, ++qidx) {
                // ... multiply this K tile
            }
            // ... write the finished block tile to C
        }
    }
}
```

```{notes}
constexpr int CLUSTERS = CLUSTER_M * CLUSTER_N; | **A cluster is two blocks that can reach each other's shared memory.** In CUDA C++, a block only ever reaches its own. `CLUSTER_M` is 2 and `CLUSTER_N` is 1, so a pair is two blocks, one above the other in C. `__cluster_dims__` in the first lines of the kernel makes the GPU run the two at the same time, each on its own SM.
asm volatile("mov.u32 %0, %clusterid.x;\n" : "=r"(rank) :); | **An assembly line sets `rank` here.** It means `rank = clusterid.x`. `mov` copies a value, `%0` stands for the variable in the brackets, which is `rank`, and `%clusterid.x` is a number that the GPU gives to each block, as it does with `blockIdx`.

  **So first, `rank` says which pair this is, 0 to 63.** Both blocks of a pair get the same number, so both copy the same list of tiles (page 9). That is the only thing this number is used for.
asm volatile("barrier.cluster.wait;\n" : :); | **The two blocks wait for each other once, before any loading.** This is like a `__syncthreads()` for both blocks together. Each block sets up its own `full` and `empty` barriers first. But the other block uses them too: one block loads B into both, so its bytes count towards the `full` of both, and on page 8 each block also arrives on the other's `empty`. So both blocks have to be set up before either one starts.
asm volatile("mov.u32 %0, %cluster_ctarank;\n" : "=r"(rank) :); ... uint32_t rank_n = rank % CLUSTER_N; | **An assembly line overwrites `rank` here.** It is the first of these three lines, and it means `rank = cluster_ctarank`. So the pair's number from 0 to 63 is gone. Now `rank` says which block of the pair this is: 0 or 1. Here are the two blocks of pair 5, line by line:

  | Line | What it does | Upper block | Lower block |
  |---|---|---|---|
  | `mov.u32 %0, %clusterid.x`, further up | `rank = clusterid.x` | `rank` is 5 | `rank` is 5 |
  | `mov.u32 %0, %cluster_ctarank` | `rank = cluster_ctarank` | `rank` is now 0 | `rank` is now 1 |
  | `rank_m = rank / CLUSTER_N` | how many blocks down the pair | 0 / 1 = 0 | 1 / 1 = 1 |
  | `rank_n = rank % CLUSTER_N` | how many blocks across the pair | 0 % 1 = 0 | 1 % 1 = 0 |

  **Both divide by `CLUSTER_N`, which is 1.** That is how many blocks wide the pair is. So `rank_m` is the same number as the new `rank`, and `rank_n` is always 0. It is the same way that `cuda_block_row_warp_idx` and `cuda_block_col_warp_idx` come from `cuda_block_linear_warp_idx`.

  **This isn't a row of C yet.** It only says where the block sits inside its own pair. The two lines after `schedule.next` use `rank_m` and `rank_n` to find the row and column in C.
grid_col_cuda_block_idx = grid_col_cuda_block_idx * CLUSTER_N + rank_n; ... grid_row_cuda_block_idx = grid_row_cuda_block_idx * CLUSTER_M + rank_m; | **The `while` gives a cluster tile, not a block tile.** `schedule.next` works through a list of tiles of C, with one list for each pair (page 9). Each number in the list is a cluster tile, 256 × 256 of C, and both blocks of the pair get the same 4, because they have the same list. But one block computes only 128 × 256. Without these two lines, both blocks would compute the same block tile, and in the wrong place.

  **These two lines turn it into this block's own tile.** Multiplying by `CLUSTER_M` and `CLUSTER_N` gives the top left block tile of the cluster tile. Adding `rank_m` and `rank_n` then steps to this block's own. It depends on which block you're in, not which thread: all the threads in a block have the same `rank`. Here is the last tile in pair 0's list:

  | | Upper block | Lower block |
  |---|---|---|
  | From the list | row 15, column 7 | row 15, column 7 |
  | Row: `* CLUSTER_M + rank_m` | 15 × 2 + 0 = 30 | 15 × 2 + 1 = 31 |
  | Column: `* CLUSTER_N + rank_n` | 7 × 1 + 0 = 7 | 7 × 1 + 0 = 7 |
  | Rows of C | 3840 to 3967 | 3968 to 4095 |
  | Columns of C | 1792 to 2047 | 1792 to 2047 |

  **Only the row changes, because the pair is two blocks down M and one across N.** `CLUSTER_M` is 2 and `CLUSTER_N` is 1, so the column line leaves the number as it is. It is there for clusters that are split along N too. Both blocks keep the same column, so they need the same tile of B, and one copy can go to both. `col_mask` says which blocks get it, with one bit each.

  **Together, the pairs cover all of C.** The 128 blocks run as 64 pairs, called clusters. Each block, on its own SM, computes 4 block tiles of 128 × 256, which makes 64 × 4 × 2 = 512.
load_async_multicast(&BNBK_shared[qidx*BK*BN] | **The multicast loads B once for two blocks.** A pair works on two block tiles of C, one above the other. Together they cover 256 × 256, but each block still computes only its own 128 × 256. So they need different rows of A, but the same tile of B. Each block loads its own A with `load_async`. For B, only the block with `rank_m == 0` calls `load_async_multicast`, and TMA puts that tile into the shared memory of both blocks. In CUDA C++, every block loads its own B.

  **It takes the same five arguments as `load_async`, and one more: the mask.** Here they are for one K tile, with `NK_iter` = 1 and `qidx` = 1, when the pair is on the cluster tile in row 15, column 7:

  | Argument | What it tells TMA | In this example |
  |---|---|---|
  | `&BNBK_shared[qidx*BK*BN]` | where the tile goes in shared memory. It is the same place in both blocks | starts at 1 × 64 × 256 = 16384 |
  | `&tensorMapB` | what B looks like: where it is in global memory, its size, the size of one tile, and the swizzle (page 6) | 4096 × 4096, in tiles of 256 × 64 |
  | `&full[qidx]` | which barrier counts the bytes as they arrive. Each block counts on its own | `full[1]` |
  | `NK_iter*BK` | where the tile starts along K | 1 × 64 = 64 |
  | `grid_col_cuda_block_idx*BN` | where the tile starts across N | 7 × 256 = 1792 |
  | `col_mask << rank_n` | which blocks of the pair get the tile | `11` in binary, so both |

  **The mask has one bit for each block, and the block's `rank` is the number of its bit.** Bit 0 is the upper block and bit 1 is the lower one. The `col_mask` loop goes down the pair and switches on one bit each time: first `01`, then `11`. `rank_n` is 0, so the shift changes nothing.

  What happens inside the function is a study of its own: [its code](https://github.com/pranjalssh/fast.cu/blob/2dfe5e26aecfd9e5f27bf9d5837deea01acda24b/h100/matmul/matmul_11.cuh#L288-L301) is one TMA instruction. Here, what goes in is enough.
```
:::

:::{page} The pipeline: two loops, kept in step by `full` and `empty`
:number: 8
:shade: green
:intro: In CUDA C++, one loop loads a K tile and then multiplies it. Here each job has its own loop, and the two run at the same time. These are the two loops from pages 4 and 5, now side by side, with the new lines in green. A comment marks each part that is left out.

**Pranjal's kernel, with your names** (lines [343–533](https://github.com/pranjalssh/fast.cu/blob/2dfe5e26aecfd9e5f27bf9d5837deea01acda24b/h100/matmul/matmul_11.cuh#L343-L533))

```{code-block} cuda
:emphasize-lines: 8-13,20-21,23-24,27-28,35-36,38-42,45-46,49-50,53-54,57

template<int BM, int BN, int BK, int NUM_THREADS, int QSIZE, int NUM_SM, int CLUSTER_M, int CLUSTER_N>
__global__  __launch_bounds__(NUM_THREADS) void  __cluster_dims__(CLUSTER_M * CLUSTER_N, 1, 1)
matmulKernel11(int M, int N, int K, const __grid_constant__ CUtensorMap tensorMapC,
               const __grid_constant__ CUtensorMap tensorMapA,
               const __grid_constant__ CUtensorMap tensorMapB, int* dspace) {
    // ... sizes and thread indices, and pointers into shared memory

    if (threadIdx.x == 0) {
        for (int i = 0; i < QSIZE; ++i) {
            init_barrier(&full[i], 0, 1);
            init_barrier(&empty[i], 0, num_consumers*CLUSTERS);
        }
    }
    // ... the two blocks wait for each other

    // ... the schedule and the cluster

    // Producer
    if (wg_idx == 0) {
        constexpr int num_regs = (num_consumers <= 2 ? 24 : 32);
        warpgroup_reg_dealloc<num_regs>();
        if (warpgroup_linear_thread_idx == 0) {
            int p = 0;
            int qidx = 0;
            // ... loop over the tiles of C
                for (int NK_iter = 0; NK_iter < NK; ++NK_iter, ++qidx) {
                    if (qidx == QSIZE) { qidx = 0; p ^= 1;}
                    wait(&empty[qidx], p);

                    expect_bytes(&full[qidx], (BK*BN+BK*BM)*sizeof(bf16));
                    // ... load this K tile of A and B
                }
        }
    } else {
        constexpr int num_regs = (num_consumers == 1 ? 256 : (num_consumers == 2 ? 240 : 160));
        warpgroup_reg_alloc<num_regs>();
        // ... TMTN_acc and wg_idx
        for (int qidx = 0; qidx < QSIZE; ++qidx) {
            if (warpgroup_linear_thread_idx < CLUSTERS) arrive_cluster(&empty[qidx], warpgroup_linear_thread_idx);
        }
        int p = 0;
        int qidx = 0;
        // ... loop over the tiles of C
            {
                if (qidx == QSIZE) {qidx = 0; p ^= 1; };
                wait(&full[qidx], p);
                // ... multiply the first K tile
                warpgroup_wait();
                if (warpgroup_linear_thread_idx < CLUSTERS) arrive_cluster(&empty[qidx], warpgroup_linear_thread_idx);
                ++qidx;
            }
            for (int NK_iter = 1; NK_iter < NK; ++NK_iter, ++qidx) {
                if (qidx == QSIZE) {qidx = 0; p ^= 1; };
                wait(&full[qidx], p);
                // ... multiply this K tile
                warpgroup_wait();
                if (warpgroup_linear_thread_idx < CLUSTERS) arrive_cluster(&empty[qidx], warpgroup_linear_thread_idx);
            }
            // ... write the finished block tile to C
    }
}
```

```{notes}
init_barrier(&full[i], 0, 1); | **Each `qidx` has two barriers, `full` and `empty`.** `full[qidx]` holds back the multiplying until all the bytes of a K tile have arrived, which TMA reports by itself. So `wait(&full[qidx], p)` takes the place of your first `__syncthreads()`. `empty[qidx]` holds back the loading until every consumer, which is a multiplying warpgroup, has finished with the K tile, so `arrive_cluster` takes the place of your second `__syncthreads()`. For a block on its own, that is 2 warpgroups. In a pair it is 4, and the next note says why. A `wgmma` can't signal a barrier, so the code does it: `warpgroup_wait()` first, then `arrive_cluster`. Every `qidx` starts out empty, so the consumers arrive on all 3 `empty` barriers before their loop. Without that, the loader would wait forever to load K tile 0. The same barriers are used again every 3 K tiles, so a wait also has to know which lap it is on. That is `p`, which flips each time `qidx` goes back to 0. Its 0 and 1 only tell one lap from the next, and don't mean empty and full.
init_barrier(&empty[i], 0, num_consumers*CLUSTERS); | **`empty[qidx]` waits for 4 consumers, because B is loaded into two blocks at once.** The two blocks in a pair need the same tile of B, so one loader multicasts it into both. Each block has its own shared memory, and its consumers only read from that. So before the loader writes to `qidx` again, the consumers of both blocks have to be done reading. That is `num_consumers*CLUSTERS` = 2 × 2 = 4 warpgroups, one after another along the M axis: this block's `wg_idx` 0 and 1, and the other block's 2, which cover another 128 rows. Each takes its own 64 rows of A, but all 4 need the whole tile of B, because the warpgroups aren't split along the N axis. If the loader waited only for its own 2, it could load over a tile that the other block's 2 are still reading. So every consumer arrives on `empty[qidx]` in both blocks: its thread 0 arrives in one, and its thread 1 in the other. The loading warpgroups never arrive on `empty`, because they are the ones waiting on it.
if (wg_idx == 0) ... warpgroup_reg_dealloc<num_regs>(); | **Pranjal adds 128 threads on purpose.** The block tile only needs 256: 2 warpgroups already cover every output, just as they do in CUDA C++. But he launches 384, with [`NUM_THREADS = 128*3`](https://github.com/pranjalssh/fast.cu/blob/2dfe5e26aecfd9e5f27bf9d5837deea01acda24b/h100/matmul/matmul_11.cuh#L604). The extra warpgroup computes no outputs. It is there only to load, so that loading can carry on while the other two multiply. `wg_idx` sends each warpgroup to its job. Warpgroup 0 goes into the `if` and loads, and only its first thread has anything to do. Warpgroups 1 and 2 go into the `else` and multiply. The loader also needs very few registers, while a multiplying thread has to hold 128 totals in `TMTN_acc`. So it drops to 24 per thread, and the others go up to 240. That makes `128 * 24 + 256 * 240 = 64512`, which just fits in the SM's 65536.
warpgroup_wait(); ... arrive_cluster(&empty[qidx], warpgroup_linear_thread_idx); | **The multiplying loop only notices the pair in its last line.** Once B is in shared memory, each block multiplies as if it had loaded B itself. But the next B tile will be written over this one in both blocks at once, so the block that loads it has to know that both are finished. That is why `arrive_cluster` reports to both blocks. In each warpgroup, threads 0 and 1 run that line: thread 0 tells one block, and thread 1 tells the other. So each block's `empty[qidx]` gets 4 arrives, one from each multiplying warpgroup in the pair.
```
:::

:::{page} The schedule: each block works through a list of tiles
:number: 9
:shade: yellow
:intro: So far, a block computed one tile of C. In CUDA C++, that is all it ever does. Here it gets a list of tiles and works through them one by one. Blocks run in pairs (page 7), and each pair has one list. Both blocks go through the same tiles, so here just follow one of them. The new lines are in yellow. A comment marks each part that is left out.

**CUDA C++**

```{code-block} cuda
dim3 const block_dim{NUM_THREADS_PER_BLOCK, 1U, 1U};
dim3 const grid_dim{(static_cast<unsigned int>(N) + BN - 1U) / BN,
                    (static_cast<unsigned int>(M) + BM - 1U) / BM, 1U};
gemm_v05_vectorized<T, BN, BM, BK, TN, TM>
    <<<grid_dim, block_dim, 0U, stream>>>(
        M, N, K, *alpha, A, lda, B, ldb, *beta, C, ldc);
```

**Pranjal's `Schedule` and kernel, with your names** (lines [309–332](https://github.com/pranjalssh/fast.cu/blob/2dfe5e26aecfd9e5f27bf9d5837deea01acda24b/h100/matmul/matmul_11.cuh#L309-L332) and [343–533](https://github.com/pranjalssh/fast.cu/blob/2dfe5e26aecfd9e5f27bf9d5837deea01acda24b/h100/matmul/matmul_11.cuh#L343-L533))

```{code-block} cuda
:emphasize-lines: 1-4,6-9,11-24,34,38-39,43,53-54,60,67-68,78

template<int NUM_SM, int BM, int BN, int TM, int TN>
struct Schedule<2, NUM_SM, BM, BN, TM, TN> {
    int it;
    int *space;

    __device__ __forceinline__ Schedule(int M, int N, int block, int *_space) {
        it = 0;
        space = _space;
    }

    __device__ __forceinline__ bool next(int &block_m, int& block_n) {
        if (it >= SPACE_LEN) {
            return false;
        }
        int now = space[it];
        if (now == -1) {
            return false;
        }
        block_m = now >> 16;
        block_n = (now & ((1<<16)-1));
        ++it;
        return true;
    }
};

// ... struct SMem

template<int BM, int BN, int BK, int NUM_THREADS, int QSIZE, int NUM_SM, int CLUSTER_M, int CLUSTER_N>
__global__  __launch_bounds__(NUM_THREADS) void  __cluster_dims__(CLUSTER_M * CLUSTER_N, 1, 1)
matmulKernel11(int M, int N, int K, const __grid_constant__ CUtensorMap tensorMapC,
               const __grid_constant__ CUtensorMap tensorMapA,
               const __grid_constant__ CUtensorMap tensorMapB, int* dspace) {
    // ... sizes, and pointers into shared memory
    int *space = s.space;

    uint32_t rank;
    asm volatile("mov.u32 %0, %clusterid.x;\n" : "=r"(rank) :);
    // Load schedule for this SM
    if (threadIdx.x < SPACE_LEN) space[threadIdx.x] = dspace[rank*SPACE_LEN+threadIdx.x];

    // ... thread indices and the barriers

    Schedule<2, NUM_SM/CLUSTERS, BM*CLUSTER_M, BN*CLUSTER_N, 16/CLUSTER_M, 8/CLUSTER_N> schedule(M, N, rank, &space[0]);

    // ... the cluster

    // Producer
    if (wg_idx == 0) {
        // ... give registers back
        if (warpgroup_linear_thread_idx == 0) {
            int p = 0;
            int qidx = 0;
            int grid_row_cuda_block_idx, grid_col_cuda_block_idx;
            while (schedule.next(grid_row_cuda_block_idx, grid_col_cuda_block_idx)) {
                // ... go from the pair's tile to this block's own

                for (int NK_iter = 0; NK_iter < NK; ++NK_iter, ++qidx) {
                    // ... load this K tile of A and B
                }
            }
        }
    } else {
        // ... take more registers, and arrive on every empty barrier
        float TMTN_acc[WGM/WGMMA_M][WGMMA_N/16][8];
        int p = 0;
        int qidx = 0;
        int grid_row_cuda_block_idx, grid_col_cuda_block_idx;
        while (schedule.next(grid_row_cuda_block_idx, grid_col_cuda_block_idx)) {
            // ... go from the pair's tile to this block's own
            {
                // ... multiply the first K tile
                ++qidx;
            }
            for (int NK_iter = 1; NK_iter < NK; ++NK_iter, ++qidx) {
                // ... multiply this K tile
            }
            // ... write the finished block tile to C
        }
    }
}
```

```{notes}
if (threadIdx.x < SPACE_LEN) space[threadIdx.x] = dspace[rank*SPACE_LEN+threadIdx.x]; | Brings the list of tiles from global memory into shared memory, once, at the start of the kernel.
  **It is a block-local operation using a cluster-level index.** Each block runs these lines on its own, before the producer and consumer warpgroups separate. All 384 threads reach the `if`, but only threads 0 to 127 do the copy.

  | Variable | Meaning | Range or value |
  |---|---|---|
  | `rank` | cluster index | 0 to 63 |
  | `SPACE_LEN` | maximum schedule capacity per cluster | 128 |
  | `threadIdx.x` | thread index, local to each block | 0 to 383 |
  | `dspace` | global memory, containing all 64 cluster schedules | 128 entries per cluster |
  | `space` | shared memory, containing this cluster's schedule. **Duplicated across both blocks in the pair, each holding an identical, physically separate copy** | 128 entries per block (512 bytes) |
  | `space[0]` to `space[3]` | valid packed cluster tile coordinates | 4 entries, for a 4096 × 4096 C |
  | `space[4]` to `space[127]` | unused schedule entries | all -1 |

  **Both blocks of a pair read the same addresses.** They have the same `rank`, and each numbers its own threads from 0. So they read identical global memory addresses, and each fills its own shared memory.
Schedule<2, NUM_SM/CLUSTERS, BM*CLUSTER_M, BN*CLUSTER_N, 16/CLUSTER_M, 8/CLUSTER_N> | **The tiles follow a Hilbert curve, so that SMs can share loads through the L2 cache.** On the CPU, before the kernel starts, [`createHilbert`](https://github.com/pranjalssh/fast.cu/blob/2dfe5e26aecfd9e5f27bf9d5837deea01acda24b/h100/matmul/matmul_11.cuh#L563-L598) walks once along a curve that visits every 256 × 256 tile of C ({doc}`drawn on the Scheduler page <scheduler>`), and deals the tiles out to the 64 pairs like cards. So the first 64 on the curve run at about the same time, then the next 64, for 4 rounds. At this size, each round is an 8 × 8 square of tiles. The 8 in a row need the same rows of A, and the 8 in a column need the same columns of B. Pairs can't reach each other's shared memory, but all 128 SMs load through the one L2 cache. So once one SM has brought a tile of A or B in from global memory, the others can get it from L2, if they ask before it is pushed out. The 4 tiles on one SM are far apart, but that doesn't matter: a block loads new tiles of A and B for every tile of C anyway.
while (schedule.next(grid_row_cuda_block_idx, grid_col_cuda_block_idx)) | **A block works through 4 tiles of C, not one.** In CUDA C++, each block computes the one tile that `blockIdx` points to, and then it ends. So a 4096 × 4096 C takes 32 × 16 = 512 blocks. Pranjal launches [128](https://github.com/pranjalssh/fast.cu/blob/2dfe5e26aecfd9e5f27bf9d5837deea01acda24b/h100/matmul/matmul_11.cuh#L608) and keeps them running, which is called a persistent kernel. Each has one of the H100's 132 SMs to itself, because one block takes nearly all of an SM's registers and shared memory. Each block goes round the `while` loop 4 times. Each time, `schedule.next` picks a tile of C for the pair, and the lines on page 7 turn that into this block's own tile, in place of `blockIdx`. Then `NK_iter` goes through all 64 K tiles for it.
float TMTN_acc[WGM/WGMMA_M][WGMMA_N/16][8]; | **The block stays, so the loader can start on the next tile early.** Each multiplying thread still computes 128 outputs of a block tile, as in CUDA C++, where they are 4 layers of 8 × 4. But there, an SM gets its next tile when the GPU starts a new block on it, and a new block has nothing in shared memory yet. Here, the same block stays and asks `schedule.next`, so each thread computes 4 × 128 = 512 outputs, reusing the same `TMTN_acc`. The loader can already be loading for the next tile of C while the other two warpgroups are still multiplying, and `qidx` and `p` just carry on.
multiply the first K tile | **Nobody has to sync on which tile of C this is.** The loading thread and all 256 multiplying threads each call `schedule.next` themselves. They read the same list in the same order, so they all get the same answer, even if one gets there earlier. Only two of them use it: thread 0, to load the right parts of A and B, and thread 128, to write the finished block tile to C. `wgmma` never uses `grid_row_cuda_block_idx` or `grid_col_cuda_block_idx`. It multiplies whatever the loader put in shared memory.

  **Who is who in one block.** `--wg_idx` takes 1 off, so the consumers are 1 and 2 at the top of the kernel, and 0 and 1 when they multiply:

  | | Threads | `wg_idx` at the top | `wg_idx` after `--wg_idx` | Job |
  |---|---|---|---|---|
  | Producer | 0 to 127 | 0 | not changed | thread 0 loads A and B, and the other 127 do nothing |
  | Consumer 0 | 128 to 255 | 1 | 0 | multiplies the upper 64 rows of the block tile |
  | Consumer 1 | 256 to 383 | 2 | 1 | multiplies the lower 64 rows |

  **These are all the places where somebody does wait:**

  | Who waits | For whom, and why | Line |
  |---|---|---|
  | all 384 threads of both blocks, once | each other, until the list and the barriers are ready | `barrier.cluster.wait` (page 7) |
  | consumers 0 and 1, once | the producer, to give back registers that they need | `warpgroup_reg_alloc` (page 8) |
  | thread 0 of the producer | all 4 consumers of the pair, 2 in each block, to finish with the old A and B tiles in place `qidx` | `wait(&empty[qidx], p)` (page 8) |
  | consumer 0 and consumer 1, each on its own | TMA, to bring the new A and B tiles into place `qidx` | `wait(&full[qidx], p)` (page 8) |
  | consumer 0 and consumer 1, each on its own | its own `wgmma`, to finish before it reports the A and B tiles as used | `warpgroup_wait()` (page 8) |
  | thread 128, the first thread of consumer 0 | TMA, to finish copying the block tile before out of `sC` | `cp.async.bulk.wait_group 0` (page 10) |
  | consumers 0 and 1, all 256 threads | each other, until both halves of `sC` are written | `bar.sync 1, 256` (page 10) |

  **While they multiply, the two consumers never wait for each other.** They only meet in the last row, once for each block tile. The producer never waits there. It may already be loading for the next tile of C.

  **That is enough to keep everyone on the right tile of C too.** The producer loads the K tiles, each one an A tile and a B tile, in the same order as the consumers multiply them. So the next K tile to arrive is always the next one they need.
```
:::

:::{page} The epilogue: from `TMTN_acc` to C
:number: 10
:shade: teal
:intro: Once all 64 K tiles are added up, each thread holds 128 finished outputs in `TMTN_acc`. In CUDA C++, every thread writes its own straight to C. Here the threads first put them together into one tile in shared memory, `sC`, and TMA copies that tile to C in one go. Teal is the writing, on both sides. A comment marks each part that is left out.

**CUDA C++**

```{code-block} cuda
:emphasize-lines: 9-20,22-30,32-55

template <typename T, size_t BN, size_t BM, size_t BK, size_t WN, size_t WM,
          size_t TN, size_t TM, size_t NT_PER_WN, size_t NT_PER_WM>
__global__ void gemm_v06_vectorized(
    size_t M, size_t N, size_t K, T alpha, T const* A, size_t lda,
    T const* B, size_t ldb, T beta, T* C, size_t ldc)
{
    // ... sizes, thread indices, and the whole NK_iter loop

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

**Pranjal's kernel, with your names** (lines [343–533](https://github.com/pranjalssh/fast.cu/blob/2dfe5e26aecfd9e5f27bf9d5837deea01acda24b/h100/matmul/matmul_11.cuh#L343-L533))

```{code-block} cuda
:emphasize-lines: 18,20-21,23-30,32-33,36-37,40-41,44-45,47-51,53-56

template<int BM, int BN, int BK, int NUM_THREADS, int QSIZE, int NUM_SM, int CLUSTER_M, int CLUSTER_N>
__global__  __launch_bounds__(NUM_THREADS) void  __cluster_dims__(CLUSTER_M * CLUSTER_N, 1, 1)
matmulKernel11(int M, int N, int K, const __grid_constant__ CUtensorMap tensorMapC,
               const __grid_constant__ CUtensorMap tensorMapA,
               const __grid_constant__ CUtensorMap tensorMapB, int* dspace) {
    // ... sizes, pointers, barriers, the schedule and the cluster

    // Producer
    if (wg_idx == 0) {
        // ... load the K tiles
    } else {
        // ... set up TMTN_acc, qidx and p
        int grid_row_cuda_block_idx, grid_col_cuda_block_idx;
        while (schedule.next(grid_row_cuda_block_idx, grid_col_cuda_block_idx)) {
            // ... go from the pair's tile to this block's own
            // ... multiply all 64 K tiles

            asm volatile("cp.async.bulk.wait_group 0;");

            int warp_linear_thread_idx = warpgroup_linear_thread_idx % 32, warp = warpgroup_linear_thread_idx / 32;
            int row = warp*16 + warp_linear_thread_idx / 4;

            bf16* block_sC = sC + wg_idx*WGM*BN;
            #pragma unroll
            for (int m_it = 0; m_it < WGM/WGMMA_M; ++m_it) {
                int yo = m_it*WGMMA_M;
                #pragma unroll
                for (int w = 0; w < WGMMA_N; w+=16) {
                    int col = w + 2*(warpgroup_linear_thread_idx % 4);
                    #define ST(i, j, v) block_sC[(j)*WGM + (i) + yo] = v

                    ST(row, col, TMTN_acc[m_it][w/16][0]);
                    ST(row+8, col, TMTN_acc[m_it][w/16][2]);


                    ST(row, col+1, TMTN_acc[m_it][w/16][1]);
                    ST(row+8, col+1, TMTN_acc[m_it][w/16][3]);


                    ST(row, col+8, TMTN_acc[m_it][w/16][4]);
                    ST(row+8, col+8, TMTN_acc[m_it][w/16][6]);


                    ST(row, col+9, TMTN_acc[m_it][w/16][5]);
                    ST(row+8, col+9, TMTN_acc[m_it][w/16][7]);

                    #undef ST
                }
            }
            // Wait for all 256 consumer threads to reach here
            asm volatile("bar.sync 1, 256;\n");

            if (threadIdx.x == 128) {
                store_async(&tensorMapC, (bf16*)&sC[0], grid_row_cuda_block_idx*BM, grid_col_cuda_block_idx*BN);
                asm volatile("cp.async.bulk.commit_group;");
            }
        }
    }
}
```

```{notes}
asm volatile("cp.async.bulk.wait_group 0;"); | **Every block tile goes out through the same `sC`, so the tile before it has to be gone first.** `sC` is one tile in shared memory. Here is what happens to it over two block tiles:

  | Step | What happens | `sC` |
  |---|---|---|
  | 1 | The first block tile is finished. All 256 multiplying threads copy their totals from `TMTN_acc` into `sC`, with the `ST` lines below. | being filled |
  | 2 | Thread 128 tells TMA to copy `sC` to C in global memory. The block doesn't wait, and moves on. | being copied |
  | 3 | The block multiplies the whole second block tile: 4096 / 64 = 64 K tiles, with 4 `BK_wgmma_iter` steps in each. All of it adds up in `TMTN_acc`, which is in registers. | being copied, and nobody writes to it |
  | 4 | The second block tile is finished, and about to go into `sC`. This line waits until the copy from step 2 is done. For the first block tile there is no copy yet, so nothing waits. | has to be free |

  **The bug: only thread 128 waits here.** `wait_group` only waits for copies that the same thread started. The other 255 threads go straight on to the `ST` lines, so they could write over a tile that TMA is still copying. Say one place in `sC` holds 5 for the first block tile, and should hold 9 for the second:

  | | What should happen | What could happen |
  |---|---|---|
  | 1 | TMA reads the 5, and puts it in the first tile's place in C | a thread writes the 9 over the 5, before TMA gets there |
  | 2 | a thread writes the 9 into `sC` | TMA reads the 9, and puts it in the first tile's place in C |
  | 3 | TMA puts the 9 in the second tile's place in C | TMA puts the 9 in the second tile's place in C |
  | The first tile has | 5 | 9, which is wrong |

  Thread 128's own 128 outputs are always right, because it waits, and no other thread writes to its places. The other 255 × 128 = 32,640 could be wrong.

  **The fix is one line:** `asm volatile("bar.sync 1, 256;\n");` straight after this one. It is the same line that is already further down. All 256 threads then stop until thread 128 gets there, and it only gets there once the copy is done. [NVIDIA's version](https://github.com/NVIDIA/cutlass/blob/c01754ffdfe8dfb16b5e26b73ffea8028f687a55/include/cutlass/epilogue/collective/sm90_epilogue_tma_warpspecialized.hpp#L869-L875) has a barrier in the same place.

  **Why it is hard to notice.** With K = 4096, step 3 takes very roughly 14 times as long as the copy, going by the H100's published speeds, so the copy should be long done. With K = 256 they would take about as long as each other. This comes from reading the compiled code. It hasn't been tested on a GPU.

  **This isn't the only gap.** There are three more like it, around `sC` and at the end of the kernel. [Beside NVIDIA's CuTe DSL](cute-dsl.md#10-what-matmul_11-leaves-out-and-what-covers-it) goes through all four, with the lines that close them, and shows each one going wrong in a simulator.
int row = warp*16 + warp_linear_thread_idx / 4; | **The hardware decides which outputs a thread holds.** In CUDA C++, a thread's 128 outputs are 4 register tiles of 8 × 4, and you chose where they go. With `wgmma`, each warp gets a strip of 16 rows and 256 columns, and the strip is cut into 16 squares of 16 × 16. In each square, a thread holds 8 outputs: two columns next to each other, the same two 8 columns further on, and all of that again 8 rows down. That is why `row` and `col` look different from your `MN_row_idx` and `MN_col_idx`.

  Take thread 101 of a warpgroup, which is thread 5 of warp 3. `row` is 3 × 16 + 5 / 4 = 49, and in the first square `col` is 2 × (101 % 4) = 2:

  | `TMTN_acc[0][0][...]` | Row | Columns |
  |---|---|---|
  | `[0]` and `[1]` | 49 | 2 and 3 |
  | `[2]` and `[3]` | 57 | 2 and 3 |
  | `[4]` and `[5]` | 49 | 10 and 11 |
  | `[6]` and `[7]` | 57 | 10 and 11 |

  The loop over `w` does the same for the other 15 squares, 16 columns further on each time. So 16 × 8 = 128 outputs per thread.
bf16* block_sC = sC + wg_idx*WGM*BN; | **Each warpgroup fills its own half of `sC`.** `wg_idx` is 0 or 1 here, as on page 4. One half is `WGM * BN` = 64 × 256 = 16384 outputs, so the second warpgroup starts at 16384. The halves are kept apart, and not mixed row by row, because TMA takes the tile in pieces that are 64 rows high.
#define ST(i, j, v) block_sC[(j)*WGM + (i) + yo] = v | **`ST` stores one output, column by column.** `i` is the row and `j` is the column inside this half. `(j)*WGM` skips `j` whole columns of 64, and `i` goes down the column. In CUDA C++ it is the other way round: `MN_row_idx * ldc + MN_col_idx` skips whole rows. So Pranjal's C is stored by columns, and yours by rows. `yo` is 0 here, because `m_it` is only ever 0. `v` is FP32 and `sC` is BF16, so this is also where each total is rounded.
asm volatile("bar.sync 1, 256;\n"); | **This is a `__syncthreads()` for the 256 multiplying threads only.** The tile can't go out until both halves are written. A real `__syncthreads()` waits for the whole block, but the loader never comes here. It may already be loading for the next tile of C.

  **It makes the threads wait, but not for TMA to see what they wrote.** PTX has a line of its own for that, `fence.proxy.async.shared::cta`. NVIDIA's kernel runs it just before this barrier, and Pranjal's leaves it out. [Beside NVIDIA's CuTe DSL](cute-dsl.md#three-bugs-to-recognise) explains what could go wrong.
store_async(&tensorMapC, (bf16*)&sC[0], grid_row_cuda_block_idx*BM, grid_col_cuda_block_idx*BN); | **One thread sends the whole tile.** Thread 128 is the first thread of the first multiplying warpgroup. It gives TMA the top left corner of this block's tile in C, and TMA copies all 128 × 256 outputs. `commit_group` closes the copy into a group, which is what `wait_group` waits for next time round.

  **The adding up is already done.** All 64 K tiles were added up in `TMTN_acc`, in registers. So what goes out is the finished total, and each output in C is written only once. Your CUDA C++ kernel computes `C = alpha * A * B + beta * C`, so it reads the old value of C and adds that in too. Pranjal's computes `C = A * B`, so whatever was in C before is replaced.
```
:::

:::{page} Backpressure: data goes down, and room comes back up
:number: 11
:intro: Page 9 listed every wait in the kernel. Here they are on the path that the data takes. The boxes are the memory of both blocks of a pair, side by side: the 3 places in shared memory, the registers and `sC`, with global memory above and below. The steps in the middle are the same for both. Black arrows are data moving down. Red arrows go back up, and say that there is room again. A red ring is a wait, where somebody can stop. Your [block-scaled chapter](../block-scaled/pipelines.md#backpressure) explains the same idea for its kernel: when one part falls behind, the part before it has to stop too.

```{image} wgmma-loops.svg
:alt: The two blocks of a pair side by side, each with its own shared memory, registers and sC. Global memory with A and B is above both, and C is below both. Each producer waits on its own empty until there is room. Each block loads its own A, and one B goes to both. This happens for each K tile, in the NK_iter loop from 0 to 63, where NK is K / BK = 4096 / 64 = 64. The consumers wait on full, and multiply into TMTN_acc in their registers. Then warpgroup_wait and arrive_cluster send 2 reports up to empty in their own block, and 2 across to empty in the other block. Once for each block tile, after the NK_iter loop, thread 128 waits with wait_group 0 until there is room in sC, all 256 threads write their totals, bar.sync waits for both halves, and TMA copies sC out to C. When the copy is done, sC has room again.
:target: ../../_images/wgmma-loops.svg
```

**Every wait asks one of two questions: is it full here, or is there room there?** Before data can move from one box to the next, the box it leaves has to be full, and the box it goes to has to have room. That is all that the waits are for:

| Data moves from | Is it full here? | Is there room there? |
|---|---|---|
| global memory to place `qidx` | always | `wait(&empty[qidx], p)` |
| place `qidx` to the registers | `wait(&full[qidx], p)` | always: the same threads have already written the old totals out |
| the registers to `sC` | `warpgroup_wait()` | `cp.async.bulk.wait_group 0` |
| `sC` to global memory | `bar.sync 1, 256` | always |

**Each block has its own shared memory, but it can reach into the other's to report on `empty`.** After each K tile, each consumer waits for its own 4 `wgmma` with `warpgroup_wait()`. Then it reports with `arrive_cluster`, twice: its thread 0 to one block, and its thread 1 to the other. So `empty[qidx]` gets 2 reports from its own block and 2 from across. It needs all 4, because one load of B goes into both blocks (page 7). Only the reports and B cross over. Everything from the registers down is each block's own.

**The consumers do two of the four moves, and that links them.** They empty the places, and after 64 K tiles they also fill `sC`. They can't do both at once. So while they are stuck at `sC`, nobody empties the places. In your block-scaled kernel, the totals are in tensor memory, and other warps write them out, so the multiplying can carry on. Here they are in the consumers' own registers, `TMTN_acc`, so the consumers have to do it themselves.

**Say one copy never finishes.** Nothing stops straight away. This is the same picture when it happens in the lower block, at the moment when everyone has come to a stop. You can see what each memory holds. Nothing comes along a dashed arrow any more. The numbers show how it got there, from the bottom up:

```{image} wgmma-stuck.svg
:alt: The same two blocks with one copy stuck in the lower block. 1, at the bottom: TMA never finishes copying the lower block's first block tile out of sC. 2: its thread 128 stops at wait_group 0. 3: its other 255 threads write over sC and stop at bar.sync. 4: its registers hold the finished second block tile, and the third can't start. 5: it sends no more reports, to either block. 6, at the top: its producer stops, because its 3 places hold K tiles 0, 1 and 2 with 2 of 4 reports each. 7: the upper block's producer stops for the same reason, 3 K tiles into its third block tile.
:target: ../../_images/wgmma-stuck.svg
```

1. TMA never finishes copying the first block tile out of `sC`. Nobody notices yet. The consumers carry on and multiply all 64 K tiles of the second one, because those totals go into their registers, `TMTN_acc`, and not into `sC`.
2. Now those totals have to go into `sC`, so thread 128 stops at `wait_group 0`.
3. The other 255 threads don't stop. They write their totals over `sC` anyway, which is the bug on page 12. Then they stop at `bar.sync`, waiting for thread 128.
4. So neither consumer gets back to the `wgmma` for the third block tile. The second one is still in their registers.
5. Without a `wgmma` there is nothing to report, to either block.
6. The producer has loaded K tiles 0, 1 and 2, one into each place. K tile 3 has to go where K tile 0 is, and that place never gets its 4 reports. So the producer stops.
7. The upper block stops too, although its own copies are fine. Its consumers multiply those 3 K tiles and report, but each place still needs the 2 reports from the lower block.

**What travels back is a missing report.** A stuck consumer doesn't send a "stop". It just never says that it is done with a place. So the producer carries on until it wants that place again, and only then does it stop.

**A copy that is only a bit late stops nobody.** Between TMA and the consumers there is a whole block tile of room: a copy has as long as 64 K tiles take. Between the consumers and the producer there are 3 K tiles of room, one for each place. The producer uses that room while the consumers write into `sC`: it can already load the first K tiles of the next block tile.

**Two of the waits on page 9 aren't here.** `barrier.cluster.wait` and `warpgroup_reg_alloc` happen once, at the start, before anything is in the pipeline.
:::

:::{page} What the kernel leaves out: four gaps in the waits
:number: 12
:intro: Pranjal presents this kernel as working, and his test program compares every value of C with cuBLAS. But in four places nothing in the code makes sure that C comes out right. It relies on timing, or on how the kernel is launched. The grey lines aren't in his file. They are what would close each gap, and everything else is his. Each annotation is one gap: what could go wrong, what closes it, what hides it, and how sure that is. A comment marks each part that is left out.

```{image} gaps.svg
:alt: The memory and the moves from page 11, with a number at each of the four gaps. 1: at wait_group 0, only thread 128 waits and the other 255 go past. 2: TMA may not see what the threads have just written. 3: nobody waits for the last copy. 4: the other block can be gone before the last reports get there.
:target: ../../_images/gaps.svg
```

**Pranjal's kernel, with your names, and the missing lines in grey** (his lines are in [343–533](https://github.com/pranjalssh/fast.cu/blob/2dfe5e26aecfd9e5f27bf9d5837deea01acda24b/h100/matmul/matmul_11.cuh#L343-L533))

```{code-block} cuda
:class: not-his
:emphasize-lines: 23,27,38-40

template<int BM, int BN, int BK, int NUM_THREADS, int QSIZE, int NUM_SM, int CLUSTER_M, int CLUSTER_N>
__global__  __launch_bounds__(NUM_THREADS) void  __cluster_dims__(CLUSTER_M * CLUSTER_N, 1, 1)
matmulKernel11(int M, int N, int K, const __grid_constant__ CUtensorMap tensorMapC,
               const __grid_constant__ CUtensorMap tensorMapA,
               const __grid_constant__ CUtensorMap tensorMapB, int* dspace) {
    // ... sizes, pointers, barriers, the schedule and the cluster

    // Producer
    if (wg_idx == 0) {
        // ... load the K tiles
    } else {
        // ... set up TMTN_acc, qidx and p
        int grid_row_cuda_block_idx, grid_col_cuda_block_idx;
        while (schedule.next(grid_row_cuda_block_idx, grid_col_cuda_block_idx)) {
            // ... go from the pair's tile to this block's own
            // ... multiply the first K tile
            for (int NK_iter = 1; NK_iter < NK; ++NK_iter, ++qidx) {
                // ... multiply this K tile
                if (warpgroup_linear_thread_idx < CLUSTERS) arrive_cluster(&empty[qidx], warpgroup_linear_thread_idx);
            }

            asm volatile("cp.async.bulk.wait_group 0;");
            asm volatile("bar.sync 1, 256;\n");

            // ... every thread writes its totals into sC

            asm volatile("fence.proxy.async.shared::cta;");
            // Wait for all 256 consumer threads to reach here
            asm volatile("bar.sync 1, 256;\n");

            if (threadIdx.x == 128) {
                store_async(&tensorMapC, (bf16*)&sC[0], grid_row_cuda_block_idx*BM, grid_col_cuda_block_idx*BN);
                asm volatile("cp.async.bulk.commit_group;");
            }
        }
    }

    asm volatile("cp.async.bulk.wait_group 0;");
    asm volatile("barrier.cluster.arrive;\n" : :);
    asm volatile("barrier.cluster.wait;\n" : :);
}
```

```{notes}
asm volatile("cp.async.bulk.wait_group 0;"); ... asm volatile("bar.sync 1, 256;\n"); | **Gap 1: only thread 128 waits for TMA.** Every block tile goes out through the same `sC`. So before the second one goes in, TMA has to be done copying the first one out. All 256 multiplying threads run `wait_group 0`, but it only waits for copies that the same thread started, and only thread 128 started one. The other 255 go straight on and write.

  **What could go wrong: a value that is too new.** Say one place in `sC` holds 5 for the first block tile, and should hold 9 for the second:

  | | What should happen | What could happen |
  |---|---|---|
  | 1 | TMA reads the 5, and puts it in the first tile's place in C | a thread writes the 9 over the 5, before TMA gets there |
  | 2 | a thread writes the 9 into `sC` | TMA reads the 9, and puts it in the first tile's place in C |
  | 3 | TMA puts the 9 in the second tile's place in C | TMA puts the 9 in the second tile's place in C |
  | The first tile has | 5 | 9, which is wrong |

  Thread 128's own 128 outputs are always right, because it waits, and no other thread writes to its places. The other 255 × 128 = 32,640 could be wrong.

  **What closes it: `bar.sync 1, 256`, straight after.** It takes both lines, because they wait for different things:

  | Line | Who waits | For what |
  |---|---|---|
  | `cp.async.bulk.wait_group 0` | thread 128 | TMA, to finish copying |
  | `bar.sync 1, 256` | the other 255 threads | thread 128 |

  `bar.sync` on its own wouldn't help. It only makes threads wait for other threads, and TMA isn't a thread. It never arrives at a barrier. All 256 would line up, go on together, and write over `sC` while TMA may still be copying it. [NVIDIA's version](https://github.com/NVIDIA/cutlass/blob/c01754ffdfe8dfb16b5e26b73ffea8028f687a55/include/cutlass/epilogue/collective/sm90_epilogue_tma_warpspecialized.hpp#L869-L875) has both steps, in this order.

  **What hides it: time.** With K = 4096, the multiplying in between takes very roughly 14 times as long as the copy, going by the H100's published speeds. With K = 256 they would take about as long as each other.

  **How sure:** the rule is in [PTX](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html), under `cp.async.bulk.wait_group`. In the simulator, with the copies as late as the kernel allows, 119,666 of 262,144 values of C came out wrong, and none with this line.
asm volatile("fence.proxy.async.shared::cta;"); | **Gap 2: nothing makes sure that TMA sees what the threads wrote.** Threads and TMA reach shared memory by two separate paths, which PTX calls the generic proxy and the async proxy. `bar.sync` says that every thread has got this far. It doesn't say that what they wrote can be seen from TMA's path yet.

  **What could go wrong: a value that is too old.** It is gap 1 the other way round. Take the same place in `sC`, with 5 from the first block tile, where a thread has just written 9 for the second:

  | | Gap 1 | Gap 2 |
  |---|---|---|
  | TMA is copying | the first block tile | the second block tile |
  | It should read | 5 | 9 |
  | It could read | 9, because a thread wrote it too early | 5, because it can't see the 9 yet |
  | Wrong in C | the first block tile | the second block tile |

  **What closes it: one fence, just before the barrier that is already there.** All 256 threads run it, and then they meet at `bar.sync`. So by the time thread 128 starts the copy, what every thread wrote is ready for TMA. NVIDIA's kernel has the fence in this place. Colfax's has it after the barrier, in the one thread that starts the copy. Either way, a fence and a barrier come between the writing and the copy.

  **What hides it:** nothing in the code. If the kernel passed his test, the values landed in time on those runs.

  **How sure:** the rule is in [PTX](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html), under proxies. PyTorch's developers [found the same fence missing](https://dev-discuss.pytorch.org/t/race-conditions-in-persistent-kernels/3355) in some of their own looping kernels, on the loading side, and there it did give wrong outputs. In the simulator, where TMA only sees a value after a fence, all 262,144 values of C are wrong without it, and none with it. That is the strictest reading of the rule, not a picture of what an H100 does.
asm volatile("cp.async.bulk.commit_group;"); ... asm volatile("cp.async.bulk.wait_group 0;"); | **Gap 3: nobody waits for the last copy.** Each copy is waited for when the next block tile is finished. After the last one there is no next one. Thread 128 starts the copy, the `while` loop ends, and so does the block. TMA may still be reading its `sC`.

  **What could go wrong: another block writes over the last tile.** Once a block has ended, its shared memory can go to a block that is waiting for the SM. If that one writes where `sC` was before TMA has read it, its values end up in C.

  **What closes it: `wait_group 0` once more, at the very end.** Every thread runs it, but again only thread 128 has a copy to wait for.

  **What hides it: nobody is waiting.** The kernel always starts 128 blocks. An H100 SXM has 132 SMs, so each block gets one to itself, and no other takes its place. The PCIe H100 has 114, so at least 14 blocks have to wait for one. Even then, a new block of this same kernel only writes into `sC` after 64 K tiles of its own.

  **How sure:** this is the mildest of the four, and may be fine. PTX only says that shared memory lasts as long as its block. Colfax leaves this wait out, because its kernel ends right after the copy. NVIDIA's kernel has it.
asm volatile("barrier.cluster.arrive;\n" : :); ... asm volatile("barrier.cluster.wait;\n" : :); | **Gap 4: nobody waits for the other block's last arrives.** Each consumer arrives on `empty` in both blocks, with the `arrive_cluster` line above (page 8). The producer waits for those arrives, but only when it wants to use a place again. After the last K tile it never does. So for the last 3 K tiles, one in each place, nobody checks that the other block's arrives have come.

  **What could go wrong: an arrive lands in memory that isn't the block's any more.** The two blocks can be up to 3 K tiles apart. Say the upper block finishes and ends, while the lower one still has the last 3 to multiply:

  | | |
  |---|---|
  | Arrives still on their way to the upper block | 3 K tiles × 2 consumers = 6 |
  | Where they land | where the upper block's `empty` barriers were |
  | If a new block of this kernel has that memory now | one of its own `empty` barriers could count an arrive too many. It would open after 3 of its 4 consumers, and its producer could load over a K tile that the fourth is still using |
  | If nobody has it | nothing happens |

  **What closes it: both blocks wait for each other before they end.** These are the same two lines as at the start of the kernel, where the blocks wait until both have set up their barriers (page 7). They come after gap 3's line. So thread 128 only arrives once its copy is done, and both blocks stay until both last copies are out.

  **What hides it:** the same as gap 3. With 128 blocks on 132 SMs, nobody takes over the memory.

  **How sure:** the rule is in [PTX](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html), under clusters: a block that uses another's shared memory has to make sure that the other one hasn't ended. Colfax's multicast kernel ends with the same barrier, and NVIDIA's waits for all its `empty` barriers. In a small model of the waits, with the lower block as slow as it can be, 4 to 6 of its arrives came after the upper one had ended, and none did with these lines.
```

**Two are in the loop, and two are at the end.** Gaps 1 and 2 come round with the block tiles, on either side of `sC`: one is about writing into it too early, the other about reading it too early. Gaps 3 and 4 are only there when a block ends, while its copy or its partner still needs it.

**What was checked.** The kernel compiles with the five grey lines, and the waits come out in this order. The simulator is the one from [Beside NVIDIA's CuTe DSL](cute-dsl.md#both-kernels-in-a-simulator): it runs the compiled kernel on a CPU, for 512 × 512 matrices, and makes each copy as late as the rules allow. Nothing here ran on a GPU. So this doesn't show any of the four going wrong on a real H100, and it doesn't say what the grey lines cost in speed.

**One difference that isn't a gap.** NVIDIA's kernel has a fence after it sets up its barriers, `fence.mbarrier_init`, and Pranjal's has none. But NVIDIA's `barrier.cluster.arrive` is marked `relaxed`, which orders nothing by itself. Pranjal's is the plain one, and that does the ordering as well.
:::

:::{page} The whole kernel: every line in the colour of its page
:number: 13
:intro: These are all the lines that this chapter explains, with nothing left out. Each colour is a page, and the number at the start of a colour says which one. The two lines with no colour are the start of the function, which every page shows.

<p class="map-key"><a class="shade-pink" href="#page-4">4. Multiplying <b>60</b></a> <a class="shade-blue" href="#page-5">5. Loading <b>23</b></a> <a class="shade-orange" href="#page-7">7. The cluster <b>27</b></a> <a class="shade-green" href="#page-8">8. The pipeline <b>26</b></a> <a class="shade-yellow" href="#page-9">9. The schedule <b>32</b></a> <a class="shade-teal" href="#page-10">10. The epilogue <b>28</b></a></p>

**Pranjal's kernel, with your names** (lines [309–533](https://github.com/pranjalssh/fast.cu/blob/2dfe5e26aecfd9e5f27bf9d5837deea01acda24b/h100/matmul/matmul_11.cuh#L309-L533))

```{literalinclude} matmul_11.cuh
:language: cuda
:lines: 309-533
:lineno-start: 309
:emphasize-lines: 1-4,6-9,11-24,26-33,37-42,44-48,50-53,55-57,59-66,69,71-73,75-89,91-93,95-103,105-182,184,186-187,189-196,198-199,202-203,206-207,210-211,213-217,219-225
:class: yellow-9-1-22 blue-5-23-30 pink-4-31-33 orange-7-34-36 blue-5-37-40 yellow-9-41-41 orange-7-42-43 yellow-9-44-45 pink-4-46-48 green-8-49-54 orange-7-55-56 yellow-9-57-57 orange-7-58-60 pink-4-61-62 green-8-63-64 blue-5-65-65 green-8-66-67 orange-7-68-71 yellow-9-72-73 orange-7-74-75 blue-5-76-76 green-8-77-78 blue-5-79-79 orange-7-80-84 blue-5-85-87 orange-7-88-91 blue-5-92-95 yellow-9-96-96 blue-5-97-97 pink-4-98-98 green-8-99-100 pink-4-101-102 green-8-103-107 yellow-9-108-109 orange-7-110-111 pink-4-112-112 green-8-113-114 pink-4-115-140 green-8-141-142 pink-4-143-144 green-8-145-146 pink-4-147-163 green-8-164-164 pink-4-165-165 teal-10-166-193 yellow-9-194-194 pink-4-195-196
```
:::
