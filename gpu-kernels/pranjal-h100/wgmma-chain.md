# From CUDA C++ to `wgmma`

:::{page} One warpgroup: from CUDA C++ to `wgmma`
:number: 1
:intro: The chain follows thread `101` of block `(24, 5)`. In the CUDA C++ column, one piece is coloured at each step: the one that thread is in. In the `wgmma` column, every piece is coloured, because one instruction does them all.

```{image} wgmma-chain.svg
:alt: Two columns zoom in side by side, from the matrix C to the outputs one thread writes. On the left is CUDA C++, where thread 101 finds its block tile, warp, layer, place in the layer and row of its register tile, and the five jumps add up to row 1546, column 1508. Beside it, the 64 by 16 tile of A and the 16 by 256 tile of B meet at the block tile of C, sharing the side K. On the right is one wgmma m64n256k16 instruction, which covers the whole 64 by 256 block tile, so every warp, layer, thread and register tile is coloured.
:target: ../../_images/wgmma-chain.svg
```
:::

:::{page} One warpgroup in code: one `wgmma` replaces the `BK_iter` loop
:number: 4
:intro: The first block is the main loop of {doc}`gemm_v06_vectorized <../cuda-gemm/rung-5>`, at page 1's sizes. Its pink lines are what one `wgmma` replaces. The second block is the same loop with `wgmma`, and its pink lines are what takes their place. They do all 16 values of K for the whole 64 × 256 block tile. Its `// ...` is where the loader goes.

**CUDA C++**

```{code-block} cuda
:emphasize-lines: 7-56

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
```

**With `wgmma`**

```{code-block} cuda
:emphasize-lines: 5-8

for (size_t NK_iter{0U}; NK_iter < NK; ++NK_iter) {
    // ...
    __syncthreads();

    warpgroup_arrive();
    wgmma<BN, 1, 1, 1, 0, 0>(TMTN_acc, &BMBK_shared[0][0], &BNBK_shared[0][0]);
    warpgroup_commit_batch();
    warpgroup_wait();

    __syncthreads();
}
```

**The shared tiles are turned round.** `BKBM_shared[BK][BM]` becomes `BMBK_shared[BM][BK]`, and B becomes `BNBK_shared[BN][BK]`, so the 16 values of K for one row sit side by side. `wgmma` is told how they are stored through a descriptor. Pranjal's `make_smem_desc` describes tiles that are 64 values of K wide, so a tile that is 16 wide needs its own.

**The accumulators keep their size but not their layout.** `TMTN_acc[1][4][8][4]` becomes `TMTN_acc[16][8]`. Both are 128 floats per thread, but the hardware decides which outputs they are. In CUDA C++, each warp gets a 64 × 64 square of the block tile. With `wgmma`, each warp gets a strip of 16 × 256, and every thread holds 8 outputs in each of the 16 layers. So writing C needs a different index formula.

**A and B are BF16, but the accumulators are still FP32.** BF16 takes 2 bytes instead of 4, so the tiles are half the size to load and to keep in shared memory. But it is too coarse for a running total: if you keep adding 1 in BF16, the total gets stuck at 256. Each output here adds up 4096 products, one for each value of K, so the total is kept in FP32 and only rounded to BF16 when C is written.
:::

:::{page} Two warpgroups: from CUDA C++ to TMA and `wgmma`
:number: 2
:intro: The chain follows thread `229` of block `(12, 5)`. In the CUDA C++ column, one piece is coloured at each step: the one that thread is in. In the last column, blue is what TMA loads and pink is what one `wgmma` multiplies. `C` is the output. `A` and `B` are the two inputs, and K is the side they share.

```{image} tma-chain.svg
:alt: The index chain for a 128 by 256 block tile with BK = 64, in 6 steps. On the left, CUDA C++ follows thread 229 through the block tile, the K tile it helps to load, its warp, layer, register tile and row. On the right, TMA loads the whole K tile, and 2 warpgroups issue 4 wgmma each, one for every 16 values of K.
:target: ../../_images/tma-chain.svg
```

**How many threads load the K tile in CUDA C++?** Start from page 1, where one warpgroup of 128 threads covers a 64 × 256 block tile. Here M has doubled, so there are 2 warpgroups, which is 8 warps, or 256 threads. `BK` has gone up 4 times, but that adds more passes, not more threads.

**The sizes give the same answer.** The block tile has $128 \times 256 = 2^{15}$ outputs. The register tile is $8 \times 4 = 2^5$, but each thread holds 4 layers of it, so that's $2^7$ outputs per thread. $2^{15} / 2^7 = 2^8 = 256$ threads.

**What does each thread load?** The A tile has $128 \times 64 = 8192$ values. Shared between 256 threads, that's 32 values each, or 8 vectors of 4. In each round, every thread loads one vector, so a thread's next vector is 256 vectors further on. That's 1024 values, or 16 rows down the A tile. The B tile is twice as big, so each thread loads 16 vectors.
:::

:::{page} Two warpgroups in code: TMA loads, 8 `wgmma` multiply
:number: 5
:intro: On page 1, with `BM = 64` and `BK = 16`, the K tile took one `wgmma`. Here `BM = 128` and `BK = 64`, so it takes 8 of the same `wgmma`: 2 down M and 4 along K. `cuda_block_row_warp_idx` is now 0 or 1, and picks the upper or lower 64 rows. Blue is the loading and pink is the multiplying. The `// ...` is the pink loops from page 4.

**CUDA C++**

```{code-block} cuda
:class: tma-1-4 tma-8-8
:emphasize-lines: 2-5,7-9,11

for (size_t NK_iter{0U}; NK_iter < NK; ++NK_iter) {
    load_data_to_shared_memory_transposed_vectorized<T, BN, BM, BK>(
        A, lda, B, ldb, BKBM_shared, BKBN_shared, NK_iter,
        cuda_block_linear_thread_idx, M, N, K);
    __syncthreads();

    for (size_t BK_iter{0U}; BK_iter < 64; ++BK_iter) {
        // ...
    }

    __syncthreads();
}
```

**Pranjal's kernel** (lines [399–420](https://github.com/pranjalssh/fast.cu/blob/2dfe5e26aecfd9e5f27bf9d5837deea01acda24b/h100/matmul/matmul_11.cuh#L399-L420) and [469–490](https://github.com/pranjalssh/fast.cu/blob/2dfe5e26aecfd9e5f27bf9d5837deea01acda24b/h100/matmul/matmul_11.cuh#L469-L490))

```{code-block} cuda
:class: tma-1-20 tma-28-28
:emphasize-lines: 3-21,26-27,34-37,42-44

for (int block_k_iter = 0; block_k_iter < num_blocks_k; ++block_k_iter, ++qidx) {
    if (qidx == QSIZE) { qidx = 0; p ^= 1;}
    wait(&empty[qidx], p);

    expect_bytes(&full[qidx], (BK*BN+BK*BM)*sizeof(bf16));
    if constexpr (CLUSTER_N > 1) {
        uint32_t mask = ((1 << CLUSTER_N) - 1) << (rank_m * CLUSTER_N);
        if (rank_n == 0) {
            load_async_multicast(&sA[qidx*BK*BM], &tensorMapA, &full[qidx], block_k_iter*BK, num_block_m*BM, mask);
        }
    } else {
        load_async(&sA[qidx*BK*BM], &tensorMapA, &full[qidx], block_k_iter*BK, num_block_m*BM);
    }

    if constexpr (CLUSTER_M > 1) {
        if (rank_m == 0) {
            load_async_multicast(&sB[qidx*BK*BN], &tensorMapB, &full[qidx], block_k_iter*BK, num_block_n*BN, col_mask << rank_n);
        }
    } else {
        load_async(&sB[qidx*BK*BN], &tensorMapB, &full[qidx], block_k_iter*BK, num_block_n*BN);
    }
}

for (int block_k_iter = 1; block_k_iter < num_blocks_k; ++block_k_iter, ++qidx) {
    if (qidx == QSIZE) {qidx = 0; p ^= 1; };
    wait(&full[qidx], p);
    warpgroup_arrive();
    #pragma unroll
    for (int m_it = 0; m_it < B_WG_M/WGMMA_M; ++m_it) {
        bf16 *wgmma_sA = sA + qidx*BK*BM + 64*(m_it + wg_idx*B_WG_M/WGMMA_M)*WGMMA_M;
        bf16 *wgmma_sB = sB + qidx*BK*BN;
        #pragma unroll
        for (int bk = 0; bk < BK; bk += 64) {
            #pragma unroll
            for (int k_it = 0; k_it < 64/WGMMA_K; ++k_it) {
                wgmma<WGMMA_N, 1, 1, 1, 0, 0>(d[m_it], &wgmma_sA[k_it*WGMMA_K], &wgmma_sB[k_it*WGMMA_K]);
            }
            wgmma_sA += 64*BM;
            wgmma_sB += 64*BN;
        }
    }
    warpgroup_commit_batch();
    warpgroup_wait();
    if (tid < CLUSTERS) arrive_cluster(&empty[qidx], tid);
}
```

**The first loop only needs the corner of each tile.** One thread of the loading warpgroup runs it. `block_k_iter` is your `NK_iter`, so each pass brings in one K tile. In CUDA C++, every thread has to work out which vectors are its own: it starts at `blockIdx.y * BM` down M and `NK_iter * BK` along K, then adds an offset that depends on its thread index. With [TMA](../colfax/tma.md), only the first part is left. `load_async` is given the corner of the A tile, `num_block_m * BM` down M and `block_k_iter * BK` along K, where `num_block_m` plays the part of `blockIdx.y`. The hardware copies the whole 128 × 64 tile from there, so there is no thread index at all. B works the same way: its 64 × 256 tile starts at `block_k_iter * BK` along K and `num_block_n * BN` across N.

**The copy runs on its own.** `load_async` starts it and moves on, so a `__syncthreads()` couldn't tell you when the tile is there: it waits for threads, and no thread is doing the copying. That is what `expect_bytes` is for. It tells the barrier `full[qidx]` to stay shut until all 49152 bytes of the two tiles have arrived. B uses `load_async_multicast` because two blocks need the same tile of B, so the one with `rank_m == 0` copies it into both.

**The second loop multiplies.** All 256 threads of the other two warpgroups run it. `wait(&full[qidx], p)` takes the place of your first `__syncthreads()`: it lets them through once the K tile has arrived.

**The row index keeps only its first jump.** In CUDA C++, a thread reads A starting at row `cuda_block_row_warp_idx * WM + NLM_iter * LM + layer_row_thread_idx * TM`. Here only the first of those three jumps is left. `wgmma_sA` starts at row `wg_idx * 64`, and `wg_idx` is 0 or 1, just like `cuda_block_row_warp_idx`. It picks the upper or lower 64 rows. The jumps for the layer and the thread are gone, because one `wgmma` covers all 64 rows, and the hardware shares them out between the threads. `wgmma_sB` doesn't use `wg_idx`: both warpgroups need all 256 columns, so they both start at the beginning of the B tile.

**`wg_idx` picks the rows, so `m_it` has nothing to loop over.** There are two ways to cover 128 rows with a `wgmma` that is 64 tall. You can give each 64 rows to a different warpgroup, or have one warpgroup loop over them. Pranjal's code can do both. `wg_idx` already says whether this warpgroup has the upper or lower 64, so the `m_it` loop runs once, and `m_it` is always 0. With only one multiplying warpgroup, it would run twice.

**`k_it` takes the place of `BK_iter`.** `BK_iter` goes through the K tile 1 value at a time, in 64 passes. `k_it` goes through it 16 values at a time, in 4 passes: `k_it = 0` does what `BK_iter` 0 to 15 did, `k_it = 1` does 16 to 31, and so on. Each pass is one `wgmma`. `warpgroup_commit_batch()` puts all 4 in one group, so there is one `warpgroup_wait()` for all of them. Then `arrive_cluster(&empty[qidx], tid)` takes the place of your second `__syncthreads()`: it says that this warpgroup has finished with the K tile.

**Some of the code does nothing at these sizes.** The same kernel can be compiled for other sizes. Here a cluster is 2 blocks down M and 1 across N, so A goes through `load_async` and B goes through `load_async_multicast`. The `bk` loop covers 64 values of K at a time, and `BK` is 64, so it runs once. The two lines after the `k_it` loop move the pointers on for a second pass that never comes.

**`ScaleD = 0` replaces setting `TMTN_acc` to zero.** In CUDA C++, `TMTN_acc` is set to zero before the loop, and every pass adds to it with `+=`. Here `d` is your `TMTN_acc`, and it is never set to zero. Instead, each `wgmma` is told what to do with it by `ScaleD`, the second number in `wgmma<WGMMA_N, 1, 1, 1, 0, 0>`. With 1, it adds to `d`, like `+=`. With 0, it ignores what was in `d` and overwrites it, like `=`.

**The first K tile has its own code.** Only the very first `wgmma` of a block tile needs `ScaleD = 0`. It is fixed when the code is compiled, so Pranjal writes the first K tile out separately, just before this loop: its first `wgmma` has `ScaleD = 0`, and its other 3 have 1. That is why the second loop starts at `block_k_iter = 1`, while the loading loop starts at 0.
:::

:::{page} The swizzle: how TMA lays out A and B in shared memory
:number: 3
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

:::{page} The pipeline: two loops, kept in step by `full` and `empty`
:number: 6
:intro: In CUDA C++, one loop loads a K tile and then multiplies it. Here each job has its own loop, and the two run at the same time. The code is page 5's again, with the new lines in green.

**Pranjal's kernel** (lines [364–490](https://github.com/pranjalssh/fast.cu/blob/2dfe5e26aecfd9e5f27bf9d5837deea01acda24b/h100/matmul/matmul_11.cuh#L364-L490). Each `// ...` is where the schedule and the cluster are set up, which comes later)

```{code-block} cuda
:class: new
:emphasize-lines: 1-2,4-11,15-21,45-55,57-88,111

int wg_idx = threadIdx.x / 128;
int tid = threadIdx.x % 128;

if (threadIdx.x == 0) {
    for (int i = 0; i < QSIZE; ++i) {
        init_barrier(&full[i], 0, 1);
        init_barrier(&empty[i], 0, num_consumers*CLUSTERS);
    }
}
asm volatile("barrier.cluster.arrive;\n" : :);
asm volatile("barrier.cluster.wait;\n" : :);

// ...

// Producer
if (wg_idx == 0) {
    constexpr int num_regs = (num_consumers <= 2 ? 24 : 32);
    warpgroup_reg_dealloc<num_regs>();
    if (tid == 0) {
        int p = 0;
        int qidx = 0;
            // ...
            for (int block_k_iter = 0; block_k_iter < num_blocks_k; ++block_k_iter, ++qidx) {
                if (qidx == QSIZE) { qidx = 0; p ^= 1;}
                wait(&empty[qidx], p);

                expect_bytes(&full[qidx], (BK*BN+BK*BM)*sizeof(bf16));
                if constexpr (CLUSTER_N > 1) {
                    uint32_t mask = ((1 << CLUSTER_N) - 1) << (rank_m * CLUSTER_N);
                    if (rank_n == 0) {
                        load_async_multicast(&sA[qidx*BK*BM], &tensorMapA, &full[qidx], block_k_iter*BK, num_block_m*BM, mask);
                    }
                } else {
                    load_async(&sA[qidx*BK*BM], &tensorMapA, &full[qidx], block_k_iter*BK, num_block_m*BM);
                }

                if constexpr (CLUSTER_M > 1) {
                    if (rank_m == 0) {
                        load_async_multicast(&sB[qidx*BK*BN], &tensorMapB, &full[qidx], block_k_iter*BK, num_block_n*BN, col_mask << rank_n);
                    }
                } else {
                    load_async(&sB[qidx*BK*BN], &tensorMapB, &full[qidx], block_k_iter*BK, num_block_n*BN);
                }
            }
    }
} else {
    constexpr int num_regs = (num_consumers == 1 ? 256 : (num_consumers == 2 ? 240 : 160));
    warpgroup_reg_alloc<num_regs>();
    float d[B_WG_M/WGMMA_M][WGMMA_N/16][8];
    --wg_idx;
    for (int qidx = 0; qidx < QSIZE; ++qidx) {
        if (tid < CLUSTERS) arrive_cluster(&empty[qidx], tid);
    }
    int p = 0;
    int qidx = 0;
        // ...
        {
            if (qidx == QSIZE) {qidx = 0; p ^= 1; };
            wait(&full[qidx], p);
            warpgroup_arrive();
            #pragma unroll
            for (int m_it = 0; m_it < B_WG_M/WGMMA_M; ++m_it) {
                bf16 *wgmma_sA = sA + qidx*BK*BM + 64*(m_it + wg_idx*B_WG_M/WGMMA_M)*WGMMA_M;
                bf16 *wgmma_sB = sB + qidx*BK*BN;
                {
                    wgmma<WGMMA_N, 0, 1, 1, 0, 0>(d[m_it], &wgmma_sA[0], &wgmma_sB[0]);
                    #pragma unroll
                    for (int k_it = 1; k_it < 64/WGMMA_K; ++k_it) {
                        wgmma<WGMMA_N, 1, 1, 1, 0, 0>(d[m_it], &wgmma_sA[k_it*WGMMA_K], &wgmma_sB[k_it*WGMMA_K]);
                    }
                    wgmma_sA += 64*BM;
                    wgmma_sB += 64*BN;
                }
                #pragma unroll
                for (int bk = 64; bk < BK; bk += 64) {
                    #pragma unroll
                    for (int k_it = 0; k_it < 64/WGMMA_K; ++k_it) {
                        wgmma<WGMMA_N, 1, 1, 1, 0, 0>(d[m_it], &wgmma_sA[k_it*WGMMA_K], &wgmma_sB[k_it*WGMMA_K]);
                    }
                    wgmma_sA += 64*BM;
                    wgmma_sB += 64*BN;
                }
            }
            warpgroup_commit_batch();
            warpgroup_wait();
            if (tid < CLUSTERS) arrive_cluster(&empty[qidx], tid);
            ++qidx;
        }
        for (int block_k_iter = 1; block_k_iter < num_blocks_k; ++block_k_iter, ++qidx) {
            if (qidx == QSIZE) {qidx = 0; p ^= 1; };
            wait(&full[qidx], p);
            warpgroup_arrive();
            #pragma unroll
            for (int m_it = 0; m_it < B_WG_M/WGMMA_M; ++m_it) {
                bf16 *wgmma_sA = sA + qidx*BK*BM + 64*(m_it + wg_idx*B_WG_M/WGMMA_M)*WGMMA_M;
                bf16 *wgmma_sB = sB + qidx*BK*BN;
                #pragma unroll
                for (int bk = 0; bk < BK; bk += 64) {
                    #pragma unroll
                    for (int k_it = 0; k_it < 64/WGMMA_K; ++k_it) {
                        wgmma<WGMMA_N, 1, 1, 1, 0, 0>(d[m_it], &wgmma_sA[k_it*WGMMA_K], &wgmma_sB[k_it*WGMMA_K]);
                    }
                    wgmma_sA += 64*BM;
                    wgmma_sB += 64*BN;
                }
            }
            warpgroup_commit_batch();
            warpgroup_wait();
            if (tid < CLUSTERS) arrive_cluster(&empty[qidx], tid);
        }
}
```

**Pranjal adds 128 threads on purpose.** The block tile only needs 256: 2 warpgroups already cover every output, just as they do in CUDA C++. But he launches 384, with [`NUM_THREADS = 128*3`](https://github.com/pranjalssh/fast.cu/blob/2dfe5e26aecfd9e5f27bf9d5837deea01acda24b/h100/matmul/matmul_11.cuh#L604). The extra warpgroup computes no outputs. It is there only to load, so that loading can carry on while the other two multiply. `wg_idx` sends each warpgroup to its job. Warpgroup 0 goes into the `if` and loads, and only its first thread has anything to do. Warpgroups 1 and 2 go into the `else` and multiply. The loader has taken number 0, so `--wg_idx` turns 1 and 2 back into page 5's 0 and 1, for the upper and lower 64 rows. The loader also needs very few registers, while a multiplying thread has to hold 128 totals in `d`. So it drops to 24 per thread, and the others go up to 240. That makes `128 * 24 + 256 * 240 = 64512`, which just fits in the SM's 65536.

**Shared memory is a ring of 3 spaces.** In CUDA C++, it holds one K tile, so the next one can't be loaded until every thread has finished with this one. Here it holds `QSIZE = 3`, and `qidx` says which space a K tile is in. `qidx * BK * BM` jumps to the right tile of A in `sA`, and `qidx * BK * BN` to the right tile of B in `sB`, before any of the jumps on page 5. Both loops go round in the same order, 0, 1, 2, 0, 1, 2, each with its own `qidx`. While K tile 0 is being multiplied in space 0, K tiles 1 and 2 can already be loading into spaces 1 and 2. K tile 3 has to go in space 0 again. If space 0 is still in use, the loader waits there, and never skips ahead to another space.

**Each space has two barriers, `full` and `empty`.** `full[qidx]` holds back the multiplying until all the bytes of a K tile have arrived, which TMA reports by itself. `empty[qidx]` holds back the loading until everyone has finished with the K tile. Everyone is `num_consumers*CLUSTERS` = 4 warpgroups: 2 in this block, and 2 in the block that shares its tile of B. A `wgmma` can't signal a barrier, so the code does it: `warpgroup_wait()` first, then `arrive_cluster`. Every space starts out empty, so the multiplying warpgroups arrive on all 3 `empty` barriers before their loop. Without that, the loader would wait forever to load K tile 0. The same barriers are used again every 3 K tiles, so a wait also has to know which lap it is on. That is `p`, which flips each time `qidx` goes back to 0. Its 0 and 1 only tell one lap from the next, and don't mean empty and full.
:::
