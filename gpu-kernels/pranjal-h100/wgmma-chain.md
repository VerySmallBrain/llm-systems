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
:intro: On page 1, with `BM = 64` and `BK = 16`, the K tile took one `wgmma`. Here `BM = 128` and `BK = 64`, so it takes 8 of the same `wgmma`: 2 down M and 4 along K. `cuda_block_row_warp_idx` is now 0 or 1, and picks the upper or lower 64 rows. Pranjal's code uses your names where there is one, such as `NK_iter` and `TMTN_acc` ({doc}`all the changes <source>`). Blue is the loading and pink is the multiplying. The `// ...` is the pink loops from page 4.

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

**Pranjal's kernel, with your names** (lines [399–420](https://github.com/pranjalssh/fast.cu/blob/2dfe5e26aecfd9e5f27bf9d5837deea01acda24b/h100/matmul/matmul_11.cuh#L399-L420) and [469–490](https://github.com/pranjalssh/fast.cu/blob/2dfe5e26aecfd9e5f27bf9d5837deea01acda24b/h100/matmul/matmul_11.cuh#L469-L490))

```{code-block} cuda
:class: tma-1-20 tma-28-28
:emphasize-lines: 3-21,26-27,34-37,42-44

for (int NK_iter = 0; NK_iter < NK; ++NK_iter, ++qidx) {
    if (qidx == QSIZE) { qidx = 0; p ^= 1;}
    wait(&empty[qidx], p);

    expect_bytes(&full[qidx], (BK*BN+BK*BM)*sizeof(bf16));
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

for (int NK_iter = 1; NK_iter < NK; ++NK_iter, ++qidx) {
    if (qidx == QSIZE) {qidx = 0; p ^= 1; };
    wait(&full[qidx], p);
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
    if (warpgroup_linear_thread_idx < CLUSTERS) arrive_cluster(&empty[qidx], warpgroup_linear_thread_idx);
}
```

```{notes}
for (int NK_iter = 0; NK_iter < NK; ++NK_iter, ++qidx) | One thread of the loading warpgroup runs this loop. One pass loads the K tile for all 8 `wgmma`, and both multiplying warpgroups read from that one copy in shared memory.
expect_bytes(&full[qidx], (BK*BN+BK*BM)*sizeof(bf16)); | Keeps the barrier `full[qidx]` shut until all 49152 bytes are there. A `__syncthreads()` couldn't tell you that: it waits for threads, and no thread is copying.
load_async(&BMBK_shared[qidx*BK*BM] | Each block loads its own A. TMA copies the whole 128 × 64 tile at once, so the code only gives it the tile's top left index.
NK_iter*BK, grid_row_cuda_block_idx*BM); | Where the A tile starts: `NK_iter * BK` along K and `grid_row_cuda_block_idx * BM` down M. `grid_row_cuda_block_idx` plays the part of `blockIdx.y`.
if (rank_m == 0) | Only this block of the pair loads B. In CUDA C++, every block loads its own B.
load_async_multicast(&BNBK_shared[qidx*BK*BN] | Loads the whole 64 × 256 B tile once, into the shared memory of both blocks. They work on two block tiles of C, one above the other, so they need different rows of A but the same tile of B.
NK_iter*BK, grid_col_cuda_block_idx*BN, | Where the B tile starts: `NK_iter * BK` along K and `grid_col_cuda_block_idx * BN` across N.
for (int NK_iter = 1; NK_iter < NK; ++NK_iter, ++qidx) | All 256 threads of the two multiplying warpgroups run this loop. It starts at 1 because Pranjal writes the first K tile out separately, just before it.
wait(&full[qidx], p); | Takes the place of your first `__syncthreads()`. It lets the threads through once the K tile has arrived.
for (int m_it = 0; m_it < WGM/WGMMA_M; ++m_it) | Another way to cover 128 rows, with one warpgroup doing both halves in turn. Here each half has its own warpgroup, so it runs once.
64*(m_it + wg_idx*WGM/WGMMA_M)*WGMMA_M | Moves to this warpgroup's first row of A, `wg_idx * 64`. `wg_idx` is 0 or 1, just like `cuda_block_row_warp_idx`. The jumps for `NLM_iter` and `layer_row_thread_idx` are gone, because one `wgmma` covers all 64 rows.
BNBK_shared + qidx*BK*BN; | No `wg_idx` here, because both warpgroups need all 256 columns of B.
for (int bk = 0; bk < BK; bk += 64) | For K tiles longer than 64. Here `BK` is 64, so it runs once.
for (int BK_wgmma_iter = 0; BK_wgmma_iter < 64/WGMMA_K; ++BK_wgmma_iter) | Takes the place of `BK_iter`. It goes through the K tile 16 values at a time, in 4 passes, instead of 1 value at a time in 64. Each pass is one `wgmma`.
wgmma<WGMMA_N, 1, 1, 1, 0, 0> | The second number is `ScaleD`. With 1, it adds to `TMTN_acc`, like `+=`. With 0, it overwrites it, like `=`, and only the very first `wgmma` of a block tile needs that.
wgmma_BMBK_shared += 64*BM; | This line and the next one move on to the next `bk` pass. Here there isn't one.
warpgroup_commit_batch(); | Puts all 4 `wgmma` in one group, so there is one `warpgroup_wait()` for all of them.
if (warpgroup_linear_thread_idx < CLUSTERS) | Threads 0 and 1 of each multiplying warpgroup run this line: thread 0 tells one block of the pair, and thread 1 tells the other. So each block's `empty[qidx]` gets 4 arrives.
arrive_cluster(&empty[qidx], warpgroup_linear_thread_idx); | Takes the place of your second `__syncthreads()`: this warpgroup has finished with the K tile. It reports to both blocks, because the next B tile will be written over this one in both at once.
```

**The first loop loads, and only needs the starting index of each tile.** One thread of the loading warpgroup runs it. In CUDA C++, every thread works out an index for each vector it loads: the start of the tile, plus an offset of its own. [TMA](../colfax/tma.md) copies a whole tile at once, so the code only has to give it the tile's top left index. The A tile starts at `grid_row_cuda_block_idx * BM` down M and `NK_iter * BK` along K, where `grid_row_cuda_block_idx` plays the part of `blockIdx.y`. The B tile starts at `NK_iter * BK` along K and `grid_col_cuda_block_idx * BN` across N.

**One pass of that loop feeds all 8 `wgmma`.** It loads the whole 128 × 64 A tile and the whole 64 × 256 B tile, and both warpgroups read from that one copy in shared memory. Each warpgroup does 4 of the 8. One uses the upper 64 rows of A, the other uses the lower 64, and both use all of B. The copy runs on its own, so a `__syncthreads()` couldn't tell you when the tiles have arrived: it waits for threads, and no thread is copying. Instead, `expect_bytes` keeps the barrier `full[qidx]` shut until all 49152 bytes are there.

**The multicast loads B once for two blocks.** Pranjal's blocks run in pairs, and a pair works on two block tiles of C, one above the other. Together they cover 256 × 256, but each block still computes only its own 128 × 256. So they need different rows of A, but the same tile of B. Each block loads its own A with `load_async`. For B, only the block with `rank_m == 0` calls `load_async_multicast`, and TMA puts that tile into the shared memory of both blocks. In CUDA C++, every block loads its own B.

**The second loop multiplies, and `wg_idx` picks the rows.** All 256 threads of the other two warpgroups run it. `wait(&full[qidx], p)` takes the place of your first `__syncthreads()`, and lets them through once the K tile has arrived. In CUDA C++, a thread reads A starting at row `cuda_block_row_warp_idx * WM + NLM_iter * LM + layer_row_thread_idx * TM`. Only the first of those three jumps is left: `wgmma_BMBK_shared` starts at row `wg_idx * 64`, and `wg_idx` is 0 or 1, just like `cuda_block_row_warp_idx`. The other two are gone because one `wgmma` covers all 64 rows, and the hardware shares them out between the threads. `wgmma_BNBK_shared` doesn't use `wg_idx`, because both warpgroups need all 256 columns. The `m_it` loop is another way to cover 128 rows, with one warpgroup doing both halves in turn. Here each half has its own warpgroup, so it runs once.

**`BK_wgmma_iter` takes the place of `BK_iter`.** `BK_iter` goes through the K tile 1 value at a time, in 64 passes. `BK_wgmma_iter` goes through it 16 values at a time, in 4 passes, and each pass is one `wgmma`. `warpgroup_commit_batch()` puts all 4 in one group, so there is one `warpgroup_wait()` for all of them. Then `arrive_cluster` on `empty[qidx]` takes the place of your second `__syncthreads()`: it says that this warpgroup has finished with the K tile. The `bk` loop around `BK_wgmma_iter` is for K tiles longer than 64. Here `BK` is 64, so it runs once, and the two `+=` lines have no second pass to move on to.

**The multiplying loop only notices the pair in its last line.** Once B is in shared memory, each block multiplies as if it had loaded B itself. But the next B tile will be written over this one in both blocks at once, so the block that loads it has to know that both are finished. That is why `arrive_cluster` reports to both blocks. In each warpgroup, threads 0 and 1 run that line: thread 0 tells one block, and thread 1 tells the other. So each block's `empty[qidx]` gets 4 arrives, one from each multiplying warpgroup in the pair.

**`ScaleD = 0` replaces setting `TMTN_acc` to zero.** Here it is never set to zero. Instead, `ScaleD`, the second number in `wgmma<WGMMA_N, 1, 1, 1, 0, 0>`, tells each `wgmma` what to do with it. With 1, it adds to `TMTN_acc`, like `+=`. With 0, it overwrites it, like `=`. Only the very first `wgmma` of a block tile needs the 0, and the number is fixed when the code is compiled. So Pranjal writes the first K tile out separately, just before this loop, which is why the loop starts at `NK_iter = 1`. Remember that the scheduler has already chosen which block tile of C to compute. That only settles its `BM` rows and `BN` columns, so we still go through the whole K dimension for that one block tile, one K tile at a time, using `NK_iter`.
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

**Pranjal's kernel, with your names** (lines [364–490](https://github.com/pranjalssh/fast.cu/blob/2dfe5e26aecfd9e5f27bf9d5837deea01acda24b/h100/matmul/matmul_11.cuh#L364-L490). Each `// ...` is where the schedule and the cluster are set up, which comes later)

```{code-block} cuda
:class: new
:emphasize-lines: 1-2,4-11,15-21,45-55,57-88,111

int wg_idx = threadIdx.x / 128;
int warpgroup_linear_thread_idx = threadIdx.x % 128;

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
    if (warpgroup_linear_thread_idx == 0) {
        int p = 0;
        int qidx = 0;
            // ...
            for (int NK_iter = 0; NK_iter < NK; ++NK_iter, ++qidx) {
                if (qidx == QSIZE) { qidx = 0; p ^= 1;}
                wait(&empty[qidx], p);

                expect_bytes(&full[qidx], (BK*BN+BK*BM)*sizeof(bf16));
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
} else {
    constexpr int num_regs = (num_consumers == 1 ? 256 : (num_consumers == 2 ? 240 : 160));
    warpgroup_reg_alloc<num_regs>();
    float TMTN_acc[WGM/WGMMA_M][WGMMA_N/16][8];
    --wg_idx;
    for (int qidx = 0; qidx < QSIZE; ++qidx) {
        if (warpgroup_linear_thread_idx < CLUSTERS) arrive_cluster(&empty[qidx], warpgroup_linear_thread_idx);
    }
    int p = 0;
    int qidx = 0;
        // ...
        {
            if (qidx == QSIZE) {qidx = 0; p ^= 1; };
            wait(&full[qidx], p);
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
            if (warpgroup_linear_thread_idx < CLUSTERS) arrive_cluster(&empty[qidx], warpgroup_linear_thread_idx);
            ++qidx;
        }
        for (int NK_iter = 1; NK_iter < NK; ++NK_iter, ++qidx) {
            if (qidx == QSIZE) {qidx = 0; p ^= 1; };
            wait(&full[qidx], p);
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
            if (warpgroup_linear_thread_idx < CLUSTERS) arrive_cluster(&empty[qidx], warpgroup_linear_thread_idx);
        }
}
```

```{notes}
int wg_idx = threadIdx.x / 128; | Sends each warpgroup to its job: 0 loads, 1 and 2 multiply. Those 2 already cover every output. Pranjal adds the third on purpose, so that loading can carry on while they multiply.
init_barrier(&full[i], 0, 1); | Sets up `full`. It holds back the multiplying until all the bytes of a K tile have arrived, which TMA reports by itself.
init_barrier(&empty[i], 0, num_consumers*CLUSTERS); | Sets up `empty`. It holds back the loading until every consumer, which is a multiplying warpgroup, has finished with the K tile. That is 2 × 2 = 4: 2 in this block and 2 in the other, because B is loaded into both blocks at once.
(num_consumers <= 2 ? 24 : 32) | 24 registers per thread, because the loader needs very few. `128 * 24 + 256 * 240 = 64512`, which just fits in the SM's 65536.
if (warpgroup_linear_thread_idx == 0) | Only the first thread of the loading warpgroup has anything to do.
qidx == QSIZE | This block's shared memory holds 3 tiles of A and 3 of B, and `qidx` is the index of one. It goes back to 0 after 2. It is not the number of the K tile: `NK_iter` is, and it keeps counting up.
p ^= 1; | Flips `p` each time `qidx` goes back to 0. `p` says which lap this is, because the same barriers are used again every 3 K tiles. Its 0 and 1 only tell one lap from the next, and don't mean empty and full.
wait(&empty[qidx], p); | Waits for all 4 consumers. If the loader waited only for its own 2, it could load over a tile that the other block's 2 are still reading.
load_async(&BMBK_shared[qidx*BK*BM] | To get to tile `qidx`, you skip `qidx` whole tiles. One tile of A is 64 × 128 = 8192 values, so the 3 tiles start at 0, 8192 and 16384.
(num_consumers == 2 ? 240 : 160) | 240 registers per thread, because a multiplying thread has to hold 128 totals in `TMTN_acc`.
--wg_idx; | The loader has taken number 0, so this turns 1 and 2 back into page 5's 0 and 1, for the upper and lower 64 rows of A.
for (int qidx = 0; qidx < QSIZE; ++qidx) | Every `qidx` starts out empty, so the consumers arrive on all 3 `empty` barriers before their loop. Without that, the loader would wait forever to load K tile 0.
arrive_cluster(&empty[qidx], warpgroup_linear_thread_idx); | Every consumer arrives on `empty[qidx]` in both blocks: its thread 0 arrives in one, and its thread 1 in the other. The loading warpgroups never arrive on it, because they are the ones waiting.
wait(&full[qidx], p); | Waits until all the bytes of this K tile have arrived.
for (int m_it = 0; m_it < WGM/WGMMA_M; ++m_it) | Runs once: `WGM/WGMMA_M` is 1, so `m_it` is only ever 0. With `BM` = 256, each warpgroup would have 128 rows, and `m_it` would run 0 and 1.
+ 64* | From the 128-byte swizzle: the tile is stored as rows of 64 values. So skipping 64 rows skips 64 × 64 = 4096 values.
(m_it + wg_idx*WGM/WGMMA_M)*WGMMA_M | The rows to skip: 0 or 64. `WGMMA_M` is the hardware's number, the 64 rows one `wgmma` always covers. `WGM` is user-defined, the rows each warpgroup gets, here `BM / 2` = 64. So this comes to `wg_idx * 64`.
wgmma<WGMMA_N, 0, 1, 1, 0, 0> | The very first `wgmma` of a block tile. `ScaleD`, the second number, is 0, so it overwrites `TMTN_acc`, like `=`, and `TMTN_acc` never has to be set to zero. The number is fixed when the code is compiled, which is why the first K tile is written out separately.
for (int BK_wgmma_iter = 1; | Starts at 1, because the line above already did step 0. It adds the other 3.
wgmma<WGMMA_N, 1, 1, 1, 0, 0> | With `ScaleD` at 1, it adds to `TMTN_acc`, like `+=`.
wgmma_BMBK_shared += 64*BM; | Skips a whole piece of the tile, `BM` rows of 64 values, and lands on the same rows of the piece below. With `BK` = 64 there is only one piece, so there is nothing to skip to.
warpgroup_wait(); | A `wgmma` can't signal a barrier, so the code does it: it waits here first, and then arrives.
for (int NK_iter = 1; NK_iter < NK; ++NK_iter, ++qidx) | Every later K tile. Each one adds all 4 `wgmma`.
for (int bk = 0; bk < BK; bk += 64) | One pass per piece of the tile. With `BK` = 128, the tile would be stored as two pieces, each `BM` rows of 64 values, one below the other. With 64 it is a single piece, so this runs once.
```

**Pranjal adds 128 threads on purpose.** The block tile only needs 256: 2 warpgroups already cover every output, just as they do in CUDA C++. But he launches 384, with [`NUM_THREADS = 128*3`](https://github.com/pranjalssh/fast.cu/blob/2dfe5e26aecfd9e5f27bf9d5837deea01acda24b/h100/matmul/matmul_11.cuh#L604). The extra warpgroup computes no outputs. It is there only to load, so that loading can carry on while the other two multiply. `wg_idx` sends each warpgroup to its job. Warpgroup 0 goes into the `if` and loads, and only its first thread has anything to do. Warpgroups 1 and 2 go into the `else` and multiply. The loader also needs very few registers, while a multiplying thread has to hold 128 totals in `TMTN_acc`. So it drops to 24 per thread, and the others go up to 240. That makes `128 * 24 + 256 * 240 = 64512`, which just fits in the SM's 65536.

**`wg_idx` picks each warpgroup's rows of A.** The loader has taken number 0, so `--wg_idx` turns 1 and 2 back into page 5's 0 and 1, for the upper and lower 64 rows. Both run the same `else` code at the same time, and `64*(m_it + wg_idx*WGM/WGMMA_M)*WGMMA_M` moves each one to its own rows of the A tile. `WGMMA_M` is the hardware's number: one `wgmma` always covers 64 rows. `WGM` is user-defined: it is the number of output values each warpgroup gets along the M axis, here `BM / 2` = 64. So one `wgmma` covers all of a warpgroup's rows: `WGM/WGMMA_M` is 1, `m_it` is only ever 0, and the jump is `wg_idx * 64` rows. The warpgroup with `wg_idx` 0 starts at value 0 of the tile, and the one with `wg_idx` 1 starts at 64 × 64 = 4096, which is row 64. With BM = 256, each warpgroup would have 128 rows, so `WGM/WGMMA_M` would be 2 and `m_it` would run 0 and 1.

**The 64 in front comes from the swizzle.** The `+ 64*(...)` part is added after `qidx*BK*BM`, so only the rows to skip are multiplied by 64. It is 64 because of the 128-byte swizzle: 128 bytes is 64 `bf16` values, so the tile must be stored in shared memory as rows of 64 values. With `BK` = 128, the tile would be stored as two pieces, each `BM` rows of 64 values, stacked one below the other. Pranjal's TMA load is already written for that: its box for A is `{64, BM, BK/64}`, so one load brings both pieces. The `bk` loop reads them back the same way, one piece per pass. At the end of a pass, `wgmma_BMBK_shared += 64*BM` skips the whole piece, `BM` rows of 64 values, and lands on the same rows of the piece below. `wgmma_BNBK_shared += 64*BN` does the same for B. Choosing `BK` = 64 keeps this much cleaner: each tile is a single piece, so there is nothing to skip to.

**`qidx` is the index of an A or B tile in the CUDA block's shared memory.** In CUDA C++, each block's shared memory holds one tile of A and one tile of B. Here it holds `QSIZE = 3` of each, the tiles of A end to end in `BMBK_shared` and the tiles of B end to end in `BNBK_shared`. One tile of A is `BK * BM` = 64 × 128 = 8192 values, so the 3 tiles start at 0, 8192 and 16384. To get to tile `qidx`, you skip `qidx` whole tiles: `qidx * BK * BM` for A and `qidx * BK * BN` for B, before any of the jumps on page 5. `qidx` is not the number of the K tile. `NK_iter` is, and it keeps counting up, while `qidx` goes back to 0 after 2.

**Each `qidx` has two barriers, `full` and `empty`.** `full[qidx]` holds back the multiplying until all the bytes of a K tile have arrived, which TMA reports by itself. `empty[qidx]` holds back the loading until every consumer, which is a multiplying warpgroup, has finished with the K tile. A `wgmma` can't signal a barrier, so the code does it: `warpgroup_wait()` first, then `arrive_cluster`. Every `qidx` starts out empty, so the consumers arrive on all 3 `empty` barriers before their loop. Without that, the loader would wait forever to load K tile 0. The same barriers are used again every 3 K tiles, so a wait also has to know which lap it is on. That is `p`, which flips each time `qidx` goes back to 0. Its 0 and 1 only tell one lap from the next, and don't mean empty and full.

**`empty[qidx]` waits for 4 consumers, because B is loaded into two blocks at once.** The two blocks in a pair need the same tile of B, so one loader multicasts it into both. Each block has its own shared memory, and its consumers only read from that. So before the loader writes to `qidx` again, the consumers of both blocks have to be done reading. That is `num_consumers*CLUSTERS` = 2 × 2 = 4 warpgroups, one after another along the M axis: this block's `wg_idx` 0 and 1, and the other block's 2, which cover another 128 rows. Each takes its own 64 rows of A, but all 4 need the whole tile of B, because the warpgroups aren't split along the N axis. If the loader waited only for its own 2, it could load over a tile that the other block's 2 are still reading. So every consumer arrives on `empty[qidx]` in both blocks: its thread 0 arrives in one, and its thread 1 in the other. The loading warpgroups never arrive on `empty`, because they are the ones waiting on it.

**`ScaleD = 0` only goes on the very first `wgmma`.** `ScaleD` is the second number in `wgmma<WGMMA_N, 0, 1, 1, 0, 0>`. With 1, a `wgmma` adds to `TMTN_acc`, like `+=`. With 0, it overwrites it, like `=`, so `TMTN_acc` never has to be set to zero. Only one step of a block tile needs the 0: the first `BK_wgmma_iter` step of the first K tile. The number is fixed when the code is compiled, so a loop can't change it partway. That is why the long green block before the `NK_iter` loop writes the first K tile out separately. Its first `wgmma` is on its own line with the 0, and the loop under it starts at `BK_wgmma_iter = 1` and adds the other 3. Every later K tile adds all 4.
:::

:::{page} The schedule: each block works through a list of tiles
:number: 7
:intro: So far, a block computed one tile of C. In CUDA C++, that is all it ever does. Here it gets a list of tiles and works through them one by one. The code is page 6's again, with the new lines in green.

**CUDA C++**

```{code-block} cuda
dim3 const block_dim{NUM_THREADS_PER_BLOCK, 1U, 1U};
dim3 const grid_dim{(static_cast<unsigned int>(N) + BN - 1U) / BN,
                    (static_cast<unsigned int>(M) + BM - 1U) / BM, 1U};
gemm_v05_vectorized<T, BN, BM, BK, TN, TM>
    <<<grid_dim, block_dim, 0U, stream>>>(
        M, N, K, *alpha, A, lda, B, ldb, *beta, C, ldc);
```

```{notes}
<<<grid_dim, block_dim, 0U, stream>>> | A 4096 × 4096 C takes 32 × 16 = 512 blocks. Each one computes the one tile that `blockIdx` points to, and then it ends.
```

**Pranjal's `Schedule`** (lines [309–332](https://github.com/pranjalssh/fast.cu/blob/2dfe5e26aecfd9e5f27bf9d5837deea01acda24b/h100/matmul/matmul_11.cuh#L309-L332))

```{code-block} cuda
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
```

**Pranjal's kernel, with your names** (lines [356–490](https://github.com/pranjalssh/fast.cu/blob/2dfe5e26aecfd9e5f27bf9d5837deea01acda24b/h100/matmul/matmul_11.cuh#L356-L490). The `// ...` is where C is written, which comes later)

```{code-block} cuda
:class: new
:emphasize-lines: 1,3-6,8,22,24-26,35-42,66,78-81,137

int *space = s.space;

uint32_t rank;
asm volatile("mov.u32 %0, %clusterid.x;\n" : "=r"(rank) :);
// Load schedule for this SM
if (threadIdx.x < SPACE_LEN) space[threadIdx.x] = dspace[rank*SPACE_LEN+threadIdx.x];

const int NK = K / BK;
int wg_idx = threadIdx.x / 128;
int warpgroup_linear_thread_idx = threadIdx.x % 128;

if (threadIdx.x == 0) {
    for (int i = 0; i < QSIZE; ++i) {
        init_barrier(&full[i], 0, 1);
        init_barrier(&empty[i], 0, num_consumers*CLUSTERS);
    }
}
asm volatile("barrier.cluster.arrive;\n" : :);
asm volatile("barrier.cluster.wait;\n" : :);


Schedule<2, NUM_SM/CLUSTERS, BM*CLUSTER_M, BN*CLUSTER_N, 16/CLUSTER_M, 8/CLUSTER_N> schedule(M, N, rank, &space[0]);

asm volatile("mov.u32 %0, %cluster_ctarank;\n" : "=r"(rank) :);
uint32_t rank_m = rank / CLUSTER_N;
uint32_t rank_n = rank % CLUSTER_N;

// Producer
if (wg_idx == 0) {
    constexpr int num_regs = (num_consumers <= 2 ? 24 : 32);
    warpgroup_reg_dealloc<num_regs>();
    if (warpgroup_linear_thread_idx == 0) {
        int p = 0;
        int qidx = 0;
        uint32_t col_mask = 0;
        for (int i = 0; i < CLUSTER_M; ++i) {
            col_mask |= (1 << (i * CLUSTER_N));
        }
        int grid_row_cuda_block_idx, grid_col_cuda_block_idx;
        while (schedule.next(grid_row_cuda_block_idx, grid_col_cuda_block_idx)) {
            grid_col_cuda_block_idx = grid_col_cuda_block_idx * CLUSTER_N + rank_n;
            grid_row_cuda_block_idx = grid_row_cuda_block_idx * CLUSTER_M + rank_m;

            for (int NK_iter = 0; NK_iter < NK; ++NK_iter, ++qidx) {
                if (qidx == QSIZE) { qidx = 0; p ^= 1;}
                wait(&empty[qidx], p);

                expect_bytes(&full[qidx], (BK*BN+BK*BM)*sizeof(bf16));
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
    constexpr int num_regs = (num_consumers == 1 ? 256 : (num_consumers == 2 ? 240 : 160));
    warpgroup_reg_alloc<num_regs>();
    float TMTN_acc[WGM/WGMMA_M][WGMMA_N/16][8];
    --wg_idx;
    for (int qidx = 0; qidx < QSIZE; ++qidx) {
        if (warpgroup_linear_thread_idx < CLUSTERS) arrive_cluster(&empty[qidx], warpgroup_linear_thread_idx);
    }
    int p = 0;
    int qidx = 0;
    int grid_row_cuda_block_idx, grid_col_cuda_block_idx;
    while (schedule.next(grid_row_cuda_block_idx, grid_col_cuda_block_idx)) {
        grid_col_cuda_block_idx = grid_col_cuda_block_idx * CLUSTER_N + rank_n;
        grid_row_cuda_block_idx = grid_row_cuda_block_idx * CLUSTER_M + rank_m;
        {
            if (qidx == QSIZE) {qidx = 0; p ^= 1; };
            wait(&full[qidx], p);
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
            if (warpgroup_linear_thread_idx < CLUSTERS) arrive_cluster(&empty[qidx], warpgroup_linear_thread_idx);
            ++qidx;
        }
        for (int NK_iter = 1; NK_iter < NK; ++NK_iter, ++qidx) {
            if (qidx == QSIZE) {qidx = 0; p ^= 1; };
            wait(&full[qidx], p);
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
            if (warpgroup_linear_thread_idx < CLUSTERS) arrive_cluster(&empty[qidx], warpgroup_linear_thread_idx);
        }
        // ...
    }
}
```

```{notes}
%clusterid.x | Sets `rank` to the cluster index, 0 to 63. A cluster is a pair of blocks, and each pair has one list.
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
NUM_SM/CLUSTERS | The 128 blocks run as 64 pairs, called clusters. Each block has an SM to itself.
BM*CLUSTER_M, BN*CLUSTER_N | Each number in a list is a 256 × 256 tile of C. One block computes its upper 128 rows, the other its lower 128.
schedule(M, N, rank, &space[0]); | The tiles in the list follow a Hilbert curve, made on the CPU before the kernel starts. Pairs that run at about the same time often need the same rows of A or the same columns of B, so their SMs can share the loads through the L2 cache.
%cluster_ctarank | Sets `rank` again. Now it says which block of the pair this is, 0 or 1.
rank_m = rank / CLUSTER_N; | The same number as `rank` here, because `CLUSTER_N` is 1.
col_mask |= (1 << (i * CLUSTER_N)); | Says which blocks get the shared tile of B, with one bit each.
int grid_row_cuda_block_idx, grid_col_cuda_block_idx; | The loader and the multiplying warpgroups each keep their own, because the loader can already be loading for the next tile of C while the others are still multiplying.
while (schedule.next(grid_row_cuda_block_idx, grid_col_cuda_block_idx)) | Goes round 4 times, once for each tile in the list. `schedule.next` picks the tile of C in place of `blockIdx`, and `NK_iter` goes through all 64 K tiles for it.
grid_col_cuda_block_idx * CLUSTER_N + rank_n; | The same for both blocks, so they need the same tile of B, and one copy can go to both. For pair 0's second tile, at row 0 and column 8, it is 8.
grid_row_cuda_block_idx * CLUSTER_M + rank_m; | Splits the pair's tile in two. For pair 0's second tile, at row 0 and column 8, it is 0 for one block and 1 for the other, so they compute rows 0 to 127 and 128 to 255 of C.
float TMTN_acc[WGM/WGMMA_M][WGMMA_N/16][8]; | Holds the 128 outputs each multiplying thread computes for a block tile. The block stays for all 4 tiles, so the same `TMTN_acc` is reused: 4 × 128 = 512 outputs.
```

**A block works through 4 tiles of C, not one.** In CUDA C++, each block computes the one tile that `blockIdx` points to, and then it ends. So a 4096 × 4096 C takes 32 × 16 = 512 blocks. Pranjal launches [128](https://github.com/pranjalssh/fast.cu/blob/2dfe5e26aecfd9e5f27bf9d5837deea01acda24b/h100/matmul/matmul_11.cuh#L608) and keeps them running, which is called a persistent kernel. Each has one of the H100's 132 SMs to itself, because one block takes nearly all of an SM's registers and shared memory. Each block goes round the `while` loop 4 times. Each time, `schedule.next` picks the tile of C in place of `blockIdx`, and `NK_iter` goes through all 64 K tiles for it.

**The block stays, so the loader can start on the next tile early.** Each multiplying thread still computes 128 outputs of a block tile, as in CUDA C++, where they are 4 layers of 8 × 4. But there, an SM gets its next tile when the GPU starts a new block on it, and a new block has nothing in shared memory yet. Here, the same block stays and asks `schedule.next`, so each thread computes 4 × 128 = 512 outputs, reusing the same `TMTN_acc`. The loader can already be loading for the next tile of C while the other two warpgroups are still multiplying, and `qidx` and `p` just carry on.

**Each pair of blocks has one list of 4 tiles, and splits each tile in two.** The 128 blocks run as 64 pairs, called clusters. Each number in a list is a 256 × 256 tile of C: one block computes its upper 128 rows, the other its lower 128. So each block, on its own SM, computes 4 block tiles of 128 × 256, and together the pairs cover all 64 × 4 × 2 = 512. `rank` first says which pair this is, to find its list. It is then set again to say which block of the pair this is, 0 or 1, and here `rank_m` is the same number. Take pair 0's second tile, at row 0 and column 8. `grid_row_cuda_block_idx * CLUSTER_M + rank_m` is 0 for one block and 1 for the other, so they compute rows 0 to 127 and 128 to 255 of C. `grid_col_cuda_block_idx` is 8 for both, so they need the same tile of B, and one copy can go to both. `col_mask` says which blocks get it, with one bit each.

**The tiles follow a Hilbert curve, so that SMs can share loads through the L2 cache.** On the CPU, before the kernel starts, [`createHilbert`](https://github.com/pranjalssh/fast.cu/blob/2dfe5e26aecfd9e5f27bf9d5837deea01acda24b/h100/matmul/matmul_11.cuh#L563-L598) walks once along a curve that visits every 256 × 256 tile of C ({doc}`drawn on the Scheduler page <scheduler>`), and deals the tiles out to the 64 pairs like cards. So the first 64 on the curve run at about the same time, then the next 64, for 4 rounds. At this size, each round is an 8 × 8 square of tiles. The 8 in a row need the same rows of A, and the 8 in a column need the same columns of B. Pairs can't reach each other's shared memory, but all 128 SMs load through the one L2 cache. So once one SM has brought a tile of A or B in from global memory, the others can get it from L2, if they ask before it is pushed out. The 4 tiles on one SM are far apart, but that doesn't matter: a block loads new tiles of A and B for every tile of C anyway.
:::
