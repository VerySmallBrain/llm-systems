# From CUDA C++ to `wgmma`

:::{page} One warpgroup: from CUDA C++ to `wgmma`
:number: 1
:intro: The chain follows thread `101` of block `(24, 5)`. In the CUDA C++ column, one piece is coloured at each step: the one that thread is in. In the `wgmma` column, every piece is coloured, because one instruction does them all.

```{image} wgmma-chain.svg
:alt: Two columns zoom in side by side, from the matrix C to the outputs one thread writes. On the left is CUDA C++, where thread 101 finds its block tile, warp, layer, place in the layer and row of its register tile, and the five jumps add up to row 1546, column 1508. Beside it, the 64 by 16 tile of A and the 16 by 256 tile of B meet at the block tile of C, sharing the side K. On the right is one wgmma m64n256k16 instruction, which covers the whole 64 by 256 block tile, so every warp, layer, thread and register tile is coloured.
:target: ../../_images/wgmma-chain.svg
```
:::

## One `wgmma` replaces the `BK_iter` loop

The sizes are the ones in the diagram: `BM × BN = 64 × 256`, `BK = 16`, 128 threads. Below is the main loop of {doc}`gemm_v06_vectorized <../cuda-gemm/rung-5>`. The shaded lines are the chunk that one `wgmma` replaces.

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

Every thread runs the shaded loops for its own outputs:

| Loop | Passes | Goes through | In `m64n256k16` |
|---|---|---|---|
| `BK_iter` | `16` | the values of K | `k16` |
| `NLM_iter`, `NLN_iter` | `1 * 4` | the thread's layers | part of `m64n256` |
| `TM_iter`, `TN_iter` | `8 * 4` | the outputs of one register tile | part of `m64n256` |

`BK_iter` is not a layer: every pass goes through all 4 layers and adds to the same 128 outputs. There is no loop over the warps either, because all 4 run this code for their own part of the block tile.

One thread does `16 * 4 * 32 = 2048` multiply-adds, and 128 threads do `262144`. That is `64 * 256 * 16`, one `wgmma`.

The same loop with `wgmma`, using the helpers from Pranjal's [`matmul_11.cuh`](https://github.com/pranjalssh/fast.cu/blob/2dfe5e26aecfd9e5f27bf9d5837deea01acda24b/h100/matmul/matmul_11.cuh#L20-L30):

```cuda
for (size_t NK_iter{0U}; NK_iter < NK; ++NK_iter) {
    // Load BMBK_shared[64][16] and BNBK_shared[256][16].
    __syncthreads();

    warpgroup_arrive();
    // All 128 threads issue this together. 16 values of K, 64 × 256 outputs.
    wgmma<BN, 1, 1, 1, 0, 0>(TMTN_acc, &BMBK_shared[0][0], &BNBK_shared[0][0]);
    warpgroup_commit_batch();
    warpgroup_wait();   // Finished, so the shared tiles can be overwritten.

    __syncthreads();
}
```

What changes around it:

- **No register caches.** `wgmma` reads A and B from shared memory, so `TM_reg_cache` and `TN_reg_cache` are gone.
- **The shared tiles are turned round.** `BKBM_shared[BK][BM]` becomes `BMBK_shared[BM][BK]`, and B becomes `BNBK_shared[BN][BK]`, so the 16 values of K for one row sit side by side. `wgmma` is told how they are stored through a descriptor. Pranjal's `make_smem_desc` describes tiles that are 64 values of K wide, so a tile that is 16 wide needs its own.
- **The accumulators keep their size but not their layout.** `TMTN_acc[1][4][8][4]` becomes `TMTN_acc[16][8]`. Both are 128 floats per thread, but the hardware decides which outputs they are, so writing C needs a different index formula.
- **A and B are BF16.** The accumulators are still FP32.

## Pranjal's sizes: 8 `wgmma` per K tile, loaded by TMA

His block tile is `BM × BN = 128 × 256` with `BK = 64`. That is page 1's diagram twice down M and 4 times along K. N doesn't change.

:::{page} Two warpgroups: from CUDA C++ to TMA and `wgmma`
:number: 2
:intro: The chain follows thread `229` of block `(12, 5)`. In the CUDA C++ column, one piece is coloured at each step: the one that thread is in. In the last column, blue is what TMA loads and pink is what one `wgmma` multiplies. `C` is the output. `A` and `B` are the two inputs, and K is the side they share.

```{image} tma-chain.svg
:alt: The index chain for a 128 by 256 block tile with BK = 64, in 6 steps. On the left, CUDA C++ follows thread 229 through the block tile, the K tile it helps to load, its warp, layer, register tile and row. On the right, TMA loads the whole K tile, and 2 warpgroups issue 4 wgmma each, one for every 16 values of K.
:target: ../../_images/tma-chain.svg
```

**How many threads load the K tile in CUDA C++?**

Start from page 1, where one warpgroup of 128 threads covers a 64 × 256 block tile. Here M has doubled, so there are 2 warpgroups, which is 8 warps, or 256 threads. `BK` has gone up 4 times, but that adds more passes, not more threads.

You can also get there from the sizes. The block tile has $128 \times 256 = 2^{15}$ outputs. The register tile is $8 \times 4 = 2^5$, but each thread holds 4 layers of it, so that's $2^7$ outputs per thread. $2^{15} / 2^7 = 2^8 = 256$ threads.

**What does each thread load?**

The A tile has $128 \times 64 = 8192$ values. Shared between 256 threads, that's 32 values each, or 8 vectors of 4. In each round, every thread loads one vector, so a thread's next vector is 256 vectors further on. That's 1024 values, or 16 rows down the A tile.

The B tile is twice as big, so each thread loads 16 vectors.
:::

This time the loading is replaced too. In both blocks below, blue is the loading and pink is the multiplying.

In CUDA C++ the main loop stays the same, with 256 threads and `BK = 64`:

```{code-block} cuda
:class: tma-1-5 tma-9-9
:emphasize-lines: 2-6,9-11,13

for (size_t NK_iter{0U}; NK_iter < NK; ++NK_iter) {
    // All 256 threads load: 8 vectors of A and 16 of B each.
    load_data_to_shared_memory_transposed_vectorized<T, BN, BM, BK>(
        A, lda, B, ldb, BKBM_shared, BKBN_shared, NK_iter,
        cuda_block_linear_thread_idx, M, N, K);
    __syncthreads();   // The K tile has arrived.

    // cuda_block_row_warp_idx is now 0 or 1. It picks the upper or lower 64 rows.
    for (size_t BK_iter{0U}; BK_iter < 64; ++BK_iter) {
        // The same loops as above: 4 layers, one 8 × 4 register tile in each.
    }

    __syncthreads();   // Every thread has finished with the K tile.
}
```

In his kernel, [TMA](../colfax/tma.md) does the loading and 4 `wgmma` in a row do the multiplying. This is an illustration: the lines are from [399–420](https://github.com/pranjalssh/fast.cu/blob/2dfe5e26aecfd9e5f27bf9d5837deea01acda24b/h100/matmul/matmul_11.cuh#L399-L420) and [469–490](https://github.com/pranjalssh/fast.cu/blob/2dfe5e26aecfd9e5f27bf9d5837deea01acda24b/h100/matmul/matmul_11.cuh#L469-L490), without the branches and loops that do nothing at these sizes. Comments marked `>>` are added here.

```{code-block} cuda
:class: tma-1-11 tma-12-13 tma-18-19
:emphasize-lines: 4-14,20-21,26-29,33-34

// >> LOADING WARPGROUP: one of its threads runs this loop.
for (int block_k_iter = 0; block_k_iter < num_blocks_k; ++block_k_iter, ++qidx) {
    if (qidx == QSIZE) { qidx = 0; p ^= 1;}
    // >> Wait until this space is free, here and in the block that shares B.
    wait(&empty[qidx], p);

    // >> full[qidx] opens once this many bytes have arrived: 49152.
    expect_bytes(&full[qidx], (BK*BN+BK*BM)*sizeof(bf16));
    // >> Start copying the 128 × 64 tile of A, and carry on without waiting.
    load_async(&sA[qidx*BK*BM], &tensorMapA, &full[qidx], block_k_iter*BK, num_block_m*BM);
    // >> The 64 × 256 tile of B. Two blocks need the same one, so one of them loads it for both.
    if (rank_m == 0) {
        load_async_multicast(&sB[qidx*BK*BN], &tensorMapB, &full[qidx], block_k_iter*BK, num_block_n*BN, col_mask << rank_n);
    }
}

// >> MULTIPLYING WARPGROUPS: all 256 of their threads run this loop.
for (int block_k_iter = 1; block_k_iter < num_blocks_k; ++block_k_iter, ++qidx) {
    if (qidx == QSIZE) {qidx = 0; p ^= 1; };
    // >> Wait until the K tile has arrived.
    wait(&full[qidx], p);
    warpgroup_arrive();
    // >> Start at row 64 * wg_idx of this K tile of A. m_it is always 0 here.
    bf16 *wgmma_sA = sA + qidx*BK*BM + 64*(m_it + wg_idx*B_WG_M/WGMMA_M)*WGMMA_M;
    bf16 *wgmma_sB = sB + qidx*BK*BN;
    // >> Four passes: 16 values of K each.
    for (int k_it = 0; k_it < 64/WGMMA_K; ++k_it) {
        wgmma<WGMMA_N, 1, 1, 1, 0, 0>(d[m_it], &wgmma_sA[k_it*WGMMA_K], &wgmma_sB[k_it*WGMMA_K]);
    }
    // >> All 4 go in one group, with one wait.
    warpgroup_commit_batch();
    warpgroup_wait();
    // >> This warpgroup has finished with the K tile.
    if (tid < CLUSTERS) arrive_cluster(&empty[qidx], tid);
}
```

**Blue: what TMA replaces**

| CUDA C++ | Pranjal |
|---|---|
| The loader: 24 vector loads on each of 256 threads | `load_async` and `load_async_multicast`: one thread starts each copy, and the hardware moves the whole tile |
| The first `__syncthreads()` | `wait(&full[qidx], p)` |
| The second `__syncthreads()` | `arrive_cluster(&empty[qidx], tid)`, and `wait(&empty[qidx], p)` in the loading warpgroup |

`__syncthreads()` isn't enough any more. It waits for threads, and the copy isn't done by a thread: it is still running after the thread that started it has moved on. So `full[qidx]` counts the bytes that arrive, and opens when all of them have.

**Pink: what `wgmma` replaces**

| `k_it` | `0` | `1` | `2` | `3` |
|---|---|---|---|---|
| `BK_iter` it replaces | 0–15 | 16–31 | 32–47 | 48–63 |
| `wg_idx = 0`, rows 0–63 | 1st | 2nd | 3rd | 4th |
| `wg_idx = 1`, rows 64–127 | 1st | 2nd | 3rd | 4th |

Each `wg_idx` row is one warpgroup. It issues its 4 `wgmma` in order and waits once for all of them. The two warpgroups run at the same time, and both read the same tile of B.

His names beside yours:

| Pranjal | CUDA GEMM Optimization |
|---|---|
| `block_k_iter` | `NK_iter` |
| `k_it * WGMMA_K` | the first of the 16 `BK_iter` values |
| `wg_idx` | `cuda_block_row_warp_idx` |
| `sA`, `sB` | `BMBK_shared`, `BNBK_shared` |
| `d` | `TMTN_acc` |

Two things are left out here. `qidx` counts through `QSIZE = 3` spaces, so the next K tiles can load while this one is multiplied. And the first K tile has its own copy of the multiplying code just before this loop, where the first `wgmma` has `ScaleD = 0`, so it overwrites `d` instead of adding to it. That replaces setting `TMTN_acc` to zero.

:::{page} The swizzle: how TMA lays out A and B in shared memory
:number: 3
:intro: TMA loads one tile of `A` and one tile of `B` at a time, and swizzles both. Without the swizzle, the same part of every row would sit in the same banks of shared memory, and reading down the rows would queue for them. It is the same problem as the bank conflicts in CUDA C++, solved by the layout.

```{image} swizzle-tile.svg
:alt: The K tile, with row 43 of the 128 by 64 A tile and column 150 of the 64 by 256 B tile marked. Each is pulled out as 8 pieces, in order and then as it lands in shared memory. In row 43, piece k goes to place k XOR 3. In column 150, it goes to place k XOR 6. The block tile of C is not swizzled.
:target: ../../_images/swizzle-tile.svg
```

**What is in one piece?**

Pranjal's values are BF16, so each one is 2 bytes. A piece is 8 values next to each other along K, and 8 × 2 = 16 bytes. The swizzle moves whole pieces: the 8 values inside a piece stay together, in the same order.

A row has 64 values, so it has 64 / 8 = 8 pieces, and 8 × 16 = 128 bytes.

**Why 128 bytes?**

Shared memory has 32 banks, each 4 bytes wide, so 32 × 4 = 128 bytes is one full lap of the banks. A row of the tile is also 128 bytes, so every row starts again at bank 0. One piece covers 16 / 4 = 4 banks. Moving a piece to another place moves it to another 4 banks.

The order is different in each of 8 rows. Here are 8 rows of A, one under the other. 8 columns of B look the same, with `n` in place of `m`:

```{image} swizzle.svg
:alt: Two grids of 8 rows by 8 places, with the banks of shared memory along the top. Without the swizzle, piece 0 is in banks 0 to 3 in every row. With it, piece k of row m goes to place k XOR (m % 8), so piece 0 runs down the diagonal and the 8 rows use all 32 banks.
:target: ../../_images/swizzle.svg
```

Nothing in the loops changes. The swizzle is set once for TMA, in the tensor map (`CU_TENSOR_MAP_SWIZZLE_128B`), and once for `wgmma`, in its descriptor (`1llu << 62`). The two have to agree, so that `wgmma` undoes the shuffle TMA made.
:::
