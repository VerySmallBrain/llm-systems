# Pipelines

The code from Pranjal's `matmul_11.cuh` on this page uses your variable names: {doc}`all the changes <source>`.

## Basic knowledge

A pipeline here is a ring of buffers in shared memory with a pair of mbarriers per buffer: one that says the buffer is full and one that says it is empty. A role that writes a buffer waits for *empty* and completes *full*. A role that reads it waits for *full* and completes *empty*. Each mbarrier counts arrivals, and for TMA copies also bytes, and moves to its next *phase* when the count is reached. A wait names the phase it expects by its parity, 0 or 1.

## The pipelines

`matmul_11.cuh` has fewer pipelines than {doc}`NVIDIA's Blackwell kernel <../gau-nernst/pipelines>`, which comes next:

| | Buffers | Written by | Read by | Barriers |
|---|---|---|---|---|
| **Input ring** | `QSIZE = 3` stages of A and B | the producer, with TMA | the two consumers, with `wgmma` | `full[3]`, `empty[3]` |
| **C store** | one `sC` tile of 64 KB | the two consumers, with ordinary stores | TMA, issued by thread 128 | a named barrier, `bar.sync 1, 256`, and a TMA bulk group |

There is no accumulator pipeline. The Blackwell kernel keeps its accumulators in tensor memory, written by an MMA warp and read by epilogue warps, so it needs a ring of accumulator buffers between them. On Hopper the accumulators are the consumers' own registers: the warps that compute a tile also write it out, so nothing has to be handed over.

## Sensible misconceptions

:::{admonition} Question
:class: question

The B chunk comes from the other CTA's producer. So does rank 1's `full[i]` expect two arrivals, one from each producer?
:::

No. Each CTA's `full[i]` expects one arrival, from its own producer's `expect_tx`, plus 49,152 bytes. Of those bytes, the 16,384 of A come from its own TMA copy and the 32,768 of B from rank 0's multicast. A multicast copy counts its bytes on the barrier at the same offset in every CTA it writes to. The remote producer never arrives on rank 1's barrier; only its bytes do.

:::{admonition} Question
:class: question

Can rank 0's multicast land in rank 1 before rank 1's producer has called `expect_tx` for that stage?
:::

Yes, and that is allowed. Until rank 1's producer arrives, the barrier's pending arrival count is still 1, so the phase can't complete however many bytes have come. The bytes are counted in the meantime, and the phase completes once both the arrival and all 49,152 bytes are in. What would break it is rank 0 writing into a stage that rank 1's consumers are still reading. The `empty` barriers prevent that, as the next sections show.

:::{admonition} Question
:class: question

Rank 1's producer only writes its own A. Why does it have to wait for rank 0's consumers too?
:::

It doesn't strictly have to. Rank 1's `empty[i]` counts four arrivals, two from each CTA, because the same code runs in both CTAs. For rank 0 that is necessary: it writes B into rank 1's shared memory, so it must wait until rank 1's consumers are done. For rank 1's own A it is more than needed, because only its own two consumers read that. But its stage can't become full without rank 0's B either, and that already waits for all four consumers. To give rank 1 a shorter wait, the code would have to change who arrives on each barrier, and how many arrivals it expects.

:::{admonition} Question
:class: question

Does `cp.async.bulk.wait_group 0` at the start of the epilogue make every consumer thread wait for the previous TMA store?
:::

No. All 256 consumer threads run the instruction, but bulk groups belong to the thread that commits them, and only thread 128 does. So only that thread can have a store to wait for; for the other 255 the instruction returns at once. Nothing in the code makes those 255 wait until TMA has read the previous tile out of `sC` before they overwrite it. What they have is time: 64 K steps pass between two stores. [The C store has one buffer](#the-c-store-has-one-buffer) below looks at what that leaves open.

## How the pipelines nest

### 1. The nesting structure for one output tile

```cpp
// for each cluster tile, in the order of the Hilbert list:      (scheduler)
//     this CTA's tile = the cluster tile + rank_m · 128 rows
//     for each of K / 64 = 64 K steps:                          (input ring)
//         stage = g % 3, phase = (g / 3) % 2, g counting over all tiles
//         producer: wait empty, expect bytes, TMA A (and B on rank 0)
//         consumers: wait full, 4 × wgmma m64n256k16, wait, arrive empty ×2
//     consumers: write TMTN_acc to sC, named barrier                    (C store)
//     thread 128: TMA store sC to C, commit a bulk group
```

### 2. How the work is divided among warpgroups

```cpp
// Warpgroup 0 in each CTA: the producer
//     setmaxnreg.dec to 24; thread 0 issues every TMA load, the other 127 threads do nothing
// Warpgroups 1 and 2 in each CTA: consumers 0 and 1
//     setmaxnreg.inc to 240; all 128 threads run wgmma on their 64 rows
//     thread 0 and thread 1 of each also arrive on the empty barriers
//     thread 128 (consumer 0, thread 0) also issues the TMA store
```

### 3. The implementation, role by role

#### Set-up

[`matmul_11.cuh`, lines 367–374](https://github.com/pranjalssh/fast.cu/blob/2dfe5e26aecfd9e5f27bf9d5837deea01acda24b/h100/matmul/matmul_11.cuh#L367-L374). Comments marked `>>` are added here.

```cpp
if (threadIdx.x == 0) {
    for (int i = 0; i < QSIZE; ++i) {
        // >> full: 1 arrival, plus bytes
        init_barrier(&full[i], 0, 1);
        // >> empty: 2 consumers × 2 CTAs
        init_barrier(&empty[i], 0, num_consumers*CLUSTERS);
    }
}
// >> no CTA may arrive on a remote barrier before it exists
asm volatile("barrier.cluster.arrive;\n" : :);
asm volatile("barrier.cluster.wait;\n" : :);
```

#### Producer

[`matmul_11.cuh`, lines 383–422](https://github.com/pranjalssh/fast.cu/blob/2dfe5e26aecfd9e5f27bf9d5837deea01acda24b/h100/matmul/matmul_11.cuh#L383-L422). Comments marked `>>` are added here.

```cpp
// Producer
if (wg_idx == 0) {
    constexpr int num_regs = (num_consumers <= 2 ? 24 : 32);
    // >> the producer needs almost no registers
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
                // >> stage index wraps: flip the phase this role waits for
                if (qidx == QSIZE) { qidx = 0; p ^= 1;}
                // >> wait until all four consumers of the pair have freed this stage
                wait(&empty[qidx], p);

                // >> one arrival, and 49,152 bytes to come
                expect_bytes(&full[qidx], (BK*BN+BK*BM)*sizeof(bf16));
                if constexpr (CLUSTER_N > 1) {
                    uint32_t mask = ((1 << CLUSTER_N) - 1) << (rank_m * CLUSTER_N);
                    if (rank_n == 0) {
                        load_async_multicast(&BMBK_shared[qidx*BK*BM], &tensorMapA, &full[qidx], NK_iter*BK, grid_row_cuda_block_idx*BM, mask);
                    }
                } else {
                    load_async(&BMBK_shared[qidx*BK*BM], &tensorMapA, &full[qidx], NK_iter*BK, grid_row_cuda_block_idx*BM);
                }

                // >> CLUSTER_M = 2: B is shared, only rank 0 loads it
                if constexpr (CLUSTER_M > 1) {
                    if (rank_m == 0) {
                        load_async_multicast(&BNBK_shared[qidx*BK*BN], &tensorMapB, &full[qidx], NK_iter*BK, grid_col_cuda_block_idx*BN, col_mask << rank_n);
                    }
                } else {
                    // >> (the branch for CLUSTER_M = 1)
                    load_async(&BNBK_shared[qidx*BK*BN], &tensorMapB, &full[qidx], NK_iter*BK, grid_col_cuda_block_idx*BN);
                }
            }
        }
    }
```

#### Consumers

[`matmul_11.cuh`, lines 423–468](https://github.com/pranjalssh/fast.cu/blob/2dfe5e26aecfd9e5f27bf9d5837deea01acda24b/h100/matmul/matmul_11.cuh#L423-L468). Comments marked `>>` are added here.

```cpp
} else {
    constexpr int num_regs = (num_consumers == 1 ? 256 : (num_consumers == 2 ? 240 : 160));
    warpgroup_reg_alloc<num_regs>();
    float TMTN_acc[WGM/WGMMA_M][WGMMA_N/16][8];
    --wg_idx;
    for (int qidx = 0; qidx < QSIZE; ++qidx) {
        // >> start by freeing every stage, in both CTAs: this completes phase 0 of each empty barrier
        if (warpgroup_linear_thread_idx < CLUSTERS) arrive_cluster(&empty[qidx], warpgroup_linear_thread_idx);
    }
    int p = 0;
    int qidx = 0;
    int grid_row_cuda_block_idx, grid_col_cuda_block_idx;
    while (schedule.next(grid_row_cuda_block_idx, grid_col_cuda_block_idx)) {
        grid_col_cuda_block_idx = grid_col_cuda_block_idx * CLUSTER_N + rank_n;
        grid_row_cuda_block_idx = grid_row_cuda_block_idx * CLUSTER_M + rank_m;
        {
            // >> same wrap and phase rule as the producer
            if (qidx == QSIZE) {qidx = 0; p ^= 1; };
            // >> wait until stage qidx has its arrival and all its bytes
            wait(&full[qidx], p);
            warpgroup_arrive();
            #pragma unroll
            for (int m_it = 0; m_it < WGM/WGMMA_M; ++m_it) {
                bf16 *wgmma_BMBK_shared = BMBK_shared + qidx*BK*BM + 64*(m_it + wg_idx*WGM/WGMMA_M)*WGMMA_M;
                bf16 *wgmma_BNBK_shared = BNBK_shared + qidx*BK*BN;
                {
                    // >> first K step of a tile: ScaleD = 0 overwrites D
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
            // >> close the batch of four wgmma ...
            warpgroup_commit_batch();
            // >> ... and wait for all of them
            warpgroup_wait();
            // >> thread 0 frees the stage in rank 0, thread 1 in rank 1
            if (warpgroup_linear_thread_idx < CLUSTERS) arrive_cluster(&empty[qidx], warpgroup_linear_thread_idx);
            ++qidx;
        }
```

The other 63 K steps are the same with `ScaleD = 1`:

[`matmul_11.cuh`, lines 469–490](https://github.com/pranjalssh/fast.cu/blob/2dfe5e26aecfd9e5f27bf9d5837deea01acda24b/h100/matmul/matmul_11.cuh#L469-L490).

```cpp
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

#### C store

[`matmul_11.cuh`, lines 492–530](https://github.com/pranjalssh/fast.cu/blob/2dfe5e26aecfd9e5f27bf9d5837deea01acda24b/h100/matmul/matmul_11.cuh#L492-L530). Comments marked `>>` are added here.

```cpp
// >> only thread 128 has a bulk group to wait for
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
// >> named barrier 1, 256 threads: both consumers, not the producer
asm volatile("bar.sync 1, 256;\n");

if (threadIdx.x == 128) {
    // >> the store reads sC asynchronously; the consumers go straight on to the next tile
    store_async(&tensorMapC, (bf16*)&sC[0], grid_row_cuda_block_idx*BM, grid_col_cuda_block_idx*BN);
    asm volatile("cp.async.bulk.commit_group;");
}
```

#### All three together

![Stage index and phase bit as the K steps go by](stage-phases.svg)

The stage and the phase keep counting across tiles. Tile 2 starts at K step 64, in stage 1 with phase 1. The producer and the consumers agree on this without telling each other, because they walk the same {doc}`tile list <scheduler>` and the same number of K steps per tile.

## Backpressure

The producer runs ahead until it finds a stage still in use. With three stages it can be at most three K steps ahead of the slowest consumer of the pair. When the consumers fall behind, for example while they write `sC` at the end of a tile, the producer keeps filling the stages of the next tile and then stops at the first `empty` wait.

Suppose one consumer of rank 1 is stuck writing the pair's first tile, K steps 0 to 63, into `sC`. Its partner in rank 1 can't go on either: it waits at `bar.sync 1, 256`. Both have already freed the stages of that tile, so both producers load steps 0, 1 and 2 of the next one, into stages 1, 2 and 0. Only the two consumers of rank 0 use them. Step 3 needs stage 1 again, and in both CTAs `empty[1]` has two of its four arrivals, because rank 1's consumers haven't started the tile. So both producers stop there, and so do rank 0's consumers, with nothing left to multiply.

Which side of the barrier the consumer is stuck on makes a difference. If both had passed `bar.sync` and one got stuck after it, its partner could go on, and three consumers would use those three steps.

:::{admonition} Mix-up
:class: mixup

**First version:** With one consumer stuck, "the other three consumers use" the next three K steps.

**Corrected:** Only rank 0's two do. Rank 1's second consumer is waiting for the stuck one at `bar.sync 1, 256`.

**The trap:** `full` and `empty` are not the only waits. To see who a stuck thread holds up, go through every wait it takes part in, named barriers included.
:::

When a consumer starts the next tile, up to three stages may already be full, so its first `wgmma` may not have to wait for memory. It still checks `full` for each stage. That is how kernel 6 onwards hides the store: the producer uses the store's time to fill the ring for the next tile.

## Backpressure between CTAs

![Each CTA's full barrier gets its own producer's arrival and bytes from both producers; each empty barrier gets arrivals from the consumers of both CTAs](cluster-barriers.svg)

The `empty` barriers tie the two CTAs of a pair together. A stage can be refilled only when all four consumers, two per CTA, have finished with it. So over a tile, a pair moves at the speed of its slower CTA. The faster one can still get ahead, by the stages that are already full: at most three K steps. That is the price of sharing B: two CTAs that load B once also have to wait for each other.

The barriers on the other side are local. Each CTA's consumers wait only on their own `full[i]`. A CTA whose A arrives early still waits for its B, which comes from rank 0, but it doesn't wait for anything in the other CTA's barriers.

## Who waits for whom

| Wait | Who waits | What is true once it returns |
|---|---|---|
| `barrier.cluster`, once at the start | all 384 threads of each CTA, 768 in the pair | both CTAs have set up their barriers and loaded their tile lists |
| `empty[i]` | the producer thread of each CTA, on its own copy | four arrivals, one per consumer of the pair: nobody still reads that stage |
| `full[i]` | the 256 consumer threads of one CTA | A and B of that K step have landed in this CTA |
| `wgmma.wait_group 0`, every K step | each consumer, for the batch it has just committed | its multiplies are done, so it may arrive on `empty[i]` |
| `cp.async.bulk.wait_group 0`, once per tile | all 256 consumer threads, each for its own groups | for thread 128, the previous tile's store is complete. The others have no group to wait for |
| `bar.sync 1, 256`, once per tile | the 256 consumer threads of one CTA | both halves of `sC` are written |

These are the waits for data and for each other. At the start `setmaxnreg.inc` can also wait, for registers the producer gives up.

## The C store has one buffer

`sC` is a single buffer, not a ring. It is used once per tile, with 64 K steps between two uses. The order for one tile:

1. Thread 128 waits until its previous store is complete.
2. All 256 consumer threads write their values. The other 255 don't wait for step 1, as the question above explains.
3. `bar.sync 1, 256` waits for both consumers.
4. Thread 128 issues the TMA store and commits it.

The consumers don't wait for the store to finish. They go on to the next tile's first `wait(full)` while TMA reads `sC`, and step 1 of the next tile is where thread 128 waits for the store. That wait has no `.read`, so it lasts until the whole store is complete, not just until TMA has finished reading `sC`. Reading is all that reusing the buffer needs, and it is what CUTLASS waits for.

**What the code leaves open.** Two things have to be ordered here, and they run in opposite directions. Before anyone overwrites `sC`, every writer has to know that TMA has read the old tile. Only thread 128 knows. The barrier in step 3 can't tell the others, because it comes after they have written. Then, before TMA reads the new tile, the writes have to be made visible to it. PTX has `fence.proxy.async` for that, and the compiled kernel has no such fence. One barrier after the writing can't do both jobs. The 64 K steps make the first problem unlikely to show, but that is an argument about time, not a guarantee. [Beside NVIDIA's CuTe DSL](cute-dsl.md#10-what-matmul_11-leaves-out-and-what-covers-it) takes up both, and two more at the end of the kernel, with the lines that close them.

:::{admonition} Mix-up
:class: mixup

**First version:** The race "can't happen in practice, because a whole tile of 64 K steps passes between two stores".

**Corrected:** It is unlikely. Nothing in the code makes it impossible.

**The trap:** A long gap between two events looks like an order, but isn't one. For each "this is safe", ask which wait the writer itself goes through. Here 255 of the 256 writers go through no wait for TMA's read.
:::
