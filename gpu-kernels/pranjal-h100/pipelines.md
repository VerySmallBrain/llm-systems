# Pipelines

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

It doesn't strictly have to. Rank 1's `empty[i]` counts four arrivals, two from each CTA, because the same code runs in both CTAs. For rank 0 that is necessary: it writes B into rank 1's shared memory, so it must wait until rank 1's consumers are done. For rank 1 it is extra, but it costs little. Its stage can't become full without rank 0's B, and that already waits for all four consumers.

:::{admonition} Question
:class: question

Does `cp.async.bulk.wait_group 0` at the start of the epilogue make every consumer thread wait for the previous TMA store?
:::

No. Bulk groups belong to the thread that commits them, and only thread 128 does. So only that thread waits; for the other 255 the instruction returns at once. The race it should prevent, overwriting `sC` while TMA still reads the previous tile, can't happen in practice, because a whole tile of 64 K steps passes between two stores. See the {doc}`article page <../pranjal-h100>` for this and the missing proxy fence.

## How the pipelines nest

### 1. The nesting structure for one output tile

```cpp
// for each cluster tile, in the order of the Hilbert list:      (scheduler)
//     this CTA's tile = the cluster tile + rank_m · 128 rows
//     for each of K / 64 = 64 K steps:                          (input ring)
//         stage = g % 3, phase = (g / 3) % 2, g counting over all tiles
//         producer: wait empty, expect bytes, TMA A (and B on rank 0)
//         consumers: wait full, 4 × wgmma m64n256k16, wait, arrive empty ×2
//     consumers: write d to sC, named barrier                    (C store)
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
    if (tid == 0) {
        int p = 0;
        int qidx = 0;
        uint32_t col_mask = 0;
        for (int i = 0; i < CLUSTER_M; ++i) {
            col_mask |= (1 << (i * CLUSTER_N));
        }
        int num_block_m, num_block_n;
        while (schedule.next(num_block_m, num_block_n)) {
            num_block_n = num_block_n * CLUSTER_N + rank_n;
            num_block_m = num_block_m * CLUSTER_M + rank_m;

            for (int block_k_iter = 0; block_k_iter < num_blocks_k; ++block_k_iter, ++qidx) {
                // >> stage index wraps: flip the phase this role waits for
                if (qidx == QSIZE) { qidx = 0; p ^= 1;}
                // >> wait until all four consumers of the pair have freed this stage
                wait(&empty[qidx], p);

                // >> one arrival, and 49,152 bytes to come
                expect_bytes(&full[qidx], (BK*BN+BK*BM)*sizeof(bf16));
                if constexpr (CLUSTER_N > 1) {
                    uint32_t mask = ((1 << CLUSTER_N) - 1) << (rank_m * CLUSTER_N);
                    if (rank_n == 0) {
                        load_async_multicast(&sA[qidx*BK*BM], &tensorMapA, &full[qidx], block_k_iter*BK, num_block_m*BM, mask);
                    }
                } else {
                    load_async(&sA[qidx*BK*BM], &tensorMapA, &full[qidx], block_k_iter*BK, num_block_m*BM);
                }

                // >> CLUSTER_M = 2: B is shared, only rank 0 loads it
                if constexpr (CLUSTER_M > 1) {
                    if (rank_m == 0) {
                        load_async_multicast(&sB[qidx*BK*BN], &tensorMapB, &full[qidx], block_k_iter*BK, num_block_n*BN, col_mask << rank_n);
                    }
                } else {
                    // >> (the branch for CLUSTER_M = 1)
                    load_async(&sB[qidx*BK*BN], &tensorMapB, &full[qidx], block_k_iter*BK, num_block_n*BN);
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
    float d[B_WG_M/WGMMA_M][WGMMA_N/16][8];
    --wg_idx;
    for (int qidx = 0; qidx < QSIZE; ++qidx) {
        // >> start by freeing every stage, in both CTAs: this completes phase 0 of each empty barrier
        if (tid < CLUSTERS) arrive_cluster(&empty[qidx], tid);
    }
    int p = 0;
    int qidx = 0;
    int num_block_m, num_block_n;
    while (schedule.next(num_block_m, num_block_n)) {
        num_block_n = num_block_n * CLUSTER_N + rank_n;
        num_block_m = num_block_m * CLUSTER_M + rank_m;
        {
            // >> same wrap and phase rule as the producer
            if (qidx == QSIZE) {qidx = 0; p ^= 1; };
            // >> wait until stage qidx has its arrival and all its bytes
            wait(&full[qidx], p);
            warpgroup_arrive();
            #pragma unroll
            for (int m_it = 0; m_it < B_WG_M/WGMMA_M; ++m_it) {
                bf16 *wgmma_sA = sA + qidx*BK*BM + 64*(m_it + wg_idx*B_WG_M/WGMMA_M)*WGMMA_M;
                bf16 *wgmma_sB = sB + qidx*BK*BN;
                {
                    // >> first K step of a tile: ScaleD = 0 overwrites D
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
            // >> close the batch of four wgmma ...
            warpgroup_commit_batch();
            // >> ... and wait for all of them
            warpgroup_wait();
            // >> thread 0 frees the stage in rank 0, thread 1 in rank 1
            if (tid < CLUSTERS) arrive_cluster(&empty[qidx], tid);
            ++qidx;
        }
```

`arrive_cluster` is how a consumer reaches a barrier in the other CTA:

[`matmul_11.cuh`, lines 275–286](https://github.com/pranjalssh/fast.cu/blob/2dfe5e26aecfd9e5f27bf9d5837deea01acda24b/h100/matmul/matmul_11.cuh#L275-L286). Comments marked `>>` are added here.

```cpp
__device__ void arrive_cluster(uint64_t* bar, uint32_t cta_id, uint32_t count=1) {
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(bar));
    // Call arrive on barrier stored in SM number `cta_id`
    // Use mapa.shared instruction to access other SM's barrier.
    asm volatile(
        "{\n"
        ".reg .b32 remAddr32;\n"
        // >> mapa: from this CTA's address to the same place in CTA cta_id
        "mapa.shared::cluster.u32  remAddr32, %0, %1;\n"
        // >> then one arrival there
        "mbarrier.arrive.shared::cluster.b64  _, [remAddr32], %2;\n"
        "}"
        :: "r"(smem_addr), "r"(cta_id), "r"(count));
}
```

It works because both CTAs lay out shared memory the same way, so an address differs only in which CTA it belongs to. For its own CTA the code uses the same path.

The other 63 K steps are the same with `ScaleD = 1`:

[`matmul_11.cuh`, lines 469–490](https://github.com/pranjalssh/fast.cu/blob/2dfe5e26aecfd9e5f27bf9d5837deea01acda24b/h100/matmul/matmul_11.cuh#L469-L490).

```cpp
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

#### C store

[`matmul_11.cuh`, lines 492–530](https://github.com/pranjalssh/fast.cu/blob/2dfe5e26aecfd9e5f27bf9d5837deea01acda24b/h100/matmul/matmul_11.cuh#L492-L530). Comments marked `>>` are added here.

```cpp
// >> only thread 128 has a bulk group to wait for
asm volatile("cp.async.bulk.wait_group 0;");

int lane = tid % 32, warp = tid / 32;
int row = warp*16 + lane / 4;

bf16* block_sC = sC + wg_idx*B_WG_M*BN;
#pragma unroll
for (int m_it = 0; m_it < B_WG_M/WGMMA_M; ++m_it) {
    int yo = m_it*WGMMA_M;
    #pragma unroll
    for (int w = 0; w < WGMMA_N; w+=16) {
        int col = w + 2*(tid % 4);
        #define ST(i, j, v) block_sC[(j)*B_WG_M + (i) + yo] = v

        ST(row, col, d[m_it][w/16][0]);
        ST(row+8, col, d[m_it][w/16][2]);


        ST(row, col+1, d[m_it][w/16][1]);
        ST(row+8, col+1, d[m_it][w/16][3]);


        ST(row, col+8, d[m_it][w/16][4]);
        ST(row+8, col+8, d[m_it][w/16][6]);


        ST(row, col+9, d[m_it][w/16][5]);
        ST(row+8, col+9, d[m_it][w/16][7]);

        #undef ST
    }
}
// Wait for all 256 consumer threads to reach here
// >> named barrier 1, 256 threads: both consumers, not the producer
asm volatile("bar.sync 1, 256;\n");

if (threadIdx.x == 128) {
    // >> the store reads sC asynchronously; the consumers go straight on to the next tile
    store_async(&tensorMapC, (bf16*)&sC[0], num_block_m*BM, num_block_n*BN);
    asm volatile("cp.async.bulk.commit_group;");
}
```

#### All three together

![Stage index and phase bit as the K steps go by](stage-phases.svg)

The stage and the phase keep counting across tiles. Tile 2 starts at K step 64, in stage 1 with phase 1. The producer and the consumers agree on this without telling each other, because they walk the same {doc}`tile list <scheduler>` and the same number of K steps per tile.

## Backpressure

The producer runs ahead until it finds a stage still in use. With three stages it can be at most three K steps ahead of the slowest consumer of the pair. When the consumers fall behind, for example while they write `sC` at the end of a tile, the producer keeps filling the stages of the next tile and then stops at the first `empty` wait.

Suppose one consumer of rank 1 is stuck writing out the pair's first tile, K steps 0 to 63. Stages 1, 2 and 0 are free, so both producers load steps 0, 1 and 2 of the next tile. The other three consumers use them. Step 3 needs stage 1 again, and the stuck consumer hasn't freed it. So both producers stop there, and so do the three consumers, with nothing left to multiply.

At the start of a tile the consumers find up to three stages already full, so their first `wgmma` don't wait for memory. That is how kernel 6 onwards hides the store: the producer uses the store's time to fill the ring for the next tile.

## Backpressure between CTAs

![Each CTA's full barrier gets its own producer's arrival and bytes from both producers; each empty barrier gets arrivals from the consumers of both CTAs](cluster-barriers.svg)

The `empty` barriers tie the two CTAs of a pair together. A stage can be refilled only when all four consumers, two per CTA, have finished with it. So over a tile, a pair moves at the speed of its slower CTA. The faster one can still get ahead, by the stages that are already full: at most three K steps. That is the price of sharing B: two CTAs that load B once also have to wait for each other.

The barriers on the other side are local. Each CTA's consumers wait only on their own `full[i]`. A CTA whose A arrives early still waits for its B, which comes from rank 0, but it doesn't wait for anything in the other CTA's barriers.

## Who waits for whom

| Wait | Who takes part | What it proves |
|---|---|---|
| `barrier.cluster`, once at the start | all 768 threads of the pair | both CTAs have set up their barriers and tile lists |
| `setmaxnreg.inc`, once at the start | the 256 consumer threads of one CTA | the producer warpgroup has given up its registers with `setmaxnreg.dec`, so there are enough to take |
| `empty[i]` | the producer thread of each CTA waits; four arrivals, one per consumer of the pair | no consumer still reads that stage |
| `full[i]` | the 256 consumer threads of one CTA wait | A and B of that K step have landed in this CTA |
| `bar.sync 1, 256` | the 256 consumer threads of one CTA | both halves of `sC` are written |
| `cp.async.bulk.wait_group 0` | thread 128 only | its previous store is complete |

## The C store has one buffer

`sC` is a single buffer, not a ring. That works because it is used once per tile and the store is far shorter than a tile's 64 K steps. The order for one tile:

1. Thread 128 waits until its previous store is complete.
2. All 256 consumer threads write their values. The other 255 don't wait for step 1, as the question above explains.
3. `bar.sync 1, 256` waits for both consumers.
4. Thread 128 issues the TMA store and commits it.

The consumers don't wait for the store to finish. They go on to the next tile's first `wait(full)` while TMA reads `sC`, and step 1 of the next tile is where thread 128 waits for the store. That wait has no `.read`, so it lasts until the whole store is complete, not just until TMA has finished reading `sC`. Reading is all that reusing the buffer needs, and it is what CUTLASS waits for.
