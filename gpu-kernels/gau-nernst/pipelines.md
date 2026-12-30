# Pipelines

NVIDIA's `dense_gemm_persistent.py` has the same three pipelines as the block-scaled kernel: AB from the TMA warp to the MMA warp, ACC from the MMA warp to the epilogue, and the C store from the epilogue to global memory. How they nest, how backpressure travels from the store back to the loads, and why the C store needs only one cursor are on the {doc}`block-scaled pipelines page <../block-scaled/pipelines>`, and hold here too. This page covers what differs, and sets gau-nernst's v6 beside it, barrier by barrier.

## The pipelines are created the same way

[`dense_gemm_persistent.py`, lines 602–633](https://github.com/NVIDIA/cutlass/blob/3476ddb7bd6ca4161a0169103ceaa20ce0eb891f/examples/python/CuTeDSL/blackwell/dense_gemm_persistent.py#L602-L633). Comments marked `>>` are added here.

```py
# Initialize mainloop ab_pipeline (barrier) and states
ab_pipeline_producer_group = pipeline.CooperativeGroup(pipeline.Agent.Thread)
# >> how many MMA groups use each input stage: 1 for a single pair
num_tma_producer = self.num_mcast_ctas_a + self.num_mcast_ctas_b - 1
ab_pipeline_consumer_group = pipeline.CooperativeGroup(
    pipeline.Agent.Thread, num_tma_producer
)
ab_producer, ab_consumer = pipeline.PipelineTmaUmma.create(
    barrier_storage=storage.ab_full_mbar_ptr.data_ptr(),
    num_stages=self.num_ab_stage,
    producer_group=ab_pipeline_producer_group,
    consumer_group=ab_pipeline_consumer_group,
    # >> both CTAs' A and B bytes, on the leader's barrier
    tx_count=self.num_tma_load_bytes,
    cta_layout_vmnk=cluster_layout_vmnk,
    defer_sync=True,
).make_participants()

# Initialize acc_pipeline (barrier) and states
acc_pipeline_producer_group = pipeline.CooperativeGroup(pipeline.Agent.Thread)
# >> the ACC consumers: one count per epilogue warp, for both CTAs
num_acc_consumer_threads = len(self.epilogue_warp_id) * (
    2 if use_2cta_instrs else 1
)
acc_pipeline_consumer_group = pipeline.CooperativeGroup(
    pipeline.Agent.Thread, num_acc_consumer_threads
)
acc_pipeline = pipeline.PipelineUmmaAsync.create(
    barrier_storage=storage.acc_full_mbar_ptr.data_ptr(),
    num_stages=self.num_acc_stage,
    producer_group=acc_pipeline_producer_group,
    consumer_group=acc_pipeline_consumer_group,
    cta_layout_vmnk=cluster_layout_vmnk,
    defer_sync=True,
)
```

| Pipeline | What one stage holds here | What it held in the block-scaled kernel |
|---|---|---|
| AB | A and B: 24,576 bytes per CTA, 49,152 for the pair | A, B, SFA and SFB: 28,672 per CTA |
| ACC | one 128 × 128 FP32 accumulator per CTA | the same, plus room for SFA and SFB |
| C | one 128 × 32 output piece, when the TMA store is on | the same |

**The ACC consumer count.** This file sizes the ACC consumer group as 4 × 2 = 8, one per epilogue warp across the pair. The block-scaled file counts `threads_per_warp` × 4 × 2 = 256. The release itself happens inside the epilogue helper, which isn't in this file, so the pinned code doesn't show how many arrivals each warp makes. A count of 8 works only if one thread of each warp arrives. gau-nernst's v6 does exactly that: its epilogue barrier expects 4 × 2 = 8 arrivals, and one elected thread of each epilogue warp arrives.

## The code uses handles, not states

The block-scaled file passes explicit pipeline states around: `ab_pipeline.producer_acquire(ab_producer_state)`, then `ab_producer_state.advance()`. This file uses the producer and consumer objects from `make_participants()`. `acquire_and_advance()` and `wait_and_advance()` return a handle that carries the barrier, the stage index and the K count, and `handle.release()` frees the stage:

[`dense_gemm_persistent.py`, lines 805–835](https://github.com/NVIDIA/cutlass/blob/3476ddb7bd6ca4161a0169103ceaa20ce0eb891f/examples/python/CuTeDSL/blackwell/dense_gemm_persistent.py#L805-L835). Comments marked `>>` are added here.

```py
# Peek (try_wait) AB buffer empty for k_tile = prefetch_k_tile_cnt
# >> the K count starts again at 0; the stage index carries on
ab_producer.reset()
# >> check the first stage without waiting
peek_ab_empty_status = ab_producer.try_acquire()

#
# Tma load loop
#
for k_tile in cutlass.range(0, k_tile_cnt, 1, unroll=1):
    # Conditionally wait for AB buffer empty
    # >> wait only if the check said the stage was still in use
    handle = ab_producer.acquire_and_advance(peek_ab_empty_status)

    # TMA load A/B
    cute.copy(
        tma_atom_a,
        tAgA_slice[(None, handle.count)],
        tAsA[(None, handle.index)],
        tma_bar_ptr=handle.barrier,
        mcast_mask=a_full_mcast_mask,
    )
    cute.copy(
        tma_atom_b,
        tBgB_slice[(None, handle.count)],
        tBsB[(None, handle.index)],
        tma_bar_ptr=handle.barrier,
        mcast_mask=b_full_mcast_mask,
    )

    # Peek (try_wait) AB buffer empty for k_tile = prefetch_k_tile_cnt + k_tile + 1
    peek_ab_empty_status = cutlass.Boolean(1)
    if handle.count + 1 < k_tile_cnt:
        peek_ab_empty_status = ab_producer.try_acquire()
```

[`dense_gemm_persistent.py`, lines 881–927](https://github.com/NVIDIA/cutlass/blob/3476ddb7bd6ca4161a0169103ceaa20ce0eb891f/examples/python/CuTeDSL/blackwell/dense_gemm_persistent.py#L881-L927). Comments marked `>>` are added here.

```py
# Peek (try_wait) AB buffer full for k_tile = 0
ab_consumer.reset()
peek_ab_full_status = cutlass.Boolean(1)
if is_leader_cta:
    # >> only the leader waits for the pair's inputs
    peek_ab_full_status = ab_consumer.try_wait()

#
# Wait for accumulator buffer empty
#
if is_leader_cta:
    # >> claim an accumulator before the first multiply of the tile
    acc_pipeline.producer_acquire(acc_producer_state)

#
# Reset the ACCUMULATE field for each tile
#
tiled_mma.set(tcgen05.Field.ACCUMULATE, False)

#
# Mma mainloop
#
for k_tile in range(k_tile_cnt):
    if is_leader_cta:
        # Conditionally wait for AB buffer full
        handle = ab_consumer.wait_and_advance(peek_ab_full_status)

        # tCtAcc += tCrA * tCrB
        num_kblocks = cute.size(tCrA, mode=[2])
        for kblk_idx in cutlass.range(num_kblocks, unroll_full=True):
            kblk_crd = (None, None, kblk_idx, handle.index)

            cute.gemm(
                tiled_mma,
                tCtAcc,
                tCrA[kblk_crd],
                tCrB[kblk_crd],
                tCtAcc,
            )
            # Enable accumulate on tCtAcc after first kblock
            tiled_mma.set(tcgen05.Field.ACCUMULATE, True)

        # Async arrive AB buffer empty
        # >> free the stage once its multiplies finish
        handle.release()

        # Peek (try_wait) AB buffer full for k_tile = k_tile + 1
        peek_ab_full_status = cutlass.Boolean(1)
        if handle.count + 1 < k_tile_cnt:
            peek_ab_full_status = ab_consumer.try_wait()
```

The ACC pipeline still uses an explicit state, `acc_producer_state`, in the MMA warp (line 864). Every CTA of the pair advances it (line 934), but only the leader acquires and commits.

The logic is the same as on the block-scaled page: the same peek with `try_acquire()` and `try_wait()`, the same restart of the K count per tile, and the same tail calls at the end.

## No early release of the accumulator

The block-scaled kernel has a case, a 256-wide tile, where its two accumulators overlap in tensor memory, and its epilogue then has to release the accumulator early, before it has read all of it. This file always has two separate accumulators, so that case doesn't exist. The epilogue releases each accumulator after the whole tile, inside the helper. What the {doc}`block-scaled page <../block-scaled/pipelines>` says about the earliest a stage could be released still applies, but this kernel never needs to try.

## Freeing tensor memory

[`dense_gemm_persistent.py`, lines 1035–1046](https://github.com/NVIDIA/cutlass/blob/3476ddb7bd6ca4161a0169103ceaa20ce0eb891f/examples/python/CuTeDSL/blackwell/dense_gemm_persistent.py#L1035-L1046). Comments marked `>>` are added here.

```py
if cutlass.const_expr(self.use_tma_store):
    # Wait for C store complete
    # >> with the TMA store: wait until the last stores have read shared memory
    c_pipeline.producer_tail()
else:
    # Synchronize before TMEM dealloc (done by the caller)
    # >> without it: the four epilogue warps meet before tensor memory is freed
    tmem_dealloc_barrier.arrive_and_wait()

#
# Dealloc the tensor memory buffer
#
tmem.relinquish_alloc_permit()
tmem.free(tmem_ptr)
```

## gau-nernst's v6, barrier by barrier

v6 writes each of these pipelines as raw mbarriers ([`matmul_v6.cu`](https://github.com/gau-nernst/learn-cuda/blob/3b90ac9b3f624bdf1f6f78d02dcd533675d36573/02e_matmul_sm100/matmul_v6.cu#L59-L76)):

| NVIDIA's pipeline | v6's barriers | Arrivals | Where it lives |
|---|---|---|---|
| AB full | one TMA barrier per stage, 7 | 2: each CTA's `expect_tx` | CTA 0 |
| AB empty | one MMA barrier per stage, 7 | 1: CTA 0's `tcgen05.commit` | both CTAs, by multicast |
| ACC full | two main loop barriers | 1: CTA 0's commit after the tile's last multiply | both CTAs, by multicast |
| ACC empty | two epilogue barriers | 8: one thread from each epilogue warp of both CTAs | CTA 0 |
| C store | none: v6 stores from registers | | |

Three things the CuTe pipelines do for you show up as code in v6:

- **Starting phases.** The MMA warp starts its wait on the epilogue barriers at phase 1, so that a barrier that has never completed counts as free. CuTe's producer state starts at the opposite phase for the same reason.
- **Counting both CTAs.** Each CTA's TMA copy and its `expect_tx` arrive on CTA 0's barrier, by clearing the cluster-rank bit of the address. CuTe counts both CTAs' bytes in `tx_count` and lets the leader set them.
- **The end of the kernel.** v6 puts a cluster barrier before freeing tensor memory, so neither CTA frees it while the other may still use it. In CuTe that is the 2-CTA tensor memory allocator's job, with its own barrier (`two_cta_tmem_dealloc_mbar_ptr`, line 651).
