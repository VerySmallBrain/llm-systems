# Pipelines

The kernel has three pipelines. AB carries the inputs from the TMA warp to the MMA warp, ACC carries the accumulators from the MMA warp to the epilogue, and the C store carries the output from the epilogue to global memory. This page takes them one at a time, then nested inside each other, then warp by warp in the code. gau-nernst's v6 has the same design in raw mbarriers, and is set beside them near the end.

## Basic knowledge

A pipeline is a ring of buffers, its **stages**, between a role that fills them and a role that empties them. Each stage of AB and ACC has two barriers: one that says it is full and one that says it is empty. The producer waits for *empty*, fills the stage, and signals *full*. The consumer waits for *full*, uses the stage, and signals *empty*. Each side keeps its own place in the ring, so the two can be on different stages.

After the last stage the ring starts again at stage 0. A barrier's *phase* flips each time it completes, and each side waits for the phase it expects, so the second use of a stage can't be mistaken for the first.

What the two sides do is not always done by the warp itself:

- **A TMA load counts bytes.** The full barrier of an input stage knows how many bytes to expect. TMA lowers the count as they land, and the stage is full when the last one arrives. The TMA warp never has to say so.
- **A multiply is committed.** The MMA warp issues its multiplies and goes on. A `tcgen05.commit` after them signals a barrier when they have finished. That is how it frees an input stage, and how it hands over an accumulator.

## The three pipelines

| Pipeline | One stage holds | Producer | Consumer |
|---|---|---|---|
| AB: 8 stages in shared memory | A and B for one K step: 24,576 bytes per CTA, 49,152 for the pair | TMA warp: waits for an empty stage, issues the loads. The arriving bytes mark it full. | MMA warp: waits for a full stage, issues 4 multiplies, releases it |
| ACC: 2 stages in tensor memory | one 128 × 128 FP32 accumulator per CTA | MMA warp: acquires an empty accumulator, runs all 128 K steps into it, commits it | epilogue: waits for a full accumulator, reads it in 4 pieces, releases it |
| C store: 4 stages in shared memory | one 128 × 32 output piece, when the TMA store is on | epilogue: writes a piece, issues its TMA store, commits it, waits for the next stage to be free | none in the code: TMA reads the stage by itself |

The first two are created together, before the warps split:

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

**The ACC consumer count.** The group is sized 4 × 2 = 8, one per epilogue warp across the pair. The release itself happens inside [the epilogue helper](https://github.com/NVIDIA/cutlass/blob/3476ddb7bd6ca4161a0169103ceaa20ce0eb891f/python/CuTeDSL/cutlass/utils/gemm/sm100.py#L274-L279), where one elected thread of each warp makes it, so eight arrive. gau-nernst's v6 does exactly the same: its epilogue barrier expects 4 × 2 = 8 arrivals, and one elected thread of each epilogue warp arrives.

**Handles.** `make_participants()` gives AB a producer and a consumer, each with its own place in the ring. `acquire_and_advance()` and `wait_and_advance()` wait for a stage, move on to the next one, and return a *handle* to the stage just acquired. The handle carries what the copies need: `handle.barrier`, the stage number `handle.index`, and `handle.count`, which starts at 0 after each `reset()` and goes up by one per stage, so it is the K step. `handle.release()` frees the stage. ACC uses explicit states instead, `acc_producer_state` in the MMA warp (line 864) and `acc_consumer_state` in the epilogue (line 977), with separate calls to wait, commit or release, and advance.

## How the pipelines nest

### 1. One output tile

Leave the warps out for a moment, and follow one tile of C for a single pair.

**Filling the accumulator.** One accumulator is held for the whole tile, while the input stages come and go inside it:

```py
def fill_accumulator(tile):
    ACC.producer_acquire()          # an empty accumulator
    for k_step in tile.k_steps:     # 128 of them
        AB.consumer_wait()          # A and B for this step
        multiply_into_accumulator(k_step)
        AB.consumer_release()
    ACC.producer_commit()           # the whole tile is in it
```

The accumulator has to be free before the first multiply and complete after the last one, so its acquire and commit stand outside the K loop. Each K step brings a different input stage, and all 128 of them add up in the same place.

**Emptying the accumulator.** Now the accumulator is the source, and the output stages come and go inside it:

```py
def empty_accumulator(tile):
    ACC.consumer_wait()             # the whole tile is in it
    for piece in tile.pieces:       # 4 of 128 × 32
        registers = load_from_accumulator(piece)
        write_to_sC(convert(registers))
        issue_TMA_store(piece)
        C.producer_commit()
        C.producer_acquire()        # the next output stage
    ACC.consumer_release()
```

The two loops cut the tile in different directions. The first cuts the work along K, and every step touches the whole 256 × 128 result. The second cuts the result along N, and every piece already has all of K in it.

### 2. Who does what

Three roles run at the same time, and each goes through the same tiles in the same order, with its own scheduler:

```py
# TMA warp, warp 5 of each CTA
for tile in my_tiles:
    for k_step in tile.k_steps:
        AB.producer_acquire()
        issue_TMA_loads(tile, k_step)   # A and B

# MMA warp, warp 4 of each CTA
for tile in my_tiles:
    fill_accumulator(tile)              # only the leader CTA issues it

# epilogue, warps 0 to 3 of each CTA
for tile in my_tiles:
    empty_accumulator(tile)
```

Loading is the only part that isn't inside an accumulator. So it is the only part that can start on a tile before there is an accumulator for it.

The MMA warp stands in two pipelines at once: it empties AB and fills ACC. So does the epilogue, which empties ACC and fills the C store. That is what ties the three together.

### 3. The code, warp by warp

Here is the real code of each role. Before the roles split, every CTA sets up its barriers and calls `pipeline_init_arrive()`. Then it makes its tensors and calls `pipeline_init_wait()`, which holds it until the whole cluster has arrived.

#### TMA warp

[`dense_gemm_persistent.py`, lines 784–846](https://github.com/NVIDIA/cutlass/blob/3476ddb7bd6ca4161a0169103ceaa20ce0eb891f/examples/python/CuTeDSL/blackwell/dense_gemm_persistent.py#L784-L846). Comments marked `>>` are added here.

```py
while work_tile.is_valid_tile:
    # Get tile coord from tile scheduler
    cur_tile_coord = work_tile.tile_idx
    mma_tile_coord_mnl = (
        cur_tile_coord[0] // cute.size(tiled_mma.thr_id.shape),
        cur_tile_coord[1],
        cur_tile_coord[2],
    )

    #
    # Slice to per mma tile index
    #
    # ((atom_v, rest_v), RestK)
    tAgA_slice = tAgA[
        (None, mma_tile_coord_mnl[0], None, mma_tile_coord_mnl[2])
    ]
    # ((atom_v, rest_v), RestK)
    tBgB_slice = tBgB[
        (None, mma_tile_coord_mnl[1], None, mma_tile_coord_mnl[2])
    ]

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

    #
    # Advance to next tile
    #
    tile_sched.advance_to_next_work()
    work_tile = tile_sched.get_current_work()

#
# Wait A/B buffer empty
#
# >> after the last tile: wait until the last stage used has been freed
ab_producer.tail()
```

Each K step takes one stage and fills it with two loads. `try_acquire()` looks whether a stage is empty and returns at once. The answer goes into `acquire_and_advance()`, which returns straight away if the stage was empty and otherwise waits for it. Inside the loop, this is the only place where the TMA warp can be held up.

Taking a stage also prepares it. In the leader, `acquire_and_advance()` tells the stage's full barrier to expect 49,152 bytes, the A and B of both CTAs. Each CTA then issues its own two loads on that barrier. The warp doesn't wait for them, and never commits the stage: the bytes do that when they land. So at any moment one stage can be in use by the multiply, another full, and a third still filling up.

The end of the loop checks the next stage early, but only while the tile has K steps left. The first check of a tile is made at the top, after `ab_producer.reset()`. When the tiles have run out, `ab_producer.tail()` keeps the warp alive until the last stage it filled has been released, because that release will still arrive on this CTA's barrier.

#### MMA warp

[`dense_gemm_persistent.py`, lines 864–945](https://github.com/NVIDIA/cutlass/blob/3476ddb7bd6ca4161a0169103ceaa20ce0eb891f/examples/python/CuTeDSL/blackwell/dense_gemm_persistent.py#L864-L945). Comments marked `>>` are added here.

```py
# >> ACC's place in the ring, kept by this warp
acc_producer_state = pipeline.make_pipeline_state(
    pipeline.PipelineUserType.Producer, self.num_acc_stage
)

while work_tile.is_valid_tile:
    # Get tile coord from tile scheduler
    cur_tile_coord = work_tile.tile_idx
    mma_tile_coord_mnl = (
        cur_tile_coord[0] // cute.size(tiled_mma.thr_id.shape),
        cur_tile_coord[1],
        cur_tile_coord[2],
    )

    # Set tensor memory buffer for current tile
    # (MMA, MMA_M, MMA_N)
    # >> pick the accumulator: only an address so far
    tCtAcc = tCtAcc_base[(None, None, None, acc_producer_state.index)]

    # Peek (try_wait) AB buffer full for k_tile = 0
    ab_consumer.reset()
    peek_ab_full_status = cutlass.Boolean(1)
    # >> only the leader waits for the pair's inputs
    if is_leader_cta:
        peek_ab_full_status = ab_consumer.try_wait()

    #
    # Wait for accumulator buffer empty
    #
    # >> claim an accumulator before the first multiply of the tile
    if is_leader_cta:
        acc_pipeline.producer_acquire(acc_producer_state)

    #
    # Reset the ACCUMULATE field for each tile
    #
    tiled_mma.set(tcgen05.Field.ACCUMULATE, False)

    #
    # Mma mainloop
    #
    for k_tile in range(k_tile_cnt):
        # >> the other CTA goes through the loop and issues nothing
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

    #
    # Async arrive accumulator buffer full
    #
    # >> hand the accumulator over once its last multiply finishes
    if is_leader_cta:
        acc_pipeline.producer_commit(acc_producer_state)
    # >> both CTAs move on to the other accumulator
    acc_producer_state.advance()

    #
    # Advance to next tile
    #
    tile_sched.advance_to_next_work()
    work_tile = tile_sched.get_current_work()

#
# Wait for accumulator buffer empty
#
# >> after the last tile: wait until the epilogue has emptied the last accumulator
acc_pipeline.producer_tail(acc_producer_state)
```

The order of the first two waits matters. The check on the input stage only looks, so it can come first. Then the warp claims an accumulator, and only after that does it take its first input stage. If both accumulators are still in use, it stops at `producer_acquire()` and doesn't touch the inputs, even if all eight stages are full.

In the loop, each step waits for its stage, issues four multiplies, and releases the stage. `ACCUMULATE` is off for the first multiply of the tile, which overwrites what the last tile left behind, and on for the other 511. The release and the commit are both promises: they arrive on their barriers when the multiplies before them have finished, not when the warp reaches the line. So the warp can be a few K steps ahead of the Tensor Cores.

Only the leader waits, multiplies, releases and commits. Its signals reach both CTAs of the pair, so each TMA warp learns from its own barrier that the stage is free, and each epilogue learns from its own barrier that the accumulator is full. In return, the epilogues of both CTAs release the accumulator on the leader's barrier, the only one that is waited on. The other CTA's MMA warp steps its scheduler and its ACC state (line 934), and does nothing else.

#### Epilogue warps

[`dense_gemm_persistent.py`, lines 964–989](https://github.com/NVIDIA/cutlass/blob/3476ddb7bd6ca4161a0169103ceaa20ce0eb891f/examples/python/CuTeDSL/blackwell/dense_gemm_persistent.py#L964-L989). Comments marked `>>` are added here.

```py
# >> warp 0 allocates the columns; the other calls do nothing
tmem.allocate(self.num_tmem_alloc_cols)

#
# Retrieving tensor memory ptr and make accumulator tensor
#
# >> wait until the address is there, as the MMA warp does
tmem.wait_for_alloc()
tmem_ptr = tmem.retrieve_ptr(self.acc_dtype)
# (MMA, MMA_M, MMA_N, STAGE)
tCtAcc_base = cute.make_tensor(tmem_ptr, tCtAcc_fake.layout)

#
# Persistent tile scheduling loop for epilogue
#
acc_consumer_state = pipeline.make_pipeline_state(
    pipeline.PipelineUserType.Consumer, self.num_acc_stage
)

if cutlass.const_expr(self.use_tma_store):
    assert tma_atom_c is not None and sC is not None
    c_producer_group = pipeline.CooperativeGroup(
        pipeline.Agent.Thread,
        32 * len(self.epilogue_warp_id),
    )
    # >> this pipeline has no barriers of its own
    c_pipeline = pipeline.PipelineTmaStore.create(
        num_stages=self.num_c_stage, producer_group=c_producer_group
    )
```

The meeting for the address counts 160 threads: the MMA warp and the four epilogue warps. The TMA warp has no use for tensor memory, so it isn't part of it and can start loading at once.

What follows is the loop over tiles, which calls the helper once per tile ({doc}`Scheduler <scheduler>` shows it). The helper is in the CUTLASS library and not in this file, so here is what it does for one tile, in outline:

```py
ACC.consumer_wait()                       # all four warps wait
for piece in tile.pieces:
    registers = tcgen05_ld(piece)         # all four warps
    sC[stage] = convert(registers)        # all four warps
    make_visible_to_TMA()
    the_four_warps_meet()
    if warp == 0:
        issue_TMA_store(sC[stage])
        C.producer_commit()
        C.producer_acquire()              # wait for the next stage
    the_four_warps_meet()
the_four_warps_meet()                     # once more, after the last piece
ACC.consumer_release()                    # one thread of each warp
```

Three things here are easy to run together. Picking the accumulator only works out an address, and the epilogue may do that while the multiplies are still writing there. Getting through `consumer_wait()` is what allows it to read. And a load that has been issued still has to finish before its values can be used.

The four warps meet twice for each piece. The first time is so that warp 0 doesn't start the store before the others have written their part. The second is so that nobody writes to the next stage before warp 0 has seen that it is free. After the last piece they meet once more. By then all 128 threads have finished with the accumulator, so one thread of each warp can release it for the others.

The release comes after the last piece. By then all four stores have been issued, but they may still be running. They read from shared memory, so they no longer need the accumulator.

#### All three together

The numbers are stage indices, for the first tiles of one pair. Bold marks where a stage is used again, so the producer may have to wait.

| Tile | AB stages, K steps 0 to 127 | ACC stage | C stages, pieces 0 to 3 |
|---|---|---|---|
| 0 | 0 to 7, then **15 more times round** | 0 | 0, 1, 2, 3 |
| 1 | **0 to 7, 16 times round** | 1 | **0, 1, 2, 3** |
| 2 | **0 to 7, 16 times round** | **0** | **0, 1, 2, 3** |
| 3 | **0 to 7, 16 times round** | **1** | **0, 1, 2, 3** |

A tile takes 128 input stages, and 128 is a multiple of 8, so each tile starts at stage 0 again. The input ring turns 16 times for each tile while the accumulators change over once.

## Backpressure

A buffer that isn't emptied stops the warp that fills it. Because two of the roles stand in two pipelines, that can travel from the output all the way back to the loads:

1. TMA is slow to read, and the next output stage is still being read.
1. The epilogue waits in `c_pipeline.producer_acquire()`, partway through a tile.
1. It can't reach `acc_pipeline.consumer_release()`, so the accumulator stays taken.
1. The MMA warp finishes the other accumulator, comes back for this one, and waits in `acc_pipeline.producer_acquire()`.
1. Waiting there, it releases no input stages.
1. The TMA warp fills the stages that are left, then waits in `ab_producer.acquire_and_advance()`.

No barrier runs from the output to the loads. The epilogue passes the wait from the C store to ACC, and the MMA warp passes it from ACC to AB. The TMA warp doesn't know about accumulators at all. It only finds that no stage comes free.

Say TMA hasn't finished reading output stage 0, tile 0's first piece. Warp 0 can still issue the stores of pieces 1, 2 and 3. After piece 3 it asks for the next stage, which is stage 0 again, and waits. The other epilogue warps wait for warp 0 at the next barrier, so this CTA can't release accumulator 0. The pair can still finish tile 1 in accumulator 1. Tile 2 needs accumulator 0 again, so the MMA warp stops before its first multiply, even if its early check found the first input stage full. The TMA warp can then fill all 8 stages with K steps 0 to 7 of tile 2, and has to wait at step 8. That is one possible sequence. Which part stalls first depends on how long each one takes.

It is the reading that holds the stage, not the whole store. With four stages `producer_acquire()` comes down to `cp.async.bulk.wait_group.read 3`: of the stores issued so far, all but the last three must have been read out of shared memory. Once stage 0 has been read it can be used again, even while its values are still on their way to global memory.

:::{admonition} Mix-up
:class: mixup

**First version:** The example of a blocked stage began "Take one store that never finishes".

**Corrected:** It is TMA's read of the stage that has to be stuck. A store that is stuck later, on its way into C, holds nothing up here.

**The trap:** A TMA store has two ends, and they finish at different times. The wait says which one it means: `.read` is the end in shared memory. The {doc}`H100 kernel <../pranjal-h100/pipelines>` waits without `.read`, so there it is the whole store.
:::

It also works in the other direction. If the loads are slow, the MMA warp waits in `wait_and_advance()` with an accumulator in its hand, and the epilogue waits for that accumulator to be full.

## Backpressure between CTAs

Two of the counts in the creation code reach past one CTA.

**Loading.** Inside a pair nothing is multicast. The two CTAs hold different parts of the inputs, 128 rows of A and 64 rows of B each, and each loads its own. The multiply is what brings the two halves of B together. In a cluster larger than one pair, several pairs use the same inputs. Pairs beside each other along N share a tile of A, and pairs beside each other along M share a tile of B. Each CTA loads a part and multicasts it, so it also writes into the shared memory of its neighbours. It may only do that when they have all finished with that stage:

```py
num_tma_producer = self.num_mcast_ctas_a + self.num_mcast_ctas_b - 1
```

Despite its name this counts consumers, the MMA groups that have to release a stage before it can be filled again. The `- 1` is there because a pair's own release would otherwise be counted twice. For a single pair it is 1. In a 4 × 2 cluster, two pairs share each A tile and two share each B tile, so it is 3.

**Multiplying.** The pair's multiply writes to both CTAs' accumulators at once, so both have to be free. That is the 2 in `num_acc_consumer_threads`: the leader waits for the four epilogue warps of both CTAs, and so for the slower of the two.

Together, one store that TMA is slow to read, in one CTA, can hold up the loads of every CTA that shares an input with it.

## The C store needs only one cursor

AB and ACC each have two places in the ring, one for the producer and one for the consumer, because two different warps walk it. The C store has one. The epilogue chooses the stage to write to, and no other warp ever comes to empty it. TMA reads the stage in the background, and there is nothing in the code that follows along.

What is still needed is a way to know when a stage can be written again. `PipelineTmaStore` keeps that in the order of the stores. `producer_commit()` closes the store just issued as a group. `producer_acquire()` waits until every group but the last three has been read, one fewer than the four stages, so the oldest stage must be free. `producer_tail()` waits until none is.

## When the accumulator is released

With the TMA store, the accumulator is released after the store of the last of the four pieces has been issued. It could be released a little earlier: once the last `tcgen05.ld` has finished, everything the epilogue still needs is in registers. That would only save the end of the last piece, its conversion and the issue of its store, and the MMA warp usually has the other accumulator to work on anyway.

With direct stores, [the other helper](https://github.com/NVIDIA/cutlass/blob/3476ddb7bd6ca4161a0169103ceaa20ce0eb891f/python/CuTeDSL/cutlass/utils/gemm/sm100.py#L458-L463) does take that saving. It releases the accumulator right after the last load from tensor memory, before it converts the values and stores them. Nothing in it waits for that load to finish first. By NVIDIA's own PTX manual that is a bug: see the box in stage 5 of {doc}`Beside NVIDIA's CuTe DSL <cute-dsl>`.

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

`relinquish_alloc_permit()` lets the next CTA on this SM allocate, and `free()` gives the columns back.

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

## What the block-scaled kernel adds

The {doc}`block-scaled kernel <../block-scaled/pipelines>` has the same three pipelines, nested the same way, with the same checks before each wait. These are the differences:

| | This kernel | The block-scaled kernel |
|---|---|---|
| One AB stage | A and B, 24,576 bytes per CTA | A, B, SFA and SFB, 28,672 bytes per CTA |
| Tensor memory | two accumulators | two accumulators, plus room for SFA and SFB |
| Inside a K step | four multiplies | the scale factors are copied to tensor memory, then four multiplies |
| AB in the code | a producer and a consumer that return handles | explicit states: `producer_acquire(ab_producer_state)`, then `ab_producer_state.advance()` |
| AB in the CTA that doesn't lead | its consumer never moves, because the call is inside `if is_leader_cta` | its state advances with the leader's |
| ACC releases | 4 × 2 = 8, one thread per epilogue warp | `threads_per_warp` × 4 × 2 = 256, every thread |
| Early release | not needed: there are always two separate accumulators | needed for a 256-wide tile, where the two overlap. The epilogue then releases the accumulator before it has read all of it. |
| The epilogue's code | in a library helper | in the file itself |
