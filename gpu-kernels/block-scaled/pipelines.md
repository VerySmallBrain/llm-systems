# Pipelines

## Basic knowledge

- TMA load pipelines can use **byte-counted transaction completion**: the pipeline stage is associated with an mbarrier and an expected `tx_count`, and the TMA engine updates that barrier as the requested bytes arrive in SMEM. The consumer can therefore wait until the expected transfer is complete. The C-store pipeline also uses TMA, but it tracks its stores as committed groups, not by bytes.
- UMMA pipelines do **not** generally use a byte-counted transaction count. After the MMA work producing an accumulator stage has been issued, the producer explicitly commits/arrives that ACC stage through the UMMA pipeline, e.g. with `producer_commit()`. The epilogue waits on that pipeline stage before consuming the accumulator and later calls `consumer_release()` when it has finished with it.

## The three pipelines

| Pipeline / buffered resource | Producer-side protocol | Consumer-side protocol |
|---|---|---|
| AB pipeline — staged A/B/SFA/SFB buffers in SMEM | TMA warp: `producer_acquire()` → TMA GMEM→SMEM load; the arriving bytes mark the stage full | MMA warp, per `bK` stage: `consumer_wait()` → `tcgen05.mma` consumes that SMEM stage → `consumer_release()` |
| ACC pipeline — staged accumulators in TMEM | MMA warp, per output tile: `acc_pipeline.producer_acquire(acc_producer_state)` → execute `tcgen05.mma` over all `bK` slices into that ACC stage → `acc_pipeline.producer_commit(acc_producer_state)` → advance | Epilogue: `acc_pipeline.consumer_wait(acc_consumer_state)` → `tcgen05.ld` reads epilogue subtiles from that TMEM accumulator → `acc_pipeline.consumer_release(acc_consumer_state)` → advance |
| C-store pipeline — staged output subtiles in SMEM | Epilogue: R2S fills stage → issue TMA SMEM→GMEM store → `producer_commit()` → `producer_acquire()`, which waits until the next stage is free | No software consumer warp. The asynchronous TMA store engine drains the stage; PipelineTmaStore tracks when that stage is safe for the software producer to reuse. |

## Misconceptions and analogies

A common source of confusion is thinking of the ACC pipeline as operating over all output tiles produced by all CTAs in the kernel. Each CTA has its own local accumulator pipeline state and its own TMEM accumulator stages, or participates in the corresponding shared 2CTA UMMA arrangement. The two-stage ACC pipeline therefore allows MMA production of the next output tile to overlap with epilogue consumption of the previous one while reusing a bounded amount of TMEM.

:::{admonition} Question
:class: question

In the A/B/SFA/SFB mainloop pipeline, does TMA load a large K region into SMEM and then let the MMA select the current `bK`, or does TMA already copy only the current CTA `bK` tile?
:::

TMA already copies only the current CTA K-slice. For each RestK position, the producer selects the corresponding `bK` tile in GMEM and issues TMA to move that slice into the current SMEM pipeline stage, together with the matching SFA/SFB data. Across the pair, the slice covers A : `bM × bK` = 256 × 256 and B : `bN × bK` = 128 × 256. Each CTA's own stage holds 128 rows of A, 64 rows of B and 128 rows of each scale tensor, as in {doc}`Sizes and buffers <sizes>`. The MMA consumer then waits for that SMEM stage and iterates the smaller instruction-level K steps inside the already-loaded `bK`: once the pair's inputs are ready, the leader issues four multiplies of width 64 into the same accumulator.

:::{admonition} Question
:class: question

How are the A/B/SFA/SFB pipeline and the epilogue C-store pipeline analogous?
:::

They are both **subtile pipelines**. Each pipeline takes a larger CTA-level operation, partitions it, and stages successive pieces so that production of one piece can overlap consumption of another. In the mainloop, the partitioning is along K. Each SMEM stage holds one current K-slice, such as A : `bM × bK` and B : `bN × bK` across the pair, together with the corresponding SFA/SFB data. TMA produces successive `bK` stages with GMEM → SMEM, while MMA consumes previously filled stages. In the epilogue, the partitioning is across the output MN plane. One completed `bM × bN` accumulator tile is divided into smaller `epi_tile` subtiles. Each `epi_tile` moves through TMEM → RMEM → R2S → sC, while TMA can simultaneously drain a previous sC stage with SMEM → GMEM. So the parallel is: **A/B pipeline = staged `bK` input subtiles; C-store pipeline = staged `epi_tile` output subtiles.** The analogy is about subdivision and overlap: K is partitioned in the mainloop, and MN in the epilogue. The protocols are different. AB has separate producer and consumer states with full and empty barriers. C has one visible software cursor, and TMA reads each stage asynchronously, as the section on why the C-store pipeline doesn't need two cursors explains.

:::{admonition} Question
:class: question

How are the scheduler and the ACC pipeline analogous?
:::

Both operate at the granularity of a **complete `bM × bN` output work tile**, rather than at the subtile level. The scheduler advances the persistent CTA through successive `bM × bN` work tiles. For each scheduled work tile, MMA must accumulate all of its successive `bK` contributions before that output tile is complete. The ACC pipeline likewise stages complete output tiles. One ACC region does not represent a `bK` slice or an `epi_tile`; it represents the complete accumulated `bM × bN` result. Only after all K-slices have contributed is that ACC stage complete and committed for the epilogue. With two independent accumulator regions, the progression can therefore look like tile A → ACC0, then tile B → ACC1, while the epilogue drains A. When the producer wraps back to ACC0, it must wait until A has been completely consumed from that TMEM region before ACC0 can hold tile C.

## How the pipelines nest

### 1. The nesting structure for one output tile

Set the warps aside for a moment and follow one output tile. What changes from one iteration to the next, and what stays fixed?

Take the example from {doc}`Sizes and buffers <sizes>`. The pair of CTAs computes a 256 × 128 tile. Each CTA holds a 128 × 128 half in TMEM. We start with two independent ACC stages. The case with 256 columns is covered under [Releasing the accumulator early](#releasing-the-accumulator-early).

**Producing the tile.** One ACC producer epoch encloses all the AB consumer epochs for that tile. Here an epoch runs from acquiring a stage to committing it. The pseudocode leaves out the pipeline cursors, which we will put back in step 3.

```py
def produce_ACC(tile):
    ACC.producer_acquire()
    for k_step in tile.k_steps:
        AB.consumer_wait()
        copy_scales_to_TMEM(k_step)
        accumulate_into_ACC(k_step)
        AB.consumer_release()
    ACC.producer_commit()
```

The destination stays fixed. At each of the four K steps, a different AB stage supplies a slice of width 256 along K. All four steps contribute to the same accumulator. That is why `ACC.producer_acquire()` comes before the K loop and `ACC.producer_commit()` comes after it.

Only **consumption** of AB is enclosed here. The loads that fill AB can run ahead whenever an input stage is free.

**Draining the tile.** One ACC consumer epoch, from waiting for a full stage to releasing it, encloses the C-store producer work for all the epilogue subtiles.

```py
def consume_ACC(tile):
    ACC.consumer_wait()
    for subtile in tile.epilogue_subtiles:
        regs = load_from_ACC(subtile)
        stage_in_sC(convert(regs))
        issue_TMA_store(subtile)
        C.producer_commit()
        C.producer_acquire()    # next C stage
    ACC.consumer_release()
```

Now the source stays fixed. Each CTA reads its half of the accumulator in four 128 × 32 pieces. Each piece goes through registers and shared memory before its TMA store is issued. The store can continue reading `sC` after the accumulator has been released.

Both loops happen to run four times. The first splits the reduction along K. The second splits the result along N. **Every output piece contains contributions from all four K steps.**

### 2. How the work is divided among warps

Where does the AB producer run? It has a loop of its own. The other two branches run the operations we just defined. All three branches run concurrently and follow the same sequence of output tiles within a CTA. Each has its own scheduler cursor, as in {doc}`Scheduler <scheduler>`.

```py
# Warp 5 in each CTA
while load_tile.is_valid_tile:
    for k_step in load_tile.k_steps:
        AB.producer_acquire()
        issue_TMA_loads(load_tile, k_step)  # A, B, SFA, SFB
    load_tile = load_scheduler.next()

# Warp 4 in each CTA (the leader issues the work)
while mma_tile.is_valid_tile:
    produce_ACC(mma_tile)  # only the leader issues; the other warp 4 advances its cursors
    mma_tile = mma_scheduler.next()

# Warps 0–3 in each CTA
while epilogue_tile.is_valid_tile:
    consume_ACC(epilogue_tile)
    epilogue_tile = epilogue_scheduler.next()
```

In a pair, both MMA warps run this loop and advance their pipeline states in step, but only the leader's warp 4 issues anything inside `produce_ACC`. The other CTA's warp 4 issues no MMA. All four epilogue warps in each CTA help fill `sC`, and warp 0 issues that CTA's stores.

The three cursors can be on different tiles. For example, warp 5 can issue loads for all four K slices of tile 0 into AB stages 0–3, then start tile 1 in stages 4–6 while warp 4 is still computing tile 0. To issue the last K slice of tile 1, warp 5 needs stage 0 back. Only the release of that stage by the MMA consumer allows it to proceed.

(the-full-nesting-structure-warp-by-warp)=
### 3. The implementation, warp by warp

We can now put back the pipeline states, barriers and TMEM operations. The excerpts follow the three branches of [the CUTLASS kernel](https://github.com/NVIDIA/cutlass/blob/3476ddb7bd6ca4161a0169103ceaa20ce0eb891f/examples/python/CuTeDSL/blackwell/dense_blockscaled_gemm_persistent.py#L985-L1532). Comments stand in for the tensor operations traced in {doc}`Tensor trace <tensor_trace>`.

Before the branches split, each CTA initialises its AB and ACC barriers and calls `pipeline_init_arrive()`. The CTAs prepare their tensor views, then call `pipeline_init_wait()` before using the pipelines. It waits until every CTA in the cluster has arrived.

#### TMA load warp

```py
ab_producer_state = pipeline.make_pipeline_state(
    pipeline.PipelineUserType.Producer, self.num_ab_stage
)

while work_tile.is_valid_tile:
    # select this tile of A, B, SFA, SFB

    # try the first stage, no waiting
    ab_producer_state.reset_count()
    peek_ab_empty_status = cutlass.Boolean(1)
    if ab_producer_state.count < k_tile_cnt:
        peek_ab_empty_status = ab_pipeline.producer_try_acquire(
            ab_producer_state
        )

    for k_tile in cutlass.range(0, k_tile_cnt, 1, unroll=1):
        # AB: wait until the stage is empty
        ab_pipeline.producer_acquire(
            ab_producer_state, peek_ab_empty_status
        )

        # TMA: A, B, SFA, SFB → SMEM
        # four copies, all on one barrier
        cute.copy(
            ...,
            tma_bar_ptr=ab_pipeline.producer_get_barrier(ab_producer_state),
        )

        # try the next stage, no waiting
        ab_producer_state.advance()
        peek_ab_empty_status = cutlass.Boolean(1)
        if ab_producer_state.count < k_tile_cnt:
            peek_ab_empty_status = ab_pipeline.producer_try_acquire(
                ab_producer_state
            )

    tile_sched.advance_to_next_work()
    work_tile = tile_sched.get_current_work()

# AB: wait for the last used stage to be released
ab_pipeline.producer_tail(ab_producer_state)
```

The TMA load warp works on one pipeline only: it fills AB. At the start of a tile it sets its K count back to 0, while the stage index carries on from the tile before. It then looks at the first stage with `producer_try_acquire()`, which checks whether the stage is empty without waiting for it. The answer is passed to `producer_acquire()`. If the stage was empty, the warp goes straight on. If not, this is the line where it stops until the MMA warp has released that stage.

Each K step issues four loads, one each for A, B, SFA and SFB. In the two-CTA case the leader's `producer_acquire()` arms the full barrier for the pair. Each CTA has 28,672 bytes of input storage per stage, so the transaction count for the pair is 2 × 28,672 = 57,344 bytes. That counts every byte that lands. SFB lands twice, once in each CTA, so only 55,296 of those bytes are different. The transfers update the barrier as data arrives. The stage becomes full when the last byte arrives, so the warp never has to commit it. The producer can advance its own cursor as soon as it has issued the loads. The consumer still has to wait for the data. Several stages can then be in different conditions at once: one being consumed, another already loaded, another still receiving data.

At the start of tile 1, `count` is back at 0 and `index` is 4. After stages 4, 5 and 6, the index wraps to 0 and the phase flips. This distinguishes the new use of stage 0 from the previous one. When the tiles run out, `producer_tail()` waits for the last used input stage to be released.

#### MMA warp

```py
# wait until TMEM has been allocated
tmem.wait_for_alloc()

ab_consumer_state = pipeline.make_pipeline_state(
    pipeline.PipelineUserType.Consumer, self.num_ab_stage
)
acc_producer_state = pipeline.make_pipeline_state(
    pipeline.PipelineUserType.Producer, self.num_acc_stage
)

while work_tile.is_valid_tile:
    # select this tile's ACC stage

    # try the first AB stage, no waiting
    ab_consumer_state.reset_count()
    peek_ab_full_status = cutlass.Boolean(1)
    if ab_consumer_state.count < k_tile_cnt and is_leader_cta:
        peek_ab_full_status = ab_pipeline.consumer_try_wait(
            ab_consumer_state
        )

    # ACC: wait until the stage is empty
    if is_leader_cta:
        acc_pipeline.producer_acquire(acc_producer_state)

    for k_tile in range(k_tile_cnt):
        if is_leader_cta:
            # AB: wait until the stage is full
            ab_pipeline.consumer_wait(
                ab_consumer_state, peek_ab_full_status
            )

            # tcgen05.cp: SFA, SFB → TMEM
            # tcgen05.mma, four times → ACC

            # AB: release the stage
            ab_pipeline.consumer_release(ab_consumer_state)

        # try the next AB stage, no waiting
        ab_consumer_state.advance()
        peek_ab_full_status = cutlass.Boolean(1)
        if ab_consumer_state.count < k_tile_cnt:
            if is_leader_cta:
                peek_ab_full_status = ab_pipeline.consumer_try_wait(
                    ab_consumer_state
                )

    # ACC: commit the stage as full
    if is_leader_cta:
        acc_pipeline.producer_commit(acc_producer_state)
    acc_producer_state.advance()

    tile_sched.advance_to_next_work()
    work_tile = tile_sched.get_current_work()

# ACC: wait for the last stage to empty
acc_pipeline.producer_tail(acc_producer_state)
```

The MMA warp first checks the AB stage with `consumer_try_wait()`. That check returns a status. It can happen before the warp acquires ACC because it leaves the input in place. The blocking `consumer_wait()` and the release of AB are both inside the K loop, after `acc_pipeline.producer_acquire()`. If no accumulator is free, the MMA warp cannot consume even the first input stage of this tile.

For each K step the leader copies SFA and SFB into the same 32 TMEM columns and issues four multiplies of width 64. The scale factors have no separate pipeline. The same warp issues `tcgen05.cp` and then `tcgen05.mma` for the same CTA group and matching scale addresses. The [PTX ISA](https://docs.nvidia.com/cuda/parallel-thread-execution/) describes the ordering of these accesses under *Pipelined tcgen05 Instructions*. That is why there is no separate barrier between the copy and the multiplies. The first multiply of the tile overwrites the accumulator because `ACCUMULATE` starts as `False`. The other 15 add to it.

Both CTAs advance their local pipeline states, which keeps the two in step. Only the leader issues the AB release after each K step and the ACC commit after the whole reduction. These calls arrange for the Tensor Core to signal the respective barriers when the preceding work completes. The warp can move on before the signals arrive. So the leader can commit the ACC stage and advance its own cursor while the final multiplies are still in flight. The epilogue may already have selected that stage's addresses, but it can issue its first TMEM load only after its wait for this generation succeeds.

Tile 0 fills accumulator 0 from AB stages 0 to 3. Tile 1 fills accumulator 1 from stages 4, 5, 6 and 0. Tile 2 needs accumulator 0 again, so the warp waits until the epilogue has released it. While it waits, no AB stage is released, and the TMA load warp soon runs out of empty stages as well.

#### Epilogue warps

```py
# allocate TMEM, which wakes the MMA warp
tmem.allocate(self.num_tmem_alloc_cols)
tmem.wait_for_alloc()

acc_consumer_state = pipeline.make_pipeline_state(
    pipeline.PipelineUserType.Consumer, self.num_acc_stage
)
c_pipeline = pipeline.PipelineTmaStore.create(
    num_stages=self.num_c_stage,
    producer_group=c_producer_group,
)

while work_tile.is_valid_tile:
    # select this tile's ACC stage and C tile

    # ACC: wait until the stage is full
    acc_pipeline.consumer_wait(acc_consumer_state)

    # join EPI_M and EPI_N into one mode, so mode 3 counts every subtile
    tTR_tAcc = cute.group_modes(tTR_tAcc, 3, cute.rank(tTR_tAcc))
    bSG_gC = cute.group_modes(bSG_gC, 1, cute.rank(bSG_gC))
    subtile_cnt = cute.size(tTR_tAcc.shape, mode=[3])
    num_prev_subtiles = tile_sched.num_tiles_executed * subtile_cnt
    for subtile_idx in cutlass.range(subtile_cnt):
        # tcgen05.ld: ACC → registers

        # only for a 256-wide tile:
        # release ACC early
        if cutlass.const_expr(self.overlapping_accum):
            if subtile_idx == self.iter_acc_early_release_in_epilogue:
                cute.arch.fence_view_async_tmem_load()
                acc_pipeline.consumer_release(acc_consumer_state)
                acc_consumer_state.advance()

        # convert to C's type
        c_buffer = (num_prev_subtiles + subtile_idx) % self.num_c_stage
        # registers → sC[c_buffer]

        # make the writes visible to TMA,
        # then wait for all four warps
        cute.arch.fence_proxy(
            "async.shared",
            space="cta",
        )
        self.epilog_sync_barrier.arrive_and_wait()

        if warp_idx == self.epilog_warp_id[0]:
            # TMA: sC[c_buffer] → GMEM

            # C: commit the store, then wait
            # until the next stage is empty
            c_pipeline.producer_commit()
            c_pipeline.producer_acquire()
        self.epilog_sync_barrier.arrive_and_wait()

    # ACC: release the stage
    if cutlass.const_expr(not self.overlapping_accum):
        acc_pipeline.consumer_release(acc_consumer_state)
        acc_consumer_state.advance()

    tile_sched.advance_to_next_work()
    work_tile = tile_sched.get_current_work()

# give TMEM back
tmem.relinquish_alloc_permit()
self.epilog_sync_barrier.arrive_and_wait()
tmem.free(acc_tmem_ptr)

# C: wait for TMA to finish reading sC
c_pipeline.producer_tail()
```

The four epilogue warps wait on the same ACC stage. In the ordinary two-stage case they release it after the subtile loop. Look at what happens between the two calls to `epilog_sync_barrier.arrive_and_wait()` inside that loop.

For each piece, every warp reads its own part of the accumulator into registers, converts it and writes it to the same output stage. The fence makes those writes visible to TMA, and the first barrier makes sure all four warps have finished writing. Warp 0 then issues the store alone. `producer_commit()` records that store, and `producer_acquire()` waits until the next output stage is empty. The other three warps have no part in that wait, so the second barrier holds them until warp 0 comes back. One slow store is enough to stop the whole group.

Three events on C are easy to run together. `producer_commit()` commits the current store as a group, and that store can still be reading shared memory. With three C stages, `producer_acquire()` lets the two most recent groups stay outstanding, so after the third commit the first group must have finished reading C0 before it is reused. `producer_tail()` lets none stay outstanding, but it shows only that TMA has finished reading `sC`, not when the output became visible in global memory.

`c_buffer` keeps counting from tile to tile. The four pieces of tile 0 use C stages 0, 1, 2 and 0. After issuing the third store, warp 0 waits until TMA has finished reading stage 0 before the group writes the fourth piece there. After issuing the fourth store and acquiring the next stage, the group can release accumulator 0. The leader can reuse it for tile 2 once both CTAs have released their halves. Tile 1 starts at C stage 1.

For a 256-wide tile, the release moves inside the loop. The fence waits for the reads from the overlapping region to complete. Later subtiles can still use the rest of the old accumulator.

Warp 0 also handles TMEM allocation. At the end of the kernel, the epilogue frees TMEM before `c_pipeline.producer_tail()` waits for the remaining stores to finish reading `sC`. Those stores take their input from shared memory, so they no longer need the accumulator.

Two kinds of meeting join threads, not stages. The MMA warp and the four epilogue warps, 160 threads, meet once at the start, so that all of them see the tensor memory address. The 128 epilogue threads meet twice for each output piece.

#### All three together

Here tiles 0, 1, 2 and 3 count successive tiles in one pair's assigned sequence. The numbers in the table are physical stage indices. Bold marks reuse, where the producer may have to wait.

| Tile | AB stages, K steps 0 to 3 | ACC stage | C stages, pieces 0 to 3 |
|---|---|---|---|
| 0 | 0, 1, 2, 3 | 0 | 0, 1, 2, **0** |
| 1 | 4, 5, 6, **0** | 1 | **1**, **2**, **0**, **1** |
| 2 | **1**, **2**, **3**, **4** | **0** | **2**, **0**, **1**, **2** |
| 3 | **5**, **6**, **0**, **1** | **1** | **0**, **1**, **2**, **0** |

Read across a row and you follow one tile from the TMA load warp, through the MMA warp, to the epilogue. Read down a column and you see one pipeline going round its own stages. Every bold number is a place where whatever empties that pipeline can hold up the warp that fills it.

## C-store pipeline doesn’t need two cursors

The C-store pipeline is best understood as a **single software producer walking a staged SMEM ring, while the asynchronous TMA engine drains previously produced stages**. There is no second software consumer cursor because no consumer warp independently walks the C-stage ring.

For each epilogue subtile, the epilogue warps select the physical C stage explicitly with `c_buffer = (num_prev_subtiles + subtile_idx) % self.num_c_stage` and populate that stage through `RMEM → sC[c_buffer]`. After the required synchronization, `epilog_warp_id[0]` launches the asynchronous store `TMA: sC[c_buffer] → GMEM`. The store pipeline is then advanced with `c_pipeline.producer_commit()` and `c_pipeline.producer_acquire()` before that physical stage can eventually be reused.

From the software control-flow perspective, there is therefore only one **visible software cursor** over the C-stage ring: the epilogue's `c_buffer` selection, which progresses, with the three stages of the running example, as `C0 → C1 → C2 → C0 → ...`.

That does **not**, however, mean that one cursor performs both the write and the read. Once `C0` has been handed to TMA, the TMA engine may continue asynchronously reading `C0` while the epilogue warps have already advanced to `C1` and are filling it. The epilogue cursor determines which stage is being **produced into and eventually reused**; the corresponding consumption of that stage is performed asynchronously by the TMA hardware after the store has been launched.

`PipelineTmaStore` provides the reuse-safety mechanism: it prevents the software producer from wrapping around and overwriting a stage while a previous asynchronous TMA store may still be consuming that stage.

This makes the C-store pipeline structurally different from the AB mainloop pipeline. In the AB pipeline, two distinct software roles visibly advance through the stage ring: the TMA producer warp produces stages, while the MMA consumer warp independently consumes stages. Their producer and consumer cursors therefore exist explicitly in software.

## Backpressure

Backpressure can be traced from the downstream C-store pipeline back through the ACC and AB pipelines. The coupling occurs because the two intermediate warp roles each participate in two adjacent pipelines:

**epilogue warps = ACC consumer + C-store producer**

**MMA warp = AB consumer + ACC producer**

If the next required C-store stage is not yet reusable, the epilogue can block at `c_pipeline.producer_acquire()` while it is **still inside the current ACC consumer epoch**. For example, an earlier asynchronous TMA store may still be reading the physical `sC` buffer that the epilogue now wants to reuse. Until that C-store stage becomes available, the epilogue cannot complete the remaining producer work for the current accumulator tile and therefore cannot reach `acc_pipeline.consumer_release(acc_consumer_state)`.

If the epilogue retains ACC stages for long enough, the finite ACC ring eventually has no free producer stage. The leader's MMA warp then blocks at `acc_pipeline.producer_acquire(acc_producer_state)`. Because the ACC stage must be acquired **before** the MMA warp begins the enclosed AB-consumer work for that output tile, the MMA warp cannot proceed to consume those AB stages and therefore cannot release them with `ab_pipeline.consumer_release(...)`.

The TMA load warp is not directly synchronized against ACC availability. It is only the **producer of the AB pipeline**, so it may continue running ahead and loading A/B/SFA/SFB data while free AB stages remain. However, once the blocked MMA warp stops consuming and releasing AB stages, the finite AB ring progressively fills. Eventually the TMA warp reaches an AB stage that is still owned by the consumer and blocks at `ab_pipeline.producer_acquire(ab_producer_state)`.

The full propagation is therefore:

1. C-store stage unavailable
1. epilogue blocks at `c_pipeline.producer_acquire()` while still inside the ACC consumer epoch
1. `acc_pipeline.consumer_release()` is delayed
1. ACC stages remain occupied
1. MMA blocks at `acc_pipeline.producer_acquire()`
1. the enclosed AB-consumer loop cannot begin/progress
1. AB stages stop being released
1. the AB ring fills
1. TMA load warp blocks at `ab_pipeline.producer_acquire()`

Say TMA never finishes reading C stage 0 after tile 0's first store. Warp 0 waits after its third commit, and the other epilogue warps wait at the second barrier. The fourth piece can't use stage 0, so accumulator 0 stays taken.

The MMA warp can still fill accumulator 1 with tile 1. For tile 2 it needs accumulator 0 again, and stops.

The loader keeps going. It fills stages 1 to 4 with tile 2, then stages 5, 6 and 0 with the first three K steps of tile 3. The fourth K step of tile 3 needs stage 1, and there it stops too.

This is one possible sequence. Which part stalls first depends on how long each one takes.

The important point is that the pipelines do not need an explicit synchronization primitive spanning all three levels. **Backpressure crosses each pipeline boundary through the warp that is simultaneously a consumer of one buffered resource and a producer of the next.** The epilogue transmits pressure from C-store to ACC; the MMA warp transmits pressure from ACC to AB. The standalone TMA load warp is therefore simply the upstream endpoint of this chain, not a missing software consumer of the C-store pipeline.

## Backpressure between CTAs

Everything above follows the pipeline states of one CTA, though the running example is a pair: the leader issues the multiply for both CTAs, and a slow epilogue in either can delay reuse of the pair's accumulator. Two of the pipelines also reach across CTAs, so a slow CTA can hold up the others.

**Loading.** Within a pair, the two CTAs hold complementary parts of A and B. Each loads its own 128 rows of A and 64 rows of B, and in NVIDIA's suggested 2 × 1 cluster A, B and SFA are not multicast. SFB is the exception. Each CTA needs the full SFB tile, so the pair shares the loads through a separate multicast layout. Neither CTA loads all of it. Each loads half and multicasts that half to both. For a 128-wide tile the halves are split along K: each CTA loads 8 of the 16 scales of every row, which cover 128 values of K. For a 256-wide tile they are split along N: each loads all 16 scales for 128 of the 256 rows of B. In a larger cluster, several pairs can need the same input. Pairs working on the same rows of C need the same A tile, and pairs working on the same columns need the same B tile. Each one loads part of the shared tile and multicasts it to the rest, so a stage gets written by its neighbours as well. Before loading, the TMA warp has to wait until every MMA group that uses that input has freed that stage:

```py
num_tma_producer = self.num_mcast_ctas_a + self.num_mcast_ctas_b - 1
```

The `- 1` is there because its own release would be counted twice. NVIDIA's suggested cluster is a single pair, so the count is 1. In a 2 × 2 cluster, two pairs share A and the count is 2: each pair also waits for the other. In a 4 × 2 cluster, A and B are each shared by two pairs and the count is 3. Despite its name, `num_tma_producer` sets the size of the AB pipeline's consumer group: it counts the releases a stage needs before it can be reused.

The kernel file doesn't show how SFB's halves are split, but the compiled kernel does. For a 128-wide tile, the SFB load adds this CTA's own offset to its K position. For a 256-wide tile, its K position is the same as SFA's and only its N position differs. `cluster_shape_to_tma_atom_SFB` doesn't set the split. It picks the kind of load: whether it is multicast, and whether it is made for one CTA or for a pair. The split comes from SFB's own layout and from the TMA partition.

:::{admonition} Mix-up
:class: mixup

**First version:** The split "is set by `cluster_shape_to_tma_atom_SFB`". Then: "It only chooses whether the load is multicast."

**Corrected:** Both were wrong. It returns one of three copy operations, and none of them says which rows or which K a CTA loads.

**The trap:** The name sounds like the place where SFB's loads are planned. To find what a helper decides, read what it returns.
:::

**Multiplying.** In a pair, each CTA's epilogue empties its own half of the output tile. Only the leader issues the multiply, and it needs both halves free:

```py
num_acc_consumer_threads = self.threads_per_warp * len(self.epilog_warp_id) * (
    2 if use_2cta_instrs else 1
)
```

That is 256 threads instead of 128, so the leader waits for whichever epilogue is slower.

Put together, one slow store in one CTA can stop loading in every CTA that shares a tile with it:

slow store → that CTA's epilogue waits → the pair's next multiply waits → its input stages stay full → loading stops for every CTA sharing A or B

The multiply waits only when the accumulator position it needs is still taken. The other, independent position may still be usable.

## Releasing the accumulator early

:::{admonition} Question
:class: question

What is the theoretical earliest point at which a normal ACC stage can be released, and why would releasing it there provide only a small overlap opportunity?
:::

An ACC stage is theoretically reusable as soon as the **last `tcgen05.ld` that can read from that stage has completed**. Merely issuing that final TMEM→RMEM load is not sufficient, because `tcgen05.ld` is asynchronous. Before MMA is allowed to overwrite the ACC storage, every outstanding `tcgen05.ld` that accesses that storage must have completed. Thus the dependency rule is: last required `tcgen05.ld` issued → wait for required TMEM loads to complete → ACC storage is no longer needed → `consumer_release`.

Once that final `tcgen05.ld` has completed, the accumulator values needed by the epilogue are already in RMEM. The ACC stage therefore no longer needs to remain occupied while that final subtile continues through conversion, RMEM→C-SMEM copying, epilogue synchronization, TMA-store launch, and the subsequent asynchronous C store to GMEM. The corresponding C TMA store certainly does not need to complete before the ACC stage can be reused.

In the ordinary non-overlapping path, ACC cannot be released while earlier epilogue subtiles are still waiting to perform their `tcgen05.ld`, because those subtiles still need the ACC storage. So the potential overlap is only that tail of the final subtile. It does **not** eliminate an entire epilogue traversal or several earlier subtiles. The normal code instead finishes that last subtile, including its TMA launch and C-pipeline bookkeeping, exits the subtile loop, and only then calls `acc_pipeline.consumer_release(...)`. The TMA itself may still be in flight afterward.

The two independent ACC stages are therefore not the reason that only the final-subtile tail can be saved; that follows from the `tcgen05.ld` dependency itself. Two stages simply make that small extra overlap less valuable, because the MMA producer can already work on the other ACC stage while the epilogue drains the first one.

:::{admonition} Question
:class: question

Why does this CUTLASS kernel actually use an early ACC release when `num_acc_stage` == 1, and how is that different from the theoretical optimization in the normal two-stage case?
:::

The `num_acc_stage` == 1 case has a specific TMEM design reason for early release. `num_acc_stage` becomes one for the `cta_tile_n` == 256 configuration, and CUTLASS then sets `overlapping_accum` = True. Rather than using one accumulator position and serializing MMA behind the entire epilogue, it constructs **two effective accumulator positions that partially overlap in TMEM**. The allocated accumulator space is 2 × `cta_tile_n` - `num_sf_tmem_cols`, not enough for two fully disjoint accumulator tiles. The source comments that this is an “overlap and double buffer accumulator” scheme, and that only this configuration needs early accumulator release in the epilogue.

Because the two effective accumulator positions share part of their physical TMEM storage, the next MMA cannot begin writing its accumulator until the epilogue has finished reading the portion of the previous accumulator that would be overwritten. However, the epilogue does **not** need to drain the entire previous accumulator first. It only needs to make the shared region safe.

CUTLASS therefore drains the shared region first. The deciding event is the completion of the last outstanding read of the addresses about to be overwritten, and the subtile with the largest index need not be the last one read. There is only one accumulator stage, so its index is always 0; the stage's phase, which flips every tile, switches between the two positions, and for one of them `real_subtile_idx` reverses the subtile order. Reversing changes which subtile is processed, not the order the output stages are used in. The kernel computes an early-release iteration from the size of the TMEM overlap. At that iteration it issues the relevant `tcgen05.ld`, calls `cute.arch.fence_view_async_tmem_load()` to ensure the required TMEM reads have actually **completed**, and only then calls `acc_pipeline.consumer_release(...)` and advances the ACC consumer state. The rest of that subtile, and the further non-conflicting subtiles, go through conversion, C-SMEM production and TMA storage after the ACC pipeline has been released. The worked example below follows this for a 256 × 256 tile.

CUTLASS could conservatively wait until the entire old accumulator had been drained and still avoid overwriting live data, but then the MMA producer would remain blocked for the whole epilogue and the intended overlapping/double-buffer behaviour would largely be lost.

So `consumer_release()` means slightly different things in the two situations. For a normal disjoint ACC stage, at the earliest it means “all TMEM reads from this ACC stage are complete.” For the overlapping one-stage design, it means “all TMEM reads from the part that the next accumulator can overwrite are complete; the remaining non-overlapping part is still safe for the epilogue to consume.”

### A worked example: the 256-wide tile

Take a 256 × 256 tile. Each CTA holds a 128 × 256 half of it, so one accumulator takes 256 columns, and the epilogue reads it in 8 pieces of 32 columns.

**Where the columns go.** At this width SFA takes 16 columns and SFB takes 32, which makes 48. That leaves 512 − 48 = 464 columns for the accumulators, and two separate ones would need 512. So the second position starts 48 columns before the first one ends, at 256 − 48 = 208:

| Columns | Holds |
|---|---|
| 0–255 | accumulator position 0 |
| 208–463 | accumulator position 1 |
| **208–255** | **both: the 48 shared columns** |
| 464–479 | SFA |
| 480–511 | SFB |

**Which pieces are read first.** Tile 0 goes into position 0, tile 1 into position 1, tile 2 into position 0 again. The epilogue reads each position starting from its shared end:

| | Position 0 | Position 1 |
|---|---|---|
| Order of `real_subtile_idx` | 7, 6, 5, 4, 3, 2, 1, 0 | 0, 1, 2, 3, 4, 5, 6, 7 |
| Columns of the first piece | 224–255 | 208–239 |
| Columns of the second piece | 192–223 | 240–271 |
| The two together | 192–255 | 208–271 |

The shared region is 48 columns wide and a piece is 32, so one piece is not enough. After the second, all of 208–255 has been read, whichever position it was. That is what the kernel works out for the release:

```py
self.iter_acc_early_release_in_epilogue = (
    self.num_sf_tmem_cols // self.epi_tile_n
)
# 48 // 32 = 1: the second piece, counting from 0
```

**Following tile 0.** The epilogue loads piece 7, then issues the load of piece 6. The fence waits until that load has completed, and only then is the accumulator released. Piece 6 has not been converted yet, and six more pieces have not been read at all. Once all the epilogue warps of the pair have released it, the leader can start tile 1 in columns 208–463. The six pieces left are in columns 0–191, which tile 1 never touches.

Those six are also safe from tile 2, the next tile to write to position 0. Tile 2 has to wait until the epilogue releases tile 1, and the epilogue only gets to tile 1 after it has finished with tile 0.

**Two counters.** The piece and the output stage are counted separately. This tile has 4 output stages, and for tile 0 they line up like this:

| `subtile_idx` | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
|---|---|---|---|---|---|---|---|---|
| `real_subtile_idx` | 7 | 6 | 5 | 4 | 3 | 2 | 1 | 0 |
| C stage | 0 | 1 | 2 | 3 | 0 | 1 | 2 | 3 |

So piece 7 is the first to go out, through C stage 0. `real_subtile_idx` decides which columns are read and where the piece lands in C. `subtile_idx` decides which output stage it passes through. Tile 1 uses the C stages in the same order, with its pieces in ascending order.

**What this does to backpressure.** A slow store after the release no longer holds up tile 1's multiply, because the accumulator has already been given back. It can still hold up tile 2: the epilogue has to finish tile 0 before it can read and release tile 1. So the MMA warp gets nearly the freedom of two separate accumulators. The difference is that tile 1 cannot start until the first two pieces of tile 0 have been read.
