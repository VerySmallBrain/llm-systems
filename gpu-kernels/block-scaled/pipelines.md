# Pipelines

## Basic knowledge

- TMA pipelines can use **byte-counted transaction completion**: the pipeline stage is associated with an mbarrier and an expected `tx_count`, and the TMA engine updates that barrier as the requested bytes arrive in SMEM. The consumer can therefore wait until the expected transfer is complete.
- UMMA pipelines do **not** generally use a byte-counted transaction count. After the MMA work producing an accumulator stage has been issued, the producer explicitly commits/arrives that ACC stage through the UMMA pipeline, e.g. with `producer_commit()`. The epilogue waits on that pipeline stage before consuming the accumulator and later calls `consumer_release()` when it has finished with it.

## The three pipelines

| Pipeline / buffered resource | Producer-side protocol | Consumer-side protocol |
|---|---|---|
| AB pipeline — staged A/B/SFA/SFB buffers in SMEM | TMA warp: `producer_acquire()` → TMA GMEM→SMEM load; the arriving bytes mark the stage full | MMA warp, per `bK` stage: `consumer_wait()` → `tcgen05.mma` consumes that SMEM stage → `consumer_release()` |
| ACC pipeline — staged accumulators in TMEM | MMA warp, per output tile: `acc_pipeline.producer_acquire(acc_producer_state)` → execute `tcgen05.mma` over all `bK` slices into that ACC stage → `acc_pipeline.producer_commit(acc_producer_state)` → advance | Epilogue: `acc_pipeline.consumer_wait(acc_consumer_state)` → `tcgen05.ld` reads epilogue subtiles from that TMEM accumulator → `acc_pipeline.consumer_release(acc_consumer_state)` → advance |
| C-store pipeline — staged output subtiles in SMEM | Epilogue: R2S fills stage → issue TMA SMEM→GMEM store → `producer_commit()` → `producer_acquire()`, which waits until the next stage is free | No software consumer warp. The asynchronous TMA store engine drains the stage; PipelineTmaStore tracks when that stage is safe for the software producer to reuse. |

## Sensible misconceptions

A common source of confusion is thinking of the ACC pipeline as operating over all output tiles produced by all CTAs in the kernel. Each CTA has its own local accumulator pipeline state and its own TMEM accumulator stages, or participates in the corresponding shared 2CTA UMMA arrangement. The two-stage ACC pipeline therefore allows MMA production of the next output tile to overlap with epilogue consumption of the previous one while reusing a bounded amount of TMEM.

:::{admonition} Question
:class: question

In the A/B/SFA/SFB mainloop pipeline, does TMA load a large K region into SMEM and then let the MMA select the current `bK`, or does TMA already copy only the current CTA `bK` tile?
:::

TMA already copies only the current CTA K-slice. For each RestK position, the producer selects the corresponding `bK` tile in GMEM and issues TMA to move A : `bM × bK` and B : `bN × bK` into the current SMEM pipeline stage, together with the matching SFA/SFB data. The MMA consumer then waits for that SMEM stage and iterates the smaller instruction-level K steps inside the already-loaded `bK`.

:::{admonition} Question
:class: question

How are the A/B/SFA/SFB pipeline and the epilogue C-store pipeline analogous?
:::

They are both **subtile pipelines**. Each pipeline takes a larger CTA-level operation, partitions it, and stages successive pieces so that production of one piece can overlap consumption of another. In the mainloop, the partitioning is along K. Each SMEM stage holds one current K-slice, such as A : `bM × bK` and B : `bN × bK`, together with the corresponding SFA/SFB data. TMA produces successive `bK` stages with GMEM → SMEM, while MMA consumes previously filled stages. In the epilogue, the partitioning is across the output MN plane. One completed `bM × bN` accumulator tile is divided into smaller `epi_tile` subtiles. Each `epi_tile` moves through TMEM → RMEM → R2S → sC, while TMA can simultaneously drain a previous sC stage with SMEM → GMEM. So the parallel is: **A/B pipeline = staged `bK` input subtiles; C-store pipeline = staged `epi_tile` output subtiles.** The difference is only which dimensions are being partitioned: K in the mainloop versus MN in the epilogue.

:::{admonition} Question
:class: question

How are the scheduler and the ACC pipeline analogous?
:::

Both operate at the granularity of a **complete `bM × bN` output work tile**, rather than at the subtile level. The scheduler advances the persistent CTA through successive `bM × bN` work tiles. For each scheduled work tile, MMA must accumulate all of its successive `bK` contributions before that output tile is complete. The ACC pipeline likewise stages complete output tiles. One ACC region does not represent a `bK` slice or an `epi_tile`; it represents the complete accumulated `bM × bN` result. Only after all K-slices have contributed is that ACC stage complete and committed for the epilogue. With two accumulator regions, the progression can therefore look like tile A → ACC0, then tile B → ACC1, while the epilogue drains A. When the producer wraps back to ACC0, it must wait until A has been completely consumed from that TMEM region before ACC0 can hold tile C.

## How the pipelines nest

**One ACC producer epoch encloses all AB consumer epochs required to compute one output tile.**

```py
acc_pipeline.producer_acquire(acc_producer_state)

    for each bK stage:
        ab_pipeline.consumer_wait(...)
        tcgen05.mma(...)          # accumulates into same ACC stage
        ab_pipeline.consumer_release(...)

acc_pipeline.producer_commit(acc_producer_state)
acc_producer_state.advance()
```

The reason is that the ACC stage represents the **destination accumulator for the whole `bK` reduction**. It must remain owned by the MMA warp while all the successive AB stages are consumed and accumulated into it.

The important distinction is: **ACC producer wraps around AB consumers, not the AB producer**. The TMA producer warp is independent and can run ahead as far as free AB stages permit.

**One ACC consumer epoch encloses all C-store producer epochs required to drain that ACC tile through the epilogue.**

```py
acc_pipeline.consumer_wait(acc_consumer_state)

    for each epilogue subtile:

        tcgen05.ld(...)

        R2S(...)
        issue TMA store(...)
        c_pipeline.producer_commit(...)
        # wait until the next stage is free
        c_pipeline.producer_acquire(...)

acc_pipeline.consumer_release(acc_consumer_state)
```

In this implementation, one ACC consumer epoch extends far downstream: it encloses not only the `tcgen05.ld` extraction of the accumulator from TMEM into RMEM, but also the subsequent RMEM→SMEM staging and the issuance/producer-commit of the corresponding asynchronous TMA C stores. It does not, however, enclose completion of those TMA stores; they may continue draining `sC` after the ACC consumer has released the TMEM stage.

## Backpressure

Backpressure can be traced from the downstream C-store pipeline back through the ACC and AB pipelines. The coupling occurs because the two intermediate warp roles each participate in two adjacent pipelines:

**epilogue warps = ACC consumer + C-store producer**

**MMA warp = AB consumer + ACC producer**

If the next required C-store stage is not yet reusable, the epilogue can block at `c_pipeline.producer_acquire()` while it is **still inside the current ACC consumer epoch**. For example, an earlier asynchronous TMA store may still be reading the physical `sC` buffer that the epilogue now wants to reuse. Until that C-store stage becomes available, the epilogue cannot complete the remaining producer work for the current accumulator tile and therefore cannot reach `acc_pipeline.consumer_release(acc_consumer_state)`.

If the epilogue retains ACC stages for long enough, the finite ACC ring eventually has no free producer stage. The MMA warp then blocks at `acc_pipeline.producer_acquire(acc_producer_state)`. Because the ACC stage must be acquired **before** the MMA warp begins the enclosed AB-consumer work for that output tile, the MMA warp cannot proceed to consume those AB stages and therefore cannot release them with `ab_pipeline.consumer_release(...)`.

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

The important point is that the pipelines do not need an explicit synchronization primitive spanning all three levels. **Backpressure crosses each pipeline boundary through the warp that is simultaneously a consumer of one buffered resource and a producer of the next.** The epilogue transmits pressure from C-store to ACC; the MMA warp transmits pressure from ACC to AB. The standalone TMA load warp is therefore simply the upstream endpoint of this chain, not a missing software consumer of the C-store pipeline.

## Backpressure between CTAs

Everything above happens inside one CTA. Two of the pipelines also reach across CTAs, so a slow CTA can hold up the others.

**Loading.** CTAs working on the same rows of C need the same A tile. CTAs working on the same columns need the same B tile. Each one loads part of the shared tile and multicasts it to the rest, so a stage gets written by its neighbours as well. Before loading, the TMA warp has to wait until every CTA that shares its A or B has freed that stage:

```py
num_tma_producer = self.num_mcast_ctas_a + self.num_mcast_ctas_b - 1
```

The `- 1` is there because its own release would be counted twice. NVIDIA's suggested cluster is a single pair, so the count is 1. In a 2 × 2 cluster, two pairs share A and the count is 2: each pair also waits for the other.

**Multiplying.** In a pair, each CTA's epilogue empties its own half of the output tile. Only the leader issues the multiply, and it needs both halves free:

```py
num_acc_consumer_threads = self.threads_per_warp * len(self.epilog_warp_id) * (
    2 if use_2cta_instrs else 1
)
```

That is 256 threads instead of 128, so the leader waits for whichever epilogue is slower.

Put together, one slow store in one CTA can stop loading in every CTA that shares a tile with it:

slow store → that CTA's epilogue waits → the pair's next multiply waits → its input stages stay full → loading stops for every CTA sharing A or B

## C-store pipeline doesn’t need two cursors

The C-store pipeline is best understood as a **single software producer walking a staged SMEM ring, while the asynchronous TMA engine drains previously produced stages**. There is no second software consumer cursor because no consumer warp independently walks the C-stage ring.

For each epilogue subtile, the epilogue warps select the physical C stage explicitly with `c_buffer = (num_prev_subtiles + subtile_idx) % self.num_c_stage` and populate that stage through `RMEM → sC[c_buffer]`. After the required synchronization, `epilog_warp_id[0]` launches the asynchronous store `TMA: sC[c_buffer] → GMEM`. The store pipeline is then advanced with `c_pipeline.producer_commit()` and `c_pipeline.producer_acquire()` before that physical stage can eventually be reused.

From the software control-flow perspective, there is therefore only one **visible software cursor** over the C-stage ring: the epilogue's `c_buffer` selection, which progresses, with two stages, as `C0 → C1 → C0 → C1 → ...`.

That does **not**, however, mean that one cursor performs both the write and the read. Once `C0` has been handed to TMA, the TMA engine may continue asynchronously reading `C0` while the epilogue warps have already advanced to `C1` and are filling it. The epilogue cursor determines which stage is being **produced into and eventually reused**; the corresponding consumption of that stage is performed asynchronously by the TMA hardware after the store has been launched.

`PipelineTmaStore` provides the reuse-safety mechanism: it prevents the software producer from wrapping around and overwriting a stage while a previous asynchronous TMA store may still be consuming that stage.

This makes the C-store pipeline structurally different from the AB mainloop pipeline. In the AB pipeline, two distinct software roles visibly advance through the stage ring: the TMA producer warp produces stages, while the MMA consumer warp independently consumes stages. Their producer and consumer cursors therefore exist explicitly in software.

## Releasing the accumulator early

:::{admonition} Question
:class: question

What is the theoretical earliest point at which a normal ACC stage can be released, and why would releasing it there provide only a small overlap opportunity?
:::

An ACC stage is theoretically reusable as soon as the **last `tcgen05.ld` that can read from that stage has completed**. Merely issuing that final TMEM→RMEM load is not sufficient, because `tcgen05.ld` is asynchronous. Before MMA is allowed to overwrite the ACC storage, every outstanding `tcgen05.ld` that accesses that storage must have completed. Thus the dependency rule is: last required `tcgen05.ld` issued → wait for required TMEM loads to complete → ACC storage is no longer needed → `consumer_release`.

Once that final `tcgen05.ld` has completed, the accumulator values needed by the epilogue are already in RMEM. The ACC stage therefore no longer needs to remain occupied while that final subtile continues through conversion, RMEM→C-SMEM copying, epilogue synchronization, TMA-store launch, and the subsequent asynchronous C store to GMEM. The corresponding C TMA store certainly does not need to complete before the ACC stage can be reused.

This also explains precisely how much an early release would save in the ordinary non-overlapping path. It cannot release ACC while earlier epilogue subtiles are still waiting to perform their `tcgen05.ld`, because those subtiles still need the ACC storage.

Therefore, the potential overlap is only the tail following the final required TMEM load: roughly final `tcgen05.ld` completion → final-subtile C processing / C-SMEM work / TMA launch. It does **not** eliminate an entire epilogue traversal or several earlier subtiles. The normal code instead finishes that last subtile, including its TMA launch and C-pipeline bookkeeping, exits the subtile loop, and only then calls `acc_pipeline.consumer_release(...)`. The TMA itself may still be in flight afterward.

The fact that the normal configuration has two independent ACC stages is therefore not the reason that only the final-subtile tail can be saved; that follows from the `tcgen05.ld` dependency itself. Having two ACC stages simply makes that small additional overlap less valuable, because the MMA producer can already work on the other ACC stage while the epilogue is draining the first one.

:::{admonition} Question
:class: question

Why does this CUTLASS kernel actually use an early ACC release when `num_acc_stage` == 1, and how is that different from the theoretical optimization in the normal two-stage case?
:::

The `num_acc_stage` == 1 case has a specific TMEM design reason for early release. In this kernel, `num_acc_stage` becomes one for the `cta_tile_n` == 256 configuration, and CUTLASS then sets `overlapping_accum` = True. Rather than simply using one accumulator position and serializing MMA behind the entire epilogue, it constructs **two effective accumulator positions that partially overlap in TMEM**. The allocated accumulator space is correspondingly 2 × `cta_tile_n` - `num_sf_tmem_cols`, rather than enough space for two fully disjoint accumulator tiles. The source explicitly comments that this is an “overlap and double buffer accumulator” scheme and that only this configuration needs early accumulator release in the epilogue.

Because the two effective accumulator positions share part of their physical TMEM storage, the next MMA cannot begin writing its accumulator until the epilogue has finished reading the portion of the previous accumulator that would be overwritten. However, the epilogue does **not** need to drain the entire previous accumulator first. It only needs to make the shared region safe.

CUTLASS therefore arranges the subtile traversal so that the relevant conflicting region is drained first. The code can reverse the physical subtile order through `real_subtile_idx`, and it computes an early-release iteration from the size of the TMEM overlap. At that iteration it first issues the relevant `tcgen05.ld`, then calls `cute.arch.fence_view_async_tmem_load()` to ensure the required TMEM reads have actually **completed**, and only then calls `acc_pipeline.consumer_release(...)` and advances the ACC consumer state. The remainder of that same subtile—and potentially further non-conflicting subtiles—continues through conversion, C-SMEM production, and TMA storage after the ACC pipeline has already been released.

There is only one accumulator stage in this case, so its index is always 0. The kernel uses the stage's phase, which flips every tile, to switch between the two overlapping positions, and it reverses the subtile order for one of them. Reversing the order changes which subtile is processed, not the order the output stages are used in.

CUTLASS could conservatively wait until the entire old accumulator had been drained and still avoid overwriting live data, but then the MMA producer would remain blocked for the whole epilogue and the intended overlapping/double-buffer behaviour would largely be lost.

So `consumer_release()` has slightly different practical meanings in the two situations. For a normal disjoint ACC stage, the earliest safe meaning is essentially “all TMEM reads from this ACC stage are complete.” For the overlapping one-stage design, it means “all TMEM reads from the part that the next accumulator can overwrite are complete; the remaining non-overlapping part is still safe for the epilogue to consume.”

## The full nesting structure, warp by warp

Each warp role is its own branch of the kernel, and all three run at the same time. This is the whole structure:

```text
Persistent CTA / cooperating 2CTA pair

├── TMA-load warp branch
│   └── persistent scheduler loop: work tile Wn
│       └── AB producer loop over K
│           ├── acquire reusable AB stage
│           ├── TMA A/B/SFA/SFB → SMEM
│           └── advance AB producer state
│       └── scheduler advances to Wn+1
│
├── MMA warp branch
│   └── persistent scheduler loop: work tile Wn
│       ├── acquire ACC stage
│       │
│       └── AB consumer loop over all K
│           ├── wait for full AB stage
│           ├── tcgen05.cp SFA/SFB → TMEM
│           ├── tcgen05.mma → selected ACC stage
│           ├── release AB stage
│           └── advance AB consumer state
│
│       ├── commit completed ACC stage
│       └── scheduler advances to Wn+1
│
└── Epilogue warp branch
    └── persistent scheduler loop: work tile Wn
        ├── wait for completed ACC stage
        │
        └── C-store producer loop over epi_tile subtiles
            ├── tcgen05.ld ACC → RMEM
            ├── convert / epilogue op
            ├── RMEM → sC[c_buffer]
            ├── TMA sC → GMEM
            └── advance/recycle C-store stage
        │
        ├── release ACC stage
        └── scheduler advances to Wn+1
```

Below is the kernel's own code for each branch, cut down to the lines that touch a pipeline, a barrier or tensor memory. Comments stand in for the rest.

Before the branches split, every CTA in the cluster sets up its AB and ACC barriers with `pipeline_init_arrive()`, then waits in `pipeline_init_wait()` until the others have done the same.

### TMA load warp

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

# AB: wait until every stage is empty
ab_pipeline.producer_tail(ab_producer_state)
```

The TMA load warp works on one pipeline only: it fills AB. At the start of a tile it sets its K count back to 0, while the stage index carries on from the tile before. It then looks at the first stage with `producer_try_acquire()`, which checks whether the stage is empty without waiting for it. The answer is passed to `producer_acquire()`. If the stage was empty, the warp goes straight on. If not, this is the line where it stops until the MMA warp has released that stage.

`producer_acquire()` also tells the stage's barrier how many bytes to expect. All four loads carry that same barrier, so the stage becomes full when the last byte arrives, and the warp never has to commit it. That is why it can advance straight after issuing the loads, before any data has landed. Several stages can then be in different conditions at once: one being consumed, another already loaded, another still receiving data.

With the sizes from {doc}`Sizes and buffers <sizes>`, tile 0 fills stages 0 to 3, and tile 1 fills stages 4, 5 and 6. The last K step of tile 1 needs stage 0 again. That is the first place this warp can be held up, because it has to wait until the MMA warp has finished with the first K step of tile 0. Once the tiles run out, `producer_tail()` keeps the warp alive until every stage has been emptied.

### MMA warp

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

The MMA warp stands between two pipelines. It empties AB and fills ACC, and the code shows which one is on the outside. The accumulator is acquired before the K loop and committed after it, so a single ACC stage is held while all four AB stages of the tile pass through. If no accumulator is free, the warp stops at `acc_pipeline.producer_acquire()` before it has consumed any input. That is how pressure from the epilogue reaches the loads.

Inside the loop, each K step waits for its AB stage to be full, copies the scale factors to tensor memory, issues four multiplies and releases the stage. The scale factors have no pipeline of their own. Every K step copies new ones over the same 32 columns, and no barrier separates that copy from the multiplies, so the kernel depends on the hardware keeping them in the order the leader issued them. The first multiply of a tile overwrites the accumulator, because `ACCUMULATE` starts as False, and the other 15 add to it.

In a pair, only the leader acquires, waits, multiplies, releases and commits. Both CTAs still advance their states, which keeps the two in step. The release and the commit go to the Tensor Core along with the multiplies, so they take effect when the multiplies have finished, not when the code passes the line.

Tile 0 fills accumulator 0 from AB stages 0 to 3. Tile 1 fills accumulator 1 from stages 4, 5, 6 and 0. Tile 2 needs accumulator 0 again, so the warp waits until the epilogue has released it. While it waits, no AB stage is released, and the TMA load warp soon runs out of empty stages as well.

### Epilogue warps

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

# C: wait for the last stores
c_pipeline.producer_tail()
```

The four epilogue warps also stand between two pipelines. They empty ACC and fill the output stages, and once more the outer pipeline is held for the whole inner loop. The accumulator stays taken until all four of its pieces have been handed to TMA.

For each piece, every warp reads its own part of the accumulator into registers, converts it and writes it to the same output stage. The fence makes those writes visible to TMA, and the first barrier makes sure all four warps have finished writing. Warp 0 then issues the store alone. `producer_commit()` records that store, and `producer_acquire()` waits until the next output stage is empty. The other three warps have no part in that wait, so the second barrier holds them until warp 0 comes back. One slow store is enough to stop the whole group.

`c_buffer` keeps counting from tile to tile. The four pieces of tile 0 use output stages 0, 1, 2 and 0. After the third store, warp 0 therefore has to wait until the first one has finished. Only when the fourth piece has been stored does the group release accumulator 0, which lets the MMA warp start tile 2. Tile 1 then begins at output stage 1. With a 256-wide tile the release sits inside the loop instead, after a fence that waits for the reads from the overlapping part to complete.

These warps also look after tensor memory. They allocate it before the loop, while the MMA warp waits, and free it after the last tile. `producer_tail()` comes after that, so tensor memory is given back before the last output has reached global memory.

### All three together

Each row is one output tile, and each cell shows the stages that hold it. Bold marks a stage that is being used again, so the warp may have to wait there.

| Tile | AB stages, K steps 0 to 3 | ACC stage | C stages, pieces 0 to 3 |
|---|---|---|---|
| 0 | 0, 1, 2, 3 | 0 | 0, 1, 2, **0** |
| 1 | 4, 5, 6, **0** | 1 | **1**, **2**, **0**, **1** |
| 2 | **1**, **2**, **3**, **4** | **0** | **2**, **0**, **1**, **2** |
| 3 | **5**, **6**, **0**, **1** | **1** | **0**, **1**, **2**, **0** |

Read across a row and you follow one tile from the TMA load warp, through the MMA warp, to the epilogue. Read down a column and you see one pipeline going round its own stages. Every bold number is a place where whatever empties that pipeline can hold up the warp that fills it.
