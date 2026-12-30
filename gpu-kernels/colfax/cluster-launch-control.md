# Cluster Launch Control: dynamic persistent scheduling

:::{admonition} Overview
:class: overview

- A GEMM is cut into output tiles, and something has to decide which CTA or cluster computes which tile, and when. That is tile scheduling.
- Launching one cluster per tile balances well but repeats the setup for every tile. A persistent kernel keeps a fixed set of clusters alive and gives each several tiles, which saves the setup and lets one tile's epilogue run under the next tile's main loop.
- A static persistent schedule fixes each cluster's tiles in advance, so tiles of unequal cost leave some clusters idle. A dynamic one hands out the next tile to whichever cluster is free.
- Blackwell's Cluster Launch Control (CLC) does the handing out in hardware: a running cluster cancels a cluster that hasn't launched yet and takes over its tile.
:::

This page follows the structure of Colfax Research's [CLC article](https://research.colfax-intl.com/dynamic-persistent-tile-scheduling-with-cluster-launch-control-clc-on-nvidia-blackwell-gpus/), in my own words, with the code taken from NVIDIA's CuTe DSL example that the article walks through, and the scheduler it imports:

- [`dense_gemm_persistent_dynamic.py`](https://github.com/NVIDIA/cutlass/blob/c01754ffdfe8dfb16b5e26b73ffea8028f687a55/examples/python/CuTeDSL/cute/blackwell/kernel/dense_gemm/dense_gemm_persistent_dynamic.py), the CLC GEMM.
- [`dynamic_persistent_tile_scheduler.py`](https://github.com/NVIDIA/cutlass/blob/c01754ffdfe8dfb16b5e26b73ffea8028f687a55/examples/python/CuTeDSL/helpers/dynamic_persistent_tile_scheduler.py), its `ClcDynamicPersistentTileScheduler`.

The pipeline class `PipelineClcFetchAsync` and the CLC wrappers `issue_clc_query` and `clc_response` live in the CuTe DSL library itself, under NVIDIA's own licence rather than BSD, so this page describes them and links to them instead of copying them: [`pipeline/sm100.py`](https://github.com/NVIDIA/cutlass/blob/c01754ffdfe8dfb16b5e26b73ffea8028f687a55/python/CuTeDSL/cutlass/pipeline/sm100.py#L854-L1100) and [`cute/arch/clc.py`](https://github.com/NVIDIA/cutlass/blob/c01754ffdfe8dfb16b5e26b73ffea8028f687a55/python/CuTeDSL/cutlass/cute/arch/clc.py).

The example at this commit is newer than the one in the article. It adds a split-K option, a third cluster dimension with a shared memory "mailbox" between the CTAs that split K, and tile swizzling. With the defaults, `split_k = 1` and `swizzle_size = 1`, all of that switches off, and this page leaves it out. The diagrams are drawn for this page.

## 1. Tiles and who computes them

For $C = AB$, the output is cut into tiles, and each tile is computed by one CTA, or by one cluster when CTAs cooperate on it. The tiles are the units of work and the SMs are the workers. Tile scheduling is the rule that matches them up. The three rules below differ in who decides, and when.

## 2. One cluster per tile

The simplest rule launches as many clusters as there are tiles. The hardware starts clusters as SMs free up, so a cluster that finishes early is simply replaced by the next one waiting. That balances the load well.

It has two costs. Every cluster pays its own start-up, initialising its pipelines and barriers, prefetching its TMA descriptors, allocating tensor memory, and spends it on a single tile. And a cluster can't start the next tile's main loop while it writes this tile's epilogue, because there is no next tile.

:::{admonition} My question
:class: my-q

**Colfax says that with one tile per cluster, a cluster can't overlap work across tiles, for example one tile's epilogue under the next tile's main loop. In my breakdown of the Blackwell code with 3 pipelines, I discussed this overlap but from the AB pipeline perspective. Wouldn't that imply overlap with the epilogue pipeline?**

The notes have no answer to this one, so this answer is written for this page, from the CLC example's code.

Yes, in a persistent kernel, but it is the accumulator pipeline that makes the epilogue overlap possible, and with one tile per cluster neither overlap exists.

The AB pipeline lets the TMA warp run ahead of the MMA warp. When the TMA warp finishes the loads of tile $n$, it fetches its next tile from the CLC response and goes straight on to tile $n + 1$'s loads, as far as free buffers allow. So the loads of tile $n + 1$ do overlap the end of tile $n$.

Whether the MMA warp can also start tile $n + 1$ while the epilogue warps still read tile $n$'s accumulator depends on the accumulator pipeline. The example has `num_acc_stage = 2`, two accumulators in tensor memory. The MMA warp commits tile $n$ into one, and `acc_pipeline.producer_acquire` hands it the other at once, so tile $n + 1$'s main loop runs while the epilogue drains tile $n$. With one accumulator stage, the MMA warp would wait for the epilogue to release it; the loads could still run ahead, but only as far as the AB stages reach.

With one tile per cluster there is no tile $n + 1$ in the same cluster, so neither pipeline has anything to overlap with. The next tile's main loop runs in another cluster, which has paid its own start-up.
:::

## 3. Static persistent scheduling

A persistent kernel launches only as many clusters as fit on the GPU at once, for B200's 148 SMs and clusters of 2, 74 clusters, and each loops over several tiles. A static schedule decides each cluster's tiles in advance: cluster $c$ takes tiles $c$, $c + 74$, $c + 2 \cdot 74$ and so on. The start-up is paid once, and the warp-specialised pipelines let the epilogue of one tile overlap the main loop of the next.

The weakness is that equal numbers of tiles needn't be equal work. In a grouped GEMM, several problems in one launch, a tile's cost grows with its K. A $128 \times 128$ tile costs $2 \cdot 128 \cdot 128 \cdot K$ FLOPs: $2^{22}$ at $K = 128$ and $2^{26}$ at $K = 2048$, sixteen times as much. If the expensive tiles happen to fall on the same clusters, those clusters run long while the rest sit idle.

![Sixteen tiles of cost 4 or 1 on four clusters: the static stride gives one cluster 10 units while the others get 7, and the dynamic order finishes in 8](cluster-launch-control/schedules.svg)

The drawing makes the point with sixteen tiles, the first five four times as expensive as the rest, on four clusters. The static stride gives cluster 0 tiles 0, 4, 8 and 12, two expensive ones, and it finishes at 10 while the others finish at 7. Handing each free cluster the next tile instead finishes everything at 8.

## 4. Dynamic persistent scheduling

A dynamic schedule gives each cluster a first tile and, whenever it finishes one, the next tile nobody has taken. The order is decided at run time, by which cluster happens to be free.

Colfax measures the gain on B200 with a grouped GEMM: problems of M and N 1024 with K growing from problem to problem, 74 clusters of shape $(2, 1)$, mxfp4 operands and a $256 \times 128$ 2-CTA MMA. The more unequal the Ks, the further the dynamic schedule pulls ahead of the static one.

### 4.1 The usual way: an atomic counter

Any dynamic scheduler must hand out every tile, and no tile twice. The usual software way is a counter in global memory. A cluster that wants work does an `atomicAdd` on it, takes the old value as its tile index, and stops once the index passes the number of tiles. The QuACK library's scheduler is an example.

Every request goes to the same global address, so requests are serialised there, and each one is a round trip to global memory. The counter must also be set back to zero before every launch.

## 5. Cluster Launch Control

CLC arrived with Blackwell. The kernel is launched like the one-cluster-per-tile kernel, with a grid of every tile. But a cluster that is running and has finished a tile tries to **cancel** a cluster of the grid that hasn't launched yet, and if it succeeds it computes that cluster's tile itself. When the GPU is busy, the first wave of clusters may do the whole grid, and the rest never launch.

:::{admonition} In other words
:class: my-word

The two dynamic schedulers side by side:

- **Atomic scheduler:** a counter in global memory, kept by software. Each cluster claims the next tile index with `atomicAdd()`.
- **CLC scheduler:** a collection of pending cluster launches, kept by the hardware. Each running cluster asks the hardware to cancel one pending launch and give it that cluster's ID.

Whether NVIDIA keeps that collection as a queue, a bitmap or something else isn't known. Both do the same job, giving work nobody has taken to a worker that is free. What sets CLC apart is that the handing out is part of the GPU's own cluster launch scheduler, not a separate counter in software.
:::

![Running clusters cancel clusters that haven't launched and take their tiles; when none is left, the cancel fails and the cluster exits](cluster-launch-control/clc-cancel.svg)

Because the grid is still there, CLC also allows **pre-emption**. If clusters exit early, for whatever reason, the clusters they didn't cancel are still waiting, and the hardware launches them later to finish the job.

### 5.1 The two PTX instructions

**`clusterlaunchcontrol.try_cancel`** asks, asynchronously and atomically, to cancel one cluster that hasn't launched. It writes a 16-byte response to shared memory and, like a TMA load, reports completion on an mbarrier by counting bytes, with `complete_tx::bytes`. With `.multicast::cluster::all` it writes the response into every CTA of the cluster and signals each CTA's own barrier at the same offset.

:::{admonition} In other words
:class: my-word

Shared memory belongs to each CTA, even when CTAs are in the same cluster. What multicast does is write a copy of the response into each CTA's own shared memory.
:::

Unlike TMA, it isn't something many threads issue together. Each call cancels one cluster, so if several threads issued it, several clusters would be cancelled. One thread per cluster issues it. Multicast requires every CTA of the cluster to still be running. Without multicast, only the issuing CTA gets the response and must pass it on itself.

**`clusterlaunchcontrol.query_cancel`** reads the response:

- `.is_canceled` gives a predicate: did the cancel succeed? The other queries are undefined when it is false, so it is checked first.
- `.get_first_ctaid` gives the grid coordinates of the first CTA of the cancelled cluster, as a `.v4` vector or one dimension at a time with `::x`, `::y` or `::z`.

A failed cancel is normal. It usually means there is nothing left to cancel. After one failure a CTA must not try again: it finishes the work it already has and exits.

### 5.2 The CuTe DSL example

In NVIDIA's example, one **scheduler warp** in the first CTA of each cluster issues `try_cancel`, with multicast, and a small pipeline, the CLC pipeline, hands the result to every other warp in the cluster.

**Warp roles.** Seven warps per CTA: four for the epilogue, one for the MMA, one for TMA and one scheduler:

[`dense_gemm_persistent_dynamic.py`, lines 328–340](https://github.com/NVIDIA/cutlass/blob/c01754ffdfe8dfb16b5e26b73ffea8028f687a55/examples/python/CuTeDSL/cute/blackwell/kernel/dense_gemm/dense_gemm_persistent_dynamic.py#L328-L340).

```py
# Set specialized warp ids
self.epilogue_warp_id = (0, 1, 2, 3)
self.mma_warp_id = 4
self.tma_warp_id = 5
self.sched_warp_id = 6
self.threads_per_cta = 32 * len(
    (
        self.mma_warp_id,
        self.tma_warp_id,
        self.sched_warp_id,
        *self.epilogue_warp_id,
    )
)
```

**The launch.** The grid comes from `_compute_grid`, and the kernel is launched with a cluster shape:

[`dense_gemm_persistent_dynamic.py`, lines 588–609](https://github.com/NVIDIA/cutlass/blob/c01754ffdfe8dfb16b5e26b73ffea8028f687a55/examples/python/CuTeDSL/cute/blackwell/kernel/dense_gemm/dense_gemm_persistent_dynamic.py#L588-L609). Comments marked `>>` are added here.

```py
self.kernel(
    tiled_mma,
    tma_atom_a,
    tma_tensor_a,
    tma_atom_b,
    tma_tensor_b,
    tma_atom_c,
    tma_tensor_c if self.use_tma_store else c,
    self.cluster_layout_vmnk,
    self.clc_cluster_layout_vmnk,
    self.a_smem_layout_staged,
    self.b_smem_layout_staged,
    self.c_smem_layout_staged,
    self.epi_tile,
    self.tile_sched_params,
    epilogue_op,
).launch(
    grid=grid,
    block=[self.threads_per_cta, 1, 1],
    # >> split_k is 1 by default, so the cluster is (cluster_m, cluster_n, 1)
    cluster=(*self.cluster_shape_mn, self.split_k),
    stream=stream,
)
```

`_compute_grid` divides C by the CTA tile to count the CTAs along M, N and the batch L, and passes that to the scheduler's parameters:

[`dense_gemm_persistent_dynamic.py`, lines 1446–1466](https://github.com/NVIDIA/cutlass/blob/c01754ffdfe8dfb16b5e26b73ffea8028f687a55/examples/python/CuTeDSL/cute/blackwell/kernel/dense_gemm/dense_gemm_persistent_dynamic.py#L1446-L1466).

```py
c_shape = cute.slice_(cta_tile_shape_mnk, (None, None, 0))
gc = cute.zipped_divide(c, tiler=c_shape)
num_ctas_mnl = gc[(0, (None, None, None))].shape
# Grid Z is expanded by split_k so the physical launch uses a 3D cluster, but the
# existing CLC scheduler still reasons about output-tile ownership only in M/N.
# Keep the scheduler's logical cluster shape at K=1 and let the kernel reinterpret
# cluster Z as the split-k rank.
num_ctas_mnl_expanded = (
    num_ctas_mnl[0],
    num_ctas_mnl[1],
    num_ctas_mnl[2] * split_k,
)
cluster_shape_mnl = (*cluster_shape_mn, 1)

tile_sched_params = ClcDynamicPersistentTileSchedulerParams(
    num_ctas_mnl_expanded, cluster_shape_mnl, swizzle_size, raster_along == "m"
)
grid = ClcDynamicPersistentTileScheduler.get_grid_shape(tile_sched_params)

return tile_sched_params, grid

```

and the scheduler rounds the count up to whole clusters:

[`dynamic_persistent_tile_scheduler.py`, lines 289–293](https://github.com/NVIDIA/cutlass/blob/c01754ffdfe8dfb16b5e26b73ffea8028f687a55/examples/python/CuTeDSL/helpers/dynamic_persistent_tile_scheduler.py#L289-L293).

```py
problem_ceiling_cta_mnl = cute.round_up(
    self.problem_shape_ntile_mnl, self._cluster_shape_mnk
)
if self.swizzle_size == 1 and self._raster_along_m:
    return problem_ceiling_cta_mnl  # type: ignore[return-value]
```

With the defaults that is all: the grid is every CTA tile of C, rounded up to whole clusters. Nothing in it depends on how many SMs the GPU has.

**The CTA tile.** The CTA tile is the MMA tile divided by the number of CTAs per MMA, which is 2 with the 2-CTA instructions and 1 without, so one code path serves both:

[`dense_gemm_persistent_dynamic.py`, lines 390–394](https://github.com/NVIDIA/cutlass/blob/c01754ffdfe8dfb16b5e26b73ffea8028f687a55/examples/python/CuTeDSL/cute/blackwell/kernel/dense_gemm/dense_gemm_persistent_dynamic.py#L390-L394).

```py
self.cta_tile_shape_mnk = (
    self.mma_tiler[0] // cute.size(tiled_mma.thr_id.shape),
    self.mma_tiler[1],
    self.mma_tiler[2],
)
```

**The CLC pipeline.** It has one stage here, `num_clc_stage = 1`, and each stage is the 16-byte response:

[`dense_gemm_persistent_dynamic.py`, lines 743–761](https://github.com/NVIDIA/cutlass/blob/c01754ffdfe8dfb16b5e26b73ffea8028f687a55/examples/python/CuTeDSL/cute/blackwell/kernel/dense_gemm/dense_gemm_persistent_dynamic.py#L743-L761). Comments marked `>>` are added here.

```py
# Initialize clc_pipeline (barrier) and states
# Use full cluster size (including split_k) for CLC pipeline signaling
clc_pipeline_producer_group = pipeline.CooperativeGroup(pipeline.Agent.Thread)
full_cluster_size = cute.size(self.cluster_shape_mn) * self.split_k
num_clc_consumer_threads = 32 * (
    # >> 1 scheduler warp, and per CTA: TMA, epilogue and MMA warps
    1 + full_cluster_size * (1 + len(self.epilogue_warp_id) + 1)
)
clc_pipeline_consumer_group = pipeline.CooperativeGroup(
    pipeline.Agent.Thread, num_clc_consumer_threads
)
clc_pipeline = pipeline.PipelineClcFetchAsync.create(
    barrier_storage=storage.clc_mbar_ptr.data_ptr(),
    num_stages=self.num_clc_stage,
    producer_group=clc_pipeline_producer_group,
    consumer_group=clc_pipeline_consumer_group,
    tx_count=self.num_clc_response_bytes,
    cta_layout_vmnk=clc_cluster_layout_vmnk,
    defer_sync=True,
)
```

The consumers are every warp that reads the response: in each CTA of the cluster the TMA warp, the 4 epilogue warps and the MMA warp, plus the scheduler warp itself, which reads it too. For a cluster of 2 that is $32 \cdot (1 + 2 \cdot 6) = 416$ threads. The response and its two barriers, empty and full, sit in each CTA's shared memory:

[`dense_gemm_persistent_dynamic.py`, lines 690–695](https://github.com/NVIDIA/cutlass/blob/c01754ffdfe8dfb16b5e26b73ffea8028f687a55/examples/python/CuTeDSL/cute/blackwell/kernel/dense_gemm/dense_gemm_persistent_dynamic.py#L690-L695).

```py
clc_mbar_ptr: cute.struct.MemRange[cutlass.Int64, 2]
clc_response_align_bytes = self.num_clc_response_bytes
clc_response: cute.struct.Align[
    cute.struct.MemRange[cutlass.Int32, 4],
    clc_response_align_bytes,
]
```

`defer_sync=True` skips the pipeline's own fence and cluster synchronisation after the barriers are set up, because the kernel does one synchronisation later for all its pipelines at once.

**The scheduler warp.** It runs only in the first CTA of the cluster:

[`dense_gemm_persistent_dynamic.py`, lines 652–659](https://github.com/NVIDIA/cutlass/blob/c01754ffdfe8dfb16b5e26b73ffea8028f687a55/examples/python/CuTeDSL/cute/blackwell/kernel/dense_gemm/dense_gemm_persistent_dynamic.py#L652-L659). Comments marked `>>` are added here.

```py
# Coords inside cluster
bidx, bidy, bidz = cute.arch.block_idx()
mma_tile_coord_v = bidx % cute.size(tiled_mma.thr_id.shape)
is_leader_cta = mma_tile_coord_v == 0
cta_rank_in_cluster = cute.arch.make_warp_uniform(
    cute.arch.block_idx_in_cluster()
)
# >> rank 0 in the cluster runs the scheduler warp
is_first_cta_in_cluster = cta_rank_in_cluster == 0
```

[`dense_gemm_persistent_dynamic.py`, lines 1024–1045](https://github.com/NVIDIA/cutlass/blob/c01754ffdfe8dfb16b5e26b73ffea8028f687a55/examples/python/CuTeDSL/cute/blackwell/kernel/dense_gemm/dense_gemm_persistent_dynamic.py#L1024-L1045). Comments marked `>>` are added here.

```py
if warp_idx == self.sched_warp_id and is_first_cta_in_cluster:
    #
    # Persistent tile scheduling loop
    #
    clc_producer_state = pipeline.make_pipeline_state(
        pipeline.PipelineUserType.ProducerConsumer, self.num_clc_stage
    )

    while work_tile.is_valid_tile:
        #
        # Advance to next tile
        #
        # >> wait for the response slot to be free, then arm the full barriers
        clc_pipeline.producer_acquire(clc_producer_state)
        mbarrier_addr = clc_pipeline.producer_get_barrier(clc_producer_state)
        # >> try_cancel: elect_one issues it, with multicast
        tile_sched.advance_to_next_work(mbarrier_addr)
        clc_producer_state.advance()

        # >> the scheduler reads the response like any other consumer
        clc_pipeline.consumer_wait(clc_consumer_state)
        work_tile = tile_sched.get_current_work()
        clc_pipeline.consumer_release(clc_consumer_state)
        clc_consumer_state.advance()
    clc_pipeline.producer_tail(clc_producer_state)
```

Each round it waits for the response buffer to be free, issues `try_cancel` through `advance_to_next_work`, and then reads the result itself, because the loop stops when the result says there is no tile left. `producer_tail` at the end waits until every consumer has released the last response, so the CTA doesn't exit while others still read.

`advance_to_next_work` is the issue:

[`dynamic_persistent_tile_scheduler.py`, lines 588–600](https://github.com/NVIDIA/cutlass/blob/c01754ffdfe8dfb16b5e26b73ffea8028f687a55/examples/python/CuTeDSL/helpers/dynamic_persistent_tile_scheduler.py#L588-L600).

```py
@dsl_user_op
@cute.jit
def advance_to_next_work(
    self,
    mbarrier_addr: cute.Pointer,
    *,
    loc: Optional[ir.Location] = None,
    ip: Optional[ir.InsertionPoint] = None,
) -> None:
    # Query new work tile
    with cute.arch.elect_one():
        cute.arch.issue_clc_query(
            mbarrier_addr, self._clc_response_ptr, loc=loc, ip=ip
```

**Arming the full barriers.** In the library, `producer_acquire` waits on the empty barrier, then the first $n$ lanes of the scheduler warp, $n$ being the cluster size, each arrive on the full barrier of one CTA, lane $i$ on CTA $i$, setting the expected 16 bytes. The bytes then come from `try_cancel`'s multicast write into each CTA. `producer_commit` is empty, since the write itself completes the barrier. The release goes the other way: every consumer, in every CTA, arrives on the **first CTA's** empty barrier, because that is where the only producer waits.

![The CLC pipeline in a cluster of 2: the scheduler warp in CTA 0 issues try_cancel, the response is written into both CTAs, and every consumer releases to CTA 0's empty barrier](cluster-launch-control/clc-pipeline.svg)

**The consumers.** Every warp role ends each tile the same way. The TMA warp:

[`dense_gemm_persistent_dynamic.py`, lines 1009–1015](https://github.com/NVIDIA/cutlass/blob/c01754ffdfe8dfb16b5e26b73ffea8028f687a55/examples/python/CuTeDSL/cute/blackwell/kernel/dense_gemm/dense_gemm_persistent_dynamic.py#L1009-L1015).

```py
#
# Advance to next tile
#
clc_pipeline.consumer_wait(clc_consumer_state)
work_tile = tile_sched.get_current_work()
clc_pipeline.consumer_release(clc_consumer_state)
clc_consumer_state.advance()
```

the MMA warp:

[`dense_gemm_persistent_dynamic.py`, lines 1121–1127](https://github.com/NVIDIA/cutlass/blob/c01754ffdfe8dfb16b5e26b73ffea8028f687a55/examples/python/CuTeDSL/cute/blackwell/kernel/dense_gemm/dense_gemm_persistent_dynamic.py#L1121-L1127).

```py
#
# Advance to next tile
#
clc_pipeline.consumer_wait(clc_consumer_state)
work_tile = tile_sched.get_current_work()
clc_pipeline.consumer_release(clc_consumer_state)
clc_consumer_state.advance()
```

and the epilogue warps:

[`dense_gemm_persistent_dynamic.py`, lines 1394–1400](https://github.com/NVIDIA/cutlass/blob/c01754ffdfe8dfb16b5e26b73ffea8028f687a55/examples/python/CuTeDSL/cute/blackwell/kernel/dense_gemm/dense_gemm_persistent_dynamic.py#L1394-L1400).

```py
#
# Advance to next tile
#
clc_pipeline.consumer_wait(clc_consumer_state)
work_tile = tile_sched.get_current_work()
clc_pipeline.consumer_release(clc_consumer_state)
clc_consumer_state.advance()
```

Each waits for the response in its own CTA's shared memory, decodes it, releases the slot, and moves its own pipeline state on. Each role loops `while work_tile.is_valid_tile`, so they all stop at the same failed cancel.

:::{admonition} My question
:class: my-q

**How does `consumer_release()` work when multiple specialized warps consume the same CLC response?**

Each release adds arrivals to one shared empty barrier, and the response slot is free only when all the expected arrivals are in.

The barrier, in the first CTA, expects a set number of arrivals. In this pipeline the consumers are counted in threads, $32 \cdot (1 + 6 \cdot \text{cluster size})$, so each thread of a releasing warp arrives once, 32 per warp. One warp releasing does **not** free the slot. Only when **all the expected arrivals are in** can the scheduler warp reuse it.

`clc_consumer_state.advance()` is separate: it moves only this warp's **own stage index and phase**, and no other warp's.

**`consumer_release()` updates the shared barrier's count; `consumer_state.advance()` updates the warp's own progress.**
:::

The decoding is the scheduler's `get_current_work`:

[`dynamic_persistent_tile_scheduler.py`, lines 531–556](https://github.com/NVIDIA/cutlass/blob/c01754ffdfe8dfb16b5e26b73ffea8028f687a55/examples/python/CuTeDSL/helpers/dynamic_persistent_tile_scheduler.py#L531-L556). Comments marked `>>` are added here.

```py
@dsl_user_op
def work_tile_info_from_clc_response(
    self,
    result_addr: cute.Pointer,
    *,
    loc: Optional[ir.Location] = None,
    ip: Optional[ir.InsertionPoint] = None,
) -> WorkTileInfo:
    """
    Simulates parsing CLC response data in Python.
    result_addr: 16-byte response data (simulating shared memory access)
    """
    # >> query_cancel: is_canceled and the first CTA's coordinates
    m_idx, n_idx, l_idx, vld = cute.arch.clc_response(result_addr, loc=loc, ip=ip)

    # Cross-proxy fence to ensure generic proxy access are seen by later
    # async proxy operations.
    if self.insert_fence:
        # >> the response buffer is read in the generic proxy and next written by try_cancel in the async proxy
        cute.arch.fence_proxy("async.shared", space="cta", loc=loc, ip=ip)

    m_idx, n_idx, l_idx = self._swizzle_and_rasterize(
        m_idx, n_idx, l_idx, loc=loc, ip=ip
    )
    cta_idx_in_cluster, cta_idy_in_cluster, _ = self.cta_id_in_cluster  # type: ignore[misc]
    # >> the cluster's first CTA, offset by this CTA's place in the cluster
    cur_tile_coord = (m_idx + cta_idx_in_cluster, n_idx + cta_idy_in_cluster, l_idx)

    return WorkTileInfo(cur_tile_coord, vld)
```

`clc_response` loads the 16 bytes as one 128-bit value and runs `query_cancel` on it for `is_canceled` and the coordinates. The fence that follows orders that ordinary read before the next `try_cancel`, an asynchronous write into the same buffer, so the response can't be overwritten while it is still being read. Colfax notes that no fence is needed before the read, and suggests the wait on the full barrier already provides one. Finally each CTA adds its own place in the cluster to the first CTA's coordinates, to get its own tile.

### 5.3 More than one stage

This example has one stage. CUTLASS's C++ kernels use three, so that the next tile's response can be fetched before it is needed. That helps when tiles finish quickly, for example empty tiles in variable-length attention, where the wait for a response would otherwise show.

But fetching ahead reserves work early. A cluster with three tiles queued has claimed them before it knew how long they would take, which moves the schedule back towards a static one. For a short, unequal problem it can be better to wait until the main loop of the current tile is done before issuing `try_cancel`: issued early, a cluster still busy with an expensive large-K tile can claim the next one, and the next, and the expensive tiles pile up on the same clusters.

### 5.4 Other kernels and pre-emption

A cancel can also fail because a kernel of higher priority has been launched. The CTAs of the first kernel then finish what they have and exit, which frees their SMs. When the high-priority kernel is done, the first kernel's clusters that were never launched start, and finish the grid. A static persistent kernel can't do this, since its fixed set of clusters must each finish its own list.

### 5.5 Balanced problems: Colfax's comparison

Colfax compared three kernels on B200, 74 clusters of 2, with FP8 E4M3 inputs, FP32 accumulation and output, a $256 \times 256$ 2-CTA MMA, TMA stores and a cold L2: the CLC example, NVIDIA's static persistent `dense_gemm_persistent.py`, and a one-cluster-per-tile version made from the CLC example. The last isn't a perfect match, since it has no warp specialisation across tiles. Problems had M = N from 1024 to 32768, powers of two and 1.5 times them, and K from 2048 to 8192. Their findings:

- Both persistent kernels beat one cluster per tile, mostly by overlapping the epilogue with the next main loop. The gap is largest at small K, where the epilogue is a larger share. For problems under one wave, all three are about the same.
- On these balanced problems, CLC is generally slower than static at the larger sizes.
- At $16384 \times 16384 \times 2048$, the static kernel's tensor-core use tails off at the end as some SMs run out of tiles, and CLC keeps the GPU more evenly busy. At $32768 \times 32768 \times 2048$, CLC's tensor-core throughput is lower throughout, and its L2 hit rate is about 35% against static's 52%; at 16384 both are about 60%. The cause is unclear, and neither kernel swizzles its tiles.
- Static gives every SM the same number of tiles, give or take one. CLC's counts vary by about 5%, 54 to 59 tiles per SM pair at 16384, which suggests that forcing equal counts isn't always best.

Their conclusion is to keep both: neither scheduler wins on balanced problems, and CLC wins clearly on unequal ones.

## 6. Summary

CLC joins the two older schemes. Like one cluster per tile, it launches the whole grid and lets the hardware balance it, and it survives pre-emption. Like a persistent kernel, it keeps running clusters alive across tiles, pays the start-up once and overlaps epilogues with main loops. `try_cancel` takes a tile and `query_cancel` reads it, and in CuTe DSL one scheduler warp per cluster issues the cancel while the CLC pipeline shares the result with every warp.

The example code above is from NVIDIA's [CUTLASS](https://github.com/NVIDIA/cutlass), copyright (c) 2025 - 2026 NVIDIA CORPORATION & AFFILIATES, used under its [BSD-3-Clause licence](https://github.com/VerySmallBrain/llm-systems/blob/main/LICENSE-cutlass).
