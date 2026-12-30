# Hopper 2: pipelining

:::{admonition} Overview
:class: overview

- A GEMM spends its time either moving tiles or multiplying them. Pipelining keeps several tiles in flight in shared memory, so a load and a multiply happen at the same time.
- In a **multistage** kernel the same threads issue the loads and the multiplies. In a **warp-specialized** kernel, a producer warpgroup loads and consumer warpgroups compute, and the registers are moved from one to the other.
- CUTLASS's pipeline classes wrap the two arrays of mbarriers, full and empty, that keep producer and consumer in step.
:::

This page follows the structure of Colfax Research's [pipelining tutorial](https://research.colfax-intl.com/cutlass-tutorial-design-of-a-gemm-kernel/), in new words. The article uses its own changed version of NVIDIA's Hopper tutorial, so NVIDIA's files show the same ideas in different lines, at CUTLASS commit `c01754f`:

- [`wgmma_tma_sm90.cu`](https://github.com/NVIDIA/cutlass/blob/c01754ffdfe8dfb16b5e26b73ffea8028f687a55/examples/cute/tutorial/hopper/wgmma_tma_sm90.cu) for the multistage design, where the same threads load and compute.
- [`dense_gemm_persistent.py`](https://github.com/NVIDIA/cutlass/blob/c01754ffdfe8dfb16b5e26b73ffea8028f687a55/examples/python/CuTeDSL/cute/hopper/kernel/dense_gemm/dense_gemm_persistent.py) for the warp-specialized design.
- [`sgemm_sm80.cu`](https://github.com/NVIDIA/cutlass/blob/c01754ffdfe8dfb16b5e26b73ffea8028f687a55/examples/cute/tutorial/sgemm_sm80.cu) for the Ampere appendix.

The diagrams are drawn for this page.

**The running example.** The command in the docstring of `dense_gemm_persistent.py`:

| | Value |
|---|---|
| Problem | $M = N = K = 8192$, FP16 in, FP32 accumulate |
| CTA tile | $128 \times 256 \times 64$ |
| Warpgroups | 1 producer (it calls it DMA), 2 consumer (MMA), so 384 threads |
| Registers per thread | 40 for the producer, 232 for each consumer |
| Bytes one stage waits for | $(128 + 256) \times 64 \times 2 = 49{,}152$ |

## 1. Feeding the Tensor Cores

A GEMM kernel does two kinds of work. It copies tiles of A and B from global into shared memory, with TMA on Hopper or `cp.async` on Ampere, and it multiplies them on the Tensor Cores. The two are badly out of balance. An H200 SXM's Tensor Cores can reach 3,958 TFLOPS in their lowest precision, while its memory delivers 4.8 TB/s, so the copies are what hold a kernel back.

Two kinds of fix work at different scales:

- **Across the grid**, choosing which CTA takes which tile, and when, decides how often data is found in L2 and how evenly the work is spread. That is the subject of the next article.
- **Inside one CTA**, the copies and the multiplies can overlap. This article is about that.

The article reports that pipelining alone takes an FP16 GEMM to about 65% of an H100's peak.

### 1.1 Latency, warps and warp specialization

Overlapping copies with computation is the same idea as prefetching on a CPU. A GPU has no room for large caches and prefetchers on every core, so it hides latency another way: it keeps many more warps resident than it can run, and when one warp waits on memory, the scheduler runs another.

Warp specialization makes this deliberate. Some warps only fetch data, and others only compute, and they hand tiles to each other through barriers. The idea dates from around 2011, when it was done with named barriers.

On Ampere, `cp.async` made specialization less useful. A warp could start a copy and carry on, so the same warps could both load and compute, which is the multistage design. The fastest Ampere GEMMs and FlashAttention-2 work this way.

Hopper turns the balance back. TMA needs one thread and almost no registers to issue a copy, WGMMA reads its operands straight from shared memory, and a warpgroup can give up registers to another. The fastest CUTLASS kernels on Hopper are warp-specialized.

### 1.2 Pipelining, drawn

Without overlap, each multiply waits for its load. With overlap, the load of the next tile runs while the current tile is multiplied.

![Three loads and three multiplies, first one after another, then overlapped so each load runs under the previous multiply](hopper-2/overlap.svg)

Two rules make it safe. A load must not overwrite a buffer that a multiply is still reading. And a load should not have to stall waiting for a buffer, or the overlap is lost. Both are met by giving shared memory more than one buffer, called a stage. With two stages, the tiles $G_1, G_2, G_3, \ldots$ go alternately into $S_0$ and $S_1$: while the multiply reads one stage, the next tile lands in the other. More stages allow more tiles in flight, at the cost of more shared memory.

![Double buffering: global tiles G1 to G4 go alternately into shared stages S0 and S1](hopper-2/double-buffer.svg)

### 1.3 The CUTLASS pipeline

CUTLASS wraps the bookkeeping in pipeline classes, `PipelineAsync`, `PipelineTmaAsync` and `PipelineTransactionAsync` in C++, with the same names in CuTe DSL. A pipeline of $N$ stages keeps two arrays of $N$ mbarriers in shared memory:

- `full_barrier[i]` completes a phase when stage $i$ has been filled.
- `empty_barrier[i]` completes a phase when stage $i$ has been used up.

Each side keeps a `PipelineState`, private to its threads, holding a stage index and a phase bit. Advancing it moves the index on, and when the index wraps back to 0 it flips the phase. `wgmma_tma_sm90.cu` uses the C++ class directly:

[`wgmma_tma_sm90.cu`, lines 215–218](https://github.com/NVIDIA/cutlass/blob/c01754ffdfe8dfb16b5e26b73ffea8028f687a55/examples/cute/tutorial/hopper/wgmma_tma_sm90.cu#L215-L218).

```cpp
// A PipelineState is a circular pipe index [.index()] and a pipe phase [.phase()]
//   that flips each cycle through K_PIPE_MAX.
auto write_state = cutlass::PipelineState<K_PIPE_MAX>();             // TMA writes
auto read_state  = cutlass::PipelineState<K_PIPE_MAX>();             // MMA  reads
```

:::{admonition} My question
:class: my-q

**In the `PipelineTmaAsync<2>` GEMM pipeline, where does the `PipelineState` phase flip occur when the producer or consumer cursor wraps from stage 1 back to stage 0? Why is there no explicit `phase ^= 1` in the kernel code?**

Inside the increment: `++smem_pipe_write` for the producer and `++smem_pipe_read` for the consumer. With two stages the state goes `(index=0, phase=0)` → `(index=1, phase=0)` → `(index=0, phase=1)`. When `PipelineState::operator++()` wraps the index, it flips the phase too, so the kernel never writes `phase ^= 1`.

The phase is what lets `producer_acquire()` and `consumer_wait()` tell a reused stage's new generation, and its barriers', from the previous one. NVIDIA's code above writes the same increment as `++read_state` and `++write_state`.
:::

Four calls do the work:

| Call | Side | What it does |
|---|---|---|
| `producer_acquire` | producer | waits on `empty_barrier[index]` for the state's phase |
| `producer_commit` | producer | arrives on `full_barrier[index]` |
| `consumer_wait` | consumer | waits on `full_barrier[index]` for the state's phase |
| `consumer_release` | consumer | arrives on `empty_barrier[index]` |

:::{admonition} My question
:class: my-q

**For an N-stage CUTLASS producer–consumer pipeline, what are the key synchronization properties of the pipeline?**

Four:

1. **One full and one empty barrier per stage.** Each pipeline owns an `empty_barrier` array and a `full_barrier` array of N barriers each, so `empty_barrier[i]` and `full_barrier[i]` belong to stage i of that pipeline. The barriers are phase-based, and their phase alternates between `0` and `1` over successive uses of a stage. `0` and `1` do **not** mean "empty" and "full": a stage is ready when the selected barrier's phase compares the right way with the phase the pipeline state expects. The hierarchy is **pipeline → `empty_barrier`/`full_barrier` arrays → one barrier per stage**.
2. **A pipeline state per thread, separate for each role.** Each participating **thread** keeps its own `PipelineState` for the role it plays, so a producer thread has a producer state, a consumer thread a consumer state, and a thread doing both tracks both. A state holds a stage index, which of the N stages the thread is on, and a phase bit, which reuse of that stage. Threads may do the work at warp or warpgroup scope, but the state is **per thread, not one per warp or warpgroup**.
3. **Circular advance, phase flip at the wrap.** A state goes `0 → 1 → ... → N−1 → 0 → ...`, and its phase flips each time it wraps from `N−1` to `0`. Producer and consumer states advance independently, so their phases flip independently. With four stages: `(0,0) → (1,0) → (2,0) → (3,0) → (0,1) → ...`.
4. **Complementary halves of a hand-off.** The producer uses its index i to check `empty_barrier[i]`: `producer_acquire()` waits until the stage can be reused. It fills the stage, and the completed production satisfies `full_barrier[i]`, handing the stage to the consumer. **For a TMA pipeline, the TMA transaction completion satisfies and flips `full_barrier[i]`, so `producer_commit()` can be a no-op.** The other way round, once `consumer_wait()` sees the stage ready and the consumer has finished with it, `consumer_release()` signals `empty_barrier[i]`. **The consumer side flips `empty_barrier[i]`**, handing the stage back to the producer.
:::

:::{admonition} My question
:class: my-q

**In `producer_acquire()`, what is the difference between `barrier_token != BarrierStatus::WaitDone` and `empty_barrier_ptr_[stage].wait(phase)`? Does the `barrier_token` itself determine whether the producer phase matches the empty-barrier phase?**

No. The token only records whether an earlier test already found the wait complete. If `barrier_token == BarrierStatus::WaitDone`, the stage is known to be free and the blocking wait is skipped. Otherwise CUTLASS calls `empty_barrier_ptr_[stage].wait(phase)`.

The phase comparison happens inside `wait(phase)`. The `phase` passed in is the barrier phase the producer is waiting to see **complete**. While the empty barrier is still in that phase, the producer blocks. When the consumers finish with the stage, the barrier completes that phase and flips, and `wait(phase)` returns. So: **same phase → block; phase has flipped → proceed.**
:::

![Stages with a full and an empty barrier each: the producer acquires an empty stage and fills it, the consumer waits for a full stage and releases it](hopper-2/full-empty.svg)

:::{admonition} My question
:class: my-q

**In a circular producer–consumer pipeline with $N$ stages, the producer has just wrapped to the next phase while the consumer is still processing stage $N−1$ from the previous phase. How many additional stages can the producer execute before it must block, and what changes when the consumer releases stage $N−1$?**

At most $N−1$ before the release, because stage $N−1$ still belongs to the consumer. The release gives that stage back, restoring the full $N$ stages.

How much of that the producer can use at once depends on where it is. If it hasn't used any of the other free stages yet, for example because it was itself delayed, all $N$ stages can be free for it at the same time. If it has already filled stages $0, …, N−2$, the release gives it just one more stage to use straight away.
:::

:::{admonition} My question
:class: my-q

**In CUTLASS's staged A/B pipeline, how does the fixed producer/consumer cursor ring interact with stage blocking? For example, if the consumer is still using stage k-1, can the producer skip that blocked stage and advance to some other free stage such as k-2 on the next lap?**

No. Both sides go round the stages in a fixed order, 0 → 1 → 2 → ... → 0 → ..., so logical K tile k always goes to stage `k mod num_stages`, with the barrier phase telling one lap from the next. If the producer's next stage is still in use, the producer stalls there, even if another stage is free.

When the producer waits, it does not increment its count, does not advance its index, and so does not fetch the next K tile. Step by step: it wants the next K tile, `producer_state` says which stage must come next, it checks that stage's empty barrier for the current phase, and only if the stage is empty does it load the tile there and advance. The separation is:

- the `PipelineState` cursor says **which stage and generation must come next**
- the per-stage full and empty barriers say **whether that stage and generation is safe now**

The barriers don't hand out stages. They only gate the next one in line.

Letting the producer take any free stage would need much more machinery: finding and arbitrating among free stages, claiming one atomically, recording which K tile went where, stopping a second producer from taking the same slot, and a lookup on the consumer side to find the stage holding the next K tile it needs. CUTLASS avoids all of that with the ordered ring, which works because the K stream is itself in order.
:::

With `PipelineTmaAsync`, the full barrier is a transaction barrier. `producer_acquire` also has the leader thread arrive on it and set the expected byte count, and the TMA engine completes it by counting bytes. So `producer_commit` does nothing, which `dense_gemm_persistent.py` notes in a comment:

[`dense_gemm_persistent.py`, lines 772–774](https://github.com/NVIDIA/cutlass/blob/c01754ffdfe8dfb16b5e26b73ffea8028f687a55/examples/python/CuTeDSL/cute/hopper/kernel/dense_gemm/dense_gemm_persistent.py#L772-L774).

```py
# Mainloop pipeline's producer commit is a NOP
mainloop_pipeline.producer_commit(mainloop_producer_state)
mainloop_producer_state.advance()
```

:::{admonition} My question
:class: my-q

**Why doesn't CUTLASS make the pipeline's empty barriers a special kind of WGMMA barrier that automatically signals when WGMMA has finished consuming a shared-memory stage? Explain the distinction between WGMMA completion and pipeline-stage release, and contrast this with the way TMA interacts with the pipeline's full barriers.**

Because "WGMMA has finished" and "this shared memory stage can be reused" are kept as separate events on purpose. TMA is handed a barrier. WGMMA is not.

TMA fits the full barrier naturally, because it is a memory transfer with a completion mechanism that knows about mbarriers. The producer calls `arrive_and_expect_tx(...)`, the TMA copy is tied to that barrier with `tma_load_a.with(*tmaBar, 0)`, and when the expected bytes arrive the hardware completes the barrier's phase.

WGMMA has no such link to the empty barrier. Its sequence is `gemm(...)`, `warpgroup_commit_batch()`, `warpgroup_wait<0>()`. The wait tells the warpgroup that its WGMMAs have completed, but it does **not** mean "arrive on `empty_barrier[read_stage]`". `gemm(tiled_mma, ..., tCrC)` takes `tCrA`, `tCrB` and `tCrC` and is **not handed** a barrier, so it has nothing whose phase it could flip.

That is a useful separation, because WGMMA can't know which software resource its completion should free. In this kernel we want it to free the A/B stage, so the code joins the two explicitly: `warpgroup_wait<0>(); pipeline.consumer_release(smem_pipe_read);`. First make sure WGMMA has finished with the operands, then tell the pipeline that this consumer is done with the stage.

So there are two mechanisms:

- **TMA → full:** `producer_acquire()` arms `full_barrier` with the expected bytes → TMA is explicitly tied to it → the bytes arriving complete and flip it.
- **WGMMA → empty:** WGMMA finishes → `warpgroup_wait<0>()` establishes it → software calls `consumer_release()` → consumer arrivals complete and flip it.

This is also why `params.num_consumers = 128` exists: the empty barrier counts **consumer participation**, not one instruction finishing. The point is **not that WGMMA can't signal completion**, since `warpgroup_wait` does exactly that. It is that **WGMMA completion is not tied to the lifetime of a pipeline stage**, so CUTLASS makes the release explicit.
:::

Written out one after another, a producer and a consumer would look like this:

```py
# producer
pipeline.producer_acquire(write_state)
load(stage=write_state.index)
pipeline.producer_commit(write_state)
write_state.advance()

# consumer
pipeline.consumer_wait(read_state)
compute(stage=read_state.index)
pipeline.consumer_release(read_state)
read_state.advance()
```

That shows the protocol, but in a single loop it never overlaps anything. The two designs below arrange it so that it does.

### 1.4 Multistage

In a multistage kernel, one warpgroup does both jobs. Thread 0 issues the loads, and all 128 threads compute. The article's version uses `PipelineTmaAsync` with two stages. `wgmma_tma_sm90.cu` does the same with the raw barrier classes and three stages. It first fills every stage:

[`wgmma_tma_sm90.cu`, lines 157–180](https://github.com/NVIDIA/cutlass/blob/c01754ffdfe8dfb16b5e26b73ffea8028f687a55/examples/cute/tutorial/hopper/wgmma_tma_sm90.cu#L157-L180). Comments marked `>>` are added here.

```cpp
CUTE_UNROLL
for (int pipe = 0; pipe < K_PIPE_MAX; ++pipe) {
  if ((warp_idx == 0) && lane_predicate) {
    // >> full barrier: one arrival, then the TMA bytes
    ProducerBarType::init(&producer_mbar[pipe],   1);
    // >> empty barrier: all 128 consumer threads arrive
    ConsumerBarType::init(&consumer_mbar[pipe], 128);
  }
}
// Ensure barrier init is complete on all CTAs
cluster_sync();

// Start async loads for all pipes
CUTE_UNROLL
for (int pipe = 0; pipe < K_PIPE_MAX; ++pipe)
{
  if ((warp_idx == 0) && lane_predicate)
  {
    // Set expected Tx Bytes after each reset / init
    // >> what producer_acquire does for the leader in the pipeline class
    ProducerBarType::arrive_and_expect_tx(&producer_mbar[pipe], tma_transaction_bytes);
    copy(tma_a.with(producer_mbar[pipe]), tAgA(_,k_tile), tAsA(_,pipe));
    copy(tma_b.with(producer_mbar[pipe]), tBgB(_,k_tile), tBsB(_,pipe));
  }
  --k_tile_count;
  ++k_tile;
}
```

:::{admonition} My question
:class: my-q

**How should I relate the TMA producer pipeline in CUTLASS to the simpler TMA load within a CTA, and what is the largest hardware scope over which this kind of shared-memory cooperation can occur?**

It is the same load-and-wait pattern, made multistage, and the largest scope is the CTA cluster.

In the simple TMA example, the CTA has one shared destination and one mbarrier. Thread 0 sets up the barrier and issues the load, the TMA hardware does the transfer into CTA-wide shared memory, and the CTA waits on the barrier before using the data. Thread 0 **issues and configures** the copy, but the data lands where every thread can read it.

`PipelineTmaAsync` keeps that idea but gives each stage its own barriers. Before reusing a stage, `producer_acquire()` waits on that stage's **empty** barrier, so the consumers have finished with the old contents. The leader then calls `arrive_and_expect_tx(...)` on the **full** barrier with the bytes to expect, the TMA load is issued, and its completion lets the consumers waiting on the full barrier proceed. The pattern **configure barrier → issue TMA → barrier tracks completion → wait before consuming** is still there, with stage reuse, phase tracking and the producer/consumer hand-off added.

With two warpgroups, one producing with TMA and one consuming with WGMMA, there is still **one pipeline**, not one per warpgroup. The stages and barriers belong to the CTA's shared memory, and the warpgroups are participants with different roles: **one CTA → one pipeline → producer warpgroup fills it with TMA → consumer warpgroup drains it with WGMMA**.

Within a CTA, warps and warpgroups cooperate through shared memory and barriers. Within a **CTA cluster**, separate CTAs can also cooperate through Distributed Shared Memory and cluster synchronisation. Beyond the cluster there is no shared memory domain linking CTAs, so coordination has to go through global memory and grid- or kernel-level synchronisation. The hierarchy is **warp/warpgroup → CTA → CTA cluster**.
:::

and then, each time round, computes on the oldest stage and refills it:

[`wgmma_tma_sm90.cu`, lines 220–253](https://github.com/NVIDIA/cutlass/blob/c01754ffdfe8dfb16b5e26b73ffea8028f687a55/examples/cute/tutorial/hopper/wgmma_tma_sm90.cu#L220-L253). Comments marked `>>` are added here.

```cpp
CUTE_NO_UNROLL
while (k_tile_count > -K_PIPE_MAX)
{
  // Wait for Producer to complete
  int read_pipe = read_state.index();
  // >> consumer_wait
  ProducerBarType::wait(&producer_mbar[read_pipe], read_state.phase());

  // MMAs to cover 1 K_TILE
  warpgroup_arrive();
  gemm(mma, tCrA(_,_,_,read_pipe), tCrB(_,_,_,read_pipe), tCrC);     // (V,M) x (V,N) => (V,M,N)
  warpgroup_commit_batch();

  // Wait for all MMAs in a K_TILE to complete
  warpgroup_wait<0>();

  // Notify that consumption is done
  // >> consumer_release
  ConsumerBarType::arrive(&consumer_mbar[read_pipe]);
  ++read_state;

  // Only issue new TMA copies if there are more tiles to fetch
  if ((warp_idx == 0) && lane_predicate && (k_tile_count > 0))
  {
    int pipe = write_state.index();
    // Wait for Consumer to complete consumption
    // >> producer_acquire
    ConsumerBarType::wait(&consumer_mbar[pipe], write_state.phase());
    // Set expected Tx Bytes after each reset / init
    // >> the leader arrives and sets the byte count again
    ProducerBarType::arrive_and_expect_tx(&producer_mbar[pipe], tma_transaction_bytes);
    copy(tma_a.with(producer_mbar[pipe]), tAgA(_,k_tile), tAsA(_,pipe));
    copy(tma_b.with(producer_mbar[pipe]), tBgB(_,k_tile), tBsB(_,pipe));
    ++write_state;
  }
  --k_tile_count;
  ++k_tile;
}
```

The read and write positions differ by the number of stages: the loads for tile $k + 3$ are issued as soon as tile $k$ has been multiplied. Because one warpgroup does both, nothing in it runs during its own WGMMA wait. The overlap is between the multiply and the TMA loads already in flight.

:::{admonition} My question
:class: my-q

**In the pipelined TMA + WGMMA GEMM mainloop, what is loaded into shared memory for each K tile, and what does WGMMA compute from that data?**

Each K tile brings in the CTA's A tile and B tile for that slice of K, into one stage, and WGMMA adds their product into the same accumulator `tCrC` every time.

If the CTA computes an `M_tile × N_tile` region of C and walks K in steps of `K_tile`, one stage holds an `M_tile × K_tile` region of A and the matching `K_tile × N_tile` region of B. TMA never loads all of A and B at once.

Once the stage is full, WGMMA reads its WGMMA-partitioned views, `tCrA(_,_,_,read_stage)` and `tCrB(_,_,_,read_stage)`, computes `A[:, K_i] × B[K_i, :]` for the CTA's tile and **accumulates it into `tCrC`**. `tCrA` and `tCrB` play the part of the per-thread partitions of earlier tiled GEMMs, except that the warpgroup-level `TiledMMA/WGMMA` mapping decides the partition.

Over the K loop: `A(K0) × B(K0) → tCrC`, then `A(K1) × B(K1)` added into `tCrC`, then `A(K2) × B(K2)`, and so on. The stages hold different K tiles as they stream through, but **every product goes into the same `tCrC`**. After the last K tile, the epilogue writes `tCrC` out.
:::

### 1.5 Warp specialization

In the warp-specialized design, warpgroups take roles. A producer warpgroup issues TMA loads and does nothing else. Consumer warpgroups wait for full stages, run WGMMA, release the stages, and run the epilogue. Each side on its own is serial, but the two run at the same time.

Three things make this fit Hopper well:

- **TMA needs almost no registers.** One thread issues a whole tile.
- **WGMMA reads from shared memory**, so the consumers need registers only for the accumulators.
- **`setmaxnreg`** lets a warpgroup give registers away or take more. Before Hopper, every warp in a kernel had the same register count, so a producer warp held registers it never used.

`dense_gemm_persistent.py` sets the sizes in its constructor:

[`dense_gemm_persistent.py`, lines 281–307](https://github.com/NVIDIA/cutlass/blob/c01754ffdfe8dfb16b5e26b73ffea8028f687a55/examples/python/CuTeDSL/cute/hopper/kernel/dense_gemm/dense_gemm_persistent.py#L281-L307). Comments marked `>>` are added here.

```py
# For large tile size, using two warp groups is preferred because using only one warp
# group may result in register spill
self.atom_layout_mnk = (
    # >> a 128 × 256 tile gets 2 MMA warpgroups
    (2, 1, 1)
    if self.tile_shape_mnk[0] > 64 and self.tile_shape_mnk[1] > 128
    else (1, 1, 1)
)
self.num_mcast_ctas_a = None
self.num_mcast_ctas_b = None
self.is_a_mcast = False
self.is_b_mcast = False
self.tiled_mma = None

self.occupancy = 1
self.num_dma_warp_groups = 1
# >> 1 producer + 2 consumers = 384 threads
self.num_mma_warp_groups = math.prod(self.atom_layout_mnk)
self.num_warps_per_warp_group = 4
self.num_threads_per_warp_group = self.num_warps_per_warp_group * 32
self.threads_per_cta = (
    self.num_dma_warp_groups + self.num_mma_warp_groups
) * self.num_threads_per_warp_group
self.load_warp_id = 0
self.epi_store_warp_id = (
    self.num_dma_warp_groups * self.num_warps_per_warp_group
)
self.load_register_requirement = 40
self.mma_register_requirement = 232
```

![One producer warpgroup at 40 registers per thread and two consumer warpgroups at 232, adding up to 504 of the 512 available](hopper-2/warp-spec.svg)

The kernel then splits on the warpgroup index. The producer warpgroup lowers its register limit, and one warp of it runs the load loop:

[`dense_gemm_persistent.py`, lines 721–779](https://github.com/NVIDIA/cutlass/blob/c01754ffdfe8dfb16b5e26b73ffea8028f687a55/examples/python/CuTeDSL/cute/hopper/kernel/dense_gemm/dense_gemm_persistent.py#L721-L779). Comments marked `>>` are added here.

```py
is_dma_warp_group = warp_group_idx < self.num_dma_warp_groups
if is_dma_warp_group:
    # >> setmaxnreg down to 40
    cute.arch.setmaxregister_decrease(self.load_register_requirement)

if warp_idx == self.load_warp_id:
    tile_sched = utils.StaticPersistentTileScheduler.create(
        tile_sched_params, cute.arch.block_idx(), cute.arch.grid_dim()
    )
    work_tile = tile_sched.initial_work_tile_info()

    mainloop_producer_state = pipeline.make_pipeline_state(
        pipeline.PipelineUserType.Producer, self.ab_stage
    )

    while work_tile.is_valid_tile:
        tile_coord_mnl = work_tile.tile_idx
        tAgA_mkl = tAgA[(None, tile_coord_mnl[0], None, tile_coord_mnl[2])]
        tBgB_nkl = tBgB[(None, tile_coord_mnl[1], None, tile_coord_mnl[2])]

        mainloop_producer_state.reset_count()

        for k_tile in range(k_tile_cnt):
            # Conditionally wait for AB buffer empty
            # >> wait for an empty stage, and arm the full barrier
            mainloop_pipeline.producer_acquire(mainloop_producer_state)
            # Slice to global/shared memref to current k_tile
            tAgA_k = tAgA_mkl[(None, mainloop_producer_state.count)]
            tAsA_pipe = tAsA[(None, mainloop_producer_state.index)]

            tBgB_k = tBgB_nkl[(None, mainloop_producer_state.count)]
            tBsB_pipe = tBsB[(None, mainloop_producer_state.index)]

            # TMA load A/B
            cute.copy(
                tma_atom_a,
                tAgA_k,
                tAsA_pipe,
                tma_bar_ptr=mainloop_pipeline.producer_get_barrier(
                    mainloop_producer_state
                ),
                mcast_mask=a_mcast_mask,
            )
            cute.copy(
                tma_atom_b,
                tBgB_k,
                tBsB_pipe,
                tma_bar_ptr=mainloop_pipeline.producer_get_barrier(
                    mainloop_producer_state
                ),
                mcast_mask=b_mcast_mask,
            )

            # Mainloop pipeline's producer commit is a NOP
            # >> nothing to do: TMA completes the full barrier
            mainloop_pipeline.producer_commit(mainloop_producer_state)
            mainloop_producer_state.advance()

        tile_sched.advance_to_next_work()
        work_tile = tile_sched.get_current_work()

    mainloop_pipeline.producer_tail(mainloop_producer_state)
```

:::{admonition} My question
:class: my-q

**In a persistent GEMM or Stream-K kernel, are pipelines global, or does each CTA have its own pipeline? What does the scheduler actually schedule?**

Each CTA has its own pipeline, and the scheduler hands out work to CTAs above it.

Each resident CTA owns, in its shared memory, its `N` A/B stages and their `full_barrier[]` and `empty_barrier[]` arrays. CTA 0 has its own `[A0/B0 ... A3/B3]`, and CTA 1 a completely separate copy in its own shared memory.

The hardware scheduler first makes a CTA resident on an SM. In a persistent kernel, a tile scheduler inside the kernel then gives that CTA output tiles, and the CTA runs each one through **its own existing pipeline**: `hardware scheduler → resident CTA → persistent tile scheduler assigns a work tile → CTA-local pipeline stages its A/B operands → specialized producer/consumer warps run TMA + WGMMA/UMMA`. If CTA 0 gets `T0` and then `T4`, it reuses the same stages and barriers for `T4`. No new pipeline is made per tile. In the excerpt above, the producer's `while work_tile.is_valid_tile` loop is exactly that, with the state's count reset for each tile.

Stream-K changes **what is assigned**, not where the pipeline lives. Instead of an `(M,N)` tile with the whole K reduction, the scheduler can assign an `(M,N)` tile with a K range, such as `K_idx` and `k_tile_count`, and that range goes through the same `N`-stage pipeline.

So the scheduler decides **what work the CTA owes**, and the CTA's pipeline decides **how it overlaps data movement with Tensor Core work** while doing it.
:::

The consumer warpgroups raise theirs and run the multiplies:

[`dense_gemm_persistent.py`, lines 782–783](https://github.com/NVIDIA/cutlass/blob/c01754ffdfe8dfb16b5e26b73ffea8028f687a55/examples/python/CuTeDSL/cute/hopper/kernel/dense_gemm/dense_gemm_persistent.py#L782-L783). Comments marked `>>` are added here.

```py
if not is_dma_warp_group:
    # >> setmaxnreg up to 232
    cute.arch.setmaxregister_increase(self.mma_register_requirement)
```

[`dense_gemm_persistent.py`, lines 849–912](https://github.com/NVIDIA/cutlass/blob/c01754ffdfe8dfb16b5e26b73ffea8028f687a55/examples/python/CuTeDSL/cute/hopper/kernel/dense_gemm/dense_gemm_persistent.py#L849-L912). Comments marked `>>` are added here.

```py
while work_tile.is_valid_tile:
    tile_coord_mnl = work_tile.tile_idx
    gC_mnl_slice = gC_mnl[(None, None, *tile_coord_mnl)]

    # MAINLOOP
    mainloop_consumer_read_state.reset_count()
    mainloop_consumer_release_state.reset_count()
    accumulators.fill(0.0)
    tiled_mma.set(cute.nvgpu.warpgroup.Field.ACCUMULATE, True)
    cute.nvgpu.warpgroup.fence()

    for k_tile in range(prologue_mma_cnt):
        # Wait for TMA copies to complete
        # >> wait for a full stage
        mainloop_pipeline.consumer_wait(mainloop_consumer_read_state)
        # WGMMA
        for k_block_idx in cutlass.range_constexpr(num_k_blocks):
            k_block_coord = (
                None,
                None,
                k_block_idx,
                mainloop_consumer_read_state.index,
            )
            cute.gemm(
                tiled_mma,
                accumulators,
                tCrA[k_block_coord],
                tCrB[k_block_coord],
                accumulators,
            )

        # >> one group per stage
        cute.nvgpu.warpgroup.commit_group()
        mainloop_consumer_read_state.advance()

    for k_tile in range(prologue_mma_cnt, k_tile_cnt):
        # Wait for TMA copies to complete
        mainloop_pipeline.consumer_wait(mainloop_consumer_read_state)
        # WGMMA
        for k_block_idx in cutlass.range_constexpr(num_k_blocks):
            k_block_coord = (
                None,
                None,
                k_block_idx,
                mainloop_consumer_read_state.index,
            )
            cute.gemm(
                tiled_mma,
                accumulators,
                tCrA[k_block_coord],
                tCrB[k_block_coord],
                accumulators,
            )

        cute.nvgpu.warpgroup.commit_group()
        # Wait on the wgmma barrier for WGMMA to complete
        # >> leave one group in flight
        cute.nvgpu.warpgroup.wait_group(k_pipe_mmas)

        # >> release the stage one behind the one just issued
        mainloop_pipeline.consumer_release(mainloop_consumer_release_state)
        mainloop_consumer_release_state.advance()
        mainloop_consumer_read_state.advance()

    cute.nvgpu.warpgroup.wait_group(0)
    for k_tile in range(prologue_mma_cnt):
        mainloop_pipeline.consumer_release(mainloop_consumer_release_state)
        mainloop_consumer_release_state.advance()
```

Here NVIDIA's consumer goes a step beyond the article's simplified one. It keeps one group of WGMMAs in flight (`k_pipe_mmas = 1`) and uses two consumer states, one to read and one to release, so a stage is released only after the WGMMA reading it has finished. The article's consumers wait for every group before releasing.

The barrier counts differ too. The article counts the consumer side in threads, `num_consumers = 128`. NVIDIA's file has each consumer warp arrive once, so the empty barrier expects the number of consumer warps times the number of CTAs sharing the stage through multicast:

[`dense_gemm_persistent.py`, lines 619–626](https://github.com/NVIDIA/cutlass/blob/c01754ffdfe8dfb16b5e26b73ffea8028f687a55/examples/python/CuTeDSL/cute/hopper/kernel/dense_gemm/dense_gemm_persistent.py#L619-L626).

```py
# Each warp will constribute to the arrive count with the number of mcast size
mcast_size = self.num_mcast_ctas_a + self.num_mcast_ctas_b - 1
consumer_arrive_cnt = (
    mcast_size * self.num_mma_warp_groups * self.num_warps_per_warp_group
)
mainloop_pipeline_consumer_group = pipeline.CooperativeGroup(
    pipeline.Agent.Thread, consumer_arrive_cnt
)
```

:::{admonition} My question
:class: my-q

**In a warp-specialized CUTLASS kernel, all threads execute the setup code and reach `MainloopPipeline pipeline(shared_storage.pipeline_storage, params, cluster_shape)`. Does this mean every thread creates its own independent pipeline and its own set of barriers?**

No. Each thread does build its own local `pipeline` object, but that object is a **controller, or view, over state in shared memory**. The real synchronisation state, the `full_barrier` and `empty_barrier` objects, lives in `shared_storage.pipeline_storage`, in the CTA's shared memory.

It is like a CTA-wide `__shared__` variable with a pointer to it in every thread: separate pointers, one object. That is why `pipeline` itself needn't be `__shared__`. **The wrapper is per thread, and the state it refers to is shared.** Each thread's `params` can describe its own role, producer or consumer, while all of them synchronise through the same barriers. NVIDIA's DSL version passes the shared storage in the same way, as `barrier_storage` to `PipelineTmaAsync.create`.
:::

### 1.6 Registers

`setmaxnreg` takes a count from 24 to 256 in steps of 8, and the hardware gives a thread at most 255. An SM has 64K 32-bit registers, and a warpgroup has 128 threads, so with one CTA per SM the per-thread counts of all its warpgroups can add up to at most $65{,}536 / 128 = 512$. A kernel should use them all without going over. The article warns that going over crashes the kernel.

:::{admonition} My question
:class: my-q

**Hopper documentation says that a thread can own at most 255 registers, but `setmaxnreg` accepts values from 24 through 256 in multiples of 8. Isn't 256 registers per thread above the architectural limit?**

No. **255 is the most registers a thread can actually use**, and **256 is the largest value `setmaxnreg` accepts**.

`setmaxnreg` goes in steps of 8, so its top settings are `240 → 248 → 256`, and there is no `255`. A setting of 256 means "give this warpgroup the largest possible per-thread allocation", not 256 usable registers per thread. The hardware still stops a thread at **255**.
:::

:::{admonition} My question
:class: my-q

**In a Hopper warp-specialized GEMM, an SM has 65,536 registers and `65,536 / 128 = 512`. Does this mean each thread has a budget of 512 registers? How should a register split such as `32/160/160/160` be interpreted?**

No. 512 is **not a per-thread limit**. It is a budgeting number: a warpgroup is 128 threads, so the register file divided by 128 is what the per-thread counts of all the warpgroups can add up to.

The numbers in `32/160/160/160` **are per-thread allocations**. Each of the 128 producer threads gets 32 registers, and each thread of each of the three 128-thread consumer warpgroups gets 160. In total, `128×32 + 128×160 + 128×160 + 128×160 = 65,536` registers.
:::

With one producer and two or three consumers:

| Split | Sum |
|---|---|
| 24 / 240 / 240 | 504 |
| 40 / 232 / 232, as in `dense_gemm_persistent.py` | 504 |
| 32 / 160 / 160 / 160, with three consumers | 512 |

More stages and more warpgroups mean more overlap, but they use shared memory and registers. The right setting is found by profiling.

## 2. Performance

The article timed its own versions on an H100 PCIe, an $8192^3$ FP16 GEMM. For FP16 accumulation it used a $256 \times 256 \times 96$ tile, 2 stages, 4 consumer warpgroups and clusters of $1 \times 2$. For FP32 accumulation, $256 \times 192 \times 128$, 2 stages and 2 consumer warpgroups.

| Accumulator | Multistage | Warp-specialized |
|---|---|---|
| FP16 | 531 TFLOP/s | 536 TFLOP/s |
| FP32 | 477 TFLOP/s | 485 TFLOP/s |

The H100 PCIe peaks at 750 TFLOP/s for dense FP16, so FP32 accumulation reaches about 65%. The fastest CUTLASS kernel for the same problem, a persistent warp-specialized one, reaches about 630 TFLOP/s, 84%. The gap is closed by work on the grid side: rasterising the tile order, and persistent kernels that overlap one tile's epilogue with the next tile's prologue. Stream-K reaches 625 TFLOP/s here.

Two cautions go with the numbers. NVIDIA's tutorial fills the inputs with ±1, and that inflates the speed: the FP16 multistage kernel went from about 530 to about 630 TFLOP/s with such inputs. And register reallocation matters only when the consumers need many registers. With FP16 accumulation, the kernel without it used 90 registers per thread and ran as fast. With FP32 accumulation, it spilled 4,764 bytes to memory per thread and fell to about 21 TFLOP/s. A smaller tile, $128 \times 256 \times 128$, ran at 460 TFLOP/s without reallocation and without spilling.

## 3. Summary

Both designs hide the copies behind the multiplies. In multistage, the same threads issue both, and asynchronous copies make that possible. In warp specialization, separate warpgroups do each job, and either side can be asynchronous. CUTLASS's pipeline classes give both designs the same full and empty barriers. In this simple form they ran at nearly the same speed, but the fastest Hopper kernels are warp-specialized, because the design leaves room for more, such as FlashAttention-3's overlapping of the softmax with the GEMMs.

## Appendix: pipelining on Ampere

Ampere has neither TMA nor WGMMA, and `cp.async` gives no control over registers per warp, so multistage is the natural design there. And Ampere's MMA reads its operands from registers, so there is a second copy to pipeline, shared memory to registers. The kernel has two pipelines, one inside the other: tiles from global into shared memory, and K-blocks of each tile from shared memory into registers.

![Two nested pipelines on Ampere: global to shared memory across k tiles, and shared memory to registers across the k blocks of one tile](hopper-2/ampere-nested.svg)

The first fills all stages but one:

[`sgemm_sm80.cu`, lines 142–150](https://github.com/NVIDIA/cutlass/blob/c01754ffdfe8dfb16b5e26b73ffea8028f687a55/examples/cute/tutorial/sgemm_sm80.cu#L142-L150).

```cpp
// Start async loads for all pipes but the last
CUTE_UNROLL
for (int k_pipe = 0; k_pipe < K_PIPE_MAX-1; ++k_pipe) {
  copy(copy_a, tAgA(_,_,_,k_tile_next), tAsA(_,_,_,k_pipe));
  copy(copy_b, tBgB(_,_,_,k_tile_next), tBsB(_,_,_,k_pipe));
  cp_async_fence();
  --k_tile_count;
  if (k_tile_count > 0) { ++k_tile_next; }
}
```

There are no mbarriers. `cp_async_fence()` closes a group of copies, and `cp_async_wait<n>()` waits until at most $n$ groups are pending, followed by a `__syncthreads()` because each thread can only wait for its own copies. The register pipeline is primed before the main loop:

[`sgemm_sm80.cu`, lines 237–246](https://github.com/NVIDIA/cutlass/blob/c01754ffdfe8dfb16b5e26b73ffea8028f687a55/examples/cute/tutorial/sgemm_sm80.cu#L237-L246).

```cpp
// PREFETCH register pipeline
if (K_BLOCK_MAX > 1) {
  // Wait until our first prefetched tile is loaded in
  cp_async_wait<K_PIPE_MAX-2>();
  __syncthreads();

  // Prefetch the first rmem from the first k-tile
  copy(s2r_atom_a, tXsA_p(_,_,Int<0>{}), tXrA(_,_,Int<0>{}));
  copy(s2r_atom_b, tXsB_p(_,_,Int<0>{}), tXrB(_,_,Int<0>{}));
}
```

and the main loop runs the two pipelines together:

[`sgemm_sm80.cu`, lines 261–301](https://github.com/NVIDIA/cutlass/blob/c01754ffdfe8dfb16b5e26b73ffea8028f687a55/examples/cute/tutorial/sgemm_sm80.cu#L261-L301). Comments marked `>>` are added here.

```cpp
CUTE_NO_UNROLL
while (k_tile_count > -(K_PIPE_MAX-1))
{
  CUTE_UNROLL
  for (int k_block = 0; k_block < K_BLOCK_MAX; ++k_block)
  {
    if (k_block == K_BLOCK_MAX - 1)
    {
      // Slice the smem_pipe_read smem
      tXsA_p = tXsA(_,_,_,smem_pipe_read);
      tXsB_p = tXsB(_,_,_,smem_pipe_read);

      // Commit the smem for smem_pipe_read
      // >> the next shared stage is ready
      cp_async_wait<K_PIPE_MAX-2>();
      __syncthreads();
    }

    // Load A, B shmem->regs for k_block+1
    auto k_block_next = (k_block + Int<1>{}) % K_BLOCK_MAX;      // static
    // >> registers for the next k block, while this one computes
    copy(s2r_atom_a, tXsA_p(_,_,k_block_next), tXrA(_,_,k_block_next));
    copy(s2r_atom_b, tXsB_p(_,_,k_block_next), tXrB(_,_,k_block_next));
    // Copy gmem to smem before computing gemm on each k-pipe
    if (k_block == 0)
    {
      // >> the next global tile, once per k tile
      copy(copy_a, tAgA(_,_,_,k_tile_next), tAsA(_,_,_,smem_pipe_write));
      copy(copy_b, tBgB(_,_,_,k_tile_next), tBsB(_,_,_,smem_pipe_write));
      cp_async_fence();

      // Advance the gmem tile
      --k_tile_count;
      if (k_tile_count > 0) { ++k_tile_next; }

      // Advance the smem pipe
      smem_pipe_write = smem_pipe_read;
      smem_pipe_read = (smem_pipe_read == K_PIPE_MAX-1) ? 0 : smem_pipe_read+1;
    }
    // Thread-level register gemm for k_block
    // >> the multiply for this k block
    gemm(mma, tCrA(_,_,k_block), tCrB(_,_,k_block), tCrC);
  }

}
```

Within a tile, the copy of K-block $i + 1$ into registers runs alongside the multiply of K-block $i$, so the two don't depend on each other. At the last K-block, the kernel waits for the next shared stage, so that the first copy of the next tile can begin.

The example code above is from NVIDIA's [CUTLASS](https://github.com/NVIDIA/cutlass), copyright (c) 2023 - 2026 NVIDIA CORPORATION & AFFILIATES, used under its [BSD-3-Clause licence](https://github.com/VerySmallBrain/llm-systems/blob/main/LICENSE-cutlass).
