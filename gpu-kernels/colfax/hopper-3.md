# Hopper 3: persistent kernels and Stream-K

:::{admonition} Overview
:class: overview

- When the number of output tiles is just over a multiple of the number of SMs, the last wave runs mostly empty. This is wave quantization.
- A persistent kernel launches one CTA per SM, and a tile scheduler inside the kernel hands each CTA its work. Changing the scheduler changes how the work is cut up.
- Stream-K gives every SM the same amount of work by splitting some tiles along K, at the cost of combining the partial results through global memory.
:::

This page follows the structure of Colfax Research's [persistent kernels and Stream-K tutorial](https://research.colfax-intl.com/cutlass-tutorial-persistent-kernels-and-stream-k/), in new words. The article uses its own scheduler code and, in its appendix, CUTLASS's GEMM API on Hopper. NVIDIA's closest file is [`blackwell_gemm_streamk.cu`](https://github.com/NVIDIA/cutlass/blob/c01754ffdfe8dfb16b5e26b73ffea8028f687a55/examples/74_blackwell_gemm_streamk/blackwell_gemm_streamk.cu), example 74, which uses the same API and scheduler on Blackwell. For the persistent loop itself, [`dense_gemm_persistent.py`](https://github.com/NVIDIA/cutlass/blob/c01754ffdfe8dfb16b5e26b73ffea8028f687a55/examples/python/CuTeDSL/cute/hopper/kernel/dense_gemm/dense_gemm_persistent.py) from Hopper 2 shows it in a few lines. Both are at CUTLASS commit `c01754f`. The diagrams are drawn for this page.

**The running example.** A toy GPU with 4 SMs, and a GEMM cut into 9 output tiles, as in the Stream-K paper's own illustration. Where real numbers are needed: an H100 PCIe, with 114 SMs.

## 1. Wave quantization

Parts 1 and 2 looked inside one CTA. This part looks at the whole grid, where two kinds of improvement are possible. One is getting more operand reads to hit in L2, through the order in which tiles are visited and through clusters, which is left to the appendix. The other is spreading the work evenly over the SMs, which is what Stream-K is for. Stream-K also helps when M and N are small and K is large, so there are few tiles but each is long.

The SMs work independently, and an SM that finishes early just waits. The usual GEMM splits C into equal tiles of $b_M \times b_N$ and gives each tile to a CTA. If there are more tiles than SMs, they run in **waves**: in one wave, every SM does one tile.

With 10 tiles on 4 SMs, there are two full waves and a third in which only 2 SMs work:

![Ten tiles on four SMs: two full waves, then a third wave with two SMs idle](hopper-3/waves.svg)

The number of waves is

$$
\text{waves} = \left\lceil \frac{(M / b_M)(N / b_N)}{\text{number of SMs}} \right\rceil,
$$

and the time follows the waves, not the tiles. On an H100 PCIe, 115 tiles take 2 waves, the same as 228, so the 115th tile almost halves the utilisation. The article measured this with $M = 1024$, $K = 4096$ and N stepped by $b_N = 192$: the TFLOP/s drop sharply each time the tile count passes a multiple of 114, and the run time is flat between those points and jumps at them. The drops get smaller as the number of waves grows, but bigger GPUs, with more SMs, have fewer waves for the same problem.

### 1.1 Persistent kernels

An ordinary kernel launches one CTA per tile, so the grid grows with the problem, and each CTA does one tile and exits. That leaves no room for anything cleverer than one tile per CTA.

A persistent kernel launches a fixed grid, usually one CTA per SM, with the SM count from `cudaDevAttrMultiProcessorCount`. Each CTA stays on its SM and works through tiles until none are left. What it works on next comes from a **tile scheduler**, an iterator that gives each CTA its next tile and says when to stop. Swapping the scheduler is how Stream-K and the other strategies below are put in.

In `dense_gemm_persistent.py` the grid comes from the scheduler:

[`dense_gemm_persistent.py`, lines 1179–1193](https://github.com/NVIDIA/cutlass/blob/c01754ffdfe8dfb16b5e26b73ffea8028f687a55/examples/python/CuTeDSL/cute/hopper/kernel/dense_gemm/dense_gemm_persistent.py#L1179-L1193).

```py
c_shape = cute.slice_(tile_shape_mnk, (None, None, 0))
gc = cute.zipped_divide(c, tiler=c_shape)
num_ctas_mnl = gc[(0, (None, None, None))].shape
cluster_shape_mnl = (*cluster_shape_mn, 1)

tile_sched_params = utils.PersistentTileSchedulerParams(
    num_ctas_mnl,
    cluster_shape_mnl,
    swizzle_size,
    raster_along_m,
)
grid = utils.StaticPersistentTileScheduler.get_grid_shape(
    tile_sched_params, max_active_clusters
)
return tile_sched_params, grid
```

and each warp role runs the same loop over its tiles:

[`dense_gemm_persistent.py`, lines 726–729](https://github.com/NVIDIA/cutlass/blob/c01754ffdfe8dfb16b5e26b73ffea8028f687a55/examples/python/CuTeDSL/cute/hopper/kernel/dense_gemm/dense_gemm_persistent.py#L726-L729).

```py
tile_sched = utils.StaticPersistentTileScheduler.create(
    tile_sched_params, cute.arch.block_idx(), cute.arch.grid_dim()
)
work_tile = tile_sched.initial_work_tile_info()
```

[`dense_gemm_persistent.py`, lines 735–738](https://github.com/NVIDIA/cutlass/blob/c01754ffdfe8dfb16b5e26b73ffea8028f687a55/examples/python/CuTeDSL/cute/hopper/kernel/dense_gemm/dense_gemm_persistent.py#L735-L738).

```py
while work_tile.is_valid_tile:
    tile_coord_mnl = work_tile.tile_idx
    tAgA_mkl = tAgA[(None, tile_coord_mnl[0], None, tile_coord_mnl[2])]
    tBgB_nkl = tBgB[(None, tile_coord_mnl[1], None, tile_coord_mnl[2])]
```

[`dense_gemm_persistent.py`, lines 776–777](https://github.com/NVIDIA/cutlass/blob/c01754ffdfe8dfb16b5e26b73ffea8028f687a55/examples/python/CuTeDSL/cute/hopper/kernel/dense_gemm/dense_gemm_persistent.py#L776-L777).

```py
tile_sched.advance_to_next_work()
work_tile = tile_sched.get_current_work()
```

:::{admonition} My question
:class: my-q

**In a persistent GEMM scheduler, how does each CTA know which worktile to process if it does not know which other CTAs have already executed?**

From its own fixed index. Each CTA starts at `current_work_idx = blockIdx.x` and after every tile adds `gridDim.x`, so it never needs to know what the others have done.

With `gridDim.x = 4`, CTA 0 does `0, 4, 8, ...`, CTA 1 does `1, 5, 9, ...`, and so on. `blockIdx.x` names the **CTA** and `current_work_idx` its **current tile**. The order the hardware runs the CTAs in doesn't matter: CTA 3 may start before CTA 0, but it still begins with tile 3. `advance_to_next_work()` in the excerpt above does the same step inside NVIDIA's scheduler.
:::

## 2. Fighting wave quantization

### 2.1 Data parallel

The simplest schedule splits C evenly along M and N and hands the tiles out in turn. In a persistent kernel this is the same as launching one CTA per tile, except that the order is guaranteed.

With 9 tiles on 4 SMs, it takes 3 waves, the last with one SM busy. The SMs do 9 tiles' work in 3 waves' time, $2.25 / 3 = 75\%$.

Halving $b_N$ gives 18 tiles, which take 5 waves, the last with 2 SMs busy: $4.5 / 5 = 90\%$. If a small tile took exactly half as long as a large one, that would take 83% of the time. In practice it doesn't, because smaller tiles are less efficient:

- **Arithmetic intensity drops.** A $128 \times 128 \times 128$ tile does about 85.3 operations per element moved to or from global memory, counting A, B and C. A $128 \times 64 \times 128$ tile does 64.
- **Each warp has fewer instructions** to hide latency behind.
- **The MMA atom sets a minimum.** A tile can't be smaller than the instruction's shape.

:::{admonition} My question
:class: my-q

**How can the main GEMM tiling parameters $bM,bN,bK$ be constrained systematically from GPU hardware resources?**

Work down from the SM count and the waves you want to $b_M \times b_N$, bound it by registers and by the WGMMA shapes, then choose $b_K$ against shared memory. Whichever of registers and shared memory runs out first decides how many CTAs fit on an SM.

1. **Waves give the output area.** With `S` SMs and `W` waves, aim for about `S × W` CTAs. Each owns a `bM × bN` region of C, so `bM × bN ≈ (M × N) / (S × W)`. That is the output area per CTA, not its thread count or exact shape.
2. **Registers bound the area.** The CTA keeps all `bM × bN` accumulators while it walks K, so register use grows roughly with `bM × bN`, plus registers for addresses, pipeline state and temporaries. For a given number of CTAs per SM, the register file sets an upper limit on `bM × bN`.
3. **The WGMMA atom sets the shape.** `bM` and `bN` have to fit the WGMMA shapes and the warpgroup layout. The number of warpgroups then gives the thread count, 128 per warpgroup. So **output elements and threads are separate**: `bM × bN` is the region the CTA owns, and its accumulators are spread over the threads.
4. **Waves trade against efficiency.** Smaller tiles mean more CTAs and more waves, but less arithmetic intensity. A `bM × bN × bK` step does `2 × bM × bN × bK` operations and moves data proportional to `bM × bK + bN × bK + bM × bN`, so `AI = (2 × bM × bN × bK) / (bM × bK + bN × bK + bM × bN)` operations per element, times an element-size factor for FLOPs per byte. Small tiles give less reuse and shorter instruction streams. Large tiles give more of both but fewer CTAs.
5. **`bK` is chosen separately.** It doesn't change the output region or add accumulators: the CTA keeps adding into the same registers as it moves through K. Each step stages a `bM × bK` tile of A and a `bK × bN` tile of B, so `bK` is limited by the WGMMA K step, shared memory, and the number of stages. That gives a second constraint, alongside the first: `registers per CTA × resident CTAs ≤ registers per SM` and `SMEM per CTA × resident CTAs ≤ SMEM per SM`.

The two resources meet through **residency**. A tile might use few enough registers for two CTAs per SM but so much shared memory that only one fits, or the other way round. The tighter one is the limit.
:::

![Nine tiles on four SMs take three waves; eighteen half-width tiles take five, with less idle time but less work per tile](hopper-3/data-parallel.svg)

So the right tile size has to be found by trying, for instance with the CUTLASS profiler.

### 2.2 Split-K

Split-K cuts every tile along K into a fixed number of pieces, each a work unit of its own. It helps most when K is large. The pieces of one tile have to be added together: each CTA writes its partial sum to a workspace in global memory, the CTAs take turns through barriers, and the last one adds everything up and runs the epilogue. That turn-taking is called a turnstile reduction.

![One tile split in two along K: each CTA computes a partial sum, the first writes it to the workspace, the second waits, adds and runs the epilogue](hopper-3/split-k.svg)

The number of splits is a trade-off:

- more splits reduce the quantization
- but each piece has a shorter K, so less computation per byte loaded
- and fewer instructions per CTA to hide latency
- and more synchronisation and reduction

### 2.3 Stream-K

Stream-K keeps one persistent CTA per SM and gives each the same share of the total work, a fractional number of tiles. Tiles that are split are split along K. With 9 tiles on 4 SMs, each SM does $9/4 = 2.25$ tiles:

| SM | Work |
|---|---|
| 0 | tile 0, tile 1, and the first quarter of tile 2 |
| 1 | the rest of tile 2, tile 3, and the first half of tile 4 |
| 2 | the rest of tile 4, tile 5, and the first three quarters of tile 6 |
| 3 | the rest of tile 6, tile 7 and tile 8 |

![Stream-K: nine tiles spread over four SMs as 2.25 tiles each, with tiles 2, 4 and 6 split along K between neighbouring SMs](hopper-3/stream-k.svg)

That takes about 2.25 units of time instead of 3, plus the cost of combining the split tiles. Stream-K has three things going for it:

- it removes quantization
- most tiles stay large and efficient
- the first piece of a split tile is often finished long before the last, so the CTA that runs the epilogue rarely has to wait

The price is the extra global memory traffic for the partial results.

### 2.4 Hybrid Stream-K

The tiles running at the same time often share operands. When tiles in one wave use the same tile of A or B, the second read hits in L2, as long as the reads happen close together. Stream-K spoils that: each SM is at a different K offset at any moment, so the reads drift apart and L2 hits become rare.

![Data reuse in a wave: tiles running at the same time read the same tiles of A and B, so L2 serves the repeats](hopper-3/reuse.svg)

The hybrid uses Stream-K only where it is needed. Most of the tiles are done data-parallel, in full waves, and only enough for one or two waves at the end are spread Stream-K style, with no SM getting more than 2 partial tiles. The rest of the whole tiles are divided evenly. In the data-parallel part, tiles that run together share operands again.

## 3. The tile scheduler

Tile schedulers appear throughout CUTLASS and in FlashAttention-3. A scheduler has three jobs.

1. **Decide the grid.** For a persistent kernel, the number of SMs. Otherwise, the number of tiles.
2. **Run the loop over work.** The body of the loop is the mainloop and the epilogue for one unit of work. Each unit is four numbers: `m_block`, `n_block`, `k_block_start` and `k_block_stop`. The simplest version keeps a linear tile index that starts at `blockIdx.x` and goes up by `gridDim.x`, valid while it is in range.
3. **For schedules that reduce,** allocate the workspace in global memory for partial sums and barriers before launch, mark each unit as a whole tile or a part, and give one CTA per tile the epilogue.

:::{admonition} My question
:class: my-q

**In Stream-K, is workspace—including both accumulator/reduction storage and synchronization state—reserved for every output tile, or only for tiles that actually participate in Stream-K splitting?**

Only for the tiles that are split. CUTLASS knows when the scheduler is initialised which tiles are Stream-K tiles, so the workspace is sized for that part of the problem, not for every output tile.

The workspace holds both the **reduction storage** for partial accumulators passed between CTAs and the **barrier state** that says when they may be combined. Tiles that aren't split need neither.
:::

CUTLASS's own schedulers add control over launch order, a heuristic for falling back from Stream-K, and support for clusters. The article's sample code has three: a non-persistent one, a persistent data-parallel one, and a partial version of the hybrid.

In the article's measurements, Stream-K helps when the last wave is nearly empty, but loses ground as that wave fills. A simple heuristic, data-parallel once the last wave is at least half full, follows the better of the two.

## 4. Conclusion

Wave quantization costs real time even in a well-pipelined kernel. A persistent kernel with a tile scheduler can deal with it, and Stream-K does so while keeping the large, efficient tiles. This closes the article's three-part series on Hopper GEMM.

## Appendix: Stream-K in CUTLASS

### A.1 Using it through the GEMM API

CUTLASS 3.x builds a GEMM from three parts: an epilogue, a mainloop and a kernel, with the first two made by `CollectiveBuilder`. The article follows example 48 on Hopper. Example 74 does the same on Blackwell:

[`blackwell_gemm_streamk.cu`, lines 133–170](https://github.com/NVIDIA/cutlass/blob/c01754ffdfe8dfb16b5e26b73ffea8028f687a55/examples/74_blackwell_gemm_streamk/blackwell_gemm_streamk.cu#L133-L170). Comments marked `>>` are added here.

```cpp
// MMA and Cluster Tile Shapes
// Shape of the tile computed by tcgen05 MMA, could be across 2 SMs if Cluster Shape % 2 == 0
// >> an MMA tile across 2 SMs
using MmaTileShape_MNK = Shape<_256,_128,_64>;
// Shape of the cluster set to <int,int,_1> to indicate dynamic cluster shape
using ClusterShape_MNK = Shape<int,int,_1>;
// When dynamic cluster is used, KernelScheduleAuto always selects mainloop dispatch policy that
// lowers to tcgen05 MMA cta_group = 1 as we don't know if the dynamic cluster M dimension will be a multiple of 2
// To use tcgen05 MMA cta_group = 2, users must explicitly use 2sm builder schedules
// >> the 2-SM warp-specialized schedule
using KernelSchedule = cutlass::gemm::KernelTmaWarpSpecialized2SmSm100;
using EpilogueSchedule = cutlass::epilogue::TmaWarpSpecialized2Sm;

using CollectiveEpilogue = typename cutlass::epilogue::collective::CollectiveBuilder<
    ArchTag, OperatorClass,
    MmaTileShape_MNK, ClusterShape_MNK,
    // >> the builder picks the epilogue tile
    cutlass::epilogue::collective::EpilogueTileAuto,
    ElementAccumulator, ElementAccumulator,
    ElementC, LayoutC, AlignmentC,
    ElementC, LayoutC, AlignmentC,
    cutlass::epilogue::collective::EpilogueScheduleAuto
  >::CollectiveOp;

using CollectiveMainloop = typename cutlass::gemm::collective::CollectiveBuilder<
    ArchTag, OperatorClass,
    ElementA, LayoutA, AlignmentA,
    ElementB, LayoutB, AlignmentB,
    ElementAccumulator,
    MmaTileShape_MNK, ClusterShape_MNK,
    // >> stages chosen to fill what the epilogue leaves of shared memory
    cutlass::gemm::collective::StageCountAutoCarveout<static_cast<int>(sizeof(typename CollectiveEpilogue::SharedStorage))>,
    KernelSchedule
  >::CollectiveOp;
using GemmKernel = cutlass::gemm::kernel::GemmUniversal<
    Shape<int,int,int, int>, // Indicates ProblemShape
    CollectiveMainloop,
    CollectiveEpilogue,
    // >> the one change from an ordinary GEMM
    cutlass::gemm::StreamKScheduler // <--- Change needed to enable the stream-K scheduler
>;

using Gemm = cutlass::gemm::device::GemmUniversalAdapter<GemmKernel>;
```

Stream-K is selected by one template argument, `cutlass::gemm::StreamKScheduler`, in `GemmUniversal`. Only some kernel schedules support it. On Hopper, the article uses `TmaWarpSpecializedCooperative` for both the mainloop and the epilogue. On Blackwell, example 74 uses the 2-SM warp-specialized schedules.

The scheduler takes arguments at run time: the number of splits, the swizzle, the raster order and the decomposition mode.

[`blackwell_gemm_streamk.cu`, lines 413–429](https://github.com/NVIDIA/cutlass/blob/c01754ffdfe8dfb16b5e26b73ffea8028f687a55/examples/74_blackwell_gemm_streamk/blackwell_gemm_streamk.cu#L413-L429).

```cpp
typename Gemm::Arguments args_from_options(const Options &options) {
  typename Gemm::Arguments arguments{
    cutlass::gemm::GemmUniversalMode::kGemm,
    {options.m, options.n, options.k, 1},
    {block_A.get(), stride_A, block_B.get(), stride_B},
    {{options.alpha, options.beta}, block_C.get(), stride_C, block_D.get(), stride_D}
  };

  arguments.hw_info.cluster_shape = dim3(options.cluster_m, options.cluster_n, 1);
  arguments.hw_info.cluster_shape_fallback = dim3(options.cluster_m, options.cluster_n, 1);

  arguments.scheduler.splits = options.splits;
  arguments.scheduler.decomposition_mode = options.decomposition_mode;
  arguments.scheduler.reduction_mode = options.reduction_mode;

  return arguments;
}
```

The decomposition mode is one of `DataParallel`, `SplitK`, `StreamK` and `Heuristic`. Heuristic is the default, and the article advises keeping it. The enum is reached through `PersistentTileSchedulerSm90StreamKParams`, the Hopper name, even in the Blackwell example:

[`blackwell_gemm_streamk.cu`, lines 220–224](https://github.com/NVIDIA/cutlass/blob/c01754ffdfe8dfb16b5e26b73ffea8028f687a55/examples/74_blackwell_gemm_streamk/blackwell_gemm_streamk.cu#L220-L224).

```cpp
using DecompositionMode = cutlass::gemm::kernel::detail::PersistentTileSchedulerSm90StreamKParams::DecompositionMode;
using ReductionMode = cutlass::gemm::kernel::detail::PersistentTileSchedulerSm90StreamKParams::ReductionMode;
DecompositionMode decomposition_mode;
ReductionMode reduction_mode;
int splits;
```

The kernel is then run in five steps:

[`blackwell_gemm_streamk.cu`, lines 469–487](https://github.com/NVIDIA/cutlass/blob/c01754ffdfe8dfb16b5e26b73ffea8028f687a55/examples/74_blackwell_gemm_streamk/blackwell_gemm_streamk.cu#L469-L487).

```cpp
Gemm gemm;

// Create a structure of gemm kernel arguments suitable for invoking an instance of Gemm
auto arguments = args_from_options(options);

// Using the arguments, query for extra workspace required for matrix multiplication computation
size_t workspace_size = Gemm::get_workspace_size(arguments);

// Allocate workspace memory
cutlass::device_memory::allocation<uint8_t> workspace(workspace_size);

// Check if the problem size is supported or not
CUTLASS_CHECK(gemm.can_implement(arguments));

// Initialize CUTLASS kernel with arguments and workspace pointer
CUTLASS_CHECK(gemm.initialize(arguments, workspace.get()));

// Correctness / Warmup iteration
CUTLASS_CHECK(gemm.run());
```

### A.2 How the modes compare

The article ran the modes on an H100 PCIe with $M = 1024$, N stepped by tile widths, and several values of K.

- **DataParallel** drops at every wave boundary. It is as good as anything when the last wave is nearly full and worst when it is nearly empty. The effect is largest when there are few waves.
- **Split-K** with 2 splits shows the same pattern at twice the frequency, but the reduction usually costs more than it saves. It helps only when there are very few tiles.
- **Stream-K** shows no quantization. It matches or beats Split-K, and beats DataParallel for larger K when the last wave is nearly empty.
- At $N = 7296$ the tiles divide evenly into waves, so DataParallel and Stream-K tie: nothing needs to be reduced.
- **Heuristic** chose DataParallel when quantization was low and Stream-K when it was high, and was close to the best of the two throughout.

### A.3 What CUTLASS does inside

As of CUTLASS 3.6, which the article describes:

- **Schedule.** The hybrid of section 2.4: at most two waves' worth of work goes to Stream-K, and the rest runs data-parallel, which keeps L2 reuse.
- **Reduction.** By default, the turnstile: the first CTA writes its partial sum, each next one waits its turn, adds and passes it on, and the last adds from the workspace and runs the epilogue. `ReductionMode::Nondeterministic` lets all but the first add atomically without waiting. The result can vary from run to run, because floating-point addition is not associative. Example 74's header describes both modes the same way:

[`blackwell_gemm_streamk.cu`, lines 46–57](https://github.com/NVIDIA/cutlass/blob/c01754ffdfe8dfb16b5e26b73ffea8028f687a55/examples/74_blackwell_gemm_streamk/blackwell_gemm_streamk.cu#L46-L57).

```cpp
Additionally, the Stream-K scheduler supports two different means of performing reductions for
decomposition modes that require reduction (SplitK, StreamK, and Heuristic):
  * Deterministic: Participating CTAs perform reduction in a turnstile fashion in order of the K mode
                   covered by each CTA. This requires a lock to be held exclusively by the CTA that is
                   currently accumulating.
  * Nondeterministic: Participating CTAs perform reduction atomically to the same workspace (mostly) without locking.
                      Locks are used only to wait for the first CTA to write its partial values (to initialize the
                      workspace), and for all but the final CTA to have accumulated (so that the final CTA can load
                      the accumulated value and accumulate it into registers on top of which the epilogue will
                      be performed). Due to the nondeterminsitic ordering of accumulation, deterministic numeric
                      behavior cannot be guaranteed with this mode (e.g., floating-point rounding error will depend
                      on the order of accumulation)
```

:::{admonition} My question
:class: my-q

**How do the Stream-K scheduler and its workspace coordinate partial-K work across CTAs?**

The scheduler decides which CTA does which K range. The workspace in global memory carries the partial sums between CTAs, and its barrier counts how far along K the reduction has got.

Each CTA's work unit names an `(M, N)` tile and a range of its K iterations, with values such as `K_idx` and `k_tile_count`. For deterministic reduction, the workspace holds **partial accumulators** and **barrier state** for each split tile.

Take three CTAs on one tile: A with `K_idx = 0, k_tile_count = 5`, B with `K_idx = 5, k_tile_count = 3`, and C with `K_idx = 8, k_tile_count = 4`.

1. A computes its partial sum, writes it to the workspace, and moves the tile's barrier from `0` to `5`: K tiles `[0,5)` are in.
2. B can compute its partial sum at any time, but before adding it in, it waits until the **barrier equals its `K_idx`**, 5. Then it adds its sum to the stored one and moves the barrier on by its `k_tile_count`, from 5 to 8.
3. C waits for the barrier to reach its `K_idx = 8`. As the last contributor, it adds the stored sum to its own and runs the epilogue.

Updating the barrier doesn't wake a particular CTA. It makes the next K range eligible, and the CTA that owns it proceeds once it sees the barrier at its `K_idx`.
:::

- **Decomposition heuristic.** Any `splits` other than 1 forces Split-K. Heuristic falls back to DataParallel when there is no quantization or the last wave is at least half full, and to Split-K when the Stream-K CTAs divide the Stream-K tiles evenly.
- **Rasterization.** `RasterOrderOptions::AlongM`, `AlongN` and `Heuristic` set the order in which tiles are launched. Going along the shorter dimension is usually better. With $M < N$ and 6 SMs, going along the shorter side can halve the operand loads from HBM in the first wave, from 12 to 6, if the data fits in L2.
- **Swizzle.** A swizzle of 1, 2, 4 or 8, up to `max_swizzle_size`, visits tiles in small blocks instead of long lines. In the article's example a wave loads 5 operand tiles with swizzle 2 against 7 with swizzle 1, 30 against 42 over 6 waves. It helps when the number of tiles along M is more than the number of SMs divided by the swizzle: with 114 SMs, more than 57, 31 or 15 for swizzles 2, 4 and 8.
- **Clusters.** With clusters, the output is cut into cluster-sized blocks of tiles, and Stream-K work is grouped so that the CTAs of a cluster work at the same K offset at the same time, which keeps multicast possible. The user only gives the cluster shape.

:::{admonition} My question
:class: my-q

**Rasterization and TMA multicast both exploit GEMM operand reuse. How do they differ, and why is K-skew more problematic for multicast than for rasterization-based L2 reuse?**

Rasterization relies on L2 catching nearby requests, so CTAs can be at somewhat different K positions. Multicast shares one TMA load, so the CTAs must want the same tile at the same moment, which means being at the same K step.

Both use the same reuse: tiles with the same M coordinate share A, and tiles with the same N coordinate share B.

**Rasterization gets it indirectly, through L2.** It schedules related tiles close together in time, so if CTA0 fetches a tile from HBM, CTA1's later request for the same tile may come from L2. Exact K agreement isn't needed: some skew is fine as long as the tile is still in L2.

**Multicast gets it directly, within a cluster.** One TMA transaction writes a shared operand tile into several CTAs' shared memory. For that one transaction, the CTAs only have to agree on the **current K tile**. Two same-M CTAs both at `BK4` need `A[M0,BK4]` and can share it. If one is at `BK7`, they need different tiles and can't.

One transaction needs only the current K step to match, but **staying aligned across the whole K range gets the most out of multicast**. Two same-M CTAs moving together through `BK0 → BK1 → BK2 → BK3` need the same `A[M0,BK_i]` at every step, so A can be multicast every time. Same-N CTAs can share `B[BK_i,N0]` the same way. Skew breaks this at every step where their K positions differ.
:::

:::{admonition} My question
:class: my-q

**In a tiled GEMM, how can full K alignment between CTAs be visualized from the output matrix, and why does it maximize TMA multicast reuse?**

Picture two tiles of C in the same row, or the same column, whose CTAs step through K together. Their positions in C say which operand they share, and moving in step makes it the same tile at every iteration.

Each tile `C[M_i,N_j]` adds up `A[M_i,K_k] × B[K_k,N_j]` over its `BK` iterations. Tiles in the same row share M and so reuse A. Tiles in the same column share N and so reuse B.

Take `C[M0,N0]` and `C[M0,N1]`. If both CTAs go through `BK0 → BK1 → BK2 → BK3` together, each step needs the same A tile, first `A[M0,BK0]`, then `A[M0,BK1]`, and so on, and multicast can deliver it to both every time. Same-column tiles do the same with `B[BK_i,N0]`.
:::

![Raster order and swizzle: visiting tiles in blocks of two instead of along a line, so a wave reads fewer tiles of A and B](hopper-3/raster.svg)

`dense_gemm_persistent.py` exposes the same two knobs, `swizzle_size` and `raster_along_m`, which go into its `PersistentTileSchedulerParams` in the grid excerpt in section 1.1.

The example code above is from NVIDIA's [CUTLASS](https://github.com/NVIDIA/cutlass), copyright (c) 2025 - 2026 NVIDIA CORPORATION & AFFILIATES, used under its [BSD-3-Clause licence](https://github.com/VerySmallBrain/llm-systems/blob/main/LICENSE-cutlass).
