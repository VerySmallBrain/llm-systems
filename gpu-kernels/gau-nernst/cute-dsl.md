# Beside NVIDIA's CuTe DSL

:::{admonition} Overview
:class: overview

- The same BF16 matrix multiplication for a B200, written twice: gau-nernst's `matmul_v6.cu` spells out every Blackwell instruction in CUDA and inline PTX, and NVIDIA's CuTe DSL example `dense_gemm_persistent.py` asks a library for each piece. Colfax's articles explain what both are doing, for most of the stages.
- Given gau-nernst's tile, pair of CTAs and direct stores, NVIDIA's kernel compiles to the same multiply instruction with the same instruction descriptor, the same 7 input stages and the same two accumulators, guarded by the same 18 barriers at the same places in shared memory.
- They differ most in the epilogue: how much of an accumulator is read at a time, and when it is given back. They also walk the output tiles in different directions, and one option in a newer copy of NVIDIA's file removes that difference.
- NVIDIA's kernel gives an accumulator back without waiting for its last read to finish. NVIDIA's own manual says that it must wait, so that is a bug, in [a box in stage 5](#5-hand-over-an-accumulator).
:::

This page pairs two representations of one kernel. **Representation 1** is gau-nernst's [`matmul_v6.cu`](https://github.com/gau-nernst/learn-cuda/blob/3b90ac9b3f624bdf1f6f78d02dcd533675d36573/02e_matmul_sm100/matmul_v6.cu) at learn-cuda commit `3b90ac9`, the last version in [tcgen05 for dummies](https://gau-nernst.github.io/tcgen05/). It is taken as working, as the article reports. Its repository has no licence, so its code is described and linked here, never quoted. **Representation 2** is NVIDIA's [`dense_gemm_persistent.py`](https://github.com/NVIDIA/cutlass/blob/3476ddb7bd6ca4161a0169103ceaa20ce0eb891f/examples/python/CuTeDSL/blackwell/dense_gemm_persistent.py) at CUTLASS commit `3476ddb`, written in the CuTe DSL. It is the file taken apart on the pages before this one, from {doc}`Sizes and buffers <sizes>` to {doc}`Pipelines <pipelines>`, so this page doesn't explain the DSL again: it sets each piece beside gau-nernst's. **The description** is Colfax Research's articles, in new words, with links to the pages of this course that follow each one.

Comments marked `>>` are added here.

## Which Colfax article explains which stage

No Colfax article walks through either kernel from start to end. The closest is Cluster Launch Control. Its example is the dynamic version of NVIDIA's file, with the same roles on the same warps and one more warp for the scheduler, and its benchmark runs `dense_gemm_persistent.py` itself, with the 256 × 256 pair tile of this page but FP8 inputs, an FP32 output and TMA stores. What the article explains, though, is how tiles are handed out. Most of the other stages are covered by an article about one topic, on a smaller kernel of its own:

| Stage | Colfax article | Its code | Course page |
|---|---|---|---|
| 1. Tensor memory | [Blackwell 1: Tensor Memory](https://research.colfax-intl.com/cutlass-tutorial-writing-gemm-kernels-using-tensor-memory-for-nvidia-blackwell-gpus/) | C++ CuTe | {doc}`Blackwell 1 <../colfax/blackwell-1>` |
| 2. Loading A and B | [TMA](https://research.colfax-intl.com/tutorial-hopper-tma/), on Hopper, for the copy; [Blackwell 2: clusters](https://research.colfax-intl.com/cutlass-tutorial-gemm-with-thread-block-clusters-on-nvidia-blackwell-gpus/) for the pair | C++ CuTe | {doc}`TMA <../colfax/tma>`, {doc}`Blackwell 2 <../colfax/blackwell-2>` |
| 3. Full and empty stages | [Pipelining](https://research.colfax-intl.com/cutlass-tutorial-design-of-a-gemm-kernel/), on Hopper | C++ CuTe | {doc}`Hopper 2 <../colfax/hopper-2>` |
| 4. The multiply | Blackwell 1 for the instruction, Blackwell 2 for the pair | C++ CuTe | the same two pages |
| 5. Two accumulators | none, apart from two sentences | — | — |
| 6. The epilogue | Blackwell 1, as far as registers | C++ CuTe | {doc}`Blackwell 1 <../colfax/blackwell-1>` |
| 7. The persistent loop and the tile order | [Cluster Launch Control](https://research.colfax-intl.com/dynamic-persistent-tile-scheduling-with-cluster-launch-control-clc-on-nvidia-blackwell-gpus/) for the loop; [Persistent kernels and Stream-K](https://research.colfax-intl.com/cutlass-tutorial-persistent-kernels-and-stream-k/), on Hopper, for the order | the CuTe DSL; C++ | {doc}`Cluster Launch Control <../colfax/cluster-launch-control>`, {doc}`Hopper 3 <../colfax/hopper-3>` |
| 8. The end of the kernel | Blackwell 1, for one CTA | C++ CuTe | {doc}`Blackwell 1 <../colfax/blackwell-1>` |

Four things that both kernels do, or that only one of them does, are explained in no Colfax article:

- **The hand-over of two accumulators** between the MMA warp and the epilogue warps (stage 5).
- **The direct store to global memory**, and what it costs in registers (stage 6).
- **The `tcgen05` fence and `tcgen05.wait::ld`**, which gau-nernst's kernel has and NVIDIA's compiled one doesn't (stages 3, 5 and 6).
- **Freeing tensor memory for a pair** (stage 8).

The last two are explained in [NVIDIA's PTX manual](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#tcgen05-memory-consistency-model), so there this page goes by the manual, in version 9.5.

## The settings that make them the same kernel

NVIDIA's example is a general kernel with options. gau-nernst's is one fixed kernel. These options turn the first into the second:

```bash
# >> NVIDIA's example with matmul_v6.cu's sizes, types and layouts
python dense_gemm_persistent.py --mnkl 4096,4096,4096,1 \
  --ab_dtype BFloat16 --c_dtype BFloat16 --acc_dtype Float32 \
  --a_major k --b_major k --c_major n \
  --mma_tiler_mn 256,256 --cluster_shape_mn 2,1 --use_2cta_instrs
```

- **A 256 × 256 multiply for a pair.** `--use_2cta_instrs` turns on the pair instructions, and the 2 × 1 cluster is one pair, as in gau-nernst's.
- **BF16 in and out, FP32 in between**, as in gau-nernst's. On Blackwell FP16 and BF16 share the instruction kind `f16`, and the instruction descriptor says which of the two it is.
- **No `--use_tma_store`.** It is a switch, so leaving it out is what selects direct stores: each epilogue thread writes its own row of C to global memory. With it on, C would take four stages of shared memory, and 6 input stages would fit in place of 7.

CUTLASS has a second candidate, the tutorial [`fp16_gemm_3.py`](https://github.com/NVIDIA/cutlass/blob/c01754ffdfe8dfb16b5e26b73ffea8028f687a55/examples/python/CuTeDSL/cute/blackwell/tutorial/tutorial_gemm/fp16_gemm_3.py). It has the pair tile, the six warps and the two accumulators too, but FP16, 6 input stages and TMA stores are fixed in the file.

With these settings NVIDIA's kernel was compiled here without a GPU, and its PTX read. `matmul_v6.cu` was compiled with nvcc 13.5. The two right-hand columns are what the compilers produced, or sizes that the kernels work out:

| | `matmul_v6.cu` | `dense_gemm_persistent.py` |
|---|---|---|
| Threads | 192: 6 warps | 192: 6 warps (`.reqntid 192`) |
| Warps | 0 TMA, 1 MMA, 2–5 epilogue | 0–3 epilogue, 4 MMA, 5 TMA |
| Tile per pair, per CTA | 256 × 256 × 64, 128 × 256 × 64 | `mma_tiler = (256, 256, 64)`, `cta_tile_shape_mnk = (128, 256, 64)` |
| Multiply | `tcgen05.mma.cta_group::2.kind::f16` | `tcgen05.mma.cta_group::2.kind::f16.collector::a::discard` |
| Multiplies per K step | 4, each K = 16 | 4, each K = 16 |
| Instruction descriptor | `0x10400490` | `0x10400490` |
| Input stages | 7 | 7 |
| Bytes per stage, in the pair | 65,536 | `num_tma_load_bytes = 65536` |
| Shared memory asked for | 229,376 bytes for the stages. The barriers are declared separately, in another 1,024 | 229,632 bytes: 256 for the barriers, 229,376 for the stages |
| Tensor memory | all 512 columns, `cta_group::2` | the same |
| Accumulators | two, the second at column 256 | the same |
| C | straight from registers to global memory | the same |
| Registers per thread, from `ptxas` | 40, none spilled | 225, and 184 bytes spilled |
| Launched | 148 CTAs, written in the code | as many clusters as the GPU reports can run at once |
| Tile order | along N first | along M first |

The warp numbers are only names, apart from which quarter of tensor memory each warp can read (stage 6). The longer name of the multiply changes nothing: two small PTX files that differ only in `.collector::a::discard` assemble to the same machine code.

## How each stage is laid out

This page follows the {doc}`method of the nano-vLLM course <../../nano-vllm/methodology>`, changed for two representations of one kernel. Each stage opens with the question it answers. An **In and out** table then gives, for both representations, what the stage receives, what it produces, where that lives and in what layout, and what has to happen before it can start. Both columns should agree on everything but the names. Where they don't, **Where they differ** says so.

## The running example

Every In and out table follows the same piece of work, with $M = N = K = 4096$ as in the article:

- **Pair 0, CTA rank 1:** the second CTA of the first pair. In both kernels the pair's first tile is rows 0 to 255 and columns 0 to 255 of C, and rank 1 has rows 128 to 255 of it.
- **K step 1:** K = 64 to 127. It lands in **stage 1** in both, because K step 0 of the first tile went to stage 0.
- **Row 165 of C:** lane 37 of this CTA's tensor memory. It is read by thread 37 in NVIDIA's kernel and by thread 165 in gau-nernst's, whose epilogue sits in warps 2 to 5. That its number equals the row is a coincidence of this CTA.

The kernels part ways at the second tile. gau-nernst's pair 0 goes on to pair tile (4, 10) and NVIDIA's to (10, 4).

## 1. Set up the barriers and tensor memory

:::{admonition} Question
:class: question

What has to exist in both CTAs of a pair before any data moves, and how does each part of the kernel know that it does?
:::

**In and out.**

| | `matmul_v6.cu` | `dense_gemm_persistent.py` |
|---|---|---|
| In | 512 free columns of tensor memory in each SM, and shared memory with nothing in it | the same |
| Out: barriers | 18 in each CTA, at bytes 0 to 143 of their part of shared memory: 7 full, 7 empty, 2 accumulator-full, 2 accumulator-empty | the same 18 in the same order at the same bytes, and a 19th for the end of the kernel |
| Arrivals each one waits for | full 2, empty 1, accumulator-full 1, accumulator-empty 8 | full 1, and the rest the same; the 19th, 32 |
| Out: tensor memory | all 512 columns, and their first address written to shared memory | the same |
| Who | one thread of warp 0 for the barriers, all of warp 1 for tensor memory | one thread of warp 0 for the barriers, all of warp 0 for tensor memory |
| Before the next stage can start | both are done, then one cluster barrier that every thread of both CTAs passes | the barriers are done, then a cluster barrier; tensor memory comes after it, and named barrier 2 of 160 threads lets the MMA and epilogue warps read its address |

**What Colfax explains.** Tensor memory is 128 lanes by 512 columns of 32 bits per SM. `tcgen05.alloc` takes whole columns, a power of two and at least 32, and is run by one warp. It writes the address to shared memory, because every thread needs it later to read the result. For a pair, each CTA has half of the accumulator in its own SM. See {doc}`Blackwell 1 <../colfax/blackwell-1>` and {doc}`Blackwell 2 <../colfax/blackwell-2>`.

**CuTe DSL.** The allocator is told which warp allocates and which barrier tells the others:

[`dense_gemm_persistent.py`, lines 646–652](https://github.com/NVIDIA/cutlass/blob/3476ddb7bd6ca4161a0169103ceaa20ce0eb891f/examples/python/CuTeDSL/blackwell/dense_gemm_persistent.py#L646-L652)

```python
tmem = utils.TmemAllocator(
    storage.tmem_holding_buf,
    barrier_for_retrieve=tmem_alloc_barrier,
    # >> warp 0
    allocator_warp_id=self.epilogue_warp_id[0],
    is_two_cta=use_2cta_instrs,
    # >> the 19th barrier, for the end of the kernel
    two_cta_tmem_dealloc_mbar_ptr=storage.tmem_dealloc_mbar_ptr,
)
```

**gau-nernst.** One elected thread of warp 0 sets the arrival counts in two loops, [lines 66–76](https://github.com/gau-nernst/learn-cuda/blob/3b90ac9b3f624bdf1f6f78d02dcd533675d36573/02e_matmul_sm100/matmul_v6.cu#L66-L76). At the same time warp 1 runs `tcgen05.alloc` for both accumulators, [lines 77–85](https://github.com/gau-nernst/learn-cuda/blob/3b90ac9b3f624bdf1f6f78d02dcd533675d36573/02e_matmul_sm100/matmul_v6.cu#L77-L85), and one cluster barrier covers both, [lines 87–95](https://github.com/gau-nernst/learn-cuda/blob/3b90ac9b3f624bdf1f6f78d02dcd533675d36573/02e_matmul_sm100/matmul_v6.cu#L87-L95).

**How they line up.**

| CuTe DSL | gau-nernst |
|---|---|
| `PipelineTmaUmma.create(...)` and `PipelineUmmaAsync.create(...)` | the two loops of `mbarrier.init` |
| `pipeline_init_arrive`, `pipeline_init_wait` | one cluster barrier, arrive then wait |
| `tmem.allocate(self.num_tmem_alloc_cols)` | `tcgen05.alloc.cta_group::2` for 512 columns |
| `tmem.wait_for_alloc()`, `tmem.retrieve_ptr(...)` | reading the address after the cluster barrier, [line 96](https://github.com/gau-nernst/learn-cuda/blob/3b90ac9b3f624bdf1f6f78d02dcd533675d36573/02e_matmul_sm100/matmul_v6.cu#L96) |

**Where they differ.**

- **How long the TMA warp waits.** In gau-nernst's kernel the cluster barrier also covers the allocation, so the loads start after it. In NVIDIA's the TMA warp only needs the cluster barrier, so it can start loading while warp 0 is still allocating.
- **Which warp frees.** NVIDIA's warp 0 allocates and frees. gau-nernst's warp 1 allocates and warp 0 frees. Colfax says the same warp should do both. [NVIDIA's manual](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#tcgen05-instructions-tcgen05-alloc-dealloc-relinquish-alloc-permit) asks for one warp from each CTA of the pair, for allocating and for freeing, and doesn't say that it has to be the same one for both. This kernel allocates once and its results are right, so nothing is known to go wrong here.

## 2. Load A and B

:::{admonition} Question
:class: question

How does each CTA of the pair get its own part of A and B, and how does the CTA that multiplies learn that both parts have landed?
:::

**In and out.**

| | `matmul_v6.cu` | `dense_gemm_persistent.py` |
|---|---|---|
| In | rows 128–255 of A and rows 128–255 of B ($N \times K$), K = 64–127, BF16 in global memory, K contiguous | the same |
| Coordinates of both copies | `{0, 128, 1}`: element 0, row 128, block 1 of 64 along K | `{64, 128}`: K = 64, row 128 |
| Out | stage 1 of its own shared memory: A at byte 32,768 and B at 49,152 of the stages, 16,384 bytes each, 128 rows of 128 bytes with the 128-byte swizzle | the same sizes and swizzle: A at byte 16,640 and B at 131,328 |
| Bytes counted | on the full barrier of stage 1 in **CTA 0**, 32,768 from each CTA | the same |
| Before it can start | the empty barrier of stage 1 in its own CTA has completed: the stage is free | the same |

CTA rank 0 does the same with rows 0–127 of A and rows 0–127 of B. So each CTA holds the rows of A that go with its own rows of C, and half of the rows of B that the tile needs. Neither sends anything to the other.

**What Colfax explains.** One thread issues a TMA copy, and the unit counts the bytes that land on an mbarrier, whose expected count is set to the size of the copy ({doc}`TMA <../colfax/tma>`). In a pair, each CTA loads half of each operand, only the even CTA waits for the loads, and it waits for both CTAs' bytes. A CTA finds the even CTA's barrier by taking its own barrier's address and clearing one bit, with the mask `0xFEFFFFFF` ({doc}`Blackwell 2 <../colfax/blackwell-2>`).

**CuTe DSL.** The producer's handle carries the stage, the K step and the leader's barrier:

[`dense_gemm_persistent.py`, lines 812–830](https://github.com/NVIDIA/cutlass/blob/3476ddb7bd6ca4161a0169103ceaa20ce0eb891f/examples/python/CuTeDSL/blackwell/dense_gemm_persistent.py#L812-L830)

```python
for k_tile in cutlass.range(0, k_tile_cnt, 1, unroll=1):
    # Conditionally wait for AB buffer empty
    # >> also arrives on the full barrier, in CTA 0 only, expecting 65,536 bytes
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
```

**gau-nernst.** One function does the same, [lines 108–131](https://github.com/gau-nernst/learn-cuda/blob/3b90ac9b3f624bdf1f6f78d02dcd533675d36573/02e_matmul_sm100/matmul_v6.cu#L108-L131). It waits on the empty barrier, works out the rows from the tile and the CTA's rank, and issues two copies with `.cta_group::2`. Then it arrives on CTA 0's full barrier, expecting its own 32,768 bytes. The barrier's address is made with the mask above, and a comment points to the CUTLASS header it comes from. The two tensor maps are built on the host, [lines 332–363](https://github.com/gau-nernst/learn-cuda/blob/3b90ac9b3f624bdf1f6f78d02dcd533675d36573/02e_matmul_sm100/matmul_v6.cu#L332-L363).

**How they line up.**

| CuTe DSL | gau-nernst |
|---|---|
| `acquire_and_advance(...)` | the wait on the empty barrier, and the stage counter in the loop around it |
| `tAgA_slice[(None, handle.count)]` | the row and K offsets, [lines 121–123](https://github.com/gau-nernst/learn-cuda/blob/3b90ac9b3f624bdf1f6f78d02dcd533675d36573/02e_matmul_sm100/matmul_v6.cu#L121-L123) |
| `tAsA[(None, handle.index)]` | the stage's address in shared memory, [lines 118–119](https://github.com/gau-nernst/learn-cuda/blob/3b90ac9b3f624bdf1f6f78d02dcd533675d36573/02e_matmul_sm100/matmul_v6.cu#L118-L119) |
| `tma_bar_ptr=handle.barrier` | the full barrier's address with bit 24 cleared, [line 117](https://github.com/gau-nernst/learn-cuda/blob/3b90ac9b3f624bdf1f6f78d02dcd533675d36573/02e_matmul_sm100/matmul_v6.cu#L117) |
| `tx_count=self.num_tma_load_bytes`, 65,536 | two arrivals of 32,768 |

**Where they differ.**

- **Who counts the bytes.** In NVIDIA's kernel CTA 0 arrives once for the whole pair and expects 65,536, before the copies. In gau-nernst's each CTA arrives for its own 32,768, after its copies, and the barrier waits for two arrivals.
- **Two dimensions against three.** NVIDIA's compiled copies are `cp.async.bulk.tensor.2d`, gau-nernst's `.3d`. A swizzled box can be 128 bytes wide at most, 64 BF16 values, so a 3D map is what would allow a longer K step. With 64 values the third dimension of the box is 1 and both copy the same bytes.
- **The order of the stages.** gau-nernst puts A and B of one stage next to each other. NVIDIA puts all seven stages of A first, then all seven of B.
- **Small extras in NVIDIA's.** It looks at the next stage's empty barrier once before it has to wait for it, and it prefetches the tensor maps. Its copies also have an operand for an L2 cache hint, which is 0 here.

:::{admonition} Mix-up
:class: mixup

**First version:** gau-nernst's kernel says how many bytes to expect after it has issued the copies. Some bytes may land first, so the barrier could complete too early.

**Corrected:** it can't. The barrier completes when no arrivals and no bytes are outstanding. Each arrival brings its own CTA's byte count with it, in one instruction. Until both CTAs have arrived, bytes that land early only take the count below zero. Once both have, the count is 65,536 minus what has landed, which is zero only when everything has.

**The trap:** NVIDIA's and Colfax's examples set the count first, so the order looks like a rule. Colfax's TMA article doesn't say that it is one. gau-nernst's own CuTe DSL version, written later, does set it first.
:::

## 3. Pass a stage back and forth

:::{admonition} Question
:class: question

How do the loads and the multiplies share seven stages, so that a stage is never read before it is full or refilled while it is still being read?
:::

**In and out.**

| | `matmul_v6.cu` | `dense_gemm_persistent.py` |
|---|---|---|
| In | stage 1, full in both CTAs | the same |
| Out | stage 1, free in both CTAs: one `tcgen05.commit` after its four multiplies, which arrives on the empty barrier of stage 1 in each CTA | the same instruction, with the same mask, 3 |
| Who waits | CTA 0's MMA warp for full; each CTA's TMA warp for empty | the same |
| First parity waited for | full 0, empty 1, so that every stage counts as free at the start | the same |
| After stage 6 | back to stage 0 with the parity flipped, also from one tile to the next | the same |
| Before it can start | for the multiplies, all 65,536 bytes; for the next load into it, the commit | the same |

Seven stages hold K = 448, so a CTA's loads can be at most seven K steps ahead of the multiplies in both kernels.

**What Colfax explains.** A pipeline keeps two arrays of barriers, full and empty, one of each per stage. The producer fills a stage and the consumer waits for it to be full. Then the consumer flips the empty barrier to say that it has finished. Each barrier's phase bit tells one lap of the ring from the next ({doc}`Hopper 2 <../colfax/hopper-2>`). That is on Hopper, where the consumer's threads wait for the multiply and then arrive themselves. On Blackwell the Tensor Core arrives, through `tcgen05.commit`. Blackwell 2 has the pair's form of it, with a mask that says which CTAs' barriers to arrive on, but on a kernel with one stage. No article shows the ring and the commit together.

**CuTe DSL.** One object holds both arrays:

[`dense_gemm_persistent.py`, lines 608–616](https://github.com/NVIDIA/cutlass/blob/3476ddb7bd6ca4161a0169103ceaa20ce0eb891f/examples/python/CuTeDSL/blackwell/dense_gemm_persistent.py#L608-L616)

```python
ab_producer, ab_consumer = pipeline.PipelineTmaUmma.create(
    barrier_storage=storage.ab_full_mbar_ptr.data_ptr(),
    # >> 7
    num_stages=self.num_ab_stage,
    producer_group=ab_pipeline_producer_group,
    consumer_group=ab_pipeline_consumer_group,
    # >> 65,536, the bytes of both CTAs
    tx_count=self.num_tma_load_bytes,
    cta_layout_vmnk=cluster_layout_vmnk,
    defer_sync=True,
).make_participants()
```

**gau-nernst.** Each warp keeps its own stage number and parity: the TMA warp in [lines 227–243](https://github.com/gau-nernst/learn-cuda/blob/3b90ac9b3f624bdf1f6f78d02dcd533675d36573/02e_matmul_sm100/matmul_v6.cu#L227-L243), the MMA warp in [lines 244–277](https://github.com/gau-nernst/learn-cuda/blob/3b90ac9b3f624bdf1f6f78d02dcd533675d36573/02e_matmul_sm100/matmul_v6.cu#L244-L277). The commit is at the end of the multiply function, [lines 175–178](https://github.com/gau-nernst/learn-cuda/blob/3b90ac9b3f624bdf1f6f78d02dcd533675d36573/02e_matmul_sm100/matmul_v6.cu#L175-L178).

**How they line up.**

| CuTe DSL | gau-nernst |
|---|---|
| `ab_producer.acquire_and_advance()` | wait for the empty barrier, then move the stage number on |
| `ab_consumer.wait_and_advance()` | wait for the full barrier, then move the stage number on |
| `handle.release()` | `tcgen05.commit.cta_group::2…multicast::cluster` |
| the parity inside the pipeline's state | a variable flipped when the stage number returns to 0 |

**Where they differ.** In one fence, besides the two arrivals of stage 2. After each wait, gau-nernst's MMA warp runs `tcgen05.fence::after_thread_sync`, [lines 136–137](https://github.com/gau-nernst/learn-cuda/blob/3b90ac9b3f624bdf1f6f78d02dcd533675d36573/02e_matmul_sm100/matmul_v6.cu#L136-L137), and a comment there asks why it is needed. NVIDIA's compiled kernel has no `tcgen05.fence` at all.

[NVIDIA's PTX manual](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#tcgen05-memory-consistency-model-inter-thread-sync) answers the comment's question. `tcgen05.ld` and `tcgen05.mma` are asynchronous: the instruction only starts the work, so its place in the program doesn't put it in order with the instructions around it. A thread that has waited on a barrier knows that the multiply is finished, but that alone doesn't hold back a read it starts afterwards. The fence does. Every asynchronous `tcgen05` instruction that comes after `tcgen05.fence::after_thread_sync` is ordered after everything before it, the barrier wait included. So in the manual's examples a thread waits on the barrier, runs the fence, and only then starts `tcgen05.ld` or `tcgen05.mma`. gau-nernst's kernel does the same.

What the fence turns into can be seen by taking it away. [LLVM's manual](https://releases.llvm.org/21.1.0/docs/NVPTXUsage.html) calls the `tcgen05` fences code motion fences. Assembling gau-nernst's PTX with and without its four fences shows that: each one becomes a `NOP`, and without them the assembler moves a few instructions around. So in the machine code it is a message to the assembler, which may not move tensor-memory instructions up across it, and not something the GPU waits for.

Why NVIDIA's kernel can do without it wasn't settled. The manual also says that the ordinary rules between threads apply to these instructions. Its examples use the fence with `.relaxed` barrier waits, which order nothing themselves, and NVIDIA's kernel has no `.relaxed` wait. That may be the reason. But gau-nernst's kernel has none either, and the manual shows no example without the fence.

## 4. Multiply across the pair

:::{admonition} Question
:class: question

How does one thread of CTA 0 multiply a 256 × 256 tile whose inputs and output are spread over two SMs, and what tells the Tensor Cores its shape, types and addresses?
:::

**In and out.**

| | `matmul_v6.cu` | `dense_gemm_persistent.py` |
|---|---|---|
| In | stage 1 in both CTAs: together 256 rows of A and 256 rows of B, K = 64–127 | the same |
| Out | this K step added to the tile's accumulator, FP32: rows 0–127 in lanes 0–127 of CTA 0, rows 128–255 in lanes 0–127 of CTA 1, column $n$ of the tile in column $n$ of this first accumulator | the same |
| Issued by | one elected thread of warp 1, in CTA 0 only | one elected thread of warp 4, in CTA 0 only |
| Instructions | four `tcgen05.mma.cta_group::2.kind::f16`, each 16 values of K, 32 bytes after the one before | the same |
| Overwrite or add | the tile's first multiply overwrites, the other 255 add | the same |
| Before it can start | the stage's full barrier; on the tile's first K step, also a free accumulator (stage 5) | the same |

**What Colfax explains.** A single thread issues the multiply, for the whole CTA. It takes a 64-bit descriptor for each operand in shared memory, a 32-bit instruction descriptor, and a flag, `enable-input-d`, that chooses between overwriting the accumulator and adding to it ({doc}`Blackwell 1 <../colfax/blackwell-1>`). For a pair, one thread of the leader CTA, the even one, issues it for both, and the accumulator is split between the two along M ({doc}`Blackwell 2 <../colfax/blackwell-2>`). Colfax says what kind of information the descriptors hold, but not which bits hold what.

**CuTe DSL.** The same four multiplies, with the layouts doing the address arithmetic:

[`dense_gemm_persistent.py`, lines 896–922](https://github.com/NVIDIA/cutlass/blob/3476ddb7bd6ca4161a0169103ceaa20ce0eb891f/examples/python/CuTeDSL/blackwell/dense_gemm_persistent.py#L896-L922)

```python
tiled_mma.set(tcgen05.Field.ACCUMULATE, False)

#
# Mma mainloop
#
for k_tile in range(k_tile_cnt):
    # >> CTA 0 of the pair
    if is_leader_cta:
        # Conditionally wait for AB buffer full
        handle = ab_consumer.wait_and_advance(peek_ab_full_status)

        # tCtAcc += tCrA * tCrB
        # >> 64 / 16 = 4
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
        handle.release()
```

**gau-nernst.** The instruction descriptor is put together bit by bit, [lines 99–106](https://github.com/gau-nernst/learn-cuda/blob/3b90ac9b3f624bdf1f6f78d02dcd533675d36573/02e_matmul_sm100/matmul_v6.cu#L99-L106), and so are the two operand descriptors, [lines 142–151](https://github.com/gau-nernst/learn-cuda/blob/3b90ac9b3f624bdf1f6f78d02dcd533675d36573/02e_matmul_sm100/matmul_v6.cu#L142-L151). The four multiplies are at [lines 156–166](https://github.com/gau-nernst/learn-cuda/blob/3b90ac9b3f624bdf1f6f78d02dcd533675d36573/02e_matmul_sm100/matmul_v6.cu#L156-L166).

**How they line up.**

| CuTe DSL | gau-nernst |
|---|---|
| `make_trivial_tiled_mma(...)`, from the types, the majors and the pair tile | the 32-bit instruction descriptor |
| `tCrA[(None, None, kblk_idx, handle.index)]` | the stage's address plus 32 bytes per step, encoded into a descriptor |
| `tCtAcc_base[(None, None, None, acc_producer_state.index)]` | the column: 0 or 256 |
| `ACCUMULATE` False, then True | `enable-input-d` off for the tile's first multiply, then on |
| `if is_leader_cta` | the MMA branch is only entered when the CTA's rank is 0 |

The instruction descriptor comes out as the same number in both, `0x10400490`:

| Bits | Value | Meaning |
|---|---|---|
| 4 | 1 | FP32 accumulator |
| 7 and 10 | 1 and 1 | A and B are BF16 |
| 17–22 | 32 | $N / 8$, so N = 256 |
| 24–28 | 16 | $M / 16$, so M = 256 for the pair |

NVIDIA's kernel ORs in two more bits at launch, 13 and 14, if A or B should be negated. Both are off by default.

The operand descriptors, apart from the address, differ in one field:

| Field | `matmul_v6.cu` `0x4000404000000000` | `dense_gemm_persistent.py` `0x4000404000010000` |
|---|---|---|
| Address, bits 0–13, in 16 bytes | filled in per step | filled in per step |
| Leading byte offset, bits 16–29, in 16 bytes | **0** | **1** |
| Stride byte offset, bits 32–45, in 16 bytes | 64: eight rows of 128 bytes | 64 |
| Version, bits 46–47 | 1 | 1 |
| Layout, bits 61–63 | 2: 128-byte swizzle | 2 |

**Where they differ.** Only in that field. The DSL's instruction also has an operand for switching off some of the accumulator's rows. Its default is all zeros, and with zeros the instruction assembles to the same machine code as gau-nernst's shorter form.

:::{admonition} Mix-up
:class: mixup

**First version:** gau-nernst's descriptor is missing its leading byte offset, which CUTLASS sets to 16 bytes. So it has a bug that happens not to show.

**Corrected:** a comment in the code says that it is implied to be 1 here, with the 128-byte swizzle. [NVIDIA's manual](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#tcgen05-majorness-supported-by-strides) says the same: with K contiguous and a swizzle, the field is "not used, assumed to be 1". The kernel's test compares its result with PyTorch's, and it is taken as working. NVIDIA's library fills in the 1 all the same.

**The trap:** without a swizzle the same field does matter. That is where the article's first kernel got stuck, and its section [Decipher tcgen05](https://gau-nernst.github.io/tcgen05/#decipher-tcgen05) shows what the offset means there: the step from one 16-byte column of K to the next, which is the height of the tile times 16 bytes.
:::

## 5. Hand over an accumulator

:::{admonition} Question
:class: question

Tensor memory holds two accumulators of 256 columns. What tells the epilogue that one is finished, and what tells the MMA warp that it may be overwritten?
:::

**In and out.**

| | `matmul_v6.cu` | `dense_gemm_persistent.py` |
|---|---|---|
| In | a free accumulator: columns 0–255 for the pair's first tile, 256–511 for its second, then 0–255 again | the same |
| Finished | one `tcgen05.commit` after the tile's 64 K steps, arriving on the accumulator-full barrier in both CTAs | the same |
| Free again | 8 arrivals on CTA 0's accumulator-empty barrier: one thread from each of the 4 epilogue warps in both CTAs | the same |
| **When the epilogue arrives** | after its last store to global memory | right after it issues its last read of the accumulator, without waiting for it: see the box below |
| First parity waited for | full 0, empty 1 | the same |
| Before it can start | the MMA warp: the accumulator is free. The epilogue: the accumulator is full | the same |

**What Colfax explains.** Two sentences, in two articles. Blackwell 1 points out that one 128 × 256 accumulator takes exactly half of tensor memory, so that multiplies can be pipelined. Cluster Launch Control says that the main benefit of a persistent kernel is that one tile's epilogue can overlap the next tile's main loop. Neither shows the second accumulator or its two barriers.

**CuTe DSL.** The MMA warp asks for a free accumulator before the tile and commits it after:

[`dense_gemm_persistent.py`, lines 890–891](https://github.com/NVIDIA/cutlass/blob/3476ddb7bd6ca4161a0169103ceaa20ce0eb891f/examples/python/CuTeDSL/blackwell/dense_gemm_persistent.py#L890-L891) and [lines 932–934](https://github.com/NVIDIA/cutlass/blob/3476ddb7bd6ca4161a0169103ceaa20ce0eb891f/examples/python/CuTeDSL/blackwell/dense_gemm_persistent.py#L932-L934)

```python
if is_leader_cta:
    # >> waits for 8 arrivals, 4 warps × 2 CTAs
    acc_pipeline.producer_acquire(acc_producer_state)
# ...
if is_leader_cta:
    # >> tcgen05.commit to the accumulator-full barrier of both CTAs
    acc_pipeline.producer_commit(acc_producer_state)
acc_producer_state.advance()
```

**gau-nernst.** The MMA warp waits at [lines 252–255](https://github.com/gau-nernst/learn-cuda/blob/3b90ac9b3f624bdf1f6f78d02dcd533675d36573/02e_matmul_sm100/matmul_v6.cu#L252-L255) and commits at [lines 266–270](https://github.com/gau-nernst/learn-cuda/blob/3b90ac9b3f624bdf1f6f78d02dcd533675d36573/02e_matmul_sm100/matmul_v6.cu#L266-L270). Each epilogue warp waits at [lines 284–288](https://github.com/gau-nernst/learn-cuda/blob/3b90ac9b3f624bdf1f6f78d02dcd533675d36573/02e_matmul_sm100/matmul_v6.cu#L284-L288) and one of its threads arrives on CTA 0's barrier at [lines 294–298](https://github.com/gau-nernst/learn-cuda/blob/3b90ac9b3f624bdf1f6f78d02dcd533675d36573/02e_matmul_sm100/matmul_v6.cu#L294-L298), with the same address mask as in stage 2.

**How they line up.**

| CuTe DSL | gau-nernst |
|---|---|
| `acc_pipeline.producer_acquire(...)` | wait on the accumulator-empty barrier |
| `acc_pipeline.producer_commit(...)` | the commit after the K loop, mask 3 |
| `acc_pipeline.consumer_wait(...)`, in the library's epilogue | wait on the accumulator-full barrier, then the fence |
| `acc_pipeline.consumer_release(...)`, in the library's epilogue | one thread per warp arrives on CTA 0's barrier |
| `num_acc_consumer_threads`, 4 × 2 | the count of 8 in the setup |

**Where they differ.** In when the accumulator is given back. gau-nernst keeps it until all 32 pieces of every row have been stored. NVIDIA's library gives it back as soon as both reads have been issued, before any value has been converted or stored. The next tile but one can then start that much earlier. But nothing waits for those reads to finish:

:::{admonition} Bug
:class: bug

**A missing wait.** NVIDIA's kernel tells the MMA warp that an accumulator is free while it may still be reading it. gau-nernst's kernel doesn't have this bug.

**What goes wrong.** `tcgen05.ld` only starts a read of tensor memory. `tcgen05.wait::ld` is what waits for the values to arrive. NVIDIA's epilogue starts its last read and then arrives on the accumulator-empty barrier, with no wait in between. If the MMA warp starts a new tile in those columns before the read has finished, the epilogue picks up the new tile's numbers and stores them as the old tile's part of C. Nothing stops and nothing reports an error. C is just wrong.

**The rule it breaks.** [NVIDIA's own PTX manual](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#tcgen05-memory-consistency-model-canonical-sync-patterns-non-pipelined-diff-thread) has this very case: one thread reads tensor memory and then tells a thread of another warp to multiply into it. The reading thread "must explicitly wait" for its read to complete before it tells the other one. In the manual's example that is a `tcgen05.wait::ld` right after the `tcgen05.ld`, ahead of the arrival on the barrier. NVIDIA's C++ library knows the rule too. Where it does the same hand-over, the wait has the comment "[Need a fence bw TMEM_LOAD and arrive](https://github.com/NVIDIA/cutlass/blob/3476ddb7bd6ca4161a0169103ceaa20ce0eb891f/include/cutlass/gemm/collective/sm100_mma_warpspecialized_emulated.hpp#L980)".

**When.** Two things have to come together.

- **The direct store.** The example uses it unless you pass `--use_tma_store`. With the TMA store the release comes later, after every value has been converted. Converting needs the values, so the reads have finished by then.
- **An MMA warp that is already waiting for this accumulator.** A pair uses its two accumulators in turn, so the one that held its first tile is written again for its third. While the MMA warp is still filling the other one, the read has time to finish. So the risk should be largest when the epilogue is the slower side, for example when K is small. That follows from the order of the waits and wasn't measured.

**The lines at fault.** [`sm100.py`, lines 458–463](https://github.com/NVIDIA/cutlass/blob/3476ddb7bd6ca4161a0169103ceaa20ce0eb891f/python/CuTeDSL/cutlass/utils/gemm/sm100.py#L458-L463), in the CuTe DSL's library, which is under NVIDIA's own licence and isn't quoted here. In PTX they compile to this, leaving out the register names and the copies between registers:

```text
// starts the first read and goes on
tcgen05.ld.sync.aligned.32x32b.x128.b32 {128 registers}, [columns 0 to 127];
// starts the last read and goes on
tcgen05.ld.sync.aligned.32x32b.x128.b32 {128 registers}, [columns 128 to 255];
// one thread of each warp says that the accumulator is free
mbarrier.arrive.shared::cluster.b64 _, [accumulator-empty barrier], 1;
// only now are the values converted and stored
cvt.rn.bf16x2.f32 ...
```

**The lines that fix it.** One line is missing, the fence below. NVIDIA's own dynamic version of this kernel has it at the same point, in a mode that the static version doesn't have:

[`dense_gemm_persistent_dynamic.py`, lines 1256–1261](https://github.com/NVIDIA/cutlass/blob/c01754ffdfe8dfb16b5e26b73ffea8028f687a55/examples/python/CuTeDSL/cute/blackwell/kernel/dense_gemm/dense_gemm_persistent_dynamic.py#L1256-L1261)

```python
# Release acc pipeline once the final subtile is fetched from TMEM.
if subtile_idx == subtile_cnt - 1:
    # >> compiles to tcgen05.wait::ld.sync.aligned, run by the whole warp
    cute.arch.fence_view_async_tmem_load()
    with cute.arch.elect_one():
        acc_pipeline.consumer_release(acc_consumer_state)
    acc_consumer_state.advance()
```

NVIDIA's [C++ epilogue](https://github.com/NVIDIA/cutlass/blob/c01754ffdfe8dfb16b5e26b73ffea8028f687a55/include/cutlass/epilogue/collective/sm100_epilogue_nosmem.hpp#L758-L763) for the direct store has the same wait in the same place. So does the library itself in the other case it handles, where two accumulators share columns, and so does gau-nernst's own CuTe DSL version, further down.

**How sure is this?**

- **The wait is missing, and the manual asks for it: certain.** It is in none of the kernels compiled here: two versions of the DSL, the example's newer copy, and the example with its own default settings. NVIDIA's newest library, of 29 December 2026, still has the same lines.
- **It can give wrong numbers: shown only in simulations.** With the last read as late as the machine code allows, 64,465 of the 393,216 values of C came out wrong, all of them in columns 128 to 255 of each pair's first tile. With the one line added, none did. A second simulator, written separately, ran one pair on a 512 × 512 × 512 problem: 36,157 of 262,144 wrong, and none with the line added. In both, C is right when the reads finish quickly.
- **It happens on a real B200: not known.** Nothing here ran on one. Colfax's benchmark of an earlier copy of this file doesn't settle it either: it ran with TMA stores, and with the check of the results switched off. The hardware may well finish a read before it lets a later multiply write to the same columns.

Found by Claude.
:::

The box goes by two things, the PTX and the machine code, and they differ a little. In the PTX neither read is waited for before the release, and with both of them late 128,807 values come out wrong, the whole of each pair's first tile apart from a few that happen to be equal. In the second simulator it is 72,335 of 262,144. In the machine code the first read is safe: its values are used before the second read starts. The arrival that gives the accumulator back isn't marked to wait for the second read, and the first instruction that is comes after it. With the one line added, the arrival is marked. It also depends on the compiler: from an older version of the DSL, 4.4.1, the assembler happened to put a use of the second read's values before the arrival, so there it does wait, without the PTX asking for it.

## 6. From tensor memory to global memory

:::{admonition} Question
:class: question

How does a row of the finished accumulator, 256 FP32 values in tensor memory, become 256 BF16 values of C in global memory?
:::

**In and out.**

| | `matmul_v6.cu` | `dense_gemm_persistent.py` |
|---|---|---|
| In | row 165 of C: lane 37 of CTA 1, columns 0–255, FP32 | the same |
| Read by | thread 165: warp 5, its lane 5 | thread 37: warp 1, its lane 5 |
| Read with | 32 × `tcgen05.ld…32x32b.x8`, 8 columns each | 2 × `tcgen05.ld…32x32b.x128`, 128 columns each |
| Lane in the address | **160** | **32** |
| Wait after each read | `tcgen05.wait::ld` | none |
| Transformation | two FP32 values to two BF16 in one register, `cvt.rn.bf16x2.f32` | the same |
| Out | C[165, 0:256], 512 bytes, row-major | the same |
| Written with | 32 × `st.global.v4.b32`, 16 bytes each | 32 × `st.global.L1::no_allocate.v4.b32`, 16 bytes each |
| Before it can start | the accumulator-full barrier of its own CTA | the same |

**What Colfax explains.** `tcgen05.ld` is run by a whole warp, and a warp can only reach 32 lanes: warp 0 reaches lanes 0 to 31, warp 1 lanes 32 to 63, and so on, by the warp's number mod 4. So it takes four warps to read 128 rows. The `.x` number says how many columns to read, from 1 to 128, and a larger one needs more registers. One instruction can move 16 KB at most, which is 128 registers per thread, so NVIDIA's `.x128` is the largest there is. The result is then in registers, where it can be processed and stored. The article stops there ({doc}`Blackwell 1 <../colfax/blackwell-1>`).

**CuTe DSL.** The whole stage is one call to the library, whose source is under NVIDIA's own licence and isn't quoted here:

[`dense_gemm_persistent.py`, lines 1023–1033](https://github.com/NVIDIA/cutlass/blob/3476ddb7bd6ca4161a0169103ceaa20ce0eb891f/examples/python/CuTeDSL/blackwell/dense_gemm_persistent.py#L1023-L1033)

```python
acc_consumer_state = utils.gemm.sm100.epilogue(
    self,
    tidx,
    tCtAcc_base,
    tCgC,
    # >> (128, 256): one piece, the CTA's whole part of the tile
    epi_tile,
    # >> the identity here
    epilogue_op,
    mma_tile_coord_mnl,
    acc_consumer_state,
    acc_pipeline,
)
```

**gau-nernst.** The function at [lines 182–214](https://github.com/gau-nernst/learn-cuda/blob/3b90ac9b3f624bdf1f6f78d02dcd533675d36573/02e_matmul_sm100/matmul_v6.cu#L182-L214): work out the lane and the column, read 8 columns, wait, convert, store 16 bytes, 32 times over.

**How they line up.**

| CuTe DSL | gau-nernst |
|---|---|
| `tidx`, with the epilogue in warps 0–3 | the warp number mod 4, because its epilogue is warps 2–5, [lines 184–187](https://github.com/gau-nernst/learn-cuda/blob/3b90ac9b3f624bdf1f6f78d02dcd533675d36573/02e_matmul_sm100/matmul_v6.cu#L184-L187) |
| `tCtAcc_base[..., stage]` | the column: 256 times the accumulator, plus 8 per step |
| a `TiledCopy` from tensor memory to registers | `tcgen05.ld.sync.aligned.32x32b.x8.b32` |
| a thread's view of `tCgC` | the address of row 165 in C, [line 210](https://github.com/gau-nernst/learn-cuda/blob/3b90ac9b3f624bdf1f6f78d02dcd533675d36573/02e_matmul_sm100/matmul_v6.cu#L210) |

**Where they differ.**

- **The lane in the address.** gau-nernst adds 128 for the pair's second CTA, [lines 196–198](https://github.com/gau-nernst/learn-cuda/blob/3b90ac9b3f624bdf1f6f78d02dcd533675d36573/02e_matmul_sm100/matmul_v6.cu#L196-L198), so warp 5 of CTA 1 asks for lane 160. NVIDIA's compiled kernel leaves the CTA's rank out and asks for lane 32. Each SM only has 128 lanes, so both have to mean lane 32. Both are taken as working, gau-nernst's later CuTe DSL version leaves the 128 out, and another guide, [Modern GPU Programming for ML Systems](https://mlc.ai/modern-gpu-programming-for-mlsys/chapter_tensor_cores/index.html), says that each CTA uses lanes 0 to 127 of its own tensor memory. [NVIDIA's manual](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#tcgen05-tensor-memory-ld-st-access-restrictions) gives each warp its 32 lanes by its place in its group of four warps, and has no lane above 127. So lane 32 is the address that the manual describes, and lane 160 works without being described there.
- **How much is read at once.** With `.x128` a thread of NVIDIA's kernel holds its whole row, 256 values, before it has stored any of it. That is where the 225 registers come from, and the 184 bytes that didn't fit. gau-nernst's holds 8 values at a time and needs 40 registers. With `--use_tma_store` NVIDIA's version reads 32 columns at a time, and it too needs 40.
- **What the store leaves in L1.** NVIDIA's stores say not to keep the line in L1, where nothing will read it again. gau-nernst's v6 stores don't. A later version, v7, tries both, and the repository's table gives 1,326 TFLOP/s with the hint and 1,316 without, adding that runs vary.

Neither kernel's stores are coalesced. The 32 threads of a warp write 32 different rows, so each 16-byte store goes to its own place. A comment in gau-nernst's code says as much.

Leaving out `tcgen05.wait::ld` doesn't let NVIDIA's threads use a register too early. In the machine code of both kernels, the first instruction that uses a loaded register is marked to wait for the read, whether or not the PTX says so. What the line adds is the same mark on instructions that don't use the registers, such as the arrival in stage 5's box. The marks come from decoding bits of the machine code that NVIDIA doesn't document, but both halves are also rules in [the manual](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#tcgen05-memory-consistency-model-canonical-sync-patterns-reg-dependency-same-thread): an instruction that uses a register filled by `tcgen05.ld` waits for it whatever else is written, and that orders nothing else, for which `tcgen05.wait::ld` must be used.

## 7. Walk the output tiles

:::{admonition} Question
:class: question

C has 16 × 16 pair tiles and a B200 runs 74 pairs at a time. How does each pair know which tiles are its own, and in what order do the kernels go through C?
:::

**In and out.**

| | `matmul_v6.cu` | `dense_gemm_persistent.py` |
|---|---|---|
| In | the CTA's number, 0–147, and the grid's size | the cluster's number, 0–73, the CTA's rank in it, and the grid's size |
| Out | a list of 3 or 4 pair tiles, the same for all three roles | the same |
| Next tile | 148 CTAs on | 74 clusters on |
| Pair tile $i$ | row $\lfloor i / 16 \rfloor$, column $i \bmod 16$: along N first | row $i \bmod 16$, column $\lfloor i / 16 \rfloor$: along M first |
| Pair 0's tiles | (0, 0), (4, 10), (9, 4), (13, 14) | (0, 0), (10, 4), (4, 9), (14, 13) |
| Before it can start | nothing: each role works its list out by itself | the same |

In both, 34 pairs do 4 tiles and 40 do 3. $34 \times 4 + 40 \times 3 = 256$.

**What Colfax explains.** A persistent kernel launches as many clusters as can run at once, and each computes every 74th tile ({doc}`Cluster Launch Control <../colfax/cluster-launch-control>`). The Stream-K article gives the rule for a single CTA: start at your own number and step by the size of the grid. It also gives the reason for an order: tiles in the same row or the same column of C share one of the operands, so if they run at about the same time, that operand is likely to be found in L2 ({doc}`Hopper 3 <../colfax/hopper-3>`). Along N, gau-nernst's order, neighbours read the same rows of A. Along M, NVIDIA's order, the same holds for B.

**CuTe DSL.** The {doc}`scheduler page <scheduler>` takes `StaticPersistentTileScheduler` apart. The direction is an option of the scheduler, but this version of the example has no way to set it. A newer copy of the example, at commit `c01754f`, adds `--raster_order`. There the scheduler itself is under the BSD licence, and the lines that decide are short. Its docstring says that the order only counts together with a swizzle, but this code uses it without one too:

[`static_persistent_tile_scheduler.py`, lines 633–650](https://github.com/NVIDIA/cutlass/blob/c01754ffdfe8dfb16b5e26b73ffea8028f687a55/examples/python/CuTeDSL/helpers/static_persistent_tile_scheduler.py#L633-L650)

```python
# First, get cluster_major using cluster_shape_major_fdd
# >> divide by the number of tiles in the direction that goes first
cluster_minor_batch, cluster_major = divmod(
    current_work_linear_idx, self.params.cluster_shape_major_fdd
)

# Then decode cluster_minor_batch to get cluster_minor and batch_l using FastDivmod
batch_l, cluster_minor = divmod(
    cluster_minor_batch, self.params.cluster_shape_minor_fdd
)

if self.params.raster_along_m:
    cluster_m = cluster_major
    cluster_n = cluster_minor
else:
    # >> --raster_order n: gau-nernst's order
    cluster_m = cluster_minor
    cluster_n = cluster_major

return (cluster_m, cluster_n, batch_l)
```

**gau-nernst.** A small function turns a CTA's number into its row and column, [lines 219–225](https://github.com/gau-nernst/learn-cuda/blob/3b90ac9b3f624bdf1f6f78d02dcd533675d36573/02e_matmul_sm100/matmul_v6.cu#L219-L225), and each role steps through its own copy of the loop by the size of the grid.

**How they line up.**

| CuTe DSL | gau-nernst |
|---|---|
| `StaticPersistentTileScheduler.create(...)`, in every warp | the same `for` loop in each of the three branches |
| `advance_to_next_work()` | add the number of CTAs |
| `is_valid_tile` | the loop's end test |
| `cur_tile_coord[0] // 2`, and the rank for which half | pairs of neighbouring CTA numbers share a tile along M |

**Where they differ.**

- **The direction.** With 74 pairs in both, only 16 of the 256 tiles go to the same pair at the same turn. With `--raster_order n` all 256 do. So the two orders are one option apart.
- **The grid.** gau-nernst's 148 CTAs are written in the code, [lines 365–366](https://github.com/gau-nernst/learn-cuda/blob/3b90ac9b3f624bdf1f6f78d02dcd533675d36573/02e_matmul_sm100/matmul_v6.cu#L365-L366), one for each SM of a B200. NVIDIA's host code asks the GPU how many clusters can run at once. The counts above take 74 pairs for both.

On this square problem the two directions mirror each other. The first 74 tiles are 4 full rows and 10 tiles of a fifth in gau-nernst's kernel, and 4 full columns and 10 tiles of a fifth in NVIDIA's. They need 5 tile rows of A and all 16 of B in the first, and all 16 of A and 5 of B in the second, so the first wave reads the same amount of data either way. On a problem that isn't square the two would differ.

## 8. End together

:::{admonition} Question
:class: question

What must be true before a CTA can give its tensor memory back and exit, when its partner may still be using it?
:::

**In and out.**

| | `matmul_v6.cu` | `dense_gemm_persistent.py` |
|---|---|---|
| In | the last tile's stores, issued in both CTAs | the same |
| Waits inside the CTA | none of its own: covered by the next row | the TMA warp for all 7 stages to be free, CTA 0's MMA warp for the accumulator next in turn, and the four epilogue warps on named barrier 3, 128 threads |
| Waits across the pair | one cluster barrier: every thread of both CTAs | warp 0 arrives on the partner's 19th barrier and waits for its own, 32 arrivals |
| Out | warp 0 frees 512 columns in each CTA | warp 0 first gives up its right to allocate, then frees 512 columns in each CTA |

**What Colfax explains.** Tensor memory has to be freed with `tcgen05.dealloc`, and by the warp that allocated it. Its example, one CTA, first gives up the right to allocate, as NVIDIA's kernel does here ({doc}`Blackwell 1 <../colfax/blackwell-1>`). What a pair has to do isn't explained. [NVIDIA's manual](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#tcgen05-memory-consistency-model) does explain it. The two CTAs must synchronise their use of tensor memory before they free it, which they do together. Its example is a cluster barrier in both CTAs, then the dealloc, then the exit. In its example of what not to do, one CTA frees before that barrier, and the kernel hangs on some runs and not on others.

**CuTe DSL.**

[`dense_gemm_persistent.py`, lines 1038–1046](https://github.com/NVIDIA/cutlass/blob/3476ddb7bd6ca4161a0169103ceaa20ce0eb891f/examples/python/CuTeDSL/blackwell/dense_gemm_persistent.py#L1038-L1046)

```python
else:
    # Synchronize before TMEM dealloc (done by the caller)
    # >> named barrier 3: the four epilogue warps
    tmem_dealloc_barrier.arrive_and_wait()

#
# Dealloc the tensor memory buffer
#
tmem.relinquish_alloc_permit()
# >> the handshake with the other CTA, then tcgen05.dealloc
tmem.free(tmem_ptr)
```

**gau-nernst.** One cluster barrier and the dealloc, [lines 307–317](https://github.com/gau-nernst/learn-cuda/blob/3b90ac9b3f624bdf1f6f78d02dcd533675d36573/02e_matmul_sm100/matmul_v6.cu#L307-L317), with a comment that the barrier is important.

**Where they differ.** In how finely they wait, not in what they guarantee. gau-nernst's ending is the manual's example. NVIDIA's does the same with one warp of each CTA, on a barrier made for it. gau-nernst's barrier has to do two jobs. Its warp 0 is the TMA warp, which is done as soon as it has issued its last loads, before the multiplies that use them have run. And CTA 1's epilogue arrives on a barrier that lives in CTA 0, so CTA 0 must still be there. In the simulation, taking that barrier out breaks both: tensor memory is freed while multiplies are still to come, and 8 arrivals reach a CTA that has already exited.

## gau-nernst's own CuTe DSL version

The repository has moved on since the article. At commit `afcb20b`, October 2026, it has a [`matmul_v7.cu`](https://github.com/gau-nernst/learn-cuda/blob/afcb20b1bd89065c31a1575c276aba686fc4dfce/02_matmul_sm100/matmul_v7.cu) and two kernels in the CuTe DSL. The later one, [`cutedsl_v2.py`](https://github.com/gau-nernst/learn-cuda/blob/afcb20b1bd89065c31a1575c276aba686fc4dfce/02_matmul_sm100/cutedsl_v2.py), uses the DSL for tensors, layouts, TMA and barriers, and small wrappers around the raw `tcgen05` instructions in place of the library's pipelines and epilogue. So on most of the differences above, the same author has since chosen again:

| | v6 | v7 | `cutedsl_v2.py` | NVIDIA |
|---|---|---|---|---|
| Epilogue, MMA, TMA warps | 2–5, 1, 0 | 0–3, 5, 4 | 0–3, 4, 5 | 0–3, 4, 5 |
| Allocates, frees tensor memory | warp 1, warp 0 | warp 5, warp 0 | warp 4, warp 0 | warp 0, warp 0 |
| Bytes expected | per CTA, after the copies | per CTA, after | per CTA, before | once for the pair, before |
| Adds 128 to the lane in CTA 1 | yes | yes | no | no |
| Columns per read | 8 | 16 | 16 | 128 |
| Waits for its reads | yes | yes | yes | no |
| Gives the accumulator back | after the last store | after the last store | after the last read has finished | once the last read is issued |
| Bytes per store, kept out of L1 | 16, no | 32, in v7c | 32, yes | 16, yes |
| Tile order | along N | along N | along N | along M |
| CTAs launched | 148 | 148 or 128 | 128 | as many as fit |

Four of these ended up at NVIDIA's choice: the epilogue in warps 0 to 3, the count before the copies, the lane without the rank, and stores that stay out of L1. The early release came too, with the wait that NVIDIA's leaves out. Two stayed as they were: the tiles still run along N, and each CTA still counts its own bytes.

## What the check found

**Matches, checked against the code and the compiled kernels.**

1. The same tile, 256 × 256 × 64 for the pair, and the same 7 stages of 65,536 bytes.
2. The same multiply instruction, once assembled, and the same instruction descriptor, `0x10400490`.
3. The same commit, multicast to both CTAs, for the stages and for the accumulators.
4. The same 18 barriers in the same order at the same bytes, starting with the same parities.
5. The same two accumulators, at columns 0 and 256, and the same 8 arrivals to free one.
6. The same conversion and the same 16-byte stores, 32 per row.
7. The same split of 256 tiles: 34 pairs with 4 and 40 with 3.

**Differences, the ones that matter most first.**

1. NVIDIA's gives an accumulator back once its last read is issued, with no wait for the read. By NVIDIA's own manual that is a bug, in a box of its own in stage 5. gau-nernst's waits for every read, and gives it back after the last store.
2. NVIDIA's reads 128 columns at a time and needs 225 registers, gau-nernst's 8 and 40.
3. Along M first against along N first. In the newer copy of NVIDIA's file, `--raster_order n` gives gau-nernst's order exactly.
4. Each CTA counts its own bytes, against one count for the pair.
5. 128 added to the lane in CTA 1, against nothing added.
6. A leading byte offset of 0 against 1 in the operand descriptors, a field that isn't used here.
7. Stores that may stay in L1 against stores that don't.
8. Which warp does what, and which warp allocates and frees tensor memory.
9. `tcgen05` fences in gau-nernst's only.

**Gaps: what no Colfax article explains.**

1. The hand-over of two accumulators (stage 5).
2. The store from registers to global memory on Blackwell, and its registers (stage 6).
3. `tcgen05.fence` and `tcgen05.wait::ld` (stages 3, 5 and 6). NVIDIA's PTX manual explains both.
4. Freeing tensor memory for a pair (stage 8). The manual has this too.
5. The ring of stages with `tcgen05.commit` (stage 3): each half has an article, but no article has both.

## What was checked, and what wasn't

- **Compiled.** NVIDIA's example with `nvidia-cutlass-dsl` 4.9.1 for `sm_100a`, at commit `3476ddb` and in its newer copy at `c01754f` with both tile orders, from pointers with no data behind them. Its tile, stage and column counts were printed from inside its setup, and came out the same with version 4.4.1. The example's own default settings too, for the box in stage 5: TF32 inputs, one CTA, a 128 × 128 tile. `matmul_v6.cu` with nvcc 13.5. The register counts are from `ptxas` 13.5, and for NVIDIA's kernel they move with the version: 221 registers and nothing spilled for the newer copy.
- **Read from the PTX.** Every instruction named on this page, both thread counts, every barrier's arrival count and place, the bytes expected, both descriptors, the lanes and the columns.
- **Assembled.** The multiply with and without `.collector::a::discard`, and with an all-zero output mask: the same machine code. A TMA load in two and in three dimensions: different instructions. gau-nernst's PTX with and without its fences. NVIDIA's PTX with and without a `tcgen05.wait::ld` after its last read, comparing which instructions are marked to wait.
- **Simulated.** A small interpreter ran the PTX of both kernels on the CPU, thread by thread, with $M = 512$, $N = 768$, $K = 576$ and two pairs: 6 pair tiles, 9 K steps through 7 stages. All 393,216 values of C were right in both, with loads landing in random order, multiplies running as late as possible and the warps in three different priorities. The same run stops dead without the wait for a free stage, without the wait for a free accumulator, or with half of the expected bytes, so the check can fail. Lanes above 127 taken as they stand, and not as wrapped round, make half of C wrong in gau-nernst's kernel. Reads as late as the PTX allows make 128,807 values wrong in NVIDIA's and none in gau-nernst's. Late only where the machine code allows it too, 64,465. The register copies that the PTX makes before the release don't count as uses there, because the machine code has no such copies before it. A second simulator, written separately for the recheck of this page, gave the same answer for both kernels at 512 × 512 × 512 with one pair: all values right when reads finish quickly or the wait is there, and wrong values only in NVIDIA's with late reads.
- **Computed.** The tile lists of both kernels for 4096 and 74 pairs, all 256 tiles, after the same formulas had matched the simulated runs.
- **Read.** The Colfax articles in the first table, and the course pages that follow them. NVIDIA's PTX manual, version 9.5: the order of `tcgen05` instructions between threads, allocating and freeing tensor memory, which lanes a warp can reach, and the strides in a descriptor.
- **Not checked.** Nothing ran on a GPU, so there are no speeds of our own and no proof that either kernel is free of races. The simulation is built from what the manuals and headers say these instructions do. It runs every wait, arrival and barrier in the PTX, but the fences do nothing in it. It can show that addresses, orders and waits fit together, not how a B200 behaves. NVIDIA's example with these settings wasn't run, so it isn't known from this check to be right at 4096.

## Licence

The lines of `dense_gemm_persistent.py`, `dense_gemm_persistent_dynamic.py` and `static_persistent_tile_scheduler.py`, and the comment in stage 5's box are from [CUTLASS](https://github.com/NVIDIA/cutlass), copyright (c) 2025 - 2026 NVIDIA CORPORATION & AFFILIATES, used under its [BSD-3-Clause licence](https://github.com/VerySmallBrain/llm-systems/blob/main/LICENSE-cutlass). The CuTe DSL library at commit `3476ddb`, with the epilogue and the pipelines, is under NVIDIA's own licence, so it is described here and not quoted. gau-nernst's code is linked, not reproduced, because its repository has no licence. The Colfax articles are on Colfax's site and are only linked and described.
