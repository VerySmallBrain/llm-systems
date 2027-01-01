# Beside NVIDIA's CuTe DSL

:::{admonition} Overview
:class: overview

- The same block-scaled NVFP4 GEMM in two representations: by hand, in Pranjal's `gemm9.cuh`, which spells out every Blackwell instruction, and in the CuTe DSL, where NVIDIA's examples ask a library for each piece. Colfax's Blackwell articles explain what both are doing.
- NVIDIA has written the DSL version twice, once per chip. `dense_blockscaled_gemm_persistent.py` is for the B200, and it is the file Colfax's Blackwell 4 walks through. `sm103_dense_blockscaled_gemm_persistent.py` is for the GB300, the chip `gemm9.cuh` is for.
- Beside the GB300 file, the match is close to exact. The warp that multiplies issues the same scale copies, multiplies and releases, in the same order, with the same bits in every operand, whenever K is a multiple of 768.
- So most of what sets `gemm9.cuh` apart from the B200 file is in NVIDIA's GB300 file too: 96 values of K per multiply, a ring of their own for the scales, groups of 768, 36 scale columns and a store straight to global memory. What is left is Pranjal's own: the order of the tiles, the end of K, the cache hint on the store, and waits without an early look.
- The check found one bug, in the sizes NVIDIA's GB300 file accepts. It is [in a box in section 3.3](#33-registers-to-global-memory).
:::

This page pairs two representations of one kernel.

**Representation 1** is Pranjal Shankhdhar's [`gemm9.cuh`](https://github.com/pranjalssh/fast.cu/blob/2dfe5e26aecfd9e5f27bf9d5837deea01acda24b/gb300/nvfp4/gemm9.cuh) at fast.cu commit `2dfe5e2`, built for a GB300 (`sm_103a`), the kernel taken apart on the pages before this one. It is taken as working, as [the article](https://cudaforfun.substack.com/p/outperforming-cublas-on-nvfp4) reports.

**Representation 2** is the CuTe DSL, in two files from NVIDIA at CUTLASS commit `3476ddb`. This page calls them by their chips:

- **The B200 file** is [`dense_blockscaled_gemm_persistent.py`](https://github.com/NVIDIA/cutlass/blob/3476ddb7bd6ca4161a0169103ceaa20ce0eb891f/examples/python/CuTeDSL/blackwell/dense_blockscaled_gemm_persistent.py), written for `sm_100a`. It has its own pages in this course, from {doc}`Sizes and buffers <../block-scaled/sizes>` to {doc}`Pipelines <../block-scaled/pipelines>`, so the DSL isn't explained again here.
- **The GB300 file** is [`sm103_dense_blockscaled_gemm_persistent.py`](https://github.com/NVIDIA/cutlass/blob/3476ddb7bd6ca4161a0169103ceaa20ce0eb891f/examples/python/CuTeDSL/blackwell/sm103_dense_blockscaled_gemm_persistent.py), written for `sm_103a`. Its {doc}`complete source <source>` is the first page of this group. NVIDIA calls it experimental. CUTLASS's C++ has a kernel of the same design, in `sm103_blockscaled_mma_warpspecialized.hpp` and example 89.

Both are needed. The B200 file is the one with an article and pages behind it. The GB300 file is the one that shows which differences are Pranjal's and which are the chip's.

**The description** is Colfax Research's articles, in new words, with links to the pages of this course that follow each one.

**The running example.** $M = N = K = 8192$, as in the article. A pair of CTAs computes one $256 \times 256$ tile of C, and each CTA holds 128 of its rows. Comments marked `>>` are added here.

:::{admonition} Mix-up
:class: mixup

**First version:** set beside the B200 file alone, `gemm9.cuh` looks full of its own inventions: 96 values of K at a time, a second ring for the scales, eight multiplies written out per 768 values of K, C stored without shared memory.

**Corrected:** NVIDIA's GB300 file does every one of those, with the same numbers. The first three follow from the GB300's 96-value multiply, as the sections below work out.

**The trap:** comparing two kernels for two chips and reading every difference as a choice. Each section below sorts its differences into the chip's and the author's.
:::

## Which Colfax article explains which stage

Colfax has no article on either GB300 kernel, and none of the eight below covers that chip's multiply. Its Blackwell material here is five articles, and three older ones on Hopper fill some gaps:

| Stage | Colfax article | Its code | Course page |
|---|---|---|---|
| Tensor memory: allocating it, the one-thread multiply, reading it back | [Blackwell 1: Tensor Memory](https://research.colfax-intl.com/cutlass-tutorial-writing-gemm-kernels-using-tensor-memory-for-nvidia-blackwell-gpus/) | C++ CuTe and PTX | {doc}`Blackwell 1 <../colfax/blackwell-1>` |
| The pair of CTAs, multicast, barriers across CTAs | [Blackwell 2: clusters](https://research.colfax-intl.com/cutlass-tutorial-gemm-with-thread-block-clusters-on-nvidia-blackwell-gpus/) | C++ CuTe | {doc}`Blackwell 2 <../colfax/blackwell-2>` |
| FP4 values in shared memory and in TMA | [Blackwell 3: sub-byte GEMM](https://research.colfax-intl.com/cutlass-tutorial-sub-byte-gemm-on-nvidia-blackwell-gpus/) | C++ CuTe | none yet |
| Scales: their format, layout, path into tensor memory and use in the multiply | [Blackwell 4: block scaling](https://research.colfax-intl.com/cutlass-tutorial-hardware-supported-block-scaling-with-nvidia-blackwell-gpus/) | the CuTe DSL, on the B200 file itself, at `3476ddb` | {doc}`Blackwell 4 <../colfax/blackwell-4>` |
| The persistent loop, and a warp for each job | [Cluster Launch Control](https://research.colfax-intl.com/dynamic-persistent-tile-scheduling-with-cluster-launch-control-clc-on-nvidia-blackwell-gpus/) | the CuTe DSL | {doc}`Cluster Launch Control <../colfax/cluster-launch-control>` |
| TMA loads and stores, and the store's fence | [TMA](https://research.colfax-intl.com/tutorial-hopper-tma/), on Hopper | C++ CuTe | {doc}`TMA <../colfax/tma>` |
| A fixed-size persistent grid | [Persistent kernels and Stream-K](https://research.colfax-intl.com/cutlass-tutorial-persistent-kernels-and-stream-k/), on Hopper | C++ | {doc}`Hopper 3 <../colfax/hopper-3>` |
| An epilogue in pieces, through shared memory | [Epilogue Visitor Trees](https://research.colfax-intl.com/epilogue_visitor_tree/), on Hopper | C++ | none yet |

One more, [FlashAttention-4](https://research.colfax-intl.com/flashattention-4-algorithm-and-kernel-pipelining-co-design-for-asymmetric-hardware-scaling/), supplies a single sentence for the end of the kernel.

So the one close match is Blackwell 4: it walks through the B200 file at the same commit. The other articles explain the same instructions on smaller kernels of their own. Four things in these kernels are in none of them:

- **Two accumulators that share columns.** Blackwell 4 shows the accumulator only as one pointer.
- **The epilogue from registers to global memory on Blackwell.** Blackwell 1 reads tensor memory into registers and leaves the store out. The Hopper articles cover the store through shared memory.
- **A warp for the scales alone.** The Cluster Launch Control article's code names the other roles, with the same numbers as here: epilogue warps 0 to 3, the MMA warp 4, the TMA warp 5. Its warp 6 asks the hardware for the next tile, where both GB300 kernels load the scales.
- **The 96-value multiply**, which needs `sm_103a`. NVIDIA's [PTX manual](https://docs.nvidia.com/cuda/parallel-thread-execution/) describes it, and this page cites the manual where it does.

## The settings that make them the same kernel

NVIDIA's examples are general kernels with options. Pranjal's is one fixed kernel. These options turn the first into the second:

```bash
# >> the B200 file with gemm9.cuh's tile, cluster, types and layouts
python dense_blockscaled_gemm_persistent.py --mnkl 8192,8192,8192,1 \
  --mma_tiler_mn 256,256 --cluster_shape_mn 2,1 \
  --ab_dtype Float4E2M1FN --sf_dtype Float8E4M3FN --sf_vec_size 16 \
  --c_dtype Float16 --a_major k --b_major k --c_major n

# >> the GB300 file: the layouts are its only choice, and --use_tma_store stays off
python sm103_dense_blockscaled_gemm_persistent.py --mnkl 8192,8192,8192,1 \
  --mma_tiler_mn 256,256 --cluster_shape_mn 2,1 \
  --ab_dtype Float4E2M1FN --sf_dtype Float8E4M3FN --sf_vec_size 16 \
  --c_dtype Float16
```

- **A 256 × 256 multiply for a pair.** `mma_tiler_mn[0] == 256` turns on the pair instructions, and the 2 × 1 cluster is one pair, as in Pranjal's `__cluster_dims__(2, 1, 1)`.
- **NVFP4.** E2M1 values with one UE4M3 scale for every 16, C in FP16, accumulated in FP32.
- **Layouts.** A and B K-major, C row-major, as Pranjal's A ($M \times K$), B ($N \times K$) and C.

With these settings both of NVIDIA's files were compiled here without a GPU, and their PTX read. `gemm9.cuh` was compiled for `sm_103a` with nvcc 13.5. The three right-hand columns are what the compilers produced:

| | `gemm9.cuh` | GB300 file | B200 file |
|---|---|---|---|
| Threads | 224: 7 warps | 224: 7 warps | 192: 6 warps |
| Warps | 0–3 epilogue, 4 MMA, 5 A and B, 6 scales | the same | 0–3 epilogue, 4 MMA, 5 A, B and scales |
| Tile per pair, per CTA | 256 × 256, 128 × 256 | the same | the same |
| Multiply | `tcgen05.mma.cta_group::2` `.kind::mxf4nvf4` `.block_scale.scale_vec::4X` | the same instruction, in another spelling | the same instruction, in another spelling |
| K per multiply | 96, and 64 for the last two of a tile | 96 | 64 |
| Multiplies written out together | 8, for K = 768 | 8, for K = 768 | 4, for K = 256 |
| Scale copy | `tcgen05.cp.cta_group::2.32x128b.warpx4` | the same | the same |
| Tensor-memory read | `tcgen05.ld.sync.aligned.32x32b.x32.b32` | the same | the same |
| Input rings | 6 slots of A and B, K = 256; 7 of scales, K = 192 | the same | 5 stages of all four, K = 256 |
| Scale columns | 36 | 36 | 48 |
| Accumulators | two, the second at column 220 | the same | two, the second at column 208 |
| C | straight to global memory | straight to global memory | 4 stages of 128 × 32 in shared memory, then TMA |
| Shared memory | 230,400 bytes | 230,400 bytes | 228,352 bytes |
| A, B, SFA, SFB start at byte | 1,024; 99,328; 197,632; 208,896 | the same | 33,792; 115,712; 197,632; 207,872 |
| Order of the tiles | a table made on the host | a formula | the same formula |

**Two spellings of one multiply.** NVIDIA's files compile to `.block_scale.block16.collector::a::discard` where Pranjal writes `.block_scale.scale_vec::4X`. The manual lists `.block16` as another name for `.scale_vec::4X`, and `discard` is what the collector does when nothing is said. Small PTX files that differ only in one of these assemble to byte-for-byte the same machine code, for `sm_100a` and for `sm_103a`.

**Compiling for the chip isn't enough.** The B200 file compiled for `sm_103a` gives the same PTX as for `sm_100a`, apart from the line that names the target. It still multiplies 64 values of K at a time, because the code never asks for 96. That is why NVIDIA has a second file.

## How each stage is laid out

This page follows the {doc}`method of the nano-vLLM course <../../nano-vllm/methodology>`, changed for two representations of one kernel. Each part opens with the question it answers. Then, for every stage:

- **Colfax** says what the articles explain, and where they stop.
- **In and out** gives what the stage reads and writes, with its shape, its packing, which memory it is in, and what has to happen before it can start.
- **Match** says what was checked to be the same, and how.
- **Where they differ** sorts each difference into the chip's or the author's.
- **Without it** says what goes wrong if the step is left out. The counts of wrong values come from running the compiled kernels in a simulator written for this page, described [at the end](#what-was-checked-and-what-wasnt).

## The whole kernel in order

The stages below are sorted by topic. This is the order in which they happen, with each version's name for them:

| When | `gemm9.cuh` | GB300 file | B200 file | Section |
|---|---|---|---|---|
| On the host | tensor maps, and a table of tiles | TMA atoms, and a grid of as many clusters as fit | the same | 1.2, 4.1 |
| At the start, once | `mbar_init`, a cluster barrier | `PipelineTmaUmma.create`, `pipeline_init_arrive`, `pipeline_init_wait` | the same | 1.5 |
| Next, once | warp 0 allocates 512 columns, warps 0–4 meet | `tmem.allocate`, `tmem.wait_for_alloc` | the same | 1.1 |
| For every 256 values of K, in warp 5 | wait for a free slot, arm its barrier, load A and B | `acquire_and_advance`, two `cute.copy` | the same, and the scales with them | 1.2, 1.5 |
| For every 192 values of K, in warp 6 | the same for the scales | the same for the scales | none | 1.3, 1.5 |
| For every group of K, in warp 4 of the even CTA | copy scales, free their slot, multiply, free the A and B slot | the same | copy scales, multiply, free the stage | 1.4, 2 |
| Once per tile, in warp 4 | commit the accumulator | `acc_pipeline.producer_commit` | the same | 2.2 |
| 8 times per tile, in warps 0–3, while the next tile is multiplied | read 32 columns, convert, store | the same | read, convert, write shared memory, TMA store | 3 |
| After the second of those 8 | free the accumulator | the same | the same | 3.1 |
| After each tile | the table's next entry | the next linear index | the same | 4.1 |
| At the end, once | drain the rings, meet across the pair, free tensor memory | the same | the same, and wait for the last TMA store | 4.2 |

## One value, from C back to its inputs

Here is one term of one output value, followed through all three kernels. $C[5, 40]$ is a sum over K, and its term for K = 270 is

$$A[5, 270] \cdot s_A[5, 16] \cdot B[40, 270] \cdot s_B[40, 16]$$

because $\lfloor 270 / 16 \rfloor = 16$. It belongs to the top-left tile, in the even CTA, and here that is the pair's first tile. Every address was read off the compiled kernels as they ran in the simulator, with the value checked at each place. That run was $512 \times 512$ with K = 1,536. At 8,192 a pair's first tile uses the same addresses:

| | `gemm9.cuh` | GB300 file | B200 file |
|---|---|---|---|
| $A[5, 270]$ in global memory | byte 135 of row 5, low 4 bits | the same | the same |
| $s_A[5, 16]$ in global memory | byte 2,128 of SFA | the same | the same |
| Loaded into | A slot 1, scale slot 1 | the same | stage 1 |
| $A[5, 270]$ in shared memory | byte 18,135 | byte 18,135 | byte 50,903 |
| $B[40, 270]$ in shared memory | byte 120,839 | byte 120,839 | byte 137,223 |
| $s_A[5, 16]$ in tensor memory | column 480, lane 5, byte 0 | the same | column 464, lane 5, byte 0 |
| $s_B[40, 16]$ in tensor memory | column 497, lane 8, byte 0 | the same | column 481, lane 8, byte 0 |
| Multiplied by | the tile's third multiply, K = 192 to 287 | the same | the fifth, K = 256 to 319 |
| Added into | accumulator 0, lane 5, column 40 | the same | the same |
| Read out by | warp 0, lane 5, the seventh read, register 8 | the same | the same |
| Written to | C, row 5, column 40 | the same | the same, by way of shared memory |

The third multiply is the interesting one: it starts in A slot 0 and ends in slot 1, and K = 270 is in the part that crosses over. [Section 2.1](#one-instruction-and-its-descriptors) shows how the instruction finds it.

## 1. Feed the multiply

:::{admonition} Question
:class: question

Given that each CTA of the pair holds 128 rows of A, 128 of B's 256 rows and the scales of both, as 4-bit values and 8-bit scales in global memory, how does each arrive in the place the multiply reads it from, shared memory for A and B and tensor memory for the scales, and what tells the multiply that it has arrived?
:::

### 1.1 Lay out tensor memory

**Colfax.** Tensor memory is 128 lanes by 512 columns of 4 bytes per SM, allocated by one warp with `tcgen05.alloc` and freed the same way. For the pair, each CTA allocates in its own SM and holds half of the accumulator: its own 128 rows. The scales must be in tensor memory too, in columns the multiply is pointed to. See {doc}`Blackwell 1 <../colfax/blackwell-1>` and {doc}`Blackwell 4 <../colfax/blackwell-4>`.

**In and out.** All three: the 512 free columns of each SM → one address, written to shared memory by epilogue warp 0 and read by warps 0–4 after named barrier 2 of 160 threads. How those columns are used is decided at compile time:

| Columns | `gemm9.cuh` | GB300 file | B200 file |
|---|---|---|---|
| Accumulator 0 | 0–255 | the same | 0–255 |
| Accumulator 1 | 220–475 | the same | 208–463 |
| Shared by both | 220–255: 36 columns | the same | 208–255: 48 columns |
| Scales of A | 476–487: 3 copies of 4 columns | the same | 464–479: 4 copies |
| Scales of B | 488–511: 6 copies | the same | 480–511: 8 copies |

**Match.** All three allocate with `tcgen05.alloc.cta_group::2`, from epilogue warp 0, and all meet on named barrier 2 of 160 threads before reading the address: `barrier.sync 2, 160` in NVIDIA's PTX, `barrier.cta.sync` with 2 and 160 in Pranjal's. That is the same warp, the same barrier number and the same 160 threads, the epilogue warps and the MMA warp. The DSL's own line is `allocator_warp_id=self.epilogue_warp_id[0]`. All put the accumulators first and the scales last, and all overlap the two accumulators by exactly the scales' columns, so that two accumulators and the scales fill the 512 columns with none to spare.

**Where they differ: the chip.** Only the number of scale columns, and that comes from K. A copy of 512 bytes fills 4 columns and holds 4 scales for each of 128 rows, so 64 values of K. The B200 file keeps a whole stage's scales, K = 256: 4 copies for A, and 8 for B's 256 rows. Both GB300 kernels keep K = 192, 3 copies and 6. The second accumulator then starts at $512 - 48 - 256 = 208$ in one and $512 - 36 - 256 = 220$ in the other two. Both columns were read from the compiled kernels, `mad.lo.s32 %r51, %r531, 208, %r31` and `mad.lo.s32 %r71, %r744, 220, %r55`.

[`dense_blockscaled_gemm_persistent.py`, lines 371–384](https://github.com/NVIDIA/cutlass/blob/3476ddb7bd6ca4161a0169103ceaa20ce0eb891f/examples/python/CuTeDSL/blackwell/dense_blockscaled_gemm_persistent.py#L371-L384)

```python
# Compute number of TMEM columns for SFA/SFB/Accumulator
sf_atom_mn = 32
# >> 128 / 32 × 4 multiplies = 16
self.num_sfa_tmem_cols = (
    self.cta_tile_shape_mnk[0] // sf_atom_mn
) * mma_inst_tile_k
# >> 256 / 32 × 4 = 32
self.num_sfb_tmem_cols = (
    self.cta_tile_shape_mnk_sfb[1] // sf_atom_mn
) * mma_inst_tile_k
self.num_sf_tmem_cols = self.num_sfa_tmem_cols + self.num_sfb_tmem_cols
# >> 256 × 2 − 48 = 464
self.num_accumulator_tmem_cols = (
    self.cta_tile_shape_mnk[1] * self.num_acc_stage
    if not self.overlapping_accum
    else self.cta_tile_shape_mnk[1] * 2 - self.num_sf_tmem_cols
)
```

[`sm103_dense_blockscaled_gemm_persistent.py`, lines 990–1002](https://github.com/NVIDIA/cutlass/blob/3476ddb7bd6ca4161a0169103ceaa20ce0eb891f/examples/python/CuTeDSL/blackwell/sm103_dense_blockscaled_gemm_persistent.py#L990-L1002)

```python
tCtAcc_fake = cute.make_tensor(
    tCtAcc_fake.iterator,
    cute.make_layout(
        tCtAcc_fake.shape,
        stride=(
            tCtAcc_fake.stride[0],
            tCtAcc_fake.stride[1],
            tCtAcc_fake.stride[2],
            # >> (256 − 36) columns: the second accumulator starts at 220
            (self.cta_tile_shape_mnk[1] - self.num_sf_tmem_cols)
            * tCtAcc_fake.stride[0][1],
        ),
    ),
)
```

[`gemm9.cuh`, lines 363–373](https://github.com/pranjalssh/fast.cu/blob/2dfe5e26aecfd9e5f27bf9d5837deea01acda24b/gb300/nvfp4/gemm9.cuh#L363-L373)

```cpp
// >> 3 + 6 copies of 4 columns
constexpr int SF_TMEM_COLS = 9 * 4;  // 3 SFA + 6 SFB cp tiles, 4 cols each
// Two 256-wide accumulators use a 220-column stride and overlap by the 36
// columns needed for scale factors.
constexpr int D_STRIDE     = 220;
constexpr int D_DB         = 2;
constexpr int N_D_COLS     = D_STRIDE + BLOCK_N;
constexpr int SF_TMEM_BASE = 476;
constexpr int N_ALLOC_COLS = 512;
static_assert(N_D_COLS <= SF_TMEM_BASE &&
              SF_TMEM_BASE + SF_TMEM_COLS <= N_ALLOC_COLS,
              "accumulators + scale factors exceed the 512 TMEM columns");
```

**Without it.** Two accumulators that didn't overlap would take 512 columns and leave none for the scales. One accumulator would fit, but then the next tile couldn't start until the epilogue had emptied the last one.

**Where Colfax stops.** Blackwell 4 works out the columns for one multiply at a time. For the 1X format it finds 4 and 8, 12 in all, which four multiplies share, because each column holds four bytes and a multiply reads one. For 2X it finds 8 and 16. For 4X, the format of NVFP4, it finds 16 and 32, 48 in all for a stage of four multiplies, as the {doc}`course page <../colfax/blackwell-4>` goes through: one multiply reads all four bytes, so nothing is shared. The B200 file's 48 columns are that number. The article says nothing about K = 96, where a multiply reads 6 scales per row, one and a half 4-byte words. Two multiplies then share 12 columns for A and 24 for B.

### 1.2 Bring A and B into shared memory

**Colfax.** TMA loads a box described by a tensor map and counts the bytes that land on an mbarrier ({doc}`TMA <../colfax/tma>`). FP4 can stay packed two to a byte in global memory, and the 4-bit-only instructions read it packed in shared memory too ([Blackwell 3](https://research.colfax-intl.com/cutlass-tutorial-sub-byte-gemm-on-nvidia-blackwell-gpus/)). In a pair, each CTA loads its own half of A and its own half of B, and only the even CTA, the leader, waits: its barrier counts the bytes of both halves. The odd CTA finds the leader's barrier by taking its own barrier's address and setting bit 24 to 0 ({doc}`Blackwell 2 <../colfax/blackwell-2>`).

**In and out, per CTA and per slot or stage.** The same in all three:

| | In: global memory | Transformation | Out: shared memory |
|---|---|---|---|
| A | 128 rows × 256 FP4, K-major, 2 values per byte: 128 rows × 128 bytes | one TMA box, 128-byte swizzle | one slot: 16,384 bytes |
| B | 128 of the tile's 256 rows, the same | the same | 16,384 bytes |
| Before it can start | | the slot is free (§1.5), and the leader's barrier has been told how many bytes to expect | |

The values and their packing don't change. Only their places do: byte $b$ of row $r$ goes to $1{,}024 \lfloor r/8 \rfloor + 128 (r \bmod 8) + b$ in the slot, and the swizzle then XORs bits 4–6 of the address with bits 7–9. That is how byte 135 of row 5, which is byte 7 of slot 1, comes to 18,135: the slot starts at 17,408, the sum is 18,055, and the swizzle moves it by 80.

**Match.** All three issue `cp.async.bulk.tensor` with `.cta_group::2` for A and B, and all send the completion to the even CTA's barrier. NVIDIA's code clears bit 24 of the barrier's address, `and.b32 %r27, %r25, -16777224`, Colfax's rule for finding the leader's barrier, and so does Pranjal's load of B (`cp_async_bulk_tensor_3d_load_2sm_bit24`). None of them sends A or B to the other CTA. The word `.cta_group::2` is what allows a load in one CTA to signal a barrier in the other: a load assembled with and without it gives different machine code.

**Where they differ.**

- **The chip:** only the number of slots, 6 against 5, because the GB300 kernels keep the scales in slots of their own (§1.5).
- **The author:** how the same load is described.
  - Pranjal loads A in the multicast form, with a mask of only the CTA's own rank. The code comment says that this routes the completion to the even CTA's barrier. The manual says the same of `.cta_group::2` with multicast: the signal goes to the destination CTA or its peer, whichever the barrier's address belongs to. So A lands where a plain load would put it. NVIDIA's files use the plain form for both.
  - The B200 file's tensor maps use the 4-bit type that Blackwell 3 names, `CU_TENSOR_MAP_DATA_TYPE_16U4_ALIGN8B`, and count K in values. Pranjal's and the GB300 file's use an 8-bit type and count K in bytes, 128 for 256 values. The bytes that arrive are the same.

### 1.3 Bring the scales into shared memory

**Colfax.** The scales are stored in global memory in the order tensor memory wants them: tiles of 512 bytes, each 32 lanes × 16 bytes, holding 4 scales for each of 128 rows. TMA moves whole tiles without rearranging them. In a pair, each CTA loads its own 128 rows of SFA, and the scales of B are multicast, because both halves of the multiply need all of B's 256 rows. See {doc}`Blackwell 4 <../colfax/blackwell-4>`.

**In and out, per CTA:**

| | In: global memory | Out: shared memory | Per |
|---|---|---|---|
| Both GB300 kernels, SFA | 128 rows × 12 UE4M3 scales: 3 tiles | 1,536 bytes | scale slot, K = 192 |
| Both GB300 kernels, SFB | 128 rows × 12, sent to both CTAs | 3,072 bytes: 256 rows | scale slot |
| B200 file, SFA | 128 rows × 16 scales: 4 tiles | 2,048 bytes | stage, K = 256 |
| B200 file, SFB | 128 rows × 16, sent to both CTAs | 4,096 bytes: 256 rows | stage |

**Match.**

- **The layout in global memory is the same, byte for byte.** Scale $j$ of row $r$, counted inside a block of 128 rows, is at byte $512 \lfloor j/4 \rfloor + 16 (r \bmod 32) + 4 \lfloor r/32 \rfloor + (j \bmod 4)$. For row 5 and scale 16 that is $2{,}048 + 80 = 2{,}128$, the address in the table above. NVIDIA's `tile_atom_to_shape_SF` and Pranjal's `vec16_sf_offset`, which writes cuBLASLt's `VEC16` layout, give the same offset for all 8,192 scales of a $256 \times 512$ example. With the rows and the scales swapped inside a tile, the same check finds 8,160 of them wrong. All three compiled kernels were also run on one and the same array of scales, and all three gave the right C.
- **The multicast is the same.** SFB goes to both CTAs, each of which loads 128 of its rows, and SFA stays in its own CTA. Pranjal writes the masks out, `0x3` and the CTA's own rank. The DSL works them out: `num_mcast_ctas_sfb = 2` and `num_mcast_ctas_a = num_mcast_ctas_b = 1`.

**Where they differ: the chip.** Both GB300 kernels give the scales a warp and a ring of their own, with slots of K = 192, because a K = 96 multiply needs 6 scales per row: one and a half 4-byte words. A slot of K = 192 is the least that holds both whole multiplies and whole 512-byte tiles, which hold K = 64 each: 192 is the least common multiple of 96 and 64. In the B200 file four multiplies of 64 use up a stage of A and B and its scales together, so the scales ride in the same stage.

### 1.4 Copy the scales into tensor memory

**Colfax.** `tcgen05.cp` copies a 512-byte tile from shared memory into 4 columns, and `.warpx4` writes it into each of the four groups of 32 lanes, so that all of tensor memory holds the same scales. The copies and the multiplies go through the same pipeline in the order one thread issues them, so a multiply sees the scales copied before it, and the next copy can reuse the same columns without a barrier. See {doc}`Blackwell 4 <../colfax/blackwell-4>`.

**In and out.** A scale slot or stage in shared memory → the fixed scale columns of §1.1, overwritten every time. Of each block of 128 rows, row $r$ goes to lane $r \bmod 32$ and to column $\lfloor r/32 \rfloor$ of the four, as one 4-byte word of 4 scales. Before it can start, the slot has to be full (§1.5), and nothing else.

**Match.**

- **The instruction** is `tcgen05.cp.cta_group::2.32x128b.warpx4` in all three, from the MMA warp of the even CTA, one thread, just before the multiplies that use the scales.
- **The source descriptor is the same value.** The constant `0x400800010000` ORed with the address, which decodes as no swizzle, a leading offset of 16 bytes, a stride of 128 bytes and version 1.
- **The order of the copies is the same in both GB300 kernels.** SFA's tiles go 0, 1, 2. SFB's go 0, 3, 1, 4, 2, 5, because tiles 0–2 hold B's first 128 rows and 3–5 the other 128. Putting tile 3 after tile 0 gives the first word of all 256 rows eight columns side by side, which is where the multiply looks for it.
- **The buffers start on a 1,024-byte boundary** in all three, which is why Pranjal's comment asks for it: the descriptor drops the low bits of a buffer's address.

[`dense_blockscaled_gemm_persistent.py`, lines 1251–1265](https://github.com/NVIDIA/cutlass/blob/3476ddb7bd6ca4161a0169103ceaa20ce0eb891f/examples/python/CuTeDSL/blackwell/dense_blockscaled_gemm_persistent.py#L1251-L1265)

```python
#  Copy SFA/SFB from smem to tmem
s2t_stage_coord = (
    None,
    None,
    None,
    None,
    ab_consumer_state.index,
)
tCsSFA_compact_s2t_staged = tCsSFA_compact_s2t[s2t_stage_coord]
tCsSFB_compact_s2t_staged = tCsSFB_compact_s2t[s2t_stage_coord]
# >> 4 copies for SFA and 8 for SFB: 12 tcgen05.cp in the compiled kernel
cute.copy(
    tiled_copy_s2t_sfa,
    tCsSFA_compact_s2t_staged,
    tCtSFA_compact_s2t,
)
```

[`gemm9.cuh`, lines 564–584](https://github.com/pranjalssh/fast.cu/blob/2dfe5e26aecfd9e5f27bf9d5837deea01acda24b/gb300/nvfp4/gemm9.cuh#L564-L584)

```cpp
static __device__ __forceinline__ void cp_sf_buffer(
        uint32_t el, uint32_t slot,
        uint32_t sfa0, uint32_t sfa1, uint32_t sfa2,
        uint32_t sfb0, uint32_t sfb1, uint32_t sfb2,
        uint32_t sfb3, uint32_t sfb4, uint32_t sfb5,
        uint32_t sfa_hi, uint32_t sfa_lo, uint32_t sfb_hi, uint32_t sfb_lo) {
    constexpr uint32_t SFA_SLOT_U = CD_SFA_STRIDE / 16u;   // 96
    constexpr uint32_t SFB_SLOT_U = CD_SFB_STRIDE / 16u;   // 192
    constexpr uint32_t TILE_U     = CD_SF_TILE / 16u;      // 32
    // >> 3 copies for SFA
    const uint32_t a = slot * SFA_SLOT_U + sfa_lo;
    cp_sf(el, sfa0, a,              sfa_hi);
    cp_sf(el, sfa1, a + 1u*TILE_U,  sfa_hi);
    cp_sf(el, sfa2, a + 2u*TILE_U,  sfa_hi);
    // >> 6 for SFB, in the order 0, 3, 1, 4, 2, 5
    const uint32_t b = slot * SFB_SLOT_U + sfb_lo;
    cp_sf(el, sfb0, b + 0u*TILE_U,  sfb_hi);
    cp_sf(el, sfb1, b + 3u*TILE_U,  sfb_hi);
    cp_sf(el, sfb2, b + 1u*TILE_U,  sfb_hi);
    cp_sf(el, sfb3, b + 4u*TILE_U,  sfb_hi);
    cp_sf(el, sfb4, b + 2u*TILE_U,  sfb_hi);
    cp_sf(el, sfb5, b + 5u*TILE_U,  sfb_hi);
}
```

**Where they differ: the chip.** Only the count: 9 copies for every 192 values of K, against 12 for every 256.

**Why the MMA warp makes the copies itself.** Both GB300 kernels have a warp just for the scales, and still leave this step to the MMA warp. The manual says why. It lists the pairs of instructions that the pipeline keeps in order, and two of them are this stage: a copy and then a multiply that reads what was copied, and a multiply and then a copy over what it read. Both hold only when the same warp issues the two. From different warps the order would need a barrier each way.

### 1.5 Keep the loads and the multiplies in step

**Colfax.** Each stage has a full barrier, which TMA fills by bytes, and an empty barrier, which the multiply empties with `tcgen05.commit`. In a pair, the even CTA's full barrier counts the bytes landing in both CTAs, and the commit is multicast to the empty barriers of both, so that each CTA's loader knows its slot is free. See {doc}`Blackwell 2 <../colfax/blackwell-2>`.

**In and out.** A slot: empty → full (TMA bytes) → read by the multiplies → empty (commit).

| | `gemm9.cuh` | GB300 file | B200 file |
|---|---|---|---|
| Rings | two: 6 A/B slots, 7 scale slots | the same | one, 5 stages |
| Bytes per full barrier, in the pair | 65,536 for A/B; 9,216 for scales | the same | $2 \times (16{,}384 + 16{,}384 + 2{,}048 + 4{,}096) = 77{,}824$ |
| Full and empty barriers | 6 + 6 + 7 + 7, each expecting 1 arrival | the same, in the same order from byte 0 of shared memory | 5 + 5, each expecting 1 |
| Freed by | `tcgen05.commit…multicast::cluster`, mask both CTAs | the same | the same |
| How far the loads can run ahead | K = 1,536 of A and B, K = 1,344 of scales | the same | K = 1,280 of all four |

**Match.** The byte counts and the arrival counts were read from NVIDIA's compiled kernels, as the operands of `mbarrier.arrive.expect_tx` and `mbarrier.init`, and Pranjal's `static_assert` pins 65,536 and 9,216. All free a slot with one multicast commit from the even CTA. The stage counts come from the same budget: what is left of 232,448 bytes after 1,024 for the barriers. NVIDIA's formula for the GB300 first fits as many A/B slots as it can beside one scale slot, 6, and then fills the rest with scale slots, 7. Pranjal's constants are the same 6 and 7.

**Where they differ.**

- **The chip:** two rings let the A/B loads and the scale loads run apart from each other, and the MMA warp waits on each separately.
- **The author:** NVIDIA's two files look ahead. While one slot is in use, the warp tests the next slot's barrier once with `try_wait`, and skips the blocking wait later if that test passed. Pranjal had the same and took it out. The comment in the code calls it measured as "pure overhead".

## 2. Multiply with the scales applied

:::{admonition} Question
:class: question

Given that A and B are in shared memory and their scales in fixed columns of tensor memory, how does one instruction, issued by one thread of the even CTA, multiply a 256 × 256 tile for the pair with every 16 values scaled by their own factor, and how do the kernels walk all 8,192 values of K?
:::

### 2.1 One instruction and its descriptors

**Colfax.** The multiply is issued by one thread, for the pair by one thread of the leader CTA ({doc}`Blackwell 1 <../colfax/blackwell-1>`, {doc}`Blackwell 2 <../colfax/blackwell-2>`). It reads A and B through 64-bit shared-memory descriptors and its shape and types from a 32-bit instruction descriptor. For block scaling, that descriptor also says where inside a 4-byte word of scales to start ({doc}`Blackwell 4 <../colfax/blackwell-4>`).

**In and out, for one multiply of K = 96 (64 in the B200 file):**

| | |
|---|---|
| In: A | 256 rows × K FP4 values, 128 rows in each CTA's shared memory |
| In: B | 256 rows × K, 128 in each CTA |
| In: scales | 6 per row (4 in the B200 file), for 128 rows of A and 256 rows of B, in each CTA's tensor memory |
| Transformation | $D[m, n] \mathrel{+}= \sum_k (A[m,k] \cdot s_A[m, \lfloor k/16 \rfloor]) \cdot (B[n,k] \cdot s_B[n, \lfloor k/16 \rfloor])$, in FP32 |
| Out | the accumulator: 128 lanes × 256 FP32 columns in each CTA, overwritten on the tile's first multiply and added to after |
| Before it can start | the A/B slot is full, the scales have been copied, and on the tile's first multiply the accumulator is free (§3.1) |

**Match.**

- **The instruction** is the same in all three, as [the settings](#the-settings-that-make-them-the-same-kernel) showed.
- **Leader only.** The DSL issues it under `if is_leader_cta`, Pranjal in warp 4 of the CTA with `m_pair == 0`. The odd CTA's warp 4 multiplies nothing.
- **The instruction descriptor.** The B200 file uses `0x10400480` for every multiply. Both GB300 kernels use `0x90400480` on even steps and `0xd04004a0` on odd ones. Decoded: E2M1 for A and B (bits 7 and 10), N = 256 (bits 17–22), M = 256 (bits 27–28), UE4M3 scales (bit 23 clear). Bit 31 is the one that says K = 96 in place of 64. The odd steps add the scale ids, which come next.

**The chip's part, one: which half of the scales.** A K = 96 multiply needs 6 scales per row, and a 4-byte word holds 4. So two multiplies share three words: the even step reads word 0 and the first half of word 1, and the odd step the second half of word 1 and word 2. The address says where to start, and a 2-bit id says where inside the word: `00` for the even step and `10` for the odd. Both GB300 kernels make the id the same way, from bits 30–31 of the address they pass: for A, `(address >> 1) & 0x60000000` into bits 29–30 of the instruction descriptor, and for B, `(address >> 26) & 48` into bits 4–5. The B200 file has the same two expressions, and its ids are always `00`. Blackwell 4 says that `00` is the only id the 4X format allows. That is right for K = 64, the only K the article covers.

**Without it.** With the ids left at `00` on the odd steps, 262,067 of 262,144 output values come out wrong in Pranjal's kernel and 262,057 in the GB300 file.

**The chip's part, two: a multiply that runs over the end of its slot.** The swizzled A and B sit in windows of 128 bytes, K = 256. Steps of K = 64 are 32 bytes and always end inside one. Steps of K = 96 are 48 bytes, and two of every eight don't. Step 2 of a group starts at byte 96 and needs 16 bytes of the next window, which is in the next slot, 16,384 bytes further on, or back at slot 0 when the ring wraps. The manual has a section on exactly this, *Absolute address mode for K dimension being 48B*. In the ordinary mode the descriptor's leading-offset field, bits 16–29, is a distance. With bit 52 set it is an address instead: that of the window to go on in. The mode needs `sm_103a`, K-major operands and the 128-byte swizzle.

| Field of the A and B descriptors | Both GB300 kernels, `0x4010404000000000` | B200 file, `0x4000404000010000` |
|---|---|---|
| Swizzle, bits 61–63 | 2: 128 bytes | 2 |
| Stride, bits 32–45, in 16 bytes | 64: 1,024 bytes | 64 |
| Version, bits 46–47 | 1 | 1 |
| Leading offset, bits 16–29 | the address of the window to go on in, filled in per multiply | 1: a distance of 16 bytes |
| Bit 52 | 1: that field is an address | 0: it is a distance |

For a step that stays inside its window, the field holds the window's own address. For steps 2 and 5 it holds the next slot's. Both kernels write that down, in their own ways. The DSL passes every multiply a current tensor and a next one:

[`sm103_dense_blockscaled_gemm_persistent.py`, lines 1442–1463](https://github.com/NVIDIA/cutlass/blob/3476ddb7bd6ca4161a0169103ceaa20ce0eb891f/examples/python/CuTeDSL/blackwell/sm103_dense_blockscaled_gemm_persistent.py#L1442-L1463)

```python
# MMA2
# >> K atom 6 of slot 0, at byte 96
k_block_coord_cur = (None, 0, 6, ab_full0.index)
# >> and the start of slot 1
k_block_coord_next = (None, 0, 0, ab_full1.index)
sf_kblock_coord = (None, None, 2 % MmasPerSfBuffer * sf_stride)
tiled_mma.set(
    tcgen05.Field.SFA, tCtSFA_mma[sf_kblock_coord].iterator
)
tiled_mma.set(
    tcgen05.Field.SFB, tCtSFB_mma[sf_kblock_coord].iterator
)
self.make_desc_and_call_mma(
    tiled_mma,
    tCtAcc,
    sA[k_block_coord_cur],
    sA[k_block_coord_next],
    sB[k_block_coord_cur],
    sB[k_block_coord_next],
    tCtAcc,
)

# Release stage_ab_0 as it is no longer needed
ab_full0.release()
```

[`sm103_dense_blockscaled_gemm_persistent.py`, lines 1787–1792](https://github.com/NVIDIA/cutlass/blob/3476ddb7bd6ca4161a0169103ceaa20ce0eb891f/examples/python/CuTeDSL/blackwell/sm103_dense_blockscaled_gemm_persistent.py#L1787-L1792)

```python
a_desc = tcgen05.make_umma_smem_desc(
    sA_cur.iterator,
    sA_cur.layout,
    "k" if tiled_mma.op.a_major_mode.name == "K" else "mn",
    # >> the next tensor's address goes in the leading-offset field
    next_src=sA_next.iterator,
)
```

Pranjal builds the two halves of the descriptor's low word from two slots:

[`gemm9.cuh`, lines 596–607](https://github.com/pranjalssh/fast.cu/blob/2dfe5e26aecfd9e5f27bf9d5837deea01acda24b/gb300/nvfp4/gemm9.cuh#L596-L607)

```cpp
// K-steps 6 and 7 cross a 128-byte window boundary. Their descriptor address
// comes from `addr_slot`, while the absolute-LBO field comes from the next
// slot whose swizzle window contains the second half.
static __device__ __forceinline__ uint32_t ab_desc_lo_straddle(
        uint32_t smbase, uint32_t ab_base_off,
        uint32_t addr_slot, uint32_t lbo_slot, uint32_t k_atom) {
    // >> the slot the step starts in
    const uint64_t d_addr = ptx::mma_smem_desc_k96_sw128(
            smbase + ab_base_off + addr_slot * CD_AB_STRIDE, int(k_atom) * 16);
    // >> the slot it goes on in
    const uint64_t d_lbo  = ptx::mma_smem_desc_k96_sw128(
            smbase + ab_base_off + lbo_slot  * CD_AB_STRIDE, 0);
    return uint32_t(d_addr & 0x0000FFFFu) | uint32_t(d_lbo & 0xFFFF0000u);
}
```

**Without it.** With the second part looked up at the start of the step's own window, 261,974 of 262,144 values come out wrong, in both.

:::{admonition} Mix-up
:class: mixup

**First version:** bit 52 is a trick of `gemm9.cuh`, known only from its comments and from other kernels' tables of the same descriptor.

**Corrected:** it is documented. NVIDIA's manual lists bit 52 as the leading offset's mode, 0 for relative and 1 for absolute, and gives the 48-byte K as the reason. NVIDIA's own GB300 file sets it through `next_src`.

**The trap:** reading Pranjal's comment "K-steps 6 and 7 cross a 128-byte window boundary" as the sixth and seventh multiply. The numbers are places in the slot, in units of 16 bytes: atom 6 is the multiply at step 2, and atom 7 the one at step 5.
:::

### 2.2 Walk K

**Colfax.** The articles step K in whole stages, four multiplies to a stage in Blackwell 4. None covers a K step that doesn't divide the stage.

**In and out.** A tile's 8,192 values of K → one finished accumulator, then one commit to the accumulator-full barrier of both CTAs.

**One group of 768.** 768 is the least common multiple of an A/B slot's 256 and a scale slot's 192, so after it everything is back where it started. Both GB300 kernels write its eight multiplies out by hand:

| Step | Before it | K, within the group | A/B slot and byte | Scale slot, id | After it |
|---|---|---|---|---|---|
| 0 | wait for scale slot 0, copy it, free it; wait for A/B slot 0; on the tile's first, wait for the accumulator | 0–95 | 0, at 0 | 0, `00` | |
| 1 | | 96–191 | 0, at 48 | 0, `10` | |
| 2 | wait for scale slot 1, copy it, free it; wait for A/B slot 1 | 192–287 | 0, at 96, then 1 | 1, `00` | free A/B slot 0 |
| 3 | | 288–383 | 1, at 16 | 1, `10` | |
| 4 | wait for scale slot 2, copy it, free it | 384–479 | 1, at 64 | 2, `00` | |
| 5 | wait for A/B slot 2 | 480–575 | 1, at 112, then 2 | 2, `10` | |
| 6 | wait for scale slot 3, copy it, free it; free A/B slot 1 | 576–671 | 2, at 32 | 3, `00` | |
| 7 | | 672–767 | 2, at 80 | 3, `10` | free A/B slot 2 |

"Free" is a `tcgen05.commit`, which arrives only after the work issued before it is done. That is why a scale slot can be freed straight after its copies are issued, before the multiplies that use them.

**Match.** This is the closest match on the page. Both GB300 kernels were run on the same inputs in the simulator, $512 \times 512$ with K = 1,536, and everything the multiply warp sent to the Tensor Core was written down: 288 copies, 64 multiplies and 60 commits. The two lists of 412 are identical, entry by entry and bit by bit: every address, every 64-bit descriptor, every instruction descriptor, every mask. Even the place where A/B slot 1 is freed is the same, behind the last scale copy. Pranjal's comment calls it "this measured placement". NVIDIA's file has it there too. At K = 8,192 the lists are the same for the first 545 entries, which are the ten whole groups and the first four multiplies of what is left over, and then the kernels part, as below.

The order of the tiles doesn't disturb this, because the warp that multiplies never looks at a tile's place. It takes whatever the next slot holds.

**The end of K.** 8,192 is ten groups and 512 values more, and here the kernels part:

| | `gemm9.cuh` | GB300 file | B200 file |
|---|---|---|---|
| After the last whole group | 4 multiplies of 96 and 2 of 64: exactly 512 | a whole group again: 8 of 96 | nothing left over: 8,192 is 32 stages of 256 |
| Multiplies per tile | 84 + 2 = 86 | 88 | 128 |
| Zeros loaded for K past the end, per tile | 3,072 bytes of scales | 77,824 bytes | none |

- **The chip:** a tile of 8,192 takes a third fewer multiplies than with the B200 file. By [the article's](https://cudaforfun.substack.com/p/outperforming-cublas-on-nvfp4) table in *The K=96 MMA*, one of 96 takes no more cycles than one of 64 at this shape.
- **The author:** NVIDIA's GB300 file rounds K up to a whole group. TMA fills whatever lies past the matrix with zeros, a zero adds nothing, and the answer is the same. Pranjal stops at the last value, and finishes with K = 64 because 512 isn't a multiple of 96. Those two go back to the ordinary descriptor: bit 31 and bit 52 clear, and a scale id of `00`. This is the article's Optimisation 8.

**Match, again.** All three overwrite the accumulator on the tile's first multiply, the DSL with `tiled_mma.set(tcgen05.Field.ACCUMULATE, False)` and Pranjal with `acc_pred = 0`, and all commit once per tile to the accumulator-full barrier, multicast to both CTAs.

## 3. Hand the result out while the next tile starts

:::{admonition} Question
:class: question

Given that one tile's accumulator fills 256 of the 512 columns and the scales need some of the rest, how does the epilogue empty it into a $128 \times 256$ FP16 block of C per CTA while the multiply starts on the next tile, and where does the FP32 to FP16 conversion happen?
:::

### 3.1 Two accumulators that share columns

**Colfax.** No article explains a second accumulator, or two that share columns. The Cluster Launch Control article gives the reason for wanting one: in a persistent kernel, the epilogue of one tile can run alongside the main loop of the next.

**In and out.** A finished accumulator → freed columns, in two steps: first the columns the next accumulator shares, then the rest. Before it can start, the MMA warp has committed the tile (§2.2).

**Match.** All three kernels:

- place the second accumulator so that it overlaps the first by the scale columns (§1.1);
- read accumulator 0 from its last 32 columns to its first, and accumulator 1 from first to last, so that the shared columns are always read first;
- free the accumulator after the second read of 32 columns, once `tcgen05.wait::ld` says those reads have finished, even though six are still to come.

Two reads are 64 columns, enough to cover the 48 shared columns of the B200 file and the 36 of the other two. NVIDIA's files work the point out, `num_sf_tmem_cols // epi_tile_n`, which is 1 for both 48 and 36, and Pranjal writes `k == 1`.

[`dense_blockscaled_gemm_persistent.py`, lines 1448–1471](https://github.com/NVIDIA/cutlass/blob/3476ddb7bd6ca4161a0169103ceaa20ce0eb891f/examples/python/CuTeDSL/blackwell/dense_blockscaled_gemm_persistent.py#L1448-L1471)

```python
for subtile_idx in cutlass.range(subtile_cnt):
    real_subtile_idx = subtile_idx
    if cutlass.const_expr(self.overlapping_accum):
        # >> accumulator 0 is read from its last piece to its first
        if reverse_subtile:
            real_subtile_idx = (
                self.cta_tile_shape_mnk[1] // self.epi_tile_n
                - 1
                - subtile_idx
            )
    #
    # Load accumulator from tensor memory buffer to register
    #
    tTR_tAcc_mn = tTR_tAcc[(None, None, None, real_subtile_idx)]
    cute.copy(tiled_copy_t2r, tTR_tAcc_mn, tTR_rAcc)

    #
    # Async arrive accumulator buffer empty ealier when overlapping_accum is enabled
    #
    if cutlass.const_expr(self.overlapping_accum):
        # >> 48 // 32 = 1: after the second read
        if subtile_idx == self.iter_acc_early_release_in_epilogue:
            # Fence for TMEM load
            cute.arch.fence_view_async_tmem_load()
            acc_pipeline.consumer_release(acc_consumer_state)
            acc_consumer_state.advance()
```

[`gemm9.cuh`, lines 1537–1551](https://github.com/pranjalssh/fast.cu/blob/2dfe5e26aecfd9e5f27bf9d5837deea01acda24b/gb300/nvfp4/gemm9.cuh#L1537-L1551)

```cpp
for (int k = 0; k < EPI_BANDS; ++k) {
    // Buffer 0 drains high-to-low and buffer 1 low-to-high, so
    // their shared columns [220,256) drain first for both.
    const int parity = d_db & 1;
    const int band = (parity == 0) ? (EPI_BANDS - 1 - k) : k;
    const uint32_t taddr_n =
            tmem_base + uint32_t(band) * 32 + taddr_lane;
    uint32_t w[32];
    ptx::tcgen05_ld_32x32b_x32(taddr_n, w);
    // Return the old buffer as soon as its shared edge is out.
    // >> after the second band, as in the DSL
    if (k == 1) {
        ptx::tcgen05_wait_ld_then_arrive_release(
                &smem.hdr.acc_free, acc_free_rank,
                /*do_arrive=*/ptx::lane_id() == 0);
    }
```

**Without it.** With the accumulator freed after the first 32 columns, and an epilogue slow enough for the next tile to start, 767 of 262,144 values come out wrong in Pranjal's kernel and 639 in the GB300 file, all of them in the 4 shared columns that hadn't been read yet. With a faster epilogue the same broken kernels came out right, which makes it an easy mistake to miss.

**Where they differ.** Who arrives on the accumulator-free barrier.

- **Both GB300 kernels** expect 8 arrivals, one from each epilogue warp of the two CTAs, after the whole warp has run `tcgen05.wait::ld.sync.aligned`.
- **The B200 file** expects 256, every epilogue thread of both CTAs, read from its `mbarrier.init`.

:::{admonition} Mix-up
:class: mixup

**First version:** the two overlapping accumulators, [Optimisation 3](https://cudaforfun.substack.com/p/outperforming-cublas-on-nvfp4) of the article, look like Pranjal's own design.

**Corrected:** both of NVIDIA's files do the same for a 256-wide tile, with the same reversed order for accumulator 0 and the same early release after the second read.

**The trap:** Colfax's Blackwell 4 walks through the B200 file, with 256-wide tiles among its examples, but it is about the scales: it shows the accumulator only as one pointer, `tmem.retrieve_ptr`. The overlap is set up in `_setup_attributes` and used in the epilogue, which the article doesn't reach, and it appears only when the CTA's tile is 256 wide.
:::

### 3.2 Tensor memory to registers

**Colfax.** `tcgen05.ld` is run by a whole warp, and a warp can reach only its own quarter of the lanes: warp $w$ reads lanes $32w$ to $32w + 31$. The `32x32b` shape is 32 lanes by 32 bits for one warp, so each thread gets one lane, one row of the accumulator, and the number after it repeats that across columns: `.x32` reads 32 columns at once. See {doc}`Blackwell 1 <../colfax/blackwell-1>`, whose example uses `.x1`.

**In and out.** All three: 128 lanes × 32 FP32 columns of the accumulator → 32 FP32 registers in each of the 128 epilogue threads, one row each, 8 times per tile.

**Match.** All compile to `tcgen05.ld.sync.aligned.32x32b.x32.b32` in a loop, and the `tcgen05.wait::ld` that §3.1 puts before the early release. NVIDIA's piece of C, `epi_tile = (128, 32)`, is Pranjal's band of 32 columns.

### 3.3 Registers to global memory

**Colfax.** For a TMA store, threads write the tile into shared memory, fence with `fence.proxy.async.shared::cta` so that TMA sees their writes, synchronise, and one thread issues the store. `cp.async.bulk.wait_group.read` then says when the shared memory can be written again ({doc}`TMA <../colfax/tma>`). The Epilogue Visitor Trees article does this on Hopper in pieces, with a ring of buffers for them. Blackwell 1 stops at the registers. NVIDIA's example behind it then copies them straight to global memory ({doc}`its last lines <../colfax/blackwell-1>`), and the article leaves that step out.

**In and out.** 32 FP32 values per thread → FP16, converted with `cvt.rn.f16x2.f32` in all three → C in global memory, row-major.

| | `gemm9.cuh` | GB300 file | B200 file |
|---|---|---|---|
| Through | nothing | nothing | a 128 × 32 FP16 stage of shared memory, 8,192 bytes, one of 4 |
| Write | `st.global` `.L1::no_allocate` `.L2::evict_first` `.v8.b32`, 32 bytes, two per band | `st.global` `.L1::no_allocate` `.v4.b64`, 32 bytes, two per band | `st.shared.v4.b32`, `fence.proxy.async.shared::cta`, `bar.sync 1, 128` |
| To global memory | already there | already there | one TMA store of 128 × 32 from warp 0, `commit_group`, `wait_group.read 3` |
| Kept in L1, in L2 | no; first to be evicted | no; nothing said | the store's hint operand is 0 |

**Match.** The conversion, the row each thread owns, and between the two GB300 kernels the whole path: straight from registers, 32 bytes at a time, past L1. In the B200 file the fence, the barrier and the wait come in the order Colfax describes.

**Where they differ.**

- **Both GB300 kernels** spend no shared memory on C. The B200 file keeps 32,768 bytes for it, the size of one more slot of A and B. So the inputs get 228,864 bytes in place of 194,560, and the epilogue has no TMA store to wait for. The price is that the stores are spread out: a warp's 32 threads write to 32 different rows of C at once. The GB300 file can go through TMA too, with `--use_tma_store`, but its own description gives the direct store as how the kernel works, and its overlapping accumulators come only with that.
- **The author:** the cache hint. Pranjal marks the written lines to be the first thrown out of the L2, so that C, which nobody reads again, doesn't push out A and B. That is Optimisation 5 of [the article](https://cudaforfun.substack.com/p/outperforming-cublas-on-nvfp4). In the code's comments the hint needs a 256-bit store, which Optimisation 4 had already brought in. Both kernels have that one: 8 × 32 bits and 4 × 64 are the same 32 bytes.
- **The author:** the right-hand edge of C. Pranjal tests every 16 values against N, and falls back to 8 and then to single values at the edge. The GB300 file tests only where a band of 32 starts, then stores all of it.

**What that last one costs.** With N a multiple of 32, nothing. With any other N that NVIDIA's own check lets through, the last band of each row runs over its end. Pranjal's kernel gets every value right at the same size.

:::{admonition} Bug
:class: bug

**A size check looser than the code behind it.** The check in NVIDIA's GB300 file, `can_implement`, accepts any N that is a multiple of 16. The kernel's epilogue stores C in bands of 32 columns, tests only whether a band starts inside C, and then writes all of it.

- **What goes wrong:** with N = 528, the last band of each row starts at column 512 and ends at 543. Its last 16 values are zeros, and they land on the first 16 columns of the next row. After the last row they land past the end of the array. Which write wins, the zeros or the right values, depends on the order of the tiles.
- **When:** N is a multiple of 16 but not of 32, and the kernel class is called from your own code. NVIDIA's script doesn't get that far. After the check has passed N = 528, the script [promises the compiler](https://github.com/NVIDIA/cutlass/blob/3476ddb7bd6ca4161a0169103ceaa20ce0eb891f/examples/python/CuTeDSL/blackwell/sm103_dense_blockscaled_gemm_persistent.py#L2728-L2732) that N is a multiple of 64, and the library stops it there with an error. Without that promise, or with one of 16 to match the check, nothing stops it.

[Line 2466](https://github.com/NVIDIA/cutlass/blob/3476ddb7bd6ca4161a0169103ceaa20ce0eb891f/examples/python/CuTeDSL/blackwell/sm103_dense_blockscaled_gemm_persistent.py#L2466), at fault:

```python
or not check_contigous_alignment(c_dtype, c_major == "m", (m, n, l), 32)
# >> 32 bytes of a row of C are 16 values of 16 bits: half a band
```

The fix asks for a whole band:

```python
or not check_contigous_alignment(c_dtype, c_major == "m", (m, n, l), 64)
# >> changed: 64 bytes are 32 values. N = 528 is now refused, 512 and 544 are not
```

**How sure:** the kernel compiles to the same code, byte for byte, with the script's promise of 64 and with one of 16. In the simulator, at 512 × 528, 8,176 of 270,336 values come out wrong and 16 more are written past the end. At N = 512, 544 and 576 none do. Nothing ran on a real GPU.

Found by Claude.
:::

## 4. Keep every SM busy, then finish

:::{admonition} Question
:class: question

Given that there are $32 \times 32 = 1{,}024$ output tiles and 76 pairs of SMs on a GB300, how does each pair learn which tiles are its own, and how does a pair finish without freeing tensor memory that its partner still uses?
:::

### 4.1 The persistent loop and the tile order

**Colfax.** A persistent kernel launches as many clusters as fit at once, and each takes every $G$-th tile, where $G$ is the number of clusters ({doc}`Cluster Launch Control <../colfax/cluster-launch-control>`, {doc}`Hopper 3 <../colfax/hopper-3>`). Each warp role runs the same loop and reaches the same tiles without talking to the others.

**In and out.** A cluster's number → its list of tiles, fixed before the first starts.

**Match.** All step by the number of clusters, and every role of a CTA runs its own copy of the loop: the DSL's warps each take a `StaticPersistentTileScheduler`, and Pranjal's roles each loop `for (int t = cluster_id; t < total_tiles; t += num_clusters)`. None uses Cluster Launch Control.

**Where they differ: the author.** Which tile the $t$-th step is. NVIDIA's scheduler numbers the tiles down each column of C, in both files ({doc}`block-scaled scheduler <../block-scaled/scheduler>`). Pranjal's reads a table built on the host, so that each half of the GPU works on rows of A that stay in its own half of the L2 ({doc}`scheduler <scheduler>`). A GB300 is two dies, and NVIDIA's GB300 file doesn't use that fact. This is the article's Optimisation 9, and the part of `gemm9.cuh` that has no counterpart in NVIDIA's examples. Each block also checks that it landed on the side the table planned for it, and adds one to a counter if it didn't.

NVIDIA's grid is the number of clusters the driver says can run at once, passed as `max_active_clusters`. The compiled kernel doesn't depend on it.

### 4.2 The end of the kernel

**Colfax.** The FlashAttention-4 article says that one thread of the leader CTA launches a pair multiply, but both CTAs must stay active while it is in flight. Each CTA holds its half of the accumulator in its own tensor memory ({doc}`Blackwell 2 <../colfax/blackwell-2>`), so neither may free tensor memory while the other's work can still write to it.

**In and out.** The last tile → all 512 columns freed in both CTAs, and no load, commit or store left in flight.

**Match.** The handshake before tensor memory is freed is the same in all three. The four epilogue warps meet on a named barrier of 128 threads, number 3 in both GB300 kernels. Warp 0 gives up its right to allocate with `tcgen05.relinquish_alloc_permit`, arrives on the other CTA's barrier (`mapa`, then `mbarrier.arrive…shared::cluster`), waits for its own, which expects 32 arrivals, and frees 512 columns with `tcgen05.dealloc.cta_group::2`.

**Why the loaders wait before they leave.** The MMA warp runs in the even CTA only, and its commits free the slots in both. If the odd CTA had already gone, the last commits would arrive in shared memory that no longer exists. So each loader stays until its slots have been freed. CUTLASS's C++ says it in a comment on the same step, `producer_tail`: it "Prevents early exit of producer blocks in Cluster."

**Where they differ: the author.**

- NVIDIA's loaders wait for every slot of their ring to be free. Pranjal's wait for the last slot they filled, which is enough, because the slots are freed in order.
- Pranjal's loaders then arm that slot's ready barrier once more, with no load behind it: 50 times for 48 loads in the simulated run, one extra per loader. Nothing waits on it, and nothing changes without it. The comment calls it "one clean-shutdown expect_tx" ({doc}`pipelines <pipelines>`). NVIDIA's files, and `producer_tail`, only wait.
- The B200 file gives up the allocation permit before its named barrier and not after it. Its epilogue also waits for the last TMA store, with `wait_group.read 0`.

## What the check found

**The same in all three kernels.**

1. The multiply instruction, the scale copy, its source descriptor, and the read of tensor memory.
2. The layout of A, B and the scales in global memory, and the multicast: SFB to both CTAs, nothing else.
3. The shared-memory swizzle and stride of A and B.
4. Two accumulators that overlap by the scale columns, read in the same order and freed at the same point.
5. The allocation, its barrier 2 of 160 threads, and the handshake across the pair at the end.

**The same in the two GB300 kernels only.**

1. The seven warps and their numbers.
2. Two rings of 6 and 7 slots, and every address in shared memory and tensor memory.
3. K = 96, groups of 768 and the order of the eight multiplies. With K a multiple of 768, every operation the multiply warp issues, bit for bit.
4. The scale ids and the absolute leading offset.
5. C straight from registers to global memory, past L1.

**Pranjal's own.**

1. The order of the tiles, for an L2 in two halves (§4.1).
2. K finished with multiplies of 64 and nothing loaded past the last one (§2.2).
3. `evict_first` on the store, and a check against N on every store (§3.3).
4. No early look at the next slot's barrier (§1.5).
5. A loaded in the multicast form with a mask of one (§1.2), and the extra ready barrier at the end (§4.2).

**What no Colfax article explains.**

1. Two accumulators that share columns, and when they are freed (§3.1).
2. The store on Blackwell (§3.3). The Hopper articles explain the way through shared memory, and none explains the direct one.
3. The warp for the scales alone (§1.3).
4. K = 96: the scale id `10`, the absolute leading offset, and groups of 768 (§2). The manual covers the first two.
5. The L2 in two halves (§4.1). Pranjal's article does.

## What was checked, and what wasn't

- **Compiled.** Both of NVIDIA's files with `nvidia-cutlass-dsl` 4.9.1, the B200 file for `sm_100a` and `sm_103a` and the GB300 file for `sm_103a`, from pointers with no data behind them, with their tile, stage and column counts printed from inside their setup. `gemm9.cuh` with nvcc 13.5 for `sm_103a`.
- **Read from the PTX.** Every instruction named on this page, the thread counts, every barrier's arrival count, the expected bytes, the descriptors, and the second accumulator's columns 208 and 220.
- **Run, in a simulator.** There was no GPU here. A simulator written for this page runs the compiled PTX of all three kernels for one pair of CTAs: every thread, both CTAs' shared and tensor memory, the barriers, and the tensor-memory instructions as the manual describes them. At $512 \times 512$ with K = 1,280, 1,536 and 8,192, each kernel gave all 262,144 values right and wrote each one exactly once. At K = 1,280 that also held in six more runs, with loads landing in random order, multiplies finishing late and the warps taking their turns in other orders.
- **The simulator can tell right from wrong.** The "Without it" counts above are the same runs with one thing broken. All of them failed.
- **The sizes of C.** NVIDIA's GB300 file was also compiled the way its script does it, with the sizes left open and N promised to be a multiple of 64. It gives 0 wrong values at N = 512, 544 and 576, and 8,176 at N = 528, a size the script itself stops at.
- **Assembled.** `.block16` against `.scale_vec::4X`, and `.collector::a::discard` against nothing: the same machine code. A TMA load with and without `.cta_group::2`: different.
- **Read in the manual.** PTX ISA 9.5: the absolute address mode, the descriptor tables, the block-scaling figures, and the list of instruction pairs the pipeline keeps in order.
- **Read on Colfax's site.** The articles in the first table, for every point this page takes from them.
- **Not checked.** Nothing ran on a GPU. So there are no speeds here, and the simulator shows that the code does what the manual says should work, not what a GB300 does. It models one pair, so nothing about how 76 pairs share the L2. The tile table's effect on the two halves of the L2 rests on the article's measurements.

## Licence

`gemm9.cuh` and `main.cu` are from [fast.cu](https://github.com/pranjalssh/fast.cu), copyright (c) 2024 Pranjal Shankhdhar, used under its MIT licence. The lines of `dense_blockscaled_gemm_persistent.py` and `sm103_dense_blockscaled_gemm_persistent.py` are from [CUTLASS](https://github.com/NVIDIA/cutlass), copyright (c) 2025 - 2026 NVIDIA CORPORATION & AFFILIATES, used under its [BSD-3-Clause licence](https://github.com/VerySmallBrain/llm-systems/blob/main/LICENSE-cutlass). The CuTe DSL library itself is under NVIDIA's own licence, so its code is described here and not quoted. The Colfax articles are on Colfax's site and are only linked and described.
