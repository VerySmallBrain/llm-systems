# Beside NVIDIA's CuTe DSL

The code from Pranjal's `matmul_11.cuh` on this page uses your variable names: {doc}`all the changes <source>`.

:::{admonition} Overview
:class: overview

- The same H100 GEMM written twice: Pranjal's `matmul_11.cuh` spells out every Hopper instruction by hand, and NVIDIA's CuTe DSL example `dense_gemm_persistent.py` asks a library for each piece. Colfax's Hopper articles explain what both are doing.
- Run with Pranjal's settings, NVIDIA's kernel compiles to the same tile (128 × 256 × 64), the same `m64n256k16` instruction, the same two consumer warpgroups, the same 2 × 1 cluster with B multicast, and a wgmma descriptor that is bit for bit the same.
- They differ in how many stages they keep, how the output tile leaves, how the multicast is split, how tiles are handed out and how the pipeline is started and ended.
- NVIDIA's kernel has four waits or fences around the output tile and the exit that Pranjal's leaves out. The article's results show they don't bite in its run. [Section 10](#10-what-matmul_11-leaves-out-and-what-covers-it) says what each one is for, what stands in for it, and the lines that add it. The bugs among them are [in boxes](#three-bugs-to-recognise).
:::

This page pairs two representations of one kernel. **Representation 1** is Pranjal Shankhdhar's [`matmul_11.cuh`](https://github.com/pranjalssh/fast.cu/blob/2dfe5e26aecfd9e5f27bf9d5837deea01acda24b/h100/matmul/matmul_11.cuh) at fast.cu commit `2dfe5e2`, the kernel taken apart on the pages before this one. It is taken as working, as [the article](https://cudaforfun.substack.com/p/outperforming-cublas-on-h100-a-worklog) reports. **Representation 2** is NVIDIA's [`dense_gemm_persistent.py`](https://github.com/NVIDIA/cutlass/blob/c01754ffdfe8dfb16b5e26b73ffea8028f687a55/examples/python/CuTeDSL/cute/hopper/kernel/dense_gemm/dense_gemm_persistent.py) at CUTLASS commit `c01754f`, written in the CuTe DSL, CUTLASS's Python language for kernels. Its {doc}`complete source <source>` is the first page of this group. **The description** is Colfax Research's four Hopper tutorials, in new words, with links to the pages of this course that follow each one.

Comments marked `>>` are added here.

## Is this a Colfax article?

No, and it can't be matched to one article. Three things differ:

- **Colfax writes four articles, one per topic:** {doc}`TMA <../colfax/tma>`, {doc}`WGMMA <../colfax/hopper-1>`, {doc}`pipelining <../colfax/hopper-2>` and {doc}`persistent kernels and Stream-K <../colfax/hopper-3>`. None of them walks through one whole kernel from start to end.
- **Colfax's code is CUTLASS C++ with CuTe**, the C++ templates, not the Python CuTe DSL. The two share their ideas and most names. Where the C++ tutorials call `make_tma_copy`, the DSL example calls `make_tiled_tma_atom`; where they call `make_tiled_mma`, it calls a helper, `make_trivial_tiled_mma`; `PipelineTmaAsync` keeps its name. The lines are different.
- **Colfax's pipelining kernels are simpler.** The article's own kernels use 2 stages and no persistent loop, though their tiles are larger. The kernel it measures as the fastest, from the CUTLASS profiler, is the one that matches both files here: its name contains `128x256x64_2x1x1` and `warpspecialized_cooperative_epi_tma`, a 128 × 256 × 64 tile, a 2 × 1 × 1 cluster, two consumer warpgroups sharing the tile, and a TMA epilogue. The rest of the name matches too: `f16` inputs and output with an `f32` accumulator, and `tnn`, the profiler's letters for A row-major and B and C column-major.

So the pairing is: the two files match each other line for line where they can, and each part of them maps to one Colfax article.

| Part of the kernel | Colfax article | Course page |
|---|---|---|
| Tensor maps, TMA loads, multicast, the TMA store | [TMA](https://research.colfax-intl.com/tutorial-hopper-tma/) | {doc}`TMA <../colfax/tma>` |
| Shared-memory layout, swizzle, the wgmma descriptor, the multiply, its fences | [WGMMA](https://research.colfax-intl.com/cutlass-tutorial-wgmma-hopper/) | {doc}`Hopper 1 <../colfax/hopper-1>` |
| Full and empty barriers, producer and consumers, the register split | [Pipelining](https://research.colfax-intl.com/cutlass-tutorial-design-of-a-gemm-kernel/) | {doc}`Hopper 2 <../colfax/hopper-2>` |
| The persistent loop and the order of tiles | [Persistent kernels and Stream-K](https://research.colfax-intl.com/cutlass-tutorial-persistent-kernels-and-stream-k/) | {doc}`Hopper 3 <../colfax/hopper-3>` |

## The settings that make them the same kernel

NVIDIA's example is a general kernel with options. Pranjal's is one fixed kernel. These options turn the first into the second:

```bash
# >> NVIDIA's example with matmul_11.cuh's sizes and layouts
python dense_gemm_persistent.py --mnkl 4096,4096,4096,1 \
  --tile_shape_mn 128,256 --cluster_shape_mn 2,1 \
  --a_dtype Float16 --b_dtype Float16 --c_dtype Float16 --acc_dtype Float32 \
  --a_major k --b_major k --c_major m
```

- **A and B are K-major.** Pranjal's A is row-major $M \times K$ and B column-major $K \times N$, so both have K contiguous.
- **C is M-major.** Pranjal's C is column-major, so `--c_major m`. The example's default is `n`.
- **Float16, not BF16.** The example's `is_valid_dtypes` accepts `Float16` but not `BFloat16`, so the instruction becomes `f32.f16.f16` in place of Pranjal's `f32.bf16.bf16`. Both are 16 bits, so every size on this page is the same.

With these settings the kernel was compiled here without a GPU, and its PTX read. The second column is what the compiler produced:

| | `matmul_11.cuh` | `dense_gemm_persistent.py`, compiled |
|---|---|---|
| Output tile | $B_M \times B_N \times B_K = 128 \times 256 \times 64$ | `tile_shape_mnk = (128, 256, 64)` |
| Threads | 384: one producer and two consumer warpgroups | `.reqntid 384`, `atom_layout_mnk = (2, 1, 1)` |
| Instruction | `wgmma.mma_async.sync.aligned.m64n256k16.f32.bf16.bf16` | `wgmma.mma_async.sync.aligned.m64n256k16.f32.f16.f16` |
| Rows per consumer | 64, one wgmma height | 64 |
| Cluster | 2 × 1, B multicast | 2 × 1, B multicast (`num_mcast_ctas_b = 2`) |
| A and B stages | 3 | 4 |
| C in shared memory | one 128 × 256 tile, 64 KB | four 128 × 32 pieces, 8 KB each |
| Registers, producer / consumer | 24 / 240 | 40 / 232 |
| Shared memory used | 213,632 bytes | 230,400 bytes |
| Blocks launched | 128 | as many clusters as the GPU reports can run at once, at most 66 on an H100 SXM |
| Tile order | a Hilbert curve, listed on the host | in order of a linear index, M first |

The two register splits add up to the same total: $128 \times 24 + 256 \times 240 = 128 \times 40 + 256 \times 232 = 64{,}512$ registers, just under the 65,536 of the register file. The stage counts differ because of C. NVIDIA's formula is what is left after 1 KB for barriers and 32 KB for the four C pieces, divided by 48 KB per stage: $\lfloor (232{,}448 - 1{,}024 - 32{,}768) / 49{,}152 \rfloor = 4$. Pranjal keeps a whole 64 KB C tile, and a fourth stage would then need 262,784 bytes, more than the 232,448 an H100 block can have.

The total of 64,512 is not a coincidence either. Both kernels launch every thread with 168 registers, and the split only moves registers between warpgroups, so neither can end up with more than $168 \times 384 = 64{,}512$. [Section 7](#7-warp-specialisation-and-the-register-split) follows that through.

## How each stage is laid out

This page follows the {doc}`method of the nano-vLLM course <../../nano-vllm/methodology>`, changed for two representations of one kernel. Each stage opens with the question it answers. An **In and out** table then gives, for both representations, what the stage receives, what it produces, where that lives and in what layout, and what has to happen before it can start. Both columns should agree on everything but the names. Where they don't, **Where they differ** says so.

## The whole kernel in order

The stages below are sorted by topic, so they don't run in the order they are numbered. This is the order in which each thing happens, with each version's name for it:

| When | `matmul_11.cuh` | `dense_gemm_persistent.py` | Section |
|---|---|---|---|
| On the host | `create_tensor_map`, then `createHilbert` fills each cluster's list of tiles | `make_tiled_tma_atom`, then a grid of as many clusters as fit | 1, 9 |
| At the start, once | `init_barrier`, then a cluster barrier | `PipelineTmaAsync.create`, then `pipeline_init_arrive` and `pipeline_init_wait` | 4 |
| Next, once | `setmaxnreg`: producer down, consumers up | the same | 7 |
| 64 times per output tile, in the producer | wait for a free stage, arrive with the byte count, load A and B | `producer_acquire`, two `cute.copy` | 1, 2, 5 |
| 64 times per output tile, in each consumer, at the same time | wait for a full stage, 4 wgmmas, give a stage back | `consumer_wait`, 4 `cute.gemm`, `consumer_release` | 3, 6 |
| Once per output tile, in the consumers | convert to BF16, write shared memory, one TMA store | eight pieces, each converted, written and stored | 8 |
| After each tile | the next entry of the list | the next linear index | 9 |
| At the end, once | return | wait for the last stores and the last empty barriers, then return | 10 |

## The running example

Every In and out table follows the same piece of work:

- **Cluster 0, CTA rank 1:** the second CTA of the first cluster. In both kernels its first output tile is rows 128 to 255 and columns 0 to 255. The cluster's first 256 × 256 tile is cluster tile (0, 0) in both, and rank 1 has its lower half.
- **K tile 1:** K = 64 to 127. It lands in **stage 1** in both, because K tile 0 of the first tile went to stage 0.
- **Consumer 2:** the second consumer warpgroup, threads 256 to 383. It computes rows 192 to 255 of the output tile.
- **Thread 256:** the first thread of consumer 2, for the accumulators and the stores. Section 8 follows one of its values, C[192, 9], from a register to global memory.

The kernels part ways at the second tile. Pranjal's cluster 0 goes on to cluster tiles (0, 8), (8, 8) and (15, 7) along its Hilbert curve, as the {doc}`Scheduler <scheduler>` page lists. NVIDIA's goes on to (2, 4), (4, 8) and (6, 12): every 66th cluster tile, counted down M first.

## 1. Describing the tensors: tensor maps and TMA atoms

:::{admonition} Question
:class: question

How does each representation tell the TMA unit where A, B and C are in global memory, and what shape of tile to copy?
:::

**In and out.**

| | `matmul_11.cuh` | `dense_gemm_persistent.py` |
|---|---|---|
| In | pointers to A, B and C in global memory, each 4096 × 4096, BF16 | CuTe tensors `a`, `b` and `c`, Float16, with a third mode L = 1 for the batch |
| Out | three `CUtensorMap`s. Boxes: A 64 × 128 × 1, B 64 × 256 × 1, C 64 × 256 × 2 | three TMA atoms, each holding a tensor map. Boxes, read from the compiler's output: A 64 × 128, B 64 × 256, which the multicast splits into 64 × 128 per CTA, C 64 × 32 |
| Where | built on the host, then passed as kernel parameters | built on the host by the library, then passed as kernel parameters |
| Before it can start | nothing | nothing |

**What Colfax explains.** A TMA copy is done in two steps, unlike an ordinary CuTe copy. First the host builds a descriptor, a `CUtensorMap`, from the global tensor and the shape the tile will have in shared memory. Then the kernel issues copies that only name the descriptor, a tile coordinate and a barrier. The descriptor reaches the kernel as a `const __grid_constant__` parameter, so that the kernel uses the copy the launch put in parameter memory and never makes one of its own. The copy works on coordinates, not pointers, which is why the hardware can drop the parts of a tile that fall outside the matrix. The one firm rule is on strides: stride 1 in the contiguous dimension, every other stride a multiple of 16 bytes. See {doc}`TMA <../colfax/tma>`.

**CuTe DSL.** The host side asks for an atom per tensor. The library builds the tensor map from the tensor and the shared-memory layout of one stage:

[`dense_gemm_persistent.py`, lines 1244–1258](https://github.com/NVIDIA/cutlass/blob/c01754ffdfe8dfb16b5e26b73ffea8028f687a55/examples/python/CuTeDSL/cute/hopper/kernel/dense_gemm/dense_gemm_persistent.py#L1244-L1258)

```python
op = (
    cute.nvgpu.cpasync.CopyBulkTensorTileG2SOp()
    if mcast_dim == 1
    else cute.nvgpu.cpasync.CopyBulkTensorTileG2SMulticastOp()
)
# >> one stage of the staged layout: the tile TMA writes each time
smem_layout = cute.slice_(smem_layout_staged, (None, None, 0))
tma_atom, tma_tensor = cute.nvgpu.cpasync.make_tiled_tma_atom(
    op,
    tensor,
    smem_layout,
    smem_tile,
    num_multicast=mcast_dim,
)
return tma_atom, tma_tensor
```

**Pranjal.** The same descriptor, written out for the driver call:

[`matmul_11.cuh`, lines 32–50](https://github.com/pranjalssh/fast.cu/blob/2dfe5e26aecfd9e5f27bf9d5837deea01acda24b/h100/matmul/matmul_11.cuh#L32-L50)

```cpp
template <int BlockMajorSize, int BlockMinorSize, bool swizzle=true>
__host__ static inline CUtensorMap create_tensor_map(bf16* gmem_ptr, int global_height, int global_width) {
    CUtensorMap tma_map;
    void* gmem_address = (void*)gmem_ptr;
    static_assert(BlockMinorSize >= 64);
    assert(global_width % 64 == 0);
    // >> three dimensions: 64 contiguous elements, then rows, then groups of 64 columns
    uint64_t gmem_prob_shape[5] = {64, (uint64_t)global_height, (uint64_t)global_width/64, 1, 1};
    uint64_t gmem_prob_stride[5] = {sizeof(bf16) * global_width, 64*sizeof(bf16), 0, 0, 0};
    uint32_t smem_box_shape[5] = {64, uint32_t(BlockMajorSize), uint32_t(BlockMinorSize/64), 1, 1};
    uint32_t smem_box_stride[5] = {1, 1, 1, 1, 1};

    CUresult result = cuTensorMapEncodeTiled(
        &tma_map, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 3, gmem_address, gmem_prob_shape,
        gmem_prob_stride, smem_box_shape, smem_box_stride, CU_TENSOR_MAP_INTERLEAVE_NONE,
        swizzle ? CU_TENSOR_MAP_SWIZZLE_128B : CU_TENSOR_MAP_SWIZZLE_NONE, CU_TENSOR_MAP_L2_PROMOTION_NONE, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);

    assert(result == CUDA_SUCCESS);
    return tma_map;
}
```

[`matmul_11.cuh`, lines 612–614](https://github.com/pranjalssh/fast.cu/blob/2dfe5e26aecfd9e5f27bf9d5837deea01acda24b/h100/matmul/matmul_11.cuh#L612-L614)

```cpp
d_tma_map_A = create_tensor_map<BM, BK>(A, M, K);
d_tma_map_B = create_tensor_map<BN, BK>(B, N, K);
// >> C without swizzle, because the consumers write it with plain stores
d_tma_map_C = create_tensor_map<BN, BM, false>(C, N, M);
```

**How they line up.**

| CuTe DSL | Pranjal |
|---|---|
| `make_tiled_tma_atom(op, tensor, smem_layout, smem_tile)` | `cuTensorMapEncodeTiled(...)` in `create_tensor_map` |
| the swizzle, read from `smem_layout` | `CU_TENSOR_MAP_SWIZZLE_128B` |
| `CopyBulkTensorTileG2SMulticastOp` for B, because `mcast_dim = 2` | `load_async_multicast`, chosen by `if constexpr (CLUSTER_M > 1)` |
| `CopyBulkTensorTileS2GOp` for C | the same `create_tensor_map`, used by `store_async` |
| `tma_atom` passed to the kernel | `const __grid_constant__ CUtensorMap` parameters |
| `prefetch_descriptor` on all three atoms, in warp 0 | nothing |

**Where they differ.**

- **Two dimensions against three.** The compiled DSL kernel loads A and B with `cp.async.bulk.tensor.2d`. Pranjal always uses a 3D map, because a box with 128-byte swizzle can be at most 128 bytes wide in its first dimension, 64 BF16 values; the comment in the code says 2D only works up to 64 columns. With $B_K = 64$ the third dimension is 1, so here it changes nothing.
- **C's box.** Pranjal's C map covers the whole 128 × 256 tile in one store. NVIDIA's covers a 64 × 32 piece, and the compiled kernel issues two of them for each 128 × 32 piece of the epilogue.

## 2. Shared-memory layout and swizzle

:::{admonition} Question
:class: question

What layout must A and B have in shared memory for wgmma to read them, and which part of each program sets it?
:::

**In and out.**

| | `matmul_11.cuh` | `dense_gemm_persistent.py` |
|---|---|---|
| In | one K strip of A, 128 × 64, arriving by TMA | the same |
| Out | stage 1 of A at byte 16,384 of `SMem`: 128 rows of 64 values, one row per 128 bytes, in the 128-byte swizzle | stage 1 of A at byte 17,408: the barriers come first, then A starts at the next 1,024-byte boundary. The layout, printed by the DSL: `S<3,4,3> o 0 o ((8,16),(64,1),(1,4)):((64,512),(1,0),(0,8192))` |
| Set by | the tensor map's `CU_TENSOR_MAP_SWIZZLE_128B` | the `K_SW128` layout atom; the tensor map is built from it |
| Before it can start | the buffer is free: see stage 4 | the same |

The printed layout is Colfax's K-major example with 4 stages in place of 3: rows 64 values apart, in 16 groups of 8, and stages 8,192 values apart.

**What Colfax explains.** wgmma can't read just any layout. Shared memory has to be built from one of eight layout atoms, MN-major or K-major, with no swizzle or a 32, 64 or 128-byte swizzle, and then repeated over the tile with `tile_to_shape`. The atom's contiguous length in bytes equals the swizzle width, or 16 bytes with no swizzle. For 16-bit values with a 128-byte swizzle, that is 64 values. For a K-major tile of 128 × 64 over 3 stages, Colfax shows the result `(_128,_64,_3):(_64,_1,_8192)`: 64 values of K side by side, the next row 64 values on, and the next stage 8,192 values on. See {doc}`Hopper 1 <../colfax/hopper-1>`.

**CuTe DSL.** The example asks which atom fits, then tiles it:

[`dense_gemm_persistent.py`, lines 1099–1118](https://github.com/NVIDIA/cutlass/blob/c01754ffdfe8dfb16b5e26b73ffea8028f687a55/examples/python/CuTeDSL/cute/hopper/kernel/dense_gemm/dense_gemm_persistent.py#L1099-L1118)

```python
a_is_k_major = (
    a_layout.sm90_mma_major_mode() == cute.nvgpu.warpgroup.OperandMajorMode.K
)
b_is_k_major = (
    b_layout.sm90_mma_major_mode() == cute.nvgpu.warpgroup.OperandMajorMode.K
)
# >> 64 for K-major A: the length of the contiguous mode
a_major_mode_size = tile_shape_mnk[2 if a_is_k_major else 0]
a_smem_layout_atom = cute.nvgpu.warpgroup.make_smem_layout_atom(
    sm90_utils.get_smem_layout_atom(
        a_layout,
        a_dtype,
        a_major_mode_size,
    ),
    a_dtype,
)
a_smem_layout_staged = cute.tile_to_shape(
    a_smem_layout_atom,
    cute.append(a_smem_shape, ab_stage),
    order=(0, 1, 2) if a_is_k_major else (1, 0, 2),
)
```

`get_smem_layout_atom` picks the widest swizzle whose width divides the contiguous mode. Here that is $64 \times 16 = 1{,}024$ bits, exactly 128 bytes, so the atom is `K_SW128`.

**Pranjal.** The layout isn't written anywhere. It is what TMA produces with `CU_TENSOR_MAP_SWIZZLE_128B` and a 64-value first dimension, and the buffers are plain arrays:

[`matmul_11.cuh`, lines 334–341](https://github.com/pranjalssh/fast.cu/blob/2dfe5e26aecfd9e5f27bf9d5837deea01acda24b/h100/matmul/matmul_11.cuh#L334-L341)

```cpp
template <int BM, int BN, int BK, int QSIZE>
struct SMem {
    alignas(128) bf16 A[BM*BK*QSIZE];
    alignas(128) bf16 B[BK*BN*QSIZE];
    alignas(128) bf16 C[BN*BM];
    alignas(8) uint64_t full[QSIZE], empty[QSIZE];
    int space[SPACE_LEN];
};
```

**Where they differ.** NVIDIA aligns each buffer to 1,024 bytes (`buffer_align_bytes = 1024`, and the PTX declares `.align 1024`). That is the size of one 128-byte swizzle pattern, 8 rows of 128 bytes. Pranjal asks only for 128 bytes. A is at offset 0 and B at 49,152, both multiples of 1,024, so the buffers sit on pattern boundaries as long as dynamic shared memory itself starts on one. The declaration, `__align__(128)`, doesn't ask for that.

This matters for the descriptor. It has a base offset field for a layout that starts part of the way into a pattern, and Pranjal's descriptor leaves it 0. PTX allows 0 only when the address is a multiple of 1,024 bytes for this swizzle; otherwise the field has to hold the address divided by 128, modulo 8. In the compiled kernel, dynamic shared memory starts at byte 1,024 of the block's shared memory, so 0 is the right value. It comes from where the compiler puts the buffer, not from what the code asks for. `__align__(1024)` would ask for it.

## 3. The multiply: descriptor and TiledMMA

:::{admonition} Question
:class: question

How does a warpgroup point wgmma at its share of the tile, and where does the product go?
:::

**In and out.**

| | `matmul_11.cuh` | `dense_gemm_persistent.py` |
|---|---|---|
| In | stage 1 of A and B | the same |
| Points with | four A descriptors, starting 8,192 bytes into the stage (rows 64 to 127 of the tile) and 32 bytes apart; four B descriptors, starting at the stage, 32 bytes apart | the same descriptors, read from `tCrA` and `tCrB` |
| Out | 128 FP32 values in each thread of consumer 2, together rows 192 to 255 and columns 0 to 255 of the output | the same, in `accumulators` |
| Before it can start | stage 1's full barrier completes its phase 0 | the same |

**What Colfax explains.** One wgmma is issued by a warpgroup, 128 threads, and covers $64 \times N \times 16$ for 16-bit values. B always comes from shared memory and A can, and the accumulator always lives in registers. The instruction doesn't take pointers to shared memory but 64-bit descriptors. A descriptor holds the start address, a leading byte offset, a stride byte offset, the swizzle mode and a base offset. For K-major with a 128-byte swizzle the stride byte offset is 1,024 bytes, the distance from one group of 8 rows to the next. The leading byte offset isn't used for a K-major layout with a swizzle, because the step along K is fixed. In CuTe, `make_fragment_A` doesn't copy any values: reading `tCrA` gives these descriptors, one per instruction. Passing a `2 × 1 × 1` atom layout to `make_tiled_mma` splits M between two warpgroups. See {doc}`Hopper 1 <../colfax/hopper-1>`.

**CuTe DSL.**

[`dense_gemm_persistent.py`, lines 348–363](https://github.com/NVIDIA/cutlass/blob/c01754ffdfe8dfb16b5e26b73ffea8028f687a55/examples/python/CuTeDSL/cute/hopper/kernel/dense_gemm/dense_gemm_persistent.py#L348-L363)

```python
self.tiled_mma = sm90_utils.make_trivial_tiled_mma(
    self.a_dtype,
    self.b_dtype,
    self.a_layout.sm90_mma_major_mode(),
    self.b_layout.sm90_mma_major_mode(),
    self.acc_dtype,
    self.atom_layout_mnk,      # >> (2, 1, 1): two warpgroups along M
    tiler_mn=(64, self.tile_shape_mnk[1]),   # >> 64 x 256 per warpgroup
)
mma_inst_shape_k = cute.size(self.tiled_mma.shape_mnk, mode=[2])
mma_inst_tile_k = 4
# >> B_K = 16 x 4 = 64: four instructions along K per stage
self.tile_shape_mnk = (
    self.tile_shape_mnk[0],
    self.tile_shape_mnk[1],
    mma_inst_shape_k * mma_inst_tile_k,
)
```

[`dense_gemm_persistent.py`, lines 706–714](https://github.com/NVIDIA/cutlass/blob/c01754ffdfe8dfb16b5e26b73ffea8028f687a55/examples/python/CuTeDSL/cute/hopper/kernel/dense_gemm/dense_gemm_persistent.py#L706-L714)

```python
# Make fragments
tCsA = thr_mma.partition_A(sA)
tCsB = thr_mma.partition_B(sB)
tCrA = tiled_mma.make_fragment_A(tCsA)   # >> descriptors, not values
tCrB = tiled_mma.make_fragment_B(tCsB)

tCgC = thr_mma.partition_C(gC_mnl)
acc_shape = tCgC.shape[:3]
accumulators = cute.make_rmem_tensor(acc_shape, self.acc_dtype)
```

**Pranjal.** The descriptor is built by hand from the PTX guide:

[`matmul_11.cuh`, lines 4–18](https://github.com/pranjalssh/fast.cu/blob/2dfe5e26aecfd9e5f27bf9d5837deea01acda24b/h100/matmul/matmul_11.cuh#L4-L18)

```cpp
__device__ static inline uint64_t matrix_descriptor_encode(uint64_t x) {
    return (((x) & 0x3FFFF) >> 0x4);
}

// Descriptor for a shared memory matrix.
// Implementation is derived from PTX guide: https://docs.nvidia.com/cuda/parallel-thread-execution/#matrix-descriptor-format
__device__ uint64_t make_smem_desc(bf16* ptr) {
    // Convert shared memory pointer to integer
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
    uint64_t desc = matrix_descriptor_encode(addr);
    desc |= matrix_descriptor_encode((uint64_t)16) << 16;   // >> leading byte offset, 16 bytes
    desc |= matrix_descriptor_encode((uint64_t)1024) << 32; // >> stride byte offset, 1,024 bytes
    desc |= 1llu << 62; // 128B swizzle
    return desc;
}
```

The accumulator is a plain array, `float TMTN_acc[WGM/WGMMA_M][WGMMA_N/16][8]`, that is $1 \times 16 \times 8 = 128$ floats per thread, and the multiply is `wgmma256`, the PTX instruction with its 128 accumulator registers written out one by one.

**The descriptors are the same bits.** In the compiled DSL kernel, the descriptor is the shifted address ORed with one constant, `4611686293305360384`. Taken apart by field:

| Field | Bits | NVIDIA's constant | Pranjal's `make_smem_desc` |
|---|---|---|---|
| Start address, in 16-byte units | 0–13 | from the address | from the address |
| Leading byte offset | 16–29 | 1, 16 bytes | 1, 16 bytes |
| Stride byte offset | 32–45 | 64, 1,024 bytes | 64, 1,024 bytes |
| Base offset | 49–51 | 0 | 0 |
| Swizzle | 62–63 | 1, 128 bytes | 1, 128 bytes |

Both are `0x4000004000010000` before the address is added. The steps match too. Along K, NVIDIA adds 2, 4 and 6 to the low word for the second to fourth instruction, and Pranjal moves the pointer by 16 BF16 values, 32 bytes, which is 2 in 16-byte units. The step is 32 bytes because one wgmma reads K = 16, and four of them, $4 \times 32 = 128$ bytes, use up exactly one swizzled row. The leading byte offset is 1 in both, though this layout doesn't use the field, so any value would give the same result. The second consumer's A starts 8,192 bytes on in both, $64 \times 64 \times 2$. One stage of A is 16,384 bytes and one of B 32,768 bytes in both.

**Where they differ.** NVIDIA zeroes the accumulators with `accumulators.fill(0.0)` and then always accumulates. Pranjal passes `ScaleD = 0` to the first wgmma of each tile, which ignores whatever the registers held, and `ScaleD = 1` after that. The result is the same.

**Which values each thread holds.** Neither file says, because both leave it to the instruction. Colfax's WGMMA article gives the pattern: in every 8 columns, thread 0 holds rows 0 and 8, columns 0 and 1. Pranjal's epilogue spells it out for each 16 × 16 block starting at column `w`. With `row = warp × 16 + warp_linear_thread_idx / 4` and `col = w + 2 × (warp_linear_thread_idx mod 4)`, register 0 is (row, col), 1 is (row, col + 1), 2 is (row + 8, col) and 3 is (row + 8, col + 1), and registers 4 to 7 repeat that 8 columns on. Thread 256 is lane 0 of warp 0 of consumer 2, so it holds rows 192 and 200 of the output, at columns 0, 1, 8 and 9, then 16, 17, 24 and 25, and so on up to 248 and 249: 2 rows × 64 columns = 128 values. NVIDIA's `partition_C` gives the same layout, because it describes the same instruction, and its epilogue regroups it with `retile`.

## 4. Barriers and the pipeline

:::{admonition} Question
:class: question

How do the producer and the consumers know when a stage is full and when it is free again, in both CTAs of the cluster?
:::

**In and out.**

| | `matmul_11.cuh` | `dense_gemm_persistent.py` |
|---|---|---|
| In | 3 full and 3 empty mbarriers in shared memory, not yet set up | 4 full and 4 empty |
| Out | each full barrier waits for 1 arrival and 49,152 bytes; each empty barrier for 4 arrivals | each full barrier 1 arrival and 49,152 bytes; each empty barrier 16 arrivals |
| Before it can start | thread 0 sets them up, then a cluster barrier, so that rank 0 can't write into rank 1's stage before rank 1's barriers exist | the same, with `fence.mbarrier_init` before the cluster barrier |

**What Colfax explains.** The Tensor Cores are much faster than memory, so the loads of later tiles have to run while the current tile is multiplied. Loads then need somewhere to write that the multiply isn't still reading, which gives a ring of buffers, the stages. Correctness needs two barriers per stage: *full*, which consumers wait on before reading, and *empty*, which the producer waits on before writing. Each is an mbarrier in shared memory with an arrival count and a phase bit, and the phase flips when the count is reached. CUTLASS wraps this in a pipeline class with four calls: `producer_acquire` waits for empty, `producer_commit` signals full, `consumer_wait` waits for full and `consumer_release` signals empty. Each side keeps its own index and phase, which flips when the index goes round the ring. The producer starts in the opposite phase, 1 and not 0, because the buffers start out empty. With TMA, `producer_commit` does nothing: `producer_acquire` already made the arrive with the expected byte count, and the TMA copy completes full by delivering those bytes. See {doc}`Hopper 2 <../colfax/hopper-2>`.

**CuTe DSL.**

[`dense_gemm_persistent.py`, lines 615–639](https://github.com/NVIDIA/cutlass/blob/c01754ffdfe8dfb16b5e26b73ffea8028f687a55/examples/python/CuTeDSL/cute/hopper/kernel/dense_gemm/dense_gemm_persistent.py#L615-L639)

```python
# Threads/warps participating in this pipeline
mainloop_pipeline_producer_group = pipeline.CooperativeGroup(
    pipeline.Agent.Thread
)
# Each warp will constribute to the arrive count with the number of mcast size
# >> 1 + 2 - 1 = 2 CTAs share this CTA's stages
mcast_size = self.num_mcast_ctas_a + self.num_mcast_ctas_b - 1
# >> 2 x 2 warpgroups x 4 warps = 16 arrivals empty this stage
consumer_arrive_cnt = (
    mcast_size * self.num_mma_warp_groups * self.num_warps_per_warp_group
)
mainloop_pipeline_consumer_group = pipeline.CooperativeGroup(
    pipeline.Agent.Thread, consumer_arrive_cnt
)

mainloop_pipeline = pipeline.PipelineTmaAsync.create(
    barrier_storage=mainloop_pipeline_array_ptr,
    num_stages=self.ab_stage,
    producer_group=mainloop_pipeline_producer_group,
    consumer_group=mainloop_pipeline_consumer_group,
    tx_count=tma_copy_bytes,   # >> 16,384 + 32,768 = 49,152 bytes per stage
    cta_layout_vmnk=cute.make_layout((1, *cta_layout_mnk.shape)),
    defer_sync=True,
)

# Cluster arrive after barrier init
pipeline_init_arrive(cluster_shape_mn=self.cluster_shape_mn, is_relaxed=True)
```

**Pranjal.**

[`matmul_11.cuh`, lines 367–374](https://github.com/pranjalssh/fast.cu/blob/2dfe5e26aecfd9e5f27bf9d5837deea01acda24b/h100/matmul/matmul_11.cuh#L367-L374)

```cpp
if (threadIdx.x == 0) {
    for (int i = 0; i < QSIZE; ++i) {
        init_barrier(&full[i], 0, 1);                          // >> one arrival, from the producer
        init_barrier(&empty[i], 0, num_consumers*CLUSTERS);    // >> 2 consumers x 2 CTAs = 4
    }
}
asm volatile("barrier.cluster.arrive;\n" : :);
asm volatile("barrier.cluster.wait;\n" : :);
```

**How they line up.** The compiled DSL kernel shows the counts the library chose:

| | Pranjal | CuTe DSL, compiled |
|---|---|---|
| full, arrival count | 1 | 1 (`mbarrier.init ... 1`, four times) |
| full, expected bytes | `expect_bytes(&full[qidx], 49152)` | `mbarrier.arrive.expect_tx ... 49152` |
| empty, arrival count | 4: one per consumer warpgroup per CTA | 16: one per consumer warp per CTA |
| Who arrives on empty | threads 0 and 1 of each consumer warpgroup, one per CTA of the cluster | lanes 0 and 1 of every consumer warp, one per CTA (`mapa` with `tid.x & 1`) |
| Making the inits visible to the cluster | `barrier.cluster.arrive` and `wait` | `fence.mbarrier_init.release.cluster`, `barrier.cluster.arrive.relaxed`, then `wait` |
| Producer's first wait on empty | parity 0, after the consumers arrive once on every stage at the start | parity 1, which a new barrier already counts as done |

One step is missing from both. The TMA unit completes on these barriers too, through the async proxy, and PTX's own example has one more proxy fence after the cluster barrier, so that the async proxy sees the other CTA's barriers set up. Pranjal's kernels 2 to 6 call `fence_proxy_async_shared_cta` right after setting their barriers up, and kernel 7 drops it. NVIDIA's compiled kernel has no proxy fence there either, so on this point the two agree.

Both meet Colfax's rule that the producer has to start one phase ahead, in two ways. NVIDIA starts the producer's phase at 1, as `make_producer_start_state` does in C++. Pranjal starts both sides at 0 and has the consumers arrive on every empty barrier once before the first tile:

[`matmul_11.cuh`, lines 428–430](https://github.com/pranjalssh/fast.cu/blob/2dfe5e26aecfd9e5f27bf9d5837deea01acda24b/h100/matmul/matmul_11.cuh#L428-L430)

```cpp
for (int qidx = 0; qidx < QSIZE; ++qidx) {
    if (warpgroup_linear_thread_idx < CLUSTERS) arrive_cluster(&empty[qidx], warpgroup_linear_thread_idx);   // >> empties every stage once, in both CTAs
}
```

**Where they differ: the end.** NVIDIA's producer calls `producer_tail` after its last tile, which waits on every stage's empty barrier once more. The library's comment gives the reason: so that no arrive is still on its way to this CTA's barriers when it exits. Colfax's TMA article ends its multicast kernel with a second cluster sync for the same reason, so that one CTA of the cluster doesn't leave early. Pranjal's kernel has neither: the consumers of one CTA make their last remote arrives on the other CTA's empty barriers, and nothing makes the other CTA wait for them. [Section 10](#10-what-matmul_11-leaves-out-and-what-covers-it) works out how many arrives that is, and why they do no harm in the article's run.

**The ring doesn't restart at a new tile.** In both kernels the stage index and phase carry on from one tile to the next. Pranjal's `qidx` and `p` are set once, before the tile loop. NVIDIA calls `reset_count()` at each tile, which resets only the count of K tiles, used to pick the K coordinate, and leaves the index and phase as they were. A tile has 64 K tiles. With 3 stages, Pranjal's second tile starts at stage 64 mod 3 = 1. With 4, NVIDIA's starts at stage 0 again, because 64 is a multiple of 4.

## 5. The producer

:::{admonition} Question
:class: question

Which thread copies which part of A and B into stage 1, and how does each CTA's full barrier end up with the right bytes?
:::

**In and out**, for rank 1 and K tile 1 of the first tile:

| | `matmul_11.cuh` | `dense_gemm_persistent.py` |
|---|---|---|
| Waits on | stage 1's empty barrier, parity 0 | stage 1's empty barrier, parity 1 |
| Arrives on | stage 1's full barrier, expecting 49,152 bytes | the same |
| A it loads | rows 128 to 255, K 64 to 127, 16 KB, coordinates {0, 128, 1} | the same rows, coordinates {64, 128} |
| B it sends | nothing: rank 0 sends all of B | B rows 128 to 255, K 64 to 127, 16 KB, coordinates {64, 128}, to both CTAs (mask 3) |
| B it receives | all 32 KB of B, from rank 0 | 16 KB from itself and 16 KB from rank 0 |
| Bytes on its full barrier | 16,384 + 32,768 = 49,152 | 16,384 + 16,384 + 16,384 = 49,152 |

Pranjal's coordinates are in the 3D order of the tensor map: position in the 64-value group, row, group of 64. NVIDIA's are 2D: K first, then the row.

**What Colfax explains.** Only one thread of the producer warpgroup should issue the TMA copies. Each load names the barrier it will complete. For multicast, a cluster's CTAs split the box: each loads its own part of the tile and sends it to all of them, with a 16-bit mask saying which CTAs receive it, and the slice each CTA takes of the copy decides its part. See {doc}`TMA <../colfax/tma>`. Each CTA's full barrier still waits for the whole tile's bytes, because a multicast copy counts its bytes in every CTA it writes to, as the {doc}`Pipelines <pipelines>` page works out for `matmul_11.cuh`.

**CuTe DSL.**

[`dense_gemm_persistent.py`, lines 742–774](https://github.com/NVIDIA/cutlass/blob/c01754ffdfe8dfb16b5e26b73ffea8028f687a55/examples/python/CuTeDSL/cute/hopper/kernel/dense_gemm/dense_gemm_persistent.py#L742-L774)

```python
for k_tile in range(k_tile_cnt):
    # Conditionally wait for AB buffer empty
    # >> waits on empty, then one elected thread arrives on full with 49,152 bytes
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
    mainloop_pipeline.producer_commit(mainloop_producer_state)
    mainloop_producer_state.advance()
```

**Pranjal.**

[`matmul_11.cuh`, lines 399–420](https://github.com/pranjalssh/fast.cu/blob/2dfe5e26aecfd9e5f27bf9d5837deea01acda24b/h100/matmul/matmul_11.cuh#L399-L420)

```cpp
for (int NK_iter = 0; NK_iter < NK; ++NK_iter, ++qidx) {
    if (qidx == QSIZE) { qidx = 0; p ^= 1;}          // >> the state's index and phase
    wait(&empty[qidx], p);                             // >> producer_acquire, first half

    expect_bytes(&full[qidx], (BK*BN+BK*BM)*sizeof(bf16));   // >> producer_acquire, second half
    if constexpr (CLUSTER_N > 1) {
        uint32_t mask = ((1 << CLUSTER_N) - 1) << (rank_m * CLUSTER_N);
        if (rank_n == 0) {
            load_async_multicast(&BMBK_shared[qidx*BK*BM], &tensorMapA, &full[qidx], NK_iter*BK, grid_row_cuda_block_idx*BM, mask);
        }
    } else {
        load_async(&BMBK_shared[qidx*BK*BM], &tensorMapA, &full[qidx], NK_iter*BK, grid_row_cuda_block_idx*BM);
    }

    if constexpr (CLUSTER_M > 1) {
        if (rank_m == 0) {
            load_async_multicast(&BNBK_shared[qidx*BK*BN], &tensorMapB, &full[qidx], NK_iter*BK, grid_col_cuda_block_idx*BN, col_mask << rank_n);
        }
    } else {
        load_async(&BNBK_shared[qidx*BK*BN], &tensorMapB, &full[qidx], NK_iter*BK, grid_col_cuda_block_idx*BN);
    }
}
```

**How they line up.** `producer_acquire` is `wait(&empty)` and `expect_bytes(&full)` together. `mainloop_producer_state.index` and `.phase` are `qidx` and `p`. `producer_get_barrier` is `&full[qidx]`. `producer_commit` has no counterpart, as Colfax says. Pranjal's single thread is `warpgroup_linear_thread_idx == 0` of the producer warpgroup. In the DSL the whole of warp 0 runs the loop, and the library wraps each barrier arrive and each TMA copy in `elect.sync`, so one lane issues it.

**Where they differ: who sends B.** In both kernels A is not multicast, because the two CTAs of a cluster need different rows of A, and B is, because they share the same 256 columns. But the work of sending B is split differently:

- **Pranjal:** rank 0 alone loads all 256 × 64 of B and multicasts it to both CTAs. Rank 1 sends nothing.
- **CuTe DSL:** each CTA loads half, 128 × 64, and multicasts its half to both. In the compiled kernel, the multicast copy's destination is offset by `rank × 16,384` bytes and its N coordinate by `rank × 128` rows, with mask `3`. This is the split Colfax describes: each CTA's slice of the copy gives it its half.

Each CTA's full barrier gets the same 49,152 bytes either way. What changes is how the TMA issue work is spread over the two SMs.

**Why multicast B at all?** Without it, both CTAs would load the same 32 KB of B for every K tile, and the two loads would go to L2 separately. With it, each value of B is read once and written into both shared memories. A gains nothing from it in a 2 × 1 cluster, because no row of A is needed twice.

**What if the partner's bytes come first?** Neither producer waits for the other CTA's producer, so rank 0's B can land on rank 1's full barrier before rank 1 has announced the 49,152 bytes. In both kernels that is safe, for the reason the {doc}`Pipelines <pipelines>` page gives: the barrier still misses its one arrival, so the phase can't complete early. What does have to be true is that rank 1's stage is free, and that is why every consumer also arrives on the partner's empty barrier.

## 6. The consumers

:::{admonition} Question
:class: question

When can a consumer start multiplying stage 1, and when can it give the stage back?
:::

**In and out**, for consumer 2 at K tile 1:

| | `matmul_11.cuh` | `dense_gemm_persistent.py` |
|---|---|---|
| Waits on | stage 1's full barrier, parity 0 | the same |
| Issues | 4 wgmmas, then `wgmma.wait_group 0` | 4 wgmmas, then `wgmma.wait_group 1` |
| Gives back | stage 1, right away | stage 0, whose wgmmas the wait has now finished |
| Who signals | threads 256 and 257, one arrive to each CTA's empty barrier | lanes 0 and 1 of each of the 4 warps, one arrive to each CTA |

**What Colfax explains.** wgmma runs in the background, so it needs its own fences. `warpgroup_arrive` is `wgmma.fence`, needed before wgmma touches registers that other instructions wrote, though not between wgmmas that only add into the same accumulator. `warpgroup_commit_batch` is `wgmma.commit_group`, which closes the wgmmas issued so far into one group. `warpgroup_wait<N>` is `wgmma.wait_group N`, which waits until at most N groups are still running. The tutorial uses N = 0. N > 0 helps when there is other, independent work to do while earlier wgmmas are still running; Colfax's example is FlashAttention-3, which overlaps a GEMM with a softmax. See {doc}`Hopper 1 <../colfax/hopper-1>` and {doc}`Hopper 2 <../colfax/hopper-2>`.

**CuTe DSL.** After the first stage, the loop keeps one group of wgmmas running and releases the stage before it:

[`dense_gemm_persistent.py`, lines 882–912](https://github.com/NVIDIA/cutlass/blob/c01754ffdfe8dfb16b5e26b73ffea8028f687a55/examples/python/CuTeDSL/cute/hopper/kernel/dense_gemm/dense_gemm_persistent.py#L882-L912)

```python
for k_tile in range(prologue_mma_cnt, k_tile_cnt):
    # Wait for TMA copies to complete
    mainloop_pipeline.consumer_wait(mainloop_consumer_read_state)
    # WGMMA
    for k_block_idx in cutlass.range_constexpr(num_k_blocks):   # >> 4 wgmmas, K = 16 each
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
    # >> k_pipe_mmas = 1: this stage's wgmmas may still run; the previous stage's are done
    cute.nvgpu.warpgroup.wait_group(k_pipe_mmas)

    # >> releases the previous stage, one behind the read state
    mainloop_pipeline.consumer_release(mainloop_consumer_release_state)
    mainloop_consumer_release_state.advance()
    mainloop_consumer_read_state.advance()

cute.nvgpu.warpgroup.wait_group(0)
for k_tile in range(prologue_mma_cnt):
    mainloop_pipeline.consumer_release(mainloop_consumer_release_state)
    mainloop_consumer_release_state.advance()
```

**Pranjal.** Every stage waits for all of its own wgmmas, then releases that same stage:

[`matmul_11.cuh`, lines 469–490](https://github.com/pranjalssh/fast.cu/blob/2dfe5e26aecfd9e5f27bf9d5837deea01acda24b/h100/matmul/matmul_11.cuh#L469-L490)

```cpp
for (int NK_iter = 1; NK_iter < NK; ++NK_iter, ++qidx) {
    if (qidx == QSIZE) {qidx = 0; p ^= 1; };
    wait(&full[qidx], p);                  // >> consumer_wait
    warpgroup_arrive();                    // >> wgmma.fence
    #pragma unroll
    for (int m_it = 0; m_it < WGM/WGMMA_M; ++m_it) {
        bf16 *wgmma_BMBK_shared = BMBK_shared + qidx*BK*BM + 64*(m_it + wg_idx*WGM/WGMMA_M)*WGMMA_M;
        bf16 *wgmma_BNBK_shared = BNBK_shared + qidx*BK*BN;
        #pragma unroll
        for (int bk = 0; bk < BK; bk += 64) {
            #pragma unroll
            for (int BK_wgmma_iter = 0; BK_wgmma_iter < 64/WGMMA_K; ++BK_wgmma_iter) {
                wgmma<WGMMA_N, 1, 1, 1, 0, 0>(TMTN_acc[m_it], &wgmma_BMBK_shared[BK_wgmma_iter*WGMMA_K], &wgmma_BNBK_shared[BK_wgmma_iter*WGMMA_K]);
            }
            wgmma_BMBK_shared += 64*BM;
            wgmma_BNBK_shared += 64*BN;
        }
    }
    warpgroup_commit_batch();              // >> wgmma.commit_group
    warpgroup_wait();                      // >> wgmma.wait_group 0
    if (warpgroup_linear_thread_idx < CLUSTERS) arrive_cluster(&empty[qidx], warpgroup_linear_thread_idx);   // >> consumer_release, this stage
}
```

**How they line up.**

| CuTe DSL | Pranjal | PTX |
|---|---|---|
| `consumer_wait(read_state)` | `wait(&full[qidx], p)` | `mbarrier.try_wait.parity` |
| `warpgroup.fence()`, once per tile | `warpgroup_arrive()`, once per stage | `wgmma.fence.sync.aligned` |
| `cute.gemm(tiled_mma, acc, tCrA[...], tCrB[...], acc)`, 4 times | `wgmma<256, ...>(TMTN_acc[m_it], ...)`, 4 times | `wgmma.mma_async ... m64n256k16` |
| `warpgroup.commit_group()` | `warpgroup_commit_batch()` | `wgmma.commit_group.sync.aligned` |
| `warpgroup.wait_group(1)` | `warpgroup_wait()` | `wgmma.wait_group.sync.aligned 1`, against `0` |
| `consumer_release(release_state)` | `arrive_cluster(&empty[qidx], warpgroup_linear_thread_idx)` | `mapa` and `mbarrier.arrive.shared::cluster` |

**Where they differ.**

- **How far the multiply runs ahead.** NVIDIA waits with N = 1, so the wgmmas of stage $k$ are still running while the loop waits on stage $k+1$, and it releases stage $k-1$, which is certainly finished. Pranjal waits with N = 0 and releases stage $k$ at once. N = 0 is simpler. With N = 1 the next stage's wgmmas can be issued while this stage's are still running, so the Tensor Cores need not stand idle between stages. That last point is read from the code here, not from Colfax, whose reason for N > 0 is other work to overlap. The read and release states of the DSL are one stage apart for this reason, and the last stage is released after the final `wait_group(0)`.
- **The fence.** NVIDIA fences once at the start of each tile, after zeroing the accumulators. Pranjal fences before every stage. Between stages the accumulators are touched only by wgmma, the case Colfax says needs no fence, and NVIDIA's compiled kernel has just the one `wgmma.fence`.
- **When a stage is free.** In both, a stage is released only after `wgmma.wait_group` has said the wgmmas reading it are done.

- **The first K tile.** Both treat it differently. Pranjal writes the first stage of each tile out as its own block, lines 437 to 468, so that the first wgmma can use `ScaleD = 0`. NVIDIA runs a prologue loop of one stage, lines 860 to 880, that issues and commits its wgmmas but gives nothing back, because with N = 1 nothing is known to be finished yet. Stage 0 of a tile is given back only after stage 1's wgmmas have been issued.

**Why doesn't wgmma need a proxy fence here?** Two different fences are easy to mix up. `wgmma.fence` orders accesses to *registers*: here, the accumulators. `fence.proxy.async` orders accesses to *memory* between ordinary loads and stores, the generic proxy, and the units that run on their own, the async proxy. wgmma reads shared memory through the async proxy. So whether it needs a proxy fence depends on who wrote the data:

| Who writes shared memory | Who reads it | What has to come between |
|---|---|---|
| TMA, async proxy | wgmma, async proxy | the full barrier, which completes when the bytes have landed |
| a thread's `st.shared` or `stmatrix`, generic proxy | wgmma or a TMA store, async proxy | `fence.proxy.async`, then a barrier if another thread issues the read |

Stages 5 and 6 are the first row, so neither kernel has a proxy fence in its main loop. The epilogue is the second row. In Pranjal's series it first comes up in kernel 10: up to kernel 9 the results go from registers straight to global memory, and kernel 10 is the first to write them to shared memory and have TMA read them from there.

## 7. Warp specialisation and the register split

:::{admonition} Question
:class: question

Why does the producer give up registers, and how many can each consumer then have?
:::

**In and out.**

| | `matmul_11.cuh` | `dense_gemm_persistent.py` |
|---|---|---|
| In | 384 threads, each launched with the same register limit, at most 168 (65,536 / 384, rounded down to a multiple of 8) | the same |
| Out | producer 24, each consumer 240 | producer 40, each consumer 232 |

**What Colfax explains.** Warp specialisation suits Hopper for three reasons: TMA needs few registers to issue, wgmma reads its operands straight from shared memory, and `setmaxnreg` lets a warpgroup give registers back or take more. Before Hopper every warp got the same number of registers, though producers need far fewer than consumers. The counts are multiples of 8 from 24 to 256, and the total must fit the 64K registers of the SM. For one producer and two consumers Colfax suggests 24 / 240 / 240, since $24 + 240 + 240 = 504 < 512$ and $512 \times 128 = 64 \times 1{,}024$. Its own example uses 40 for the producer. See {doc}`Hopper 2 <../colfax/hopper-2>`.

**CuTe DSL.**

[`dense_gemm_persistent.py`, lines 306–307](https://github.com/NVIDIA/cutlass/blob/c01754ffdfe8dfb16b5e26b73ffea8028f687a55/examples/python/CuTeDSL/cute/hopper/kernel/dense_gemm/dense_gemm_persistent.py#L306-L307) and [lines 721–723](https://github.com/NVIDIA/cutlass/blob/c01754ffdfe8dfb16b5e26b73ffea8028f687a55/examples/python/CuTeDSL/cute/hopper/kernel/dense_gemm/dense_gemm_persistent.py#L721-L723)

```python
self.load_register_requirement = 40
self.mma_register_requirement = 232
# ...
is_dma_warp_group = warp_group_idx < self.num_dma_warp_groups
if is_dma_warp_group:
    cute.arch.setmaxregister_decrease(self.load_register_requirement)
```

The consumers raise theirs with `setmaxregister_increase(self.mma_register_requirement)` at line 783. Compiled, these are `setmaxnreg.dec.sync.aligned.u32 40` and `setmaxnreg.inc.sync.aligned.u32 232`.

**Pranjal.**

[`matmul_11.cuh`, lines 384–386](https://github.com/pranjalssh/fast.cu/blob/2dfe5e26aecfd9e5f27bf9d5837deea01acda24b/h100/matmul/matmul_11.cuh#L384-L386) and [lines 423–425](https://github.com/pranjalssh/fast.cu/blob/2dfe5e26aecfd9e5f27bf9d5837deea01acda24b/h100/matmul/matmul_11.cuh#L423-L425)

```cpp
if (wg_idx == 0) {
    constexpr int num_regs = (num_consumers <= 2 ? 24 : 32);
    warpgroup_reg_dealloc<num_regs>();   // >> setmaxnreg.dec 24
// ...
} else {
    constexpr int num_regs = (num_consumers == 1 ? 256 : (num_consumers == 2 ? 240 : 160));
    warpgroup_reg_alloc<num_regs>();     // >> setmaxnreg.inc 240
```

**How they line up.** Pranjal uses exactly Colfax's table: 24 / 240 for two consumers, 32 / 160 for three. NVIDIA gives the producer 16 more and each consumer 8 fewer. Both come to $24 + 240 + 240 = 40 + 232 + 232 = 504$ registers per thread across the three warpgroups.

**Why 504 in both?** Every thread is launched with the same number of registers, and the compiled kernels both ask for 168. `setmaxnreg.dec` hands registers back to the block's pool and `setmaxnreg.inc` takes them from it, and nothing else fills the pool. So the three counts can add up to at most $3 \times 168 = 504$. Both kernels use all of it. A split of 32 / 240 / 240 adds up to 512, which the register file could hold but this pool can't: the last warpgroup would wait for 8 registers per thread that nobody gives back.

Neither kernel spills at these counts: the compiled machine code of both has no loads or stores to local memory.

## 8. The epilogue

:::{admonition} Question
:class: question

How does the 128 × 256 tile of FP32 accumulators become 16-bit values in C, and when can the shared-memory buffer be used again?
:::

**In and out**, for rank 1's first tile:

| | `matmul_11.cuh` | `dense_gemm_persistent.py` |
|---|---|---|
| In | 128 FP32 values in each consumer thread | the same |
| To 16 bits | implicitly, when the `ST` macro assigns a float to a `bf16` element | explicitly, `acc_vec.to(self.c_dtype)` |
| In shared memory | `sC`, the whole tile, M contiguous, no swizzle: row m of consumer c at column n is element c × 16,384 + n × 64 + m | 4 buffers of 128 × 32. The layout, printed by the DSL: `S<3,4,3> o 0 o ((64,2),(8,4),(1,4)):((1,2048),(64,512),(0,4096))`, M contiguous in two halves of 64, 128-byte swizzle |
| Out to C | one TMA store, coordinates {0, 0, 2}, box 64 × 256 × 2: rows 128 to 255, columns 0 to 255 | two TMA stores per piece, coordinates {128, 32p} and {192, 32p}, box 64 × 32, for pieces p = 0 to 7 |
| Before the buffer is used again | `cp.async.bulk.wait_group 0` in thread 128, at the next tile | `cp.async.bulk.wait_group.read 3` in warp 4, then the named barrier |

**What Colfax explains.** A TMA store needs no mbarrier, but a fence before it. The values reach shared memory through ordinary stores, in what PTX calls the generic proxy, and TMA reads them through the async proxy, so `fence.proxy.async.shared::cta` has to come between them. Colfax's example first puts all threads through `__syncthreads()`, then the one thread that issues the copy runs the fence. NVIDIA's kernel below does it the other way round: every thread fences its own stores, then all of them meet at the barrier. Either way, a fence and a barrier lie between each store and the copy. `__threadfence_block()` would not do. Stores are then grouped with `cp.async.bulk.commit_group` and waited on with `cp.async.bulk.wait_group N`, at most N groups still pending. The same fence rule is in the WGMMA article: generic-proxy writes that the async proxy reads need `fence.proxy.async`. See {doc}`TMA <../colfax/tma>`.

**CuTe DSL.** The 128 × 256 tile leaves in eight pieces of 128 × 32, through a ring of four buffers:

[`dense_gemm_persistent.py`, lines 933–969](https://github.com/NVIDIA/cutlass/blob/c01754ffdfe8dfb16b5e26b73ffea8028f687a55/examples/python/CuTeDSL/cute/hopper/kernel/dense_gemm/dense_gemm_persistent.py#L933-L969)

```python
for epi_idx in cutlass.range_constexpr(epi_tile_num):     # >> 256 / 32 = 8 pieces
    # Copy from accumulators to D registers
    for epi_v in cutlass.range_constexpr(size_tRS_rD):
        tRS_rD[epi_v] = tRS_rAcc[epi_idx * size_tRS_rD + epi_v]

    # Type conversion
    acc_vec = tRS_rD.load()
    tRS_rD_out.store(acc_vec.to(self.c_dtype))

    # Copy from D registers to shared memory
    epi_buffer = (num_prev_epi_tiles + epi_idx) % cute.size(
        tRS_sD, mode=[3]
    )
    # >> stmatrix.sync.aligned.m8n8.x4.trans.shared.b16
    cute.copy(
        tiled_copy_r2s,
        tRS_rD_out,
        tRS_sD[(None, None, None, epi_buffer)],
    )

    cute.arch.fence_proxy(
        "async.shared",
        space="cta",
    )
    self.epilog_sync_barrier.arrive_and_wait()   # >> bar.sync 1, 256

    gmem_coord = epi_tile_layout.get_hier_coord(epi_idx)
    # Copy from shared memory to global memory
    if warp_idx == self.epi_store_warp_id:       # >> warp 4, the first consumer warp
        cute.copy(
            tma_atom_c,
            bSG_sD[(None, epi_buffer)],
            bSG_gD[(None, gmem_coord)],
        )
        tma_store_pipeline.producer_commit()     # >> cp.async.bulk.commit_group
        tma_store_pipeline.producer_acquire()    # >> cp.async.bulk.wait_group.read 3

    self.epilog_sync_barrier.arrive_and_wait()
```

**Pranjal.** The whole tile goes to one buffer with plain stores, then leaves in one TMA store:

[`matmul_11.cuh`, lines 492–530](https://github.com/pranjalssh/fast.cu/blob/2dfe5e26aecfd9e5f27bf9d5837deea01acda24b/h100/matmul/matmul_11.cuh#L492-L530), shortened

```cpp
asm volatile("cp.async.bulk.wait_group 0;");   // >> the previous tile's store is finished

int warp_linear_thread_idx = warpgroup_linear_thread_idx % 32, warp = warpgroup_linear_thread_idx / 32;
int row = warp*16 + warp_linear_thread_idx / 4;

bf16* block_sC = sC + wg_idx*WGM*BN;
#pragma unroll
for (int m_it = 0; m_it < WGM/WGMMA_M; ++m_it) {
    int yo = m_it*WGMMA_M;
    #pragma unroll
    for (int w = 0; w < WGMMA_N; w+=16) {
        int col = w + 2*(warpgroup_linear_thread_idx % 4);
        #define ST(i, j, v) block_sC[(j)*WGM + (i) + yo] = v
        ST(row, col, TMTN_acc[m_it][w/16][0]);
        ST(row+8, col, TMTN_acc[m_it][w/16][2]);
        // >> ... six more, one for each register of the 16 x 16 block
        #undef ST
    }
}
// Wait for all 256 consumer threads to reach here
asm volatile("bar.sync 1, 256;\n");

if (threadIdx.x == 128) {
    store_async(&tensorMapC, (bf16*)&sC[0], grid_row_cuda_block_idx*BM, grid_col_cuda_block_idx*BN);
    asm volatile("cp.async.bulk.commit_group;");
}
```

**How they line up.**

| CuTe DSL | Pranjal |
|---|---|
| `cute.copy(tiled_copy_r2s, ...)`, `stmatrix` with `.trans` because C is M-major | the `ST` macro, one `st.shared` per value |
| `fence_proxy("async.shared", space="cta")` | nothing: see section 10 |
| `epilog_sync_barrier.arrive_and_wait()`, named barrier 1 over 256 threads | `bar.sync 1, 256` |
| warp 4 issues the store: all 32 lanes reach it, and the machine code has one store instruction for the warp | thread 128, the first thread of warp 4 |
| `producer_commit()`, a bulk commit | `cp.async.bulk.commit_group` |
| `producer_acquire()`, wait until at most 3 stores still read shared memory, then `arrive_and_wait()` so all 256 threads wait for it | `cp.async.bulk.wait_group 0` in every consumer thread, before the next tile's stores |

**Where they differ.**

- **The fence.** Colfax and the compiled DSL kernel both put `fence.proxy.async.shared::cta` between the stores to shared memory and the TMA store. Pranjal's kernel has none, as [Pipelines](pipelines.md#the-c-store-has-one-buffer) already notes. Its stores and the copy are ordered only by `bar.sync`, which orders threads, not the two proxies.
- **Who actually waits.** A bulk wait only covers the bulk groups of the thread that runs it. In NVIDIA's kernel only warp 4 commits and waits, and the second `arrive_and_wait()` then holds the other consumer threads until it has. In Pranjal's, only thread 128 commits a group, so `wait_group 0` holds only thread 128, and the other 255 threads can write `sC` again without waiting, as [the same section](pipelines.md#the-c-store-has-one-buffer) notes. What covers for it in practice is the next tile's main loop, which lies between the two stores. [Section 10](#10-what-matmul_11-leaves-out-and-what-covers-it) takes this and the fence up again.
- **How much overlap.** NVIDIA's stores overlap with the rest of the same tile's epilogue, and its last pieces with the next tile: piece 5 can be written while pieces 2 to 4 are still being read. Pranjal's one store overlaps with the whole main loop of the next tile, because the wait for it comes just before the next epilogue. That needs the full 64 KB buffer, which is what costs the kernel a fourth stage.
- **Which end of the store is waited for.** NVIDIA waits with `.read`, which ends when TMA has finished reading shared memory, enough to reuse the buffer. Pranjal waits without it, which for thread 128 also waits for the writes to global memory, as the {doc}`Pipelines <pipelines>` page explains.
- **The last store.** NVIDIA's kernel waits for its last stores before it returns. Pranjal's returns right after thread 128 has issued its last one.
- **Swizzle in the buffer.** NVIDIA's C buffer uses the 128-byte swizzle, and its tensor map is built from that layout. Pranjal's C buffer and tensor map have none. `matmul_12.cuh`, which isn't in the article, pads the buffer by 8 values per consumer instead. The code doesn't say why; a likely reason is bank conflicts, which a swizzle also avoids.

**One value, all the way out.** Take C[192, 9], in thread 256. It is in the same register in both kernels, and ends in the same place:

| | `matmul_11.cuh` | `dense_gemm_persistent.py` |
|---|---|---|
| Register | `TMTN_acc[0][0][5]`: row 192, column 0 + 9 | the same one, now one of the 16 that belong to piece 0 |
| Becomes 16 bits | on its own, as it is assigned | two at a time, `cvt.rn.f16x2.f32` |
| Written by | one `st.shared` of 2 bytes | one `stmatrix`, which all 32 lanes run together to store four 8 × 8 fragments |
| Lands in shared memory at | $147{,}456 + (16{,}384 + 9 \times 64 + 0) \times 2 = 181{,}376$ | $197{,}632 + (2{,}048 + 64 + 512) \times 2 = 202{,}880$, which the swizzle moves to 202,896 |
| Leaves with | the one store, coordinates {0, 0, 2} | the second store of piece 0, coordinates {192, 0} |

The swizzle moves it by 16 bytes because it sits in the second row of its 1,024-byte pattern. TMA undoes that on the way out, because the tensor map names the same swizzle.

## 9. The persistent loop and the order of tiles

:::{admonition} Question
:class: question

Which output tiles does cluster 0 compute after the first, and which part of each program decides?
:::

**In and out**, for cluster 0:

| | `matmul_11.cuh` | `dense_gemm_persistent.py` |
|---|---|---|
| In | a list of 128 numbers in global memory, filled on the host: 4 tiles, then −1 | the block index, the grid size, and the 16 × 16 layout of cluster tiles |
| Out, as cluster tiles | (0, 0), (0, 8), (8, 8), (15, 7), then stop | index 0, 66, 132, 198, that is (0, 0), (2, 4), (4, 8), (6, 12), then 264, which is past the last tile |
| Where the state lives | a copy of the list in shared memory, and a counter in each thread | one linear index in each thread |
| Before it can start | the list has been copied to shared memory, before the cluster barrier of section 4 | nothing |

**What Colfax explains.** When the number of tiles is just over a multiple of the number of SMs, the last wave runs mostly empty. A persistent kernel launches about one CTA per SM and loops over tiles inside the kernel. The simplest scheduler keeps a linear index: each CTA starts at its block index and adds the grid size after each tile, until the index runs past the last tile. The order in which the index walks the tiles decides how often A and B are found in L2, and CUTLASS offers rastering along M or N and swizzling in groups of 1, 2, 4 or 8. See {doc}`Hopper 3 <../colfax/hopper-3>`.

**CuTe DSL.** That simplest scheduler, with the grid as big as the number of clusters that fit. The class has a BSD-3 copy in the CUTLASS repository, [`static_persistent_tile_scheduler.py`](https://github.com/NVIDIA/cutlass/blob/c01754ffdfe8dfb16b5e26b73ffea8028f687a55/examples/python/CuTeDSL/helpers/static_persistent_tile_scheduler.py#L516-L530), where the first index is `Int32(bidz)`, the cluster's place in the grid:

[`dense_gemm_persistent.py`, lines 726–729](https://github.com/NVIDIA/cutlass/blob/c01754ffdfe8dfb16b5e26b73ffea8028f687a55/examples/python/CuTeDSL/cute/hopper/kernel/dense_gemm/dense_gemm_persistent.py#L726-L729) and [lines 776–777](https://github.com/NVIDIA/cutlass/blob/c01754ffdfe8dfb16b5e26b73ffea8028f687a55/examples/python/CuTeDSL/cute/hopper/kernel/dense_gemm/dense_gemm_persistent.py#L776-L777)

```python
tile_sched = utils.StaticPersistentTileScheduler.create(
    tile_sched_params, cute.arch.block_idx(), cute.arch.grid_dim()
)
work_tile = tile_sched.initial_work_tile_info()
# ...
tile_sched.advance_to_next_work()    # >> linear index += number of persistent clusters
work_tile = tile_sched.get_current_work()
```

**Pranjal.** The host lays the cluster tiles along a Hilbert curve and gives each cluster its own list, which the kernel reads from shared memory:

[`matmul_11.cuh`, lines 319–331](https://github.com/pranjalssh/fast.cu/blob/2dfe5e26aecfd9e5f27bf9d5837deea01acda24b/h100/matmul/matmul_11.cuh#L319-L331)

```cpp
__device__ __forceinline__ bool next(int &block_m, int& block_n) {
    if (it >= SPACE_LEN) {
        return false;
    }
    int now = space[it];       // >> this cluster's list, copied from global memory at the start
    if (now == -1) {
        return false;
    }
    block_m = now >> 16;
    block_n = (now & ((1<<16)-1));
    ++it;
    return true;
}
```

**Where they differ.** Both are static: every block knows its tiles before it starts, and nothing is handed out while the kernel runs. At 4096 × 4096 there are $16 \times 16 = 256$ cluster tiles of 256 × 256.

- **Pranjal:** 64 clusters, 128 SMs, 4 tiles each, with no empty slots in the last round. The {doc}`Scheduler <scheduler>` page explains why 128 and not 132.
- **CuTe DSL:** on an H100 SXM the grid would be 66 clusters, all 132 SMs. Clusters 0 to 57 get 4 tiles and clusters 58 to 65 get 3, so in the last round 8 of the 66 clusters have nothing to do. This is Colfax's wave quantisation, at small scale.
- **So the extra SMs don't save a round.** Both hand the 256 tiles out in four rounds. NVIDIA's has $66 \times 4 = 264$ places for them and leaves 8 empty; Pranjal's has $64 \times 4 = 256$ and leaves 4 SMs of the 132 unused throughout. Either way the work fills about 97% of what 132 SMs could do in four rounds. The {doc}`Scheduler <scheduler>` page has the article's measurements of 128 against 132.
- **The order.** The DSL walks the index down M first, or in swizzled groups with `--swizzle_size`. Pranjal's Hilbert curve keeps neighbouring tiles together in both directions, which is the last step in [the article](https://cudaforfun.substack.com/p/outperforming-cublas-on-h100-a-worklog), *Kernel 11: Hilbert Curves*.
- **Both roles walk the list themselves.** In both kernels the producer and the consumers step through the same list on their own, and nothing passes between them about which tile is next. NVIDIA creates `StaticPersistentTileScheduler` in both roles, at lines 726 and 784. Pranjal's `schedule` is a local variable made before the roles split, so each thread steps through its own copy.

## 10. What matmul_11 leaves out, and what covers it

:::{admonition} Question
:class: question

Sections 4 and 8 found four fences and waits that NVIDIA's kernel has and Pranjal's doesn't. The article's kernel is right and fast without them. So are they needed?
:::

Two statements are easy to mix up. "The kernel gives the right answer" is about the runs that were made. "The order is guaranteed" is about every run the rules allow. The first is what the article reports for `matmul_11.cuh`, and the repository's test program checks it: before it times a kernel at 8192 × 8192, it runs it once and compares every value of C with cuBLAS's, to within 0.1. The second doesn't hold in four places:

| What has to be ordered | NVIDIA's kernel | Colfax | `matmul_11.cuh` |
|---|---|---|---|
| 1. The writes to the C buffer, before the TMA store reads it | `fence.proxy.async.shared::cta` in every consumer thread, then the named barrier | `__syncthreads()`, then `tma_store_fence()` | `bar.sync` alone |
| 2. TMA's read of the C buffer, before any thread overwrites it | warp 4 waits, then the second `arrive_and_wait()` holds all 256 threads | one buffer, one store, so it doesn't come up | thread 128 waits, the other 255 go on |
| 3. TMA's last read of the C buffer, before the block exits | `tma_store_pipeline.producer_tail()`, which is `cp.async.bulk.wait_group.read 0` | left out on purpose | nothing |
| 4. The partner CTA's last arrives on this block's barriers, before the block exits | `mainloop_pipeline.producer_tail()`, which waits on all four empty barriers | a last `cluster_sync()` in the multicast kernel | nothing |

**What the rules say.** PTX is clear on three of the four:

- **1, the fence:** memory used through two proxies needs a proxy fence between the uses. A thread barrier isn't one.
- **2, the overwrite:** changing the source of a bulk copy before the copy completes is undefined behaviour, and a bulk wait only covers the groups of the thread that runs it.
- **4, the partner:** a CTA that signals another through shared memory has to make sure that the other one hasn't exited.
- **3, the last store,** is the mild one. PTX says only that shared memory has the same lifetime as the block. Colfax reads that as enough: its kernel "simply exits" after the store, and it says that the wait isn't needed for that reason. NVIDIA's kernel waits all the same.

**What covers each one in the article's run.**

- **1:** nothing in the code. The writes had evidently landed by the time TMA read them.
- **2:** time. The 64 K steps of the next tile lie between the store and the next writes to the buffer.
- **3 and 4:** the launch. The kernel always starts 128 blocks. On an H100 SXM with its 132 SMs they all run at once, one to an SM, and no block is waiting to take over the shared memory of one that has left. So a late read still finds the old values, and a late arrive lands in memory that nobody uses.

The fourth is small, and can be counted. The producer waits for a stage to be empty before it loads that stage again. So the partner's arrives are all waited for, except those of the last three K steps, which no later load follows: 3 stages × 2 consumers = 6 arrives per cluster that can reach a block after it has left.

**When it could bite.** The launch is the part that depends on the machine. `NUM_SM` is fixed at 128 in the host code. On a GPU with fewer free SMs, such as the PCIe H100 with its 114, some clusters have to wait, and start on the SMs that the first ones leave. Then the memory does get a new user. The other two depend on timing inside one block, so a different tile size, a shorter K or another chip could change them.

**The lines that close it.** These add an order where there is none. They were written for this page and aren't in the repository:

```cpp
asm volatile("cp.async.bulk.wait_group 0;");           // the kernel's own line: thread 128 waits for its store
asm volatile("bar.sync 1, 256;\n");                     // >> 2. the other 255 threads wait for thread 128

// ... the ST stores to sC ...

asm volatile("fence.proxy.async.shared::cta;");         // >> 1. each thread makes its stores visible to TMA
asm volatile("bar.sync 1, 256;\n");                     // the kernel's own line

// ... thread 128 issues the TMA store ...

// at the very end of the kernel, outside the producer and consumer branches
asm volatile("cp.async.bulk.wait_group 0;");            // >> 3. thread 128 waits for its last store
asm volatile("barrier.cluster.arrive;\n" : :);          // >> 3 and 4. nobody leaves until all threads
asm volatile("barrier.cluster.wait;\n" : :);            //    of both CTAs have got here
```

### Three bugs to recognise

PTX's own rules make bugs of rows 1, 2 and 4, and each is of a type that is easy to write again in another kernel. Row 3 shares a box with row 4, because the same lines close both. Each box can be read without the rest of the page. "In the simulator" means the runs described [below](#both-kernels-in-a-simulator).

:::{admonition} Bug
:class: bug

**A missing memory fence.** The threads write a tile of C into shared memory and TMA copies it out. Nothing in `matmul_11.cuh` makes sure that TMA sees what the threads wrote.

- **What goes wrong:** ordinary stores and TMA reach shared memory by two separate paths, which PTX calls the generic proxy and the async proxy. `bar.sync` makes the threads wait for each other, but it doesn't join the two paths. So TMA may copy what the buffer held before the stores, and old values end up in C.
- **When:** in any tile, if the stores haven't landed by the time TMA reads. It didn't show in the article's run.

[Lines 525–530](https://github.com/pranjalssh/fast.cu/blob/2dfe5e26aecfd9e5f27bf9d5837deea01acda24b/h100/matmul/matmul_11.cuh#L525-L530), at fault:

```cpp
asm volatile("bar.sync 1, 256;\n");     // >> orders the threads, not the two paths to memory

if (threadIdx.x == 128) {
    store_async(&tensorMapC, (bf16*)&sC[0], grid_row_cuda_block_idx*BM, grid_col_cuda_block_idx*BN);
    asm volatile("cp.async.bulk.commit_group;");
}
```

The fix is one line, run by every thread that wrote:

```cpp
asm volatile("fence.proxy.async.shared::cta;");   // >> added
asm volatile("bar.sync 1, 256;\n");
```

**How sure:** the rule is PTX's, and both Colfax's and NVIDIA's kernels have the fence. In the simulator, when TMA sees a store only after a fence, all 262,144 values of C are wrong without the line and none with it. Nothing ran on a real GPU.

Found by Claude.
:::

:::{admonition} Bug
:class: bug

**A wait in the wrong threads.** Before the next tile is written into the C buffer, TMA has to be finished reading the last one. In `matmul_11.cuh` all 256 consumer threads run that wait, but it holds only one of them.

- **What goes wrong:** `cp.async.bulk.wait_group` waits for the copies that the same thread committed. Only thread 128 commits one. The other 255 have nothing to wait for, go straight on, and can write the next tile over values that TMA hasn't read yet. The old tile's place in C then gets values of the new tile.
- **When:** if a store is still reading when the next tile's epilogue starts. In the article's run the 64 K steps of the next tile lie in between, which is plenty of time. A short K leaves much less.

[Line 492](https://github.com/pranjalssh/fast.cu/blob/2dfe5e26aecfd9e5f27bf9d5837deea01acda24b/h100/matmul/matmul_11.cuh#L492) is at fault, because of [lines 527–530](https://github.com/pranjalssh/fast.cu/blob/2dfe5e26aecfd9e5f27bf9d5837deea01acda24b/h100/matmul/matmul_11.cuh#L527-L530):

```cpp
asm volatile("cp.async.bulk.wait_group 0;");      // >> run by all 256 threads

// ... the ST stores to sC ...

if (threadIdx.x == 128) {                         // >> but only this one has a copy to wait for
    store_async(&tensorMapC, (bf16*)&sC[0], grid_row_cuda_block_idx*BM, grid_col_cuda_block_idx*BN);
    asm volatile("cp.async.bulk.commit_group;");
}
```

The fix holds the other 255 threads until thread 128 has finished waiting:

```cpp
asm volatile("cp.async.bulk.wait_group 0;");
asm volatile("bar.sync 1, 256;\n");               // >> added
```

**How sure:** both halves are PTX's rules: whose copies the wait covers, and that changing the source of a copy still under way is undefined. In the simulator, with the store as late as the kernel allows, 119,666 of 262,144 values are wrong without the line and none with it. Nothing ran on a real GPU.

Found by Claude.
:::

:::{admonition} Bug
:class: bug

**Leaving before the work is done.** A block of `matmul_11.cuh` ends while two things can still be on their way: its own last copy of C out of shared memory, and its partner's last signals into it.

- **What goes wrong:** once a block has ended, its shared memory can go to the next block on that SM. A late copy then stores that block's data into C. A late signal from the other CTA of the cluster lands on that block's memory, and may count as an arrival on one of its barriers.
- **When:** only if another block is waiting for the SM. The kernel always starts 128 blocks, so on an H100 SXM with 132 SMs, and nothing else running, none is. On a PCIe H100, with 114, some are.

At fault are [the last lines of the kernel](https://github.com/pranjalssh/fast.cu/blob/2dfe5e26aecfd9e5f27bf9d5837deea01acda24b/h100/matmul/matmul_11.cuh#L527-L533), which wait for nothing:

```cpp
            if (threadIdx.x == 128) {
                store_async(&tensorMapC, (bf16*)&sC[0], grid_row_cuda_block_idx*BM, grid_col_cuda_block_idx*BN);
                asm volatile("cp.async.bulk.commit_group;");
            }
        }       // >> after the last tile the loop ends
    }
}               // >> and so does the block
```

The fix goes just before the kernel's last brace, where every thread of both CTAs passes:

```cpp
asm volatile("cp.async.bulk.wait_group 0;");      // >> added: thread 128 waits for its last copy
asm volatile("barrier.cluster.arrive;\n" : :);    // >> added: then nobody leaves until all threads
asm volatile("barrier.cluster.wait;\n" : :);      //    of both CTAs have got here
```

**How sure:** PTX requires the wait for the partner. About the block's own last copy it is less clear: Colfax leaves that wait out on purpose, and NVIDIA's kernel has it. In the simulator, with the other two bugs fixed, a late store and memory that is gone at the exit, 131,072 of 262,144 values are wrong without these lines and none with them. Up to 6 of the partner's signals per cluster arrived after the block had gone, and none do with the lines. Nothing ran on a real GPU.

Found by Claude.
:::

### Both kernels in a simulator

None of this can be settled by running the kernel once more on an H100, because a GPU can't be asked to be late. So both compiled kernels were run on a CPU, in a small simulator written for this page. It executes their PTX for all 768 threads of a cluster, with TMA, multicast, the swizzle, the barriers and wgmma behaving as PTX describes them. The matrices are 512 × 512, with K = 512, and hold −1, 0 and 1, so every sum is exact and a wrong value can't hide in the rounding. It can make each copy and each multiply as late as the kernel's own waits allow:

| What the simulator does | `matmul_11.cuh`, wrong values of 262,144 | `dense_gemm_persistent.py` | `matmul_11.cuh` with the lines above |
|---|---|---|---|
| Every copy and multiply finishes at once | 0 | 0 | 0 |
| Loads finish and warps run in random order, multiplies run late | 0 | 0 | 0 |
| 1. TMA sees an ordinary store only after a proxy fence | 262,144 | 0 | 0 |
| 2. The TMA store reads the C buffer as late as it may | 119,666 | 0 | 0 |
| 3. The store is late, and a block's shared memory is gone once it exits | 131,072, with 1 and 2 already repaired | 0 | 0 |
| 4. One CTA runs as far behind its partner as it can | 0, but 6 arrives per cluster reach a block that has exited | 0, and none do | 0, and none do |

The first two rows matter as much as the rest. They say that the pipeline itself is right in both kernels: the full and empty barriers, the phases, the multicast and the release of stages held up in every order that was tried. Everything that fails is in the four places above. The test can fail for NVIDIA's kernel too: with its proxy fence, its second barrier or its last wait taken out, it gives wrong values as well.

:::{admonition} Mix-up: does this mean the article's kernel is wrong?
:class: mixup

**The trap:** reading 262,144 wrong values as what an H100 would do. The simulator is the harshest machine the rules allow, not a model of the H100. The repository's own test compares the kernel with cuBLAS, and the article presents it as working.

**What it does mean:** the kernel's correctness rests partly on things its code doesn't say, such as the time between two stores and the number of SMs. That is worth knowing before copying it into a kernel with other sizes. The other differences on this page, such as the depth of the pipeline and the size of the C buffer, are design choices. These four are orderings.
:::

## What was checked, and what wasn't

**Checked:**

- **NVIDIA's kernel was compiled** here with `nvidia-cutlass-dsl` 4.9.1, for `sm_90a`, with the settings above and fake 4096 × 4096 tensors. Its own setup code gave `tile_shape_mnk = (128, 256, 64)`, `atom_layout_mnk = (2, 1, 1)`, 4 A/B stages, 4 epilogue stages, a 128 × 32 epilogue piece, B multicast across 2 CTAs and 384 threads. Every PTX fact in the tables on this page was read from the compiled file: the instruction, the register counts, the barrier counts, the 49,152 bytes, the descriptor constant, the 2D copies and their offsets, the fences, the named barrier and the store waits. The box sizes of its tensor maps were read from the compiler's own output for the host side.
- **Pranjal's kernel was compiled** too, and both were taken down to machine code. That is where these come from: no fence between the last write to the C buffer and the TMA store, one store instruction per copy in NVIDIA's warp 4, 168 registers per thread and no spills in either, and the place where dynamic shared memory starts.
- **Both compiled kernels were run in a simulator,** as section 10 describes, and gave exactly the right product. So did Pranjal's kernel with the added lines, compiled again.
- **The descriptors** were compared field by field with a script, from Pranjal's `make_smem_desc` and NVIDIA's compiled constant.
- **Pranjal's shared memory** was measured by compiling the `SMem` struct on the host: 213,632 bytes with 3 stages, 262,784 with 4.
- **NVIDIA's stage formula and its tile hand-out** were worked through with a script: 4 stages, and 58 clusters with 4 tiles and 8 with 3.
- **Colfax's numbers and rules** quoted in the "What Colfax explains" paragraphs were checked against the articles' own words: the 24 / 240 / 240 split, the fastest kernel's name, the 1,024-byte stride offset, the fences, the producer's opposite phase, the store that isn't waited for, and the last cluster sync.
- **A gap check, after the nano-vLLM method:** every stage now has its question and an In and out table, filled from one running example. The shared-memory layouts were printed by the DSL, the store coordinates and empty-barrier lanes read from the compiled kernel, and both tile lists computed from the two schedulers. Pranjal's list matches the table on the {doc}`Scheduler <scheduler>` page.

**Not checked:**

- **Nothing ran on a GPU.** There are no speeds here. The simulator shows that the two kernels compute the right product under the rules it implements, on 512 × 512 matrices; it says nothing about time, and its rules are this page's reading of PTX. Pranjal's kernel is taken as working, as the article reports.
- **The DSL kernel was compiled with Float16**, because the example doesn't accept BFloat16. It wasn't compiled with a real `max_active_clusters`: 66 was passed, the value for 132 SMs at one CTA each.
- **What the added lines in section 10 cost** in speed wasn't measured.
- **How late an H100 can really be** in those four places isn't known here. They are departures from what PTX, Colfax and NVIDIA say is needed, not observed failures.
- **The CuTe DSL library code** that comes in the package (pipelines, atoms) is under NVIDIA's own licence, so it is described and not quoted. Only files from the CUTLASS repository, under BSD-3, are quoted.

## Licence

The CuTe DSL code is from [CUTLASS](https://github.com/NVIDIA/cutlass), copyright (c) 2025 - 2026 NVIDIA CORPORATION & AFFILIATES, used under its [BSD-3-Clause licence](https://github.com/VerySmallBrain/llm-systems/blob/main/LICENSE-cutlass). The CUDA code is from [fast.cu](https://github.com/pranjalssh/fast.cu), copyright (c) 2024 Pranjal Shankhdhar, used under its [MIT licence](https://github.com/VerySmallBrain/llm-systems/blob/main/LICENSE-fast-cu). The Colfax Research articles are linked and not copied.
