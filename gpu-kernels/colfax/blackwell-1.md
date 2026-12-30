# Blackwell 1: Tensor Memory and UMMA

:::{admonition} Overview
:class: overview

- On Blackwell, the Tensor Core multiply is `tcgen05.mma`, which CUTLASS calls UMMA. One thread issues it for the whole CTA, and it runs asynchronously.
- Its accumulator lives in **tensor memory** (TMEM), 256 KB per SM laid out as 128 lanes by 512 columns. A can come from shared or tensor memory, B from shared memory.
- TMEM is allocated and freed by hand, read back into registers with `tcgen05.ld`, and the multiply is waited on through an mbarrier.
:::

This page follows the structure of Colfax Research's [Blackwell tensor memory tutorial](https://research.colfax-intl.com/cutlass-tutorial-writing-gemm-kernels-using-tensor-memory-for-nvidia-blackwell-gpus/), in new words. The article walks through NVIDIA's [`01_mma_sm100.cu`](https://github.com/NVIDIA/cutlass/blob/c01754ffdfe8dfb16b5e26b73ffea8028f687a55/examples/cute/tutorial/blackwell/01_mma_sm100.cu), so the code below is that file, at CUTLASS commit `c01754f`. Its printed layouts are in its own comments. The diagrams are drawn for this page.

**The running example.** The problem and tile sizes in `01_mma_sm100.cu`:

| | Value |
|---|---|
| Problem $M \times N \times K$ | $512 \times 1024 \times 256$ |
| Types | A and B FP16, accumulator, C and D FP32 |
| Layouts | A and B K-major, C and D N-major |
| UMMA instruction | $128 \times 256 \times 16$, one CTA |
| Tile $b_M \times b_N \times b_K$ | $128 \times 256 \times 64$, so 4 UMMAs per K tile and 4 K tiles |
| Threads per CTA | 128 |

## 1. The series and the GPU

This is the first of three articles on Blackwell GEMM. It covers the fifth-generation Tensor Core instruction and tensor memory. The second covers clusters, TMA multicast and pairs of CTAs working together, and the third covers lower precisions and block scaling. Together they are enough to port a Hopper GEMM or to write a Blackwell one from scratch.

Only data center Blackwell, compute capability 10.0, has tensor memory. The consumer and workstation parts, compute capability 12.0, do not, so nothing here applies to them.

## 2. Blackwell's MMA

Hopper's `wgmma.mma_async` is gone on Blackwell. Its place is taken by `tcgen05.mma`, UMMA in CUTLASS, which is also asynchronous and also computes $D = AB + D$ or $D = AB$. What changes:

- FP4 and FP6 are supported, and every precision runs faster.
- Block scaling is built in.
- The accumulator lives in tensor memory.
- Two neighbouring CTAs in a cluster can form a **pair** and run one UMMA across two SMs.
- One thread issues the UMMA, even when two CTAs take part.

### 2.1 Tensor memory

Tensor memory is on-chip memory set aside for the Tensor Cores, meant to take over the role registers had in earlier MMAs. Where each operand can live:

| Operand | Where |
|---|---|
| A | tensor memory or shared memory |
| B | shared memory |
| D, the accumulator | tensor memory |

So a UMMA needs no registers for data at all.

Each SM has 256 KB of it, arranged as **128 lanes by 512 columns** of 32-bit cells. An address has the lane in bits 31 to 16 and the column in bits 15 to 0.

![Tensor memory: 128 lanes by 512 columns of 32-bit cells, each warp of a warpgroup reaching its own 32 lanes, with the address split into lane and column](blackwell-1/tmem-grid.svg)

A few rules come with it:

- **Allocation** is by `tcgen05.alloc`, in whole columns, a power of 2 and at least 32. Allocating a column allocates all 128 lanes of it. `tcgen05.dealloc` frees it, and the warp that allocated should be the one that frees.
- **Data goes in** through a UMMA, through `tcgen05.cp` from shared memory, or through `tcgen05.st` from registers. **It comes out** through `tcgen05.ld` into registers.
- **Each warp sees only 32 lanes.** Warp 0 of a warpgroup reaches lanes 0 to 31, warp 1 lanes 32 to 63, and so on.

There is a pattern across the generations. Volta moved the multiply-adds of a GEMM into Tensor Cores. Ampere made the copies asynchronous. Hopper added TMA, which took address computation off the threads, and WGMMA. Blackwell does for the multiply what TMA did for the copy: the accumulators leave the registers, which frees them for scheduling and for fused epilogues. The price is that any processing has to happen before the data goes into tensor memory or after it comes out.

### 2.2 `tcgen05.mma`

PTX has two forms: one with A described in shared memory, one with A in tensor memory. Each takes a `.kind`, the input types, such as `f16`, `tf32` or `f8f6f4`, and a `.cta_group`, 1 or 2 CTAs. The example is a dense FP16 GEMM with FP32 accumulation on one CTA.

The shapes allowed for one CTA:

| M | N | K |
|---|---|---|
| 64 | multiple of 8, up to 256 | 32 bytes |
| 128 | multiple of 16, up to 256 | 32 bytes |

For FP16, 32 bytes is 16 values. The largest atom, $128 \times 256 \times 16$, is twice the size of the largest WGMMA, and its FP32 accumulator fills exactly half of tensor memory, $128 \times 256$ cells. So two accumulators fit, and one can be filled while the other is drained.

The operands are given as before:

- A and B in shared memory come as 64-bit **shared memory descriptors**, much like WGMMA's. They are K-major, can be transposed, and come in several swizzles.
- A 32-bit **instruction descriptor** holds the types and sparsity, and bits to transpose or negate A and B.
- **`enable-input-d`** chooses between overwriting, $D = AB$, and accumulating, $D = AB + D$.

The accumulator sits in tensor memory in a plain layout: row $i$ in lane $i$, column $j$ in column $j$. Since a warp reaches only a quarter of the lanes, reading out a 128-row accumulator takes a whole warpgroup.

![A 128 × 256 FP32 accumulator in tensor memory: row i in lane i, column j in column j, filling half of the 512 columns](blackwell-1/acc-tmem.svg)

All the operands are shared by the CTA, through shared or tensor memory, so one thread is enough to issue the instruction.

:::{admonition} Going further
:class: my-more

From my review: this example has one shared memory stage and waits for the UMMAs at every K tile, so the copy and the multiply never overlap. It is unpipelined on purpose, and the next articles add the stages.
:::

### 2.3 `tcgen05.ld`

There are three data-movement instructions for tensor memory: `tcgen05.ld`, `.st` and `.cp`. The epilogue needs the first, from tensor memory into registers:

```text
tcgen05.ld.sync.aligned.shape.num.b32  r, [taddr];
    .shape = 16x64b, 16x128b, 16x256b or 32x32b
    .num   = x1, x2, x4, ..., x128
```

It is a warp-wide instruction, like `ldmatrix`. `r` is the destination registers and `taddr` the starting address, the same in every thread of the warp. One instruction can move at most 16 KB, lanes × bits × `.num` ≤ 128 kbit, which is 128 registers per thread.

The simplest form, `32x32b.x1`, has each of a warp's 32 threads load one 32-bit cell, one lane each, into one register. `.x2` loads the next column into a second register too.

![tcgen05.ld 32x32b.x1: each thread of a warp reads one cell of its own lane, so the four warps of a warpgroup together read one column of 128 lanes](blackwell-1/tmem-load.svg)

The shape is set by the MMA, because the MMA decides which lane holds which row. The width and `.num` are for tuning: wider loads mean fewer instructions and better vectorisation, at the cost of more registers in use at once.

## 3. CUTLASS's UMMA interface

As with earlier MMAs, CUTLASS describes an instruction in two parts. The **MMA atom** in `cute/arch/` wraps the PTX, and the **MMA traits** in `cute/atom/` give its layouts and metadata. The example's atom is `SM100_MMA_F16BF16_SS`, and its template takes the A, B and C types, M and N, the major-ness of A and B, and whether to negate them.

[`01_mma_sm100.cu`, lines 371–385](https://github.com/NVIDIA/cutlass/blob/c01754ffdfe8dfb16b5e26b73ffea8028f687a55/examples/cute/tutorial/blackwell/01_mma_sm100.cu#L371-L385).

```cpp
TiledMMA tiled_mma = make_tiled_mma(SM100_MMA_F16BF16_SS<TypeA, TypeB, TypeC,                 // Mma's A, B, and Accumulator types
                                                         128, 256,                            // Mma M and N dimensions
                                                         UMMA::Major::K, UMMA::Major::K>{});  // A and B layouts

// We can also print and inspect the tiled_mma
print(tiled_mma);
// TiledMMA
//   ThrLayoutVMNK:  (_1,_1,_1,_1):(_0,_0,_0,_0)
//   PermutationMNK: (_,_,_)
// MMA_Atom
//   ThrID:      _1:_0
//   Shape_MNK:  (_128,_256,_16)                      // MmaM, MmaN, MmaK instruction size
//   LayoutA_TV: (_1,(_128,_16)):(_0,(_1,_128))       // TV -> MmaCoordinate mapping for A matrix
//   LayoutB_TV: (_1,(_256,_16)):(_0,(_1,_256))       // TV -> MmaCoordinate mapping for B matrix
//   LayoutC_TV: (_1,(_128,_256)):(_0,(_1,_128))      // TV -> MmaCoordinate mapping for C matrix
```

The name reads in parts:

| Part | Meaning |
|---|---|
| `SM100_MMA` | a `tcgen05.mma` |
| `F16BF16` | A and B are FP16 or BF16, which sets `.kind::f16` |
| `SS` | A and B both from shared memory. `TS` takes A from tensor memory |

Further suffixes mark block scaling and the two-SM form. Unlike the Hopper atoms, the name doesn't carry the shape or exact types. Those are template arguments.

The traits hold what the hardware needs:

- the value types of D, A, B and C, with a check that A and B are 16-bit
- the fragment types: shared memory descriptors for A and B, a tensor memory fragment for C
- K, which is 256 bits divided by the element size, so 16 for FP16
- the instruction descriptor, built by `make_instr_desc`
- `accumulate_`, starting at `ScaleOut::One`

The thread layout tells the biggest change. `ThrID` was `Layout<_32>` for a warp-wide Ampere MMA and `Layout<_128>` for WGMMA. For UMMA it is `Layout<_1>`, as the printout shows: one thread issues it. The "thread" layout is now used for something else, the CTAs that cooperate on one MMA, which is 1 here and 2 for a pair.

## 4. The example, step by step

### 4.1 Tiling global memory

The tile is the instruction's $128 \times 256$ along M and N, and four instructions deep along K:

[`01_mma_sm100.cu`, lines 388–391](https://github.com/NVIDIA/cutlass/blob/c01754ffdfe8dfb16b5e26b73ffea8028f687a55/examples/cute/tutorial/blackwell/01_mma_sm100.cu#L388-L391).

```cpp
auto bM = tile_size<0>(tiled_mma);             // MMA Tile M. We'll use 1 MMAs per MMA Tile M.
auto bN = tile_size<1>(tiled_mma);             // MMA Tile N. We'll use 1 MMAs per MMA Tile M.
auto bK = tile_size<2>(tiled_mma) * Int<4>{};  // MMA Tile K. We'll use 4 MMAs per MMA Tile K. For 16b types, tcgen05.mma has K16.
auto mma_tiler = make_shape(bM, bN, bK);       // (MMA_M, MMA_N, MMA_K)
```

So $b_K = 4 \times 16 = 64$. The 4 is the number of UMMAs per K tile, not the number of K tiles. Each copy into shared memory feeds 4 UMMAs, and with $K = 256$ there are $256 / 64 = 4$ K tiles.

The global tensors and this CTA's tiles of them:

[`01_mma_sm100.cu`, lines 169–185](https://github.com/NVIDIA/cutlass/blob/c01754ffdfe8dfb16b5e26b73ffea8028f687a55/examples/cute/tutorial/blackwell/01_mma_sm100.cu#L169-L185).

```cpp
auto mma_coord = select<1,2,3>(mma_coord_vmnk);
Tensor gA = local_tile(mA, mma_tiler, mma_coord, Step<_1, X,_1>{});  // (MmaTile_M, MmaTile_K, Tiles_K)
Tensor gB = local_tile(mB, mma_tiler, mma_coord, Step< X,_1,_1>{});  // (MmaTile_N, MmaTile_K, Tiles_K)
Tensor gC = local_tile(mC, mma_tiler, mma_coord, Step<_1,_1, X>{});  // (MmaTile_M, MmaTile_N)
Tensor gD = local_tile(mD, mma_tiler, mma_coord, Step<_1,_1, X>{});  // (MmaTile_M, MmaTile_N)

if (thread0()) {
  print("mA:\t"); print(mA); print("\n");   // mA:   gmem_ptr[16b](GMEM_ADDR_A) o (512,256):(256,_1)
  print("mB:\t"); print(mB); print("\n");   // mB:   gmem_ptr[16b](GMEM_ADDR_B) o (1024,256):(256,_1)
  print("mC:\t"); print(mC); print("\n");   // mC:   gmem_ptr[32b](GMEM_ADDR_C) o (512,1024):(1024,_1)
  print("mD:\t"); print(mD); print("\n");   // mD:   gmem_ptr[32b](GMEM_ADDR_D) o (512,1024):(1024,_1)

  print("gA:\t"); print(gA); print("\n");   // gA:   gmem_ptr[16b](GMEM_ADDR_A + offset_for_mma_tile) o (_128,_64,4):(256,_1,_64)
  print("gB:\t"); print(gB); print("\n");   // gB:   gmem_ptr[16b](GMEM_ADDR_B + offset_for_mma_tile) o (_256,_64,4):(256,_1,_64)
  print("gC:\t"); print(gC); print("\n");   // gC:   gmem_ptr[32b](GMEM_ADDR_C + offset_for_mma_tile) o (_128,_256):(1024,_1)
  print("gD:\t"); print(gD); print("\n");   // gD:   gmem_ptr[32b](GMEM_ADDR_D + offset_for_mma_tile) o (_128,_256):(1024,_1)
} __syncthreads();
```

`gA` is $128 \times 64$ for each of the 4 K tiles, strided 256 along M because A is K-major with $K = 256$. `gC` and `gD` are the CTA's $128 \times 256$ part of C and D, strided 1024 along M because they are N-major with $N = 1024$.

On Blackwell, an MMA can span a cluster, so the tile handed to an MMA is no longer simply a CTA's tile. The kernel first works out which MMA this CTA belongs to and its place in it:

[`01_mma_sm100.cu`, lines 153–160](https://github.com/NVIDIA/cutlass/blob/c01754ffdfe8dfb16b5e26b73ffea8028f687a55/examples/cute/tutorial/blackwell/01_mma_sm100.cu#L153-L160). Comments marked `>>` are added here.

```cpp
Layout cluster_layout_vmnk = tiled_divide(make_layout(cluster_shape),
                                          make_tile(typename TiledMMA::AtomThrID{}));

// Construct the MMA grid coordinate from the CTA grid coordinate
// >> which CTA of the MMA this is, always 0 here
auto mma_coord_vmnk = make_coord(blockIdx.x % size<0>(cluster_layout_vmnk), // Peer CTA coordinate
                                 blockIdx.x / size<0>(cluster_layout_vmnk), //    MMA-M coordinate
                                 blockIdx.y,                                //    MMA-N coordinate
                                 _);                                        //    MMA-K coordinate
```

:::{admonition} Going further
:class: my-more

From my review: the peer-CTA coordinate, mode V, is what the pair UMMA of the next article indexes with. With one CTA per MMA, `blockIdx.x % 1` is 0, so the peer mode is 0, as the code shows.
:::

With one CTA per MMA, the peer coordinate is always 0 and the coordinate is just $(0, \texttt{blockIdx.x}, \texttt{blockIdx.y}, \_)$. Clusters are the next article's subject.

Then the MMA splits the tiles for this CTA, `cta_mma` taking the place of Hopper's per-thread `thr_mma`:

[`01_mma_sm100.cu`, lines 203–215](https://github.com/NVIDIA/cutlass/blob/c01754ffdfe8dfb16b5e26b73ffea8028f687a55/examples/cute/tutorial/blackwell/01_mma_sm100.cu#L203-L215).

```cpp
auto mma_v = get<0>(mma_coord_vmnk);
ThrMMA cta_mma = tiled_mma.get_slice(mma_v);   // Use Peer CTA coordinate
Tensor tCgA = cta_mma.partition_A(gA);         // (MmaA, NumMma_M, NumMma_K, Tiles_K)
Tensor tCgB = cta_mma.partition_B(gB);         // (MmaB, NumMma_N, NumMma_K, Tiles_K)
Tensor tCgC = cta_mma.partition_C(gC);         // (MmaC, NumMma_M, NumMma_N)
Tensor tCgD = cta_mma.partition_C(gD);         // (MmaC, NumMma_M, NumMma_N)

if (thread0()) {
  print("tCgA:\t"); print(tCgA); print("\n");  // tCgA:   gmem_ptr[16b](GMEM_ADDR_A + offset_for_mma_tile + offset_for_mma) o ((_128,_16),_1,_4,4):((256,_1),_0,_16,_64)
  print("tCgB:\t"); print(tCgB); print("\n");  // tCgB:   gmem_ptr[16b](GMEM_ADDR_B + offset_for_mma_tile + offset_for_mma) o ((_256,_16),_1,_4,4):((256,_1),_0,_16,_64)
  print("tCgC:\t"); print(tCgC); print("\n");  // tCgC:   gmem_ptr[32b](GMEM_ADDR_C + offset_for_mma_tile + offset_for_mma) o ((_128,_256),_1,_1):((1024,_1),_0,_0)
  print("tCgD:\t"); print(tCgD); print("\n");  // tCgD:   gmem_ptr[32b](GMEM_ADDR_D + offset_for_mma_tile + offset_for_mma) o ((_128,_256),_1,_1):((1024,_1),_0,_0)
} __syncthreads();
```

With one CTA, the split is trivial: `tCgA` is the whole $128 \times 16$ atom of A, 1 atom along M, 4 along K, and 4 K tiles.

### 4.2 Shared memory layouts and swizzle

The shared memory layouts have the shapes the MMA wants, from `partition_shape_A` and `partition_shape_B`, and are swizzled with a K-major 128-byte atom:

[`01_mma_sm100.cu`, lines 421–437](https://github.com/NVIDIA/cutlass/blob/c01754ffdfe8dfb16b5e26b73ffea8028f687a55/examples/cute/tutorial/blackwell/01_mma_sm100.cu#L421-L437).

```cpp
auto mma_shape_A = partition_shape_A(tiled_mma, make_shape(size<0>(mma_tiler), size<2>(mma_tiler)));
// Pre-partitioned Tile Shape (MmaTile_N, MmaTile_K) to post-partitioned (MmaB, NumMma_N, NumMma_K)
auto mma_shape_B = partition_shape_B(tiled_mma, make_shape(size<1>(mma_tiler), size<2>(mma_tiler)));

// Print and inspect mma_shape_A, and mma_shape_B for this example.
print("mma_shape_A:\t"); print(mma_shape_A); print("\n");  // mma_shape_A:  ((_128,_16),_1,_4)
print("mma_shape_B:\t"); print(mma_shape_B); print("\n");  // mma_shape_B:  ((_256,_16),_1,_4)

// A and B tensors are swizzled in SMEM to improve MMA performance.
//  * However, expressing swizzled layouts is very hard.
//  * CuTe provides tile_to_mma_shape functions for SM100 to create swizzled layouts for post-partitioned Mma Shapes
auto sA_layout = UMMA::tile_to_mma_shape(UMMA::Layout_K_SW128_Atom<TypeA>{}, mma_shape_A);
auto sB_layout = UMMA::tile_to_mma_shape(UMMA::Layout_K_SW128_Atom<TypeB>{}, mma_shape_B);

// Print and inspect sA_layout and sB_layout for this example.
print("sA_layout:\t"); print(sA_layout); print("\n");      // sA_layout:   Sw<3,4,3> o smem_ptr[16b](unset) o ((_128,_16),_1,_4):((_64,_1),_0,_16)
print("sB_layout:\t"); print(sB_layout); print("\n");      // sB_layout:   Sw<3,4,3> o smem_ptr[16b](unset) o ((_256,_16),_1,_4):((_64,_1),_0,_16)
```

The swizzle is 128 bytes because the atom's contiguous K run is 64 FP16 values, $16 \times 4 \times 2$ bytes. Shared memory holds A, B, a barrier for the MMA and the tensor memory base address:

[`01_mma_sm100.cu`, lines 121–132](https://github.com/NVIDIA/cutlass/blob/c01754ffdfe8dfb16b5e26b73ffea8028f687a55/examples/cute/tutorial/blackwell/01_mma_sm100.cu#L121-L132).

```cpp
struct SharedStorage
{
  alignas(128) cute::ArrayEngine<TypeA, cute::cosize_v<ASmemLayout>> A;
  alignas(128) cute::ArrayEngine<TypeB, cute::cosize_v<BSmemLayout>> B;

  alignas(16) cute::uint64_t mma_barrier;   // Barrier to track MMA computation on SMEM

  alignas(16) cute::uint32_t tmem_base_ptr; // Base pointer for TMEM allocation

  CUTE_DEVICE constexpr auto tensor_sA() { return make_tensor(make_smem_ptr(A.begin()), ASmemLayout{}); }
  CUTE_DEVICE constexpr auto tensor_sB() { return make_tensor(make_smem_ptr(B.begin()), BSmemLayout{}); }
};
```

The example copies global to shared memory with `cooperative_copy`, which vectorises the copy on its own. A `TiledCopy` or TMA would do as well, and the next article uses TMA.

### 4.3 Operands and the accumulator

`make_fragment_A` and `make_fragment_B` give descriptors over shared memory, and `make_fragment_C` gives a tensor in tensor memory:

[`01_mma_sm100.cu`, lines 223–229](https://github.com/NVIDIA/cutlass/blob/c01754ffdfe8dfb16b5e26b73ffea8028f687a55/examples/cute/tutorial/blackwell/01_mma_sm100.cu#L223-L229).

```cpp
Tensor tCrA = cta_mma.make_fragment_A(tCsA);      // (MmaA, NumMma_M, NumMma_K, Tiles_K)
Tensor tCrB = cta_mma.make_fragment_B(tCsB);      // (MmaB, NumMma_M, NumMma_K, Tiles_K)

// TMEM Allocation
// On SM100 architecture, accumulators are stored exclusively in tensor memory (TMEM).
// ThrMma's make_fragment_C() creates a TMEM tensor with the appropriate layout for the accumulator.
Tensor tCtAcc = cta_mma.make_fragment_C(tCgC);    // (MmaC, NumMma_M, NumMma_N)
```

[`01_mma_sm100.cu`, lines 243–249](https://github.com/NVIDIA/cutlass/blob/c01754ffdfe8dfb16b5e26b73ffea8028f687a55/examples/cute/tutorial/blackwell/01_mma_sm100.cu#L243-L249).

```cpp
if (thread0()) {
  print("tCsA:\t"); print(tCsA); print("\n");     // tCsA:   Sw<3,4,3>_smem_ptr[16b](SMEM_ADDR_A) o ((_128,_16),_1,_4):((_64,_1),_0,_16)
  print("tCsB:\t"); print(tCsB); print("\n");     // tCsB:   Sw<3,4,3>_smem_ptr[16b](SMEM_ADDR_B) o ((_256,_16),_1,_4):((_64,_1),_0,_16)
  print("tCrA:\t"); print(tCrA); print("\n");     // tCrA:   UMMA::DescriptorIterator o (_1,_1,_4):(_0,_0,_2)
  print("tCrB:\t"); print(tCrB); print("\n");     // tCrB:   UMMA::DescriptorIterator o (_1,_1,_4):(_0,_0,_2)
  print("tCtAcc:\t"); print(tCtAcc); print("\n"); // tCtAcc: tmem_[32b](TMEM_ADDR) o ((_128,_256),_1,_1):((_65536,_1),_0,_0)
} __syncthreads();
```

`tCrA` holds one descriptor per UMMA, 4 along K. Their stride is 2 because descriptor addresses count in 16-byte units, and one UMMA's 16 FP16 values along K are 32 bytes. `tCtAcc` has strides `(_65536,_1)`: one step in M is $65536 = 2^{16}$, which moves the lane field of the address by 1, and one step in N moves the column by 1. So element $(1, 1)$ is at `0x0001.0001`, lane 1, column 1.

:::{admonition} My question
:class: my-q

**In `tCtAcc: tmem[32b](TMEM_ADDR) o ((128,256),1,1):((65536,1),0,0)`, why does the lane dimension have a stride of `65536`? Is this because each accumulator value is 32 bits wide?**

No. The `65536` comes from how a tensor memory **address** is encoded, not from the 32-bit width of the values.

An address has two 16-bit fields: the upper 16 bits are the lane and the lower 16 bits the column, so `TMEM_ADDR = (lane << 16) + column`. Since `1 << 16 = 65536`, one step in lane adds 65536 to the address, and one step in column adds 1. Hence the strides `(65536, 1)` for `(lane, column)`.

For example, `(lane=1, column=1)` is `(1 << 16) + 1 = 65537 = 0x0001_0001`: the upper `0001` is lane 1 and the lower `0001` column 1.

The `32b` in `tmem[32b]` is a separate thing, the width of each accumulator value. So the **32-bit value** says how wide the data is, the **32-bit address** says how lane and column are encoded, and the `65536` comes from the second.
:::

### 4.4 The multiply and its synchronisation

UMMA is asynchronous, and it is waited on with an mbarrier, as TMA is. The barrier is set up once:

[`01_mma_sm100.cu`, lines 254–258](https://github.com/NVIDIA/cutlass/blob/c01754ffdfe8dfb16b5e26b73ffea8028f687a55/examples/cute/tutorial/blackwell/01_mma_sm100.cu#L254-L258).

```cpp
if (elect_one_warp && elect_one_thr) {
  cute::initialize_barrier(shared_storage.mma_barrier, /* num_ctas */ 1);
}
int mma_barrier_phase_bit = 0;  // Each barrier has an associated phase_bit.
__syncthreads();                // Make sure all threads observe barrier initialization.
```

:::{admonition} My question
:class: my-q

**Is `initialize_barrier()` a warp-level collective? Why does CUTLASS use both `elect_one_warp` and `elect_one_thr` to initialize it?**

No, one thread can initialise it on its own. `elect_one_warp` picks the warp that runs the UMMAs and `elect_one_thr` picks one thread in it, but which thread does it doesn't matter to the barrier.

The `mbarrier` lives in CTA shared memory, so once it is set up every warp can use it. That is why a `__syncthreads()` follows: **one thread initialises the shared mbarrier → `__syncthreads()` → the whole CTA can use it**.

Choosing the initialising thread from the UMMA warp is arbitrary from the barrier's point of view. `if (threadIdx.x == 0) initialize_barrier(...);` with the same `__syncthreads()` would serve. The tutorial picks `elect_one_warp && elect_one_thr`, but doesn't say that this is a hardware requirement. This is unlike `cute::gemm()`, which the whole selected warp has to enter.

The `1` in `cute::initialize_barrier(shared_storage.mma_barrier, 1)` is **not a thread or warp count** either. It is the expected arrival count, one for the single-CTA UMMA completion. A 2-CTA UMMA can need a different setup.

So there are three scopes: **initialisation** by one elected thread, the **barrier's storage and use** across the CTA, and the **UMMA launch** entered by one elected warp, with CUTLASS choosing the thread that issues it.
:::

and the main loop goes through the K tiles:

[`01_mma_sm100.cu`, lines 263–298](https://github.com/NVIDIA/cutlass/blob/c01754ffdfe8dfb16b5e26b73ffea8028f687a55/examples/cute/tutorial/blackwell/01_mma_sm100.cu#L263-L298). Comments marked `>>` are added here.

```cpp
// >> the first UMMA overwrites tensor memory
tiled_mma.accumulate_ = UMMA::ScaleOut::Zero;

// Execute a MmaTile_M x MmaTile_N x GEMM_K GEMM
for (int k_tile = 0; k_tile < size<3>(tCgA); ++k_tile)
{
  // Step 2a: Load A and B tiles

  // Using auto-vectorized copy operation:
  // - Utilizes 128 threads for parallel data transfer
  // - Copy operations are distributed efficiently across all threads
  // - CuTe can automatically determine optimal vector width
  cooperative_copy<128>(threadIdx.x, tCgA(_,_,_,k_tile), tCsA); // Load MmaTile_M x MmaTile_K A tile
  cooperative_copy<128>(threadIdx.x, tCgB(_,_,_,k_tile), tCsB); // Load MmaTile_N x MmaTile_K B tile

  // Step 2b: Execute the MMAs for this tile

  // Wait for loads to SMEM to complete with __syncthreads()
  // >> every thread has finished its part of the copy
  __syncthreads();

  // tcgen05.mma instructions require single-thread execution:
  // - Only one warp performs the MMA-related loop operations
  // - CuTe operations internally manage the single-thread execution of tcgen05.mma and tcgen05.cp
  // - No explicit elect_one_sync region is needed from the user
  // >> one warp issues; CuTe elects one thread inside gemm
  if (elect_one_warp) {
    // Execute a MmaTile_M x MmaTile_N x MmaTile_K GEMM
    for (int k_block = 0; k_block < size<2>(tCrA); ++k_block) {
      gemm(tiled_mma, tCrA(_,_,k_block), tCrB(_,_,k_block), tCtAcc);
      tiled_mma.accumulate_ = UMMA::ScaleOut::One;
    }
    // Ensure MMAs are completed, only then we can reuse the A and B SMEM.
    // >> tcgen05.commit: arrive on the barrier when the UMMAs finish
    cutlass::arch::umma_arrive(&shared_storage.mma_barrier);
  }
  // Wait MMAs to complete to avoid overwriting the A and B SMEM.
  // >> every thread waits before shared memory is overwritten
  cute::wait_barrier(shared_storage.mma_barrier, mma_barrier_phase_bit);
  mma_barrier_phase_bit ^= 1;
}
```

:::{admonition} My question
:class: my-q

**In the Blackwell UMMA mainloop, what is the difference between `size<3>(tCgA)` in the outer `k_tile` loop and `size<2>(tCrA)` in the inner `k_block` loop?**

`size<3>(tCgA)` is the number of CTA-sized K tiles, 4 here. `size<2>(tCrA)` is the number of UMMAs inside one K tile, also 4 here.

`tCgA` has modes `(MmaA, NumMma_M, NumMma_K, Tiles_K)`, and CuTe counts modes from 0, so `size<3>` is `Tiles_K`. With `(bM,bN,bK) = (128,256,64)` and `K=256`, it is 4, and the outer loop covers `K=[0,64)`, `[64,128)`, `[128,192)` and `[192,256)`. Each pass loads a whole `A[bM,bK]` and `B[bK,bN]` into shared memory. This is the main loop walking K, not a split made for pipelining.

`tCrA` is the MMA's view of the **current `bK` tile**, and its mode 2 is `NumMma_K`: the UMMAs of K depth 16 it takes to use up one tile, `64/16 = 4`. The article stresses that this 4 is **UMMAs per K tile, not the number of K tiles**.

So `k_tile` answers **"which CTA-sized K tile am I on?"**, and `k_block` answers **"which UMMA inside that tile am I issuing?"** Four outer tiles, four UMMAs each.
:::

:::{admonition} My question
:class: my-q

**If a PTX UMMA instruction such as `tcgen05.mma` is supposed to be issued by only one thread, why does CUTLASS use `if (elect_one_warp) { cute::gemm(...); }` rather than simply `if (threadIdx.x == 0) { cute::gemm(...); }`? Would adding `__syncthreads()` afterwards make the single-thread version safe?**

Because `cute::gemm()` is entered by a whole warp even though only one thread issues the instruction, and no, a later `__syncthreads()` doesn't help. **The participation scope of a wrapper doesn't have to equal the issue scope of the instruction it ends in.**

A warp-level collective expects a set of lanes to take part, as `__shfl_sync()`, `__ballot_sync()`, `__syncwarp()` or a warp election do. That is unlike `x = a + b`, which thread 0 can run alone.

With `if (elect_one_warp)`, all 32 lanes of that warp enter `cute::gemm()`. They don't all issue `tcgen05.mma`. CUTLASS's UMMA code runs its warp-level steps and then elects the one thread that issues the PTX: **selected warp → all lanes enter `cute::gemm()` → CUTLASS elects one thread → that thread issues `tcgen05.mma`**.

With `if (threadIdx.x == 0)`, the code cuts participation to one lane *before* entering something that expects the warp, so CUTLASS's warp-level steps are missing their lanes, and the article warns that this can deadlock. A `__syncthreads()` afterwards can only gather threads once they reach it. It can't supply the missing lanes to operations that already happened inside `cute::gemm()`.
:::

In order:

1. One thread initialises the barrier with an arrival count of 1, and a `__syncthreads()` makes that visible.
2. The first UMMA uses `ScaleOut::Zero` and overwrites the accumulator. After it, `accumulate_` is `One`.
3. Each K tile is copied in by all 128 threads, then one warp issues the 4 UMMAs.
4. That warp calls `umma_arrive` on the barrier, and every warp waits on it, with a phase bit that flips each time, before the next copy overwrites shared memory.

![One K tile in time: all threads copy, sync, one warp issues four UMMAs and commits to the barrier, all threads wait before the next copy](blackwell-1/umma-sync.svg)

:::{admonition} My question
:class: my-q

**In the Blackwell UMMA loop, what is the exact relationship between `umma_arrive(mma_barrier)` and `wait_barrier(mma_barrier, phase)`? Does `umma_arrive()` synchronize all asynchronous work in the CTA, and does `wait_barrier()` literally check whether SMEM is free?**

No to both. `umma_arrive()` means **"when my earlier UMMAs finish, arrive on this barrier"**, and `wait_barrier()` waits for the barrier's phase. The barrier knows nothing about shared memory. It is the kernel that makes "phase complete" mean "safe to reuse".

`umma_arrive()` is `tcgen05.commit...mbarrier::arrive::one`. It makes the barrier track **all earlier asynchronous `tcgen05` operations of the same kind issued by this thread**: for `.cta_group::1`, its single-CTA operations, and for `.cta_group::2`, the pair-CTA ones. When those finish, the hardware arrives once on the barrier. It isn't a wait itself, and it doesn't cover other asynchronous work in the CTA.

`wait_barrier(mma_barrier, phase)` is the other side: it waits until the given phase completes. The barrier only knows its phase, arrival count and transaction count. The kernel sets up the rule that this phase can't complete until the UMMAs reading the current A/B tile have finished, so when the wait returns, the code can conclude **"those UMMAs no longer read this shared memory, so it can be overwritten"**. The barrier is a completion token for the buffer's lifetime, not a lock on an address range.

Across a cluster, `tcgen05.commit` can also signal barriers in other CTAs. The plain form signals the one barrier it is given, and the `.multicast::cluster` form signals the barrier at the same offset in each CTA of a mask. Each CTA still owns its barrier: the cluster gives cross-CTA signalling, not one shared barrier.
:::

:::{admonition} My question
:class: my-q

**In a persistent Hopper GEMM using TMA + WGMMA, how should the synchronization and shared-memory pipeline be understood relative to a Blackwell UMMA kernel? In particular, what is the scope and ownership of the N-stage SMEM buffers, what do the per-stage `full` and `empty` barriers actually protect, and how do the asynchronous completion protocols of TMA, WGMMA, and `tcgen05` differ?**

The stages and barriers belong to one CTA. The barriers guard the lifetime of each stage in software. And the three engines report completion differently: TMA counts bytes on a full barrier, WGMMA has its own commit and wait groups that software then turns into a release, and `tcgen05.commit` can arrive on the empty barrier itself.

**Ownership.** Persistence is about scheduling and is separate from the mainloop. A persistent CTA may take many tiles, but for each one its K loop runs over **that CTA's shared memory**. The PTX ISA defines `.shared` memory per CTA: other CTAs in a cluster can reach it, but it still belongs to the CTA that defines it. A three-stage Hopper pipeline is `SMEM = [A0][B0] [A1][B1] [A2][B2]`, each `[As][Bs]` the A and B of one K tile: three regions of one CTA's shared memory, not three CTAs or three memories.

**Barriers.** There is a full and an empty barrier **per stage**, `full_barrier[0..N-1]` and `empty_barrier[0..N-1]`. An `mbarrier` is an 8-byte `.b64` object in shared memory. It can synchronise subsets of a CTA's threads, track asynchronous operations, and do one-way synchronisation across CTAs in a cluster. `mbarrier.init` sets its phase, expected and pending arrival counts and transaction count. So `producer_acquire(1)` waits on `empty_barrier[1]`, "has the last consumer given up `[A1][B1]`?", and then TMA may overwrite it. `consumer_wait(1)` watches `full_barrier[1]`, "has the new `[A1][B1]` arrived?". `consumer_release(1)` returns the stage. The barriers don't know the address range `[A1][B1]`: CUTLASS pairs each barrier with a stage as a **software rule for the buffer's lifetime**.

**Warp roles on Hopper.** A producer warpgroup fills these stages with TMA and a consumer warpgroup drains them with WGMMA, both taking part in one pipeline of the CTA. WGMMA works at warpgroup scope: its synchronisation instructions are warpgroup-level, and `.aligned` requires the whole warpgroup to take part.

**TMA's protocol.** The producer adds the expected bytes with `mbarrier.arrive.expect_tx` or `mbarrier.expect_tx`, then issues the copy, whose completion does the matching `complete-tx`. The PTX ISA allows `mbarrier.complete_tx` on `.shared::cta` or `.shared::cluster` barriers, with `.scope` separately giving which threads see its effect. So: **expect bytes → issue the copy → hardware completes the count → the phase can complete → the consumer may read**.

**WGMMA's protocol.** `wgmma.commit_group.sync.aligned` gathers the uncommitted `wgmma.mma_async` operations into a new group **per warpgroup**, and `wgmma.wait_group.sync.aligned N` waits until at most `N` groups are pending. Reading the accumulator, or registers used for A, before the right wait is undefined. So `commit_group` doesn't "commit the four warps": it commits the WGMMAs into what `wait_group` tracks. `wgmma.wait_group 0` answers **"has this warpgroup's Tensor Core work finished?"**, not **"may stage 1 be overwritten?"**, since WGMMA never saw `empty_barrier[1]`. Hopper code bridges the two: **`commit_group → wait_group<0> → consumer_release(stage)`**.

**`tcgen05`'s protocol.** `tcgen05.commit` is asynchronous and makes a barrier track **all earlier qualifying `tcgen05` operations issued by this thread**, `.cta_group::1` or `.cta_group::2` as given. When they finish, `.mbarrier::arrive::one` arrives once. So a UMMA-aware `consumer_release(stage)` can issue `tcgen05.commit ... [empty_barrier[stage]]`, meaning **"when my earlier `tcgen05` work has finished, arrive and release this stage"**, without first waiting for the UMMAs itself. That is why the simple tutorial's `umma_arrive` and `wait_barrier` protect a single A/B buffer, and a multistage kernel does the same with one empty barrier per stage.

**Two lifetimes on Blackwell.** An A/B stage can be recycled once the UMMAs reading that K tile finish, but the accumulator in tensor memory lives across all the K tiles until the reduction ends. So one completion signal returns stages to TMA, and another tells the epilogue that the result is ready. `TmaUmma` and `UmmaAsync` are CUTLASS's names for these, not PTX terms.

**Across CTAs.** The arrival from `tcgen05.commit` has **cluster scope**, and `.multicast::cluster` signals the barrier at the **same shared memory offset in each CTA in `ctaMask`**. That doesn't make one barrier for the cluster: each CTA keeps its own, and one completion signals all of them.
:::

Only one warp enters the UMMA loop, and CUTLASS picks one thread inside `gemm` by itself. Calling `gemm` from a single thread instead, already elected, deadlocks.

### 4.5 Out of tensor memory

The copy out uses `SM100_TMEM_LOAD_32dp32b1x`, which wraps `tcgen05.ld.sync.aligned.32x32b.x1.b32` into one 32-bit register:

[`01_mma_sm100.cu`, lines 302–321](https://github.com/NVIDIA/cutlass/blob/c01754ffdfe8dfb16b5e26b73ffea8028f687a55/examples/cute/tutorial/blackwell/01_mma_sm100.cu#L302-L321). Comments marked `>>` are added here.

```cpp
// Create the tiled copy operation for the accumulator (TMEM -> RMEM)
// >> hard-wired to 4 warps, one per 32 lanes
TiledCopy tiled_t2r_copy = make_tmem_copy(SM100_TMEM_LOAD_32dp32b1x{}, tCtAcc);
ThrCopy   thr_t2r_copy   = tiled_t2r_copy.get_slice(threadIdx.x);

Tensor tDgC = thr_t2r_copy.partition_D(tCgC);                   // (CpyD, NumCpy_M, NumCpy_N)
Tensor tDrC = make_fragment_like(tDgC);                         // (CpyD, NumCpy_M, NumCpy_N)
// Load C tensor GMEM -> RMEM
copy(tDgC, tDrC);

Tensor tDtAcc = thr_t2r_copy.partition_S(tCtAcc);               // (CpyS, NumCpy_M, NumCpy_N)
Tensor tDgD   = thr_t2r_copy.partition_D(tCgD);                 // (CpyD, NumCpy_M, NumCpy_N)
using AccType = typename decltype(tCtAcc)::value_type;
Tensor tDrAcc = make_tensor<AccType>(shape(tDgD));              // (CpyD, NumCpy_M, NumCpy_N)
// Load TMEM -> RMEM
// >> tensor memory to registers
copy(tiled_t2r_copy, tDtAcc, tDrAcc);

// AXPBY RMEM -> RMEM: tDrC = alpha * tDrAcc + beta * tDrC
// >> D = alpha * accumulator + beta * C, in registers
axpby(alpha, tDrAcc, beta, tDrC);
// Store RMEM -> GMEM
copy(tDrC, tDgD);
```

:::{admonition} My question
:class: my-q

**In the Blackwell CUTLASS epilogue code, explain what each tensor name represents, what memory space it refers to, and how the data moves from the UMMA accumulator toward global memory.**

The accumulator goes from tensor memory (`tCtAcc`, seen by each thread as `tDtAcc`) into registers (`tDrAcc`), and from registers to global memory at the places this thread owns (`tDgD`, part of `tCgD`).

- **`tCtAcc`** is the CTA's accumulator, in **tensor memory**: the actual values the UMMAs produced. `tC` marks the CTA-level view, and `tAcc` says it is the accumulator.
- **`tDtAcc`**, from `thr_t2r_copy.partition_S(...)`, is **this thread's source part** under the tensor-memory-to-register copy. It is not a tensor of coordinates but a view into the real accumulator storage, telling the copy which elements this thread loads.
- **`tCgD`** is the CTA's **global memory destination** for D, and **`tDgD`**, from `partition_D(tCgD)`, is this thread's view of its own output addresses. It is not temporary storage.
- **`tDrAcc`** is real **per-thread register storage**, made with `make_tensor<AccType>(shape(tDgD))`. Its shape matches this thread's output elements, so the loaded values line up with the places they will be stored.

`copy(tiled_t2r_copy, tDtAcc, tDrAcc)` is only the first step: **`tCtAcc` in tensor memory → this thread's view `tDtAcc` → registers `tDrAcc`**. It doesn't store anything to global memory. The accumulator has to come into registers before it can be processed or stored. In NVIDIA's file above, `axpby` then combines `tDrAcc` with C into `tDrC`, and `copy(tDrC, tDgD)` writes it out.
:::

:::{admonition} Going further
:class: my-more

From my review: the article doesn't mention `tcgen05.wait::ld`, which has to come before the loaded registers are used, or the `tcgen05` fence after the wait on the MMA barrier. Both are described in the PTX ISA under `tcgen05`.
:::

`make_tmem_copy` builds the copy for exactly 4 warps, because each warp can only reach its own 32 lanes.

:::{admonition} My question
:class: my-q

**What does the following CUTLASS TMEM assertion verify, and does it check that the exact contiguous TMEM indices are correct? `assert(((threadIdx.x / 32) % 4) == (((tmem_addr >> 16) / 32) % 4));`**

It checks only that the warp running the copy matches the quarter of tensor memory, the lane group, encoded in `tmem_addr`. It doesn't check the exact element, column or offset inside that quarter.

The left side, `(threadIdx.x / 32) % 4`, is the warp's place in its group of four. The right side takes the lane from the upper 16 bits of the address and turns it into the same group number. Warp 1 could be in the right group, group 1, but at the wrong offset within it, and the assertion would still pass. It is a **coarse consistency check**. The exact mapping of values to tensor memory locations comes from the copy and layout machinery, such as `ValID`, `atom_v_layout` and `make_cotiled_copy`.
:::

The traits of `SM100_TMEM_LOAD_32dp32b1x` describe it in bits:

- `ThrID = Layout<_32>`, a warp-wide instruction
- the source, tensor memory, as `(_32,_1024):(_0,_1)` in bits, with the thread mode suppressed. 1024 bits is 32 lanes of 32 bits
- the destination, registers, as `(_32,_32):(_32,_1)`, one 32-bit register per thread
- the lane stride `TMEM::DP_b`, $2^{21}$ in bits, which is the same $2^{16}$ in 32-bit cells as in `tCtAcc`

For thread 0, the partitioned source is `((_32,_1),_256,_1,_1):((_65536,_0),_1,_0,_0)`: 32 lanes of its warp at stride $2^{16}$, then 256 columns at stride 1. The registers are `((_1,_1),_256,_1,_1)`, 256 values per thread, one row of the accumulator. After the copy the accumulator is ordinary register data, scaled and stored with `axpby`.

## 5. Allocating and freeing tensor memory

`cute::TMEM::Allocator1Sm` wraps `tcgen05.alloc` and `tcgen05.dealloc`. One warp allocates, here all 512 columns, `Sm100TmemCapacityColumns`, though the accumulator needs only 256. The address goes into shared memory, because every thread needs it for the epilogue, even though only one thread hands it to the UMMA:

[`01_mma_sm100.cu`, lines 234–241](https://github.com/NVIDIA/cutlass/blob/c01754ffdfe8dfb16b5e26b73ffea8028f687a55/examples/cute/tutorial/blackwell/01_mma_sm100.cu#L234-L241).

```cpp
using TmemAllocator = cute::TMEM::Allocator1Sm;
TmemAllocator tmem_allocator{};

if (elect_one_warp) {
  tmem_allocator.allocate(cute::TMEM::Sm100TmemCapacityColumns, &shared_storage.tmem_base_ptr);
}
__syncthreads(); // Wait for all threads until warp0 allocates TMEM
tCtAcc.data() = shared_storage.tmem_base_ptr;
```

At the end, the same warp gives up the right to allocate and then frees the columns:

[`01_mma_sm100.cu`, lines 325–330](https://github.com/NVIDIA/cutlass/blob/c01754ffdfe8dfb16b5e26b73ffea8028f687a55/examples/cute/tutorial/blackwell/01_mma_sm100.cu#L325-L330).

```cpp
// Release the right to allocate before deallocations so that the next CTA can rasterize
// Then deallocate TMEM
if (elect_one_warp) {
  tmem_allocator.release_allocation_lock();
  tmem_allocator.free(shared_storage.tmem_base_ptr, cute::TMEM::Sm100TmemCapacityColumns);
}
```

`release_allocation_lock` wraps `tcgen05.relinquish_alloc_permit`, a promise that this CTA won't allocate again, which lets another CTA waiting for tensor memory on the same SM go ahead.

![Tensor memory over a CTA's life: warp 0 allocates and writes the base address to shared memory, every thread reads it, and warp 0 releases the permit and frees the columns at the end](blackwell-1/tmem-alloc.svg)

CUTLASS's warp-specialized SM100 GEMM kernels show the fuller version of this. For debugging, compiling with `--g-tensor-memory-access-check` makes a kernel fail at run time when it reads uninitialised or out-of-range tensor memory.

## 6. What changed from Hopper

The shape of a GEMM kernel is the same. Two things change.

1. **UMMA works at the level of the CTA**, not the thread, so the tiled MMA and the synchronisation change, and one thread issues it.
2. **The accumulator is in tensor memory**, which is managed by hand, and a special tiled copy brings it into registers.

This example uses one SM per UMMA and a trivial cluster. The next article adds clusters, multicast and the two-SM UMMA. The article points to NVIDIA's GTC 2025 talk on programming Blackwell Tensor Cores with CUTLASS, by Cris Cecka and Mihir Awatramani, for more.

The example code above is from NVIDIA's [CUTLASS](https://github.com/NVIDIA/cutlass), copyright (c) 2024 - 2026 NVIDIA CORPORATION & AFFILIATES, used under its [BSD-3-Clause licence](https://github.com/VerySmallBrain/llm-systems/blob/main/LICENSE-cutlass).
