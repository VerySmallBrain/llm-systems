# Hopper 1: WGMMA

:::{admonition} Overview
:class: overview

- On Hopper, a Tensor Core multiply is issued by a whole warpgroup of 128 threads with one asynchronous instruction, `wgmma.mma_async`.
- B is always read from shared memory and A can be, through 64-bit descriptors rather than registers. The accumulator stays in registers, spread over the 128 threads.
- Shared memory must be laid out the way WGMMA expects, and the instruction needs its own fences and waits because it runs in the background.
:::

This page follows the structure of Colfax Research's [WGMMA tutorial](https://research.colfax-intl.com/cutlass-tutorial-wgmma-hopper/), in new words. The article is built on NVIDIA's own tutorial, [`wgmma_sm90.cu`](https://github.com/NVIDIA/cutlass/blob/c01754ffdfe8dfb16b5e26b73ffea8028f687a55/examples/cute/tutorial/hopper/wgmma_sm90.cu), so the code below is the same file, at CUTLASS commit `c01754f`. The diagrams are drawn for this page.

**The running example.** The NT GEMM in `wgmma_sm90.cu`, where both A and B are MN-major:

| | Value |
|---|---|
| Data type | FP16 in, FP16 accumulate |
| CTA tile $b_M \times b_N \times b_K$ | $128 \times 128 \times 64$ |
| Shared memory stages $b_P$ | 3 |
| WGMMA atom | $64 \times 64 \times 16$ |
| Atoms per tile | 2 along M, 2 along N, 4 along K |
| Threads | 128, one warpgroup |

## 1. Where WGMMA sits

The article opens a series on Hopper GEMM that works from the inside out. This part is the multiply of one tile by the Tensor Cores. The next part is how one CTA overlaps loading with computing, and the third is how the tiles are handed out across the GPU. Each later step relies on this one.

## 2. Warpgroup MMA

A **warpgroup** is four consecutive warps, 128 threads, where the first warp's index is a multiple of 4. The instruction `wgmma.mma_async` is issued by all 128 threads together, and it computes either $C = AB + C$ or, with C switched off, $C = AB$.

Where each operand lives is fixed:

- **B** is in shared memory.
- **A** is in shared memory or in registers.
- **C**, the accumulator, is in registers.

![A warpgroup of four warps issues one WGMMA: A from shared memory or registers, B from shared memory, C in the registers of all 128 threads](hopper-1/wgmma-operands.svg)

The article then works through five things in turn: how CUTLASS calls WGMMA, which shared memory layouts it accepts, how it is synchronised, and, underneath, core matrices and descriptors.

## 3. WGMMA in a CUTLASS kernel

The GEMM has the usual shape. Tiles of $b_M \times b_N \times b_K$ are fixed at compile time, and the grid has $\lceil M/b_M \rceil \times \lceil N/b_N \rceil$ CTAs, one per output tile. Each CTA keeps its tile of C in registers. The main loop runs $\lceil K/b_K \rceil$ times. Each time, a tile of A and a tile of B go into circular buffers `sA` and `sB` in shared memory, and `cute::gemm` multiplies one stage of each into the accumulator. At the end, the epilogue writes the accumulator to global memory.

`sB` is held as $N \times K$, the transpose of B's $K \times N$ in the maths, so that both operands are indexed with K second. The last mode of `sA` and `sB` is the stage.

The prologue sets up the partitions:

[`wgmma_sm90.cu`, lines 157–173](https://github.com/NVIDIA/cutlass/blob/c01754ffdfe8dfb16b5e26b73ffea8028f687a55/examples/cute/tutorial/hopper/wgmma_sm90.cu#L157-L173).

```cpp
ThrMMA thr_mma = mma.get_slice(threadIdx.x);
Tensor tCsA = thr_mma.partition_A(sA);                               // (MMA,MMA_M,MMA_K,PIPE)
Tensor tCsB = thr_mma.partition_B(sB);                               // (MMA,MMA_N,MMA_K,PIPE)
Tensor tCgC = thr_mma.partition_C(gC);                               // (MMA,MMA_M,MMA_N)

// Allocate registers for pipelining
Tensor tCrA = thr_mma.make_fragment_A(tCsA);                         // (MMA,MMA_M,MMA_K,PIPE)
Tensor tCrB = thr_mma.make_fragment_B(tCsB);                         // (MMA,MMA_N,MMA_K,PIPE)
// Allocate the accumulators -- same size as the projected data
Tensor tCrC = thr_mma.make_fragment_C(tCgC);                         // (MMA,MMA_M,MMA_N)

CUTE_STATIC_ASSERT_V((size<1>(tCgC) == size<1>(tCsA)));              // MMA_M
CUTE_STATIC_ASSERT_V((size<2>(tCgC) == size<1>(tCsB)));              // MMA_N
CUTE_STATIC_ASSERT_V((size<2>(tCsA) == size<2>(tCsB)));              // MMA_K

// Clear the accumulators
clear(tCrC);
```

and the main loop wraps the multiply in WGMMA's synchronisation:

[`wgmma_sm90.cu`, lines 264–274](https://github.com/NVIDIA/cutlass/blob/c01754ffdfe8dfb16b5e26b73ffea8028f687a55/examples/cute/tutorial/hopper/wgmma_sm90.cu#L264-L274). Comments marked `>>` are added here.

```cpp
// Wait on all cp.async -- optimize by pipelining to overlap GMEM reads
cp_async_wait<0>();

// >> keeps the compiler from moving accumulator reads or writes across this point
warpgroup_fence_operand(tCrC);
// >> wgmma.fence: orders earlier register accesses before the WGMMAs
warpgroup_arrive();
// (V,M,K) x (V,N,K) => (V,M,N)
// >> issues 2 × 2 × 4 = 16 WGMMAs for one stage
cute::gemm(mma, tCrA(_,_,_,k_pipe_read), tCrB(_,_,_,k_pipe_read), tCrC);
// >> closes those 16 into one group
warpgroup_commit_batch();
/// Wait on the GMMA barrier for K_PIPE_MMAS (or fewer) outstanding to ensure smem_pipe_write is consumed
// >> waits until no group is outstanding
warpgroup_wait<0>();
warpgroup_fence_operand(tCrC);
```

:::{admonition} My question
:class: my-q

**A Hopper GEMM kernel computes a CTA tile of `128 × 128 × 64`, where `bM = 128`, `bN = 128`, and `bK = 64`. If the WGMMA atom has shape `64 × 64 × 16`, how many WGMMA atom-shaped MMA contributions are required to compute the full CTA tile? Explain how the atom covers the M, N, and K dimensions.**

16: `2_M × 2_N × 4_K`. But the factors mean different things.

Along M, `128 / 64 = 2` atoms are needed, and along N, `128 / 64 = 2`. So the `128 × 128` output tile holds `2 × 2 = 4` separate `64 × 64` output regions.

Along K, each atom consumes only `K = 16`, while the CTA's shared memory tile has `bK = 64`. So each `64 × 64` region needs `64 / 16 = 4` WGMMAs in turn, each taking a different `K = 16` slice of A and B and accumulating into the *same* region.

So the `2 × 2` in M and N are **different parts of the `128 × 128` output**, while the `4` in K is **successive contributions to the same parts**.
:::

:::{admonition} My question
:class: my-q

**A `64 × 64 × 16` WGMMA atom is executed collectively by a warpgroup of 128 threads. Since a CTA with `bK = 64` requires `64 / 16 = 4` WGMMA contributions along K, does this mean that each thread calculates 4 output elements? If not, what does the `4` represent, and how many output accumulator elements correspond to each thread for one `64 × 64` WGMMA result?**

No. The `4` is the number of WGMMAs along K, and each thread holds **32** accumulators for one `64 × 64` result.

The `4` comes from `bK / 16 = 64 / 16`, and those four WGMMAs all add into the same output elements. The per-thread count comes from the output instead: `64 × 64 = 4096` accumulators spread over 128 threads, `4096 / 128 = 32` each. The four K contributions keep accumulating into those same 32 values. They don't make four different output elements per thread.
:::

Four things here are specific to WGMMA, and the next sections take them in order:

1. the `TiledMMA` that picks the instruction
2. the shared memory layouts of `sA` and `sB`
3. the shape of the fragments that `partition_A`, `partition_B` and `make_fragment_C` produce
4. `tCrA` and `tCrB`, which are not copies of the data but descriptors

## 4. The TiledMMA

For FP16 with both operands MN-major:

[`wgmma_sm90.cu`, lines 332–332](https://github.com/NVIDIA/cutlass/blob/c01754ffdfe8dfb16b5e26b73ffea8028f687a55/examples/cute/tutorial/hopper/wgmma_sm90.cu#L332-L332).

```cpp
TiledMMA tiled_mma = make_tiled_mma(SM90_64x64x16_F16F16F16_SS<GMMA::Major::MN,GMMA::Major::MN>{});
```

The atom wraps the PTX instruction `wgmma.mma_async.sync.aligned.m64n64k16.f16.f16.f16`. Its name reads in parts:

| Part | Meaning |
|---|---|
| `SM90` | Hopper |
| `64x64x16` | the atom's $M \times N \times K$ |
| `F16F16F16` | the types of A, B and the accumulator |
| `SS` | A from shared memory. `RS` takes A from registers |
| `GMMA::Major::MN` twice | A and B are MN-major. `K` would mean K-major |

:::{admonition} My question
:class: my-q

**In WGMMA, what do `K-major` and `MN-major` mean, and how do they relate to the conventional row-major CUDA GEMM `A[M,K] × B[K,N] → C[M,N]`?**

They say which dimension of an operand is contiguous in memory. `K-major` means K is contiguous. `MN-major` means the operand's *non-K* dimension is contiguous: M for A, N for B.

A row-major CUDA GEMM stores `A[M,K]`, where consecutive elements step along K, so A is **K-major**. It stores `B[K,N]`, where consecutive elements step along N, so B is **MN-major, specifically N-major**. The familiar row-major GEMM is therefore **A K-major, B MN-major** in WGMMA terms.

So `MN-major` reads as "M-major for A, N-major for B", not as an operand with `M × N` dimensions.
:::

The shapes are limited. M is always 64. N is any multiple of 8 from 8 to 256. K covers 32 bytes, so it is 16 for 16-bit types. Only 16-bit types may be MN-major. Every other type must be K-major, because the instruction can transpose only FP16 and BF16 operands.

One atom uses one warpgroup, so the launch has `size(tiled_mma)` = 128 threads:

[`wgmma_sm90.cu`, lines 351–351](https://github.com/NVIDIA/cutlass/blob/c01754ffdfe8dfb16b5e26b73ffea8028f687a55/examples/cute/tutorial/hopper/wgmma_sm90.cu#L351-L351).

```cpp
dim3 dimBlock(size(tiled_mma));
```

To use two warpgroups, pass an atom layout as well, `make_tiled_mma(atom, Layout<Shape<_2,_1,_1>>{})`. That stacks two atoms along M, so $b_M$ has to be a multiple of 128 and `size(tiled_mma)` becomes 256. `make_tiled_mma` also takes a permutation of M, N and K, which this example doesn't use.

## 5. Shared memory layouts for WGMMA

Two things constrain `sA` and `sB`. The atom has to divide the tile, so $b_M$ and $b_N$ are multiples of 64 and $b_K$ a multiple of 16. And WGMMA reads shared memory in a swizzled pattern, so the layout can't be a plain strided one. The safe way to build it is from CUTLASS's GMMA layout atoms, tiled out to the tile shape with `tile_to_shape`:

[`wgmma_sm90.cu`, lines 313–322](https://github.com/NVIDIA/cutlass/blob/c01754ffdfe8dfb16b5e26b73ffea8028f687a55/examples/cute/tutorial/hopper/wgmma_sm90.cu#L313-L322).

```cpp
// Define CTA tile sizes (static)
auto bM = Int<128>{};
auto bN = Int<128>{};
auto bK = Int< 64>{};
auto cta_tiler = make_shape(bM, bN, bK);                   // (BLK_M, BLK_N, BLK_K)
auto bP = Int<3>{};  // Pipeline

// Define the smem layouts (static)
auto sA = tile_to_shape(GMMA::Layout_MN_SW128_Atom<TA>{}, make_shape(bM,bK,bP));
auto sB = tile_to_shape(GMMA::Layout_MN_SW128_Atom<TB>{}, make_shape(bN,bK,bP));
```

For `half_t`, the MN-major 128-byte atom is a $64 \times 8$ block, $(64, 8) : (1, 64)$, with the swizzle `Sw<3,4,3>` on top. Its contiguous run, 64 values of 2 bytes, is 128 bytes, which is where the name comes from. `tile_to_shape` repeats it column-major over $(b_M, b_K, b_P) = (128, 64, 3)$: 2 atoms along M, 8 along K, 3 stages. Printed, `sA` is

```text
Sw<3,4,3> o smem_ptr[16b](unset) o ((_64,_2),(_8,_8),_3):((_1,_512),(_64,_1024),_8192)
```

Each atom holds $64 \times 8 = 512$ values, so the next atom along M is 512 away and the next along K is 1024 away, and one stage is $128 \times 64 = 8192$.

:::{admonition} My question
:class: my-q

**A Hopper GEMM uses a CTA tile of `128 × 128 × 64`, a WGMMA atom of `64 × 64 × 16`, and an A shared-memory layout atom of `(64,8):(1,64)`. The A shared-memory buffer has logical shape `128 × 64 × 3`, where `3` is the number of pipeline stages. Why does CuTe print its shape as `((_64,_2),(_8,_8),_3)`, and how do these nested dimensions relate to the WGMMA atom, CTA tile, and SMEM layout atom?**

Because CuTe keeps the factorisation of the shared memory *layout* atom, not of the WGMMA atom. Three different "atoms" and tiles are in play here, and only one of them sets this shape.

- The **CTA tile** `128 × 128 × 64` gives A a `128 × 64` `(M,K)` tile, and with three stages the buffer is `128 × 64 × 3`.
- The **WGMMA atom** `64 × 64 × 16` describes *computation*, not storage. One WGMMA reads a `64 × 16` region of A.
- The **shared memory layout atom** `(64,8):(1,64)` is the repeating *physical* pattern A is stored in. It is `64 × 8`, so it repeats `128 / 64 = 2` times along M and `64 / 8 = 8` times along K.

CuTe keeps that repetition instead of flattening it. `(_64,_2)` is 64 M values in one layout atom, times 2 repetitions, giving 128. `(_8,_8)` is 8 K values in one layout atom, times 8, giving 64. `_3` is the stages. Multiplied out, `(64×2, 8×8, 3) = (128,64,3)`.
:::

:::{admonition} My question
:class: my-q

**Given an MN-major shared-memory layout atom `(_64,_8):(_1,_64)`, explain how `cute::tile_to_shape` tiles this atom over an SMEM tensor of shape `(_128,_64)` to produce the layout `((_64,_2),(_8,_8)):((_1,_512),(_64,_1024))`.**

The inner strides `1` and `64` come from the atom and describe moving inside one atom. The outer strides `512` and `1024` describe moving between copies of the atom.

MN-major means M is contiguous for A, which is what the atom's strides `(1,64)` say: one step in M moves 1 element, one step in K moves 64. One atom holds `64 × 8 = 512` elements, and inside it the unswizzled offset is `m + 64k`.

To cover `(128,64)`, the atom is repeated `128 / 64 = 2` times along M and `64 / 8 = 8` times along K, giving the shape `((_64,_2),(_8,_8))`. The outer M stride is `512`, one whole atom. The outer K stride is `1024` because the copies are laid out column-major: each K column of atoms holds 2 atoms along M, so the next column starts `2 × 512 = 1024` elements on.
:::

:::{admonition} My question
:class: my-q

**For an MN-major SW128 shared-memory layout atom using `half_t`, why does the contiguous direction of the atom have length `64`? How is this related to the `128` in `SW128`, and what is the corresponding design rule for the no-swizzle, SW32, SW64, and SW128 modes?**

Because 64 `half_t` values are 128 bytes, and the `128` in `SW128` is the swizzle width in **bytes**, not 128 elements. The rule is that the atom's contiguous extent, in bytes, equals the swizzle width.

In an MN-major atom the MN dimension is contiguous, and `64 × sizeof(half_t) = 64 × 2 = 128 bytes`. For `half_t` the rule gives:

| Mode | Bytes | Contiguous `half_t` values |
|---|---|---|
| no swizzle | 16 | 8 |
| SW32 | 32 | 16 |
| SW64 | 64 | 32 |
| SW128 | 128 | 64 |

So in `(_64,_8):(_1,_64)`, the `64` matters because M is contiguous and its 64 values fill exactly the 128 bytes of SW128.
:::

![The 64 × 8 atom tiled into one 128 × 64 stage: two atoms down M, eight across K, with strides 512 and 1024](hopper-1/smem-atoms.svg)

The K-major version, as in the file's TN GEMM, swaps the atom's orientation:

[`wgmma_sm90.cu`, lines 413–414](https://github.com/NVIDIA/cutlass/blob/c01754ffdfe8dfb16b5e26b73ffea8028f687a55/examples/cute/tutorial/hopper/wgmma_sm90.cu#L413-L414).

```cpp
auto sA = tile_to_shape(GMMA::Layout_K_SW128_Atom<TA>{}, make_shape(bM,bK,bP));
auto sB = tile_to_shape(GMMA::Layout_K_SW128_Atom<TB>{}, make_shape(bN,bK,bP));
```

:::{admonition} My question
:class: my-q

**Given the K-major SW128 shared-memory layout atom `(_8,_64):(_64,_1)`, explain how `cute::tile_to_shape` tiles this atom over an SMEM tensor of shape `(_128,_64,_3)`. Show how this initially produces `((_8,_16),(_64,_1),_3):((_64,_512),(_1,_0),_8192)` and explain why CuTe can coalesce this layout to `(_128,_64,_3):(_64,_1,_8192)`.**

The atom repeats 16 times along M and once along K, and both repeated modes then merge into single modes because each continues exactly where its inner part ends.

K-major means K is contiguous: a step in K moves `1`, a step in M moves `64`. One atom holds `8 × 64 = 512` elements. To cover `(128,64,3)`, it repeats `128 / 8 = 16` times along M and `64 / 64 = 1` time along K, so the shape is `((_8,_16),(_64,_1),_3)`.

The inner strides come straight from the atom: `64` for M, `1` for K. The outer M stride is `512`, one whole atom, so M is `(_8,_16):(_64,_512)`. Along K only one copy is needed, because the atom already spans 64. A mode of size 1 can never advance, so its stride is written `0`, giving `(_64,_1):(_1,_0)`. Each stage holds `128 × 64 = 8192` elements, so the stage stride is `8192`.

The M mode coalesces because `512 = 8 × 64`: the 8 inner positions at stride 64 end exactly where the next outer position begins, so `(_8,_16):(_64,_512)` becomes `_128:_64`. The K mode `(_64,_1):(_1,_0)` becomes `_64:_1`, because a size-1 outer mode adds no positions. The result is `(_128,_64,_3):(_64,_1,_8192)`.

The unswizzled offset is then `64*m + k + 8192*p`: K has stride 1, M has stride 64, and each stage starts 8192 elements after the last.
:::

and gives `(_128,_64,_3):(_64,_1,_8192)` underneath the same kind of swizzle.

:::{admonition} Going further
:class: my-more

**permutation k**

Still to be worked out: what the permutation argument of `make_tiled_mma` does. A starting point is the [CUTLASS discussion on it](https://github.com/NVIDIA/cutlass/discussions/1345).
:::

There are eight atoms in all: MN-major or K-major, each with no swizzle (`INTER`) or a swizzle of 32, 64 or 128 bytes, such as `Layout_MN_INTER_Atom` or `Layout_K_SW64_Atom`. Two rules go with them. The shape passed to `tile_to_shape` must be $(b_M, b_K, b_P)$ or $(b_N, b_K, b_P)$, in that order, and the atom must divide it.

## 6. Fragments and descriptors

`mma.get_slice(threadIdx.x)` gives each of the 128 threads its view. For WGMMA the views look different from those of earlier MMAs.

**`tCsA`** is not a per-thread slice. Every thread sees the whole of `sA`, regrouped by the atom:

```text
((_64,(_8,_2)),_2,_4,_3):((_1,(_64,_1024)),_512,_2048,_8192)
```

The modes are `(MMA, MMA_M, MMA_K, PIPE)`. The first is one atom's $64 \times 16$ block of A. Its K extent of 16 is two atoms' worth of 8 columns, which is why it reads `(_8,_2)` with strides 64 and 1024. Then come $\text{MMA\_M} = b_M/64 = 2$ atoms along M, $\text{MMA\_K} = b_K/16 = 4$ along K, and 3 stages. `tCsB` prints the same, because `sB` has the same shape and layout.

:::{admonition} My question
:class: my-q

**Given the A shared-memory layout `((_64,_2),(_8,_8)):((_1,_512),(_64,_1024))`, explain step-by-step how it becomes the WGMMA-oriented layout `((_64,(_8,_2)),_2,_4,_3):((_1,(_64,_1024)),_512,_2048,_8192)`. In particular, explain what the inner `(_8,_2):(_64,_1024)` represents, why the stride between its two K=8 pieces is `1024` rather than `512`, what happens to the elements corresponding to offsets `512–1023`, and why the outer modes `_2:_512` and `_4:_2048` appear.**

It is the same shared memory, regrouped around what one WGMMA reads. The eight K groups of 8 are factored as `8 = 2 × 4`: two of them make the K = 16 that one WGMMA needs, and four such pairs span the CTA's K = 64. No data moves.

Start from the layout atom `(64,8):(1,64)`, 512 elements. The full tile `((64,2),(8,8)):((1,512),(64,1024))` has its second 64-row group at offset 512 and its K groups of 8 at stride 1024.

The stride 1024 does **not** mean that offsets 512 to 1023 are skipped. A stride describes moving one coordinate with the others fixed. Holding the M group at the first one and moving to the next K group goes from 0 to 1024. The range starting at 512 belongs to the *other* M group, reached by changing the M coordinate instead. So the first four atom positions have bases 0, 512, 1024 and 1536, and the 512–1023 region is covered by the M mode of stride 512.

One `64×64×16` WGMMA reads `64_M × 16_K` of A, but one layout atom has only `64_M × 8_K`. So one WGMMA operand joins two K = 8 atoms within the same 64-row group. That is the inner `(_64,(_8,_2)):(_1,(_64,_1024))`: stride 1 along M, 64 along K inside an atom, and 1024 to the second K atom *with the same M group*. It can't be 512, because a move of 512 changes the M group, not K.

The rest follows. `_2:_512` is the `128 / 64 = 2` WGMMA positions along M, with the stride inherited from the M mode. `_4:_2048` is the `64 / 16 = 4` WGMMA positions along K: each takes two K groups of stride 1024, so the next one is `2 × 1024 = 2048` on. `_3:_8192` is the stages, `128 × 64 = 8192` elements each.
:::

**`tCrA`** holds descriptors, not data:

```text
GMMA::DescriptorIterator o (_1,_2,_4,_3):(_0,_64,_256,_1024)
```

One descriptor stands for the whole $64 \times 16$ atom, so the first mode has size 1. The strides are the shared memory strides of `tCsA`, now counted in 16-byte units: 512 values of 2 bytes is 1024 bytes, or 64; 2048 values is 256; 8192 values is 1024. A descriptor is 64 bits, and only one at a time sits in registers. So the `make_fragment_A` call in the prologue copies nothing, and the main loop has no shared-to-register copy.

:::{admonition} Going further
:class: my-more

**tCrA: GMMA::DescriptorIterator o (_1,_2,_4,_3):(_0,_64,_256,_1024)**

Still to be worked out in full. The reading in the paragraph above, strides in 16-byte units, is a first step.
:::

**`tCrC`** is real data, the accumulator in registers:

```text
((_2,_2,_8),_2,_2):((_1,_2,_4),_32,_64)
```

One $64 \times 64$ atom has 4096 values over 128 threads, 32 per thread, the $2 \times 2 \times 8$ of the first mode. With 2 atoms along M and 2 along N, each thread holds 128 accumulators.

:::{admonition} My question
:class: my-q

**A CTA computes a `128 × 128 × 64` GEMM tile using WGMMA atoms of shape `64 × 64 × 16`. How many output accumulator elements does each thread own for the full CTA tile? Does the fact that `bK = 64` requires multiple WGMMA operations affect this number?**

It depends on how the 4 output atoms are shared among warpgroups. K doesn't change it.

The `128 × 128` output has `(128 / 64) × (128 / 64) = 4` atoms of `64 × 64`. Each atom's 4096 values over a 128-thread warpgroup give 32 per thread **per output atom**. If **one warpgroup computes all 4 atoms**, as in `wgmma_sm90.cu`, each thread owns `4 × 32 = 128`. If **four warpgroups each compute one atom**, each thread owns 32. In general, it is 32 times the number of atoms each warpgroup owns.
:::

Which 32 values a thread holds follows a fixed pattern. Each warp owns 16 rows of the atom. Within them, thread 0 has rows 0 and 8, columns 0 and 1, and the same four places again every 8 columns. The next thread moves 2 columns along, and so on through the 4 threads that share a row.

![The accumulator of one 64 × 64 atom: each warp owns 16 rows, and thread 0 holds rows 0 and 8, columns 0 and 1 of every 8-column block](hopper-1/acc-layout.svg)

**`tCgC`** is the same pattern over global memory. With $M = N = 512$ and C column-major, it prints as `((_2,_2,_8),_2,_2):((512,_8,4096),_64,32768)`: the next column is 512 away, the row 8 down is 8 away, the next 8-column block is 4096 away, and the next atom is 64 rows or 64 columns away.

:::{admonition} My question
:class: my-q

**A Hopper GEMM kernel operates on a larger GEMM with dimensions `(M,N,K)`, while each CTA computes a tile of size `(bM,bN,bK) = (128,128,64)`. The global output tensor C is M-major, and in this example its full M extent is `M = 512`, giving the global-memory layout `C(m,n) → m + 512n`. The WGMMA atom has shape `64×64×16`.**

**For thread 0, CUTLASS prints the output GMEM tensor slice as `tCgC: ((_2,_2,_8),_2,_2):((512,_8,4096),_64,32768)`.**

**Explain how this shape and its strides are derived. Include the PTX-defined positioning of thread 0's first four accumulator values, explain how this expands into the `2×2×8 = 32` values belonging to thread 0, and derive the strides `512`, `8`, `4096`, `64`, and `32768`. Clearly distinguish the full GEMM dimensions `(M,N,K)` from the CTA tile dimensions `(bM,bN,bK)`.**

The shape comes from the WGMMA accumulator pattern and the `2 × 2` atoms of the CTA tile. The strides come from the *full* C tensor, `offset(m,n) = m + 512n`. The 512 is the full M extent, not anything to do with `bM = bN = 128`.

`(128,128,64)` is the CTA tile, a `128×128` region of the larger C, reduced over a K tile of 64. K is not a dimension of C, because GEMM reduces over it.

One WGMMA produces a `64×64` region, 4096 accumulators, 32 per thread over 128 threads. CUTLASS writes the 32 as `(_2,_2,_8)`. The count follows from the arithmetic, but the grouping and positions come from the PTX accumulator mapping. Thread 0's first four values sit at `(0,0)`, `(0,1)`, `(8,0)` and `(8,1)`. The first `_2` steps between the two neighbouring N positions, the second between the two M positions 8 apart, and the `_8` repeats that group of four at N = 0, 8, 16, …, 56. With coordinates `(a,b,c)`, thread 0 is at `m = 8b` and `n = a + 8c`.

Substituting into the C layout: `offset = 8b + 512(a + 8c) = 512a + 8b + 4096c`. So the first `_2` has stride `512` (one step in N), the second `_2` has stride `8` (eight steps in M), and the `_8` has stride `8 × 512 = 4096` (eight steps in N). That is `(_2,_2,_8):(512,8,4096)`.

The last two modes tile the atom over the CTA tile: `MMA_M = bM/64 = 2` and `MMA_N = bN/64 = 2`. The next atom along M is 64 rows down, and M is contiguous, so stride `64`. The next along N is 64 columns over, so stride `64 × 512 = 32768`.
:::

## 7. Inside `cute::gemm`

`cute::gemm` loops over the MMA_M, MMA_N and MMA_K modes and ends in the overload that multiplies one atom's worth, `(V) x (V) => (V)`. That calls the atom's `fma`, which holds the inline PTX for `m64n64k16`. Its arguments are:

- two 64-bit descriptors, for A and B
- sixteen 32-bit registers of accumulator, `d00` to `d15`. Sixteen registers of two FP16 values each make the 32 values per thread
- `scale_D`, 0 or 1, which decides whether the old C is added. 0 is how the first multiply of a tile overwrites the accumulator.

Four more settings are fixed at compile time in the atom's type: `scaleA` and `scaleB`, 1 or −1, which negate an operand, and `tnspA` and `tnspB`, 0 for K-major and 1 for MN-major.

## 8. Synchronising WGMMA

`wgmma.mma_async` returns before the multiply is done. Reading or writing the accumulator registers too early, or letting the compiler reorder them, gives wrong results or forces the compiler to serialise the code. The four calls in the main loop map onto PTX like this:

| CUTLASS | PTX | What it does |
|---|---|---|
| `warpgroup_arrive()` | `wgmma.fence.sync.aligned` | orders earlier accesses to the registers WGMMA uses |
| `cute::gemm(...)` | `wgmma.mma_async` | issues the multiplies |
| `warpgroup_commit_batch()` | `wgmma.commit_group.sync.aligned` | gathers the uncommitted WGMMAs into a group |
| `warpgroup_wait<N>()` | `wgmma.wait_group.sync.aligned N` | waits until at most N groups are outstanding |

![One stage of the main loop: fence, sixteen WGMMAs in flight, one commit, and a wait before the accumulator is touched](hopper-1/wgmma-sync.svg)

This is the order the PTX documentation gives for a GEMM: put the operands in place, fence, issue, commit, wait, and only then use the results.

A few details sit behind each step.

- **The fence** is needed before the first WGMMA and whenever registers that WGMMA uses have been touched in between. WGMMAs back to back with the same accumulator shape, as in the MMA_K loop, need none between them.
- **Shared memory written by threads** is a separate matter. If the operands were written to shared memory by ordinary stores, `fence.proxy.async` is needed as well, because WGMMA reads shared memory through the async proxy. CUTLASS wraps it as `cutlass::arch::fence_view_async_shared()`. Operands loaded by TMA are already in the async proxy and need none.
- **The commit** here closes one group of $\text{MMA\_M} \times \text{MMA\_N} \times \text{MMA\_K} = 16$ WGMMAs.
- **The wait** with $N = 0$ waits for all of them. A larger $N$ lets the next stage's WGMMAs be issued while the last ones finish, which is how FlashAttention-3 overlaps its GEMMs with the softmax.

`wgmma_sm90.cu` also brackets the multiply with `warpgroup_fence_operand(tCrC)`, a compiler-level guard on the accumulator registers that the article doesn't discuss. And it loads its tiles with `cp.async` through the threads, which go through the generic proxy, then calls `cp_async_wait<0>()` and issues the WGMMAs with no `__syncthreads()` or proxy fence in between. By the rule above a proxy fence would be expected, so that part of the file is worth checking before it is copied.

## 9. Core matrices and descriptors

Underneath, WGMMA reads shared memory in **core matrices**. A core matrix is 8 rows in the strided direction by 16 bytes in the contiguous one. For 16-bit values that is $8 \times 8$.

Take both operands K-major. Then one atom's block of A, $64 \times 16$, is $8 \times 2$ core matrices, 8 down M and 2 along K. B's $N \times 16$ is $(N/8) \times 2$.

![K-major A for one atom: 8 × 2 core matrices of 8 rows by 16 bytes, LBO between neighbours along K and SBO between neighbours along M](hopper-1/core-matrices.svg)

A descriptor tells the hardware where those core matrices are:

- the start address
- the **leading byte offset** (LBO), the distance between neighbouring core matrices along K
- the **stride byte offset** (SBO), the distance between neighbouring core matrices along M or N
- the swizzle mode: none, 32, 64 or 128 bytes
- a base offset, used when the start isn't aligned to the swizzle pattern

`make_gmma_desc` builds the descriptor from a CuTe shared memory layout and works out LBO, SBO and the swizzle for the canonical atoms. Writing $T$ for the number of values in 16 bytes, the K-major layouts it accepts are

$$
\texttt{Swizzle<}s\texttt{,4,3>} \circ \big((8, m), (T, 2)\big) : \big((wT, \text{SBO}), (1, \text{LBO})\big)
$$

with $s = 0, 1, 2, 3$ for no swizzle, 32, 64 and 128 bytes, and $w = 1, 2, 4, 8$ the matching width in units of 16 bytes. For the compact layouts:

| Swizzle | LBO | SBO |
|---|---|---|
| none | 128 bytes | 256 bytes |
| 32 bytes | not given | 256 bytes |
| 64 bytes | not given | 512 bytes |
| 128 bytes | not given | 1024 bytes |

For the swizzled layouts the article gives only SBO. With 64- and 128-byte swizzles the layouts are not compact: two or four atom tiles are interleaved along K.

:::{admonition} Reading the wording
:class: my-word

**For an FP16 K-major A operand with a WGMMA atom of `64×64×16`, explain the article's statement about 32B, 64B, and 128B swizzled SMEM layouts: for 64- and 128-byte swizzle the admissible WGMMA layouts are not compact; instead two or four WGMMA operand tiles sit side by side along K, which gives strides of `4T` and `8T` for the core matrix M mode; put another way, swizzling interleaves the 2, 4 or 8 core matrices that are next to each other along K, and for 64- and 128-byte swizzle these belong to different WGMMA atoms. Why is the 32B case compact, while the 64B and 128B cases contain core matrices belonging to multiple WGMMA operands?**

Because one WGMMA operand always spans K = 16, and only the 32-byte atom stops exactly there. The 64- and 128-byte atoms run on along K into the next one or three WGMMA operands.

For FP16, `wA = 64_M × 16_K`.

- **32-byte swizzle:** the K-major atom is `8_M × 16_K`, exactly one WGMMA's K. Eight atoms stacked along M make `wA`. There is **one WGMMA operand along each atom's K extent**, so this is compact.
- **64-byte swizzle:** the atom is `8_M × 32_K`. K = 0–15 belongs to one WGMMA K step and K = 16–31 to the next, so **two operand tiles sit side by side in K**. With `T = 8`, the `4T` stride is 32.
- **128-byte swizzle:** the atom is `8_M × 64_K`, holding **four operand tiles side by side**: K = 0–15, 16–31, 32–47 and 48–63. Here `8T` is 64.

The second half of the statement says the same at the scale of core matrices. An FP16 core matrix is 16 bytes, 8 elements, along K, so one WGMMA needs **two K-adjacent core matrices**. A 32-byte swizzle groups two of them, both in the same WGMMA. A 64-byte swizzle groups four, across two WGMMA operands, and a 128-byte swizzle groups eight, across four.

So the two halves are one fact at two levels: 1, 2 or 4 WGMMA operands per atom, or equally 2, 4 or 8 core matrices. **The 32-byte atom stops at the edge of one operand, while 64 and 128 bytes cross into two and four.** That is what "not compact" means here.
:::

MN-major operands follow a similar scheme, again under `Swizzle<s,4,3>`, with the contiguous mode first. The article lists the layout for each swizzle mode.

## 10. What comes next

So a WGMMA needs a full warpgroup, a shape from a short list, shared memory laid out by a GMMA atom and `tile_to_shape`, and the fence, commit and wait around it. Descriptors take the place of the register fragments of earlier GPUs. The next article adds TMA, and with it the overlap of loading and computing.

The example code above is from NVIDIA's [CUTLASS](https://github.com/NVIDIA/cutlass), copyright (c) 2024 - 2026 NVIDIA CORPORATION & AFFILIATES, used under its [BSD-3-Clause licence](https://github.com/VerySmallBrain/llm-systems/blob/main/LICENSE-cutlass).
