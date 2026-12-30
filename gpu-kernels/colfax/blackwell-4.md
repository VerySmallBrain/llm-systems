# Blackwell 4: hardware block scaling

:::{admonition} Overview
:class: overview

- Block scaling lets a Blackwell Tensor Core multiply 8-, 6- and 4-bit numbers, each small group of them with its own 8-bit scale factor.
- The scale factors must be in tensor memory when the multiply runs, in a layout fixed by the hardware.
- NVIDIA's example kernel stores them in global memory in that layout already, so they travel GMEM → SMEM → TMEM without being rearranged.
:::

This page follows the structure of Colfax Research's [Blackwell 4 article on hardware-supported block scaling](https://research.colfax-intl.com/cutlass-tutorial-hardware-supported-block-scaling-with-nvidia-blackwell-gpus/), in new words. Where the article shows code, the matching lines of NVIDIA's [`dense_blockscaled_gemm_persistent.py`](https://github.com/NVIDIA/cutlass/blob/3476ddb7bd6ca4161a0169103ceaa20ce0eb891f/examples/python/CuTeDSL/blackwell/dense_blockscaled_gemm_persistent.py) take its place, at CUTLASS commit `3476ddb`. The diagrams are drawn for this page.

**The running example.** One CTA computes a $128 \times 256$ output tile: $b_M = 128$ rows of A and $b_N = 256$ columns of B. Two formats are followed side by side:

| | mxf8 | nvf4 |
|---|---|---|
| A and B | 8-bit (E4M3 or E5M2) | 4-bit (E2M1) |
| Values per scale factor, $V$ | 32 | 16 |
| K extent of one UMMA, $K_{\text{atom}}$ | 32 | 64 |
| K extent of one CTA tile, $b_K = 4K_{\text{atom}}$ | 128 | 256 |

## 1. What block scaling computes

A low-precision number can only cover a narrow range of values. Block scaling widens it: every short run of values along K carries one scale factor, and the Tensor Core multiplies each value by its scale before the multiply-add.

Write $V$ for the number of values that share a scale factor. Row $i$ of A is cut into chunks of $V$ along K, and chunk $c$ has scale $s^A_{i,c}$. Column $j$ of B is cut the same way, with scales $s^B_{c,j}$. Then

$$
D_{ij} = \sum_{k} \left(A_{ik}\, s^A_{i,\lfloor k/V \rfloor}\right)\left(B_{kj}\, s^B_{\lfloor k/V \rfloor, j}\right) + C_{ij}.
$$

So SFA has $M \times K/V$ entries and SFB has $K/V \times N$. With one scale for the whole matrix, or one per value, this would be the two extremes. Blackwell supports the middle ground for dense GEMM, with $V = 16$ or $V = 32$.

![A is cut into chunks along K, and each chunk has one scale factor in SFA](blackwell-4/blockscale-gemm.svg)

## 2. The scaled formats

A block-scaled operand can be thought of as its own data type: a vector of $V$ low-precision values plus one scale. Four combinations exist:

| Name | Values | $V$ | Scale factor |
|---|---|---|---|
| mxf8 | E5M2 or E4M3 | 32 | UE8M0 |
| mxf6 | E3M2 or E2M3 | 32 | UE8M0 |
| mxf4 | E2M1 | 32 | UE8M0 |
| nvf4 | E2M1 | 16 | UE4M3 |

Both scale types are 8 bits with no sign, and both can hold NaN but not infinity.

- **UE8M0** is all exponent. It represents $2^x$ for $-127 \le x \le 127$.
- **UE4M3** is E4M3 with the sign bit always 0. It is more precise but reaches only 448. The largest E2M1 value is 6, so an nvf4 vector can reach $6 \times 448 = 2688$.

The three mx formats come from the Open Compute Project's Microscaling specification. nvf4 is NVIDIA's own. Because it has a scale every 16 values instead of every 32, its scale factors take twice as many bytes for the same matrix.

## 3. The block-scaled UMMA instruction

The instruction is `tcgen05.mma` with the `.block_scale` qualifier. Its PTX form is in the [PTX ISA](https://docs.nvidia.com/cuda/parallel-thread-execution/), under `tcgen05.mma`. Most of it is the ordinary UMMA from Blackwell 1: D in tensor memory, B in shared memory through a descriptor, A in either, and an instruction descriptor. Two arguments are new, the tensor memory addresses of SFA and SFB. Each address points at the scale factor for entry $(0, 0)$. Scale factors can only be read from tensor memory.

### 3.1 The `.kind` qualifier

- **`mxf8f6f4`** takes mixed 8-, 6- and 4-bit inputs. It is the scaled form of `f8f6f4` from Blackwell 3, with the same operand types and the same 16-byte padding in shared and tensor memory.
- **`mxf4`** takes only 4-bit inputs, with UE8M0 scales.
- **`mxf4nvf4`** also takes only 4-bit inputs, and accepts either scale type.

The two 4-bit kinds read packed operands, two values to a byte. `mxf8f6f4` gives each 4-bit value a byte of its own, so a 4-bit-only workload uses half the shared memory with `mxf4` or `mxf4nvf4`.

![Packed 4-bit values, two per byte, next to padded ones, one per byte](blackwell-4/fp4-packing.svg)

For `mxf4nvf4`, the scale type is chosen at run time, in the instruction descriptor.

### 3.2 How many scale factors one UMMA reads

`.block16` and `.block32` give $V$, the number of values per scale factor. The hardware counts it the other way round: how many scale factors one UMMA needs for each row of A and each column of B.

One UMMA covers 32 bytes along K, so $K_{\text{atom}} = 32$ for 8-bit inputs and 64 for 4-bit ones. The number of scale factors per row is

$$
\text{SF}_{\text{atom}} = \frac{K_{\text{atom}}}{V},
$$

which PTX writes as `.scale_vec::1X`, `::2X` or `::4X`:

| | $K_{\text{atom}}$ | $V$ | $\text{SF}_{\text{atom}}$ | scale_A per UMMA | scale_B per UMMA |
|---|---|---|---|---|---|
| `mxf8f6f4`, block32 | 32 | 32 | 1X | $M \times 1$ | $N \times 1$ |
| `mxf4` or `mxf4nvf4`, block32 | 64 | 32 | 2X | $M \times 2$ | $N \times 2$ |
| `mxf4nvf4`, block16 | 64 | 16 | 4X | $M \times 4$ | $N \times 4$ |

Only these rows are allowed. Block32 needs UE8M0 scales, and block16 accepts either type. The CTA tile in this example is four UMMAs deep, $b_K = 4K_{\text{atom}}$.

## 4. Where scale factors sit in tensor memory

Tensor memory is 128 lanes by 512 columns of 32-bit cells. The scale factors for one UMMA fill a tile 32 lanes high: lane $l$ of column $X + c$ holds row $32c + l$ of SFA, so $b_M = 128$ takes 4 columns. Each cell has room for four 1-byte scale factors, and what goes in those four bytes depends on the scale vector size.

![The 32 × 4 scale-factor tile, and the four bytes of one cell for 1X, 2X and 4X](blackwell-4/tmem-sf-tile.svg)

### 4.1 block32, 1X, $K_{\text{atom}} = 32$, for `mxf8f6f4`

Each UMMA needs one scale per row, a single byte. The instruction descriptor carries a 2-bit `SFA_ID` (bits 29 and 30) that says which byte of the cell to read, so one cell holds the scales of four different UMMAs.

With $b_M = 128$, SFA takes 4 columns. SFB takes between 1 and 8, depending on $b_N$, so at most 12 columns hold scale factors. Only 32 lanes are drawn, but the other 96 lanes of those columns are taken too and cannot be used for anything else.

:::{admonition} My question
:class: my-q

**For the PTX `tcgen05.mma` `.kind::mxf8f6f4` case with `block32`, `.scale_vec::1X`, `atom_K = 32`, and an MMA A operand of shape `M × K = 128 × 32`, explain the TMEM scale-factor-A layout shown in the NVIDIA PTX diagram. What do `M0 SF0`, lanes 0–31, columns `X` through `X+3`, bit ranges `[0:7]` through `[24:31]`, and `SFA_ID` mean? How much TMEM is required for SFA, and how does this relate to the larger CTA `bK` and to SFB?**

One UMMA needs 128 SFA values, one per row of A, held in 32 lanes of 4 TMEM columns. Each 32-bit cell has room for four such bytes, and `SFA_ID` picks which byte a UMMA reads, so the four bytes can serve four UMMAs.

For `.kind::mxf8f6f4`, the UMMA atom has `atom_K = 32` and uses `block32` scaling, so each 32-element K vector has one scale factor: `atom_SFK = atom_K / sf_vec_size = 32 / 32 = 1`.

PTX calls this **`.scale_vec::1X`**: `scale_A` has shape **`M × 1`** and `scale_B` **`1 × N`**. So for an `M=128` A operand, one UMMA needs **128 SFA values, one for each of the 128 A rows**. PTX defines `.scale_vec_size` exactly as the number of columns of `scale_A` and of rows of `scale_B`.

`M0 SF0` means **scale-factor element 0 for A row M0**. It scales that row's 32 A elements over this UMMA's K extent. Likewise `M1 SF0` applies to row M1, through `M127 SF0` for row M127. They are all `SF0` because `.scale_vec::1X` gives only one scale-factor element along K per row. With `2X` or `4X`, the scale matrix would have two or four along this dimension.

The diagram shows only **32 TMEM lanes**, 0–31, so one TMEM column places the scale factors of 32 M rows across those lanes. Since `M=128`, `128 / 32 = 4`, and SFA spans **four TMEM columns**: `X` holds M0–M31, `X+1` M32–M63, `X+2` M64–M95, and `X+3` M96–M127. So the useful SFA data takes 32 lanes of four columns, **4 of the 512 TMEM columns**. Although the diagram shows values on only 32 lanes, the other lanes of those columns shouldn't be treated as free storage in this allocation.

Each scale factor is an **8-bit value**, but a TMEM lane/column location is a **32-bit word**. So each location has four separate byte positions: `[0:7]`, `[8:15]`, `[16:23]` and `[24:31]`. That is why `M0 SF0` seems to appear four times. They are **not four scale factors read by one `.scale_vec::1X` UMMA**. They are four byte-aligned scale-factor sets packed into the same 32-bit locations, each selectable on its own. PTX uses selector information to choose which elements are read; for `1X`, one selected byte gives the scale factor.

The two-bit **`SFA_ID`** selects one of these byte sub-columns. `SFA_ID=00` selects one whole colour/sub-column across columns `X...X+3`, `01` another, and likewise `10` and `11`. With one `SFA_ID` chosen, the UMMA gets exactly the **128 × 1 SFA matrix** it needs: 32 selected bytes from each of four columns, `32 × 4 = 128` scale factors. The other three colours are three other independently selectable SFA matrices.

This can be related to the CTA's **`bK`**, though the PTX layout doesn't require a particular mapping. For `mxf8f6f4`, one UMMA atom has `atom_K=32`. If the kernel chooses `bK=128`, the CTA's K tile holds `bK / atom_K = 128 / 32 = 4` UMMA K steps, each needing its own `128 × 1` SFA matrix for its 32-element K range. **The four SFA matrices given by `SFA_ID=00, 01, 10, 11` could therefore serve those four successive K steps**, one for `K=0...31`, another for `K=32...63`, and so on. But `SFA_ID` only says which byte sub-column forms the SFA matrix; PTX doesn't define the four `SFA_ID` values as the four `bK/atom_K` steps.

Finally, **SFB follows the corresponding Tensor Memory layout**, with its extent set by `N`. For `.scale_vec::1X/block32`, the scale factors occupy **1-byte-aligned sub-columns**, with `SFB_ID` selecting the **byte offset in the TMEM word**. In the tutorial's `bM=128`, `bN=8...256` example, `scale_A` takes `4` such 32-lane column regions and `scale_B` `1...8`, `12` at most. The PTX diagrams show only these `32` lanes; Tensor Memory itself has `128` lanes per column.
:::

### 4.2 block32, 2X, $K_{\text{atom}} = 64$, for `mxf4` and `mxf4nvf4`

Each UMMA needs two scales per row, two neighbouring bytes aligned to 2. `SFA_ID` can only be `00` or `10`, so one cell serves two UMMAs. A 4-bit CTA tile has $b_K = 256$, four UMMAs, so SFA takes 8 columns and SFB up to 16.

### 4.3 block16, 4X, $K_{\text{atom}} = 64$, for `mxf4nvf4`

Each UMMA needs four scales per row, the whole cell. `SFA_ID` must be `00`, though the descriptor still carries it. SFA takes 16 columns and SFB up to 32, which makes 48.

:::{admonition} My question
:class: my-q

**For Blackwell block-scaled `tcgen05.mma`, how do `atom_K`, `block16`/`block32`, and `.scale_vec::1X/2X/4X` relate? For the `.kind::mxf4nvf4`, `atom_K=64`, `.scale_vec::4X/block16` case, explain the `scale_A` Tensor Memory layout shown in the PTX diagram, including `M0SF0...M0SF3`, the `4` groups across M, and why only `SFA_ID=00` is valid.**

The number of scale factors per row is `atom_K / block size`, and `.scale_vec` names that number. For `mxf4nvf4` with block16 that is `64 / 16 = 4`, which fills the whole 32-bit cell, so no other byte position is left to select and `SFA_ID` must be `00`.

PTX defines `.scale_vec_size` as the number of columns of `scale_A` and of rows of `scale_B`. So `.scale_vec::1X`, `2X` and `4X` mean that one MMA reads `1`, `2` or `4` scale factors along its K extent for each A row and B column.

How many values each scale factor covers is the block-scaling granularity: `block32` means one scale factor per `32` elements along K, `block16` one per `16`. Therefore `number of scale factors = atom_K / scale block size`:

- For `.kind::mxf8f6f4`, `atom_K=32`. With `block32`, `32 / 32 = 1`: `.scale_vec::1X`.
- For `.kind::mxf4`, `atom_K=64`. With `block32`, `64 / 32 = 2`: `.scale_vec::2X`, `[32 elements × SF0] [32 elements × SF1]`.
- For `.kind::mxf4nvf4`, `atom_K` is still `64`, but `block16` is also supported. Then `64 / 16 = 4`: `.scale_vec::4X`, `[16 × SF0] [16 × SF1] [16 × SF2] [16 × SF3]`. So **going from `2X` to `4X` doesn't change `atom_K`**. The MMA's K extent stays `64`; the granularity changes from `2` block32 scale factors to `4` block16 ones.

In the `.scale_vec::4X` diagram, **each row of `scale_A` therefore has `4` scale factors**. `M0SF0`, `M0SF1`, `M0SF2` and `M0SF3` are row `M0`'s four, for the `4` consecutive block16 vectors in that UMMA's `K=64`. The same goes for every row through `M127`.

The diagram shows the `M=128` rows in four groups of 32, `M0...M31`, `M32...M63`, `M64...M95` and `M96...M127`, which are four TMEM columns. Each occupied lane/column word holds that row's `SF0...SF3` in its four bytes. So the diagram is the whole logical `scale_A` matrix for one UMMA: `128 × 4 = 512` one-byte SF values. CUTLASS's interleaved GMEM layout is arranged so this TMEM organisation can be loaded efficiently, but GMEM and TMEM layouts shouldn't be conflated.

For `1X`, an SF takes a 1-byte-aligned sub-column, so four byte offsets can be selected. For `2X`, the two SFs take a 2-byte-aligned sub-column, so two halfword positions. For `4X`, the four SFs fill the whole 4-byte word, so there is no other position: `SFA_ID` must be `00`.

This diagram is still only **1 UMMA K step**. If the main loop uses `bK=256`, then `bK / atom_K = 256 / 64 = 4`, so the A tile holds `4` UMMA K steps. Each needs its own `128 × 4` matrix, so the whole `bK` tile needs `4 × (128 × 4) = 128 × 16` A scale factors: `K=0...63 → M × 4 SFs`, `K=64...127 → M × 4 SFs`, `K=128...191 → M × 4 SFs`, `K=192...255 → M × 4 SFs`; the whole `bK=256 → M × 16 SFs`.

For `bM=128`, that gives a **16-column SFA requirement** for the whole tile. `scale_B` follows the corresponding layout along N; at the largest `bN` considered, SFB needs up to `32` such column regions, `48` for SFA and SFB together.
:::

## 5. The CUTLASS implementation

The rest follows NVIDIA's `dense_blockscaled_gemm_persistent.py` and looks only at what block scaling adds to an ordinary UMMA kernel.

### 5.1 Operands and scale factors in global memory

A and B are handled as for `f8f6f4` in Blackwell 3. Sub-byte types need the tensor map type `CU_TENSOR_MAP_DATA_TYPE_16U4_ALIGN8B`, and CUTLASS sets that up itself. A CTA tile has $b_M = 128$ with one CTA per UMMA, and 128 or 256 with two. Only $b_M = 128$ with one CTA, and 256 with two, are followed here.

The scale factors are plain bytes, so TMA loads them like any 8-bit data. The simplest arrangement is to keep them in global memory in the order tensor memory wants. Then one SFA tile for one $K_{\text{atom}}$ of 64 with block16, $128 \times 4 = 512$ bytes, is contiguous:

![One 512-byte SFA tile: rows r, r + 32, r + 64 and r + 96 share each 16-byte line](blackwell-4/gmem-sf-tile.svg)

:::{admonition} My question
:class: my-q

**For the NVFP4 scale-factor layout `(((32, 4), REST_M), ((16, 4), REST_K)) : (((16, 4), 512*REST_K), ((0, 1), 512))`, why does the GMEM diagram have row starts at addresses `0, 16, 32, ...`, while groups such as `M0`, `M32`, `M64`, and `M96` are four bytes apart within a row? What do the strides `4`, `16`, `0`, and `1` actually represent?**

Each row of A owns four consecutive bytes, its SF0 to SF3, so the four interleaved rows `M0`, `M32`, `M64` and `M96` sit 4 bytes apart and fill one 16-byte line, and the next line starts with `M1`.

The key is the K-side mode `(16,4):(0,1)`. For NVFP4, one UMMA has `atom_K = 64` with block16 scaling, so **each M row needs four one-byte scale factors for that one UMMA**: `SF0`, `SF1`, `SF2` and `SF3`, for the four consecutive 16-element parts of K. The extent-16 mode has **stride 0** because each SF is reused across its 16 FP4 values, and the extent-4 mode has **stride 1** because moving along it goes `SF0 → SF1 → SF2 → SF3`.

So the first bytes in GMEM are `M0SF0, M0SF1, M0SF2, M0SF3` at offsets `0,1,2,3`. The M-side `(32,4):(16,4)` then gives the interleaving of the 128 rows. The M-side extent-4 coordinate has **stride 4**, so the next four bytes are `M32SF0...M32SF3` at `4..7`, then `M64` at `8..11` and `M96` at `12..15`. The extent-32 coordinate has **stride 16**, so the next lane starts with `M1SF0...M1SF3` at `16..19`, then `M33` at `20..23`, and so on.

The first 16 bytes are therefore `M0[SF0..3], M32[SF0..3], M64[SF0..3], M96[SF0..3]`. Each SF is still one byte. **Stride 4** moves between the four interleaved M groups, and **stride 16** down to the next lane within them.

These modes shouldn't be confused with the kernel's separate `mma_inst_tile_k = 4`. The inner K-side extent `4` means **four SFs per M row within one `K=64` UMMA**. When the kernel uses four such UMMA K steps to cover `bK=256`, those steps are the outer `REST_K` mode, whose stride is **512** because one whole `128 × 4` SFA matrix has `128 × 4 = 512` one-byte scale factors.

In short: **K stride 1 = next SF within one K=64 UMMA; K stride 0 = broadcast that SF over 16 K values; M stride 4 = next 32-row M group; M stride 16 = next lane; REST_K stride 512 = next K=64 UMMA step.**
:::

The whole of SFA is made of these tiles, K first:

![The 512-byte tiles laid out over all of SFA](blackwell-4/gmem-sf-tiling.svg)

:::{admonition} My question
:class: my-q

**How do the `.scale_vec::4X` scale-factor layout and the SF tensor address diagram relate for `bM=128`, `atom_K=64`, and `bK=256`? Why does the complete SFA tile require `16` Tensor Memory columns?**

The two diagrams show different memories: the `4X` diagram is one UMMA's SFA in TMEM, 4 columns, and the address diagram is the 512-byte tiles in GMEM. Four UMMAs per `bK=256` tile, each needing 4 columns, make 16.

The **`.scale_vec::4X` SFA Tensor Memory diagram** shows the **SFA layout for 1 UMMA atom**. With `.scale_vec::4X/block16` and `atom_K=64`, each A row needs `4` one-byte scale factors, since each covers `16` K elements. With `bM=128`, one atom therefore needs `128 × 4 = 512` one-byte scale factors.

The SF tensor address diagram shouldn't be read as a TMEM-column diagram. It shows the **GMEM tiling** of the 512-byte interleaved SFA tile. One `K=64` UMMA needs `128 × 4 = 512` one-byte SFs, so one such GMEM tile is the SFA data for one UMMA K step. With `bK=256`, four K=64 steps are needed, so one CTA needs four consecutive 512-byte tiles, `2048 B = 128 × 16` SFs, which stay contiguous in GMEM and can be loaded together by TMA.

Separately, in **TMEM**, one UMMA's SFA takes four columns: each M row's four SFs fill the four bytes of a 32-bit cell, and the 128 rows are spread as four groups of 32 over four columns. The tile has four K=64 UMMA steps, so the whole SFA allocation needs `4 × 4 = 16` TMEM columns.

So the two appearances of `512` must not be conflated. `512 B` in the address diagram is the **size of one GMEM SFA tile** (`128 × 4` one-byte SFs). It is not the address step between TMEM columns. That a whole physical TMEM column also holds `128 × 32 bits = 512 B` is a separate fact, and it shouldn't be used to read the GMEM `StartAddr` values.
:::

As a CuTe layout, with the block16 broadcast written as a mode of stride 0:

```text
(((32, 4), REST_M), ((16, 4), REST_K)) : (((16, 4), 512 * REST_K), ((0, 1), 512))
```

Reading it from the inside: `16:0` repeats one scale over 16 values of K, `4:1` steps through SF0 to SF3, `4:4` moves to the next group of 32 rows, `32:16` to the next row within the group, `REST_K:512` to the next $K_{\text{atom}}$, and `REST_M:512·REST_K` to the next 128 rows. The same order moves from global to shared to tensor memory with vector loads, coalesced and without bank conflicts, for any $V$ and any $b_K$.

:::{admonition} My question
:class: my-q

How are the strides derived for the block16 broadcasted scale-factor layout `(((32, 4), REST_M), ((16, 4), REST_K)) : (((16, 4), 512 * REST_K), ((0, 1), 512))`?

Each stride counts the bytes between neighbours in the interleaved order, with one byte per scale factor: 0 and 1 within a row's four scales, 4 and 16 between rows, 512 between UMMA tiles, and `512 * REST_K` between 128-row blocks.

On the K side, `((16, 4), REST_K) : ((0, 1), 512)`, the `16` mode is the block16 broadcast. One scale factor applies to 16 consecutive values along K, so those 16 logical positions all refer to the same scale factor and the stride is `0`. The next `4` mode selects `SF0...SF3` **for each M row within one `atom_K = 64` UMMA interval**. The four 8-bit scale factors are consecutive, so it has stride `1`.

Advancing `REST_K` moves to the **next `atom_K=64` scale-factor tile along K**. One tile holds four SFs for each of 128 rows, `128 × 4 = 512` one-byte elements, so `REST_K` has stride `512`. A `bK=256` tile has four `REST_K` positions, one per `K=64` UMMA step.

On the M side, `((32, 4), REST_M) : ((16, 4), 512*REST_K)`, the `(32,4)` factorisation puts the 128 rows in the interleaved order `M0,M32,M64,M96`, then `M1,M33,M65,M97`, and so on. For a fixed position of the `32` mode, each row contributes four consecutive bytes `SF0...SF3`. So moving from `M0` to `M32` skips four SF elements: the extent-4 mode has stride `4`.

After those four interleaved groups, advancing the extent-32 coordinate moves from `M0/M32/M64/M96` to `M1/M33/M65/M97`. The four rows before each gave four SF elements, so this step is `4 × 4 = 16`: the extent-32 mode has stride `16`. This `16` is only an M-side interleaving stride and has nothing to do with the block16 K extent.

Finally, `REST_M` moves to the next block of 128 rows. Each `REST_K` position takes 512 SF elements, and all the `REST_K` positions of one M block come before the next block, so the `REST_M` stride is `512 * REST_K`.

**Compact derivation**

- **K:** `16:0` = broadcast one SF over block16; `4:1` = four SFs per M row for one K=64 UMMA; `REST_K:512` = next `128×4` UMMA-SF tile.
- **M:** `4:4` = next interleaved 32-row M group; `32:16` = next lane position after four 4-byte SF groups; `REST_M:512*REST_K` = next 128-row outer M tile.
:::

On the host, NVIDIA's example reorders an ordinary `(M, K/V, L)` scale tensor into this order before launch:

[`dense_blockscaled_gemm_persistent.py`, lines 2676–2685](https://github.com/NVIDIA/cutlass/blob/3476ddb7bd6ca4161a0169103ceaa20ce0eb891f/examples/python/CuTeDSL/blackwell/dense_blockscaled_gemm_persistent.py#L2676-L2685).

```py
a, b, c, sfa, sfb = prepare_tensors(
    mnkl, ab_dtype, sf_dtype, sf_vec_size, c_dtype, a_major, b_major, c_major
)
# Reorder scale factor tensors to (32, 4, restM, 4, restK, l) format
sfa_reordered = create_and_reorder_scale_factor_tensor(
    l, m, k, sf_vec_size, sf_dtype, sfa
)
sfb_reordered = create_and_reorder_scale_factor_tensor(
    l, n, k, sf_vec_size, sf_dtype, sfb
)
```

[`dense_blockscaled_gemm_persistent.py`, lines 2153–2194](https://github.com/NVIDIA/cutlass/blob/3476ddb7bd6ca4161a0169103ceaa20ce0eb891f/examples/python/CuTeDSL/blackwell/dense_blockscaled_gemm_persistent.py#L2153-L2194). Comments marked `>>` are added here.

```py
def create_and_reorder_scale_factor_tensor(
    l, mn, k, sf_vec_size, sf_dtype, torch_tensor
):
    """
    Create the CUTE-format scale factor tensor on CUDA based on the reference tensor.
    """
    # >> nvf4 with M = 8192 and K = 1024: sf_k = 1024 / 16 = 64 scales per row
    sf_k = ceil_div(k, sf_vec_size)
    atom_m = (32, 4)
    atom_k = 4
    # >> mma_shape = (1, 8192 / 128, 64 / 4, 32, 4, 4) = (1, 64, 16, 32, 4, 4)
    mma_shape = (
        l,  # batch size
        ceil_div(mn, atom_m[0] * atom_m[1]),
        ceil_div(sf_k, atom_k),
        atom_m[0],
        atom_m[1],
        atom_k,
    )

    # Generate a random int8 tensor, then convert to float8_e4m3fn
    # >> Viewed as (32, 4, rest_m, 4, rest_k, l) = (32, 4, 64, 4, 16, 1)
    cute_tensor = torch.ones(mma_shape, dtype=cutlass_torch.dtype(sf_dtype)).permute(
        3, 4, 1, 5, 2, 0
    )

    # Call the helper function to do layout conversion
    cvt_sf_MKL_to_M32x4xrm_K4xrk_L(
        make_ptr(
            sf_dtype,
            torch_tensor.data_ptr(),
            cute.AddressSpace.gmem,
            assumed_align=32,
        ),
        make_ptr(
            sf_dtype,
            cute_tensor.data_ptr(),
            cute.AddressSpace.gmem,
            assumed_align=32,
        ),
        mn,
        sf_k,
        l,
        mma_shape,
    )
```

`mma_shape` is `(l, rest_m, rest_k, 32, 4, 4)`, allocated contiguous, so the last mode, the four scales of one row, has stride 1. `permute(3, 4, 1, 5, 2, 0)` then presents it as `(32, 4, rest_m, 4, rest_k, l)`, the order of the CuTe layout above without the broadcast mode. That mode is added inside the kernel, where the layout is built from A's shape:

:::{admonition} My question
:class: my-q

Explain what the `interleave_sf_tensor` function does, including the meaning of `REST_M` and `REST_K`, the purpose of each `reshape`, `permute`, and `contiguous()` call, and how the final PyTorch tensor corresponds to the CuTe scale-factor layout `(((32, 4), REST_M), ((16, 4), REST_K)) : (((16, 4), 512*REST_K), ((0, 1), 512))`.

`interleave_sf_tensor` is the article's PyTorch helper; this page shows NVIDIA's `create_and_reorder_scale_factor_tensor` instead, which does the same thing mode for mode. Both cut M into 128-row blocks and K into groups of four scales, physically rewrite the bytes in the interleaved order, and then only change the view to match the CuTe layout.

The input `sf` is an ordinary contiguous tensor of shape `(M, SF_K)`. For NVFP4, one `K=64` UMMA needs **four scale factors per M row**, since `64 / sf_vec_size(16) = 4`. So the function factors M into blocks of 128 rows and the scale-factor K dimension into groups of four: `REST_M = M/128` and `REST_K = SF_K/4`. Then `reshape(REST_M, 4, 32, REST_K, 4)` reads an M index as `m = rest_m*128 + m4*32 + m32`, so the four M groups are rows `0–31`, `32–63`, `64–95` and `96–127`; the last extent `4` is `SF0…SF3` of one K=64 group.

The first permutation changes the logical order to `(REST_M, REST_K, 32, 4, 4)`, and `.contiguous()` **physically rewrites the tensor in that order**. This is the interleaving step. Within one `REST_M, REST_K` tile, memory now runs `M0[SF0..3], M32[SF0..3], M64[SF0..3], M96[SF0..3], M1[SF0..3], M33[SF0..3], ...`. Each SF is one byte, so the contiguous strides are `(512*REST_K, 512, 16, 4, 1)`: the next SF is `+1`, the next interleaved 32-row group `+4`, the next lane `+16`, and the next `REST_K` group `+512`. One `REST_K` group therefore takes `128 × 4 = 512` bytes.

The second `permute(2, 3, 0, 4, 1)` changes only the **view**, not the memory order, giving shape `(32, 4, REST_M, 4, REST_K)` with strides `(16, 4, 512*REST_K, 1, 512)`. Grouping those modes gives `((32,4),REST_M)` for M and `(4,REST_K)` for the scale-factor K dimension.

CuTe also writes the block-16 broadcast explicitly. PyTorch doesn't group modes or add that broadcast here, so the missing extent `16` with stride `0` is added inside the kernel. With it, the PyTorch view becomes the full CuTe layout: `(((32,4),REST_M), ((16,4),REST_K)) : (((16,4),512*REST_K), ((0,1),512))`.

So **the first `reshape` exposes the 128-row and four-SF structure; `permute(...).contiguous()` does the actual GMEM interleaving; and the last `permute` only presents that storage in the axis order of the CuTe layout.** The extent-4 K mode is the four SFs per row for one K=64 UMMA, and `REST_K` steps between successive 512-byte tiles.
:::

[`dense_blockscaled_gemm_persistent.py`, lines 467–477](https://github.com/NVIDIA/cutlass/blob/3476ddb7bd6ca4161a0169103ceaa20ce0eb891f/examples/python/CuTeDSL/blackwell/dense_blockscaled_gemm_persistent.py#L467-L477).

```py
# Setup sfa/sfb tensor by filling A/B tensor to scale factor atom layout
# ((Atom_M, Rest_M),(Atom_K, Rest_K),RestL)
sfa_layout = blockscaled_utils.tile_atom_to_shape_SF(
    a_tensor.shape, self.sf_vec_size
)
sfa_tensor = cute.make_tensor(sfa_ptr, sfa_layout)

# ((Atom_N, Rest_N),(Atom_K, Rest_K),RestL)
sfb_layout = blockscaled_utils.tile_atom_to_shape_SF(
    b_tensor.shape, self.sf_vec_size
)
```

A kernel that produces these scales could write them in this order directly, and skip the reordering pass.

:::{admonition} My question
:class: my-q

What data exists in GMEM when `dense_blockscaled_gemm_persistent.py` launches the GEMM, and how are the scale factors stored?

A, B, the reordered SFA and SFB, and the output C. The scale factors are already in the interleaved order, written by `create_and_reorder_scale_factor_tensor(...)` before launch.

A and B are stored in their chosen type and layout; for FP4, two 4-bit values are packed into one byte.

Before launch, the logical scale-factor tensors go through `create_and_reorder_scale_factor_tensor(...)`, which **physically rearranges** their values into the blocked, interleaved form the kernel expects. The resulting `sfa_reordered` and `sfb_reordered` are the GMEM allocations actually given to the GEMM.

This GMEM interleaving shouldn't be confused with the TMEM layout. **GMEM is still a linear, byte-addressed memory with no idea of TMEM lanes or columns.** The bytes are just stored in an order chosen for the later GMEM→SMEM→TMEM path.

Later CuTe operations such as `make_tensor`, `local_tile`, `partition_A` and `filter_zeros` change the **coordinate view** of this storage; they don't do the interleaving.
:::

:::{admonition} My question
:class: my-q

How are SFA/SFB prepared, exposed as GMEM pointers, and passed to the kernel?

They are reordered on the host into new tensors, wrapped as typed CuTe pointers to those allocations, and passed to the compiled GEMM, where `make_tensor` lays the kernel's layouts over them.

`sfa` and `sfb` are PyTorch tensors of the logical scale factors, with shapes about `(M, ceil(K / sf_vec_size), L)` and `(N, ceil(K / sf_vec_size), L)`. `sfa_reordered = create_and_reorder_scale_factor_tensor(...)` and `sfb_reordered = ...` create new tensors whose values are **physically rearranged into the blocked, interleaved format the kernel expects in GMEM**.

The host then calls `construct_cute_pointers(a, b, sfa_reordered, sfb_reordered, c, ...)`. For SFA, `sfa_reordered.data_ptr()` gives the device address of the reordered allocation, and `make_ptr(sf_dtype, ..., cute.AddressSpace.gmem, assumed_align=32)` wraps it as the typed CuTe pointer `sfa_ptr`. The same makes `a_ptr`, `b_ptr`, `sfb_ptr` and `c_ptr`.

These pointers go to `compiled_gemm(...)`. Inside `__call__`, `cute.make_tensor(ptr, layout)` places tensor coordinates over each existing allocation. **The physical reordering happens before launch; `make_ptr(...)` and `cute.make_tensor(...)` only expose that storage through typed pointers and coordinate views.**
:::

### 5.2 Building the tiled MMA

[`dense_blockscaled_gemm_persistent.py`, lines 250–258](https://github.com/NVIDIA/cutlass/blob/3476ddb7bd6ca4161a0169103ceaa20ce0eb891f/examples/python/CuTeDSL/blackwell/dense_blockscaled_gemm_persistent.py#L250-L258).

```py
tiled_mma = sm100_utils.make_blockscaled_trivial_tiled_mma(
    self.a_dtype,
    self.a_major_mode,
    self.b_major_mode,
    self.sf_dtype,
    self.sf_vec_size,
    self.cta_group,
    self.mma_inst_shape_mn,
)
```

:::{admonition} In other words
:class: my-word

`tiled_mma` is **not an A tensor view, a source-memory view, or merely an `M×N×K` layout**. It is a CuTe `TiledMma`: an object that says **which Blackwell MMA operation will run and how it maps the participating threads and values onto the MMA's coordinates**.

CuTe separates three things. An **MMA operation** names a hardware instruction family and its properties. An **MMA atom** wraps that operation with the smallest thread/value pattern that must take part together to run it. A **`TiledMma`** then repeats or permutes atoms across M, N and K; `make_tiled_mma` builds that tiled mapping.

The word **`trivial`** matters. `make_tiled_mma` normally takes an `atom_layout_mnk` saying how atoms are repeated across M, N and K, by default `(1, 1, 1)`. So this helper builds **one natural block-scaled UMMA atom as a `TiledMma`**, not a larger arrangement of several atoms.
:::

`make_blockscaled_trivial_tiled_mma` picks one of three MMA operations from the input type and $V$. It lives in the CuTe DSL library, [`blackwell_helpers.py`, lines 968–998](https://github.com/NVIDIA/cutlass/blob/3476ddb7bd6ca4161a0169103ceaa20ce0eb891f/python/CuTeDSL/cutlass/utils/blackwell_helpers.py#L968-L998), which is under NVIDIA's own licence rather than BSD, so this page describes it instead of copying it:

| Inputs | Operation | Instruction shape | Arguments besides the shape |
|---|---|---|---|
| `Float8E4M3FN` or `Float8E5M2` | `MmaMXF8Op` | `(*mma_tiler_mn, 32)` | `ab_dtype`, `cta_group`, `a_source`, `a_leading_mode`, `b_leading_mode` |
| `Float4E2M1FN`, $V = 32$ | `MmaMXF4Op` | `(*mma_tiler_mn, 64)` | `cta_group`, `a_source` |
| `Float4E2M1FN`, $V = 16$ | `MmaMXF4NVF4Op` | `(*mma_tiler_mn, 64)` | `sf_dtype`, `cta_group`, `a_source` |

Any other $V$ or input type raises an error. The chosen operation is wrapped with `cute.make_mma_atom` and returned as `cute.make_tiled_mma` of that atom.

:::{admonition} In other words
:class: my-word

The helper chooses between three closely related operation classes, mainly by operand type and scale-factor vector size. Each is one block-scaled `tcgen05.mma` configuration, so the constructor's arguments show what that instruction family fixes and what it leaves open.

For **MXF8**, with `ab_dtype` `Float8E4M3FN` or `Float8E5M2`, the helper builds `MmaMXF8Op`. Its instruction shape is `(*mma_tiler_mn, 32)`, so for `mma_tiler_mn=(128,256)` one UMMA is `128×256×32`, `atom_K=32`. With `block32` scaling, that K=32 interval uses one scale factor per row and column, `.scale_vec::1X`. It also takes `cta_group`, for 1-CTA or 2-CTA UMMA, `a_source`, for where A comes from, and both `a_leading_mode` and `b_leading_mode`, because this family lets the operands' major modes be chosen.

For **MXF4**, `ab_dtype` is `Float4E2M1FN` and `sf_vec_size==32`, giving `MmaMXF4Op((*mma_tiler_mn,64), cta_group, a_source)`. One instruction has `atom_K=64`; with one scale factor per 32 K elements it reads `64/32=2`, `.scale_vec::2X/block32`. The constructor is shorter because the operand type is implied by MXF4, the scale-factor type is fixed for this family, and the operands must be K-major, so no leading-mode arguments are needed.

For **MXF4NVF4**, the operand is still `Float4E2M1FN` but `sf_vec_size==16`, giving `MmaMXF4NVF4Op`. The shape is again `(*mma_tiler_mn,64)`, `atom_K=64`, but each scale factor now covers 16 K elements, so one UMMA needs `64/16=4`, `SF0` to `SF3`, `.scale_vec::4X/block16`. Here `sf_dtype` must be given, because this family allows E8M0 or E4M3 scale factors; `cta_group` and `a_source` stay configurable, and the operands stay K-major.

The branch chooses the exact hardware MMA and its parameters; `cute.make_mma_atom(...)` and `cute.make_tiled_mma(...)` then wrap it as the atom and `TiledMma` the rest of the kernel uses.
:::

[`dense_blockscaled_gemm_persistent.py`, lines 271–277](https://github.com/NVIDIA/cutlass/blob/3476ddb7bd6ca4161a0169103ceaa20ce0eb891f/examples/python/CuTeDSL/blackwell/dense_blockscaled_gemm_persistent.py#L271-L277). Comments marked `>>` are added here.

```py
# >> nvf4: K_atom = 64.  mxf8: K_atom = 32.
mma_inst_shape_k = cute.size(tiled_mma.shape_mnk, mode=[2])
mma_inst_tile_k = 4
# >> nvf4: mma_tiler = (128, 256, 64 × 4) = (128, 256, 256)
self.mma_tiler = (
    self.mma_inst_shape_mn[0],
    self.mma_inst_shape_mn[1],
    mma_inst_shape_k * mma_inst_tile_k,
)
```

The CTA tile is four atoms deep, $b_K = 4K_{\text{atom}}$. Loading four atoms' worth at once fits both the scale-factor tile in tensor memory and the 512-byte tiles in global memory.

:::{admonition} In other words
:class: my-word

This takes the instruction's K extent from `tiled_mma.shape_mnk` and widens it into the main loop's K tile. `mode=[2]` selects K, so for NVF4 `mma_inst_shape_k = 64`. `mma_inst_tile_k = 4` groups four K=64 UMMA steps, giving `bK = 64 × 4 = 256`, so for a `128×256` M/N instruction shape `self.mma_tiler` is `(128, 256, 256)`. For NVF4 that is also `256 = 16 × 4 × 4`: 16 K values per scale factor, 4 scale factors per UMMA, and 4 UMMA K steps per tile.
:::

### 5.3 TMA loads of the operands and the scale factors

The TMA atom for A is made from the tiled MMA and the cluster shape:

[`dense_blockscaled_gemm_persistent.py`, lines 501–513](https://github.com/NVIDIA/cutlass/blob/3476ddb7bd6ca4161a0169103ceaa20ce0eb891f/examples/python/CuTeDSL/blackwell/dense_blockscaled_gemm_persistent.py#L501-L513).

```py
# Setup TMA load for A
a_op = sm100_utils.cluster_shape_to_tma_atom_A(
    self.cluster_shape_mn, tiled_mma.thr_id
)
a_smem_layout = cute.slice_(self.a_smem_layout_staged, (None, None, None, 0))
tma_atom_a, tma_tensor_a = cute.nvgpu.make_tiled_tma_atom_A(
    a_op,
    a_tensor,
    a_smem_layout,
    self.mma_tiler,
    tiled_mma,
    self.cluster_layout_vmnk.shape,
)
```

:::{admonition} In other words
:class: my-word

This uses `tiled_mma` to define the **TMA load for A**. That is a different thing from building the MMA: `tiled_mma` describes the UMMA and how its threads and CTAs read A, while the TMA objects describe how the A tile moves from GMEM into the SMEM layout the MMA needs.

`cluster_shape_to_tma_atom_A(...)` picks the A-side TMA operation from `self.cluster_shape_mn` and `tiled_mma.thr_id`. The cluster shape says how CTAs are arranged over M and N; `thr_id` is the tiled MMA's participant layout, which for a 2-CTA UMMA tells the CTAs' roles in the MMA apart. It isn't the hardware `%cluster_ctarank`; it gives CuTe the structure within the MMA group, to combine with the cluster's shape. This matters for **TMA multicast**: CTAs that differ in N read the same `(M,K)` A tile, so the helper can choose a TMA that loads A once and multicasts it to them.

`cute.slice_(self.a_smem_layout_staged, (None, None, None, 0))` takes the SMEM layout of one pipeline stage by fixing the stage coordinate to `0`. It allocates and moves nothing; it only drops the stage mode so the TMA sees one A buffer.

`make_tiled_tma_atom_A(...)` then combines the GMEM tensor `a_tensor`, the one-stage `a_smem_layout`, the kernel tile `self.mma_tiler`, the instruction-level `tiled_mma`, and the cluster shape. `mma_tiler` and `tiled_mma` stay different things: for NVF4, `mma_tiler = (128,256,256)` is the whole main-loop tile, and `tiled_mma` the `128×256×64` UMMA repeated across that K. So the TMA knows both **how much of A to load** and **how the MMA will read it**.

The two results are different too. `tma_atom_a` is the **tiled TMA copy description** for the GMEM→SMEM transfer, with its cluster and multicast behaviour. `tma_tensor_a` is the **TMA-coordinate view of A in GMEM**. It isn't another copy of A; it is the coordinates through which `tma_atom_a` addresses and tiles the original tensor.
:::

SFA gets its atom in the same way. Each load moves one contiguous chunk of SFA, 128 rows by one CTA tile of K:

[`dense_blockscaled_gemm_persistent.py`, lines 529–544](https://github.com/NVIDIA/cutlass/blob/3476ddb7bd6ca4161a0169103ceaa20ce0eb891f/examples/python/CuTeDSL/blackwell/dense_blockscaled_gemm_persistent.py#L529-L544).

```py
# Setup TMA load for SFA
sfa_op = sm100_utils.cluster_shape_to_tma_atom_A(
    self.cluster_shape_mn, tiled_mma.thr_id
)
sfa_smem_layout = cute.slice_(
    self.sfa_smem_layout_staged, (None, None, None, 0)
)
tma_atom_sfa, tma_tensor_sfa = cute.nvgpu.make_tiled_tma_atom_A(
    sfa_op,
    sfa_tensor,
    sfa_smem_layout,
    self.mma_tiler,
    tiled_mma,
    self.cluster_layout_vmnk.shape,
    internal_type=cutlass.Int16,
)
```

The host passes the atoms and tensors to the kernel, where `tma_tensor_sfa` arrives as `mSFA_mkl`. From there SFA is tiled and partitioned like A:

[`dense_blockscaled_gemm_persistent.py`, lines 859–862](https://github.com/NVIDIA/cutlass/blob/3476ddb7bd6ca4161a0169103ceaa20ce0eb891f/examples/python/CuTeDSL/blackwell/dense_blockscaled_gemm_persistent.py#L859-L862).

```py
# (bM, bK, RestM, RestK, RestL)
gSFA_mkl = cute.local_tile(
    mSFA_mkl, cute.slice_(self.mma_tiler, (None, 0, None)), (None, None, None)
)
```

[`dense_blockscaled_gemm_persistent.py`, lines 884–885](https://github.com/NVIDIA/cutlass/blob/3476ddb7bd6ca4161a0169103ceaa20ce0eb891f/examples/python/CuTeDSL/blackwell/dense_blockscaled_gemm_persistent.py#L884-L885).

```py
# (MMA, MMA_M, MMA_K, RestM, RestK, RestL)
tCgSFA = thr_mma.partition_A(gSFA_mkl)
```

:::{admonition} In other words
:class: my-word

On the host, `tma_tensor_sfa` is built and passed in, and the kernel receives it as `mSFA_mkl`: a CuTe view of all of SFA already in GMEM, carrying its pointer and layout. Building or reshaping it allocates and moves nothing.

`gSFA_mkl = cute.local_tile(mSFA_mkl, cute.slice_(self.mma_tiler, (None, 0, None)), (None, None, None))` cuts that tensor into CTA-sized tiles. Its shape is `(bM, bK, RestM, RestK, RestL)`: `(bM,bK)` is one CTA's tile, and `(RestM,RestK,RestL)` says which tile of the whole problem. It is still a view of the same data.

The `(bM,bK)` part is a **logical `(M,K)` view**, not a dense `bM×bK` array of distinct scale factors. For NVFP4 with `bM=128`, `bK=256`, `atom_K=64` and block16, one K=64 UMMA step's SFA is `128×4` scale factors. There are four K=64 steps in `bK=256`, so the CTA tile holds four successive `128×4` tiles, `128×16` distinct one-byte scale factors. The K layout `(16,4):(0,1)` aliases each stored SF over the 16 logical K positions it scales, so those `128×16` values can be viewed as a `128×256` `(M,K)` tensor.

`tCgSFA = thr_mma.partition_A(gSFA_mkl)` takes the `(bM,bK)` view and writes its inner coordinates the way the tiled MMA splits A. The outer `(RestM,RestK,RestL)` stay, and the inner tile becomes `(MMA, MMA_M, MMA_SFK)`. `thr_mma` holds no SFA data; it supplies the tiled MMA's coordinate mapping. `partition_A` works on SFA because SFA was first given the same logical `(M,K)` coordinates as A.

For `bM=128` and `bK=256` with a UMMA K of `64`, there is one MMA position across M and four along K, the four `128×4` tiles above. `partition_A` only re-indexes the tensor; nothing moves.

Before `tma_partition`, `cute.group_modes(..., 0, 3)` bundles the inner modes `(MMA, MMA_M, MMA_SFK)` into **one hierarchical leading mode**: `(MMA, MMA_M, MMA_SFK, RestM, RestK, RestL) → ((MMA, MMA_M, MMA_SFK), RestM, RestK, RestL)`. `tma_partition` expects the copy domain as one leading tile mode followed by the outer modes. `group_modes` moves and reorders nothing; it only changes the view's hierarchy.
:::

[`dense_blockscaled_gemm_persistent.py`, lines 921–933](https://github.com/NVIDIA/cutlass/blob/3476ddb7bd6ca4161a0169103ceaa20ce0eb891f/examples/python/CuTeDSL/blackwell/dense_blockscaled_gemm_persistent.py#L921-L933).

```py
#  TMA load scaled factor A partition_S/D
sfa_cta_layout = a_cta_layout
# ((atom_v, rest_v), STAGE)
# ((atom_v, rest_v), RestM, RestK, RestL)
tAsSFA, tAgSFA = cute.nvgpu.cpasync.tma_partition(
    tma_atom_sfa,
    block_in_cluster_coord_vmnk[2],
    sfa_cta_layout,
    cute.group_modes(sSFA, 0, 3),
    cute.group_modes(tCgSFA, 0, 3),
)
tAsSFA = cute.filter_zeros(tAsSFA)
tAgSFA = cute.filter_zeros(tAgSFA)
```

:::{admonition} In other words
:class: my-word

`tma_partition(...)` re-cuts the grouped copy domain to match the TMA copy. `tma_atom_sfa` supplies the TMA operation built earlier from the SFA tensor, its SMEM layout, the MMA tiler and the cluster shape.

`sfa_cta_layout` says how CTAs take part in the A/SFA TMA within the cluster, and `block_in_cluster_coord_vmnk[2]` gives this CTA's coordinate for it, its **N coordinate**. An earlier reading took it as the K coordinate. That was a mistake: in the `vmnk` order, index `2` is N. N is used because A and SFA don't depend on the output's N tile and can be multicast to CTAs that differ in N; **successive K tiles stay separate in `RestK`**.

The inner domain goes **`(MMA, MMA_M, MMA_K)` → one grouped copy domain → `(atom_v, rest_v)`**. `atom_v` and `rest_v` aren't renamed MMA modes; they split the same data again by the TMA copy's geometry. `atom_v` is what one TMA atom covers, and `rest_v` the repeats needed for the rest.

The GMEM source `tAgSFA` has shape `((atom_v, rest_v), RestM, RestK, RestL)`, and the SMEM destination `tAsSFA` `((atom_v, rest_v), STAGE)`. `tma_partition` only builds these views; nothing moves until the later `cute.copy`.

`filter_zeros` on both removes the stride-0 **aliases** that SFA needed while it lived in A's `(M,K)` coordinates. In the block16 K layout `(16,4):(0,1)`, the extent-16 mode has stride `0`, so 16 logical K positions point at the same SF. Those aliases let `partition_A` treat SFA with A's decomposition, but the copy doesn't need them, so `filter_zeros` drops them and TMA copies each SF once. It doesn't remove scale factors whose value is zero. Afterwards source and destination still match, only the stride-0 repeats are gone, and still no SFA has moved.
:::

`local_tile` keeps every tile and only rearranges the modes, so `RestM`, `RestK` and `RestL` survive until the scheduler has chosen this CTA's work tile. `filter_zeros` drops the broadcast modes, so each scale factor is copied once. In the load loop, the tile is fixed and one K step is copied per stage:

[`dense_blockscaled_gemm_persistent.py`, lines 1026–1029](https://github.com/NVIDIA/cutlass/blob/3476ddb7bd6ca4161a0169103ceaa20ce0eb891f/examples/python/CuTeDSL/blackwell/dense_blockscaled_gemm_persistent.py#L1026-L1029).

```py
# ((atom_v, rest_v), RestK)
tAgSFA_slice = tAgSFA[
    (None, mma_tile_coord_mnl[0], None, mma_tile_coord_mnl[2])
]
```

[`dense_blockscaled_gemm_persistent.py`, lines 1068–1074](https://github.com/NVIDIA/cutlass/blob/3476ddb7bd6ca4161a0169103ceaa20ce0eb891f/examples/python/CuTeDSL/blackwell/dense_blockscaled_gemm_persistent.py#L1068-L1074).

```py
cute.copy(
    tma_atom_sfa,
    tAgSFA_slice[(None, ab_producer_state.count)],
    tAsSFA[(None, ab_producer_state.index)],
    tma_bar_ptr=ab_pipeline.producer_get_barrier(ab_producer_state),
    mcast_mask=sfa_full_mcast_mask,
)
```

:::{admonition} In other words
:class: my-word

Once the persistent scheduler gives the CTA a work tile, `tAgSFA_slice = tAgSFA[(None, mma_tile_coord_mnl[0], None, mma_tile_coord_mnl[2])]` narrows the TMA-ready SFA view to it. Before, `tAgSFA` is `((atom_v, rest_v), RestM, RestK, RestL)`, every M tile, K tile and batch. The first `None` keeps the transfer modes, `mma_tile_coord_mnl[0]` picks the M tile, the second `None` leaves `RestK` whole on purpose, and `mma_tile_coord_mnl[2]` picks the batch. The result, `((atom_v, rest_v), RestK)`, is this work tile's SFA with all its K chunks, which the main loop takes one at a time. Slicing moves nothing.

The `cute.copy(tma_atom_sfa, tAgSFA_slice[(None, ab_producer_state.count)], tAsSFA[(None, ab_producer_state.index)], ...)` is the actual GMEM→SMEM transfer. `ab_producer_state.count` picks the **current K tile** of this work tile, and `ab_producer_state.index` the **SMEM stage** it goes into. `count` moves through the K tiles; `index` moves through the finite set of stages and wraps when they are reused.

`ab_producer_state` carries both pieces of bookkeeping a multistage producer needs: **which K tile is being loaded** and **which stage gets it**. The earlier C++ kept them apart, as a K-loop counter and a circular write stage like `smem_pipe_write`; here one `PipelineState` holds both. After `reset_count()` at the start of a work tile, each `advance()` increments `count` and moves `index` round the ring. The state also keeps the phase that tells successive uses of the same stage apart after wraparound.

`tma_atom_sfa` is the **TMA copy atom for SFA**: it describes the copy `cute.copy` runs. Its geometry was fixed when it was built from the SFA tensor, its SMEM layout, the MMA tiler and the cluster shape, so its dimensions needn't be memorised.

Its compute-side counterpart is `tiled_mma`, from `make_blockscaled_trivial_tiled_mma(...)`, which describes the block-scaled `tcgen05.mma`. For NVFP4, `atom_K = 64`, and with block16 that K=64 needs four scale factors per A row and per B column.
:::

SFA and SFB are needed at the same moment as A and B, so all four share one pipeline and one barrier per stage.

:::{admonition} My question
:class: my-q

If a CTA uses a 3-stage SMEM pipeline, but the number of `bK` mainloop iterations for one `bM × bN` output tile is only around 3–4, how useful is the pipeline? Can a persistent CTA compensate by moving on to another `bM × bN` work tile and overlapping the next tile’s loads with the previous tile’s final MMA work, or are the pipeline stages normally used only to overlap `bK` iterations within the current output tile?

Within one tile, 3 stages help little when there are only 3 to 4 K steps. But this kernel does overlap across tiles: its TMA warp runs its own persistent loop and starts the next tile's loads as soon as stages are free.

The mainloop pipeline overlaps `bK` iterations of the **same** `bM × bN` tile. Three stages pay off most when `K/bK` is well above 3, so that most of the time is a steady state, one stage being read while later ones fill. With only 3 to 4 iterations, much of a tile is filling and draining the pipeline, so three stages gain little within it.

In `dense_blockscaled_gemm_persistent.py`, though, the overlap across tiles comes for free. The TMA warp loops over work tiles by itself, : when it has issued the last K tile of one tile, it takes the next tile from the scheduler and keeps filling stages as the MMA warp frees them. So the next tile's loads overlap the current tile's last MMAs, and the fill of one tile hides under the drain of the one before. What can still wait is the MMA of the next tile: with a $128 \times 256$ tile there is one accumulator stage in tensor memory, so the MMA warp must wait for the epilogue to release it before starting the next tile, while the loads run ahead as far as the stages allow.
:::

### 5.4 Scale factors in shared memory

[`dense_blockscaled_gemm_persistent.py`, lines 349–360](https://github.com/NVIDIA/cutlass/blob/3476ddb7bd6ca4161a0169103ceaa20ce0eb891f/examples/python/CuTeDSL/blackwell/dense_blockscaled_gemm_persistent.py#L349-L360).

```py
self.sfa_smem_layout_staged = blockscaled_utils.make_smem_layout_sfa(
    tiled_mma,
    self.mma_tiler,
    self.sf_vec_size,
    self.num_ab_stage,
)
self.sfb_smem_layout_staged = blockscaled_utils.make_smem_layout_sfb(
    tiled_mma,
    self.mma_tiler,
    self.sf_vec_size,
    self.num_ab_stage,
)
```

These helpers from `cutlass.utils.blockscaled_layout` give the shared-memory layouts. The layouts below are the values printed for the $128 \times 256$ tile.

**mxf8, block32, 1X:**

```text
# sfa_smem_layout_staged:
# (((sf_tile_M, rest_atom_M), (sf_vec_K, rest_atom_K)), MMA_M, MMA_K, STAGE)
((((32,4),1),(32,1)),1,4,4):((((16,4),0),(0,0)),0,1,512)

# sfb_smem_layout_staged:
# (((sf_tile_N, rest_atom_N), (sf_vec_K, rest_atom_K)), MMA_N, MMA_K, STAGE)
((((32,4),2),(32,1)),1,4,4):((((16,4),512),(0,0)),0,1,1024)
```

:::{admonition} In other words
:class: my-word

The M layout `(32,4):(16,4)` puts the 128 scale-factor rows in four interleaved groups of 32. Stride `4` moves to the same row of the **next 32-row group**, so `M0 → M32 → M64 → M96` is byte `0 → 4 → 8 → 12`. Stride `16` moves to the **next row position**, so `M0 → M1` is `0 → 16`, and `M32 → M33` is `4 → 20`. The order is interleaved, not `M0, M1, M2, ...`.

The K layout `(32,1):(0,0)` is the aliasing within one MXF8 atom. One MXF8 scale factor applies to 32 consecutive A values along K, so the 32 logical K positions all refer to the **same stored byte**: the extent-32 mode has stride `0`, and `K0` through `K31` don't move the address. They are 32 aliases of one stored scale factor, not 32 stored ones.

The trailing `1` in `(32,1):(0,0)` says there is only one distinct scale factor in this atom's K extent. The separate `MMA_K = 4:1` repeats across four K=32 atoms, and its stride `1` moves one byte to the next scale factor. So within an atom the 32 K values alias one SF through stride `0`, and the next atom selects the next SF through stride `1`.
:::

SFA has the same shape as one tile in tensor memory. SFB has one more mode, `rest_atom_N = 2:512`, because 256 columns of B need two 128-wide tiles. `MMA_K = 4:1` puts the scales of the four UMMAs in neighbouring bytes. A stage of SFA is 512 bytes. The tiles are contiguous and need no swizzle, because `tcgen05.cp` reads them and no thread does.

**nvf4, block16, 4X:**

```text
# sfa_smem_layout_staged:
# (((sf_tile_M, rest_atom_M), (sf_vec_K, rest_atom_K)), MMA_M, MMA_K, STAGE)
((((32,4),1),(16,4)),1,4,3):((((16,4),0),(0,1)),0,512,2048)

# sfb_smem_layout_staged:
# (((sf_tile_N, rest_atom_N), (sf_vec_K, rest_atom_K)), MMA_N, MMA_K, STAGE)
((((32,4),2),(16,4)),1,4,3):((((16,4),2048),(0,1)),0,512,4096)
```

:::{admonition} In other words
:class: my-word

The M-side tile `sf_tile_M = (32,4):(16,4)` is read as for MXF8. In this configuration `rest_atom_M = 1` and `MMA_M = 1`, so this 128-row SF tile also spans the whole CTA M tile.

The K side within one atom is `(sf_vec_K, rest_atom_K) = (16,4):(0,1)`. `sf_vec_K = 16` is the block-scaling extent: one SF covers 16 consecutive K values, so this mode has stride `0`, those 16 positions aliasing one stored SF. `rest_atom_K = 4` counts the four scale-factor blocks across the atom's `atom_K = 64`, stride `1` going `SF0 → SF1 → SF2 → SF3`. So `K0–15 → SF0`, `K16–31 → SF1`, `K32–47 → SF2`, and `K48–63 → SF3`.

Together, the four SFs of one row for one K=64 MMA are four adjacent bytes. `M0` takes offsets `0–3`; the M-group stride `4` puts `M32`, `M64` and `M96` at `4–7`, `8–11` and `12–15`; and the row stride `16` puts `M1` at `16–19`.

The separate `MMA_K = 4:512` works **one level above `atom_K`**. `rest_atom_K = 4` was the four block16 SFs *inside one K=64 atom*; `MMA_K = 4` is four whole K=64 atoms across the main-loop K tile. For NVF4, the GMEM layout and the matching SMEM layout keep the `128 × 4 = 512` SF bytes of one MMA together as one interleaved 512-byte tile, so `MMA_K` moves 512 bytes to the next atom's tile.

That differs from MXF8. There, one K=32 atom needs only one SF per row, so the four bytes of the 32-bit word can hold SFs of four successive `MMA_K` atoms, and `MMA_K` can have stride `1`. For NVF4 those four bytes are already the four block16 SFs of the **same** K=64 atom, so in this GMEM/SMEM organisation the next MMA starts in the next 512-byte tile instead of the next byte.

Finally, `STAGE = 3:2048` is outside the MMA geometry. Four `MMA_K` positions per tile at 512 bytes each make one SFA stage `4 × 512 = 2048` bytes. The extent `3` is three SMEM stages, 2048 apart.

**Terminology:** `sf_tile_M` for `(32,4)`, `sf_vec_K` for the block16 extent, `rest_atom_K` for the four SF blocks inside one `atom_K=64`, and `MMA_K` for repeating whole MMA atoms along the main-loop K tile.
:::

Now `sf_vec_K = 16`, and each UMMA uses a whole 512-byte tile of SFA and of SFB, so `MMA_K` has stride 512. The two SFB halves are 2048 bytes apart in shared memory but next to each other in tensor memory, so the copy into tensor memory reorders them. Altogether there are four times as many scale bytes as for 1X.

**block32, 2X:**

```text
# sfa_smem_layout_staged:
# (((sf_tile_M, rest_atom_M), (sf_vec_K, rest_atom_K)), MMA_M, MMA_K, STAGE)
((((32,4),1),(32,2)),1,(2,2),4):((((16,4),0),(0,1)),0,(2,512),1024)

# sfb_smem_layout_staged:
# (((sf_tile_N, rest_atom_N), (sf_vec_K, rest_atom_K)), MMA_N, MMA_K, STAGE)
((((32,4),2),(32,2)),1,(2,2),4):((((16,4),1024),(0,1)),0,(2,512),2048)
```

The article leaves this case for the reader to work through.

:::{admonition} Going further
:class: my-more

My notes stop at the block32, 2X layouts above with a "tbc", to be continued. The article leaves the case to the reader too.
:::

### 5.5 Copying the scale factors into tensor memory

`tcgen05.cp` copies from shared to tensor memory, asynchronously, in a few fixed shapes. The warp that issues the MMAs also issues these copies, because `tcgen05.cp` and `tcgen05.mma` from one warp run in order on the same internal pipeline.

[`dense_blockscaled_gemm_persistent.py`, lines 1114–1145](https://github.com/NVIDIA/cutlass/blob/3476ddb7bd6ca4161a0169103ceaa20ce0eb891f/examples/python/CuTeDSL/blackwell/dense_blockscaled_gemm_persistent.py#L1114-L1145).

```py
acc_tmem_ptr = tmem.retrieve_ptr(self.acc_dtype)
# Make accumulator tmem tensor
# (MMA, MMA_M, MMA_N, STAGE)
tCtAcc_base = cute.make_tensor(acc_tmem_ptr, tCtAcc_fake.layout)

# Make SFA tmem tensor
sfa_tmem_ptr = cute.recast_ptr(
    acc_tmem_ptr + self.num_accumulator_tmem_cols,
    dtype=self.sf_dtype,
)
# (MMA, MMA_M, MMA_K)
tCtSFA_layout = blockscaled_utils.make_tmem_layout_sfa(
    tiled_mma,
    self.mma_tiler,
    self.sf_vec_size,
    cute.slice_(sfa_smem_layout_staged, (None, None, None, 0)),
)
tCtSFA = cute.make_tensor(sfa_tmem_ptr, tCtSFA_layout)

# Make SFB tmem tensor
sfb_tmem_ptr = cute.recast_ptr(
    acc_tmem_ptr + self.num_accumulator_tmem_cols + self.num_sfa_tmem_cols,
    dtype=self.sf_dtype,
)
# (MMA, MMA_N, MMA_K)
tCtSFB_layout = blockscaled_utils.make_tmem_layout_sfb(
    tiled_mma,
    self.mma_tiler,
    self.sf_vec_size,
    cute.slice_(sfb_smem_layout_staged, (None, None, None, 0)),
)
tCtSFB = cute.make_tensor(sfb_tmem_ptr, tCtSFB_layout)
```

The scale factors go in the columns after the accumulator. At this commit the offsets come from column counts that the kernel works out itself:

[`dense_blockscaled_gemm_persistent.py`, lines 371–379](https://github.com/NVIDIA/cutlass/blob/3476ddb7bd6ca4161a0169103ceaa20ce0eb891f/examples/python/CuTeDSL/blackwell/dense_blockscaled_gemm_persistent.py#L371-L379). Comments marked `>>` are added here.

```py
# Compute number of TMEM columns for SFA/SFB/Accumulator
sf_atom_mn = 32
# >> 128 × 256 tile: (128 / 32) × 4 = 16 SFA columns
self.num_sfa_tmem_cols = (
    self.cta_tile_shape_mnk[0] // sf_atom_mn
) * mma_inst_tile_k
# >> (256 / 32) × 4 = 32 SFB columns, so 48 columns of scale factors
self.num_sfb_tmem_cols = (
    self.cta_tile_shape_mnk_sfb[1] // sf_atom_mn
) * mma_inst_tile_k
self.num_sf_tmem_cols = self.num_sfa_tmem_cols + self.num_sfb_tmem_cols
```

That is $(b_M/32) \times 4$ columns of SFA and $(b_N/32) \times 4$ of SFB, rounded up to a multiple of 128 for SFB, whatever the format. The article finds the offset with `find_tmem_tensor_col_offset` instead, which reports 256 columns of accumulator, 4 of SFA and 8 of SFB for the mxf8 tile.

**mxf8 tensor-memory layouts:**

```text
# tCtSFA:
# (((atom_M, multicast_M), (sf_vec_K, rest_atom_K)), MMA_M, MMA_K)
((((32,4),4),(32,1)),1,4):((((262144,4),8388608),(0,0)),0,1)
# tCtSFB:
# (((atom_N, multicast_N), (sf_vec_K, rest_atom_K)), MMA_N, MMA_K)
((((32,8),4),(32,1)),1,4):((((262144,4),8388608),(0,0)),0,1)
```

A tensor-memory address puts the lane in its upper 16 bits, so the next lane is $2^{16} = 65536$ away. CUTLASS adds two low bits to pick a byte within the 4-byte cell, which turns the lane step into $4 \times 65536 = 262144$ and the column step into 4. `MMA_K = 4:1` confirms that the four UMMAs' scales are neighbouring bytes of the same cell. The mode labelled multicast, `4:8388608` with $8388608 = 32 \times 262144$, writes the same 32-lane tile into all four 32-lane quarters, which PTX requires for scale factors. One warp does all four.

:::{admonition} In other words
:class: my-word

In `tCtSFA`, `((((32,4),4),(32,1)),1,4):((((262144,4),8388608),(0,0)),0,1)`, the familiar `(32,4)` M decomposition is now in **TMEM coordinates**, and the new number is the lane stride `262144`.

Neighbouring TMEM lanes are `2^16 = 65536` apart in the address. The scale factors are bytes, so CUTLASS adds two low bits to pick one of the four bytes of a 32-bit cell, which makes the byte-granular lane stride `4 × 65536 = 262144`. So `32:262144` means: same column and byte, next physical lane. The `4:4` beside it moves across the four TMEM columns that hold the 128 M rows.

The K side `(32,1):(0,0)` is one MXF8 atom with `atom_K = 32`: all 32 logical K positions alias one SF, stride `0`, and `rest_atom_K = 1` because there is one SF per atom. The CTA has `bK = 128 = 4 × 32`, so `MMA_K = 4:1` selects the four successive atoms. Each uses one byte, so the four `MMA_K` scale factors share the four bytes of the same cell.

The last mode, `multicast_M = 4:8388608`, copies this 32-lane SFA layout into all four TMEM lane quarters. One quarter spans 32 lanes, so the step to the same place in the next quarter is `32 × 262144 = 8388608`. This is `tcgen05.cp ... .multicast::warpx4` replication, not TMA multicast.

In short: `(32,4)` maps the 128 M rows onto 32 lanes × 4 columns; `(32,1):(0,0)` aliases one SF across the K=32 atom; `MMA_K = 4:1` packs the four K=32 steps into the four bytes of each cell; and `multicast_M = 4:8388608` repeats that layout across the four 32-lane quarters.
:::

:::{admonition} My question
:class: my-q

Why does the NVFP4 M stride change from `16` in GMEM/SMEM to `262144` in TMEM?

Because `16` counts bytes in a compact byte layout, while `262144` is an encoded TMEM lane step: the same move, `M0 → M1`, is 16 bytes in memory but one lane in TMEM.

In GMEM/SMEM, `(32,4):(16,4)` is a compact byte layout. Four SF bytes are stored per row, so `M0 → M32 → M64 → M96` goes up by `4` bytes, and after those four groups `M0 → M1` goes up by `16`.

In TMEM, the same M structure is mapped onto hardware `(lane, column)` coordinates. The four M groups still move across columns with stride `4`, but `M0 → M1` now changes the physical lane. TMEM puts neighbouring lanes `2^16 = 65536` apart, and CUTLASS's byte-granular addressing multiplies that by `4`, giving `262144`.
:::

:::{admonition} My question
:class: my-q

**How are scale factors multicast into TMEM, and how are successive `bK` tiles arranged relative to the 32-lane extent?**

`tcgen05.cp` with `.multicast::warpx4` copies the `32 lanes × 4 columns` scale-factor pattern into all four 32-lane quarters. Successive K steps don't use that dimension: within one `bK` tile the UMMA steps sit side by side in the same lanes, and each new `bK` tile is copied over the same columns.

The **scale factors themselves are multicast** from SMEM into TMEM. `tcgen05.cp` with `.multicast::warpx4` takes the SF data in the familiar `32 lanes × 4 columns` pattern and physically repeats it across the four 32-lane TMEM quarters.

That is why the multicast mode has **extent `4`** in the TMEM layout. Each step moves to the next 32-lane quarter, so `4:8388608` means **four copies of the same SF pattern, 32 lanes apart**.

Successive `bK`/MMA-K tiles are separate from the multicast dimension. They **don't** move the SFs to another 32-lane quarter. The lanes keep standing for the same 32 interleaved row positions. The four UMMA steps of one `bK` tile sit side by side in those lanes: in the four bytes of each cell for mxf8 (`MMA_K = 4:1`), in the next four columns for nvf4 (`MMA_K = 4:16`). A new `bK` tile doesn't go next to them; it is copied over the same columns once its UMMAs need it, as section 5.6 says.
:::

![Scale-factor columns for a 128 × 256 tile, nvf4 and mxf8](blackwell-4/tmem-sf-columns.svg)

:::{admonition} My question
:class: my-q

**In the MXF8 TMEM diagram, how should the original SFA `32×4` tile and the multicast region be interpreted?**

The top `32×4` tile is the stored SFA, and the region below is three more copies of it, one in each of the other 32-lane quarters.

For MXF8, the SFA is held in TMEM as a **`32 lanes × 4 columns` tile**. The 32 lanes hold the interleaved row positions and the four columns the four groups of 32 rows, and the four bytes of each cell hold the SFs of the four successive `K=32` atoms that make up the `bK=128` tile.

With `.multicast::warpx4`, the same `32×4` tile must be present in **all four 32-lane quarters**. The first `32×4` instance is the original storage at the top of the diagram; the multicast region below holds the **three more `32×4` copies**, `3×32` extra lanes.
:::

The copy itself:

[`dense_blockscaled_gemm_persistent.py`, lines 1554–1575](https://github.com/NVIDIA/cutlass/blob/3476ddb7bd6ca4161a0169103ceaa20ce0eb891f/examples/python/CuTeDSL/blackwell/dense_blockscaled_gemm_persistent.py#L1554-L1575).

```py
tCsSF_compact = cute.filter_zeros(sSF)
# (MMA, MMA_MN, MMA_K)
tCtSF_compact = cute.filter_zeros(tSF)

# Make S2T CopyAtom and tiledCopy
copy_atom_s2t = cute.make_copy_atom(
    tcgen05.Cp4x32x128bOp(self.cta_group),
    self.sf_dtype,
)
tiled_copy_s2t = tcgen05.make_s2t_copy(copy_atom_s2t, tCtSF_compact)
thr_copy_s2t = tiled_copy_s2t.get_slice(0)

# ((ATOM_V, REST_V), Rest_Tiler, MMA_MN, MMA_K, STAGE)
tCsSF_compact_s2t_ = thr_copy_s2t.partition_S(tCsSF_compact)
# ((ATOM_V, REST_V), Rest_Tiler, MMA_MN, MMA_K, STAGE)
tCsSF_compact_s2t = tcgen05.get_s2t_smem_desc_tensor(
    tiled_copy_s2t, tCsSF_compact_s2t_
)
# ((ATOM_V, REST_V), Rest_Tiler, MMA_MN, MMA_K)
tCtSF_compact_s2t = thr_copy_s2t.partition_D(tCtSF_compact)

return tiled_copy_s2t, tCsSF_compact_s2t, tCtSF_compact_s2t
```

`Cp4x32x128bOp` is `tcgen05.cp` with shape `.32x128b`, one scale-factor tile, and multicast `.warpx4`. For mxf8 the tiled copy prints as:

```text
  Tiled Copy
  Tiler MN:        (512:1,1:0,4:1)
  TV Layout tiled: (1,(32,(4,4),4)):(0,(1,(512,32),128))
Copy Atom
  ThrID:           1:0
  TV Layout Src:   (1,(4,128,4)):(0,(1,4,0))
  TV Layout Dst:   (1,2048):(0,1)
  Value type:      f8E8M0FNU
```

The value layout covers four 32 × 16-byte tiles. The source has a broadcast mode `4:0`, one source for four destinations, and `ThrID` counts CTAs, not threads.

:::{admonition} My question
:class: my-q

**What are the two uses of zero-stride aliasing in the block-scaled SF layouts and the SF multicast copy?**

One repeats a scale factor over the values it scales; the other repeats a source tile over several destinations.

Both use the same CuTe mechanism: an extent with **stride `0`** means changing that coordinate doesn't change the source address, so the same SF is referred to again. They differ in what the repetition means.

For **block scaling**, an extent such as `16:0` or `32:0` says that one SF applies to a block of 16 or 32 operand values. That is logical aliasing of one SF across the values it scales.

For **TMEM multicast**, the last `4:0` in the MXF8 copy's source layout `(4,128,4):(1,4,0)` says that the same `128×4` SFA source tile is used for four multicast destinations. The source address doesn't move along this mode; the TMEM destinations are distinct.

**Block16/block32 zero strides alias one SF across operand values; the multicast zero stride aliases one SF source across several TMEM destinations.**
:::

**nvf4 tensor-memory layouts:**

```text
# (((atom_M, multicast_M), (sf_vec_K, rest_atom_K)), MMA_M, MMA_K)
((((32,4),4),(16,4)),1,4):((((262144,4),8388608),(0,1)),0,16)
# (((atom_N, multicast_N), (sf_vec_K, rest_atom_K)), MMA_N, MMA_K)
((((32,8),4),(16,4)),1,4):((((262144,4),8388608),(0,1)),0,32)
```

The next UMMA's SFA now starts 16 byte-addresses on, which is four columns, one whole tile, instead of one byte on. The two SFB halves, for N 0 to 127 and 128 to 255, sit in neighbouring tiles.

:::{admonition} In other words
:class: my-word

For NVF4, the lane and multicast structure reads as for MXF8. `32:262144` walks the 32 physical lanes, the `4:4` for SFA or `8:4` for SFB walks the columns for those lanes, and the multicast mode `4:8388608` repeats that pattern across the four 32-lane quarters, since `8388608 = 32 × 262144`.

The difference from MXF8 is on the K side. MXF8 has `(32,1):(0,0)`, one scale factor aliased across all 32 K elements of the atom, with no inner K progression, and successive `MMA_K` tiles move with stride `1`.

For NVF4, the SFA and SFB layout uses the same 32-lane organisation, but each `K=64` atom needs four scale factors per lane because each SF covers only 16 K elements. They are the K-side `(16,4):(0,1)` mode: `16:0` aliases one SF across 16 K elements, and `4:1` steps through the four byte-sized SFs of that atom.

The `4` written above each SFA or SFB block in the diagram is **four physical TMEM columns**. For SFA, the 128 M positions are spread over 32 lanes and four interleaved columns, so SFA takes `32 lanes × 4 columns`. The M-side `4:4` moves between those four columns, and the K-side `4:1` between the four SF bytes in each cell.

That is why the diagram shows **4 columns** for SFA, not 16. `16` appears only when the same footprint is counted in byte addresses: four columns × four bytes per cell is a 16-byte span, which is why successive SFA `MMA_K` atoms have stride `16`.

SFB follows the same rule. The 256-wide N is split into two 128-wide regions of four columns each, so SFB takes `4 + 4 = 8` columns per atom. Each column again holds four SF bytes, a byte-address span of `8 × 4 = 32`, which is SFB's `MMA_K` stride of `32`.

So one NVF4 atom takes **4 SFA columns + 8 SFB columns = 12 physical TMEM columns**. In the diagram the first 12 columns hold atom 0's scale factors and the other 36 hold atoms 1 to 3's, `12 + 36 = 48` columns for the whole `bK=256` tile.

The multicast region repeats the whole SF layout; it does not advance K.
:::

### 5.6 Issuing the multiply

[`dense_blockscaled_gemm_persistent.py`, lines 1239–1305](https://github.com/NVIDIA/cutlass/blob/3476ddb7bd6ca4161a0169103ceaa20ce0eb891f/examples/python/CuTeDSL/blackwell/dense_blockscaled_gemm_persistent.py#L1239-L1305).

```py
tiled_mma.set(tcgen05.Field.ACCUMULATE, False)

#
# Mma mainloop
#
for k_tile in range(k_tile_cnt):
    if is_leader_cta:
        # Conditionally wait for AB buffer full
        ab_pipeline.consumer_wait(
            ab_consumer_state, peek_ab_full_status
        )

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
        cute.copy(
            tiled_copy_s2t_sfa,
            tCsSFA_compact_s2t_staged,
            tCtSFA_compact_s2t,
        )
        cute.copy(
            tiled_copy_s2t_sfb,
            tCsSFB_compact_s2t_staged,
            tCtSFB_compact_s2t,
        )

        # tCtAcc += tCrA * tCrSFA * tCrB * tCrSFB
        num_kblocks = cute.size(tCrA, mode=[2])
        for kblock_idx in cutlass.range(num_kblocks, unroll_full=True):
            kblock_coord = (
                None,
                None,
                kblock_idx,
                ab_consumer_state.index,
            )

            # Set SFA/SFB tensor to tiled_mma
            sf_kblock_coord = (None, None, kblock_idx)
            tiled_mma.set(
                tcgen05.Field.SFA,
                tCtSFA[sf_kblock_coord].iterator,
            )
            tiled_mma.set(
                tcgen05.Field.SFB,
                tCtSFB_mma[sf_kblock_coord].iterator,
            )

            cute.gemm(
                tiled_mma,
                tCtAcc,
                tCrA[kblock_coord],
                tCrB[kblock_coord],
                tCtAcc,
            )

            # Enable accumulate on tCtAcc after first kblock
            tiled_mma.set(tcgen05.Field.ACCUMULATE, True)

        # Async arrive AB buffer empty
        ab_pipeline.consumer_release(ab_consumer_state)
```

:::{admonition} My question
:class: my-q

**What is `tCrA` in the Blackwell mainloop, and what happens when the kernel evaluates `tCrA[kblock_coord]`?**

`tCrA` is a view of the A tile already in SMEM, in MMA coordinates. Indexing it picks one K block of one stage, and nothing moves.

`tCrA` is the **MMA-facing view of the current A tile already in SMEM**. It is made from `sA` with `tCrA = tiled_mma.make_fragment_A(sA)` and has shape `(MMA, MMA_M, MMA_K, STAGE)`. Making it **copies nothing**; it gives the same SMEM data a decomposition that suits `tcgen05.mma`.

At a given `k_tile`, one SMEM stage holds the current `bM × bK` A tile, and `tCrA` is that whole staged tile in MMA coordinates. The code forms `kblock_coord = (None, None, kblock_idx, ab_consumer_state.index)`. `tCrA[kblock_coord]` fixes the current `MMA_K` block and the current `STAGE`, leaving the `(MMA, MMA_M)` part one UMMA needs.

For example, if `bK = 256` and `atom_K = 64`, `MMA_K` has four positions, and successive `kblock_idx` values pick the four K=64 parts of the current `bM × 256` SMEM tile. These are views only; no A values move when `tCrA` is made or indexed. The later `cute.gemm(...)` makes `tcgen05.mma` read A straight from SMEM through the selected view.
:::

:::{admonition} My question
:class: my-q

**What are `tCsA` and `tCsSFA`, and why does the SFA path acquire extra names such as `compact`, `s2t`, and `staged` while the A path ultimately uses `tCrA`?**

Both are views of the current tile in SMEM. A is read by the MMA straight from SMEM, so it only needs the MMA view `tCrA`. SFA must be copied into TMEM first, and each extra name is one more view on the way to that copy.

`tCsA` and `tCsSFA` are both **views of data in SMEM**. By now TMA has brought the CTA's current tile into a reusable SMEM stage, so they don't stand for the whole A or SFA, only the staged tile.

`tCsSFA` is likewise a **view of the SFA tile in SMEM**, but scale factors have one more requirement: `tcgen05.mma` reads SFA and SFB from **TMEM**, so SFA needs an explicit SMEM→TMEM copy that A doesn't. The kernel therefore makes more views of the same SMEM bytes.

First, `tCsSFA_compact` is a compact view with the stride-0 broadcast aliases filtered out. It doesn't remove values that are zero and moves nothing; it leaves the uniquely stored SF elements that have to be copied.

Next, `tCsSFA_compact_s2t` partitions those same elements for the `tcgen05.cp` SMEM→TMEM copy. Its shape is about `((ATOM_V, REST_V), Rest_Tiler, MMA_M, MMA_K, STAGE)`. `ATOM_V`, `REST_V` and `Rest_Tiler` say **how the copy instruction tiles the stored values**; they aren't a new allocation or new scale factors.

Finally, `tCsSFA_compact_s2t_staged` fixes the last `STAGE` coordinate to `ab_consumer_state.index`, so it is the copy view of **the current stage only**. Indexing the stage moves nothing either. The data moves only when `cute.copy(tiled_copy_s2t_sfa, tCsSFA_compact_s2t_staged, tCtSFA_compact_s2t)` runs, copying those scale factors from SMEM into TMEM.

**A stays in SMEM and is only re-viewed as `tCrA` for the MMA, while SFA starts in SMEM but has to be compacted and partitioned into a copy view before `tcgen05.cp` moves it into TMEM.**
:::

:::{admonition} My question
:class: my-q

**Why do some CuTe tensor views use names such as `MMA`, `MMA_M`, and `MMA_K`, while others use names such as `ATOM_V`, `REST_V`, and `Rest_Tiler`?**

They are coordinate decompositions for **different operations**: the first for how an MMA reads the data, the second for how a copy moves it.

For compute such as `tcgen05.mma`, CuTe usually writes the tensor in **MMA-oriented coordinates**, `MMA`, `MMA_M` and `MMA_K`, which describe how the operation reads the operand. `MMA_K`, for example, picks the successive K parts read by single UMMAs.

For data movement such as the `tcgen05.cp` SMEM→TMEM copy, CuTe partitions the tensor by the **copy atom and its tiling**, which gives `ATOM_V`, `REST_V` and `Rest_Tiler`. `ATOM_V` is what one copy atom handles, and the `REST` modes the repeats needed to cover the tensor.

So the same data can be given different decompositions depending on which operation is about to use it. An MMA view says **how the data is read for computing**, a copy view **how it is moved**. Building these views doesn't move the data.
:::

- The scale-factor tensors are not arguments of `cute.gemm`. Before each call, `tiled_mma.set` writes their start addresses into the instruction's fields.
- The AB consumer state picks the shared-memory stage for A, B, SFA and SFB alike. Tensor memory has no ring of scale-factor stages: every K step copies over the same columns.
- Nothing waits between the copy and the multiplies. Both are issued by this one warp to the same Tensor Core pipeline, which runs them in order. A ring in tensor memory would gain nothing, because each UMMA would still wait for the copy just before it.

:::{admonition} My question
:class: my-q

**What does `tiled_mma.set(tcgen05.Field.SFA/SFB, ptr)` change, and why is there a special `tCtSFB_mma` view?**

It changes only the TMEM addresses the next MMA reads its scale factors from, not the MMA's atoms or layout. `tCtSFB_mma` exists because for some N sizes the SFB address has to be shifted before the MMA reads it.

It does **not** change the orientation, shape or decomposition of the atoms. `tcgen05.Field.SFA` and `Field.SFB` are enum selectors that say **which runtime MMA pointer field to update**, and `.iterator` supplies the TMEM address to put there. The atom and its layout were fixed by `tiled_mma`.

SFB needs `tCtSFB_mma` because for N sizes such as 64 and 192, SFB is packed or shared in TMEM so that some work tiles must **shift the SFB base address** to the right part before the MMA reads it. `tCtSFB_mma` is the MMA-facing view and address of the same SFB data; it doesn't repack or move it.
:::

### 5.7 Two CTAs per UMMA

With a pair of CTAs and a $256 \times 256$ tile, SFA is split between the two like A, and both CTAs need all of SFB, so the SFB load multicasts:

[`dense_blockscaled_gemm_persistent.py`, lines 529–532](https://github.com/NVIDIA/cutlass/blob/3476ddb7bd6ca4161a0169103ceaa20ce0eb891f/examples/python/CuTeDSL/blackwell/dense_blockscaled_gemm_persistent.py#L529-L532).

```py
# Setup TMA load for SFA
sfa_op = sm100_utils.cluster_shape_to_tma_atom_A(
    self.cluster_shape_mn, tiled_mma.thr_id
)
```

[`dense_blockscaled_gemm_persistent.py`, lines 546–549](https://github.com/NVIDIA/cutlass/blob/3476ddb7bd6ca4161a0169103ceaa20ce0eb891f/examples/python/CuTeDSL/blackwell/dense_blockscaled_gemm_persistent.py#L546-L549).

```py
# Setup TMA load for SFB
sfb_op = sm100_utils.cluster_shape_to_tma_atom_SFB(
    self.cluster_shape_mn, tiled_mma.thr_id
)
```

The atoms print as:

```text
sfa_op: cp.async GMEM -> SMEM bulk tensor copy Operation
  CTA group = 2
sfb_op: cp.async GMEM -> SMEM bulk tensor multicast copy Operation
  CTA group = 2
```

`CTA group = 2` means both CTAs signal the leader's barriers, as in Blackwell 2. The copy into tensor memory changes too:

```text
tiled_copy_s2t_sfa:
Tiled Copy
  Tiler MN:        (512:1,1:0,4:1)
  TV Layout tiled: (2,(32,(4,4),4)):(0,(1,(512,32),128))
Copy Atom
  ThrID:           2:1
  TV Layout Src:   (2,(4,128,4)):(0,(1,4,0))
  TV Layout Dst:   (2,2048):(0,1)
  Value type:      f8E8M0FNU
```

`ThrID` is now 2, one for each CTA, which is `.cta_group::2` on `tcgen05.cp`. The leader issues the copy, and it runs the same way in both CTAs. Each ends up with its own half of SFA, repeated over its four lane quarters, and the same SFB.

:::{admonition} In other words
:class: my-word

**What does it mean that each CTA in a 2-CTA UMMA pair has a “distinct half of SFA”?**

The “half” is of the **pair-wide SFA tile**. CTA0 holds the whole SFA tile for its half of M, and CTA1 the whole SFA tile for the other half. So each CTA has all of its own SFA, and the two together make the pair's tile.
:::

### 5.8 Tiles 64 or 192 wide

A scale-factor tile covers 128 rows or columns. A tile width that is not a multiple of 128 would mean loading half a tile, or one and a half, which TMA cannot do coalesced. The example rounds SFB up to whole 128-wide tiles, for the load and for the copy into tensor memory, and then points each multiply at the right part.

[`dense_blockscaled_gemm_persistent.py`, lines 244–248](https://github.com/NVIDIA/cutlass/blob/3476ddb7bd6ca4161a0169103ceaa20ce0eb891f/examples/python/CuTeDSL/blackwell/dense_blockscaled_gemm_persistent.py#L244-L248). Comments marked `>>` are added here.

```py
# (CTA_Tile_Shape_M, Round_Up(MMA_Tile_Shape_N, 128), MMA_Inst_Shape_K)
# >> One CTA, tile 128 × 192: SFB shape (128, round_up(192, 128)) = (128, 256)
self.mma_inst_shape_mn_sfb = (
    self.mma_inst_shape_mn[0] // (2 if self.use_2cta_instrs else 1),
    cute.round_up(self.mma_inst_shape_mn[1], 128),
)
```

[`dense_blockscaled_gemm_persistent.py`, lines 260–268](https://github.com/NVIDIA/cutlass/blob/3476ddb7bd6ca4161a0169103ceaa20ce0eb891f/examples/python/CuTeDSL/blackwell/dense_blockscaled_gemm_persistent.py#L260-L268).

```py
tiled_mma_sfb = sm100_utils.make_blockscaled_trivial_tiled_mma(
    self.a_dtype,
    self.a_major_mode,
    self.b_major_mode,
    self.sf_dtype,
    self.sf_vec_size,
    cute.nvgpu.tcgen05.CtaGroup.ONE,
    self.mma_inst_shape_mn_sfb,
)
```

`tiled_mma_sfb` is a stand-in MMA with that rounded width, used only for SFB's layouts and copies. A tile 192 wide therefore gets the same SFB sizes as one 256 wide, and 64 the same as 128. For bN = 192 the printed layouts are:

```text
# ((atom_N, atom_K), MMA_N, MMA_K, STAGE)
b_smem_layout_staged: S<3,4,3> o 0 o ((192,32),1,4,5):((128,1),0,32,24576)
# (((sf_tile_N, rest_atom_N), (sf_vec_K, rest_atom_K)), MMA_N, MMA_K, STAGE)
sfb_smem_layout_staged: ((((32,4),2),(32,1)),1,4,5):((((16,4),512),(0,0)),0,1,1024)
```

SFB is laid out as for 256, but there are more stages, because the narrower B tile leaves more room in shared memory.

For 192, the coordinate tensor of SFB is also changed, so that each pair of tiles steps three SFB tiles at a time:

[`dense_blockscaled_gemm_persistent.py`, lines 563–582](https://github.com/NVIDIA/cutlass/blob/3476ddb7bd6ca4161a0169103ceaa20ce0eb891f/examples/python/CuTeDSL/blackwell/dense_blockscaled_gemm_persistent.py#L563-L582).

```py
if cutlass.const_expr(self.cta_tile_shape_mnk[1] == 192):
    x = tma_tensor_sfb.stride[0][1]
    y = cute.ceil_div(tma_tensor_sfb.shape[0][1], 4)

    new_shape = (
        (tma_tensor_sfb.shape[0][0], ((2, 2), y)),
        tma_tensor_sfb.shape[1],
        tma_tensor_sfb.shape[2],
    )
    # Use right multiplication for ScaledBasis (3 * x instead of x * 3)
    x_times_3 = 3 * x
    new_stride = (
        (tma_tensor_sfb.stride[0][0], ((x, x), x_times_3)),
        tma_tensor_sfb.stride[1],
        tma_tensor_sfb.stride[2],
    )
    tma_tensor_sfb_new_layout = cute.make_layout(new_shape, stride=new_stride)
    tma_tensor_sfb = cute.make_tensor(
        tma_tensor_sfb.iterator, tma_tensor_sfb_new_layout
    )
```

The ArithTuple coordinates have five parts: SFB row, SFB column, N tile, K tile and L tile. With 256 the partitioned view prints as

```text
# ((atom_v, rest_v), RestN, RestK, RestL)
(((16,32,2),1),32,64,(1,1)):(((1@0,1@1,1@2),0),2@2,1@3,(0,1@4))
```

and with 192 as

```text
# ((atom_v, rest_v), RestN, RestK, RestL)
(((16,32,2),1),(2,16),64,(1,1)):(((1@0,1@1,1@2),0),(1@2,3@2),1@3,(0,1@4))
```

`RestN = (2,16):(1@2,3@2)` means tile $2j$ starts at SFB tile $3j$ and tile $2j + 1$ at $3j + 1$. Each load is two SFB tiles, so the middle tile of every three is loaded by both, and each uses one half of it.

![Which SFB tiles each output tile loads, for widths 192 and 64](blackwell-4/sfb-192-64.svg)

On odd tiles, the multiply skips the half that belongs to the even tile. For 64, two neighbouring tiles load the same SFB tile, and the odd one also starts later:

[`dense_blockscaled_gemm_persistent.py`, lines 1031–1035](https://github.com/NVIDIA/cutlass/blob/3476ddb7bd6ca4161a0169103ceaa20ce0eb891f/examples/python/CuTeDSL/blackwell/dense_blockscaled_gemm_persistent.py#L1031-L1035). Comments marked `>>` are added here.

```py
slice_n = mma_tile_coord_mnl[1]
if cutlass.const_expr(self.cta_tile_shape_mnk[1] == 64):
    # >> bN = 64: tiles 4 and 5 both load SFB tile 2
    slice_n = mma_tile_coord_mnl[1] // 2
# ((atom_v, rest_v), RestK)
tBgSFB_slice = tBgSFB[(None, slice_n, None, mma_tile_coord_mnl[2])]
```

[`dense_blockscaled_gemm_persistent.py`, lines 1208–1234](https://github.com/NVIDIA/cutlass/blob/3476ddb7bd6ca4161a0169103ceaa20ce0eb891f/examples/python/CuTeDSL/blackwell/dense_blockscaled_gemm_persistent.py#L1208-L1234). Comments marked `>>` are added here.

```py
tCtSFB_mma = tCtSFB
# >> bN = 192: odd tile 1 starts 2 columns (64 values of N) into SFB
if cutlass.const_expr(self.cta_tile_shape_mnk[1] == 192):
    # If this is an ODD tile, shift the TMEM start address for cta_tile_shape_n=192 case by two words (ignores first 64 columns of SFB)
    offset = (
        cutlass.Int32(2)
        if mma_tile_coord_mnl[1] % 2 == 1
        else cutlass.Int32(0)
    )
    shifted_ptr = cute.recast_ptr(
        acc_tmem_ptr
        + self.num_accumulator_tmem_cols
        + self.num_sfa_tmem_cols
        + offset,
        dtype=self.sf_dtype,
    )
    tCtSFB_mma = cute.make_tensor(shifted_ptr, tCtSFB_layout)
# >> bN = 64: tiles 0 and 1 share one SFB tile; tile 1 starts 2 columns in
elif cutlass.const_expr(self.cta_tile_shape_mnk[1] == 64):
    # Move in increments of 64 columns of SFB
    offset = cutlass.Int32((mma_tile_coord_mnl[1] % 2) * 2)
    shifted_ptr = cute.recast_ptr(
        acc_tmem_ptr
        + self.num_accumulator_tmem_cols
        + self.num_sfa_tmem_cols
        + offset,
        dtype=self.sf_dtype,
    )
    tCtSFB_mma = cute.make_tensor(shifted_ptr, tCtSFB_layout)
```

The shift is 2 tensor-memory columns, which is 64 values of N.

## 6. Where to go next

The article ends with the scale-factor tiles of $32 \times 16$ bytes in tensor memory, how many of them each format needs, the path from global to shared to tensor memory, and the two special cases, widths that are not multiples of 128 and pairs of CTAs. NVIDIA's example is a sound starting point but not a tuned kernel. The article points to the winning entries of GPU MODE's block-scaled GEMM competition for faster ones.

The example code above is from NVIDIA's [CUTLASS](https://github.com/NVIDIA/cutlass), copyright (c) 2025 - 2026 NVIDIA CORPORATION & AFFILIATES, used under its [BSD-3-Clause licence](https://github.com/VerySmallBrain/llm-systems/blob/main/LICENSE-cutlass).
