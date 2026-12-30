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

### 4.2 block32, 2X, $K_{\text{atom}} = 64$, for `mxf4` and `mxf4nvf4`

Each UMMA needs two scales per row, two neighbouring bytes aligned to 2. `SFA_ID` can only be `00` or `10`, so one cell serves two UMMAs. A 4-bit CTA tile has $b_K = 256$, four UMMAs, so SFA takes 8 columns and SFB up to 16.

### 4.3 block16, 4X, $K_{\text{atom}} = 64$, for `mxf4nvf4`

Each UMMA needs four scales per row, the whole cell. `SFA_ID` must be `00`, though the descriptor still carries it. SFA takes 16 columns and SFB up to 32, which makes 48.

## 5. The CUTLASS implementation

The rest follows NVIDIA's `dense_blockscaled_gemm_persistent.py` and looks only at what block scaling adds to an ordinary UMMA kernel.

### 5.1 Operands and scale factors in global memory

A and B are handled as for `f8f6f4` in Blackwell 3. Sub-byte types need the tensor map type `CU_TENSOR_MAP_DATA_TYPE_16U4_ALIGN8B`, and CUTLASS sets that up itself. A CTA tile has $b_M = 128$ with one CTA per UMMA, and 128 or 256 with two. Only $b_M = 128$ with one CTA, and 256 with two, are followed here.

The scale factors are plain bytes, so TMA loads them like any 8-bit data. The simplest arrangement is to keep them in global memory in the order tensor memory wants. Then one SFA tile for one $K_{\text{atom}}$ of 64 with block16, $128 \times 4 = 512$ bytes, is contiguous:

![One 512-byte SFA tile: rows r, r + 32, r + 64 and r + 96 share each 16-byte line](blackwell-4/gmem-sf-tile.svg)

The whole of SFA is made of these tiles, K first:

![The 512-byte tiles laid out over all of SFA](blackwell-4/gmem-sf-tiling.svg)

As a CuTe layout, with the block16 broadcast written as a mode of stride 0:

```text
(((32, 4), REST_M), ((16, 4), REST_K)) : (((16, 4), 512 * REST_K), ((0, 1), 512))
```

Reading it from the inside: `16:0` repeats one scale over 16 values of K, `4:1` steps through SF0 to SF3, `4:4` moves to the next group of 32 rows, `32:16` to the next row within the group, `REST_K:512` to the next $K_{\text{atom}}$, and `REST_M:512·REST_K` to the next 128 rows. The same order moves from global to shared to tensor memory with vector loads, coalesced and without bank conflicts, for any $V$ and any $b_K$.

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

`make_blockscaled_trivial_tiled_mma` picks one of three MMA operations from the input type and $V$:

[`blackwell_helpers.py`, lines 968–998](https://github.com/NVIDIA/cutlass/blob/3476ddb7bd6ca4161a0169103ceaa20ce0eb891f/python/CuTeDSL/cutlass/utils/blackwell_helpers.py#L968-L998).

```py
if ab_dtype in {Float8E4M3FN, Float8E5M2}:
    mma_op = MmaMXF8Op(
        ab_dtype,
        (*mma_tiler_mn, 32),
        cta_group,
        a_source,
        a_leading_mode,
        b_leading_mode,
    )
elif ab_dtype == Float4E2M1FN:
    if sf_vec_size == 32:
        mma_op = MmaMXF4Op(
            (*mma_tiler_mn, 64),
            cta_group,
            a_source,
        )
    elif sf_vec_size == 16:
        mma_op = MmaMXF4NVF4Op(
            sf_dtype,
            (*mma_tiler_mn, 64),
            cta_group,
            a_source,
        )
    else:
        raise ValueError(f"unsupported sf_vec_size, got {sf_vec_size}")
else:
    raise TypeError(f"unsupported ab_dtype, got {ab_dtype}")

return cute.make_tiled_mma(
    cute.make_mma_atom(mma_op, loc=loc, ip=ip), loc=loc, ip=ip
)
```

8-bit inputs give `MmaMXF8Op` with $K_{\text{atom}} = 32$. 4-bit inputs give `MmaMXF4Op` when $V = 32$, and `MmaMXF4NVF4Op`, which also takes the scale type, when $V = 16$. Either way, $K_{\text{atom}} = 64$. The result is one MMA atom, wrapped as a tiled MMA.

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

SFA and SFB are needed at the same moment as A and B, so all four share one pipeline and one barrier per stage.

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

![Scale-factor columns for a 128 × 256 tile, nvf4 and mxf8](blackwell-4/tmem-sf-columns.svg)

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

**nvf4 tensor-memory layouts:**

```text
# (((atom_M, multicast_M), (sf_vec_K, rest_atom_K)), MMA_M, MMA_K)
((((32,4),4),(16,4)),1,4):((((262144,4),8388608),(0,1)),0,16)
# (((atom_N, multicast_N), (sf_vec_K, rest_atom_K)), MMA_N, MMA_K)
((((32,8),4),(16,4)),1,4):((((262144,4),8388608),(0,1)),0,32)
```

The next UMMA's SFA now starts 16 byte-addresses on, which is four columns, one whole tile, instead of one byte on. The two SFB halves, for N 0 to 127 and 128 to 255, sit in neighbouring tiles.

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

- The scale-factor tensors are not arguments of `cute.gemm`. Before each call, `tiled_mma.set` writes their start addresses into the instruction's fields.
- The AB consumer state picks the shared-memory stage for A, B, SFA and SFB alike. Tensor memory has no ring of scale-factor stages: every K step copies over the same columns.
- Nothing waits between the copy and the multiplies. Both are issued by this one warp to the same Tensor Core pipeline, which runs them in order. A ring in tensor memory would gain nothing, because each UMMA would still wait for the copy just before it.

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
