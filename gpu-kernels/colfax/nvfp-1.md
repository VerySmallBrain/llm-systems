# nvfp 1: NVFP4 block-scaled GEMM on SM12x

:::{admonition} Overview
:class: overview

- SM12x, the RTX PRO Blackwell and DGX Spark chips, has no `tcgen05` and no tensor memory. Its tensor cores are driven by the warp-level `mma.sync`, like Ampere's, with block scaling and 4-bit types added.
- NVFP4 is a 4-bit float, E2M1, with one 8-bit scale, UE4M3, for every 16 values along K.
- The block-scaled `mma.sync` has one shape for NVFP4, $16 \times 8 \times 64$, and takes the scale factors from registers too. Which threads hand it which scale factors is fixed by the instruction, and CuTe writes that down as layouts.
- A BF16 `mma.sync` GEMM becomes an NVFP4 one with four changes: the MMA atom, TMA loads for the scale factors, a shared-to-register copy for them, and passing each operand with its scale factors to `cute.gemm`.
:::

This page follows the structure of Colfax Research's [NVFP4 GEMM on SM12x tutorial](https://research.colfax-intl.com/cutlass-tutorial-nvfp4-blockscaled-gemm-on-nvidia-rtx-pro-blackwell-gpus-sm12x/), in my own words. The article builds its own tutorial kernel from NVIDIA's BF16 `dense_gemm.py`. That kernel isn't in CUTLASS, so the code here comes from the closest file that is, NVIDIA's NVFP4 kernel for the same chips, and from the CuTe C++ traits that define the layouts:

- [`dense_blockscaled_gemm_persistent_cooperative.py`](https://github.com/NVIDIA/cutlass/blob/c01754ffdfe8dfb16b5e26b73ffea8028f687a55/examples/python/CuTeDSL/cute/blackwell_geforce/kernel/blockscaled_gemm/dense_blockscaled_gemm_persistent_cooperative.py), the kernel, and [`blockscaled_gemm_dispatch.py`](https://github.com/NVIDIA/cutlass/blob/c01754ffdfe8dfb16b5e26b73ffea8028f687a55/examples/python/CuTeDSL/cute/blackwell_geforce/kernel/blockscaled_gemm/blockscaled_gemm_dispatch.py), which picks its MMA.
- [`mma_traits_sm120.hpp`](https://github.com/NVIDIA/cutlass/blob/c01754ffdfe8dfb16b5e26b73ffea8028f687a55/include/cute/atom/mma_traits_sm120.hpp), the thread layouts of the block-scaled MMA.

NVIDIA's kernel does the same four things as the article's, and more: it is persistent, with a static tile scheduler, and warp-specialised, with one warp issuing the TMA loads and eight warps, two warpgroups, sharing each tile's MMAs and epilogue. The helpers it calls for the scale factor layouts, `get_permutation_mnk`, `get_layoutSFA_TV`, `sm120_make_smem_layout_sfa` and the rest, are in the CuTe DSL library, under NVIDIA's own licence rather than BSD, so this page describes them instead of copying them. The diagrams are drawn for this page.

## 1. The SM12x architecture

| | SM10x: B200, B300 | SM12x: RTX PRO 6000, DGX Spark | SM8x: Ampere, Ada |
|---|---|---|---|
| MMA | `tcgen05.mma`, asynchronous, issued by one thread | `mma.sync`, synchronous, issued by a whole warp | `mma.sync` |
| Operands | shared memory and tensor memory | registers | registers |
| Accumulator | tensor memory | registers | registers |
| Instruction tile | large, up to $256 \times 256$ for a CTA pair | small, $16 \times 8 \times 64$ for NVFP4 | small |
| Kernel shape | warp-specialised, one CTA per SM | several warps issuing MMAs to keep the tensor cores busy | the same |

![SM10x issues one asynchronous MMA from one thread out of shared and tensor memory; SM12x issues a synchronous MMA from every thread of a warp, with operands and accumulator in registers](nvfp-1/issue-models.svg)

So an SM10x kernel won't run on SM12x at all, since the instructions aren't there. An SM12x kernel may run on SM10x but uses only a fraction of its tensor cores. An SM8x kernel runs on SM12x and can do reasonably well, and its scheduling and pipelining carry over.

:::{admonition} In short
:class: my-word

SM12x is the consumer line and works like SM8x. SM10x is the data-centre line, with `tcgen05`. SM12x does have TMA and CLC.
:::

What SM12x adds to SM8x is sub-byte types and hardware block scaling in `mma.sync`, TMA, register reallocation between warpgroups (`setmaxnreg`, on `sm_120a` and `sm_120f` only), Cluster Launch Control and Programmatic Dependent Launch. Those make a persistent, warp-specialised kernel worth writing, though a plain grid of CTAs still works.

## 2. NVFP4 and block scaling

### 2.1 The 4-bit format

A sub-byte type is narrower than 8 bits. NVFP4 packs short vectors of such values with a shared scale:

- **The values** are E2M1: a sign, 2 exponent bits and 1 mantissa bit. No exponent pattern is kept for NaN or infinity, so every pattern is a number. The magnitudes are 0, 0.5, 1, 1.5, 2, 3, 4 and 6.
- **The scales** are UE4M3: unsigned, 4 exponent bits and 3 mantissa bits, one byte each.
- **The block** is 16 values along K for each scale.

:::{admonition} In other words
:class: my-word

An E2M1 value with sign $S$, exponent $E$ and mantissa bit $M$ is

$$
(-1)^S \left(1 + \frac{M}{2}\right) 2^{E - 1}
$$

when $E \ge 1$. When $E = 0$ it is $(-1)^S \, \frac{M}{2}$, which gives 0 and 0.5. The scale factors are E4M3, unsigned.
:::

### 2.2 Block-scaled GEMM

A block-scaled GEMM multiplies each block of an operand by its scale before the products are summed. For an $M \times K$ A, the scales SFA form an $M \times K/16$ matrix; for a $K \times N$ B, SFB is $K/16 \times N$. Along one row of A, every 16 values along K share a scale, and so does every 16 values down one column of B.

## 3. The block-scaled `mma.sync`

`mma.sync` gained block scaling with a `.kind` qualifier for the type family, `.scale_vec::2X` or `::4X` for how many scales each row gets across the instruction's K, and the scale type, `.ue8m0` or `.ue4m3`. NVFP4 belongs to `.kind::mxf4nvf4`, shared with MXFP4, and needs `::4X` and `.ue4m3`: four scales across $K = 64$, one per 16 values. Its only shape is $16 \times 8 \times 64$:

```text
mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3
```

Per instruction, per warp:

| Operand | Shape | Type |
|---|---|---|
| A | $16 \times 64$ | E2M1 |
| B | $64 \times 8$ | E2M1 |
| SFA | $16 \times 4$ | UE4M3 |
| SFB | $4 \times 8$ | UE4M3 |
| C, D | $16 \times 8$ | FP32 |

The instruction also takes `{byte-id, thread-id}` operands for each scale matrix, which say where in the quad's registers the scales are. Section 5 comes back to them.

## 4. The A and B fragments

A warp's 32 lanes are split into 8 **quads** of 4 consecutive lanes. Lane $\ell$ is in quad $g = \lfloor \ell / 4 \rfloor$ at place $t = \ell \bmod 4$.

The A fragment is $16 \times 64 = 1024$ values, 32 per lane. Lane $\ell$ holds rows $g$ and $g + 8$, at columns $8t$ to $8t + 7$ and $32 + 8t$ to $32 + 8t + 7$. So a whole quad holds two complete rows, and lane 0 holds rows 0 and 8 at columns 0 to 7 and 32 to 39. The B fragment is $64 \times 8 = 512$ values, 16 per lane: lane $\ell$ holds column $g$ at rows $8t$ to $8t + 7$ and $32 + 8t$ to $32 + 8t + 7$, so a quad holds one complete column.

![The 16 × 64 A fragment and the 64 × 8 B fragment coloured by quad, with lane 0's values marked](nvfp-1/ab-fragments.svg)

CuTe's traits write the same thing as layouts from (thread, value) to the position in the tile, numbered down the columns, $m + 16k$ for A:

:::{admonition} My question
:class: my-q

**How are A and B fragments distributed across threads and quads for `mma.sync.m16n8k64`?**

A warp has **32 threads**, in **8 quads of 4 consecutive threads**. Each quad holds whole rows of A and a whole column of B, and each thread holds runs of **8 consecutive K values**.

**A fragment ($16 \times 64$):** $1024$ values $\div$ 32 threads $=$ **32 values per thread**, 128 per quad. Each quad holds **2 complete rows**, $2 \times 64 = 128$ values.

**B fragment ($64 \times 8$):** $512$ values $\div$ 32 threads $=$ **16 values per thread**. Each quad holds **1 complete column**, 64 values.

For example, quad 0 (T0 to T3) holds A rows **0 and 8** and B column **0**.

**The fragment layout that PTX defines decides the quads and which values each thread holds; dividing by 32 only gives how many values each thread holds.**
:::

[`mma_traits_sm120.hpp`, lines 151–156](https://github.com/NVIDIA/cutlass/blob/c01754ffdfe8dfb16b5e26b73ffea8028f687a55/include/cute/atom/mma_traits_sm120.hpp#L151-L156). Comments marked `>>` are added here.

```cpp
// (T32,V32) -> (M16,K64)
// >> thread: 128 is 8 columns of 16, so place t gives column 8t, and quad g gives row g
using ALayout   = Layout<Shape <Shape <  _4,_8>,Shape < _8,_2,  _2>>,
                         // >> value: 16 steps one column, 8 steps 8 rows, 512 steps 32 columns
                         Stride<Stride<_128,_1>,Stride<_16,_8,_512>>>;
// (T32,V16) -> (M16,K64)
using BLayout   = Layout<Shape <Shape < _4,_8>,Shape <_8,  _2>>,
                         Stride<Stride<_64,_1>,Stride<_8,_256>>>;
```

## 5. Which threads hand over the scale factors

The scale factors come from registers too, but not from every lane. The PTX `thread-id` operand picks which lanes of each quad supply them, and CUTLASS fixes it: the first two lanes of each quad supply SFA, and the first lane supplies SFB. The PTX documentation leaves it to the reader to work out which scale each of those lanes supplies. The traits say it:

[`mma_traits_sm120.hpp`, lines 157–162](https://github.com/NVIDIA/cutlass/blob/c01754ffdfe8dfb16b5e26b73ffea8028f687a55/include/cute/atom/mma_traits_sm120.hpp#L157-L162).

```cpp
// (T32,V64) -> (M16,K64)
using SFALayout = Layout<Shape <Shape <_2,_2,_8>,_64>,  // Effectively 16 threads due to the 2:0 mode
                         Stride<Stride<_8,_0,_1>,_16>>;
// (T32,V64) -> (N8,K64)
using SFBLayout = Layout<Shape <Shape <_4,_8>,_64>,     // Effectively 8 threads due to the 4:0 mode
                         Stride<Stride<_0,_1>, _8>>;
```

**SFA.** Write lane $\ell = a + 2b + 4c$, with $a, b \in \{0, 1\}$ and $c$ from 0 to 7. The thread strides $(8, 0, 1)$ put lane $\ell$ on row $c + 8a$, and $b$ has stride 0, so lanes 2 and 3 of a quad repeat lanes 0 and 1. The 64 values step along K with stride 16, one column of the $16 \times 64$ tile each. So lane 0 supplies row 0, lane 1 row 8, lane 4 row 1, lane 5 row 9, and so on. These are the rows each quad holds of A.

The 64 "values" per lane are really 4 scales, since 16 K positions share one. Writing the tile of scales as $(16, (16, 4)) : (4, (0, 1))$, 16 rows, each with 16 positions sharing a scale and 4 scales, gives the whole layout from lane and value to scale:

$$
((2, 2, 8), (16, 4)) : ((32, 0, 4), (0, 1)).
$$

Lane $a$ moves 8 rows, which is 32 bytes at 4 scales a row, quad $c$ moves one row, 4 bytes, and the 4 scales of a row are consecutive bytes.

**SFB.** The traits give $((4, 8), 64) : ((0, 1), 8)$. Lane $\ell = t + 4g$: $t$ has stride 0, so all four lanes of a quad repeat each other, and quad $g$ is column $g$. The values step 8 apart, one row of the $8 \times 64$ tile each. With 4 scales per column, the whole layout is

$$
((4, 8), (16, 4)) : ((0, 4), (0, 1)).
$$

So each quad's lanes all hold column $g$'s 4 scales, the quad's column of B, and the first lane supplies them.

![Which lanes supply which scales: lanes 0 and 1 of quad g supply rows g and g + 8 of SFA, lane 0 of quad g supplies column g of SFB, and the other lanes hold copies](nvfp-1/sf-lanes.svg)

## 6. From a BF16 GEMM to an NVFP4 GEMM

The article starts from NVIDIA's BF16 `mma.sync` kernel for these chips. It tiles C over CTAs, loads A and B into shared memory with TMA, moves them to registers with `ldmatrix`, and runs a producer-consumer pipeline into warp-level MMAs. The NVFP4 kernel keeps all of that and adds the scale factors in four places. The hardware fixes only the register layouts. How the scales are stored in global memory, how they are staged in shared memory, and whether TMA loads them are the kernel's choices.

![The DMA warp loads A, B, SFA and SFB into each stage with TMA; the eight MMA warps copy them into registers and issue mma.sync](nvfp-1/pipeline.svg)

NVIDIA's kernel splits the work between nine warps, eight for the MMAs and one for the loads, and moves registers to the MMA warps:

[`dense_blockscaled_gemm_persistent_cooperative.py`, lines 164–170](https://github.com/NVIDIA/cutlass/blob/c01754ffdfe8dfb16b5e26b73ffea8028f687a55/examples/python/CuTeDSL/cute/blackwell_geforce/kernel/blockscaled_gemm/dense_blockscaled_gemm_persistent_cooperative.py#L164-L170).

```py
self.occupancy = 1
self.num_mma_warps = 8
self.tma_load_warp_id = self.num_mma_warps
self.num_threads_per_warp = 32
self.threads_per_cta = (
    self.num_mma_warps + 1  # 1 warp for DMA
) * self.num_threads_per_warp
```

[`dense_blockscaled_gemm_persistent_cooperative.py`, lines 190–191](https://github.com/NVIDIA/cutlass/blob/c01754ffdfe8dfb16b5e26b73ffea8028f687a55/examples/python/CuTeDSL/cute/blackwell_geforce/kernel/blockscaled_gemm/dense_blockscaled_gemm_persistent_cooperative.py#L190-L191).

```py
self.load_register_requirement = 40
self.mma_register_requirement = 232
```

[`dense_blockscaled_gemm_persistent_cooperative.py`, lines 695–696](https://github.com/NVIDIA/cutlass/blob/c01754ffdfe8dfb16b5e26b73ffea8028f687a55/examples/python/CuTeDSL/cute/blackwell_geforce/kernel/blockscaled_gemm/dense_blockscaled_gemm_persistent_cooperative.py#L695-L696).

```py
if warp_idx < self.num_mma_warps:
    cute.arch.setmaxregister_increase(self.mma_register_requirement)
```

[`dense_blockscaled_gemm_persistent_cooperative.py`, lines 1106–1107](https://github.com/NVIDIA/cutlass/blob/c01754ffdfe8dfb16b5e26b73ffea8028f687a55/examples/python/CuTeDSL/cute/blackwell_geforce/kernel/blockscaled_gemm/dense_blockscaled_gemm_persistent_cooperative.py#L1106-L1107).

```py
elif warp_idx == self.tma_load_warp_id:
    cute.arch.setmaxregister_decrease(self.load_register_requirement)
```

### 6.1 The MMA atom

The BF16 kernel's `MmaF16BF16Op` becomes the block-scaled op, which takes the operand, accumulator and scale types. The shape is no longer a choice: it is $16 \times 8 \times 64$. NVIDIA's kernel picks the op in its dispatch file:

[`blockscaled_gemm_dispatch.py`, lines 129–140](https://github.com/NVIDIA/cutlass/blob/c01754ffdfe8dfb16b5e26b73ffea8028f687a55/examples/python/CuTeDSL/cute/blackwell_geforce/kernel/blockscaled_gemm/blockscaled_gemm_dispatch.py#L129-L140). Comments marked `>>` are added here.

```py
if a_dtype == b_dtype:
    if a_dtype == cutlass.Float4E2M1FN:
        if sf_vec_size == 16:
            if sf_dtype != cutlass.Float8E4M3FN:
                raise ValueError(
                    f"Float4E2M1FN + sf_vec_size=16 requires sf_dtype=Float8E4M3FN, "
                    f"got sf_dtype={sf_dtype}"
                )
            return (
                # >> NVFP4: E2M1 values, UE4M3 scales, 16 per scale
                cute.nvgpu.warp.MmaMXF4NVF4Op(a_dtype, acc_dtype, sf_dtype),
                False,
            )
```

and builds the tiled MMA from it:

[`dense_blockscaled_gemm_persistent_cooperative.py`, lines 213–222](https://github.com/NVIDIA/cutlass/blob/c01754ffdfe8dfb16b5e26b73ffea8028f687a55/examples/python/CuTeDSL/cute/blackwell_geforce/kernel/blockscaled_gemm/dense_blockscaled_gemm_persistent_cooperative.py#L213-L222). Comments marked `>>` are added here.

```py
# >> 8 warps: 4 along M and 2 along N
atom_shape = (4, 2, 1)
atom_layout = cute.make_layout(atom_shape)
permutation_mnk = sm120_utils.get_permutation_mnk(
    self.tile_shape_mnk, self.sf_vec_size, use_mxf8f6f4
)
self.tiled_mma = cute.make_tiled_mma(
    mma_op,
    atom_layout,
    permutation_mnk=permutation_mnk,
)
```

The CTA tile is $128 \times 128 \times 128$, the largest M and N the scale factor helpers support. `get_permutation_mnk` gives M 128, K 64, and for N the layout $(8, 2, 2) : (1, 16, 8)$, 32 columns. With 4 warps along M at 16 rows each, the permutation's 128 rows give each warp two MMAs along M. Along N, the strided layout gives each warp whole 16-column blocks of the output, which matters when the epilogue computes scale factors for D in blocks of 16.

### 6.2 TMA for the scale factors

In global memory, the scale factors use the same interleaved layout as the SM10x block-scaled kernels. The basic chunk covers 128 rows of M and 4 scales along K, 512 bytes, as $((32, 4), (16, 4)) : ((16, 4), (0, 1))$: row $r$ sits at byte $16 (r \bmod 32) + 4 \lfloor r / 32 \rfloor$, its 4 scales follow, and the 16 K positions of a block share one. `tile_atom_to_shape_SF` repeats the chunk over the whole matrix:

[`dense_blockscaled_gemm_persistent_cooperative.py`, lines 320–330](https://github.com/NVIDIA/cutlass/blob/c01754ffdfe8dfb16b5e26b73ffea8028f687a55/examples/python/CuTeDSL/cute/blackwell_geforce/kernel/blockscaled_gemm/dense_blockscaled_gemm_persistent_cooperative.py#L320-L330).

```py
# Setup sfa/sfb tensor by filling A/B tensor to scale factor atom layout
# ((Atom_M, Rest_M),(Atom_K, Rest_K),RestL)
self.sfa_layout = blockscaled_utils.tile_atom_to_shape_SF(
    a.shape, self.sf_vec_size
)
sfa_tensor = cute.make_tensor(sfa.iterator, self.sfa_layout)
# ((Atom_N, Rest_N),(Atom_K, Rest_K),RestL)
self.sfb_layout = blockscaled_utils.tile_atom_to_shape_SF(
    b.shape, self.sf_vec_size
)
sfb_tensor = cute.make_tensor(sfb.iterator, self.sfb_layout)
```

![The interleaved 128 × 4 chunk of scale factors: rows 0, 32, 64 and 96 share a 16-byte line, then rows 1, 33, 65 and 97, and so on](nvfp-1/sf-chunk.svg)

The shared memory layouts come from `sm120_make_smem_layout_sfa` and `_sfb`. For the $128 \times 128 \times 128$ tile, one stage of SFA is $(((32, 4), 1), ((16, 4), 1, 2))$: one chunk of 128 rows, and two chunks of 4 scales along K, since 128 values along K need 8. The 128 rows are the 8 warps' share, 4 warps along M with 32 rows each.

The scale factors join A and B in the same pipeline stage and the same barrier, so the main loop still waits on one pipeline. They are partitioned for TMA like A and B, and `filter_zeros` drops the stride-0 mode, the 16 positions that share a scale, so TMA moves each scale once:

[`dense_blockscaled_gemm_persistent_cooperative.py`, lines 636–654](https://github.com/NVIDIA/cutlass/blob/c01754ffdfe8dfb16b5e26b73ffea8028f687a55/examples/python/CuTeDSL/cute/blackwell_geforce/kernel/blockscaled_gemm/dense_blockscaled_gemm_persistent_cooperative.py#L636-L654).

```py
tAsSFA, tAgSFA = cpasync.tma_partition(
    tma_atom_sfa,
    a_cta_crd,
    a_cta_layout,
    cute.group_modes(sSFA, 0, 2),
    cute.group_modes(gSFA_mkl, 0, 2),
)
tAsSFA = cute.filter_zeros(tAsSFA)
tAgSFA = cute.filter_zeros(tAgSFA)

tBsSFB, tBgSFB = cpasync.tma_partition(
    tma_atom_sfb,
    b_cta_crd,
    b_cta_layout,
    cute.group_modes(sSFB, 0, 2),
    cute.group_modes(gSFB_nkl, 0, 2),
)
tBsSFB = cute.filter_zeros(tBsSFB)
tBgSFB = cute.filter_zeros(tBgSFB)
```

and the stage's byte count includes them:

[`dense_blockscaled_gemm_persistent_cooperative.py`, lines 515–524](https://github.com/NVIDIA/cutlass/blob/c01754ffdfe8dfb16b5e26b73ffea8028f687a55/examples/python/CuTeDSL/cute/blackwell_geforce/kernel/blockscaled_gemm/dense_blockscaled_gemm_persistent_cooperative.py#L515-L524).

```py
a_smem_layout = cute.slice_(a_smem_layout_staged, (None, None, 0))
b_smem_layout = cute.slice_(b_smem_layout_staged, (None, None, 0))
sfa_smem_layout = cute.slice_(sfa_smem_layout_staged, (None, None, 0))
sfb_smem_layout = cute.slice_(sfb_smem_layout_staged, (None, None, 0))
tma_copy_bytes = (
    cute.size_in_bytes(self.a_dtype, a_smem_layout)
    + cute.size_in_bytes(self.b_dtype, b_smem_layout)
    + cute.size_in_bytes(self.sf_dtype, sfa_smem_layout)
    + cute.size_in_bytes(self.sf_dtype, sfb_smem_layout)
)
```

For this tile that is $8192 + 8192 + 1024 + 1024 = 18{,}432$ bytes a stage: $128 \times 128$ 4-bit values for each of A and B, and $128 \times 8$ one-byte scales for each of SFA and SFB.

The DMA warp then loads all four into the stage:

[`dense_blockscaled_gemm_persistent_cooperative.py`, lines 1143–1174](https://github.com/NVIDIA/cutlass/blob/c01754ffdfe8dfb16b5e26b73ffea8028f687a55/examples/python/CuTeDSL/cute/blackwell_geforce/kernel/blockscaled_gemm/dense_blockscaled_gemm_persistent_cooperative.py#L1143-L1174).

```py
cute.copy(
    tma_atom_a,
    tAgA_k,
    tAsA_pipe,
    tma_bar_ptr=mainloop_pipeline.producer_get_barrier(
        mainloop_producer_state
    ),
)
cute.copy(
    tma_atom_b,
    tBgB_k,
    tBsB_pipe,
    tma_bar_ptr=mainloop_pipeline.producer_get_barrier(
        mainloop_producer_state
    ),
)
cute.copy(
    tma_atom_sfa,
    tAgSFA_k,
    tAsSFA_pipe,
    tma_bar_ptr=mainloop_pipeline.producer_get_barrier(
        mainloop_producer_state
    ),
)
cute.copy(
    tma_atom_sfb,
    tBgSFB_k,
    tBsSFB_pipe,
    tma_bar_ptr=mainloop_pipeline.producer_get_barrier(
        mainloop_producer_state
    ),
)
```

### 6.3 From shared memory to registers

A and B still go through `ldmatrix`. The scale factors use a plain copy atom, `CopyUniversalOp`, with thread-value layouts built from the MMA by `get_layoutSFA_TV` and `get_layoutSFB_TV`. The copies' tile sizes come from the permutation's M, N and K:

[`dense_blockscaled_gemm_persistent_cooperative.py`, lines 718–737](https://github.com/NVIDIA/cutlass/blob/c01754ffdfe8dfb16b5e26b73ffea8028f687a55/examples/python/CuTeDSL/cute/blackwell_geforce/kernel/blockscaled_gemm/dense_blockscaled_gemm_persistent_cooperative.py#L718-L737).

```py
atom_copy_ldmatrix_SF = cute.make_copy_atom(
    cute.nvgpu.CopyUniversalOp(),
    self.sf_dtype,
)
smem_tiled_copy_SFA = cute.make_tiled_copy(
    atom_copy_ldmatrix_SF,
    sm120_utils.get_layoutSFA_TV(tiled_mma),
    (
        cute.size(tiled_mma.permutation_mnk[0]),
        cute.size(tiled_mma.permutation_mnk[2]),
    ),
)
smem_tiled_copy_SFB = cute.make_tiled_copy(
    atom_copy_ldmatrix_SF,
    sm120_utils.get_layoutSFB_TV(tiled_mma),
    (
        cute.size(tiled_mma.permutation_mnk[1]),
        cute.size(tiled_mma.permutation_mnk[2]),
    ),
)
```

Each thread's register fragments come from `partition_fragment_SFA` and `_SFB`:

[`dense_blockscaled_gemm_persistent_cooperative.py`, lines 662–666](https://github.com/NVIDIA/cutlass/blob/c01754ffdfe8dfb16b5e26b73ffea8028f687a55/examples/python/CuTeDSL/cute/blackwell_geforce/kernel/blockscaled_gemm/dense_blockscaled_gemm_persistent_cooperative.py#L662-L666).

```py
tCrSFA = sm120_utils.partition_fragment_SFA(sSFA[None, None, 0], thr_mma, tidx)
tCrSFB = sm120_utils.partition_fragment_SFB(sSFB[None, None, 0], thr_mma, tidx)
# Keep residual K modes nested to match the C++ SM120 block-scaled mainloop.
tCrSFA = cute.group_modes(tCrSFA, 2, cute.rank(tCrSFA))
tCrSFB = cute.group_modes(tCrSFB, 2, cute.rank(tCrSFB))
```

Per thread, the article gives the SFA fragment as $((16, 4), 2, 2) : ((0, 1), 4, 8)$: 4 scales, for 2 MMAs along M and 2 along K, 16 bytes in all. The SFB fragment is $((16, 4), (2, 4), 2) : ((0, 1), (16, 4), 32)$: 4 scales for 8 MMAs along N and 2 along K. These hold copies, as section 5 showed. Each SFA value is held by 2 lanes of its quad, each SFB value by all 4.

`filter_zeros` again drops the broadcast mode before the copy:

[`dense_blockscaled_gemm_persistent_cooperative.py`, lines 797–811](https://github.com/NVIDIA/cutlass/blob/c01754ffdfe8dfb16b5e26b73ffea8028f687a55/examples/python/CuTeDSL/cute/blackwell_geforce/kernel/blockscaled_gemm/dense_blockscaled_gemm_persistent_cooperative.py#L797-L811).

```py
tCsSFA_p_filtered = cute.filter_zeros(tCsSFA_p)
tCsSFB_p_filtered = cute.filter_zeros(tCsSFB_p)
tCrSFA_copy_view_filtered = cute.filter_zeros(tCrSFA_copy_view)
tCrSFB_copy_view_filtered = cute.filter_zeros(tCrSFB_copy_view)

cute.copy(
    smem_tiled_copy_SFA,
    tCsSFA_p_filtered[None, None, 0],
    tCrSFA_copy_view_filtered[None, None, 0],
)
cute.copy(
    smem_tiled_copy_SFB,
    tCsSFB_p_filtered[None, None, 0],
    tCrSFB_copy_view_filtered[None, None, 0],
)
```

### 6.4 The MMA

The main loop is the BF16 one, except that each operand goes to `cute.gemm` with its scales, A with SFA and B with SFB:

[`dense_blockscaled_gemm_persistent_cooperative.py`, lines 868–880](https://github.com/NVIDIA/cutlass/blob/c01754ffdfe8dfb16b5e26b73ffea8028f687a55/examples/python/CuTeDSL/cute/blackwell_geforce/kernel/blockscaled_gemm/dense_blockscaled_gemm_persistent_cooperative.py#L868-L880).

```py
cute.gemm(
    tiled_mma,
    accumulators,
    [
        tCrA[None, None, k_block_idx],
        tCrSFA[None, None, k_block_idx],
    ],
    [
        tCrB[None, None, k_block_idx],
        tCrSFB[None, None, k_block_idx],
    ],
    accumulators,
)
```

While one k-block's MMAs run, the warps copy the next k-block's A, B, SFA and SFB into registers. With a 128-wide K tile and a 64-wide instruction, that is 2 k-blocks per stage.

## 7. Performance: Colfax's results

Colfax compared their tutorial kernel with `torch.mm` in FP16, which calls cuBLAS, and with cuBLAS's own NVFP4 GEMM, on an RTX PRO 6000 Blackwell Server Edition with CUDA 13.2, not counting the time to quantise the inputs. The chip's dense peaks are 500 TFLOP/s for FP16 and 2000 for FP4, so 4 times is the ceiling. Their kernel reached about 3 times FP16 at most sizes, and about 60% of the FP4 peak at best. At $2048 \times 2048$ it did worse: $128 \times 128$ tiles make 256 CTAs on 188 SMs, 1.36 waves, so the second wave leaves most SMs idle. A later article turns to optimising it.

## 8. Summary

SM12x keeps Ampere's register-based `mma.sync` and adds 4-bit types with block scaling in hardware, TMA, register reallocation and CLC. NVFP4 is E2M1 values with a UE4M3 scale for every 16 along K. The one NVFP4 shape, $16 \times 8 \times 64$, takes its scales from the first one or two lanes of each quad, and CuTe's traits write down exactly which scale each lane supplies. An NVFP4 GEMM is a BF16 `mma.sync` GEMM with the scales loaded by TMA alongside A and B, copied to registers alongside them, and passed to `cute.gemm` with them.

The example code above is from NVIDIA's [CUTLASS](https://github.com/NVIDIA/cutlass), copyright (c) 2025 - 2026 NVIDIA CORPORATION & AFFILIATES, used under its [BSD-3-Clause licence](https://github.com/VerySmallBrain/llm-systems/blob/main/LICENSE-cutlass).
