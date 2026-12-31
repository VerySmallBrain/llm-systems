# Tensor trace

## Main Loop I, Tensor Construction Code, GMEM to SMEM (SFA)

### *sfa_ptr → sfa_tensor* → tma_tensor_sfa=mSFA_mkl → gSFA_mkl → tCgSFA → tAgSFA → tAgSFA_slice

```py
# sfa_ptr = pointer to the reordered SFA buffer in GMEM
sfa_layout = blockscaled_utils.tile_atom_to_shape_SF(
    a_tensor.shape,
    self.sf_vec_size,
)
sfa_tensor = cute.make_tensor(sfa_ptr, sfa_layout)
# BlockScaledBasicChunk := (Atom_M, Atom_K)
# Atom_M := (32, 4) : (16, 4)
# Atom_K := (sf_vec_size, 4) : (0, 1)
# sfa_tensor := ((Atom_M, Rest_M), (Atom_K, Rest_K), RestL)
# sfa_layout := ((Atom_M, Rest_M), (Atom_K, Rest_K), RestL)
```

### *sfa_smem_layout_staged → sfa_smem_layout* → tma_atom_sfa

```py
self.sfa_smem_layout_staged = blockscaled_utils.make_smem_layout_sfa(
    tiled_mma,         # one hardware tcgen05.mma atom + CTA participation
    self.mma_tiler,    # overall tiled-MMA M/N/K extent, determines how many
                       # MMA instruction positions occur along M and K
    self.sf_vec_size,  # subdivision of one MMA's K extent into scale-vector blocks
    self.num_ab_stage, # replication of the completed one-stage layout
)
# sfa_smem_layout_staged : (MMA, MMA_M, MMA_K, STAGE)
# MMA := ((Atom_Inst_M, Rest_M), (Atom_Inst_K, Rest_K))
# Atom_Inst_K is set by sf_vec_size
# Atom_Inst_M is the fixed 128-row SFA instruction-local extent

# TMA describes the destination layout of one SMEM pipeline stage
# Drop STAGE by selecting any representative stage (stage 0)
sfa_smem_layout = cute.slice_(
    self.sfa_smem_layout_staged,
    (None, None, None, 0)
)
# sfa_smem_layout = (MMA, MMA_M, MMA_K)

# Select the A-like GMEM -> SMEM TMA operation for SFA.
# The cluster/MMA CTA geometry determines whether this is an ordinary
# TMA load or a multicast TMA load
sfa_op = sm100_utils.cluster_shape_to_tma_atom_A(
    self.cluster_shape_mn,
    tiled_mma.thr_id,
)
```

### sfa_smem_layout_staged → *sfa_smem_layout → tma_atom_sfa*<br>*sfa_ptr → sfa_tensor → tma_tensor_sfa=mSFA_mkl* → gSFA_mkl → tCgSFA → tAgSFA → tAgSFA_slice

```py
tma_atom_sfa, tma_tensor_sfa = cute.nvgpu.make_tiled_tma_atom_A(
    sfa_op,
    sfa_tensor,
    sfa_smem_layout,
    self.mma_tiler,
    tiled_mma,
    self.cluster_layout_vmnk.shape,
    internal_type=cutlass.Int16,
)
# tma_atom_sfa: TMA copy atom / copy operation geometry
# tma_tensor_sfa: TMA and tcgen05.mma compatible GMEM tensor


# tma_tensor_sfa is passed directly into the device kernel:
self.kernel(
    ...,
    tma_atom_sfa,
    tma_tensor_sfa,
    ...,
)

# and received there as:
# def kernel(
#     ...,
#     tma_atom_sfa: cute.CopyAtom,
#     mSFA_mkl: cute.Tensor,
#     ...,
# )
# tma_tensor_sfa = mSFA_mkl = TMA and tcgen05.mma compatible GMEM tensor
```

### *sfa_smem_layout_staged → SharedStorage.sSFA → storage.sSFA → sSFA* → tAsSFA

```py
# Declare the aligned SFA storage field required for all pipeline stages.
# This defines the SharedStorage field; it does not allocate per-CTA SMEM yet.
sSFA: cute.struct.Align[
    cute.struct.MemRange[
        self.sf_dtype,
        cute.cosize(self.sfa_smem_layout_staged)
    ],
    self.buffer_align_bytes,
]


# Allocate this CTA's complete SharedStorage object in SMEM.
smem = utils.SmemAllocator()
storage = smem.allocate(self.shared_storage)


# storage.sSFA is now the allocated SFA storage region.
# Attach the staged SFA layout to that region.
sSFA = storage.sSFA.get_tensor(sfa_smem_layout_staged)
# sSFA : (MMA, MMA_M, MMA_K, STAGE)
```

### sfa_ptr → sfa_tensor → *tma_tensor_sfa=mSFA_mkl → gSFA_mkl → tCgSFA* → tAgSFA → tAgSFA_slice

```py
# The kernel first tiles the global tensor according to the mainloop MMA tiler:
gSFA_mkl = cute.local_tile(
    mSFA_mkl,
    cute.slice_(self.mma_tiler, (None, 0, None)),
    (None, None, None),
)
# gSFA_mkl : (bM, bK, RestM, RestK, RestL)


# Select this CTA's slice of the tiled MMA.
thr_mma = tiled_mma.get_slice(mma_tile_coord_v)
tCgSFA = thr_mma.partition_A(gSFA_mkl)
# tCgSFA : (MMA, MMA_M, MMA_K, RestM, RestK, RestL)
```

### sfa_ptr → sfa_tensor → tma_tensor_sfa=mSFA_mkl → gSFA_mkl → *tCgSFA → tAgSFA → tAgSFA_slice*<br>sfa_smem_layout_staged → SharedStorage.sSFA → storage.sSFA → *sSFA → tAsSFA*

```py
# Construct the CTA layout used by the A/SFA TMA partition
a_cta_layout = cute.make_layout(
    cute.slice_(cluster_layout_vmnk, (0, 0, None, 0)).shape
)
# SFA follows the same cluster/TMA participation layout as A.
sfa_cta_layout = a_cta_layout


# group_modes(sSFA, 0, 3) : ((MMA, MMA_M, MMA_K), STAGE)
# group_modes(tCgSFA, 0, 3) : ((MMA, MMA_M, MMA_K), RestM, RestK, RestL)
# tAsSFA: ((atom_v, rest_v), STAGE)                SMEM destination view
# tAgSFA: ((atom_v, rest_v), RestM, RestK, RestL)  GMEM source view
tAsSFA, tAgSFA = cute.nvgpu.cpasync.tma_partition(
    tma_atom_sfa,
    block_in_cluster_coord_vmnk[2],
    sfa_cta_layout,
    cute.group_modes(sSFA, 0, 3),
    cute.group_modes(tCgSFA, 0, 3),
)


tAsSFA = cute.filter_zeros(tAsSFA)
tAgSFA = cute.filter_zeros(tAgSFA)


# RestK is deliberately retained because the producer loop traverses all
# K tiles for the current (M, N, L) work tile.
tAgSFA_slice = tAgSFA[
    (None,
     mma_tile_coord_mnl[0],
     None,
     mma_tile_coord_mnl[2])
]
# tAgSFA_slice : ((atom_v, rest_v), RestK)
```

### *tAgSFA_slice, tAsSFA → cute.copy()*

```py
cute.copy(
    tma_atom_sfa,
    tAgSFA_slice[(None, ab_producer_state.count)],
    tAsSFA[(None, ab_producer_state.index)],
    tma_bar_ptr=
        ab_pipeline.producer_get_barrier(ab_producer_state),
    mcast_mask=sfa_full_mcast_mask,
)
# ab_producer_state.count
#     logical K-tile number
#     → selects RestK in GMEM

# ab_producer_state.index
#     physical circular-buffer stage
#     → selects STAGE in SMEM

# tAgSFA_slice[(None, ab_producer_state.count)] : ((atom_v, rest_v))
# GMEM source for the current logical K tile

# tAsSFA[(None, ab_producer_state.index)] : ((atom_v, rest_v))
# SMEM destination for the current physical pipeline stage
```

## Main Loop I, Tensor Trace, GMEM to SMEM (SFA)

```py
cute.copy(
    tma_atom_sfa,
    tAgSFA_slice[(None, ab_producer_state.count)],
    tAsSFA[(None, ab_producer_state.index)],
    tma_bar_ptr=ab_pipeline.producer_get_barrier(ab_producer_state),
    mcast_mask=sfa_full_mcast_mask,
)
```

In the tables below, the left column holds everything about the shape of a tensor: its name, the call that forms it after `=`, its layout after `:=`, what its dimensions are made of, and a suggested rename after `→`. Not every row needs all of them. Every description follows the same order: which memory it is in and which tensor it is a view of, how it was formed, and what it is used for. The row above is normally the tensor it was made from.

### sfa_ptr → sfa_tensor → tma_tensor_sfa → mSFA_mkl → gSFA_mkl → tCgSFA → tAgSFA → tAgSFA_slice

:::{table}
:widths: 48 52
:class: tensor-table

| Tensor name := layout → suggested rename | Description |
|---|---|
| `sfa_ptr` | GMEM pointer to the reordered SFA buffer. |
| `sfa_tensor`<br>`:= ((Atom_M, Rest_M), (Atom_K, Rest_K), RestL)`<br>`BlockScaledBasicChunk := (Atom_M, Atom_K)`<br>`Atom_M := (32, 4) : (16, 4)`<br>`Atom_K := (sf_vec_size, 4) : (0, 1)` | GMEM tensor of SFA. Made from `sfa_ptr` and `sfa_layout` by `make_tensor()`. |
| `tma_tensor_sfa` | GMEM view of `sfa_tensor`, TMA-compatible. Made by `make_tiled_tma_atom_A()`, together with `tma_atom_sfa`. |
| `mSFA_mkl` | The same view as `tma_tensor_sfa`, under its name inside the kernel. |
| `gSFA_mkl`<br>`:= (bM, bK, RestM, RestK, RestL)`<br>`RestM`, `RestK` and `RestL` are the remaining M, K and batch tile coordinates<br>`bM × bK` is not the number of SFs, due to aliasing<br>→ `bMbK_gSFA` | GMEM view of `mSFA_mkl`. Tiled by `local_tile()` into `bM × bK` regions of A. In 2-CTA mode the pair shares one region. |
| `tCgSFA`<br>`:= (MMA, MMA_M, MMA_K, RestM, RestK, RestL)`<br>→ `tMMA_gSFA` | GMEM view of `gSFA_mkl`. Partitioned by `thr_mma.partition_A()` according to the `tcgen05.mma` atom. In 2-CTA mode this keeps only this CTA's half of `bM`. |
| `tAgSFA`<br>`:= ((atom_v, rest_v), RestM, RestK, RestL)`<br>→ `tTMA_gSFA` | GMEM view of `tCgSFA`. Partitioned by `tma_partition()` according to the TMA copy atom and this CTA's cluster coordinate. Then filtered by `filter_zeros()`. |
| `tAgSFA_slice`<br>`:= ((atom_v, rest_v), RestK)`<br>→ `tTMA_gSFA_slice` | GMEM view of `tAgSFA`. Selected by the M and L of `mma_tile_coord_mnl`. These are the SFs for the A input of the current output tile, across all of K. |
| `tAgSFA_slice[(None, ab_producer_state.count)]`<br>`:= ((atom_v, rest_v))` | GMEM view of `tAgSFA_slice`. Selected by `ab_producer_state.count`, the current logical K tile. **Source of the copy.** |
:::

### sfa_smem_layout_staged → SharedStorage.sSFA → storage.sSFA → sSFA → tAsSFA

:::{table}
:widths: 48 52
:class: tensor-table

| Tensor name := layout → suggested rename | Description |
|---|---|
| `sfa_smem_layout_staged`<br>`:= (MMA, MMA_M, MMA_K, STAGE)`<br>`MMA := ((Atom_Inst_M, Rest_M), (Atom_Inst_K, Rest_K))`<br>`Atom_Inst_K` is set by `sf_vec_size`<br>`Atom_Inst_M` is the fixed 128-row M extent introduced by the SFA layout helper<br>`STAGE` provides the AB circular-buffer replication | SMEM layout of SFA for every stage. Made by `make_smem_layout_sfa()`. |
| `SharedStorage.sSFA`<br>`= MemRange[sf_dtype, cosize(sfa_smem_layout_staged)]` | Aligned SMEM field declared for SFA, sized for every stage. Made by `MemRange[]`. Not yet a tensor view. |
| `storage.sSFA` | SMEM storage of that field in this CTA. Made by `smem.allocate()`. Not yet a tensor view. |
| `sSFA`<br>`:= (MMA, MMA_M, MMA_K, STAGE)` | SMEM tensor of SFA. Made from `storage.sSFA` and `sfa_smem_layout_staged` by `get_tensor()`. Already organized in MMA-compatible geometry, although it was not produced by `partition_A()`. |
| `tAsSFA`<br>`:= ((atom_v, rest_v), STAGE)`<br>→ `tTMA_sSFA` | SMEM view of `sSFA`. Partitioned by `tma_partition()` according to the TMA copy atom and this CTA's cluster coordinate. Then filtered by `filter_zeros()`. |
| `tAsSFA[(None, ab_producer_state.index)]`<br>`:= ((atom_v, rest_v))` | SMEM view of `tAsSFA`. Selected by `ab_producer_state.index`, the current physical pipeline stage. **Destination of the copy.** |
:::

### A, B and SFB, beside SFA

SFA stands for all four inputs here. A, B and SFB take the same route from global to shared memory, under their own names, such as `gA_mkl`, `gB_nkl` and `gSFB_nkl`. Only the scale tensors have repeated dimensions, so only they go through `filter_zeros()`. From shared memory the routes part: the multiply reads A and B there, while SFA and SFB are first copied to tensor memory. This is where they differ:

| Input | Cut by | Rows each CTA keeps | What one CTA's stage holds | Tile picked by |
|---|---|---|---|---|
| A | `tiled_mma` | 128 | 32,768 values, 16,384 bytes | M |
| SFA | `tiled_mma` | 128 | 2,048 scales, 2,048 bytes | M |
| B | `tiled_mma` | 64 | 16,384 values, 8,192 bytes | N |
| SFB | `tiled_mma_sfb` | 128 | 2,048 scales, 2,048 bytes | N, halved for a 64-wide tile |

`tiled_mma_sfb` is a second tiled MMA that the kernel makes only for SFB. It describes a multiply done by one CTA, with N rounded up to a multiple of 128. Cutting by it leaves each CTA with all 128 rows, where `tiled_mma` would leave it with half. It only describes how SFB is laid out. The multiply itself still uses `tiled_mma`.

The table says what a stage holds, not what a CTA loads. For A, SFA and B that is the same. For SFB each CTA loads only half, 1,024 bytes, and the other half comes from its partner.

:::{admonition} Mix-up
:class: mixup

**First version:** The table had a column called "One stage", with "2,048 scales, 2,048 bytes" for SFB. It read as if each CTA loads that much.

**Corrected:** Each CTA holds 2,048 bytes of SFB and loads 1,024 of them.

**The trap:** What a CTA has in its memory and what it loaded are the same only without multicast.
:::

### Where a CTA is in its cluster

The cluster coordinate in the tables above has four parts, (V, M, N, K). V is the CTA's place in its pair. M and N are the pair's place in the cluster. K is always 0: a cluster isn't split along K, and the K steps are a loop inside each CTA. In a 2 × 1 cluster the two CTAs are (0, 0, 0, 0) and (1, 0, 0, 0). Take CTAs with the same V. Those that differ only in N share a tile of A and of SFA, and those that differ only in M share a tile of B.

SFB has a layout of its own, `cluster_layout_sfb_vmnk`, made for multiplies of one CTA. In it the same two CTAs are (0, 0, 0, 0) and (0, 1, 0, 0). They differ in M, so they count as sharing a tile. That is why SFB is multicast inside a pair and B isn't.

## Main Loop II, Tensor Trace, SMEM to TMEM (SFA)

```py
cute.copy(
    tiled_copy_s2t_sfa,
    tCsSFA_compact_s2t_staged,
    tCtSFA_compact_s2t,
)
```

### sSFA → tCsSFA_compact → tCsSFA_compact_s2t_ → tCsSFA_compact_s2t → tCsSFA_compact_s2t_staged

:::{table}
:widths: 48 52
:class: tensor-table

| Tensor name := layout | Description |
|---|---|
| `sSFA`<br>`:= (MMA, MMA_M, MMA_K, STAGE)` | SMEM tensor of SFA. Filled by Main Loop I. Already organized in the `tcgen05.mma`-compatible geometry inherited from `sfa_smem_layout_staged`. |
| `tCsSFA_compact`<br>`= filter_zeros(sSFA)`<br>`:= (MMA, MMA_M, MMA_K, STAGE)` | SMEM view of `sSFA`. Filtered by `filter_zeros()`, which removes zero-stride / aliased modes before the `tcgen05.cp` partition. |
| `tCsSFA_compact_s2t_`<br>`:= ((ATOM_V, REST_V), Rest_Tiler, MMA_M, MMA_K, STAGE)` | SMEM view of `tCsSFA_compact`. Partitioned by `thr_copy_s2t.partition_S()` according to the `tcgen05.cp` atom. This is the raw source partition, before it is put in descriptor form. |
| `tCsSFA_compact_s2t`<br>`:= ((ATOM_V, REST_V), Rest_Tiler, MMA_M, MMA_K, STAGE)` | SMEM view of `tCsSFA_compact_s2t_`. Made by `get_s2t_smem_desc_tensor()`. Same logical partition, but represented in the descriptor form required by `tcgen05.cp`. |
| `tCsSFA_compact_s2t_staged`<br>`:= ((ATOM_V, REST_V), Rest_Tiler, MMA_M, MMA_K)` | SMEM view of `tCsSFA_compact_s2t`. Selected by `ab_consumer_state.index`, the current physical pipeline stage. **Source of the copy.** |
:::

### tCtSFA_layout → tCtSFA → tCtSFA_compact → tCtSFA_compact_s2t

:::{table}
:widths: 48 52
:class: tensor-table

| Tensor name := layout | Description |
|---|---|
| `tCtSFA_layout`<br>`:= (MMA, MMA_M, MMA_K)` | TMEM layout of SFA, `tcgen05.mma`-compatible. Made by `make_tmem_layout_sfa()` from `tiled_mma`, `mma_tiler`, `sf_vec_size` and the single-stage SFA SMEM layout. Defines how SFA will reside in TMEM. |
| `tCtSFA`<br>`:= (MMA, MMA_M, MMA_K)` | TMEM tensor of SFA. Made from `sfa_tmem_ptr` and `tCtSFA_layout` by `make_tensor()`. This is what `tcgen05.mma` will subsequently consume. |
| `tCtSFA_compact`<br>`:= (MMA, MMA_M, MMA_K)` | TMEM view of `tCtSFA`. Filtered by `filter_zeros()`, which removes zero-stride / aliased modes before the `tcgen05.cp` partition. |
| `tCtSFA_compact_s2t`<br>`:= ((ATOM_V, REST_V), Rest_Tiler, MMA_M, MMA_K)` | TMEM view of `tCtSFA_compact`. Partitioned by `thr_copy_s2t.partition_D()` according to the `tcgen05.cp` atom. **Destination of the copy.** |
:::

## Main Loop III, Tensor Trace, the multiply

```py
cute.gemm(
    tiled_mma,
    tCtAcc,
    tCrA[kblock_coord],
    tCrB[kblock_coord],
    tCtAcc,
)
```

### sA → tCrA → tCrA[kblock_coord]

:::{table}
:widths: 48 52
:class: tensor-table

| Tensor name := layout | Description |
|---|---|
| `sA`<br>`:= (MMA, MMA_M, MMA_K, STAGE)` | SMEM tensor of A. Filled by Main Loop I, the same way as `sSFA`. |
| `tCrA`<br>`= tiled_mma.make_fragment_A(sA)`<br>`:= (MMA, MMA_M, MMA_K, STAGE)`<br>`MMA_K` has four positions, each 64 wide | SMEM view of `sA`. Partitioned by `tiled_mma.make_fragment_A()` according to the `tcgen05.mma` atom. |
| `tCrA[kblock_coord]`<br>`kblock_coord = (None, None, kblock_idx, ab_consumer_state.index)`<br>`:= (MMA, MMA_M)` | SMEM view of `tCrA`. Selected by `kblock_idx`, the current 64-wide slice of K, and by the current physical pipeline stage. **Source of the multiply.** |
| `tCrB`<br>`= tiled_mma.make_fragment_B(sB)`<br>`:= (MMA, MMA_N, MMA_K, STAGE)` | The same as `tCrA`, for B. |
:::

### tCtAcc_base → tCtAcc, with the scale pointers tCtSFA and tCtSFB_mma

The kernel selects the accumulator once for this output tile, before the K loop. For each K step, it copies the scales from the current AB stage into TMEM. Within that step, each multiply selects a 64-wide slice of A and B and installs the matching scale pointers on the MMA as fields. The scale pointers are not inputs to `tCtAcc`. Each multiply writes to the accumulator selected at the start.

:::{table}
:widths: 48 52
:class: tensor-table

| Tensor name := layout | Description |
|---|---|
| `tCtSFA[sf_kblock_coord].iterator`<br>`sf_kblock_coord = (None, None, kblock_idx)` | TMEM pointer to the scale factors of that slice of K. Selected by `kblock_idx`. Handed to the multiply through `Field.SFA`. |
| `tCtSFB_mma`<br>`:= (MMA, MMA_N, MMA_K)` | TMEM view of the same SFB data as `tCtSFB`. For a tile 64 or 192 wide, odd tiles start two columns later. Its pointer goes in through `Field.SFB`. |
| `tCtAcc`<br>`= tCtAcc_base[(None, None, None, acc_stage_index)]`<br>`:= (MMA, MMA_M, MMA_N)` | TMEM view of `tCtAcc_base`. Selected by `acc_stage_index`, the current accumulator stage. **Destination of the multiply.** |
:::

### What one multiply uses

| Input | What picks it | When it changes |
|---|---|---|
| `tCtAcc` | `acc_stage_index` | once per output tile |
| `tCrA`, `tCrB` | `ab_consumer_state.index` for the stage, `kblock_idx` for the slice | stage every K step, slice every multiply |
| SFA, SFB | `kblock_idx`, among the columns filled for this K step | columns refilled every K step, pointer moved every multiply |
| `ACCUMULATE` | off for the first multiply of the tile, then on | reset at the next tile |

The `r` in `tCrA` can mislead. The multiply reads A and B from shared memory through descriptors. Making the fragment doesn't load them into registers.

### Why SFB sometimes starts two columns later

SFB always comes in groups of 128 rows of B. A 64-wide tile is half a group, so two neighbouring tiles share one, and the odd tile starts 64 rows in.

A 192-wide tile is one and a half groups. Tile 0 uses groups 0 and 1, tile 1 uses groups 1 and 2, and tile 1 again starts 64 rows into its first group.

In tensor memory every 32 rows take one column, so 64 rows are two columns. The 128-wide and 256-wide tiles always start at a group, so they need no shift.

## Epilogue I, Tensor Trace, TMEM to RMEM

### tcgen05.ld copy operation

```py
cute.copy(tiled_copy_t2r, tTR_tAcc_mn, tTR_rAcc)
```

### (tCtAcc_fake, acc_tmem_ptr) → tCtAcc_base → tAcc_epi → tTR_tAcc_base → tTR_tAcc → tTR_tAcc_mn

:::{table}
:widths: 48 52
:class: tensor-table

| Tensor name := layout | Description |
|---|---|
| `tCtAcc_fake`<br>`:= (MMA, MMA_M, MMA_N, STAGE)` | Placeholder tensor for the accumulator. Made by `tiled_mma.make_fragment_C()` according to the `tcgen05.mma` atom. Only its layout is used. |
| `acc_tmem_ptr` | Base TMEM pointer to this CTA's allocated region. Made by `tmem.retrieve_ptr(acc_dtype)`, so it is read as `acc_dtype`. The backing address of the accumulator tensor. |
| `tCtAcc_base`<br>`:= (MMA, MMA_M, MMA_N, STAGE)` | TMEM tensor of the accumulator. Made from `acc_tmem_ptr` and the layout of `tCtAcc_fake` by `make_tensor()`. In `tcgen05.mma`-compatible geometry. |
| `tAcc_epi`<br>`:= (EPI_TILE_M, EPI_TILE_N, EPI_M, EPI_N, STAGE)`<br>`EPI_M` and `EPI_N` say which subtile | TMEM view of `tCtAcc_base`. Tiled by `flat_divide()` into `epi_tile` subtiles. |
| `tTR_tAcc_base`<br>`:= (T2R, T2R_M, T2R_N, EPI_M, EPI_N, STAGE)` | TMEM view of `tAcc_epi`. Partitioned by `thr_copy_t2r.partition_S()` according to the `tcgen05.ld` atom. |
| `tTR_tAcc`<br>`:= (T2R, T2R_M, T2R_N, EPI_M, EPI_N)` | TMEM view of `tTR_tAcc_base`. Selected by `acc_stage_index`, the current accumulator stage. |
| `tTR_tAcc`<br>`= group_modes(tTR_tAcc, 3, cute.rank(tTR_tAcc))`<br>`:= (T2R, T2R_M, T2R_N, EPI_MN)` | TMEM view of the row above, reassigned to the same name. Grouped by `group_modes()`, which linearizes `EPI_M` and `EPI_N` so the epilogue loop can use one index, `real_subtile_idx`. |
| `tTR_tAcc_mn`<br>`:= (T2R, T2R_M, T2R_N)` | TMEM view of `tTR_tAcc`. Selected by `real_subtile_idx`, the current epilogue subtile. **Source of the copy.** |
:::

### c_ptr → c_tensor → tma_tensor_c → mC_mnl → gC_mnl → tCgC → gC_mnl_epi → tTR_gC → tTR_rAcc

:::{table}
:widths: 48 52
:class: tensor-table

| Tensor name := layout → suggested rename | Description |
|---|---|
| `c_ptr` | GMEM pointer to C. |
| `c_tensor` | GMEM tensor of C. Made from `c_ptr` and the problem's `(M,N,L)` layout by `make_tensor()`. |
| `tma_tensor_c` | GMEM view of `c_tensor`, TMA-compatible. Made by `make_tiled_tma_atom()`, together with `tma_atom_c`. |
| `mC_mnl` | The same view as `tma_tensor_c`, under its name inside the kernel. |
| `gC_mnl`<br>`:= (bM, bN, RestM, RestN, RestL)`<br>`RestM`, `RestN` and `RestL` are the remaining M, N and batch tile coordinates | GMEM view of `mC_mnl`. Tiled by `local_tile()` into `bM × bN` output tiles. In 2-CTA mode the pair shares one tile. |
| `tCgC`<br>`:= (MMA, MMA_M, MMA_N, RestM, RestN, RestL)`<br>→ `tMMA_gC` | GMEM view of `gC_mnl`. Partitioned by `thr_mma.partition_C()` according to the `tcgen05.mma` atom. In 2-CTA mode this keeps only this CTA's half of `bM`. |
| `gC_mnl_epi`<br>`:= (EPI_TILE_M, EPI_TILE_N, EPI_M, EPI_N, RestM, RestN, RestL)`<br>`EPI_M` and `EPI_N` say which subtile | GMEM view of `tCgC`. Tiled by `flat_divide()` into `epi_tile` subtiles. |
| `tTR_gC`<br>`:= (T2R, T2R_M, T2R_N, EPI_M, EPI_N, RestM, RestN, RestL)` | GMEM view of `gC_mnl_epi`. Partitioned by `thr_copy_t2r.partition_D()` according to the `tcgen05.ld` atom. Only its shape is used, to construct the register allocation. |
| `tTR_rAcc`<br>`:= (T2R, T2R_M, T2R_N)` | RMEM tensor of the accumulator, one fragment per thread, in `acc_dtype`. Made from the shape of `tTR_gC` by `make_rmem_tensor()`. **Destination of the copy.** |
:::

## Epilogue II, Tensor Trace, RMEM to SMEM

```py
cute.copy(
    tiled_copy_r2s,
    tRS_rC,
    tRS_sC[(None, None, None, c_buffer)],
)
```

### (tTR_rAcc → acc_vec, tTR_rC) → tRS_rC

:::{table}
:widths: 48 52
:class: tensor-table

| Tensor name := layout | Description |
|---|---|
| `tTR_rAcc`<br>`:= (T2R, T2R_M, T2R_N)` | RMEM tensor of the accumulator, one fragment per thread, in `acc_dtype`. Filled by Epilogue I. |
| `acc_vec = tiled_copy_r2s.retile(tTR_rAcc).load()`<br>`acc_vec = epilogue_op(acc_vec.to(c_dtype))` | Values, rather than another tensor view. Loaded from a retiled view of `tTR_rAcc`, converted to `c_dtype` and passed through `epilogue_op()`. |
| `tTR_rC`<br>`= make_rmem_tensor(tTR_rAcc.shape, c_dtype)`<br>`:= (T2R, T2R_M, T2R_N)` | RMEM tensor of C, one fragment per thread, in `c_dtype`. Made from the shape of `tTR_rAcc` by `make_rmem_tensor()`. It is a second register tensor, separate from `tTR_rAcc`, that holds the converted C values for the RMEM → SMEM copy. |
| `tRS_rC`<br>`= tiled_copy_r2s.retile(tTR_rC)`<br>`:= (R2S, R2S_M, R2S_N)` | RMEM view of `tTR_rC`. Partitioned by `tiled_copy_r2s.retile()` according to the register → SMEM copy atom. **Source of the copy.** |
| `tRS_rC.store(acc_vec)` | Stores the converted values in `tRS_rC`, before the copy. |
:::

### c_smem_layout_staged → SharedStorage.sC → storage.sC → sC → tRS_sC

:::{table}
:widths: 48 52
:class: tensor-table

| Tensor name := layout | Description |
|---|---|
| `c_smem_layout_staged`<br>`:= (EPI_TILE_M, EPI_TILE_N, PIPE_D)`<br>`PIPE_D` is the physical C epilogue circular-buffer stage dimension | SMEM layout of C for every stage. Made by `make_smem_layout_epi()`. It has two parts: `.outer` is the layout and `.inner` is the swizzle. |
| `SharedStorage.sC`<br>`= MemRange[c_dtype, cosize(c_smem_layout_staged.outer)]` | Aligned SMEM field declared for C, sized for every stage. Made by `MemRange[]`. Not yet a tensor view. |
| `storage.sC` | SMEM storage of that field in this CTA. Made by `smem.allocate()`. Not yet a tensor view. |
| `sC`<br>`:= (EPI_TILE_M, EPI_TILE_N, PIPE_D)` | SMEM tensor of C. Made from `storage.sC`, `.outer` and `.inner` by `get_tensor()`. One `PIPE_D` stage stores one `epi_tile`, while the CTA's portion of the completed output tile is traversed as successive epilogue subtiles. |
| `tRS_sC`<br>`:= (R2S, R2S_M, R2S_N, PIPE_D)` | SMEM view of `sC`. Partitioned by `thr_copy_r2s.partition_D()` according to the register → SMEM copy atom. It identifies the portions of `sC` written by each thread. |
| `tRS_sC[(None, None, None, c_buffer)]`<br>`:= (R2S, R2S_M, R2S_N)` | SMEM view of `tRS_sC`. Selected by `c_buffer`, the current physical C pipeline stage. **Destination of the copy.** |
:::

## Epilogue III, Tensor Trace, SMEM to GMEM

```py
cute.copy(
    tma_atom_c,
    bSG_sC[(None, c_buffer)],
    bSG_gC[(None, real_subtile_idx)],
)
```

### c_smem_layout_staged → SharedStorage.sC → storage.sC → sC → sC_for_tma_partition → bSG_sC

:::{table}
:widths: 48 52
:class: tensor-table

| Tensor name := layout | Description |
|---|---|
| `c_smem_layout_staged` → `SharedStorage.sC` → `storage.sC` | Same as Epilogue II. |
| `sC`<br>`:= (EPI_TILE_M, EPI_TILE_N, PIPE_D)` | Same as Epilogue II. |
| `sC_for_tma_partition`<br>`= group_modes(sC, 0, 2)`<br>`:= ((EPI_TILE_M, EPI_TILE_N), PIPE_D)` | SMEM view of `sC`. Grouped by `group_modes()`, which joins the two dimensions of one epilogue tile and keeps the stage. This is the value domain expected by the TMA partition. |
| `bSG_sC`<br>`:= ((ATOM_V, REST_V), PIPE_D)` | SMEM view of `sC_for_tma_partition`. Partitioned by `tma_partition()` according to the TMA copy atom.<br>`tRS_sC` and `bSG_sC` are two differently partitioned views of the same physical `sC` allocation. |
| `bSG_sC[(None, c_buffer)]`<br>`:= ((ATOM_V, REST_V))` | SMEM view of `bSG_sC`. Selected by `c_buffer`, the current physical C pipeline stage. **Source of the copy.** |
:::

### c_ptr → c_tensor → tma_tensor_c → mC_mnl → gC_mnl → tCgC → gC_epi → gC_for_tma_partition → bSG_gC_partitioned → bSG_gC

:::{table}
:widths: 48 52
:class: tensor-table

| Tensor name := layout | Description |
|---|---|
| `c_ptr` → `c_tensor` → `tma_tensor_c` → `mC_mnl` | Same as Epilogue I. |
| `gC_mnl`<br>`:= (bM, bN, RestM, RestN, RestL)` | Same as Epilogue I. |
| `tCgC`<br>`:= (MMA, MMA_M, MMA_N, RestM, RestN, RestL)`<br>→ `tMMA_gC` | Same as Epilogue I. |
| `gC_epi`<br>`:= (EPI_TILE_M, EPI_TILE_N, EPI_M, EPI_N, RestM, RestN, RestL)`<br>`EPI_M` and `EPI_N` say which subtile | GMEM view of `tCgC`. Tiled by `flat_divide()` into `epi_tile` subtiles.<br>`gC_mnl_epi` and `gC_epi` are independently constructed but represent equivalent C geometry for their respective helper paths. Neither allocates new storage, and neither is derived sequentially from the other. |
| `gC_for_tma_partition`<br>`= group_modes(gC_epi, 0, 2)`<br>`:= ((EPI_TILE_M, EPI_TILE_N), EPI_M, EPI_N, RestM, RestN, RestL)` | GMEM view of `gC_epi`. Grouped by `group_modes()`, which joins the two dimensions of one epilogue tile. This is the value domain expected by the TMA partition. |
| `bSG_gC_partitioned`<br>`:= ((ATOM_V, REST_V), EPI_M, EPI_N, RestM, RestN, RestL)` | GMEM view of `gC_for_tma_partition`. Partitioned by `tma_partition()` according to the TMA copy atom. It still retains the epilogue-subtile and work-tile coordinates. |
| `bSG_gC`<br>`:= ((ATOM_V, REST_V), EPI_M, EPI_N)` | GMEM view of `bSG_gC_partitioned`. Selected by `mma_tile_coord_mnl`, which fixes `RestM`, `RestN` and `RestL`. This is the current output work tile. In 2-CTA mode it is only this CTA's half. |
| `bSG_gC`<br>`= group_modes(bSG_gC, 1, cute.rank(bSG_gC))`<br>`:= ((ATOM_V, REST_V), EPI_MN)` | GMEM view of the row above, reassigned to the same name. Grouped by `group_modes()`, which linearizes `EPI_M` and `EPI_N` so the epilogue loop can use one index, `real_subtile_idx`. |
| `bSG_gC[(None, real_subtile_idx)]`<br>`:= ((ATOM_V, REST_V))` | GMEM view of `bSG_gC`. Selected by `real_subtile_idx`, the current epilogue subtile. **Destination of the copy.** |
:::

## **Analysis of Tensor Naming**

In the GMEM → SMEM TMA copy path, the `tC` prefix is indicative of partitioning according to the `tcgen05.mma` atom. `gSFA_mkl` is partitioned by `thr_mma.partition_A()`, yielding `tCgSFA := (MMA, MMA_M, MMA_K, RestM, RestK, RestL)`. The `tA` prefix, by contrast, is indicative of partitioning according to the TMA copy atom. `tCgSFA` is subsequently partitioned by `tma_partition()`, yielding `tAgSFA := ((atom_v, rest_v), RestM, RestK, RestL)`.

In the SMEM → TMEM copy path, however, this convention becomes less consistent. `sSFA` has the layout `sSFA := (MMA, MMA_M, MMA_K, STAGE)`. According to the convention above, this layout reflects organization according to the `tcgen05.mma` geometry and would therefore appear to justify a `tC`-prefixed name. Strangely, the intermediate name `tCsSFA` is not used. Instead, the code proceeds directly to `tCsSFA_compact`, after filtering out zero-stride modes, at which point the name once again explicitly reflects the `tC` convention.

`tCsSFA_compact` is then partitioned by `thr_copy_s2t.partition_S(tCsSF_compact)` to produce `tCsSF_compact_s2t_ := ((ATOM_V, REST_V), Rest_Tiler, MMA_M, MMA_K, STAGE)`. The name changes from `SFA` to `SF` here because SFA and SFB go through the same helper, `mainloop_s2t_copy_and_partition()`, which calls its input `sSF`. When the helper is called for SFA, `tCsSF_compact` is `tCsSFA_compact`, and the caller names the descriptor it gets back `tCsSFA_compact_s2t`. Previously, the tensor prefix generally changed to reflect the atom or operation according to which the tensor had been partitioned. For example, the `tC` prefix corresponds to the `tcgen05.mma` organization represented by modes such as `MMA`, `MMA_M`, and `MMA_K`, while the `tA` prefix corresponds to partitioning by the TMA copy atom. Here, however, the new leading modes `ATOM_V`, `REST_V`, and `Rest_Tiler` indicate that the tensor has been repartitioned according to the `tcgen05.cp` copy operation, yet the `tC` prefix is retained. Rather than replacing the prefix to reflect this new partitioning operation, the code appends the `_s2t` suffix.

The layout-mode names themselves remain much more systematic than the tensor names. In particular, `MMA`, `MMA_M`, and `MMA_K` indicate organization according to the `tcgen05.mma` operation. Lower-case `atom_v` and `rest_v` indicate partitioning according to the TMA copy atom. In the mainloop, upper-case `ATOM_V`, `REST_V`, and `Rest_Tiler` indicate partitioning according to the `tcgen05.cp` copy operation. The capitals alone are not enough, however: in the epilogue, `bSG_sC` and `bSG_gC` also use `ATOM_V` and `REST_V`, although they are partitioned according to the TMA copy atom. Only `Rest_Tiler` is specific to `tcgen05.cp`. Every `tcgen05.cp` layout here has it, so where it is missing, the layout belongs to another operation. Later in the code, `T2R` and `T2R_M` indicate partitioning associated with the `tcgen05.ld` copy operation.

One possible alternative naming pattern considered was `tGS_gSFA`, where `GS` denotes the GMEM → SMEM transfer. However, encoding the transfer direction is somewhat redundant: in a name such as `gSFA`, the source memory space is already known to be GMEM, while identifying the partitioning atom directly resolves how that tensor is intended to participate in the transfer. More importantly, a directional convention does not generalize to intermediate tensors such as `tCgSFA`, which are not constructed as the final source or destination of a memory transfer. `tCgSFA` is partitioned according to the `tcgen05.mma` atom, and that partitioning operation is not itself directional. For this reason, encoding the partitioning atom or operation in the tensor name is more general than encoding the transfer direction.

Only the mainloop tensor names are analysed in depth here. Extending the same analysis to the epilogue would expose further inconsistencies and, while potentially insightful and educational, would require a level of detail beyond the scope of this discussion.
