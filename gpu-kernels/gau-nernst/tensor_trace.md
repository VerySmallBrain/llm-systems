# Tensor trace

This page follows the tensors of NVIDIA's `dense_gemm_persistent.py`: A and B from global to shared memory, the multiply from shared into tensor memory, and C out again through the epilogue. A is traced in full, with B beside it. The shapes are for NVIDIA's example settings: a 256 × 128 tile over a pair of CTAs, `bK` = 64, FP16. They come from running the file's own tensor code, for one CTA of the pair.

The names say two things. The small letter just before the last capital is the memory: `g` for global, `s` for shared, `t` for tensor memory, `r` for registers. In `tCrA` and `tCrB` the `r` stands for descriptors instead, because the multiply never brings A or B into registers. The letters in front say what the tensor was cut up for: `tC` for the `tcgen05.mma` instruction, `tA` and `tB` for the TMA copies of A and B. So `tCgA` is A in global memory, cut up for the multiply, and `tAgA` is the same data, cut up for its TMA copy.

## Main loop I: A and B from global to shared memory

### Two objects everything is cut by: the tiled MMA and the cluster

Almost every tensor on this page is partitioned by one of two objects, so they come first. The first describes the multiply:

[`dense_gemm_persistent.py`, lines 303–311](https://github.com/NVIDIA/cutlass/blob/3476ddb7bd6ca4161a0169103ceaa20ce0eb891f/examples/python/CuTeDSL/blackwell/dense_gemm_persistent.py#L303-L311). Comments marked `>>` are added here.

```py
def _create_tiled_mma(self):
    return utils.sm100.make_trivial_tiled_mma(
        self.a_dtype,
        self.a_major_mode,
        self.b_major_mode,
        self.acc_dtype,
        # >> one CTA or a pair
        self.cta_group,
        # >> M and N of the whole tile
        self.mma_tiler[:2],
    )
```

| `tiled_mma` | In NVIDIA's example |
|---|---|
| `shape_mnk`, one multiply | 256 × 128 × 16 |
| `thr_id`, the CTAs that share it | 2 |

*Trivial* means that one multiply covers the whole tile in M and N, so nothing has to be repeated along those. `tiled_mma.get_slice(0)` or `get_slice(1)` is one CTA's half.

The second says where a CTA is in its cluster:

[`dense_gemm_persistent.py`, lines 345–354](https://github.com/NVIDIA/cutlass/blob/3476ddb7bd6ca4161a0169103ceaa20ce0eb891f/examples/python/CuTeDSL/blackwell/dense_gemm_persistent.py#L345-L354). Comments marked `>>` are added here.

```py
# >> split the cluster's M and N into (V, M, N, K)
self.cluster_layout_vmnk = cute.tiled_divide(
    cute.make_layout((*self.cluster_shape_mn, 1)),
    (tiled_mma.thr_id.shape,),
)

# Compute number of multicast CTAs for A/B
# >> pairs that share a tile of A: those along N
self.num_mcast_ctas_a = cute.size(self.cluster_layout_vmnk.shape[2])
# >> pairs that share a tile of B: those along M
self.num_mcast_ctas_b = cute.size(self.cluster_layout_vmnk.shape[1])
self.is_a_mcast = self.num_mcast_ctas_a > 1
self.is_b_mcast = self.num_mcast_ctas_b > 1
```

V is the CTA's place in its pair, and M and N are the pair's place in the cluster:

| CTA in the cluster | 2 × 1 cluster: (V, M, N, K) | 4 × 2 cluster |
|---|---|---|
| 0 | (0, 0, 0, 0) | (0, 0, 0, 0) |
| 1 | (1, 0, 0, 0) | (1, 0, 0, 0) |
| 2 | | (0, 1, 0, 0) |
| 3 | | (1, 1, 0, 0) |
| 4 | | (0, 0, 1, 0) |
| 5 to 7 | | (1, 0, 1, 0), (0, 1, 1, 0), (1, 1, 1, 0) |

So `block_in_cluster_coord_vmnk[2]`, the N place, is what splits a shared load of A, and `[1]`, the M place, is what splits a shared load of B. In NVIDIA's example both are always 0: there is only one pair, and nothing to share outside it.

### On the host: the TMA atom and the bytes to expect

The layout of A in shared memory is made first, with every stage in it:

[`dense_gemm_persistent.py`, lines 389–394](https://github.com/NVIDIA/cutlass/blob/3476ddb7bd6ca4161a0169103ceaa20ce0eb891f/examples/python/CuTeDSL/blackwell/dense_gemm_persistent.py#L389-L394). Comments marked `>>` are added here.

```py
# >> the layout of A in shared memory, for all the stages
self.a_smem_layout_staged = utils.sm100.make_smem_layout_a(
    tiled_mma, self.mma_tiler, self.a_dtype, self.num_ab_stage
)
self.b_smem_layout_staged = utils.sm100.make_smem_layout_b(
    tiled_mma, self.mma_tiler, self.b_dtype, self.num_ab_stage
)
```

[`dense_gemm_persistent.py`, lines 456–494](https://github.com/NVIDIA/cutlass/blob/3476ddb7bd6ca4161a0169103ceaa20ce0eb891f/examples/python/CuTeDSL/blackwell/dense_gemm_persistent.py#L456-L494). Comments marked `>>` are added here.

```py
atom_thr_size = cute.size(tiled_mma.thr_id.shape)

# Setup TMA load for A
# >> pick a TMA load that fits the cluster: a 2-SM load for a pair
a_op = utils.sm100.cluster_shape_to_tma_atom_A(
    self.cluster_shape_mn, tiled_mma.thr_id
)
# >> drop the stage mode: TMA describes one stage
a_smem_layout = cute.slice_(self.a_smem_layout_staged, (None, None, None, 0))
# >> a TMA atom for A, and a view of A that TMA and tcgen05.mma both understand
tma_atom_a, tma_tensor_a = cute.nvgpu.make_tiled_tma_atom_A(
    a_op,
    a,
    a_smem_layout,
    self.mma_tiler,
    tiled_mma,
    self.cluster_layout_vmnk.shape,
    internal_type=(
        cutlass.TFloat32 if a.element_type is cutlass.Float32 else None
    ),
)

# Setup TMA load for B
b_op = utils.sm100.cluster_shape_to_tma_atom_B(
    self.cluster_shape_mn, tiled_mma.thr_id
)
b_smem_layout = cute.slice_(self.b_smem_layout_staged, (None, None, None, 0))
tma_atom_b, tma_tensor_b = cute.nvgpu.make_tiled_tma_atom_B(
    b_op,
    b,
    b_smem_layout,
    self.mma_tiler,
    tiled_mma,
    self.cluster_layout_vmnk.shape,
    internal_type=(
        cutlass.TFloat32 if b.element_type is cutlass.Float32 else None
    ),
)

a_copy_size = cute.size_in_bytes(self.a_dtype, a_smem_layout)
b_copy_size = cute.size_in_bytes(self.b_dtype, b_smem_layout)
# >> both CTAs' bytes, counted on the leader's barrier
self.num_tma_load_bytes = (a_copy_size + b_copy_size) * atom_thr_size
```

`num_tma_load_bytes` counts the bytes of both CTAs, because only the leader's barrier waits for the loads of the pair. Here that is 2 × 24,576 = 49,152. gau-nernst's v6 does the same in raw PTX: each CTA's copy and its `expect_tx` go to CTA 0's barrier, which it reaches by clearing the cluster-rank bit of the address.

### In the kernel: from the whole of A to one K slice

[`dense_gemm_persistent.py`, lines 691–714](https://github.com/NVIDIA/cutlass/blob/3476ddb7bd6ca4161a0169103ceaa20ce0eb891f/examples/python/CuTeDSL/blackwell/dense_gemm_persistent.py#L691-L714). Comments marked `>>` are added here.

```py
# (bM, bK, RestM, RestK, RestL)
# >> (bM, bK, RestM, RestK, RestL): A cut into 256 × 64 tiles
gA_mkl = cute.local_tile(
    mA_mkl, cute.slice_(self.mma_tiler, (None, 0, None)), (None, None, None)
)
# (bN, bK, RestN, RestK, RestL)
gB_nkl = cute.local_tile(
    mB_nkl, cute.slice_(self.mma_tiler, (0, None, None)), (None, None, None)
)
# (bM, bN, RestM, RestN, RestL)
gC_mnl = cute.local_tile(
    mC_mnl, cute.slice_(self.mma_tiler, (None, None, 0)), (None, None, None)
)
k_tile_cnt = cute.size(gA_mkl, mode=[3])

#
# Partition global tensor for TiledMMA_A/B/C
#
# >> this CTA's half of the pair's MMA
thr_mma = tiled_mma.get_slice(mma_tile_coord_v)
# (MMA, MMA_M, MMA_K, RestM, RestK, RestL)
# >> (MMA, MMA_M, MMA_K, RestM, RestK, RestL)
tCgA = thr_mma.partition_A(gA_mkl)
# (MMA, MMA_N, MMA_K, RestN, RestK, RestL)
tCgB = thr_mma.partition_B(gB_nkl)
# (MMA, MMA_M, MMA_N, RestM, RestN, RestL)
tCgC = thr_mma.partition_C(gC_mnl)
```

[`dense_gemm_persistent.py`, lines 719–744](https://github.com/NVIDIA/cutlass/blob/3476ddb7bd6ca4161a0169103ceaa20ce0eb891f/examples/python/CuTeDSL/blackwell/dense_gemm_persistent.py#L719-L744). Comments marked `>>` are added here.

```py
# TMA load A partition_S/D
# >> the CTAs that share one A tile: those along N in the cluster
a_cta_layout = cute.make_layout(
    cute.slice_(cluster_layout_vmnk, (0, 0, None, 0)).shape
)
# ((atom_v, rest_v), STAGE)
# ((atom_v, rest_v), RestM, RestK, RestL)
# >> tAsA is the shared memory side, ((atom_v, rest_v), STAGE); tAgA the global side, ((atom_v, rest_v), RestM, RestK, RestL)
tAsA, tAgA = cpasync.tma_partition(
    tma_atom_a,
    block_in_cluster_coord_vmnk[2],
    a_cta_layout,
    cute.group_modes(sA, 0, 3),
    cute.group_modes(tCgA, 0, 3),
)
# TMA load B partition_S/D
b_cta_layout = cute.make_layout(
    cute.slice_(cluster_layout_vmnk, (0, None, 0, 0)).shape
)
# ((atom_v, rest_v), STAGE)
# ((atom_v, rest_v), RestM, RestK, RestL)
tBsB, tBgB = cpasync.tma_partition(
    tma_atom_b,
    block_in_cluster_coord_vmnk[1],
    b_cta_layout,
    cute.group_modes(sB, 0, 3),
    cute.group_modes(tCgB, 0, 3),
)
```

The shared memory side is allocated with the swizzle that the layout carries. The swizzle is kept apart from the layout and passed to the allocator, because CuTe puts it on the pointer:

[`dense_gemm_persistent.py`, lines 660–673](https://github.com/NVIDIA/cutlass/blob/3476ddb7bd6ca4161a0169103ceaa20ce0eb891f/examples/python/CuTeDSL/blackwell/dense_gemm_persistent.py#L660-L673). Comments marked `>>` are added here.

```py
# (MMA, MMA_M, MMA_K, STAGE)
sA = smem.allocate_tensor(
    element_type=self.a_dtype,
    # >> the layout without its swizzle
    layout=a_smem_layout_staged.outer,
    byte_alignment=128,
    # >> the swizzle itself
    swizzle=a_smem_layout_staged.inner,
)
# (MMA, MMA_N, MMA_K, STAGE)
sB = smem.allocate_tensor(
    element_type=self.b_dtype,
    layout=b_smem_layout_staged.outer,
    byte_alignment=128,
    swizzle=b_smem_layout_staged.inner,
)
```

### In the TMA warp: one copy per K step

[`dense_gemm_persistent.py`, lines 796–830](https://github.com/NVIDIA/cutlass/blob/3476ddb7bd6ca4161a0169103ceaa20ce0eb891f/examples/python/CuTeDSL/blackwell/dense_gemm_persistent.py#L796-L830). Comments marked `>>` are added here.

```py
# ((atom_v, rest_v), RestK)
# >> fix M and L for this tile; keep K for the loop
tAgA_slice = tAgA[
    (None, mma_tile_coord_mnl[0], None, mma_tile_coord_mnl[2])
]
# ((atom_v, rest_v), RestK)
tBgB_slice = tBgB[
    (None, mma_tile_coord_mnl[1], None, mma_tile_coord_mnl[2])
]

# Peek (try_wait) AB buffer empty for k_tile = prefetch_k_tile_cnt
ab_producer.reset()
peek_ab_empty_status = ab_producer.try_acquire()

#
# Tma load loop
#
for k_tile in cutlass.range(0, k_tile_cnt, 1, unroll=1):
    # Conditionally wait for AB buffer empty
    handle = ab_producer.acquire_and_advance(peek_ab_empty_status)

    # TMA load A/B
    cute.copy(
        tma_atom_a,
        # >> handle.count picks the K tile in global memory
        tAgA_slice[(None, handle.count)],
        # >> handle.index picks the stage in shared memory
        tAsA[(None, handle.index)],
        tma_bar_ptr=handle.barrier,
        # >> the multicast mask, for clusters larger than one pair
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

`handle.count` and `handle.index` are two different numbers. The count is the K tile, from 0 to 127, and picks the source in global memory. The index is the stage, from 0 to 7, and picks the destination in shared memory. `ab_producer.reset()` (line 806, and line 882 in the MMA warp) sets the count back to 0 for each tile, while the index keeps going round.

### The global side: a → tma_tensor_a = mA_mkl → gA_mkl → tCgA → tAgA → tAgA_slice

In these tables the left column holds the shape: the tensor's name, the call that forms it after `=`, its layout after `:=`, and the real numbers for this example below it. The right column says which memory it is in, how it was formed, and what it is for. Each row is made from the one above it. An arrow in a heading, or a step down a table, means one of two things. Either the new tensor is a view of the same memory, or it only takes its layout from the row above, as `sA` does from `a_smem_layout_staged` and the accumulators do from `tCtAcc_fake`. Neither moves any values. Values move only from a row marked **Source** to a row marked **Destination**.

:::{table}
:widths: 48 52
:class: tensor-table

| Tensor name := layout | Description |
|---|---|
| `a`<br>`:= (M, K, L)`<br>(8192, 8192, 1) | GMEM tensor of A, as the caller passes it in. |
| `tma_tensor_a`<br>`:= (M, K, L)`<br>(8192, 8192, 1) | GMEM view of `a`, TMA-compatible. Made by `make_tiled_tma_atom_A()`, together with `tma_atom_a`. |
| `mA_mkl` | The same view as `tma_tensor_a`, under its name inside the kernel. |
| `gA_mkl`<br>`:= (bM, bK, RestM, RestK, RestL)`<br>(256, 64, 32, 128, 1)<br>`RestK` = `k_tile_cnt` = 128 K steps | GMEM view of `mA_mkl`. Tiled by `local_tile()` into `bM × bK` regions of A. The pair shares one region. |
| `tCgA`<br>`:= (MMA, MMA_M, MMA_K, RestM, RestK, RestL)`<br>((128, 16), 1, 4, 32, 128, 1)<br>`MMA` = 128 rows × 16 values of K, one multiply<br>`MMA_K` = the 4 multiplies of one K step | GMEM view of `gA_mkl`. Partitioned by `thr_mma.partition_A()` according to the `tcgen05.mma` atom. This keeps only this CTA's half of `bM`. |
| `tAgA`<br>`:= ((atom_v, rest_v), RestM, RestK, RestL)`<br>(((64, 128), 1), 32, 128, 1)<br>`atom_v` = 64 values of K × 128 rows, one copy | GMEM view of `tCgA`. Partitioned by `tma_partition()` according to the TMA copy atom and this CTA's place in the cluster. |
| `tAgA_slice`<br>`:= ((atom_v, rest_v), RestK)`<br>(((64, 128), 1), 128) | GMEM view of `tAgA`. Selected by the M and L of `mma_tile_coord_mnl`. This CTA's rows of A for the current output tile, across all of K. |
| `tAgA_slice[(None, handle.count)]`<br>`:= ((atom_v, rest_v))`<br>(((64, 128), 1)) | GMEM view of `tAgA_slice`. Selected by `handle.count`, the current K tile. **Source of the copy.** |
:::

### The shared side: a_smem_layout_staged → sA → tAsA

:::{table}
:widths: 48 52
:class: tensor-table

| Tensor name := layout | Description |
|---|---|
| `a_smem_layout_staged`<br>`:= (MMA, MMA_M, MMA_K, STAGE)`<br>shape ((128, 16), 1, 4, 8)<br>stride ((64, 1), 0, 16, 8192), in values<br>next row: 64 values, 128 bytes on<br>next multiply: 16 values, 32 bytes on<br>next stage: 8,192 values, 16,384 bytes on | SMEM layout of A for every stage. Made by `make_smem_layout_a()`. It has two parts: `.outer` is the layout and `.inner` is the swizzle, `S<3,4,3>`, the 128-byte one. |
| `a_smem_layout`<br>`= slice_(a_smem_layout_staged, (None, None, None, 0))`<br>`:= (MMA, MMA_M, MMA_K)`<br>((128, 16), 1, 4) | The same layout for a single stage. TMA describes one stage at a time, so the TMA atom is made from this one. |
| `sA`<br>`:= (MMA, MMA_M, MMA_K, STAGE)`<br>((128, 16), 1, 4, 8) | SMEM tensor of A. Allocated by `smem.allocate_tensor()` from `.outer`, with `.inner` as its swizzle. |
| `tAsA`<br>`:= ((atom_v, rest_v), STAGE)`<br>((8192, 1), 8)<br>8,192 = 128 rows × 64 values of K | SMEM view of `sA`. Partitioned by `tma_partition()` according to the TMA copy atom and this CTA's place in the cluster. |
| `tAsA[(None, handle.index)]`<br>`:= ((atom_v, rest_v))`<br>((8192, 1)) | SMEM view of `tAsA`. Selected by `handle.index`, the current stage. **Destination of the copy.** |
:::

### B, beside A

B goes through the same calls, with N in place of M. The pair shares the B tile, so each CTA loads and stores 64 of its 128 rows:

| A | B | Shape for A | Shape for B |
|---|---|---|---|
| `gA_mkl` | `gB_nkl` | (256, 64, 32, 128, 1) | (128, 64, 64, 128, 1) |
| `tCgA` | `tCgB` | ((128, 16), 1, 4, 32, 128, 1) | ((64, 16), 1, 4, 64, 128, 1) |
| `tAgA` | `tBgB` | (((64, 128), 1), 32, 128, 1) | (((64, 64), 1), 64, 128, 1) |
| `sA` | `sB` | ((128, 16), 1, 4, 8) | ((64, 16), 1, 4, 8) |
| `tAsA` | `tBsB` | ((8192, 1), 8) | ((4096, 1), 8) |
| tile picked by M | tile picked by N | 32 tiles along M | 64 tiles along N |

## Main loop II: the multiply

[`dense_gemm_persistent.py`, lines 749–758](https://github.com/NVIDIA/cutlass/blob/3476ddb7bd6ca4161a0169103ceaa20ce0eb891f/examples/python/CuTeDSL/blackwell/dense_gemm_persistent.py#L749-L758). Comments marked `>>` are added here.

```py
# (MMA, MMA_M, MMA_K, STAGE)
# >> descriptors over the staged A in shared memory, (MMA, MMA_M, MMA_K, STAGE)
tCrA = tiled_mma.make_fragment_A(sA)
# (MMA, MMA_N, MMA_K, STAGE)
tCrB = tiled_mma.make_fragment_B(sB)
# (MMA, MMA_M, MMA_N)
acc_shape = tiled_mma.partition_shape_C(self.mma_tiler[:2])
# (MMA, MMA_M, MMA_N, STAGE)
# >> a stand-in for the accumulators, with a stage mode of num_acc_stage = 2
tCtAcc_fake = tiled_mma.make_fragment_C(
    cute.append(acc_shape, self.num_acc_stage)
)
```

The stand-in has a layout but no address. The real accumulators get their address once tensor memory has been allocated:

[`dense_gemm_persistent.py`, lines 855–858](https://github.com/NVIDIA/cutlass/blob/3476ddb7bd6ca4161a0169103ceaa20ce0eb891f/examples/python/CuTeDSL/blackwell/dense_gemm_persistent.py#L855-L858). Comments marked `>>` are added here.

```py
tmem.wait_for_alloc()
# >> the address of the allocated columns, read as FP32
tmem_ptr = tmem.retrieve_ptr(self.acc_dtype)
# (MMA, MMA_M, MMA_N, STAGE)
# >> the stand-in's layout at the real address
tCtAcc_base = cute.make_tensor(tmem_ptr, tCtAcc_fake.layout)
```

[`dense_gemm_persistent.py`, lines 877–919](https://github.com/NVIDIA/cutlass/blob/3476ddb7bd6ca4161a0169103ceaa20ce0eb891f/examples/python/CuTeDSL/blackwell/dense_gemm_persistent.py#L877-L919). Comments marked `>>` are added here.

```py
# Set tensor memory buffer for current tile
# (MMA, MMA_M, MMA_N)
# >> pick accumulator 0 or 1 for this tile
tCtAcc = tCtAcc_base[(None, None, None, acc_producer_state.index)]

# Peek (try_wait) AB buffer full for k_tile = 0
ab_consumer.reset()
peek_ab_full_status = cutlass.Boolean(1)
if is_leader_cta:
    peek_ab_full_status = ab_consumer.try_wait()

#
# Wait for accumulator buffer empty
#
if is_leader_cta:
    acc_pipeline.producer_acquire(acc_producer_state)

#
# Reset the ACCUMULATE field for each tile
#
# >> the first multiply of each tile overwrites the accumulator
tiled_mma.set(tcgen05.Field.ACCUMULATE, False)

#
# Mma mainloop
#
for k_tile in range(k_tile_cnt):
    if is_leader_cta:
        # Conditionally wait for AB buffer full
        handle = ab_consumer.wait_and_advance(peek_ab_full_status)

        # tCtAcc += tCrA * tCrB
        num_kblocks = cute.size(tCrA, mode=[2])
        for kblk_idx in cutlass.range(num_kblocks, unroll_full=True):
            # >> the K16 step inside the stage, and the stage itself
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
```

:::{table}
:widths: 48 52
:class: tensor-table

| Tensor name := layout | Description |
|---|---|
| `tCrA`<br>`= tiled_mma.make_fragment_A(sA)`<br>`:= (MMA, MMA_M, MMA_K, STAGE)`<br>shape (1, 1, 4, 8)<br>stride (0, 0, 2, 1024), in units of 16 bytes<br>next multiply: 32 bytes on<br>next stage: 16,384 bytes on | Descriptors over `sA` in SMEM. The `MMA` mode is 1, because one descriptor stands for the whole 128 × 16 operand of a multiply. |
| `tCrA[kblk_crd]`<br>`kblk_crd = (None, None, kblk_idx, handle.index)`<br>`:= (MMA, MMA_M)`<br>one K16 multiply's descriptor over 128 rows of A<br>`num_kblocks` = 64 / 16 = 4 | One descriptor of `tCrA`. Selected by `kblk_idx`, the current K16 multiply, and by `handle.index`, the current stage. **Source of the multiply.** |
| `tCrB`<br>`= tiled_mma.make_fragment_B(sB)`<br>`:= (MMA, MMA_N, MMA_K, STAGE)`<br>shape (1, 1, 4, 8)<br>stride (0, 0, 2, 512), in units of 16 bytes | The same as `tCrA`, over this CTA's 64 rows of B, so a stage is 8,192 bytes. |
| `tCtAcc_fake`<br>`:= (MMA, MMA_M, MMA_N, STAGE)`<br>((128, 128), 1, 1, 2)<br>next accumulator: 128 columns on | Placeholder tensor for the accumulators. Made by `make_fragment_C()` from `acc_shape`, with `num_acc_stage` added as the last mode. Only its layout is used. |
| `tCtAcc_base`<br>`= make_tensor(tmem_ptr, tCtAcc_fake.layout)`<br>`:= (MMA, MMA_M, MMA_N, STAGE)`<br>((128, 128), 1, 1, 2) | TMEM tensor of both accumulators, FP32. |
| `tCtAcc`<br>`= tCtAcc_base[(None, None, None, acc_producer_state.index)]`<br>`:= (MMA, MMA_M, MMA_N)`<br>((128, 128), 1, 1)<br>128 lanes × 128 columns of FP32 | TMEM view of `tCtAcc_base`. Selected by `acc_producer_state.index`, the current accumulator. **Destination of the multiply.** |
:::

`tCtAcc` stays the same for the whole tile, while `tCrA` and `tCrB` move on with every multiply. So 128 K steps of 4 multiplies, 512 in all, add up in one accumulator.

gau-nernst's v6 builds the same four descriptors by hand: inside each 64-wide column of K, the K16 steps are 32 bytes apart. The 128-byte swizzle limits a column to 64 values, so with `bK` = 64 there is one column per stage.

## The epilogue

NVIDIA's file doesn't contain its epilogue. The epilogue warps call a shared helper, `utils.gemm.sm100.epilogue_tma_store`, or `utils.gemm.sm100.epilogue` when the TMA store is off:

[`dense_gemm_persistent.py`, lines 1005–1033](https://github.com/NVIDIA/cutlass/blob/3476ddb7bd6ca4161a0169103ceaa20ce0eb891f/examples/python/CuTeDSL/blackwell/dense_gemm_persistent.py#L1005-L1033). Comments marked `>>` are added here.

```py
if cutlass.const_expr(self.use_tma_store):
    # >> TMEM to registers to shared memory to global, in pieces of epi_tile
    acc_consumer_state = utils.gemm.sm100.epilogue_tma_store(
        self,
        tidx,
        warp_idx,
        tma_atom_c,
        tCtAcc_base,
        sC,
        tCgC,
        epi_tile,
        num_tiles_executed,
        epilogue_op,
        mma_tile_coord_mnl,
        acc_consumer_state,
        acc_pipeline,
        c_pipeline,
    )
else:
    # >> TMEM to registers to global, with no shared memory
    acc_consumer_state = utils.gemm.sm100.epilogue(
        self,
        tidx,
        tCtAcc_base,
        tCgC,
        epi_tile,
        epilogue_op,
        mma_tile_coord_mnl,
        acc_consumer_state,
        acc_pipeline,
    )
```

[The helper](https://github.com/NVIDIA/cutlass/blob/3476ddb7bd6ca4161a0169103ceaa20ce0eb891f/python/CuTeDSL/cutlass/utils/gemm/sm100.py#L157-L280) belongs to the CUTLASS library, whose licence is not the one the examples have, so it is described here and not quoted. With the TMA store it cuts the CTA's 128 × 128 accumulator into four pieces of `epi_tile`, 128 rows × 32 columns, and takes each piece through three copies:

| Copy | From | To | One piece, for one CTA |
|---|---|---|---|
| I: `tcgen05.ld` | the accumulator of this tile, in TMEM | registers, FP32 | each of the 128 threads reads its own lane: 32 columns, 32 values |
| II: ordinary stores | registers, converted to FP16 | one stage of `sC`, in SMEM | 32 values per thread, 8,192 bytes in all |
| III: TMA store | that stage of `sC` | this CTA's part of the tile of C, in GMEM | one copy of 128 × 32, issued by warp 0 |

One thread per lane is why the epilogue takes four warps: 128 lanes, 32 threads to a warp.

What the helper is given is made in this file. The host makes the TMA store for one piece, and each CTA allocates `sC` with all its stages:

[`dense_gemm_persistent.py`, lines 496–504](https://github.com/NVIDIA/cutlass/blob/3476ddb7bd6ca4161a0169103ceaa20ce0eb891f/examples/python/CuTeDSL/blackwell/dense_gemm_persistent.py#L496-L504). Comments marked `>>` are added here.

```py
# Setup TMA store for C
tma_atom_c = None
tma_tensor_c = None
if cutlass.const_expr(self.use_tma_store):
    # >> one stage of the output buffer: drop the stage mode
    epi_smem_layout = cute.select(self.c_smem_layout_staged, mode=[0, 1])
    # >> a TMA store for one piece, and a view of C that TMA understands
    tma_atom_c, tma_tensor_c = cpasync.make_tiled_tma_atom(
        cpasync.CopyBulkTensorTileS2GOp(), c, epi_smem_layout, self.epi_tile
    )

```

[`dense_gemm_persistent.py`, lines 947–955](https://github.com/NVIDIA/cutlass/blob/3476ddb7bd6ca4161a0169103ceaa20ce0eb891f/examples/python/CuTeDSL/blackwell/dense_gemm_persistent.py#L947-L955). Comments marked `>>` are added here.

```py
sC = None
if cutlass.const_expr(self.use_tma_store):
    # (EPI_TILE_M, EPI_TILE_N, STAGE)
    # >> (EPI_TILE_M, EPI_TILE_N, STAGE): 4 stages of 128 × 32
    sC = smem.allocate_tensor(
        element_type=self.c_dtype,
        layout=c_smem_layout_staged.outer,
        byte_alignment=128,
        swizzle=c_smem_layout_staged.inner,
    )
```

The shapes below come from running the helper's own functions on these inputs. The names in the left column are the ones it uses.

### Copy I: tCtAcc_base → tTR_tAcc_base → tTR_tAcc → tTR_rAcc

:::{table}
:widths: 48 52
:class: tensor-table

| Tensor name := layout | Description |
|---|---|
| `tCtAcc_base`<br>`:= (MMA, MMA_M, MMA_N, STAGE)`<br>((128, 128), 1, 1, 2) | TMEM tensor of both accumulators, as the multiply left them. |
| `tCtAcc`<br>`:= ((rows), (columns), STAGE)`<br>((128, 1), (128, 1), 2) | TMEM view of `tCtAcc_base`, with its modes regrouped so that it can be cut into pieces of rows × columns. |
| `tTR_tAcc_base`<br>`:= (T2R, T2R_M, T2R_N, EPI_M, EPI_N, STAGE)`<br>(((32, 32), 1), 1, 1, 1, 4, 2)<br>`T2R` = 32 columns × 32 lanes, one warp's load<br>next piece: 32 columns on<br>next accumulator: 128 columns on | TMEM view of `tCtAcc`. Cut into pieces of 128 × 32, then partitioned according to the `tcgen05.ld` atom. |
| `tTR_tAcc`<br>`:= (T2R, T2R_M, T2R_N, EPI_MN)`<br>(((32, 32), 1), 1, 1, (1, 4))<br>`subtile_cnt` = 4 | TMEM view of `tTR_tAcc_base`. Selected by `acc_consumer_state.index`, the current accumulator, with the two piece modes joined into one. |
| `tTR_tAcc[(None, None, None, subtile_idx)]`<br>`:= (T2R, T2R_M, T2R_N)`<br>(((32, 32), 1), 1, 1) | One piece. Selected by `subtile_idx`. **Source of the copy.** |
| `tTR_rAcc`<br>`:= (T2R, T2R_M, T2R_N)`<br>((32, 1), 1, 1) | Registers of one thread: its lane's 32 columns, FP32. Its shape comes from C, cut the same way. **Destination of the copy.** |
:::

### Copy II: tTR_rAcc → tTR_rC → tRS_rC, and sC → tRS_sC

:::{table}
:widths: 48 52
:class: tensor-table

| Tensor name := layout | Description |
|---|---|
| `tTR_rC`<br>((32, 1), 1, 1), FP16 | A second set of registers, the same shape as `tTR_rAcc`. The values are converted into it. |
| `tRS_rC`<br>`:= (R2S, R2S_M, R2S_N)`<br>((1, 32), 1, 1)<br>one row × 32 columns | The same registers as `tTR_rC`, partitioned according to the store into shared memory. **Source of the copy.** |
| `sC`<br>`:= (EPI_TILE_M, EPI_TILE_N, STAGE)`<br>shape ((8, 16), (32, 1), (1, 4))<br>stride ((32, 256), (1, 0), (0, 4096)), in values<br>next row: 32 values, 64 bytes on<br>next stage: 4,096 values, 8,192 bytes on | SMEM tensor of C. Swizzled in rows of 64 bytes, `S<2,4,3>`, because a row of a piece is 32 values of 2 bytes. |
| `tRS_sC`<br>`:= (R2S, R2S_M, R2S_N, STAGE)`<br>((1, 32), 1, 1, (1, 4)) | SMEM view of `sC`. Each thread's own row of each stage. |
| `tRS_sC[(None, None, None, c_buffer)]` | One stage. Selected by `c_buffer`, which keeps counting from tile to tile. **Destination of the copy.** |
:::

### Copy III: sC → bSG_sC, and c → tCgC → bSG_gC

:::{table}
:widths: 48 52
:class: tensor-table

| Tensor name := layout | Description |
|---|---|
| `bSG_sC`<br>`:= ((ATOM_V, REST_V), STAGE)`<br>((4096, 1), (1, 4))<br>4,096 = 128 rows × 32 columns, one piece | SMEM view of `sC`, the same memory as `tRS_sC`. Partitioned by `tma_partition()` according to the TMA store atom. |
| `bSG_sC[(None, c_buffer)]` | One stage. **Source of the copy.** |
| `tma_tensor_c` = `mC_mnl`<br>`:= (M, N, L)`<br>(8192, 8192, 1) | GMEM view of `c`, TMA-compatible. |
| `gC_mnl`<br>`:= (bM, bN, RestM, RestN, RestL)`<br>(256, 128, 32, 64, 1) | GMEM view of `mC_mnl`. Tiled by `local_tile()` into the pair's output tiles. |
| `tCgC`<br>`:= (MMA, MMA_M, MMA_N, RestM, RestN, RestL)`<br>((128, 128), 1, 1, 32, 64, 1) | GMEM view of `gC_mnl`. Partitioned by `thr_mma.partition_C()`, which keeps this CTA's half of `bM`. |
| `bSG_gC_partitioned`<br>`:= ((ATOM_V, REST_V), EPI_M, EPI_N, RestM, RestN, RestL)`<br>(((32, 128), 1), 1, 4, 32, 64, 1)<br>next piece: 32 columns on<br>next tile along N: 128 columns on | GMEM view of `tCgC`. Cut into pieces of 128 × 32, then partitioned according to the TMA store atom. |
| `bSG_gC`<br>`:= ((ATOM_V, REST_V), EPI_MN)`<br>(((32, 128), 1), (1, 4)) | GMEM view of `bSG_gC_partitioned`. Selected by `mma_tile_coord_mnl`, with the piece modes joined. |
| `bSG_gC[(None, subtile_idx)]`<br>(((32, 128), 1)) | One piece of C. Selected by `subtile_idx`. **Destination of the copy.** |
:::

`c_buffer` and `subtile_idx` are two different numbers, like `handle.index` and `handle.count` in the main loop. One picks the buffer in shared memory, the other the place in C.

The direct path has no second copy: registers go straight to global memory. It matches gau-nernst's v6, which converts 8 values to BF16 and stores 16 bytes per thread straight to global memory.

## What the block-scaled kernel adds

The {doc}`block-scaled trace <../block-scaled/tensor_trace>` takes the same route, with more to carry:

- **Two more loads.** The scale factors, SFA and SFB, come from global to shared memory beside A and B, each with its own TMA atom.
- **One more copy in the main loop.** `tcgen05.cp` moves the scale factors from shared to tensor memory before each step's multiplies. A and B never make that trip, so this kernel has no such stage at all.
- **Two more arguments to the multiply.** The scale factors' addresses in tensor memory go in through `tcgen05.Field.SFA` and `tcgen05.Field.SFB`. Here the multiply is `cute.gemm` alone.
- **An epilogue in the open.** That file writes its three copies out itself, where this one calls a library helper. The tensors are the same kind, in the same order.

It also names the K count and the stage differently. It keeps an explicit pipeline state, with `ab_producer_state.count`, `ab_producer_state.index` and `ab_producer_state.reset_count()`, where this file has `handle.count`, `handle.index` and `ab_producer.reset()`.
