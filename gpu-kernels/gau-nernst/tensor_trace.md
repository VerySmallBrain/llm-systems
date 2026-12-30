# Tensor trace

The {doc}`block-scaled tensor trace <../block-scaled/tensor_trace>` follows the scale factors SFA from global memory into tensor memory, then the multiply and the epilogue. NVIDIA's `dense_gemm_persistent.py` has no scale factors, so it has no second main loop stage, from shared memory to tensor memory, at all. What is left is A and B, which take the same route SFA takes in its first stage. This page traces A through the pinned file, with B beside it, and then the multiply. The shapes are for NVIDIA's example settings: a 256 × 128 tile over a pair of CTAs, `bK` = 64, FP16.

## Main loop I: A from global to shared memory

### On the host: the TMA atom and the bytes to expect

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

`num_tma_load_bytes` counts the bytes of both CTAs, because only the leader's barrier waits for the loads of the pair. gau-nernst's v6 does the same in raw PTX: each CTA's copy and its `expect_tx` go to CTA 0's barrier, which it reaches by clearing the cluster-rank bit of the address.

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

The shared memory side is allocated with the swizzle that the layout carries. The swizzle, 128 bytes for a 64-wide FP16 tile, as CuTe's tutorial prints it, is kept apart from the layout and passed to the allocator:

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

This is the same step as the SFA copy on the block-scaled page, with the same split between the K tile, `count`, and the stage, `index`. The loop picks the K tile with `handle.count`, so the count has to start again at 0 for each tile, while the stage index keeps going round. The block-scaled file does this with `ab_producer_state.reset_count()` on an explicit pipeline state. This file works through the producer and consumer objects that `make_participants()` returns, and their `reset()` plays the same part (line 806, and line 882 in the MMA warp).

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

| | Shape for one CTA |
|---|---|
| `tCrA[kblk_crd]` | one K16 multiply's descriptor over 128 rows of A |
| `tCrB[kblk_crd]` | the same over this CTA's 64 rows of B |
| `tCtAcc` | 128 lanes by 128 columns of FP32 |
| `num_kblocks` | 64 / 16 = 4 |

The block-scaled multiply also passes the scale factors' tensor memory addresses on each step, through `tcgen05.Field.SFA` and `tcgen05.Field.SFB`. Here the multiply is `cute.gemm` alone.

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

The helper is outside the pinned file, so this page doesn't trace it. The {doc}`block-scaled trace <../block-scaled/tensor_trace>` shows the same three epilogue steps written out in the kernel itself: tensor memory to registers, registers to shared memory, and shared memory to global memory by TMA. The direct path matches gau-nernst's v6, which converts 8 values to BF16 and stores 16 bytes per thread straight to global memory.
