# Scheduler

NVIDIA's `dense_gemm_persistent.py` uses the same `StaticPersistentTileScheduler` as the block-scaled kernel. What one step of it is, how it picks the next tile, how two CTAs share one tile and the loop each warp runs are all on the {doc}`block-scaled scheduler page <../block-scaled/scheduler>`. This page covers what is different in this file, and how gau-nernst's v6 orders its tiles.

## One scheduler, made before the warps split

The block-scaled file creates a scheduler inside each warp's branch. This file creates it once, before the branches:

[`dense_gemm_persistent.py`, lines 765–773](https://github.com/NVIDIA/cutlass/blob/3476ddb7bd6ca4161a0169103ceaa20ce0eb891f/examples/python/CuTeDSL/blackwell/dense_gemm_persistent.py#L765-L773). Comments marked `>>` are added here.

```py
#
# Construct the scheduler
#
# >> made by every thread, before the warps take their roles
tile_sched = utils.StaticPersistentTileScheduler.create(
    tile_sched_params,
    cute.arch.block_idx(),
    cute.arch.grid_dim(),
)
work_tile = tile_sched.initial_work_tile_info()
```

Nothing is shared by doing this. Each thread still holds its own copy of the scheduler's state, so the TMA warp, the MMA warp and the epilogue warps each move their own cursor, as on the block-scaled page. Only the place in the code is different.

## The epilogue moves on first

The TMA and MMA warps move to the next tile when they finish the current one. The epilogue warps move on before they start it:

[`dense_gemm_persistent.py`, lines 990–1021](https://github.com/NVIDIA/cutlass/blob/3476ddb7bd6ca4161a0169103ceaa20ce0eb891f/examples/python/CuTeDSL/blackwell/dense_gemm_persistent.py#L990-L1021). Comments marked `>>` are added here.

```py
while work_tile.is_valid_tile:
    # Get tile coord from tile scheduler
    cur_tile_coord = work_tile.tile_idx
    mma_tile_coord_mnl = (
        cur_tile_coord[0] // cute.size(tiled_mma.thr_id.shape),
        cur_tile_coord[1],
        cur_tile_coord[2],
    )
    #
    # >> advance at the top of the loop, while the current tile is still to be stored
    # Pre-advance to next tile
    #
    tile_sched.advance_to_next_work()
    work_tile = tile_sched.get_current_work()

    # >> the count of tiles this CTA has done, passed to the epilogue helper
    num_tiles_executed = tile_sched.num_tiles_executed
    if cutlass.const_expr(self.use_tma_store):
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
```

The coordinates of the current tile are read before the advance, so the store still goes to the right place. The pinned file doesn't show what the helper does with `num_tiles_executed`, because the helper lives elsewhere in CUTLASS.

## Nothing to adjust for the scale factors

In the block-scaled kernel, the tile's N coordinate also has to pick the right SFB, with an adjustment when the CTA tile is 64 wide. Here M picks A, N picks B, and that is all:

[`dense_gemm_persistent.py`, lines 784–803](https://github.com/NVIDIA/cutlass/blob/3476ddb7bd6ca4161a0169103ceaa20ce0eb891f/examples/python/CuTeDSL/blackwell/dense_gemm_persistent.py#L784-L803). Comments marked `>>` are added here.

```py
while work_tile.is_valid_tile:
    # Get tile coord from tile scheduler
    cur_tile_coord = work_tile.tile_idx
    mma_tile_coord_mnl = (
        # >> the pair's MMA tile along M: two CTA tiles
        cur_tile_coord[0] // cute.size(tiled_mma.thr_id.shape),
        cur_tile_coord[1],
        cur_tile_coord[2],
    )

    #
    # Slice to per mma tile index
    #
    # ((atom_v, rest_v), RestK)
    tAgA_slice = tAgA[
        (None, mma_tile_coord_mnl[0], None, mma_tile_coord_mnl[2])
    ]
    # ((atom_v, rest_v), RestK)
    tBgB_slice = tBgB[
        (None, mma_tile_coord_mnl[1], None, mma_tile_coord_mnl[2])
    ]
```

## The grid

[`dense_gemm_persistent.py`, lines 1071–1081](https://github.com/NVIDIA/cutlass/blob/3476ddb7bd6ca4161a0169103ceaa20ce0eb891f/examples/python/CuTeDSL/blackwell/dense_gemm_persistent.py#L1071-L1081). Comments marked `>>` are added here.

```py
c_shape = cute.slice_(cta_tile_shape_mnk, (None, None, 0))
# >> count the CTA tiles of C
gc = cute.zipped_divide(c, tiler=c_shape)
num_ctas_mnl = gc[(0, (None, None, None))].shape
cluster_shape_mnl = (*cluster_shape_mn, 1)

tile_sched_params = utils.PersistentTileSchedulerParams(
    num_ctas_mnl, cluster_shape_mnl
)
# >> launch no more clusters than can run at once
grid = utils.StaticPersistentTileScheduler.get_grid_shape(
    tile_sched_params, max_active_clusters
)
```

## gau-nernst's v6: along N first

gau-nernst's v6 has no scheduler object. Each CTA starts at its own block number and steps by 148, the number of CTAs it launches, one per SM of a B200 ([`matmul_v6.cu`](https://github.com/gau-nernst/learn-cuda/blob/3b90ac9b3f624bdf1f6f78d02dcd533675d36573/02e_matmul_sm100/matmul_v6.cu#L216-L233)). A number turns into a tile as in v5: two neighbouring numbers are the two CTAs of a pair, along M, and the next numbers move along N before the next two rows of tiles.

So the two kernels walk C in different directions:

| | Order of the tiles | Step |
|---|---|---|
| NVIDIA's scheduler | down each column of C, one cluster's tile at a time | the number of clusters running |
| gau-nernst's v6 | across each pair of rows of C, one pair's tile at a time | 148 CTAs, which is 74 pairs |

For 4096 × 4096 with v6's 128 × 256 tile per CTA, C has 32 × 16 = 512 CTA tiles. 148 × 3 = 444, so 68 CTAs, 34 pairs, do 4 tiles and the other 80 do 3. The last round keeps fewer than half of the SMs busy. NVIDIA's scheduler splits the same 256 pair tiles over 74 clusters in the same proportion, because both are static: the order is fixed before the first tile starts, whichever direction it runs.

Grouping tiles so that neighbours in time share data in L2 is one of the ideas the article lists as not tried.
