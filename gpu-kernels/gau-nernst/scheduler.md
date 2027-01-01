# Scheduler

The kernel is persistent: a CTA stays on its SM and works through one output tile after another. The scheduler tells it which tile comes next. NVIDIA's `dense_gemm_persistent.py` uses `StaticPersistentTileScheduler`, where the whole order is fixed before the first tile starts. gau-nernst's v6 does the same by hand, in a different order.

## What one step of the scheduler is

One step is one complete output tile: `bM × bN` of C, over all of K. The scheduler hands out nothing smaller. It doesn't pick a K step, an input stage or a piece of output. Once the tile is fixed, the main loop walks its 128 K steps by itself.

It names only a place in C. The inputs follow from that: the tile's row says which rows of A are needed, and its column says which part of B.

## How the next tile is picked

The scheduler numbers the tiles of C down each column, then moves on to the next column. Here a cluster is one pair, so each number is one pair's tile. The rest is three rules ([`static_persistent_tile_scheduler.py`](https://github.com/NVIDIA/cutlass/blob/3476ddb7bd6ca4161a0169103ceaa20ce0eb891f/python/CuTeDSL/cutlass/utils/static_persistent_tile_scheduler.py) in the CUTLASS library):

- **Start:** a cluster begins at its own number in the grid.
- **Next:** it jumps ahead by the number of clusters that were launched. That number is fixed at launch, so a cluster that finishes early doesn't change it.
- **Stop:** it ends when its number goes past the last tile.

Take a C of 768 × 512 with 256 × 128 tiles. That is 3 rows and 4 columns, so 12 tiles. With five clusters:

| Cluster | First tile | Second | Third |
|---|---|---|---|
| 0 | 0: row 0, column 0 | 5: row 2, column 1 | 10: row 1, column 3 |
| 1 | 1: row 1, column 0 | 6: row 0, column 2 | 11: row 2, column 3 |
| 2 | 2: row 2, column 0 | 7: row 1, column 2 | none |
| 3 | 3: row 0, column 1 | 8: row 2, column 2 | none |
| 4 | 4: row 1, column 1 | 9: row 0, column 3 | none |

No cluster ever asks which tiles are free. Each one can work out its whole list from its own number, so nothing has to be shared between them, but a fast cluster can't take a tile from a slow one either.

NVIDIA's example is larger. C is 8192 × 8192, which is 32 rows × 64 columns, so 2,048 tiles. How many clusters start isn't fixed: the program asks the GPU how many it has room for. Suppose it is 74, one pair for every two of a B200's 148 SMs. Then 50 of them do 28 tiles and the other 24 do 27.

One step of that, followed to actual rows and columns: cluster 5 starts at number 5, and its second tile is 5 + 74 = 79. 79 = 2 × 32 + 15, so that is row 15 and column 2 of the pair tiles.

| | Row of the CTA tiles | Rows of C, and of A | Columns of C, and rows of B in the tile |
|---|---|---|---|
| Leader | 30 | 3840–3967 | 256–383 |
| The other CTA | 31 | 3968–4095 | 256–383 |

Both CTAs work on columns 256–383, but each loads only 64 of those 128 rows of B: the leader 256–319, the other 320–383.

## The grid

The host counts the tiles and picks how many clusters to launch:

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

The file counts in CTA tiles of 128 × 128, not in pair tiles. A pair covers two of them along M, which the scheduler knows from `cluster_shape_mnl`.

## One scheduler, made before the warps split

Every thread makes a scheduler, before the warps take their roles:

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

Nothing is shared by doing this. Each thread holds its own copy of the scheduler's state, so the TMA warp, the MMA warp and the epilogue warps each move their own cursor through the tiles. What makes them agree is that they start from the same inputs. In `block_idx()`, z is the cluster's number, where its list starts, and x is the CTA's place in the pair:

| | Warps in the same CTA | The two CTAs of a pair | Different pairs |
|---|---|---|---|
| `tile_sched_params`, `grid_dim()` | same | same | same |
| `block_idx()` | same | x differs, z is the same | z differs |
| Pair tiles visited | same | same | different |
| Cursor | its own | its own | its own |

So at any moment the three roles can be on different tiles. The TMA warp may be loading tile 3 while the MMA warp multiplies tile 2 and the epilogue stores tile 1. The scheduler does nothing to keep them together. That comes from the {doc}`pipelines <pipelines>`, where each role waits for the buffer it needs next.

## Two CTAs, one tile

The scheduler gives each CTA a tile of its own, 128 rows high. The two CTAs of a pair get neighbours along M, rows 2*q* and 2*q* + 1, and together they are row *q* of the 256-high MMA tiles. Each CTA works out which half it has:

[`dense_gemm_persistent.py`, lines 574–576](https://github.com/NVIDIA/cutlass/blob/3476ddb7bd6ca4161a0169103ceaa20ce0eb891f/examples/python/CuTeDSL/blackwell/dense_gemm_persistent.py#L574-L576). Comments marked `>>` are added here.

```py
bidx, bidy, bidz = cute.arch.block_idx()
# >> 0 or 1: which CTA of the pair this is
mma_tile_coord_v = bidx % cute.size(tiled_mma.thr_id.shape)
# >> CTA 0 of the pair issues the multiplies
is_leader_cta = mma_tile_coord_v == 0
```

When the kernel runs without pairs, `cute.size(tiled_mma.thr_id.shape)` is 1, so the remainder is always 0 and every CTA is its own leader.

`mma_tile_coord_v` is then used once, in `tiled_mma.get_slice(mma_tile_coord_v)`, to give each CTA its half of A, B and C ({doc}`Tensor trace <tensor_trace>`). After that both CTAs run the same loop over the same pair tiles. Both load their inputs and both store their outputs. Only the leader issues the multiplies.

## The loop every warp runs

Each role has the same loop around its work: while there is a tile, turn it into a coordinate, do the work, move on. This is the TMA warp's, down to where it picks its inputs. M picks A, N picks B, and that is all:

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

What the coordinate is for, and when each role lets go of its tile:

| Role | Uses the coordinate to | Moves to the next tile when |
|---|---|---|
| TMA warp | pick the rows of A by M and of B by N | it has **issued** the loads of all 128 K steps. The last ones may still be arriving. |
| MMA warp | nothing: it works the coordinate out, but never uses it | it has issued all the multiplies and the leader's commit. The last multiplies may still be running. |
| Epilogue warps | pick the part of C to write to | before they start, see below |

The MMA warp can do without the coordinate because all three roles take their tiles in the same order. The next full input stage always holds the next K step of its own tile.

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

The coordinates of the current tile are read before the advance, so the store still goes to the right place. [The helper](https://github.com/NVIDIA/cutlass/blob/3476ddb7bd6ca4161a0169103ceaa20ce0eb891f/python/CuTeDSL/cutlass/utils/gemm/sm100.py#L157-L280) uses `num_tiles_executed` to pick the output stage, so that the stages carry on from tile to tile. Because of the advance, the first tile passes 1 and not 0. In this example that changes nothing: a tile has 4 pieces and there are 4 output stages, so every tile starts at stage 0 again.

## When the input stages already hold the next tile

The TMA warp can finish a tile while the MMA warp is still working on it. It doesn't wait. It moves its own scheduler on, and starts loading the next tile into whichever stages are free.

At that point two numbers go different ways. `ab_producer.reset()` puts the K count back to 0, because the new tile starts at its own first K step. The stage index is left alone, because the ring of stages doesn't care whose data it holds. With 128 K steps and 8 stages, the index happens to be back at 0 as well.

It can't get far. Once 8 K steps are loaded and not yet used, the TMA warp has to wait for the MMA warp to free a stage.

## gau-nernst's v6: along N first

gau-nernst's v6 has no scheduler object. Each CTA starts at its own block number and steps by 148, the number of CTAs it launches, one per SM of a B200 ([`matmul_v6.cu`](https://github.com/gau-nernst/learn-cuda/blob/3b90ac9b3f624bdf1f6f78d02dcd533675d36573/02e_matmul_sm100/matmul_v6.cu#L216-L233)). A number turns into a tile as in v5: two neighbouring numbers are the two CTAs of a pair, along M, and the next numbers move along N before the next two rows of tiles.

So the two kernels walk C in different directions:

| | Order of the tiles | Step |
|---|---|---|
| NVIDIA's scheduler | down each column of C, one cluster's tile at a time | the number of clusters launched |
| gau-nernst's v6 | across each pair of rows of C, one pair's tile at a time | 148 CTAs, which is 74 pairs |

For 4096 × 4096 with v6's 128 × 256 tile per CTA, C has 32 × 16 = 512 CTA tiles. 148 × 3 = 444, so 68 CTAs, 34 pairs, do 4 tiles and the other 80 do 3. The last round keeps fewer than half of the SMs busy. NVIDIA's scheduler splits the same 256 pair tiles over 74 clusters in the same proportion, because both are static: the order is fixed before the first tile starts, whichever direction it runs.

Grouping tiles so that neighbours in time share data in L2 is one of the ideas [the article lists](https://gau-nernst.github.io/tcgen05/#closing-remarks) as not tried.

## What the block-scaled kernel adds

The {doc}`block-scaled kernel <../block-scaled/scheduler>` uses the same scheduler, with the same steps in the same order. Three things in its code differ:

- **Where the scheduler is made.** It creates one inside each warp's branch, not one before the branches. Either way each thread holds its own copy, so only the place in the code is different.
- **When the epilogue moves on.** Its epilogue advances after it has stored the tile, like the other two roles.
- **What the coordinate picks.** N also has to pick the right scale factors for B, with an adjustment when the CTA tile is 64 wide, and the MMA warp uses the coordinate to find them in tensor memory.
