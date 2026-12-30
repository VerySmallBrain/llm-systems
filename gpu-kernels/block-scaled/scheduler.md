# Scheduler

## What one scheduler step is

:::{admonition} Question
:class: question

What exactly does one scheduler iteration represent?
:::

Not an AB stage, not a `bK`, and not an epilogue subtile. It represents a **complete output work tile**—the logical `bM × bN` result tile that will eventually be fully accumulated across K.

The scheduler therefore answers *which output work tile is assigned to this CTA / CTA pair*; it does not directly specify an A tile, B tile, scale-factor tile, accumulator subtile, or C subtile.

The scheduler does **not** schedule the K reduction. Once the M/N/L work tile is fixed, reduction over K proceeds independently through the mainloop's `K / bK` iterations and AB-pipeline state.

## How the next tile is picked

NVIDIA's scheduler numbers the output tiles down each column of C, then moves to the next column. Each number covers one cluster's worth of tiles. The rule has three parts:

- **Start:** a cluster begins at its own number in the grid.
- **Next:** it jumps ahead by the number of clusters that were launched. That number is fixed at launch, so it doesn't change when a cluster finishes early.
- **Stop:** it ends when its number goes past the last tile.

Take a 512 × 256 output with 128 × 128 tiles. That is 4 rows and 2 columns, so 8 tiles. With three clusters of one CTA each:

| Cluster | First tile | Second | Third |
|---|---|---|---|
| 0 | 0: row 0, column 0 | 3: row 3, column 0 | 6: row 2, column 1 |
| 1 | 1: row 1, column 0 | 4: row 0, column 1 | 7: row 3, column 1 |
| 2 | 2: row 2, column 0 | 5: row 1, column 1 | none |

The whole order is fixed before the first tile starts, so this is not a queue. Each cluster owns its list of tiles, and a fast cluster can't take one from a slow one.

Cluster Launch Control works more like a queue. A cluster asks for its next tile when it is free, so which cluster gets which tile is not decided in advance. It asks by trying to cancel a cluster that has not launched yet. If the cancel succeeds, it takes over that cluster's tile. A faster cluster can end up doing more tiles.

## One scheduler per warp role

:::{admonition} Question
:class: question

Is the scheduler per CTA or GPU? What distinguishes the scheduler across different CTAs?
:::

All CTAs receive the same `tile_sched_params` and `grid_dim`, and their `block_idx` values distinguish them. The scheduler is instantiated per warp. Each specialized warp branch constructs its own StaticPersistentTileScheduler using the same `tile_sched_params`, the CTA’s `block_idx`, and `grid_dim`. The scheduler state/cursor is therefore local to the executing warp role, while the resulting work stream is **CTA-derived** because `block_idx` distinguishes one CTA from another.

`grid_dim` describes the common launched grid, while `tile_sched_params` were constructed from the tiled C problem and cluster shape.

| | Warps in the same CTA | Different CTAs |
|---|---|---|
| `tile_sched_params` | same | same |
| `grid_dim` | same | same |
| `block_idx` | same | **different** |
| Work sequence | same | different |
| Scheduler cursor | independent | independent |

Although the specialized warp roles reconstruct corresponding scheduler streams from the same CTA-derived scheduling state, their scheduler cursors are not themselves the mechanism that keeps execution aligned. That coordination emerges from the producer-consumer dependencies of the pipelines.

One scheduler per warp works as a mental model because no scheduler object is shared. The threads of each branch compute the same warp-uniform scheduler state from the same inputs, and the scheduler takes no warp-role argument. Each role advances its own cursor when it reaches the end of its part of the tile, so a pipeline wait can hold one role back while another moves on.

## Two CTAs, one tile

In the 2-CTA configuration, two adjacent CTA-sized regions along M form one logical MMA tile. The source computes an index that distinguishes the two participants:

```py
bidx, bidy, bidz = cute.arch.block_idx()
mma_tile_coord_v = bidx % cute.size(tiled_mma.thr_id.shape)
is_leader_cta = mma_tile_coord_v == 0
```

For 1-CTA MMA, cute.size(tiled_mma.thr_id.shape) == 1, so every CTA has `mma_tile_coord_v` == 0 and is therefore the leader.

Later, still before the warp-specialized code, that index selects each CTA’s MMA tensor partitions:

```py
thr_mma = tiled_mma.get_slice(mma_tile_coord_v)
thr_mma_sfb = tiled_mma_sfb.get_slice(mma_tile_coord_v)
```

In 2-CTA mode, CTA-level M indices `2q` and `2q + 1` both map to logical MMA M index `q`. Their partitioned tensor views distinguish the two CTA-sized M regions that together form that logical tile.

Both CTAs still instantiate and walk their scheduler loop. The leader performs `acc_pipeline.producer_acquire(...)`, waits on the AB stage, performs the SFA/SFB `tcgen05.cp` copies, issues the cute.gemm(...) that maps to the `tcgen05.mma` work, releases the consumed AB stage, and finally commits the completed ACC stage.

In NVIDIA's example, C has 32 rows and 64 columns of pair tiles. Take tile number 34. 34 = 1 × 32 + 2, so it is row 2 of column 1.

The leader has CTA row 4: rows 512–639 of C, columns 128–255. The other CTA has CTA row 5: rows 640–767, the same columns.

## The loop every warp runs

```py
tile_sched = utils.StaticPersistentTileScheduler.create(
    tile_sched_params, cute.arch.block_idx(), cute.arch.grid_dim()
)
work_tile = tile_sched.initial_work_tile_info()

while work_tile.is_valid_tile:
    # Get tile coord from tile scheduler
    cur_tile_coord = work_tile.tile_idx
    mma_tile_coord_mnl = (
        cur_tile_coord[0] // cute.size(tiled_mma.thr_id.shape),
        cur_tile_coord[1],
        cur_tile_coord[2],
    )

    # ... this warp's work on the tile ...

    # Advance to next tile
    tile_sched.advance_to_next_work()
    work_tile = tile_sched.get_current_work()
```

| Use of `mma_tile_coord_mnl` | Boundary before `advance_to_next_work()` |
|---|---|
| **TMA load warp**<br>Selects A/SFA by M/L and B/SFB by N/L. The partitioned views translate the output-tile coordinate into source regions while retaining K for the load loop. SFB has an additional N-index adjustment when the CTA tile width is 64. | Has **issued** the A, B, SFA, and SFB loads for every K tile. The final TMA transfers may still be in flight. |
| **MMA warp**<br>Associates the AB stages and selected ACC stage with the current output work tile. The N coordinate also adjusts SFB TMEM addressing for certain tile shapes. | Has finished the K loop. The leader CTA has issued the ACC producer commit, and both CTAs have advanced their ACC producer state. MMA work may still be asynchronous. |
| **Epilogue warps**<br>Select the matching partitioned C destination with `bSG_gC_partitioned[..., *mma_tile_coord_mnl]`. | Have processed every epilogue subtile, issued its TMA store, and released the ACC stage according to the active path. C stores may still be in flight. |

## What each warp does with its tile

**TMA load warp**

```py
# M selects A and SFA
# N selects B and SFB
# K is kept for the loop below
tAgA_slice = tAgA[
    (None, mma_tile_coord_mnl[0], None, mma_tile_coord_mnl[2])
]
tBgB_slice = tBgB[
    (None, mma_tile_coord_mnl[1], None, mma_tile_coord_mnl[2])
]
tAgSFA_slice = tAgSFA[
    (None, mma_tile_coord_mnl[0], None, mma_tile_coord_mnl[2])
]

# SFB needs an adjustment
# when the CTA tile is 64 wide
slice_n = mma_tile_coord_mnl[1]
if cutlass.const_expr(self.cta_tile_shape_mnk[1] == 64):
    slice_n = mma_tile_coord_mnl[1] // 2
tBgSFB_slice = tBgSFB[(None, slice_n, None, mma_tile_coord_mnl[2])]

# K restarts at 0
# the stage index carries on
ab_producer_state.reset_count()

for k_tile in cutlass.range(0, k_tile_cnt, 1, unroll=1):
    # wait for a free input stage
    # load A, B, SFA and SFB into it
    ab_producer_state.advance()
```

**MMA warp**

```py
# select this tile's ACC stage
# shift SFB for some tile widths
ab_consumer_state.reset_count()

# hold one accumulator stage
# for the whole tile
if is_leader_cta:
    acc_pipeline.producer_acquire(acc_producer_state)

for k_tile in range(k_tile_cnt):
    if is_leader_cta:
        # wait for a full input stage
        # copy SFA and SFB to TMEM
        # issue the multiplies
        ab_pipeline.consumer_release(ab_consumer_state)
    ab_consumer_state.advance()

if is_leader_cta:
    acc_pipeline.producer_commit(acc_producer_state)
acc_producer_state.advance()
```

**Epilogue warps**

```py
# where this tile goes in C
bSG_gC = bSG_gC_partitioned[
    (None, None, None, *mma_tile_coord_mnl)
]

acc_pipeline.consumer_wait(acc_consumer_state)

# join EPI_M and EPI_N into one mode, so mode 3 counts every subtile
tTR_tAcc = cute.group_modes(tTR_tAcc, 3, cute.rank(tTR_tAcc))
bSG_gC = cute.group_modes(bSG_gC, 1, cute.rank(bSG_gC))
subtile_cnt = cute.size(tTR_tAcc.shape, mode=[3])
num_prev_subtiles = tile_sched.num_tiles_executed * subtile_cnt

for subtile_idx in cutlass.range(subtile_cnt):
    # keeps counting across tiles
    c_buffer = (num_prev_subtiles + subtile_idx) % self.num_c_stage
    # TMEM to registers
    # registers to sC[c_buffer]
    # make the writes visible to TMA
    # warp 0 issues the store

# the overlapping case releases
# earlier, inside the loop
if cutlass.const_expr(not self.overlapping_accum):
    acc_pipeline.consumer_release(acc_consumer_state)
    acc_consumer_state.advance()
```

When the tiles run out, the TMA warp waits until its last input stage has been freed. The leader's MMA warp does the same for its last accumulator, and the epilogue, after freeing TMEM, waits for TMA to finish reading the remaining shared-memory sources.

## When the AB buffers hold the next tile

:::{admonition} Question
:class: question

How does the scheduler interact with the AB pipeline?
:::

If the MMA warp does have a free ACC stage to produce into, then the AB pipeline can progress through all `k_tile_cnt` `bK` tiles for the current CTA/pair-CTA work tile. The MMA warp, as the consumer of the AB pipeline, can consume and release the stage buffers as those `bK` tiles are processed, since we have already established that it has an ACC stage to accumulate into.

After the TMA warp issues the load for the final `bK` tile, `ab_producer_state.advance()` advances `ab_producer_state.index` to the next physical stage in the circular AB buffer. That physical stage becomes the starting stage for the next CTA/pair-CTA work tile. The tile scheduler then calls `advance_to_next_work()` to advance to the next work tile. At the beginning of that next iteration, `ab_producer_state.reset_count()` resets the logical `bK` count, `ab_producer_state.count`, to 0, while `ab_producer_state.index` remains at the next physical stage reached by the preceding `advance()`.

A future output tile's inputs can occupy available AB stages even while the MMA branch is blocked on accumulator storage, but the producer eventually reaches a stage whose previous generation has not been released.
