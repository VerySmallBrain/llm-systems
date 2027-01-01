# Scheduler

`gemm9.cuh` has no scheduler object like CUTLASS's `StaticPersistentTileScheduler` (see the {doc}`block-scaled scheduler <../block-scaled/scheduler>`). The kernel's part is a plain persistent loop, and the decisions are made on the host, which writes the order of the tiles into a table before the launch.

## One step is one output tile

A step of the loop is one 256 × 256 tile of C, done by a pair of CTAs, over all of K. As in the block-scaled kernel, the scheduler never splits K: the main loop walks the 10 groups and the tail by itself.

## The loop in the kernel

Every role runs the same loop over persistent steps `t`, starting at its cluster's number and stepping by the number of clusters:

[`gemm9.cuh`, lines 1285–1317](https://github.com/pranjalssh/fast.cu/blob/2dfe5e26aecfd9e5f27bf9d5837deea01acda24b/gb300/nvfp4/gemm9.cuh#L1285-L1317). Comments marked `>>` are added here.

```cpp
// Persistent cluster index. The device always sees the grid in CTA units
// (2, 1, clusters) regardless of the host-side launch-unit regime.
const bool grid_z      = (gridDim.z > 1);
// >> 76 clusters at 152 SMs
const int num_clusters = grid_z ? int(gridDim.z) : int(gridDim.x) / 2;
const int cluster_id   = grid_z ? int(blockIdx.z) : int(blockIdx.x) / 2;

// Placement audit (blog: the L2 trick): one predicated atom.global.add checks
// this SM's censused side against the plan's side for this cluster slot,
// on every launch, timed runs included. A nonzero counter voids the run.
{
    unsigned smid;
    asm volatile("mov.u32 %0, %%smid;" : "=r"(smid));
    // >> check that this cluster's SMs are on the side the plan expects
    const unsigned bad = unsigned(tid == 0) &
            unsigned(l2a_sm_side[smid] != l2a_cluster_side[cluster_id]);
    asm volatile(
        "{\n\t.reg .pred p;\n\t.reg .u32 old;\n\t"
        "setp.ne.u32 p, %1, 0;\n\t"
        "@p atom.global.add.u32 old, [%0], 1;\n\t}"
        :: "l"(&l2a_placement_errors), "r"(bad) : "memory");
}

// Which output tile does persistent work item `t` process?
auto tile_of = [&](int t) -> int {
    // The ownership schedule is data: a small constant table built on the
    // host. to_uniform keeps its decode on the uniform register datapath.
    // >> the epilogue reads the table through redux.sync, so the result counts as uniform
    return int(to_uniform(uint32_t(l2a_route_tables[table_offset + t])));
};

auto producer_tile_of = [&](int t) -> int {
    // This loop runs only on lane 0, so its route-table load is already
    // scalar. tile_of() instead performs a warp-wide uniform reduction.
    // >> the producer warps run on one lane, so a plain load is enough
    return int(l2a_route_tables[table_offset + t]);
};
```

| Role | Reads the table? | Uses |
|---|---|---|
| Warp 5, A and B | `producer_tile_of` | the tile's row and column to place the loads |
| Warp 6, scales | `producer_tile_of` | the same |
| Warp 4, MMA | no | only the number of steps: its operands arrive through the rings |
| Warps 0–3, epilogue | `tile_of` | where in C to store |

Every role walks the same `t`, and those that need the tile's place read it from the same table. So they agree on the tile without talking. The block-scaled page makes the same point about CUTLASS's per-warp schedulers.

For 1,024 tiles over 76 clusters, the first 36 clusters do 14 tiles and the other 40 do 13.

One table entry, followed to rows and columns: tile 81 is `81 % 32` = row 17 and `81 / 32` = column 2 of the grid.

| | Rows of A, and of C | Rows of B it loads | Columns of C it stores |
|---|---|---|---|
| Even CTA | 4352–4479 | 512–639 | 512–767 |
| Odd CTA | 4480–4607 | 640–767 | 512–767 |

Each CTA loads half of B's 256 rows, but stores all 256 columns of its own 128 rows of C.

## The table

`table[t]` is the tile for step `t`, written as `m_row + n_col × 32`. Before Optimisation 9 the table was simply `t`, which goes down M first. The host builds it in five steps.

**1. Which side each SM is on.** A probe times one dependent atomic from every SM to one address. The times fall into two groups, the near side and the far side of the L2 (see [the article](https://cudaforfun.substack.com/p/outperforming-cublas-on-nvfp4), *The L2 is Actually Two Caches*).

**2. Which SMs each cluster lands on.** A small kernel with the same cluster shape, block size and shared memory as the GEMM records the SM of every CTA:

[`gemm9.cuh`, lines 1639–1655](https://github.com/pranjalssh/fast.cu/blob/2dfe5e26aecfd9e5f27bf9d5837deea01acda24b/gb300/nvfp4/gemm9.cuh#L1639-L1655). Comments marked `>>` are added here.

```cpp
// Cluster->SM census probe: same cluster shape, block shape, and full smem
// >> same footprint, so the same clusters land on the same SMs
// footprint as the GEMM kernel, so the persistent grid lands on the same
// physical SM assignment the timed launches will get.
__global__
NVFP4_BLOCK_ATTR
__cluster_dims__(2, 1, 1)
__launch_bounds__(TB_SIZE, 1)
void l2a_cluster_probe(unsigned* smids) {
    extern __shared__ char pad[];
    if (threadIdx.x != 0) return;
    pad[0] = 0;
    unsigned rank, smid;
    asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(rank));
    asm volatile("mov.u32 %0, %%smid;" : "=r"(smid));
    const int cluster = gridDim.z > 1 ? int(blockIdx.z) : int(blockIdx.x) / 2;
    // >> cluster number → SM
    smids[cluster * CTA_GROUP + int(rank)] = smid;
}
```

Both CTAs of a cluster must be on the same side, or the host stops.

**3. How many tiles each cluster does.** That follows from the stride alone:

[`gemm9.cuh`, lines 2236–2243](https://github.com/pranjalssh/fast.cu/blob/2dfe5e26aecfd9e5f27bf9d5837deea01acda24b/gb300/nvfp4/gemm9.cuh#L2236-L2243).

```cpp
inline std::vector<int> cluster_trips(int clusters, int total_work) {
    std::vector<int> trips(clusters, 0);
    for (int cluster = 0; cluster < clusters; ++cluster)
        for (int work = cluster; work < total_work; work += clusters)
            ++trips[cluster];
    const int trip_floor = total_work / clusters;
    const int long_trips = total_work % clusters;
    const int trip_ceil = trip_floor + (long_trips != 0);
```

**4. Which rows each side owns.** The rows of tiles are split in proportion to the tiles each side's clusters will do:

[`gemm9.cuh`, lines 2268–2293](https://github.com/pranjalssh/fast.cu/blob/2dfe5e26aecfd9e5f27bf9d5837deea01acda24b/gb300/nvfp4/gemm9.cuh#L2268-L2293). Comments marked `>>` are added here.

```cpp
inline bool make_owned_partition(const Census& census,
                                 const std::vector<int>& trips,
                                 int mblocks, int nblocks, OwnedPartition* out) {
    OwnedPartition p;
    for (int side = 0; side < 2; ++side)
        for (const int cluster : census.clusters_by_side[side])
            p.side_work[side] += trips[cluster];
    const int total_work = mblocks * nblocks;
    if (p.side_work[0] + p.side_work[1] != total_work) std::abort();
    // >> side 0 owns this many whole rows
    p.boundary_row = p.side_work[0] / nblocks;
    // >> and the first boundary_n tiles of the next row
    p.boundary_n = p.side_work[0] % nblocks;
    if (p.boundary_row <= 0 || p.boundary_row >= mblocks ||
        (p.boundary_n != 0 && p.boundary_row + 1 >= mblocks)) {
        return false;   // grid too small to own — the caller falls back
    }
    for (int n = 0; n < nblocks; ++n) {
        for (int mrow = 0; mrow < p.boundary_row; ++mrow)
            // >> side 0's tiles, down M first within each column
            p.pool_tiles[0].push_back(mrow + n * mblocks);
        if (p.boundary_n != 0 && n < p.boundary_n)
            p.pool_tiles[0].push_back(p.boundary_row + n * mblocks);
        if (p.boundary_n != 0 && n >= p.boundary_n)
            p.pool_tiles[1].push_back(p.boundary_row + n * mblocks);
        for (int mrow = p.boundary_row + (p.boundary_n != 0); mrow < mblocks;
             ++mrow)
            // >> side 1 takes the rest
            p.pool_tiles[1].push_back(mrow + n * mblocks);
    }
```

Take a GPU with 38 clusters per side, 18 of them long on side 0. Side 0 does $18 \times 14 + 20 \times 13 = 512$ tiles, exactly 16 rows, and side 1 the other 16. With an uneven split, one row is shared, cut along N.

**5. The order within each side.** For the 8192 cube, the host walks the whole grid in 8 × 8 pockets and gives each side the tiles of its own rows, in that order:

[`gemm9.cuh`, lines 2510–2525](https://github.com/pranjalssh/fast.cu/blob/2dfe5e26aecfd9e5f27bf9d5837deea01acda24b/gb300/nvfp4/gemm9.cuh#L2510-L2525). Comments marked `>>` are added here.

```cpp
inline std::vector<int> pocket_order(int R, int C, int mblocks, int nblocks) {
    std::vector<int> order;
    order.reserve(size_t(mblocks) * nblocks);
    const int prows = (mblocks + R - 1) / R;
    const int pcols = (nblocks + C - 1) / C;
    for (int pi = 0; pi < prows; ++pi)
        for (int t = 0; t < pcols; ++t) {
            // >> the pockets of each band of 8 rows serpentine
            const int pj = pi % 2 ? pcols - 1 - t : t;
            const int m1 = std::min((pi + 1) * R, mblocks);
            const int n1 = std::min((pj + 1) * C, nblocks);
            // >> within a pocket, N goes fastest: 8 tiles that share the same rows of A
            for (int m = pi * R; m < m1; ++m)
                for (int n = pj * C; n < n1; ++n)
                    order.push_back(m + n * mblocks);
        }
    return order;
}
```

[`gemm9.cuh`, lines 2529–2537](https://github.com/pranjalssh/fast.cu/blob/2dfe5e26aecfd9e5f27bf9d5837deea01acda24b/gb300/nvfp4/gemm9.cuh#L2529-L2537). Comments marked `>>` are added here.

```cpp
inline std::array<std::vector<int>, 2> side_filter(
        const std::vector<int>& order, const OwnedPartition& part, int mblocks) {
    std::array<std::vector<int>, 2> pools;
    for (const int tile : order) {
        const int mrow = tile % mblocks, n = tile / mblocks;
        // >> a tile goes to the side that owns its row
        const int side = mrow < part.boundary_row ? 0
                       : mrow > part.boundary_row ? 1
                       : (part.boundary_n != 0 && n < part.boundary_n) ? 0 : 1;
        pools[side].push_back(tile);
```

Then each side's clusters take its tiles in turns, keeping each cluster's count:

[`gemm9.cuh`, lines 2333–2337](https://github.com/pranjalssh/fast.cu/blob/2dfe5e26aecfd9e5f27bf9d5837deea01acda24b/gb300/nvfp4/gemm9.cuh#L2333-L2337). Comments marked `>>` are added here.

```cpp
for (int work = cluster; work < total_work;
     work += clusters, ++trip) {
    // >> count clusters per side: at step trip, those still running take the next tiles of its list
    const int pool_index = rank + trip * count;
    if (pool_index >= work_count) std::abort();
    table[work] = pool[pool_index];
```

So in each round of the persistent loop, the 38 clusters of a side take the next 38 tiles of that side's list. That is more than half of an 8 × 8 pocket, about five rows of 8 tiles: five 256-row blocks of A, each re-read by 8 neighbouring tiles from the same side.

![Rows owned by one side, visited in 8 × 8 pockets](owned-pockets.svg)

**Checks.** The host proves that every tile appears exactly once, that each row is requested from one side only, except the shared boundary row, and that every column is requested from both sides, so B stays shared:

[`gemm9.cuh`, lines 2357–2384](https://github.com/pranjalssh/fast.cu/blob/2dfe5e26aecfd9e5f27bf9d5837deea01acda24b/gb300/nvfp4/gemm9.cuh#L2357-L2384).

```cpp
// The ownership contract: exactly-once coverage; every M row's requesters
// side-pure (split at the boundary row); every N column visited by both
// sides (B stays shared by everyone).
inline bool verify_owned(const std::vector<int>& table, const Census& census,
                         int mblocks, int nblocks, const OwnedPartition& part) {
    const int total_work = mblocks * nblocks;
    std::vector<unsigned char> visits(total_work, 0);
    std::vector<unsigned> m_masks(mblocks, 0), n_masks(nblocks, 0);
    for (int cluster = 0; cluster < census.clusters; ++cluster) {
        const unsigned side_bit = 1u << census.cluster_side[cluster];
        for (int work = cluster; work < total_work; work += census.clusters) {
            const int tile = table[work];
            if (tile < 0 || tile >= total_work || visits[tile]++) return false;
            m_masks[tile % mblocks] |= side_bit;
            n_masks[tile / mblocks] |= side_bit;
        }
    }
    if (std::find(visits.begin(), visits.end(), 0) != visits.end())
        return false;
    for (int mrow = 0; mrow < mblocks; ++mrow) {
        unsigned want = mrow < part.boundary_row ? 1u : 2u;
        if (part.boundary_n != 0 && mrow == part.boundary_row) want = 3u;
        if (m_masks[mrow] != want) return false;
    }
    return std::find_if(n_masks.begin(), n_masks.end(),
                        [](unsigned mask) { return mask != 3u; }) ==
           n_masks.end();
}
```

It writes the table to constant memory and reads it back before the run.

## Choosing the order

[`gemm9.cuh`, lines 2631–2648](https://github.com/pranjalssh/fast.cu/blob/2dfe5e26aecfd9e5f27bf9d5837deea01acda24b/gb300/nvfp4/gemm9.cuh#L2631-L2648). Comments marked `>>` are added here.

```cpp
// Own the sides always. The 32x32 grid uses the measured 8x8 winner. Other
// grids below the reorder knee keep the plain owned order; past it, pick by
// aspect. The knee sits between the measured ~99 MB still-loses and ~159 MB
// wins points; 128 MiB (both L2 sides) is the threshold this file ships.
inline ScheduleMode pick_schedule(size_t operand_read_bytes, int mblocks,
                                  int nblocks) {
    // >> 128 MiB: the size of both halves of the L2 together
    constexpr size_t REORDER_KNEE = size_t(128) << 20;
    if (operand_read_bytes < REORDER_KNEE) {
        if (mblocks == 32 && nblocks == 32)
            // >> the 8192 cube is a 32 × 32 grid below the knee: owned rows in 8 × 8 pockets
            return ScheduleMode::OWNED_POCKET_8x8;
        return ScheduleMode::OWNED_PLAIN;
    }
    const int lo = std::min(mblocks, nblocks);
    const int hi = std::max(mblocks, nblocks);
    if (lo >= 48 && hi * 4 <= lo * 5)
        // >> larger near-square grids: owned rows in 8 × 4 pockets
        return ScheduleMode::OWNED_POCKET_8x4;   // aspect <= 1.25
    // >> otherwise a Hilbert curve within each side's rows
    return ScheduleMode::HILBERT_IN_OWNED;
}
```

At 8192 the operands are 64 MiB of FP4 and 8 MiB of scales, under the knee, so the 32 × 32 rule applies.

## When the plan doesn't hold

The plan assumes that cluster `k` runs on the same side of the L2 at every launch as it did in step 2. It may be a different SM, as long as the side is the same. The check at the start of the kernel (line 1291) counts every CTA whose SM is on the wrong side. `main.cu` reads the count after a measurement, and a nonzero count voids it and stops the program. If the grid is too small to split, `make_owned_partition` fails, and the host falls back to the plain order.

## Compared with the H100 rung

{doc}`Pranjal's H100 kernel <../pranjal-h100/scheduler>` also used a table built on the host, filled along a Hilbert curve. Here a Hilbert curve was tried too, and at 8192 it did no better than pockets. The new ingredient is not the shape of the walk but which SMs walk which rows.
