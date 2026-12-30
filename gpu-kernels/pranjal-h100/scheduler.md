# Scheduler

## What one scheduler step is

:::{admonition} Question
:class: question

What exactly does one call of `schedule.next()` hand out?
:::

One **cluster tile**: a $256 \times 256$ region of C, made of two CTA tiles stacked along M. It doesn't hand out a K step or a stage. Once a cluster has its tile, each CTA walks the whole of K for its half, $K / B_K = 64$ steps, through the {doc}`input ring <pipelines>`.

The code turns the cluster tile into this CTA's tile with its rank in the pair:

[`matmul_11.cuh`, lines 434–436](https://github.com/pranjalssh/fast.cu/blob/2dfe5e26aecfd9e5f27bf9d5837deea01acda24b/h100/matmul/matmul_11.cuh#L434-L436). Comments marked `>>` are added here.

```cpp
while (schedule.next(num_block_m, num_block_n)) {
    // >> CLUSTER_N = 1: rank_n is 0
    num_block_n = num_block_n * CLUSTER_N + rank_n;
    // >> rank_m 0 or 1: the upper or lower 128 rows of the cluster tile
    num_block_m = num_block_m * CLUSTER_M + rank_m;
```

The rank in the pair comes from a second register, read into the same variable that held the cluster's number:

[`matmul_11.cuh`, lines 379–381](https://github.com/pranjalssh/fast.cu/blob/2dfe5e26aecfd9e5f27bf9d5837deea01acda24b/h100/matmul/matmul_11.cuh#L379-L381). Comments marked `>>` are added here.

```cpp
// >> %cluster_ctarank: 0 or 1, this CTA's place in its cluster
asm volatile("mov.u32 %0, %cluster_ctarank;\n" : "=r"(rank) :);
// >> CLUSTER_N = 1: rank_m is the rank itself
uint32_t rank_m = rank / CLUSTER_N;
// >> always 0 here
uint32_t rank_n = rank % CLUSTER_N;
```

Before this line `rank` is the number of the cluster, which picks the list. After it, `rank` is the CTA's place in the pair, which picks its half of the tile.

## How the list is made

Unlike the schedulers of kernels 6 to 10, which compute the next tile from a formula, kernel 11's order is worked out on the host, once, and handed to the GPU as a list per cluster.

The host walks a Hilbert curve over the grid of cluster tiles. For 4096 that grid is $16 \times 16$, and the curve has $16^2 = 256$ points. It deals the points to the 64 clusters in turn: point 0 to cluster 0, point 1 to cluster 1, and so on, back to cluster 0 after point 63.

[`matmul_11.cuh`, lines 563–598](https://github.com/pranjalssh/fast.cu/blob/2dfe5e26aecfd9e5f27bf9d5837deea01acda24b/h100/matmul/matmul_11.cuh#L563-L598). Comments marked `>>` are added here.

```cpp
void createHilbert(int M, int N, int CORES, int *space) {
    // >> the grid side rounded up to a power of 2: 16
    int dim = (1 << (32 - __builtin_clz(max(M, N) - 1)));
    int core = 0;
    std::vector<std::string> v(dim, std::string(dim, '.'));
    memset(space, -1, sizeof(int)*CORES*SPACE_LEN);
    // >> 64 clusters take the curve in turn
    int FCORES = 64;
    int total = 0;
    std::vector<std::vector<int>> pos(CORES, std::vector<int>());
    for (int i = 0; i < dim*dim; ++i) {
        int x, y;
        // >> point i of the curve
        d2xy(dim, i, x, y);
        // >> skip points outside the grid when it isn't square
        if (x < M && y < N) {
            assert(loc < SPACE_LEN);
            assert(v[x][y] == '.');
            v[x][y] = '*';
            ++total;
            // >> (x = block_m, y = block_n) packed in one int
            pos[core].push_back((x << 16) | y);
            ++core;
            if (core == FCORES) {core = 0;}
        }
    }
    core = FCORES;
    // >> if there are more clusters than 64, move the last tile of some lists to them
    for (int i = 0; i < FCORES; ++i) {
        if (pos.back().size() >= pos[0].size()-1) break;
        pos[core].push_back(pos[i].back());
        pos[i].pop_back();
        ++core;
        if (core == CORES) {core = FCORES;}
    }
    for (int i = 0; i < CORES; ++i) {
        for (int j = 0; j < pos[i].size(); ++j) {
            space[i*SPACE_LEN + j] = pos[i][j];
        }
    }
    assert(total == M*N);
}
```

So with 4096 every cluster gets 4 tiles, and the lists start like this:

| Cluster | 1st tile (m, n) | 2nd | 3rd | 4th |
|---|---|---|---|---|
| 0 | (0, 0) | (0, 8) | (8, 8) | (15, 7) |
| 1 | (1, 0) | (0, 9) | (8, 9) | (14, 7) |
| 2 | (1, 1) | (1, 9) | (9, 9) | (14, 6) |
| … | | | | |
| 63 | (0, 7) | (7, 8) | (15, 8) | (15, 0) |

The coordinates are in cluster tiles, so (m, n) covers rows $256m$ to $256m + 255$ and columns $256n$ to $256n + 255$. Cluster 2's second tile, (1, 9), is shared out like this:

| | Rows of C, and of A | Columns of C, and of B |
|---|---|---|
| Rank 0 | 256–383 | 2304–2559 |
| Rank 1 | 384–511 | 2304–2559 |

![An 8 × 8 Hilbert curve: each quarter fills a 4 × 4 square before moving on](hilbert.svg)

**From a number to a point.** `d2xy` turns the position on the curve into a grid point. It reads the number two bits at a time, from the smallest square up. The two bits say which quarter of the square the point is in, and `rot` turns the square so that the curve comes in and goes out at the right corners:

[`matmul_11.cuh`, lines 550–561](https://github.com/pranjalssh/fast.cu/blob/2dfe5e26aecfd9e5f27bf9d5837deea01acda24b/h100/matmul/matmul_11.cuh#L550-L561). Comments marked `>>` are added here.

```cpp
void d2xy(int n, int d, int& x, int& y) {
    int rx, ry, s, t = d;
    x = y = 0;
    // >> s: the side of the square built so far, 1, 2, 4, ...
    for (s = 1; s < n; s *= 2) {
        // >> the two bits that pick a quarter
        rx = 1 & (t/2);
        ry = 1 & (t ^ rx);
        // >> turn what is there already
        rot(s, x, y, rx, ry);
        // >> then move it into its quarter
        x += s * rx;
        y += s * ry;
        t /= 4;
    }
}
```

On a 2 × 2 grid the points are (0, 0), (0, 1), (1, 1), (1, 0). Each step moves by one row or one column, and that stays true at every size.

**What the order buys.** At the $s$-th call of `next()`, cluster $c$ is on curve point $64s + c$. So in each round all 64 clusters work on one stretch of 64 consecutive points of the curve. For a $16 \times 16$ grid, a stretch of 64 starting at a multiple of 64 is exactly one $8 \times 8$ quarter of the grid. Round 0 is the quarter at rows 0–7 and columns 0–7, round 1 rows 0–7 and columns 8–15, round 2 rows 8–15 and columns 8–15, and round 3 rows 8–15 and columns 0–7. Inside a round, all the clusters need only 8 strips of A and 8 strips of B, $8 \cdot 256$ rows and columns each, and consecutive rounds share one side of their square. A round is a way of counting, not a step the clusters take together. Nothing synchronises them, so one cluster can start round 2 while a slower one is still in round 1.

## How a cluster reads its list

The whole table goes to global memory once. Each CTA copies its cluster's list into shared memory at the start, 128 entries, one per thread of the first 128:

[`matmul_11.cuh`, lines 358–361](https://github.com/pranjalssh/fast.cu/blob/2dfe5e26aecfd9e5f27bf9d5837deea01acda24b/h100/matmul/matmul_11.cuh#L358-L361). Comments marked `>>` are added here.

```cpp
uint32_t rank;
// >> %clusterid.x: which cluster of the grid this is
asm volatile("mov.u32 %0, %clusterid.x;\n" : "=r"(rank) :);
// Load schedule for this SM
// >> both CTAs of a cluster copy the same list
if (threadIdx.x < SPACE_LEN) space[threadIdx.x] = dspace[rank*SPACE_LEN+threadIdx.x];
```

[`matmul_11.cuh`, line 377](https://github.com/pranjalssh/fast.cu/blob/2dfe5e26aecfd9e5f27bf9d5837deea01acda24b/h100/matmul/matmul_11.cuh#L377).

```cpp
Schedule<2, NUM_SM/CLUSTERS, BM*CLUSTER_M, BN*CLUSTER_N, 16/CLUSTER_M, 8/CLUSTER_N> schedule(M, N, rank, &space[0]);
```

Then `next()` just reads the list in order until it meets `-1`, the fill value for an unused entry:

[`matmul_11.cuh`, lines 309–332](https://github.com/pranjalssh/fast.cu/blob/2dfe5e26aecfd9e5f27bf9d5837deea01acda24b/h100/matmul/matmul_11.cuh#L309-L332). Comments marked `>>` are added here.

```cpp
template<int NUM_SM, int BM, int BN, int TM, int TN>
struct Schedule<2, NUM_SM, BM, BN, TM, TN> {
    int it;
    int *space;

    __device__ __forceinline__ Schedule(int M, int N, int block, int *_space) {
        it = 0;
        space = _space;
    }

    __device__ __forceinline__ bool next(int &block_m, int& block_n) {
        // >> at most SPACE_LEN = 128 tiles per cluster
        if (it >= SPACE_LEN) {
            return false;
        }
        int now = space[it];
        // >> -1: the list is over
        if (now == -1) {
            return false;
        }
        // >> m in the high 16 bits, n in the low 16
        block_m = now >> 16;
        block_n = (now & ((1<<16)-1));
        ++it;
        return true;
    }
};
```

The template arguments `NUM_SM/CLUSTERS`, `BM*CLUSTER_M` and so on are left over from the formula schedulers and aren't used by this version.

## One scheduler per role

:::{admonition} Question
:class: question

The producer and the consumers each have a `while (schedule.next(...))` loop. Do they share one schedule?
:::

They share one `schedule` object in the source, but each thread has its own copy of it in registers, so each loop has its own cursor `it`. The producer thread and the consumer threads read the same list in the same order, so they agree on every tile without telling one another. The producer just gets there earlier: it can start loading tile $i + 1$ while the consumers still compute tile $i$, as far ahead as the three stages allow.

[`matmul_11.cuh`, lines 395–397](https://github.com/pranjalssh/fast.cu/blob/2dfe5e26aecfd9e5f27bf9d5837deea01acda24b/h100/matmul/matmul_11.cuh#L395-L397).

```cpp
while (schedule.next(num_block_m, num_block_n)) {
    num_block_n = num_block_n * CLUSTER_N + rank_n;
    num_block_m = num_block_m * CLUSTER_M + rank_m;
```

[`matmul_11.cuh`, lines 434–436](https://github.com/pranjalssh/fast.cu/blob/2dfe5e26aecfd9e5f27bf9d5837deea01acda24b/h100/matmul/matmul_11.cuh#L434-L436).

```cpp
while (schedule.next(num_block_m, num_block_n)) {
    num_block_n = num_block_n * CLUSTER_N + rank_n;
    num_block_m = num_block_m * CLUSTER_M + rank_m;
```

## Static, not a queue

The whole order is fixed before the kernel starts. Each cluster owns its list, and a fast cluster can't take a tile from a slow one. With 4096 every list has 4 tiles, so the work is balanced exactly. With other sizes some clusters get one tile more than others, and the code's rebalancing step only applies when there are more than 64 clusters.

:::{admonition} Going further
:class: my-more

`createHilbert` asserts `loc < SPACE_LEN`, but the file has no variable called `loc`. So it compiles only with asserts turned off (`-DNDEBUG`), and then none of its run-time asserts are checked. Nothing tests that a cluster's list fits in its 128 entries. At 4096 a list has 4 entries, far below the limit.
:::

## How the schedulers changed

| Kernels | Scheduler | Order |
|---|---|---|
| 2–5 | one tile per block, `blockIdx.x` | row by row of tiles, as many blocks as tiles |
| 6–10 | `Schedule<1>`: tile $= it \cdot$ `NUM_SM` $+ b$ inside $16 \times 8$ groups | one group of 128 tiles per round |
| 11–12 | `Schedule<2>`: a list per cluster, from a Hilbert curve | one stretch of the curve per round |

The group scheduler of kernels 6 to 10, for comparison:

[`matmul_6.cuh`, lines 284–312](https://github.com/pranjalssh/fast.cu/blob/2dfe5e26aecfd9e5f27bf9d5837deea01acda24b/h100/matmul/matmul_6.cuh#L284-L312).

```cpp
template<int NUM_SM, int BM, int BN, int TM, int TN>
struct Schedule<1, NUM_SM, BM, BN, TM, TN> {
    int block;
    int it;
    int total_blocks_m;
    int total_blocks_n;

    __device__ __forceinline__ Schedule(int M, int N, int _block) {
        block = _block;
        it = 0;
        total_blocks_m = M/BM;
        total_blocks_n = N/BN;
        assert(total_blocks_m%TM == 0 && total_blocks_n%TN == 0);
    }

    __device__ __forceinline__ int next() {
        int num = it*NUM_SM + block;
        if (num >= total_blocks_m*total_blocks_n) return -1;

        int cur_tile = num / (TM*TN);
        int cur_tile_pos = num % (TM*TN);
        int m = TM*(cur_tile / (total_blocks_n/TN));
        int n = TN*(cur_tile % (total_blocks_n/TN));
        m += cur_tile_pos / TN;
        n += cur_tile_pos % TN;
        ++it;
        return m*total_blocks_n + n;
    }
};
```

## Why 128 and not 132

`NUM_SM = 128` leaves four of the H100's 132 SMs idle. With clusters of 2, that is 64 clusters, and 256 cluster tiles for 4096 divide into 4 each. With 66 clusters the 256 tiles would still take four rounds, three full ones and a last one with 58 of the 66 clusters busy, so at this size the extra four SMs would add nothing. The host code also deals the curve to 64 clusters first and only then moves tiles to any others. The article measured the same effect for kernel 6: 660 TFLOP/s on 128 SMs, 655 on 132.
