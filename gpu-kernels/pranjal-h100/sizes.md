# Sizes and buffers

The code from Pranjal's `matmul_11.cuh` on this page uses your variable names: {doc}`all the changes <source>`.

These pages take apart the last kernel of Pranjal Shankhdhar's article [Outperforming cuBLAS on H100: a Worklog](https://cudaforfun.substack.com/p/outperforming-cublas-on-h100-a-worklog), [`matmul_11.cuh`](https://github.com/pranjalssh/fast.cu/blob/2dfe5e26aecfd9e5f27bf9d5837deea01acda24b/h100/matmul/matmul_11.cuh): first its sizes, then its tensors, its scheduler and its pipelines. They follow the code at commit `2dfe5e2`, not the article's description of it.

The article builds up to it in eleven kernels, and the kernel numbers on these pages are the article's: kernel *n* is the file `matmul_n.cuh`. `matmul_11.cuh` is included from [`matmul.cu`](https://github.com/pranjalssh/fast.cu/blob/2dfe5e26aecfd9e5f27bf9d5837deea01acda24b/h100/matmul.cu), which provides `bf16`, `CEIL_DIV`, `cudaCheck` and the CUDA headers. It has to be compiled with `-DNDEBUG`, as the repository's Makefile does. With asserts on, line 575 stops the build, because it checks a variable `loc` that the file never declares.

Every buffer here has a fixed size, and those sizes decide how far the producer can run ahead of the consumers. So they come first.

The settings are the ones `runKernel11` hard-codes:

[`matmul_11.cuh`, lines 600–608](https://github.com/pranjalssh/fast.cu/blob/2dfe5e26aecfd9e5f27bf9d5837deea01acda24b/h100/matmul/matmul_11.cuh#L600-L608).

```cpp
void runKernel11(int M, int N, int K, bf16 *A, bf16 *B, bf16 *C, int *DB) {
    constexpr int BM = 128;
    constexpr int BN = 256;
    constexpr int BK = 64;
    constexpr int NUM_THREADS = 128*3;
    constexpr int QSIZE = 3;
    constexpr int CLUSTER_M = 2;
    constexpr int CLUSTER_N = 1;
    constexpr int NUM_SM = 128;
```

| Setting | Value |
|---|---|
| A, B, C | BF16; A row-major ($M \times K$), B and C column-major |
| Accumulator | FP32, in registers |
| $M \times N \times K$ | 4096 × 4096 × 4096 in the benchmark |
| Grid | 128 CTAs = 64 clusters of 2, one CTA per SM, persistent |
| Threads per CTA | 384: one producer warpgroup, two consumer warpgroups |

## The tile

| | In the code | Size |
|---|---|---|
| One CTA's output tile | `BM × BN` | 128 × 256 |
| Each consumer's part of it | `WGM × BN` | 64 × 256 |
| One cluster's output tile | `BM·CLUSTER_M × BN·CLUSTER_N` | 256 × 256, the two CTAs stacked along M |
| One K step | `BK` | 64, done as four `wgmma` of $k = 16$ |
| K steps per output tile | `NK = K / BK` | 4096 / 64 = 64 |
| One `wgmma` | `m64n256k16` | $2 \cdot 64 \cdot 256 \cdot 16 = 524{,}288$ FLOP |
| `wgmma` per consumer per tile | `NK · BK / 16` | 256 |

The tile counts for 4096:

| | Count |
|---|---|
| CTA tiles | $(4096 / 128) \cdot (4096 / 256) = 32 \cdot 16 = 512$ |
| Cluster tiles | $(4096 / 256) \cdot (4096 / 256) = 16 \cdot 16 = 256$ |
| Cluster tiles per cluster | $256 / 64 = 4$ |

### How often each value is loaded

Inside one output tile, each value of A and B is loaded into shared memory once and then used by every `wgmma` that needs it. So the number of times one value comes from L2 or HBM is the number of output tiles that need it, divided by how many CTAs share each load.

| | Needed by | Shared by | Times loaded |
|---|---|---|---|
| One element of A | every CTA tile in its row of C: $N / 256 = 16$ | 1: each CTA loads its own A | 16 |
| One element of B | every CTA tile in its column of C: $M / 128 = 32$ | 2: the B chunk is multicast to both CTAs of a pair | 16 |

The pair is what makes the two numbers equal. On its own, a $128 \times 256$ tile is lopsided: it loads A 16 times and B 32 times. Stacking two along M and sharing B gives the reuse of a $256 \times 256$ tile, while each CTA keeps only 128 rows of the output in its registers.

## Shared memory

All of it is one struct, placed at the start of dynamic shared memory:

[`matmul_11.cuh`, lines 334–341](https://github.com/pranjalssh/fast.cu/blob/2dfe5e26aecfd9e5f27bf9d5837deea01acda24b/h100/matmul/matmul_11.cuh#L334-L341).

```cpp
template <int BM, int BN, int BK, int QSIZE>
struct SMem {
    alignas(128) bf16 A[BM*BK*QSIZE];
    alignas(128) bf16 B[BK*BN*QSIZE];
    alignas(128) bf16 C[BN*BM];
    alignas(8) uint64_t full[QSIZE], empty[QSIZE];
    int space[SPACE_LEN];
};
```

| | Elements | Bytes |
|---|---|---|
| One stage of A, `BM · BK` | $128 \cdot 64$ | 16,384 |
| One stage of B, `BK · BN` | $64 \cdot 256$ | 32,768 |
| One input stage | | 49,152 |
| Three stages, `QSIZE = 3` | | 147,456 |
| C staging tile, `BN · BM` | $256 \cdot 128$ | 65,536 |
| `full` and `empty` barriers | $2 \cdot 3$ words | 48 |
| Tile list, `space[SPACE_LEN]` | 128 ints | 512 |
| `sizeof(SMem)`, rounded up to its 128-byte alignment | | 213,632 |

An H100 block may use at most 227 KB, 232,448 bytes, of shared memory. A fourth input stage would make the struct 262,784 bytes, which doesn't fit. So `QSIZE = 3` is as deep as the ring can go once C has its own 64 KB.

:::{admonition} Going further
:class: my-more

The article says kernel 5 dropped from five stages to three because of shared memory. Kernels 5 to 9 have no C buffer, and four stages there would take 196,608 bytes, which fits. So the 64 KB of `sC` added in kernel 10 is what fixes the ring at three. That is the cost the article mentions for asynchronous stores.
:::

### How much latency three stages hide

The producer can be at most three K steps ahead of the slower of the two CTAs' consumers. One K step is four `wgmma` per consumer. At the 703 cycles kernel 3 measured for one $B_K = 64$ chunk of a $128 \times 128$ tile (the article's section *Profiling*), the $128 \times 256$ chunk here is roughly twice that, so three stages hold a few thousand cycles of work. That covers a load (1,415 cycles measured) with room to spare, but not much more: a stalled load still shows up after two or three steps.

## Registers

| | Per thread | Per warpgroup |
|---|---|---|
| Producer, after `setmaxnreg.dec` | 24 | 3,072 |
| Each consumer, after `setmaxnreg.inc` | 240 | 30,720 |
| Total for the CTA | | 64,512 of 65,536 |
| Accumulator of one consumer thread, `TMTN_acc[1][16][8]` | 128 FP32 | |

[`matmul_11.cuh`, lines 384–386](https://github.com/pranjalssh/fast.cu/blob/2dfe5e26aecfd9e5f27bf9d5837deea01acda24b/h100/matmul/matmul_11.cuh#L384-L386).

```cpp
if (wg_idx == 0) {
    constexpr int num_regs = (num_consumers <= 2 ? 24 : 32);
    warpgroup_reg_dealloc<num_regs>();
```

[`matmul_11.cuh`, lines 423–426](https://github.com/pranjalssh/fast.cu/blob/2dfe5e26aecfd9e5f27bf9d5837deea01acda24b/h100/matmul/matmul_11.cuh#L423-L426). Comments marked `>>` are added here.

```cpp
} else {
    constexpr int num_regs = (num_consumers == 1 ? 256 : (num_consumers == 2 ? 240 : 160));
    warpgroup_reg_alloc<num_regs>();
    // >> WGM / 64 = 1 by 256 / 16 = 16 by 8
    float TMTN_acc[WGM/WGMMA_M][WGMMA_N/16][8];
```

The 128 accumulators are exactly what one `m64n256k16` writes: $64 \cdot 256 / 128$.

## Barriers

| | Count it waits for | Arrivals |
|---|---|---|
| `full[i]` | 1 arrival + the bytes of one stage | the CTA's own producer, with `expect_tx` of $(64 \cdot 256 + 64 \cdot 128) \cdot 2 = 49{,}152$ bytes |
| `empty[i]` | 4 arrivals | one from each of the pair's four consumers: this CTA's two and the other CTA's two. Each consumer arrives in both CTAs, its thread 0 on rank 0's barrier and its thread 1 on rank 1's |

[`matmul_11.cuh`, lines 367–374](https://github.com/pranjalssh/fast.cu/blob/2dfe5e26aecfd9e5f27bf9d5837deea01acda24b/h100/matmul/matmul_11.cuh#L367-L374).

```cpp
if (threadIdx.x == 0) {
    for (int i = 0; i < QSIZE; ++i) {
        init_barrier(&full[i], 0, 1);
        init_barrier(&empty[i], 0, num_consumers*CLUSTERS);
    }
}
asm volatile("barrier.cluster.arrive;\n" : :);
asm volatile("barrier.cluster.wait;\n" : :);
```

The two `full` barriers of a pair wait for 98,304 bytes between them, but only 65,536 of those are different: 16,384 of A for each CTA, and one 32,768-byte piece of B that lands in both. The barriers count what arrives, not what is read from memory.

The details of who arrives where are on the {doc}`pipelines <pipelines>` page.

## What changes with the tile

| If you change | Then |
|---|---|
| `BN` to 128 or 192 | each `wgmma` is narrower (`m64n128k16`, `m64n192k16`); fewer registers, and A loaded more often: 32 times instead of 16 at `BN = 128`. B stays at 16, because its count depends on `BM` |
| `BM` to 192 | three consumers (`NUM_THREADS = 512`), 160 registers each, and the producer keeps 32. A stage grows to 57,344 bytes and `sC` to 98,304, so only two stages fit, not three |
| `BK` to 128 | two 64-wide swizzle columns per stage and a 96 KB stage, so beside `sC` only one stage fits |
| `CLUSTER_N` to 2 | A is multicast along N too, but `NUM_SM` must still be a multiple of the cluster size |

The `wgmma` wrapper only exists for $n = 128$, 192 and 256, and the register numbers come from these lines:

[`matmul_11.cuh`, lines 178–187](https://github.com/pranjalssh/fast.cu/blob/2dfe5e26aecfd9e5f27bf9d5837deea01acda24b/h100/matmul/matmul_11.cuh#L178-L187).

```cpp
template<int WGMMA_N, int ScaleD, int ScaleA, int ScaleB, int TransA, int TransB>
__device__ __forceinline__ void wgmma(float TMTN_acc[WGMMA_N/16][8], bf16* BMBK_shared, bf16* BNBK_shared) {
    static_assert(WGMMA_N == 128 || WGMMA_N == 192 || WGMMA_N == 256);
    if  constexpr (WGMMA_N == 256)
        wgmma256<ScaleD, ScaleA, ScaleB, TransA, TransB>(TMTN_acc, BMBK_shared, BNBK_shared);
    if  constexpr (WGMMA_N == 192)
        wgmma192<ScaleD, ScaleA, ScaleB, TransA, TransB>(TMTN_acc, BMBK_shared, BNBK_shared);
    if  constexpr (WGMMA_N == 128)
        wgmma128<ScaleD, ScaleA, ScaleB, TransA, TransB>(TMTN_acc, BMBK_shared, BNBK_shared);
}
```

## What the numbers decide

- **Three stages** are the most that fit beside the 64 KB C tile.
- **240 registers** per consumer leave room for the 128 accumulators and the loop state, which is why one consumer per 64 rows is needed.
- **Pairs along M** make A and B reused equally, 16 times each.
- **4 cluster tiles per cluster** at size 4096 means each SM starts and stores four times; the time between those is what the persistent design and the asynchronous store hide.

:::{admonition} Where the code and the article differ
:class: my-word

- **The loop of kernel 3.** The article says the store is 6.4 times slower than the work done once per chunk, and that the load and compute loop runs 128 times. In `matmul_3.cuh` with $K = 4096$ and $B_K = 64$, the loop runs $4096 / 64 = 64$ times. $4572 / 703 \approx 6.5$ matches the store against the Tensor Core time alone; against a load it is $4572 / 1415 \approx 3.2$, the figure kernel 6 uses.
- **The start of kernel 6.** The article says the first attempt at kernel 6 fell from 640 TFLOP/s to 400, though it measured kernel 5 at 631.
- **The SMs of kernel 6.** It first launches 132 blocks, one per SM, and only later settles on 128. The code of kernel 6, and of every kernel after it, has `NUM_SM = 128`, so four SMs stay idle by design.
- **The gain of kernel 7.** The article calls this a 10% boost, to 704 TFLOP/s. From 660 it is 6.7%.
:::

## Licence

The code on this page and the next three is from [fast.cu](https://github.com/pranjalssh/fast.cu), copyright (c) 2024 Pranjal Shankhdhar, used under its [MIT licence](https://github.com/VerySmallBrain/llm-systems/blob/main/LICENSE-fast-cu).
