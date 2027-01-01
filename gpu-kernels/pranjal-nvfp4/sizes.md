# Sizes and buffers

These four pages follow [`gemm9.cuh`](https://github.com/pranjalssh/fast.cu/blob/2dfe5e26aecfd9e5f27bf9d5837deea01acda24b/gb300/nvfp4/gemm9.cuh), the last rung of Pranjal Shankhdhar's article [Outperforming cuBLAS on NVFP4](https://cudaforfun.substack.com/p/outperforming-cublas-on-nvfp4): first its sizes, then the path of each operand, its scheduler and its pipelines. Only the code is traced, not the article's account of it. All the sizes are compile-time constants, and the code checks most of them with `static_assert`, so they can be read straight off the file.

The article numbers its steps as a baseline and Optimizations 1 to 9; the repository calls them rungs `r0` to `r9`, each a complete file `gemmN.cuh`. Besides the kernel, `gemm9.cuh` holds the host code that probes the two halves of the L2 and builds the schedule. It is included from [`main.cu`](https://github.com/pranjalssh/fast.cu/blob/2dfe5e26aecfd9e5f27bf9d5837deea01acda24b/gb300/nvfp4/main.cu), which sets up the inputs, checks the result against cuBLASLt and times both.

The numbers are for the article's example: $M = N = K = 8192$ on a GB300 with 152 SMs.

## The tile and the K steps

[`gemm9.cuh`, lines 351–361](https://github.com/pranjalssh/fast.cu/blob/2dfe5e26aecfd9e5f27bf9d5837deea01acda24b/gb300/nvfp4/gemm9.cuh#L351-L361). Comments marked `>>` are added here.

```cpp
// >> a pair of CTAs per tile, 128 rows each
constexpr int CTA_GROUP    = 2;      // cta_group::2 — the MMA spans both CTAs
constexpr int BLOCK_M      = 128;    // A rows per CTA
constexpr int BLOCK_N      = 256;    // output tile N extent (per cluster)
constexpr int BLOCK_N_PEER = BLOCK_N / CTA_GROUP;   // 128 — B cols per CTA
constexpr int CLUSTER_M    = CTA_GROUP * BLOCK_M;   // 256 — tile M extent
// >> K per MMA, selected by bit 31 of the instruction descriptor
[[maybe_unused]] constexpr int MMA_K = 96;  // K per tcgen05.mma (idesc bit 31)
// >> one 128-byte swizzle window of packed FP4: K = 256
constexpr int WIN_BYTES    = 128;    // one 128B-swizzled smem K-window
constexpr int AB_LOAD_BYTES = WIN_BYTES;
constexpr int AB_TMA_SUBS   = 3;
constexpr int TB_SIZE      = 224;    // 7 warps (blog: the warp table)
constexpr int N_EPI_WARPS  = 4;      // warps 0-3
```

| | Size |
|---|---|
| Output tile for the pair | 256 × 256 |
| Each CTA's part of it | 128 × 256, all of it in that CTA's tensor memory |
| One MMA | 256 × 256 × 96, issued once for the pair |
| One A or B slot | 128 rows × 128 bytes: K = 256 |
| One scale slot | 128 rows × 12 bytes: K = 192, two MMAs |
| One K group | 768 values: 3 A/B slots, 4 scale slots, 8 MMAs |
| K = 8192 | 10 groups, then a tail of 4 MMAs with K = 96 and 2 with K = 64 |

A group is the smallest K that fills a whole number of both kinds of slot: 768 is the least common multiple of 256 and 192. So the group is written out by hand, and its eight MMAs always start at the same places in their slots, as [the table of steps in Tensor trace](tensor_trace.md#from-shared-memory-to-the-mma) shows.

### How K is split

8192 = 10 × 768 + 512, and the 512 left over are 4 × 96 + 2 × 64. The tail needs only the slots that hold live values:

| Per tile, at K = 8192 | Full groups | Tail | Total |
|---|---|---|---|
| A/B slots | 10 × 3 | 2 | 32 |
| Scale slots | 10 × 4 | 3 | 43 |
| Multiplies | 10 × 8 | 6 | 86 |

Warp 5 counts the A/B slots, warp 6 the scale slots, and the MMA warp both. If one of them counted a slot that another skips, the ring would get out of step: the MMA warp would read old data, or wait for a slot that never comes. The epilogue waits for the finished tile and never counts K steps.

### How often each value is loaded

As in the {doc}`block-scaled kernel's sizes <../block-scaled/sizes>`, count the output tiles that need a value. The tile is 256 wide in both directions, so:

| | Times loaded from global memory |
|---|---|
| One element of A | N / 256 = 32 |
| One element of B | M / 256 = 32 |
| One scale of A or B | 32 as well |

For each tile, a pair reads 256 rows × 4,096 bytes of A and the same of B, 1 MiB each, and 128 KiB of each kind of scale. Those 2.25 MiB give $2 \times 256 \times 256 \times 8192$ = 1.07 GFLOP.

## Shared memory

[`gemm9.cuh`, lines 378–430](https://github.com/pranjalssh/fast.cu/blob/2dfe5e26aecfd9e5f27bf9d5837deea01acda24b/gb300/nvfp4/gemm9.cuh#L378-L430). Comments marked `>>` are added here.

```cpp
constexpr int CD_HDR        = 1024;                 // mbarrier header pad
// >> 6 slots for A and B
constexpr int CD_AB_SLOTS   = 6;
// >> 7 slots for the scales
constexpr int CD_SF_SLOTS   = 7;
constexpr int CD_AB_STRIDE  = BLOCK_M * WIN_BYTES;  // 16384 per A or B slot
constexpr int CD_SF_TILE    = 512;                  // one (32 lanes x 16B) x4 tile
constexpr int CD_SFA_TILES  = 3;                    // per SFA slot (M = 1 block)
constexpr int CD_SFB_TILES  = 6;                    // per SFB slot (N = 2 blocks)
constexpr int CD_SFA_STRIDE = CD_SFA_TILES * CD_SF_TILE;   // 1536
// >> the scale slots of B hold both CTAs' halves: 2 × 3 tiles of 512 bytes
constexpr int CD_SFB_STRIDE = CD_SFB_TILES * CD_SF_TILE;   // 3072

// Expected transfer bytes are derived, never tuned: a wrong-by-one
// expectation doesn't crash, it deadlocks (blog: the feed).
// >> bytes the even CTA's barrier waits for, per A/B slot: both CTAs
constexpr uint32_t AB_TX = uint32_t(CTA_GROUP) *
        uint32_t(BLOCK_M + BLOCK_N_PEER) * uint32_t(AB_LOAD_BYTES);
// >> the same for a scale slot
constexpr uint32_t SF_TX = uint32_t(CD_SFA_STRIDE + CD_SFB_STRIDE) *
        uint32_t(CTA_GROUP);                                           // 9216
static_assert(AB_TX == 65536u && SF_TX == 9216u,
              "expect_tx derivation drifted");

// The map IS the struct: member sizes and alignment produce every byte
// offset; the raw-address constants the mainloop uses read off it with
// offsetof, and the static_asserts pin the published values.
struct SmemCD {
    // mbarrier header: four ring regions in handshake order, then the
    // singleton accumulator + teardown barriers (alignas pads it to 1024).
    struct alignas(1024) Header {
        uint64_t ab_ready[CD_AB_SLOTS];   // TMA -> MMA
        uint64_t ab_free [CD_AB_SLOTS];   // MMA -> TMA
        uint64_t sf_ready[CD_SF_SLOTS];   // TMA -> MMA
        uint64_t sf_free [CD_SF_SLOTS];   // MMA -> TMA
        uint64_t acc_ready;               // MMA -> epi
        uint64_t acc_free;                // epi -> MMA
        uint64_t dealloc;                 // 2-CTA teardown
        uint32_t tmem_addr;               // TMEM base addr storage
    } hdr;
    uint8_t a  [CD_AB_SLOTS][CD_AB_STRIDE];
    uint8_t b  [CD_AB_SLOTS][CD_AB_STRIDE];
    uint8_t sfa[CD_SF_SLOTS][CD_SFA_STRIDE];
    // SFB starts 1024-aligned (the cp source descriptor drops address bits 4-9).
    alignas(1024) uint8_t sfb[CD_SF_SLOTS][CD_SFB_STRIDE];
};
static_assert(sizeof(SmemCD::Header) == CD_HDR, "mbarrier header overflows the pad");

constexpr int CD_A_OFF   = offsetof(SmemCD, a);
constexpr int CD_B_OFF   = offsetof(SmemCD, b);
constexpr int CD_SFA_OFF = offsetof(SmemCD, sfa);
constexpr int CD_SFB_OFF = offsetof(SmemCD, sfb);
constexpr int CD_TOTAL   = sizeof(SmemCD);
static_assert(CD_TOTAL <= 232448, "smem map exceeds the opt-in budget");
// >> the published layout, checked at compile time
static_assert(CD_AB_SLOTS != 6 ||
              (CD_B_OFF == 99328 && CD_SFA_OFF == 197632 &&
               CD_SFB_OFF == 208896 && CD_TOTAL == 230400),
              "the 6-slot byte map drifted from its published values");
```

| | Bytes |
|---|---|
| Barriers and the tensor memory address | 1,024 |
| A: 6 × 16,384 | 98,304 |
| B: 6 × 16,384 | 98,304 |
| Scales of A: 7 × 1,536 | 10,752 |
| Padding, so that the scales of B start on a 1,024-byte boundary | 512 |
| Scales of B: 7 × 3,072 | 21,504 |
| **Total** | **230,400 of 232,448** |

There is no buffer for C: the epilogue stores straight from registers.

**How far ahead the loads can run.** 6 A/B slots are two groups, K = 1,536. 7 scale slots are K = 1,344. A tile has 10 groups and a tail, so the TMA warps can run about a fifth of a tile ahead of the MMAs. Unlike the {doc}`block-scaled kernel <../block-scaled/sizes>`, where the stages held almost two tiles, the rings here hide the time a load takes, not the gap between tiles.

## Barrier bytes

| Barrier | Arrivals | Bytes | Where |
|---|---|---|---|
| A/B ready, per slot | 1: the even CTA's `expect_tx` | 2 × (128 + 128) × 128 = 65,536 | even CTA |
| Scales ready, per slot | 1 | 2 × (1,536 + 3,072) = 9,216 | even CTA |
| A/B and scales free, per slot | 1: one `tcgen05.commit` | | both CTAs, by multicast |
| Accumulator ready | 1: one commit per tile | | both CTAs, by multicast |
| Accumulator free | 8: four epilogue warps in each CTA | | even CTA |

The scale bytes count the multicast: each CTA loads 1,536 bytes of B's scales and sends them to both, so 4 × 1,536 = 6,144 bytes of them land in the pair. So the 9,216 bytes the barrier waits for are only 6,144 different ones: 3,072 of A's scales, and 3,072 of B's that land twice. A and B themselves are never sent twice.

That is a full slot. The last scale slot of a tile has only 128 live values of K left, where a slot holds 192. TMA still delivers the same number of bytes, because the box is the same size, and it fills the part past the end of K with zeros:

| Scale bytes landing in the pair | Slots 0 to 41 | Slot 42 |
|---|---|---|
| Scales of A | 3,072 | 2,048 |
| Scales of B | 3,072 | 2,048 |
| The same scales of B, in the other CTA | 3,072 | 2,048 |
| Zeros past the end of K | 0 | 3,072 |
| **What the barrier counts** | **9,216** | **9,216** |

The different ones add up to 42 × 6,144 + 4,096 = 262,144 bytes. That is every scale of the tile's 256 rows of A and 256 rows of B: 2 × 256 × 8,192 / 16.

:::{admonition} Mix-up
:class: mixup

**First version:** Every slot was treated like a full one: "the 9,216 bytes the barrier waits for are only 6,144 different ones".

**Corrected:** That holds for slots 0 to 41. In slot 42 only 4,096 are different scales, and 3,072 are zeros.

**The trap:** One step from the middle of a loop looks like all of them. Add the steps up and compare with the whole: 43 × 6,144 is 2,048 bytes more than the tile has scales.
:::

## Tensor memory

[`gemm9.cuh`, lines 363–373](https://github.com/pranjalssh/fast.cu/blob/2dfe5e26aecfd9e5f27bf9d5837deea01acda24b/gb300/nvfp4/gemm9.cuh#L363-L373). Comments marked `>>` are added here.

```cpp
constexpr int SF_TMEM_COLS = 9 * 4;  // 3 SFA + 6 SFB cp tiles, 4 cols each
// Two 256-wide accumulators use a 220-column stride and overlap by the 36
// columns needed for scale factors.
// >> the second accumulator starts at column 220
constexpr int D_STRIDE     = 220;
constexpr int D_DB         = 2;
constexpr int N_D_COLS     = D_STRIDE + BLOCK_N;
// >> the scales take columns 476 to 511
constexpr int SF_TMEM_BASE = 476;
constexpr int N_ALLOC_COLS = 512;
static_assert(N_D_COLS <= SF_TMEM_BASE &&
              SF_TMEM_BASE + SF_TMEM_COLS <= N_ALLOC_COLS,
              "accumulators + scale factors exceed the 512 TMEM columns");
```

| Columns | Holds |
|---|---|
| 0–255 | accumulator 0: 128 lanes × 256 FP32 |
| 220–475 | accumulator 1 |
| 220–255 | shared by both |
| 476–487 | scales of A: 3 copies of 4 columns |
| 488–511 | scales of B: 6 copies of 4 columns |

The scales are copied into the same 36 columns for every scale slot. That works because one warp issues both the copies and the MMAs, which run in the order they are issued.

## The epilogue

Each epilogue thread owns one row of its CTA's 128 and reads it in 8 bands of 32 columns. A band is 32 FP32 values, which become 16 pairs of FP16, 64 bytes, written as two 256-bit stores. One tile is $8 \times 2 = 16$ stores per thread.

## The grid

`main.cu` launches one cluster per two SMs: 76 clusters. At 8192 there are 32 × 32 = 1,024 tiles, so 36 clusters do 14 tiles and 40 do 13. The {doc}`scheduler <scheduler>` keeps those counts when it reorders the tiles.

## What the counts decide

- **6 and 7 slots:** a fifth of a tile of loads in flight. The article found that one slot fewer for A and B cost 12%, and one fewer for the scales 1.2%.
- **Two accumulators that overlap:** the next tile's MMAs wait only for the epilogue's first two bands, not all eight.
- **No C buffer:** the shared memory goes to the input slots, at the price of uncoalesced 32-byte stores, which the cache hint keeps out of L1 and out of the way in L2.

:::{admonition} Where the code and the article differ, and what the code adds
:class: my-word

- **The order of the tiles.** The article calls the order before Optimisation 9 "row-major". In the code a tile number is `m_row + n_col × mblocks` and the comment says "M fast, N slow" ([`gemm0.cuh`](https://github.com/pranjalssh/fast.cu/blob/2dfe5e26aecfd9e5f27bf9d5837deea01acda24b/gb300/nvfp4/gemm0.cuh#L743-L746)), so consecutive tiles go down a column of C.
- **The last rung's number.** Optimisation 8 ends at 7.564 PFLOP/s, but the plain order in the scheduling tables is 7.570. The scheduling tables were most likely measured with `gemm9.cuh` and its `--schedule` option, a separate run, so the two needn't match.
- **Optimisation 6 changes two things.** Besides `__block_size__`, `gemm6.cuh` also launches the grid in units of clusters (`GRID_IN_CLUSTERS`), which the article doesn't mention.
- **The tail in Optimisation 7.** The A and B producer still loads all three windows of the last group, even though the third lies past K; only the scale slots are skipped. Optimisation 8's `t_win` is what stops that load.
- **The scheduler's defaults.** `pick_schedule` uses owned 8 × 8 pockets only for a 32 × 32 grid below 128 MiB of operand reads. Above that it uses 8 × 4 pockets for near-square grids and a Hilbert curve within each side otherwise, and the code's comments say 8 × 4 won the sweep on big squares.
:::

## Licence

The code on this page and the next three is from [fast.cu](https://github.com/pranjalssh/fast.cu), copyright (c) 2024 Pranjal Shankhdhar, used under its [MIT licence](https://github.com/VerySmallBrain/llm-systems/blob/main/LICENSE-fast-cu).
