# Tensor trace

The {doc}`block-scaled tensor trace <../block-scaled/tensor_trace>` follows CuTe tensors from their pointers to their copies. `gemm9.cuh` has no tensors: it works with tensor maps, byte addresses and 64-bit descriptors that it builds by hand. So this page follows the same three routes, A, the scale factors and the accumulator, through those values instead. Every number is for one CTA at $M = N = K = 8192$, with packed FP4, so one byte holds two values of K.

## Main loop I: A and B from global to shared memory

### The tensor map

A is stored row-major as packed FP4, exactly as cuBLASLt reads it: $8192$ rows of $4096$ bytes.

[`gemm9.cuh`, lines 1719–1727](https://github.com/pranjalssh/fast.cu/blob/2dfe5e26aecfd9e5f27bf9d5837deea01acda24b/gb300/nvfp4/gemm9.cuh#L1719-L1727). Comments marked `>>` are added here.

```cpp
inline CUtensorMap make_ab_tmap(void* ptr, int rows, int K,
                                int row_stride) {
    return tmap::encode_tiled_3d_box(
            ptr, CU_TENSOR_MAP_DATA_TYPE_UINT8,
            // >> one row is K / 2 bytes
            /*depth=*/1, uint64_t(rows), /*cols=*/uint64_t(K / 2),
            /*row_stride=*/uint64_t(row_stride),
            /*depth_stride=*/uint64_t(rows) * uint64_t(row_stride),
            // >> the box: 128 rows × 128 bytes, with the 128-byte swizzle
            /*box=*/1, BLOCK_M, AB_LOAD_BYTES, CU_TENSOR_MAP_SWIZZLE_128B);
}
```

B uses the same map with its N rows. The box is one A/B slot.

### The coordinates

[`gemm9.cuh`, lines 1365–1412](https://github.com/pranjalssh/fast.cu/blob/2dfe5e26aecfd9e5f27bf9d5837deea01acda24b/gb300/nvfp4/gemm9.cuh#L1365-L1412). Comments marked `>>` are added here.

```cpp
for (int t = cluster_id; t < total_tiles; t += num_clusters) {
    // >> which tile this cluster does next, from the schedule table
    const int tile  = producer_tile_of(t);
    const int m_row = tile % cluster_grid_m;
    const int n_grp = tile / cluster_grid_m;
    // The pair splits the 256x256 tile: even CTA holds A rows
    // [0,128) and B cols [0,128); odd CTA the other halves.
    // >> this CTA's block of 128 rows of A: the pair's M tile × 2, plus 0 or 1
    const int m_blk = m_row * CTA_GROUP + int(m_pair);
    // >> and its block of 128 rows of B
    const int n_blk = n_grp * CTA_GROUP + int(m_pair);
    #pragma unroll 1
    for (int g = 0; g < num_groups; ++g) {
        // Three full 128-byte windows cover the packed K=768 group.
        #pragma unroll
        for (int sub = 0; sub < AB_TMA_SUBS; ++sub) {
            // The K64-dispatch tail ends at logical K: windows
            // past t_win are never read — skip them entirely (no
            // wait, no expect_tx, no cursor advance; the consumer
            // skips symmetrically). Inactive remainders keep
            // t_win == 3, so this never fires for them.
            // >> in the tail, slots past the end of K are skipped
            if (g == full_groups && sub >= t_win) break;
            ptx::mbar_wait_parity(&smem.hdr.ab_free[slot], free_phase);
            // >> this slot's place in shared memory: 16,384 bytes each
            const uint32_t a_s =
                    base + CD_A_OFF + uint32_t(slot) * CD_AB_STRIDE;
            const uint32_t b_s =
                    base + CD_B_OFF + uint32_t(slot) * CD_AB_STRIDE;
            uint64_t* bar = &smem.hdr.ab_ready[slot];
            if (m_pair == 0)
                ptx::mbar_arrive_expect_tx_cluster(bar, AB_TX);
            // A rides the multicast form with a self mask so the
            // completion routes to the even peer's barrier.
            const uint16_t mask_a = uint16_t(1u << m_pair);
            // Read the same row-major FP4 allocation as cuBLAS.
            // K192 uses four 96-byte boxes; K256 uses three
            // 128-byte boxes. The tensor map zero-fills past K.
            const CUtensorMap* a_map = &A_tmap;
            const CUtensorMap* b_map = &B_tmap;
            // >> x is a byte offset in K: 384 bytes per group, 128 per slot
            const int x = g * 384 + sub * AB_LOAD_BYTES;
            const int y_a = m_blk * BLOCK_M;
            const int y_b = n_blk * BLOCK_N_PEER;
            const int z_a = 0;
            const int z_b = 0;
            // >> A: a 2-SM load, with only this CTA in the multicast mask
            ptx::cp_async_bulk_tensor_3d_load_multicast(
                    a_s, a_map, x, y_a, z_a,
                    bar, mask_a
                    );
            // >> B: a 2-SM load without multicast
            ptx::cp_async_bulk_tensor_3d_load_2sm_bit24(
                    b_s, b_map, x, y_b, z_b,
                    bar
            );
```

| Value | Meaning |
|---|---|
| `x` | byte offset along K: `g × 384 + sub × 128` |
| `y_a` | first row of A for this CTA: `(m_row × 2 + m_pair) × 128` |
| `y_b` | first row of B for this CTA: `(n_grp × 2 + m_pair) × 128` |
| `a_s`, `b_s` | `smem + offset + slot × 16,384` |

Both loads use `.cta_group::2`, and both pass their barrier's address with bit 24 cleared. That bit picks the CTA within the cluster's shared memory window, so the completed bytes are counted on the even CTA's barrier. gau-nernst's {doc}`v6 <../gau-nernst>` uses the same trick for the same reason.

### From shared memory to the MMA

The MMA reads A and B through a 64-bit descriptor:

[`gemm9.cuh`, lines 298–309](https://github.com/pranjalssh/fast.cu/blob/2dfe5e26aecfd9e5f27bf9d5837deea01acda24b/gb300/nvfp4/gemm9.cuh#L298-L309). Comments marked `>>` are added here.

```cpp
// Operand descriptor for a K=96 (48-byte) slice inside a 128-byte-swizzled
// smem K-window. OR-constant 0x4010404000000000: version=1, absolute-address
// LBO mode (bit 52), 128B swizzle, SBO=1024. Both the address field and the
// absolute-LBO field encode the window's own 1024-aligned base; the
// intra-window offset advances the address field only.
__host__ __device__ static __forceinline__ constexpr uint64_t
mma_smem_desc_k96_sw128(uint32_t window_base_1024aligned, int intra_window_off = 0) {
    // >> the start address in 16-byte units, plus the step's offset inside the window
    uint64_t addr_field = uint64_t(((window_base_1024aligned >> 4) & 0x7FC0u)
                                   + uint32_t(intra_window_off >> 4));
    // >> absolute mode: the field that is usually the leading byte offset holds the window's own address
    uint64_t lbo_field  = uint64_t((window_base_1024aligned << 12) & 0x7FC00000u);
    // >> version 1, absolute-address mode, 128-byte swizzle, SBO = 1,024
    return addr_field | lbo_field | 0x4010404000000000ull;
}
```

[`gemm9.cuh`, lines 589–608](https://github.com/pranjalssh/fast.cu/blob/2dfe5e26aecfd9e5f27bf9d5837deea01acda24b/gb300/nvfp4/gemm9.cuh#L589-L608). Comments marked `>>` are added here.

```cpp
static __device__ __forceinline__ uint32_t ab_desc_lo(
        uint32_t smbase, uint32_t ab_base_off, uint32_t slot, uint32_t k_atom) {
    const uint64_t d = ptx::mma_smem_desc_k96_sw128(
            // >> a step inside one window: k_atom × 16 bytes past its start
            smbase + ab_base_off + slot * CD_AB_STRIDE, int(k_atom) * 16);
    return uint32_t(d & 0xFFFFFFFFu);
}

// K-steps 6 and 7 cross a 128-byte window boundary. Their descriptor address
// comes from `addr_slot`, while the absolute-LBO field comes from the next
// slot whose swizzle window contains the second half.
static __device__ __forceinline__ uint32_t ab_desc_lo_straddle(
        uint32_t smbase, uint32_t ab_base_off,
        uint32_t addr_slot, uint32_t lbo_slot, uint32_t k_atom) {
    const uint64_t d_addr = ptx::mma_smem_desc_k96_sw128(
            smbase + ab_base_off + addr_slot * CD_AB_STRIDE, int(k_atom) * 16);
    // >> a step across two windows: start address from the first, the absolute field from the second
    const uint64_t d_lbo  = ptx::mma_smem_desc_k96_sw128(
            smbase + ab_base_off + lbo_slot  * CD_AB_STRIDE, 0);
    return uint32_t(d_addr & 0x0000FFFFu) | uint32_t(d_lbo & 0xFFFF0000u);
}

```

| Step of the group | Starts at atom | Slot or slots |
|---|---|---|
| 0, 1 | 0, 3 | 0 |
| 2 | 6 | 0 and 1 |
| 3, 4 | 1, 4 | 1 |
| 5 | 7 | 1 and 2 |
| 6, 7 | 2, 5 | 2 |

An atom is 16 bytes, so 8 atoms fill a 128-byte window and a K = 96 step covers 3 of them. The code's comment says that "K-steps 6 and 7" cross a boundary. It means the atoms they start at: they are steps 2 and 5 of this table.

## Main loop II: the scale factors, global to shared to tensor memory

### Global memory and the tensor map

The scales are in cuBLASLt's `VEC16` layout: for each block of 128 rows, tiles of 512 bytes, each holding 4 scale bytes for each of the 128 rows, so 64 values of K.

[`gemm9.cuh`, lines 1729–1740](https://github.com/pranjalssh/fast.cu/blob/2dfe5e26aecfd9e5f27bf9d5837deea01acda24b/gb300/nvfp4/gemm9.cuh#L1729-L1740). Comments marked `>>` are added here.

```cpp
inline CUtensorMap make_sf_tmap(uint8_t* ptr, int outer, int K) {
    // >> scale bytes per row: K / 16 = 512
    const uint64_t sf_inner = (uint64_t(K) + 63) / 64 * 4;
    const uint64_t outer_blocks = (uint64_t(outer) + 127) / 128;
    return tmap::encode_tiled_4d_box(
            ptr, CU_TENSOR_MAP_DATA_TYPE_UINT8,
            // >> the four dimensions: 128 rows, 4 bytes, tiles along K, blocks of 128 rows
            /*slots=*/outer_blocks, /*tiles=*/sf_inner / 4,
            /*rows=*/4, /*cols=*/128,
            /*row_stride=*/128, /*tile_stride=*/512,
            /*slot_stride=*/sf_inner * 128,
            // >> the box: 3 tiles, 192 values of K
            /*box_tiles=*/3, /*box_rows=*/4, /*box_cols=*/128,
            CU_TENSOR_MAP_SWIZZLE_NONE);
}
```

### The loads

[`gemm9.cuh`, lines 1458–1470](https://github.com/pranjalssh/fast.cu/blob/2dfe5e26aecfd9e5f27bf9d5837deea01acda24b/gb300/nvfp4/gemm9.cuh#L1458-L1470). Comments marked `>>` are added here.

```cpp
// VEC16 is [outer-block][K-group-of-4][128 rows x 4].
// Three adjacent groups are the 128 x 12 scale slot.
// >> three 512-byte tiles per slot; four slots per group
const int sf_group = (g * 4 + sub) * 3;
// >> SFA: this CTA's 128 rows, into its own slot
ptx::cp_async_bulk_tensor_4d_load_multicast(
        sfa_s, &SFA_tmap, 0, 0, sf_group, m_blk, bar,
        uint16_t(1u << m_pair)
        );
// >> SFB: this CTA's block of 128 columns, into one half of the slot, sent to both CTAs
ptx::cp_async_bulk_tensor_4d_load_multicast(
        sfb_s + m_pair * uint32_t(CD_SFB_STRIDE / 2),
        &SFB_tmap, 0, 0, sf_group,
        n_grp * CTA_GROUP + int(m_pair), bar,
        uint16_t(0x3)
        );
```

| Slot | Bytes | Holds |
|---|---|---|
| `sfa[slot]` | 1,536 | 3 tiles: this CTA's 128 rows, K = 192 |
| `sfb[slot]` | 3,072 | 6 tiles: both CTAs' 128 columns, K = 192 |

### Into tensor memory

[`gemm9.cuh`, lines 564–584](https://github.com/pranjalssh/fast.cu/blob/2dfe5e26aecfd9e5f27bf9d5837deea01acda24b/gb300/nvfp4/gemm9.cuh#L564-L584). Comments marked `>>` are added here.

```cpp
static __device__ __forceinline__ void cp_sf_buffer(
        uint32_t el, uint32_t slot,
        uint32_t sfa0, uint32_t sfa1, uint32_t sfa2,
        uint32_t sfb0, uint32_t sfb1, uint32_t sfb2,
        uint32_t sfb3, uint32_t sfb4, uint32_t sfb5,
        uint32_t sfa_hi, uint32_t sfa_lo, uint32_t sfb_hi, uint32_t sfb_lo) {
    constexpr uint32_t SFA_SLOT_U = CD_SFA_STRIDE / 16u;   // 96
    constexpr uint32_t SFB_SLOT_U = CD_SFB_STRIDE / 16u;   // 192
    constexpr uint32_t TILE_U     = CD_SF_TILE / 16u;      // 32
    // >> SFA: three copies into columns 476, 480 and 484
    const uint32_t a = slot * SFA_SLOT_U + sfa_lo;
    cp_sf(el, sfa0, a,              sfa_hi);
    cp_sf(el, sfa1, a + 1u*TILE_U,  sfa_hi);
    cp_sf(el, sfa2, a + 2u*TILE_U,  sfa_hi);
    // >> SFB: six copies, in the order 0, 3, 1, 4, 2, 5, so that the two blocks of 128 columns interleave
    const uint32_t b = slot * SFB_SLOT_U + sfb_lo;
    cp_sf(el, sfb0, b + 0u*TILE_U,  sfb_hi);
    cp_sf(el, sfb1, b + 3u*TILE_U,  sfb_hi);
    cp_sf(el, sfb2, b + 1u*TILE_U,  sfb_hi);
    cp_sf(el, sfb3, b + 4u*TILE_U,  sfb_hi);
    cp_sf(el, sfb4, b + 2u*TILE_U,  sfb_hi);
    cp_sf(el, sfb5, b + 5u*TILE_U,  sfb_hi);
}
```

Each `tcgen05.cp.cta_group::2.32x128b.warpx4` takes one 512-byte tile and fills 4 columns of all 128 lanes. The tile itself is only 32 lanes × 16 bytes. `warpx4` writes the same 512 bytes into each of the four groups of 32 lanes. The source descriptor has no swizzle, an SBO of 128 and an LBO of 16 (line 290).

### From tensor memory to the MMA

Each K = 96 step needs 6 scale bytes per row, one and a half of the 4-byte words that a column holds for each lane. A slot's 12 bytes therefore serve two steps. The second step's scale addresses point at word 1, and the scale-id fields of its instruction descriptor, taken from bit 31 of those addresses, pick the right part of it:

[`gemm9.cuh`, lines 663–670](https://github.com/pranjalssh/fast.cu/blob/2dfe5e26aecfd9e5f27bf9d5837deea01acda24b/gb300/nvfp4/gemm9.cuh#L663-L670). Comments marked `>>` are added here.

```cpp
// Each K=96 step needs 6 scale bytes per row, split across two staged
// 32-bit words. Odd-issue steps read word 1: bit 31 of the SF address
// selects the with-id encoding, and the id bits fold into the idesc.
constexpr uint32_t SF_ADDR_ID = 0x80000000u;
// >> word 1 of SFA and of SFB, marked by bit 31
const uint32_t sfa_w1 = (taddr + SF +  4) | SF_ADDR_ID;
const uint32_t sfb_w1 = (taddr + SF + 20) | SF_ADDR_ID;
// >> those ids go into the instruction descriptor's scale-id fields
const uint32_t w1_id_bits =
        ((sfa_w1 >> 1) & 0x60000000u) | ((sfb_w1 >> 26) & 48u);
```

Where each copy of a slot ends up, with the K it holds counted from the start of the slot:

| Columns | From | Scales of | K |
|---|---|---|---|
| 476–479 | SFA tile 0 | A, this CTA's 128 rows | 0–63 |
| 480–483 | SFA tile 1 | the same | 64–127 |
| 484–487 | SFA tile 2 | the same | 128–191 |
| 488–491 | SFB tile 0 | B, the even CTA's 128 | 0–63 |
| 492–495 | SFB tile 3 | B, the odd CTA's 128 | 0–63 |
| 496–499 | SFB tile 1 | the even CTA's | 64–127 |
| 500–503 | SFB tile 4 | the odd CTA's | 64–127 |
| 504–507 | SFB tile 2 | the even CTA's | 128–191 |
| 508–511 | SFB tile 5 | the odd CTA's | 128–191 |

So `sfa_w1`, 4 columns on from the first, and `sfb_w1`, 20 columns on from the start of the scales, both point at K = 64 to 127. The second MMA of a slot starts at K = 96, halfway through that word, and the scale-id bits say so.

## Main loop III: the multiply

`mma_cell` issues one `tcgen05.mma.cta_group::2.kind::mxf4nvf4.block_scale.scale_vec::4X` with seven operands: the accumulator's tensor memory address, the A and B descriptors, the instruction descriptor, the two scale addresses and whether to add to the accumulator. What picks each one, and how often it changes:

| Operand | Picked by | Changes |
|---|---|---|
| Accumulator | `d_parity`, 0 or 1 | once per tile |
| A and B descriptors | the slot, and the atom the step starts at | every multiply |
| Scale addresses | word 0 or word 1 of the fixed 36 columns | every multiply; the data behind them, every two |
| Add or overwrite | `acc_pred` | overwrite for the tile's first multiply, add for the rest |

The accumulator's address is the only one that depends on the tile:

[`gemm9.cuh`, lines 674–676](https://github.com/pranjalssh/fast.cu/blob/2dfe5e26aecfd9e5f27bf9d5837deea01acda24b/gb300/nvfp4/gemm9.cuh#L674-L676). Comments marked `>>` are added here.

```cpp
const uint32_t acc_wait_parity = d_parity;
d_parity ^= 1u;
// >> buffer 0 at column 0, buffer 1 at column 220
const uint32_t d_tmem = d_parity * uint32_t(D_STRIDE) + taddr;
```

The **instruction descriptor** says what kind of multiply it is. It is one 32-bit word, the same for every step but for the scale ids:

[`gemm9.cuh`, lines 680–687](https://github.com/pranjalssh/fast.cu/blob/2dfe5e26aecfd9e5f27bf9d5837deea01acda24b/gb300/nvfp4/gemm9.cuh#L680-L687). Comments marked `>>` are added here.

```cpp
constexpr uint32_t IDESC = ptx::mma_inst_desc_mxf4nvf4_block16(
        256u, 256u, 0u, 0u, ptx::Major::K, ptx::Major::K,
        false, false, /*k_dim=*/true, ptx::ScaleFormat::E4M3);
// >> checked at compile time
static_assert(IDESC == 0x90400480u, "K=96 NVFP4 idesc drifted");
const uint32_t w0_id_bits =
        ((sfa_t0 >> 1) & 0x60000000u) | ((sfb_t0 >> 26) & 48u);
// >> steps that read scale word 0
const uint32_t idesc_w0 = w0_id_bits | IDESC;
// >> steps that read scale word 1
const uint32_t idesc_w1 = w1_id_bits | IDESC;
```

| Bits of `0x90400480` | Value | Meaning |
|---|---|---|
| 7–9 | 1 | A is E2M1 |
| 10–12 | 1 | B is E2M1 |
| 15, 16 | 0 | A and B are K-major |
| 17–22 | 32 | N = 32 × 8 = 256 |
| 23 | 0 | the scales are UE4M3 |
| 24–28 | 16 | M = 16 × 16 = 256, both CTAs together |
| 31 | 1 | K = 96. With 0 it is K = 64, as in the last two steps of the tail |
| 4–5, 29–30 | filled in | which part of a scale word B and A start at |

The MMA warp never needs the tile's coordinates. Everything it reads arrives through the rings, so it only has to know how many tiles its cluster does.

## The epilogue: tensor memory to registers to global memory

[`gemm9.cuh`, lines 1522–1559](https://github.com/pranjalssh/fast.cu/blob/2dfe5e26aecfd9e5f27bf9d5837deea01acda24b/gb300/nvfp4/gemm9.cuh#L1522-L1559). Comments marked `>>` are added here.

```cpp
for (int t = cluster_id; t < total_tiles; t += num_clusters) {
    // >> the same tile the producers loaded, from the same table
    const int tile  = tile_of(t);
    const int m_row = tile % cluster_grid_m;
    const int n_grp = tile / cluster_grid_m;
    const uint32_t tmem_base = taddr + uint32_t(d_db) * D_STRIDE;
    mbar_wait_relaxed(ptx::to_shared(&smem.hdr.acc_ready),
                      uint32_t(acc_ready_phase));
    acc_ready_phase ^= 1;

    // >> this CTA's first row of C
    const int off_m = (m_row * CTA_GROUP + int(m_pair)) * BLOCK_M;
    const int off_n = n_grp * BLOCK_N;
    // >> one row per thread: 32 rows per warp
    const int row = off_m + epi_warp * 32 + lane_id;
    const bool row_in = (row < M);
    constexpr int EPI_BANDS = BLOCK_N / EPI_CHUNK;   // 8
    #pragma unroll 1
    for (int k = 0; k < EPI_BANDS; ++k) {
        // Buffer 0 drains high-to-low and buffer 1 low-to-high, so
        // their shared columns [220,256) drain first for both.
        const int parity = d_db & 1;
        const int band = (parity == 0) ? (EPI_BANDS - 1 - k) : k;
        const uint32_t taddr_n =
                // >> lane in the high 16 bits, column in the low 16
                tmem_base + uint32_t(band) * 32 + taddr_lane;
        uint32_t w[32];
        // >> 32 FP32 values of this thread's row
        ptx::tcgen05_ld_32x32b_x32(taddr_n, w);
        // Return the old buffer as soon as its shared edge is out.
        if (k == 1) {
            ptx::tcgen05_wait_ld_then_arrive_release(
                    &smem.hdr.acc_free, acc_free_rank,
                    /*do_arrive=*/ptx::lane_id() == 0);
        }
        if (!row_in) continue;
        const int col_base = off_n + band * 32;
        uint32_t h[16];
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            // >> to FP16, two at a time
            h[j] = ptx::cvt_pack_f16x2(__int_as_float(w[2 * j + 1]),
                                       __int_as_float(w[2 * j]));
        }
```

[`gemm9.cuh`, lines 1569–1577](https://github.com/pranjalssh/fast.cu/blob/2dfe5e26aecfd9e5f27bf9d5837deea01acda24b/gb300/nvfp4/gemm9.cuh#L1569-L1577). Comments marked `>>` are added here.

```cpp
#pragma unroll
for (int q = 0; q < 2; ++q) {
    const int c0 = col_base + q * 16;
    uint16_t* cdst =
            // >> this thread's row of C, 16 values at a time
            reinterpret_cast<uint16_t*>(C_ptr) + row_base + c0;
    if (c0 + 16 <= N) {
        uint4 lo{h[q*8+0], h[q*8+1], h[q*8+2], h[q*8+3]};
        uint4 hi{h[q*8+4], h[q*8+5], h[q*8+6], h[q*8+7]};
        // >> one 256-bit store, past L1 and marked for early eviction from L2
        ptx::st_global_na_ef_b256(cdst, lo, hi);
```

| Value | Meaning |
|---|---|
| `taddr_lane` | `(warp × 32) << 16`: the warp's quarter of the lanes |
| `tmem_base` | `taddr + buffer × 220` |
| `band` | 0 to 7, from the top for buffer 0 and from the bottom for buffer 1 |
| `row` | `(m_row × 2 + m_pair) × 128 + warp × 32 + lane` |
| `col_base` | `n_grp × 256 + band × 32` |

Each thread's stores run along its own row, so a warp's 32 stores of one instruction go to 32 different rows of C. They are not coalesced. That is the price of keeping no C buffer in shared memory, which leaves all of it to the input slots.

## The whole chain at a glance

| From | To | Moved by | Shape per move |
|---|---|---|---|
| A in GMEM | `a[slot]` | TMA, warp 5 of each CTA | 128 rows × 256 values, 16,384 bytes |
| B in GMEM | `b[slot]` | TMA, warp 5 of each CTA | the same |
| Scales of A | `sfa[slot]` | TMA, warp 6 of each CTA | 128 rows × 12 scales, 1,536 bytes |
| Scales of B | one half of `sfb[slot]`, in both CTAs | TMA multicast, warp 6 of each CTA | 1,536 bytes |
| `sfa[slot]`, `sfb[slot]` | tensor memory, columns 476–511 | 9 × `tcgen05.cp`, warp 4 of the even CTA | 512 bytes each |
| `a`, `b` and the scales | an accumulator in tensor memory | `tcgen05.mma`, warp 4 of the even CTA | 256 × 256 × 96 |
| The accumulator | registers | `tcgen05.ld`, warps 0–3 | 32 FP32 values per thread |
| Registers | C in GMEM | two 256-bit stores per thread | 16 FP16 values each |
