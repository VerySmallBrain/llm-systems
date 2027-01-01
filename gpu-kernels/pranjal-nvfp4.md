# Outperforming cuBLAS on NVFP4

:::{admonition} Overview
:class: overview

- Ten kernels take an NVFP4 matrix multiplication on a GB300 from 3.27 PFLOP/s to 7.65 PFLOP/s, 4.7% faster than cuBLASLt at size 8192.
- The base is a Blackwell kernel with seven warps, a 2-SM MMA that reads 96 values of K at a time, and scale factors copied into tensor memory before each multiply.
- Most of the speed after that comes from details: how a lane is chosen, wider loads, two accumulators that overlap, wider stores, and no wasted work at the end of K.
- The last step uses the fact that the GPU's L2 is two caches, one per die, and gives each half of the GPU its own rows of A.
:::

This page follows the structure of Pranjal Shankhdhar's [Outperforming cuBLAS on NVFP4](https://cudaforfun.substack.com/p/outperforming-cublas-on-nvfp4) (15 August 2026), in new words. It is the sequel to their {doc}`H100 worklog <pranjal-h100>`. The code is from the same repository, [fast.cu](https://github.com/pranjalssh/fast.cu/tree/2dfe5e26aecfd9e5f27bf9d5837deea01acda24b/gb300/nvfp4), at commit `2dfe5e2`, quoted under its MIT licence. The article numbers its steps as a baseline and Optimizations 1 to 9; the repository calls them rungs `r0` to `r9`, each a complete file `gemmN.cuh`. The article says the kernels were written entirely by Claude. The diagrams are drawn for this page.

The final kernel, `gemm9.cuh`, is also taken apart on its own pages: {doc}`complete source <pranjal-nvfp4/source>`, {doc}`sizes <pranjal-nvfp4/sizes>`, {doc}`tensor trace <pranjal-nvfp4/tensor_trace>`, {doc}`scheduler <pranjal-nvfp4/scheduler>` and {doc}`pipelines <pranjal-nvfp4/pipelines>`. One more page sets it {doc}`beside NVIDIA's CuTe DSL kernels <pranjal-nvfp4/cute-dsl>`, with Colfax's articles as the description.

**The running example.**

| | Value |
|---|---|
| Operation | $C = AB^\top$, A and B in NVFP4, C in FP16, FP32 accumulation |
| Layouts | A is $M \times K$ and B is $N \times K$, both K-major; C row-major |
| Size | $M = N = K = 8192$ |
| GPU | GB300, 152 SMs, CUDA 13.1, built for `sm_103a` |
| Reference | cuBLASLt, given the same bytes for A, B and the scales |

## 1. What is NVFP4?

Each value is 4 bits: E2M1, with one sign bit, two exponent bits and one mantissa bit, so the magnitudes run from 0 to 6. Every 16 neighbouring values along K share an 8-bit scale in UE4M3 format, set to the block's largest magnitude divided by 6. That costs 4.5 bits per value. `tcgen05.mma` reads the scales from tensor memory, applies them inside the Tensor Core and adds up in FP32.

NVFP4 is the hard case, and that is why the article picks it. The faster the Tensor Cores get, the harder it is for everything around them to keep them fed.

![Sixteen E2M1 values and their shared UE4M3 scale](pranjal-nvfp4/nvfp4-format.svg)

## 2. A working Blackwell kernel

On Hopper the accumulator lived in registers. On Blackwell it lives in tensor memory, which frees the registers of every warp for other work.

### 2.1 Seven warps, four jobs

A CTA has 224 threads:

| Warps | Job |
|---|---|
| 0–3 | read the accumulator from tensor memory, convert to FP16, store to global memory |
| 4 | copy the scales into tensor memory and issue the MMAs |
| 5 | TMA loads of A and B |
| 6 | TMA loads of the scale factors |

![The seven warps and the barrier rings between them](pranjal-nvfp4/seven-warps.svg)

They talk through mbarriers. The exceptions are the start, where warps 0 to 4 meet to share the tensor memory address, and the end, where the epilogue warps meet before it is freed. Warp 4 runs only on the even CTA of each pair, because one thread issues the MMA for both:

[`gemm0.cuh`, lines 775–790](https://github.com/pranjalssh/fast.cu/blob/2dfe5e26aecfd9e5f27bf9d5837deea01acda24b/gb300/nvfp4/gemm0.cuh#L775-L790). Comments marked `>>` are added here.

```cpp
// TMEM allocation: epilogue warp 0 allocates for the pair; warps 0-4
// rendezvous before reading the granted base. The TMA producer warps
// never touch TMEM and proceed straight to their loops.
uint32_t taddr = 0;
if (warp_id <= 4) {
    // >> epilogue warp 0 allocates all 512 columns, for the pair
    if (warp_id == 0)
        ptx::tcgen05_alloc_2sm(ptx::to_shared(&smem.hdr.tmem_addr),
                               N_ALLOC_COLS);
    // >> warps 0–4, 160 threads, wait for the address; TMA warps never use tensor memory
    ptx::bar_sync(2, 160);
    taddr = smem.hdr.tmem_addr;
}

const int wg = warp_id >> 2;   // 0 = epilogue warps, 1 = producers + MMA
if (wg == 1) {
    const int pw = warp_id - 4;
    // >> warp 5, lane 0: the A and B loads
    if (pw == 1 && (threadIdx.x % 32) == 0) {
```

### 2.2 The K = 96 MMA

On the GB300, a block-scaled FP4 multiply can read K = 96 instead of 64, and at the largest shape it takes no more cycles. The article's table, at 2 GHz:

| Shape | Cycles | PFLOP/s |
|---|---|---|
| 256 × 128 × 64 | 64 | 10.0 |
| 256 × 128 × 96 | 78 | 12.3 |
| 256 × 256 × 64 | 128 | 10.0 |
| 256 × 256 × 96 | 128 | 15.0 |

So the kernel uses 256 × 256 tiles. The K extent is picked by one bit of the instruction descriptor, not by the instruction's name:

[`gemm0.cuh`, lines 294–321](https://github.com/pranjalssh/fast.cu/blob/2dfe5e26aecfd9e5f27bf9d5837deea01acda24b/gb300/nvfp4/gemm0.cuh#L294-L321). Comments marked `>>` are added here.

```cpp
// Instruction descriptor for tcgen05.mma.kind::mxf4nvf4.block_scale.
// The K extent is selected by BIT 31, not by the asm mnemonic: k_dim=0 runs
// K=64 (0x10400480), k_dim=1 runs K=96 (0x90400480, sm_103a-only) — the
// cheapest quarter of the gap if your kernel is built on the K=64 form
// (blog: the MMA warp). Bit 13 flips which TMEM scale-factor column the MMA reads.
__host__ __device__ static __forceinline__ constexpr uint32_t
mma_inst_desc_mxf4nvf4_block16(
        uint32_t M, uint32_t N,
        uint32_t tmem_sfa_addr, uint32_t tmem_sfb_addr,
        Major a_major, Major b_major,
        bool negate_a, bool negate_b,
        bool k_dim, ScaleFormat sf) {
    constexpr uint32_t MXF4_E2M1 = 1u;
    uint32_t d = 0;
    // >> which of the scale words the MMA reads, for B
    d |= ((tmem_sfb_addr & 0xC0000000u) >> 30) << 4;   // b_sf_id
    // >> both operands E2M1
    d |= MXF4_E2M1 << 7;                               // a_format = E2M1
    d |= MXF4_E2M1 << 10;                              // b_format = E2M1
    if (negate_a) d |= 1u << 13;
    if (negate_b) d |= 1u << 14;
    d |= (static_cast<uint32_t>(a_major) & 0x1u) << 15;
    d |= (static_cast<uint32_t>(b_major) & 0x1u) << 16;
    d |= ((N >> 3) & 0x3Fu) << 17;                     // N in units of 8
    // >> scales in UE4M3
    d |= (static_cast<uint32_t>(sf) & 0x1u) << 23;     // 0 = UE4M3
    d |= ((M >> 4) & 0x1Fu) << 24;                     // m_dim at bits 27-28
    d |= ((tmem_sfa_addr & 0xC0000000u) >> 30) << 29;  // a_sf_id
    // >> bit 31: K = 96 instead of 64
    if (k_dim) d |= 1u << 31;                          // 1 = K=96
    return d;
}
```

### 2.3 Two CTAs per output tile

`tcgen05.mma.cta_group::2.kind::mxf4nvf4.block_scale.scale_vec::4X` makes the tile 256 rows high over a pair of CTAs. Each CTA loads its own 128 rows of A and its own 128 columns' worth of B. The scales of B are different: each CTA holds all of them.

![A 256 × 256 tile split across a pair of CTAs](pranjal-nvfp4/pair-split.svg)

The baseline loads K in stages of 192 values, 96 bytes, into 6 slots for A and B and 7 for the scales:

[`gemm0.cuh`, lines 796–841](https://github.com/pranjalssh/fast.cu/blob/2dfe5e26aecfd9e5f27bf9d5837deea01acda24b/gb300/nvfp4/gemm0.cuh#L796-L841). Comments marked `>>` are added here.

```cpp
int slot = 0, free_phase = 1;
const uint32_t base = ptx::to_shared(&smem);
for (int t = cluster_id; t < total_tiles; t += num_clusters) {
    const int tile  = producer_tile_of(t);
    // >> tiles go down M first
    const int m_row = tile % cluster_grid_m;
    const int n_grp = tile / cluster_grid_m;
    // The pair splits the 256x256 tile: even CTA holds A rows
    // [0,128) and B cols [0,128); odd CTA the other halves.
    // >> this CTA's 128 rows of A and 128 columns of B
    const int m_blk = m_row * CTA_GROUP + int(m_pair);
    const int n_blk = n_grp * CTA_GROUP + int(m_pair);
    #pragma unroll 1
    for (int g = 0; g < num_groups; ++g) {
        // Four 96-byte loads cover the packed K=768 group.
        #pragma unroll
        for (int sub = 0; sub < AB_TMA_SUBS; ++sub) {
            ptx::mbar_wait_parity(&smem.hdr.ab_free[slot], free_phase);
            const uint32_t a_s =
                    base + CD_A_OFF + uint32_t(slot) * CD_AB_STRIDE;
            const uint32_t b_s =
                    base + CD_B_OFF + uint32_t(slot) * CD_AB_STRIDE;
            uint64_t* bar = &smem.hdr.ab_ready[slot];
            // >> only the even CTA announces the bytes, for both CTAs
            if (m_pair == 0)
                ptx::mbar_arrive_expect_tx_cluster(bar, AB_TX);
            // A rides the multicast form with a self mask so the
            // completion routes to the even peer's barrier.
            // >> A uses the multicast form with only its own CTA in the mask, so the completion goes to the even CTA's barrier
            const uint16_t mask_a = uint16_t(1u << m_pair);
            // Read the same row-major FP4 allocation as cuBLAS.
            // K192 uses four 96-byte boxes; K256 uses three
            // 128-byte boxes. The tensor map zero-fills past K.
            const CUtensorMap* a_map = &A_tmap;
            const CUtensorMap* b_map = &B_tmap;
            // >> x counts bytes of K: 384 per group of 768 values
            const int x = g * 384 + sub * AB_LOAD_BYTES;
            const int y_a = m_blk * BLOCK_M;
            const int y_b = n_blk * BLOCK_N_PEER;
            const int z_a = 0;
            const int z_b = 0;
            ptx::cp_async_bulk_tensor_3d_load_multicast(
                    a_s, a_map, x, y_a, z_a,
                    bar, mask_a
                    );
            ptx::cp_async_bulk_tensor_3d_load_2sm_bit24(
                    b_s, b_map, x, y_b, z_b,
                    bar
            );
            if (++slot == CD_AB_SLOTS) { slot = 0; free_phase ^= 1; }
        }
```

For the scales of B, each CTA loads half and multicasts that half to both ([`gemm0.cuh`, lines 884–893](https://github.com/pranjalssh/fast.cu/blob/2dfe5e26aecfd9e5f27bf9d5837deea01acda24b/gb300/nvfp4/gemm0.cuh#L884-L893)). The article measured that as 0.3% faster than having each CTA load the whole slot.

### 2.4 The scale factors

The scales take a separate path, into tensor memory, with `tcgen05.cp.cta_group::2.32x128b.warpx4`. They use the same `VEC16` layout as cuBLASLt. A 4D TMA box of 3 × 4 × 128 bytes gives a tile of 128 rows by 12 scale bytes: 192 values of K. Each K = 96 MMA needs 6 scale bytes per row, so a slot serves two MMAs.

| | Per slot | Tensor memory |
|---|---|---|
| Scales of A | 1,536 bytes: 3 copies | 12 columns |
| Scales of B | 3,072 bytes: 6 copies | 24 columns |
| Together | | 36 columns |

The shared memory map is one struct, so every offset is fixed at compile time:

[`gemm0.cuh`, lines 384–402](https://github.com/pranjalssh/fast.cu/blob/2dfe5e26aecfd9e5f27bf9d5837deea01acda24b/gb300/nvfp4/gemm0.cuh#L384-L402). Comments marked `>>` are added here.

```cpp
struct SmemCD {
    // mbarrier header: four ring regions in handshake order, then the
    // singleton accumulator + teardown barriers (alignas pads it to 1024).
    struct alignas(1024) Header {
        // >> one ready and one free barrier per slot, for each ring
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
    // >> SFB must start on a 1,024-byte boundary for the copy's descriptor
    alignas(1024) uint8_t sfb[CD_SF_SLOTS][CD_SFB_STRIDE];
};
```

Warp 4 copies a slot's scales, then issues the two MMAs that use them:

[`gemm0.cuh`, lines 644–688](https://github.com/pranjalssh/fast.cu/blob/2dfe5e26aecfd9e5f27bf9d5837deea01acda24b/gb300/nvfp4/gemm0.cuh#L644-L688). Comments marked `>>` are added here.

```cpp
if (full_groups >= 1) {
    const uint32_t num_stages = full_groups * 4u;
    uint32_t stage = 0;
    do {
        // One K=192 scale slot and one K=192 A/B slot feed two K=96
        // MMAs. Return each SMEM source through an ordered commit as soon
        // as its final asynchronous reader has been issued.
        const uint32_t sf_bar = smbase + (sf_slot << 3) + SF_READY_OFF;
        // >> wait for this slot's scales
        mbar_wait_relaxed(sf_bar, sf_phase);
        // >> nine tcgen05.cp copies: 3 for SFA, 6 for SFB
        cp_sf_buffer(el, sf_slot, sfa_t0, sfa_t1, sfa_t2,
                     sfb_t0, sfb_t1, sfb_t2, sfb_t3, sfb_t4, sfb_t5,
                     sfa_src_hi, sfa_src_lo, sfb_src_hi, sfb_src_lo);
        // >> the commit frees the scale slot when its copies have finished
        commit_consumed(el, smbase, (sf_bar + SF_FREE_DELTA) - smbase,
                        commit_mask);

        const uint32_t ab_bar = smbase + (ab_slot << 3);
        mbar_wait_relaxed(ab_bar, ab_phase);
        // >> the first group of a tile also waits for the accumulator to be free
        mbar_wait_gated_relaxed(smbase + ACC_FREE_OFF,
                                acc_wait_parity, !need_acc_wait);
        // >> K = 96 at byte 0 of the slot
        mma_cell(el, d_tmem,
                 ab_desc_lo(smbase, A_OFF, ab_slot, 0), a_desc_hi,
                 ab_desc_lo(smbase, B_OFF, ab_slot, 0), b_desc_hi,
                 idesc_w0, sfa_t0, sfb_t0, acc_pred);
        acc_pred = 0xFFFFFFFFu;
        // >> K = 96 at byte 48, reading the second scale word
        mma_cell(el, d_tmem,
                 ab_desc_lo(smbase, A_OFF, ab_slot, 3), a_desc_hi,
                 ab_desc_lo(smbase, B_OFF, ab_slot, 3), b_desc_hi,
                 idesc_w1, sfa_w1, sfb_w1, 0xFFFFFFFFu);
        // >> the commit frees the A and B slot when both MMAs have finished
        commit_consumed(el, smbase, (ab_bar + AB_FREE_DELTA) - smbase,
                        commit_mask);
        need_acc_wait = false;

        const uint32_t next_sf = sf_slot + 1;
        const bool wrap_sf = (next_sf == SF_RING_SLOTS);
        sf_slot = wrap_sf ? 0u : next_sf;
        sf_phase ^= wrap_sf ? 1u : 0u;

        const uint32_t next_ab = ab_slot + 1;
        const bool wrap_ab = (next_ab == AB_RING_SLOTS);
        ab_slot = wrap_ab ? 0u : next_ab;
        ab_phase ^= wrap_ab ? 1u : 0u;

        ++stage;
    } while (stage != num_stages);
}
```

The commit that frees the scale slot is issued before the MMAs that read its data from tensor memory. That is safe because `tcgen05.commit` arrives only when the operations issued before it are done, and the copy to tensor memory is one of them. And since the same thread issues the copies and the MMAs, they run in order, so the next copy can't overwrite scales that an earlier MMA still needs. That is a rule for these pairs of instructions, in the section *Pipelined tcgen05 Instructions* of the [PTX manual](https://docs.nvidia.com/cuda/parallel-thread-execution/). It isn't true of asynchronous operations in general, and two different threads would still have to synchronise.

### 2.5 Reading the accumulator

Each CTA's part of the result is 128 × 256 FP32, which fills columns 0 to 255 of its tensor memory. The scales sit in columns 256 to 291, and 220 columns are unused. The four epilogue warps each take 32 rows and read 8 bands of 32 columns:

[`gemm0.cuh`, lines 944–970](https://github.com/pranjalssh/fast.cu/blob/2dfe5e26aecfd9e5f27bf9d5837deea01acda24b/gb300/nvfp4/gemm0.cuh#L944-L970). Comments marked `>>` are added here.

```cpp
for (int t = cluster_id; t < total_tiles; t += num_clusters) {
    const int tile  = tile_of(t);
    const int m_row = tile % cluster_grid_m;
    const int n_grp = tile / cluster_grid_m;
    const uint32_t tmem_base = taddr + uint32_t(d_db) * D_STRIDE;
    // >> wait until the pair's MMAs for this tile are done
    mbar_wait_relaxed(ptx::to_shared(&smem.hdr.acc_ready),
                      uint32_t(acc_ready_phase));
    acc_ready_phase ^= 1;

    const int off_m = (m_row * CTA_GROUP + int(m_pair)) * BLOCK_M;
    const int off_n = n_grp * BLOCK_N;
    const int row = off_m + epi_warp * 32 + lane_id;
    const bool row_in = (row < M);
    constexpr int EPI_BANDS = BLOCK_N / EPI_CHUNK;   // 8
    #pragma unroll 1
    for (int k = 0; k < EPI_BANDS; ++k) {
        const int band = k;
        const uint32_t taddr_n =
                tmem_base + uint32_t(band) * 32 + taddr_lane;
        uint32_t w[32];
        // >> one band: 32 columns of FP32 per thread
        ptx::tcgen05_ld_32x32b_x32(taddr_n, w);
        // One buffer cannot be reused until all eight bands are out.
        // >> only after the last band may the MMA warp reuse the accumulator
        if (k == EPI_BANDS - 1) {
            ptx::tcgen05_wait_ld_then_arrive_release(
                    &smem.hdr.acc_free, acc_free_rank,
                    /*do_arrive=*/(threadIdx.x % 32) == 0);
        }
```

Baseline: **3.271 PFLOP/s**.

## 3. Optimisation 1: read `%laneid` directly

Every place that picks one thread of a warp tested `threadIdx.x % 32 == 0`. Reading the lane number from its special register is the same test:

[`gemm1.cuh`, lines 90–94](https://github.com/pranjalssh/fast.cu/blob/2dfe5e26aecfd9e5f27bf9d5837deea01acda24b/gb300/nvfp4/gemm1.cuh#L90-L94).

```cpp
static __device__ __forceinline__ uint32_t lane_id() {
    uint32_t r;
    asm("mov.u32 %0, %%laneid;" : "=r"(r));
    return r;
}
```

But the compiler treats the two differently. Values that are the same in every thread of a warp can live in *uniform registers*, and moving a value there takes an `R2UR` instruction. With `%laneid`, the compiled code has 135 fewer `R2UR` and is 848 lines of SASS shorter. It could be better still: some `R2UR` remain, and so does the code that tracks which lanes are active. Changing all five places took the kernel from 3.271 to **5.806 PFLOP/s**, 77.5% faster.

## 4. Optimisation 2: K = 256 and a pipeline

The A and B slots are 128 bytes wide, the width of one 128-byte swizzle, but the baseline filled only 96 bytes of each. Filling them can be more efficient for TMA. But a slot that holds K = 256 needs a different plan for the MMAs, because 256 is not a multiple of 96.

The answer is a fixed group of K = 768, three slots, written out by hand. Its eight K = 96 steps start at different offsets in their slots, and two of them, steps 2 and 5, run from one slot into the next:

![Eight K = 96 steps over three 128-byte windows](pranjal-nvfp4/k-windows.svg)

A step that crosses two slots needs a descriptor that names both. It uses the `tcgen05` descriptor's absolute-address mode, which takes the second window's address in place of a leading-byte offset:

[`gemm2.cuh`, lines 564–575](https://github.com/pranjalssh/fast.cu/blob/2dfe5e26aecfd9e5f27bf9d5837deea01acda24b/gb300/nvfp4/gemm2.cuh#L564-L575). Comments marked `>>` are added here.

```cpp
// K-steps 6 and 7 cross a 128-byte window boundary. Their descriptor address
// comes from `addr_slot`, while the absolute-LBO field comes from the next
// slot whose swizzle window contains the second half.
static __device__ __forceinline__ uint32_t ab_desc_lo_straddle(
        uint32_t smbase, uint32_t ab_base_off,
        uint32_t addr_slot, uint32_t lbo_slot, uint32_t k_atom) {
    const uint64_t d_addr = ptx::mma_smem_desc_k96_sw128(
            // >> the start address comes from the first slot
            smbase + ab_base_off + addr_slot * CD_AB_STRIDE, int(k_atom) * 16);
    const uint64_t d_lbo  = ptx::mma_smem_desc_k96_sw128(
            // >> the absolute offset field comes from the next slot
            smbase + ab_base_off + lbo_slot  * CD_AB_STRIDE, 0);
    return uint32_t(d_addr & 0x0000FFFFu) | uint32_t(d_lbo & 0xFFFF0000u);
}
```

Each A and B slot is committed as free after the last MMA that reads it. For the first and third slots of a group that is right away. The second slot's commit waits until the next scale copies have been issued, which the code's comment calls a measured placement. The article explains that putting the copy first keeps copies and multiplies from serialising.

It also says why the copies don't get a warp of their own. Once Cluster Launch Control needs a warp, there is often none to spare, and at FP4 speed the extra barriers would cost a little too. The scale copies for each pair of steps are issued before the steps themselves:

[`gemm2.cuh`, lines 700–734](https://github.com/pranjalssh/fast.cu/blob/2dfe5e26aecfd9e5f27bf9d5837deea01acda24b/gb300/nvfp4/gemm2.cuh#L700-L734). Comments marked `>>` are added here.

```cpp
// ---- SF batch 1 -> logical steps 2,3 (atoms 6,1) ----
mbar_wait_relaxed(sf_bar1, sf_phase1);
uint32_t sf_slot2, sf_phase2;
{
    const uint32_t nx = sf_slot1 + 1;
    const bool wrap = (nx == SF_RING_SLOTS);
    sf_slot2  = wrap ? 0u : nx;
    sf_phase2 = sf_phase1 ^ (wrap ? 1u : 0u);
}
cp_sf_buffer(el, sf_slot1, sfa_t0, sfa_t1, sfa_t2, sfb_t0, sfb_t1,
             sfb_t2, sfb_t3, sfb_t4, sfb_t5,
             sfa_src_hi, sfa_src_lo, sfb_src_hi, sfb_src_lo);
commit_consumed(el, smbase, (sf_bar1 + SF_FREE_DELTA) - smbase,
                commit_mask);
const uint32_t sf_bar2 = smbase + (sf_slot2 << 3) + SF_READY_OFF;
mbar_wait_relaxed(ab_bar1, ab_phase1);
uint32_t ab_slot2, ab_phase2;
{
    const uint32_t nx = ab_slot1 + 1;
    const bool wrap = (nx == AB_RING_SLOTS);
    ab_slot2  = wrap ? 0u : nx;
    ab_phase2 = ab_phase1 ^ (wrap ? 1u : 0u);
}
const uint32_t ab_bar2 = smbase + (ab_slot2 << 3);
// >> step 2 reads the end of slot 0 and the start of slot 1
mma_cell(el, d_tmem,
         ab_desc_lo_straddle(smbase, A_OFF, ab_slot, ab_slot1, 6), a_desc_hi,
         ab_desc_lo_straddle(smbase, B_OFF, ab_slot, ab_slot1, 6), b_desc_hi,
         idesc_w0, sfa_t0, sfb_t0, 0xFFFFFFFFu);           // step 2, atom 6
// >> slot 0 can be refilled once step 2 is done
// AB0's last reader is MMA2.
commit_consumed(el, smbase, (ab_bar0 + AB_FREE_DELTA) - smbase,
                commit_mask);
mma_cell(el, d_tmem, ab_desc_lo(smbase, A_OFF, ab_slot1, 1), a_desc_hi,
                     ab_desc_lo(smbase, B_OFF, ab_slot1, 1), b_desc_hi,
         idesc_w1, sfa_w1, sfb_w1, 0xFFFFFFFFu);           // step 3, atom 1

```

That took the kernel from 5.806 to **6.676 PFLOP/s**, 15.0%.

The shared memory now holds:

| | Bytes |
|---|---|
| Barriers | 1,024 |
| A: 6 slots of 16,384 | 98,304 |
| B: 6 slots of 16,384 | 98,304 |
| Scales of A: 7 slots of 1,536 | 10,752 |
| Padding | 512 |
| Scales of B: 7 slots of 3,072 | 21,504 |
| **Total** | **230,400 of 232,448, 99.1%** |

Taking one slot from A and B cost 12%, and one from the scales 1.2%.

## 5. Optimisation 3: two overlapping accumulators

Two 256-column accumulators and the 36 scale columns would need 548 columns, and there are 512. So the two accumulators overlap by 36 columns:

![The tensor memory layout before and after the overlap](pranjal-nvfp4/tmem-overlap.svg)

[`gemm3.cuh`, lines 352–357](https://github.com/pranjalssh/fast.cu/blob/2dfe5e26aecfd9e5f27bf9d5837deea01acda24b/gb300/nvfp4/gemm3.cuh#L352-L357). Comments marked `>>` are added here.

```cpp
// Two 256-wide accumulators use a 220-column stride and overlap by the 36
// columns needed for scale factors.
// >> the second accumulator starts 220 columns after the first
constexpr int D_STRIDE     = 220;
constexpr int D_DB         = 2;
constexpr int N_D_COLS     = D_STRIDE + BLOCK_N;
// >> the scales take the last 36 columns
constexpr int SF_TMEM_BASE = 476;
```

The epilogue reads the shared columns first and frees the accumulator after its second band, so the next tile's MMAs can start while it reads the other six:

[`gemm3.cuh`, lines 1063–1078](https://github.com/pranjalssh/fast.cu/blob/2dfe5e26aecfd9e5f27bf9d5837deea01acda24b/gb300/nvfp4/gemm3.cuh#L1063-L1078). Comments marked `>>` are added here.

```cpp
#pragma unroll 1
for (int k = 0; k < EPI_BANDS; ++k) {
    // Buffer 0 drains high-to-low and buffer 1 low-to-high, so
    // their shared columns [220,256) drain first for both.
    // >> buffer 0 from the top, buffer 1 from the bottom
    const int parity = d_db & 1;
    const int band = (parity == 0) ? (EPI_BANDS - 1 - k) : k;
    const uint32_t taddr_n =
            tmem_base + uint32_t(band) * 32 + taddr_lane;
    uint32_t w[32];
    ptx::tcgen05_ld_32x32b_x32(taddr_n, w);
    // Return the old buffer as soon as its shared edge is out.
    // >> after two bands, the shared columns are read
    if (k == 1) {
        ptx::tcgen05_wait_ld_then_arrive_release(
                &smem.hdr.acc_free, acc_free_rank,
                /*do_arrive=*/ptx::lane_id() == 0);
    }
```

That gave **6.822 PFLOP/s**, 2.2%. Freeing the accumulator after only the 36 shared columns, in place of two whole bands, needed fully unrolled loads and was 0.5% slower, so it was dropped. A band of 32 columns also needs only 32 registers per thread, so there is no need to move registers between warps as on Hopper.

## 6. Optimisation 4: 256-bit stores

The article's heading says "int8", but the change is a wider store. A band is 32 FP16 values per thread. Each thread stored every 16 of them as two 128-bit stores; now it stores them as one 256-bit `st.global.v8.b32`. So a band takes two stores in place of four. In the code that is `st_global_b256` in [`gemm4.cuh`](https://github.com/pranjalssh/fast.cu/blob/2dfe5e26aecfd9e5f27bf9d5837deea01acda24b/gb300/nvfp4/gemm4.cuh#L271-L278). The change took the kernel from 6.822 to **7.331 PFLOP/s**, 7.5%, and 100.3% of cuBLAS.

## 7. Optimisation 5: cache hints

The output is written once and never read again, so the store skips L1, where it would compete with the inputs for lines, and marks its line for early eviction from L2, where it would otherwise push out A and B:

[`gemm5.cuh`, lines 264–282](https://github.com/pranjalssh/fast.cu/blob/2dfe5e26aecfd9e5f27bf9d5837deea01acda24b/gb300/nvfp4/gemm5.cuh#L264-L282). Comments marked `>>` are added here.

```cpp
// >> the hint needs the 256-bit store; 128-bit stores at the edge get only the L1 part
// L2::evict_first requires a 256-bit store, but the 128-bit tail can still
// adopt the no-L1-allocation part of the policy at this rung.
static __device__ __forceinline__ void st_global_na_b128(
        uint4* ptr, uint4 v) {
    asm volatile("st.global.L1::no_allocate.v4.b32 "
                 "[%0], {%1, %2, %3, %4};"
                 :: "l"(ptr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w));
}

// Add the output cache policy to the 256-bit store: bypass L1 and evict the
// write-once line first from L2 so it does not displace reusable operands.
static __device__ __forceinline__ void st_global_na_ef_b256(
        void* ptr, uint4 lo, uint4 hi) {
    // >> no L1 allocation, evict first from L2
    asm volatile("st.global.L1::no_allocate.L2::evict_first.v8.b32 [%0], "
                 "{%1, %2, %3, %4, %5, %6, %7, %8};"
                 :: "l"(ptr), "r"(lo.x), "r"(lo.y), "r"(lo.z), "r"(lo.w),
                    "r"(hi.x), "r"(hi.y), "r"(hi.z), "r"(hi.w));
}

```

**7.418 PFLOP/s**, 1.2%.

## 8. Optimisation 6: tell the compiler the block size

`__launch_bounds__` gives only a maximum. `__block_size__((224, 1, 1))`, which becomes the `reqntid` directive, promises the exact size:

[`gemm6.cuh`, lines 822–825](https://github.com/pranjalssh/fast.cu/blob/2dfe5e26aecfd9e5f27bf9d5837deea01acda24b/gb300/nvfp4/gemm6.cuh#L822-L825). Comments marked `>>` are added here.

```cpp
// Promise ptxas the exact block shape and express the launch grid in cluster
// units. The launch helper below owns the corresponding grid convention.
// >> exactly 224 threads
#define NVFP4_BLOCK_ATTR __block_size__((TB_SIZE, 1, 1))
// >> the grid is also given in clusters from now on
constexpr bool GRID_IN_CLUSTERS = true;
```

Without that promise the compiler can't be sure every warp is full, and it guards each instruction that a whole warp has to reach together. The compiled code now needs fewer `BSSY`/`BSYNC` pairs, and registers drop from 62 to 52. The speed hardly moves, but the code the compiler writes is much cleaner. **7.441 PFLOP/s**, 0.3%.

## 9. Optimisation 7: skip the dead tail

The main loop works in groups of 768. 8192 = 10 × 768 + 512, so the last group had only 512 live values, but the earlier rungs ran it in full on zeros that TMA filled in. Now the last group runs only its live K = 96 steps, six of them, and loads only the scale slots they need:

[`gemm7.cuh`, lines 1001–1005](https://github.com/pranjalssh/fast.cu/blob/2dfe5e26aecfd9e5f27bf9d5837deea01acda24b/gb300/nvfp4/gemm7.cuh#L1001-L1005). Comments marked `>>` are added here.

```cpp
// Exact-K tail geometry (the exact-K feed, Other shapes; the host gates K % 16 == 0).
// >> 10 full groups for K = 8192
const int full_groups = K / 768;
// >> 512 left over: 6 steps of 96
const int tail_cells  = (K - full_groups * 768 + (MMA_K - 1)) / MMA_K;
const int t_sf        = (tail_cells + 1) / 2;   // live SF slots in the tail
const int num_groups  = full_groups + (tail_cells ? 1 : 0);
```

[`gemm7.cuh`, lines 1143–1147](https://github.com/pranjalssh/fast.cu/blob/2dfe5e26aecfd9e5f27bf9d5837deea01acda24b/gb300/nvfp4/gemm7.cuh#L1143-L1147).

```cpp
for (int sub = 0; sub < 4; ++sub) {
    // The tail group stores only its live SF slots; dead
    // slots are skipped entirely (no wait, no arrive, no
    // cursor advance — the consumer skips symmetrically).
    if (g == full_groups && sub >= t_sf) break;
```

Producer and consumer have to skip exactly the same slots and barriers. One wait that nobody answers, and the kernel hangs. The tail now computes K = 8,256 in place of 8,448. **7.493 PFLOP/s**, 0.7%.

## 10. Optimisation 8: finish the tail with K = 64

The tail can be exact: 512 = 4 × 96 + 2 × 64, so K = 8192 = 10 × 768 + 4 × 96 + 2 × 64:

[`gemm8.cuh`, lines 1259–1265](https://github.com/pranjalssh/fast.cu/blob/2dfe5e26aecfd9e5f27bf9d5837deea01acda24b/gb300/nvfp4/gemm8.cuh#L1259-L1265). Comments marked `>>` are added here.

```cpp
const int k_rem   = K - full_groups * 768;
// >> 512 mod 96 = 32: two K = 64 steps
const int b64_try = (k_rem % 96 == 64) ? 1 : (k_rem % 96 == 32) ? 2 : 0;
// >> 6 − 2 = 4 steps of 96 remain, which must be even
const int a64     = tail_cells - b64_try;
const int b64     = (b64_try != 0 && k_rem % 32 == 0 && a64 >= 0 &&
                     !(a64 & 1)) ? b64_try : 0;
// Live A/B tail windows on the K64 path (b == 0 keeps all 3).
// >> only 2 of the 3 A and B windows are read
const int t_win   = b64 ? (k_rem / 2 + 127) / 128 : 3;
```

Each combination of K = 96 and K = 64 steps gets its own version of the tail, chosen once per tile:

[`gemm8.cuh`, lines 1047–1060](https://github.com/pranjalssh/fast.cu/blob/2dfe5e26aecfd9e5f27bf9d5837deea01acda24b/gb300/nvfp4/gemm8.cuh#L1047-L1060).

```cpp
if (b64 != 0u) {
    // Once-per-tile subclass dispatch (a = tail_cells - b, even).
    const uint32_t a_c = tail_cells - b64;
    if (b64 == 1u) {
        if (a_c == 0u) return k64_tail(kdi<0>{}, kdi<1>{});
        if (a_c == 2u) return k64_tail(kdi<2>{}, kdi<1>{});
        if (a_c == 4u) return k64_tail(kdi<4>{}, kdi<1>{});
        return k64_tail(kdi<6>{}, kdi<1>{});
    }
    if (a_c == 0u) return k64_tail(kdi<0>{}, kdi<2>{});
    if (a_c == 2u) return k64_tail(kdi<2>{}, kdi<2>{});
    if (a_c == 4u) return k64_tail(kdi<4>{}, kdi<2>{});
    return k64_tail(kdi<6>{}, kdi<2>{});
}
```

**7.564 PFLOP/s**, 0.9%. This is hand-tuning for one shape, 8192 × 8192 × 8192, and the article says so. Another K leaves a different tail.

## 11. Hardware-aware scheduling

Up to now the tiles were handed out in order, down M first. Neighbouring tiles then share B, but not A. The {doc}`H100 worklog <pranjal-h100>` grouped tiles into pockets so that both get reused. Here the pockets lost. The theory is sound, and at this point the article can't say why it fails:

| Order | PFLOP/s |
|---|---|
| Plain order | 7.570 |
| 8 × 8 pockets | 7.508 |

Its explanation comes later. A good local order can still lose if groups of SMs push each other's data out of L2, and nothing coordinates them. What decides that is how the L2 is built.

## 12. The L2 is really two caches

A GB300 is two dies, with 152 SMs and about 128 MB of L2 between them. Each address has a home side, chosen by a hash of the address, and each SM has a near side, its own die. A dependent `atomicAdd` to the near side takes about 148 ns and to the far side about 344 ns, 2.3 times as long.

The side of an address is the parity of the physical address under the mask `0x1EF000`, flipped by a phase for each 2 MB slab. So each 4 KB piece lives on one side, and neighbouring slabs can map the opposite way. The article adds that the longer trip hardly slows a GEMM by itself, because TMA keeps many requests in flight. What interests it more is how the split changes the effective size of the L2: reuse should stay with one group of SMs, and not build up in both halves. The article credits the A100 whitepaper, a talk by Citadel, a footnote in the H100 worklog and ademeure's QuickRunCUDA.

**Splitting the SMs.** Timing each SM against one shared address sorts them into two groups. Not every GPU splits evenly: the article saw 76/76, 72/80 and 74/78 SMs, which is 38/38, 36/40 and 37/39 clusters. So two GPUs of the same model can differ in speed, and power isn't the only thing to blame. The two CTAs of a cluster were always on the same side.

## 13. Optimisation 9: 8 × 8, but L2-aware

Each row of output tiles now belongs to one side: every tile in it is computed by clusters on that side, so every re-read of that part of A comes from SMs near each other. This doesn't move A itself. The hash still spreads each row of A over both halves, so the first read of a piece may cross between the dies. What changes is who reads it again. If the work doesn't divide into whole rows, one boundary row is split between the sides. Every column of tiles is still visited from both sides, so B is shared. At 8192 the grid is 32 × 32 tiles, and the host builds a table of a few KB, one entry per tile, that says which tile each cluster does next.

![Rows of tiles owned by one side, visited in 8 × 8 pockets](pranjal-nvfp4/owned-pockets.svg)

The host splits the rows between the sides in proportion to their work:

[`gemm9.cuh`, lines 2256–2260](https://github.com/pranjalssh/fast.cu/blob/2dfe5e26aecfd9e5f27bf9d5837deea01acda24b/gb300/nvfp4/gemm9.cuh#L2256-L2260).

```cpp
// The owned M-row partition: split the M rows between the two sides in
// proportion to each side's work share, with at most one boundary row shared
// (split along N). Every re-read of a given A row then comes from one side
// only — you can't make the buffer side-pure (the hash reaches bit 12), but
// you CAN own the reuse.
```

and picks the order per shape:

[`gemm9.cuh`, lines 2631–2648](https://github.com/pranjalssh/fast.cu/blob/2dfe5e26aecfd9e5f27bf9d5837deea01acda24b/gb300/nvfp4/gemm9.cuh#L2631-L2648). Comments marked `>>` are added here.

```cpp
// Own the sides always. The 32x32 grid uses the measured 8x8 winner. Other
// grids below the reorder knee keep the plain owned order; past it, pick by
// aspect. The knee sits between the measured ~99 MB still-loses and ~159 MB
// wins points; 128 MiB (both L2 sides) is the threshold this file ships.
inline ScheduleMode pick_schedule(size_t operand_read_bytes, int mblocks,
                                  int nblocks) {
    constexpr size_t REORDER_KNEE = size_t(128) << 20;
    if (operand_read_bytes < REORDER_KNEE) {
        // >> the 8192 cube: owned rows, 8 × 8 pockets
        if (mblocks == 32 && nblocks == 32)
            return ScheduleMode::OWNED_POCKET_8x8;
        return ScheduleMode::OWNED_PLAIN;
    }
    const int lo = std::min(mblocks, nblocks);
    const int hi = std::max(mblocks, nblocks);
    if (lo >= 48 && hi * 4 <= lo * 5)
        return ScheduleMode::OWNED_POCKET_8x4;   // aspect <= 1.25
    return ScheduleMode::HILBERT_IN_OWNED;
}
```

In the kernel, the table is read through `redux.sync.min`, which over 32 equal values returns the same value but lets the compiler treat it as uniform. The article found its effect on speed negligible. Every launch also checks that each cluster landed on the side the table expects:

[`gemm9.cuh`, lines 1291–1317](https://github.com/pranjalssh/fast.cu/blob/2dfe5e26aecfd9e5f27bf9d5837deea01acda24b/gb300/nvfp4/gemm9.cuh#L1291-L1317). Comments marked `>>` are added here.

```cpp
// Placement audit (blog: the L2 trick): one predicated atom.global.add checks
// this SM's censused side against the plan's side for this cluster slot,
// on every launch, timed runs included. A nonzero counter voids the run.
{
    unsigned smid;
    asm volatile("mov.u32 %0, %%smid;" : "=r"(smid));
    // >> count any CTA on the wrong side; a nonzero count voids the run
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
    // >> the tile for persistent step t, from the table
    return int(to_uniform(uint32_t(l2a_route_tables[table_offset + t])));
};

auto producer_tile_of = [&](int t) -> int {
    // This loop runs only on lane 0, so its route-table load is already
    // scalar. tile_of() instead performs a warp-wide uniform reduction.
    return int(l2a_route_tables[table_offset + t]);
};
```

| Order | PFLOP/s |
|---|---|
| Plain order | 7.570 |
| 8 × 8 pockets, or a Hilbert curve | 7.508 |
| 8 × 8 pockets with rows owned by one side | 7.646 |

Each shape gets its own schedule, and on several shapes the kernel is still not faster than cuBLAS.

## 14. How it was measured

Inputs rotate between launches so that L2 doesn't stay warm, the two kernels alternate which goes first over 5 rounds of 25 back-to-back launches, and between rounds the GPU cools for at least 8 seconds, until its idle clock is back where it started. The article leads with this protocol because it is closer to a real workload.

| Protocol | Ours, PFLOP/s | cuBLASLt | Ratio |
|---|---|---|---|
| The one above, the headline | 7.653 | 7.307 | 1.0473 |
| Triton style, L2 cleared before each launch | 7.179 | 6.711 | 1.0698 |
| SM clock fixed at 1,305 MHz | 6.734 | 6.245 | 1.0783 |
| 60-second sustained blocks | 6.424 | 6.181 | 1.0392 |

## 15. Conclusion

The kernel is an NVFP4 GEMM from scratch that beats cuBLAS by 4.7% at 8192. AMD's GPUs have the same quirk, and AMD is open about it and often designs for it.

The article stands on earlier Blackwell kernels, and names them: gau-nernst's {doc}`tcgen05 article <gau-nernst>`, Daniel Vegamyhre in MXFP8, Paul Chan in BF16, and Ali and the Modular team. Vegamyhre and Chan had already carried Hilbert curves over to Blackwell.

:::{admonition} Where the code and the article differ, and what the code adds
:class: my-word

- **The order of the tiles.** The article calls the order before Optimisation 9 "row-major". In the code a tile number is `m_row + n_col × mblocks` and the comment says "M fast, N slow" ([`gemm0.cuh`](https://github.com/pranjalssh/fast.cu/blob/2dfe5e26aecfd9e5f27bf9d5837deea01acda24b/gb300/nvfp4/gemm0.cuh#L743-L746)), so consecutive tiles go down a column of C.
- **The last rung's number.** Optimisation 8 ends at 7.564 PFLOP/s, but the plain order in the scheduling tables is 7.570. The scheduling tables were most likely measured with `gemm9.cuh` and its `--schedule` option, a separate run, so the two needn't match.
- **Optimisation 6 changes two things.** Besides `__block_size__`, `gemm6.cuh` also launches the grid in units of clusters (`GRID_IN_CLUSTERS`), which the article doesn't mention.
- **The tail in Optimisation 7.** The A and B producer still loads all three windows of the last group, even though the third lies past K; only the scale slots are skipped. Optimisation 8's `t_win` is what stops that load.
- **The scheduler's defaults.** `pick_schedule` uses owned 8 × 8 pockets only for a 32 × 32 grid below 128 MiB of operand reads. Above that it uses 8 × 4 pockets for near-square grids and a Hilbert curve within each side otherwise, and the code's comments say 8 × 4 won the sweep on big squares.
:::

## Licence

The code above is from [fast.cu](https://github.com/pranjalssh/fast.cu), copyright (c) 2024 Pranjal Shankhdhar, used under its [MIT licence](https://github.com/VerySmallBrain/llm-systems/blob/main/LICENSE-fast-cu).
