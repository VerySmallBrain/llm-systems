# Pipelines

The {doc}`block-scaled kernel <../block-scaled/pipelines>` has three CUTLASS pipelines: AB, ACC and the C store. `gemm9.cuh` builds its own from raw mbarriers, and they come out differently: two input rings in place of one, one accumulator handoff, and no C store pipeline, because the epilogue writes straight to global memory.

| Ring | Producer | Consumer | Slots |
|---|---|---|---|
| A and B | warp 5 of both CTAs: TMA | warp 4 of the even CTA: MMA | 6 |
| Scales | warp 6 of both CTAs: TMA | warp 4 of the even CTA: `tcgen05.cp` | 7 |
| Accumulator | warp 4: MMA | warps 0–3 of both CTAs | 2 buffers, one pair of barriers |

## The barriers

[`gemm9.cuh`, lines 1320–1340](https://github.com/pranjalssh/fast.cu/blob/2dfe5e26aecfd9e5f27bf9d5837deea01acda24b/gb300/nvfp4/gemm9.cuh#L1320-L1340). Comments marked `>>` are added here.

```cpp
if (warp_id == 0 && ptx::lane_id() == 0) {
    // Arrival counts are derived from the topology, never tuned:
    // "ready" = one producer expect_tx per slot (bit-24 routes both
    // peers' bytes to the even CTA's barrier); "free" = one consumer
    // commit per slot reuse.
    #pragma unroll
    for (int s = 0; s < CD_AB_SLOTS; ++s) {
        // >> ready: one arrival, the even CTA's expect_tx; free: one arrival, the MMA warp's commit
        ptx::mbar_init(&smem.hdr.ab_ready[s], 1);
        ptx::mbar_init(&smem.hdr.ab_free[s], 1);
    }
    #pragma unroll
    for (int s = 0; s < CD_SF_SLOTS; ++s) {
        ptx::mbar_init(&smem.hdr.sf_ready[s], 1);
        ptx::mbar_init(&smem.hdr.sf_free[s], 1);
    }
    // >> the accumulator is ready: one commit per tile
    ptx::mbar_init(&smem.hdr.acc_ready, 1);
    // >> the accumulator is free: one arrival per epilogue warp of both CTAs
    ptx::mbar_init(&smem.hdr.acc_free, N_EPI_WARPS * CTA_GROUP);   // 4 x 2 = 8
    // >> the teardown handshake between the two CTAs
    ptx::mbar_init(&smem.hdr.dealloc, 32);   // one warp's lanes, cross-peer
    ptx::fence_mbarrier_init_release_cluster();
}
ptx::cluster_sync_rel_acq();
```

Each CTA has all of these barriers, but they are not all used in both:

| Barrier | Waited on by | Arrived on by |
|---|---|---|
| `ab_ready`, `sf_ready` | the even CTA's MMA warp only | the even CTA's `expect_tx`; the bytes of both CTAs' loads |
| `ab_free`, `sf_free` | the producers of each CTA, on their own copy | the MMA warp's `tcgen05.commit`, multicast to both CTAs |
| `acc_ready` | the epilogue of each CTA, on its own copy | the MMA warp's commit, multicast to both |
| `acc_free` | the MMA warp, on the even CTA | 8 epilogue warps, 4 from each CTA, on the even CTA's copy |

So the odd CTA's `ab_ready` and `sf_ready` are never used. Its loads count on the even CTA's barrier, because the address of every load and `expect_tx` has bit 24 cleared (line 163).

## A ring slot, from empty to empty

1. The producer waits on the slot's `free` barrier, starting at phase 1 so that the first round passes at once.
2. The even CTA's producer arms `ready` with the bytes of both CTAs. Both producers issue their loads.
3. The MMA warp waits on `ready`, then issues the MMAs or the copies that read the slot.
4. After the last of them, the MMA warp issues `tcgen05.commit` to `free`, multicast to both CTAs. It arrives when everything issued before it has finished, not when the commit is issued. The commit usually comes right after that last operation. The exception is the second A/B slot of each group: its last reader is step 5, but its commit waits until the next scale copies have been issued. The code's comment calls that a measured placement (line 811).

The A/B and scale rings run on their own, with separate slots and phases. In one group the MMA warp waits 3 times on `ab_ready` and 4 times on `sf_ready`, interleaved in the order its eight steps need them (see [the table in the MMA warp's section](#mma-warp-warp-4)).

### Two spellings of the barrier wait

[`gemm9.cuh`, lines 479–491](https://github.com/pranjalssh/fast.cu/blob/2dfe5e26aecfd9e5f27bf9d5837deea01acda24b/gb300/nvfp4/gemm9.cuh#L479-L491). Comments marked `>>` are added here.

```cpp
// Relaxed blocking wait (no .acquire): the tcgen05 pipeline's own ordering
// covers these ring waits, and the .acquire form perturbs the scoreboard
// cadence on the issuing warp. Waits sit AT the consuming site — the carried
// one-stage-ahead try_wait peeks that used to gate them measured as pure
// overhead and were removed.
static __device__ __forceinline__ void mbar_wait_relaxed(
        uint32_t bar_smem, uint32_t parity) {
    asm volatile(
        "{\n\t.reg .pred p;\n\t"
        // >> .acquire and .cta left out: PTX fills them in
        "WAIT_%=: mbarrier.try_wait.parity.shared.b64 p, [%0], %1, 10000000;\n\t"
        "@!p bra WAIT_%=;\n\t}\n"
        :: "r"(bar_smem), "r"(parity) : "memory");
}
```

The producers' waits write `.acquire.cta` out (line 149). The MMA warp's leave it out, and so does the epilogue's wait on `acc_ready` (line 1527). The comment and the function's name take that for a relaxed wait, but it isn't one. When PTX code leaves the two words out, they default to `.acquire` and `.cta`. NVIDIA's assembler turns both spellings into the same machine code, byte for byte, and gives different code only when `.relaxed` is written out (checked with CUDA 13.5's `ptxas`). So whatever the author measured, it wasn't a weaker wait.

:::{admonition} Mix-up
:class: mixup

**First version:** "The producers' waits use `.acquire` (line 149). The MMA warp's don't".

**Corrected:** They all do. In PTX, leaving the word out means `.acquire`. A relaxed wait has to say `.relaxed`.

**The trap:** The code's comment says "no .acquire", and the function is called `mbar_wait_relaxed`. Comments and names tell you what the author had in mind. What an instruction does is in the PTX manual, or in the machine code.
:::

### The tail

In the last group of a tile, both sides skip the same slots. The producers stop early:

[`gemm9.cuh`, lines 1383–1383](https://github.com/pranjalssh/fast.cu/blob/2dfe5e26aecfd9e5f27bf9d5837deea01acda24b/gb300/nvfp4/gemm9.cuh#L1383-L1383).

```cpp
if (g == full_groups && sub >= t_win) break;
```

and the MMA warp's tail code uses only the slots it needs. Neither waits on, arrives on or advances past a skipped slot, so the cursors on both sides stay in step without any message between them.

## How the pipelines nest

### 1. One output tile

Leave the warps out for a moment and follow one 256 × 256 tile.

**Filling the accumulator.** One accumulator is held for the whole tile. Inside it, two input rings turn at different speeds:

```py
def fill_accumulator(tile):
    for group in range(11):                       # 10 groups of K = 768, then the last 512
        full = group < 10
        widths = [96] * 8 if full else [96, 96, 96, 96, 64, 64]
        for step, width in enumerate(widths):
            if step % 2 == 0:                     # one scale slot serves two multiplies
                SF.wait_ready()
                copy_scales_to_TMEM()
                SF.release_oldest()
            if step == 6:                         # held back until after this scale copy
                AB.release_oldest()
            if step in (0, 2) or (full and step == 5):
                AB.wait_ready()                   # the first step to touch a new A/B slot
            first = group == 0 and step == 0
            if first:
                ACC.wait_free()
            multiply(width, accumulate=not first)
            if step in (2, len(widths) - 1):      # the last step to read an A/B slot
                AB.release_oldest()
    ACC.commit_ready()
```

The scales set the pace: a wait, a copy and a release come before every pair of multiplies. The A/B slots don't follow that pace, because a scale slot holds K = 192 and an A/B slot K = 256. Step 2 is the last to read the group's first A/B slot, so a release falls between steps 2 and 3. Step 5 is the first to need its third, so a wait falls between steps 4 and 5. The waits can't sit in one simple loop over pairs of multiplies, and the code writes the whole group out by hand.

`release_oldest()` asks for the release of the oldest slot still held. The release itself comes when the work that reads the slot is done.

:::{admonition} Mix-up
:class: mixup

**First version:** As written, the outline gave every scale slot one A/B wait, two multiplies of "K = 96 each" and one A/B release.

**Corrected:** A full group has three A/B waits for its four scale slots. One wait and one release fall between the two multiplies of a pair, and the last group is shorter. The first version adds up to K = 8,448 with 44 A/B waits. The kernel does 8,192 with 32.

**The trap:** The scales fit a tidy loop, so it is tempting to put A and B in the same one. Two rings with different slot sizes don't turn together. Adding up K over the outline shows it at once.
:::

**Emptying the accumulator.** The accumulator is the source, and there is no output ring inside:

```py
def empty_accumulator(tile):
    ACC.wait_ready()
    for i in range(8):                     # 8 bands of 32 columns
        band = 7 - i if tile.buffer == 0 else i
        registers = load_from_accumulator(band)
        if i == 1:                         # the second band is out
            wait_for_loads()
            ACC.arrive_free()              # one arrival per warp, 8 for the pair
        store_to_C(band, convert(registers))
```

The first loop cuts the work along K, and every step touches the whole tile. The second cuts the result along N, and every band already has all of K in it.

### 2. Who does what

```py
# Warp 5 of each CTA
for tile in my_tiles:
    for slot in tile.ab_slots:         # 32
        AB.wait_free()
        load_A_and_B(slot)

# Warp 6 of each CTA
for tile in my_tiles:
    for slot in tile.scale_slots:      # 43
        SF.wait_free()
        load_scales(slot)

# Warp 4, on the even CTA only
for tile in my_tiles:
    fill_accumulator(tile)

# Warps 0 to 3 of each CTA
for tile in my_tiles:
    empty_accumulator(tile)
```

Four roles, each with its own place in the list of tiles. NVIDIA's kernel has three, because one warp loads everything there. In both, the MMA warp stands in the middle: it empties the input rings and fills the accumulator.

### 3. The code, warp by warp

#### Set-up

Warp 0 initialises the barriers, and the two CTAs meet, as [the first excerpt above](#the-barriers) shows. Then warp 0 allocates tensor memory, and warps 0 to 4, 160 threads, meet so that all of them see its address. Warps 5 and 6 have no use for tensor memory. They skip this and start loading at once.

#### A and B, warp 5

[`gemm9.cuh`, lines 1384–1391](https://github.com/pranjalssh/fast.cu/blob/2dfe5e26aecfd9e5f27bf9d5837deea01acda24b/gb300/nvfp4/gemm9.cuh#L1384-L1391). Comments marked `>>` are added here.

```cpp
// >> wait until the MMA warp has freed this slot
ptx::mbar_wait_parity(&smem.hdr.ab_free[slot], free_phase);
// >> where the slot lies in shared memory
const uint32_t a_s =
        base + CD_A_OFF + uint32_t(slot) * CD_AB_STRIDE;
const uint32_t b_s =
        base + CD_B_OFF + uint32_t(slot) * CD_AB_STRIDE;
uint64_t* bar = &smem.hdr.ab_ready[slot];
// >> only the even CTA announces the bytes of the pair
if (m_pair == 0)
    ptx::mbar_arrive_expect_tx_cluster(bar, AB_TX);
```

One lane does everything here. It waits until the slot is free. On the even CTA it then tells the slot's `ready` barrier to expect 65,536 bytes, the A and B of both CTAs. Both CTAs issue their own two loads ({doc}`Tensor trace <tensor_trace>`), and the lane goes on to the next slot without waiting for them. The slot becomes ready when the last byte lands. After slot 5 the ring starts again at slot 0 and the phase flips.

#### Scales, warp 6

The same steps on a ring of its own, with 7 slots and 9,216 bytes. Each CTA's half of the scales of B is written into both CTAs, so this warp also writes into the other CTA's slot. That is safe because one commit frees the slot in both CTAs, after the copies that read it in both. Each producer waits for it on its own `sf_free`, perhaps at a different moment, and the two write different halves of the slot.

(mma-warp-warp-4)=
#### MMA warp, warp 4

It runs only on the even CTA, on one lane. From tile to tile it carries five numbers: which accumulator is next, and a slot and a phase for each ring.

A group starts like this:

[`gemm9.cuh`, lines 696–731](https://github.com/pranjalssh/fast.cu/blob/2dfe5e26aecfd9e5f27bf9d5837deea01acda24b/gb300/nvfp4/gemm9.cuh#L696-L731). Comments marked `>>` are added here.

```cpp
// ---- SF batch 0 -> logical steps 0,1 (atoms 0,3) ----
const uint32_t sf_bar0 = smbase + (sf_slot << 3) + SF_READY_OFF;
// >> 1: are the scales of K 0 to 191 here?
mbar_wait_relaxed(sf_bar0, sf_phase);
uint32_t sf_slot1, sf_phase1;
{
    const uint32_t nx = sf_slot + 1;
    const bool wrap = (nx == SF_RING_SLOTS);
    sf_slot1  = wrap ? 0u : nx;
    sf_phase1 = sf_phase ^ (wrap ? 1u : 0u);
}
// >> 2: copy them into the 36 columns
cp_sf_buffer(el, sf_slot, sfa_t0, sfa_t1, sfa_t2, sfb_t0, sfb_t1,
             sfb_t2, sfb_t3, sfb_t4, sfb_t5,
             sfa_src_hi, sfa_src_lo, sfb_src_hi, sfb_src_lo);
// >> 3: free the scale slot once the copy is done
commit_consumed(el, smbase, (sf_bar0 + SF_FREE_DELTA) - smbase,
                commit_mask);
const uint32_t sf_bar1 = smbase + (sf_slot1 << 3) + SF_READY_OFF;
const uint32_t ab_bar0 = smbase + (ab_slot << 3);
// >> 4: are A and B of K 0 to 255 here?
mbar_wait_relaxed(ab_bar0, ab_phase);
uint32_t ab_slot1, ab_phase1;
{
    const uint32_t nx = ab_slot + 1;
    const bool wrap = (nx == AB_RING_SLOTS);
    ab_slot1  = wrap ? 0u : nx;
    ab_phase1 = ab_phase ^ (wrap ? 1u : 0u);
}
const uint32_t ab_bar1 = smbase + (ab_slot1 << 3);
{
    const uint32_t acc_bar = smbase + ACC_FREE_OFF;
    // >> 5: first group only: is the accumulator free?
    mbar_wait_gated_relaxed(acc_bar, acc_wait_parity, !need_acc_wait);
}
// >> 6: the first two multiplies
mma_cell(el, d_tmem, ab_desc_lo(smbase, A_OFF, ab_slot, 0), a_desc_hi,
                     ab_desc_lo(smbase, B_OFF, ab_slot, 0), b_desc_hi,
         idesc_w0, sfa_t0, sfb_t0, acc_pred);              // step 0, atom 0
mma_cell(el, d_tmem, ab_desc_lo(smbase, A_OFF, ab_slot, 3), a_desc_hi,
                     ab_desc_lo(smbase, B_OFF, ab_slot, 3), b_desc_hi,
         idesc_w1, sfa_w1, sfb_w1, 0xFFFFFFFFu);           // step 1, atom 3
```

The order says a lot. The scales are copied before the warp knows whether it may write to the accumulator. That is safe, because the copy touches only the scale columns, and it means the first multiply can start as soon as the accumulator is free. No multiply is issued before the wait on `acc_free` has passed.

The rest of the group repeats this with the slots shifted. Here is all of it, in the order the lane issues it, with the slots numbered from where the group starts:

| Waits for | Issues | Asks to free |
|---|---|---|
| scale slot 0 | the copy of its scales | scale slot 0 |
| A/B slot 0, and the accumulator in the first group | steps 0 and 1 | |
| scale slot 1 | the copy of its scales | scale slot 1 |
| A/B slot 1 | step 2, from slots 0 and 1 | A/B slot 0 |
| | step 3 | |
| scale slot 2 | the copy of its scales | scale slot 2 |
| | step 4 | |
| A/B slot 2 | step 5, from slots 1 and 2 | |
| scale slot 3 | the copy of its scales | scale slot 3, then A/B slot 1 |
| | steps 6 and 7 | A/B slot 2 |

Slot 1 of A and B could be freed right after step 5. The code frees it a little later, behind the next scale copy. The article's reason is that putting the copy first breaks up a serialisation between copies and multiplies.

The last 512 values go through a shorter version in the same order, with 3 scale slots, 2 A/B slots and 6 multiplies. Its steps 4 and 5 are K = 64, and both lie inside A/B slot 1. So there is no third A/B slot to wait for, and slot 1 is freed after step 5.

After the last multiply the lane commits to `acc_ready`. It doesn't wait for the Tensor Cores, so it can already be copying the next tile's first scales while they finish this one.

#### Epilogue, warps 0 to 3

[`gemm9.cuh`, lines 1526–1529](https://github.com/pranjalssh/fast.cu/blob/2dfe5e26aecfd9e5f27bf9d5837deea01acda24b/gb300/nvfp4/gemm9.cuh#L1526-L1529). Comments marked `>>` are added here.

```cpp
// >> buffer 0 at column 0, buffer 1 at column 220
const uint32_t tmem_base = taddr + uint32_t(d_db) * D_STRIDE;
// >> wait until the last multiply of this tile has finished
mbar_wait_relaxed(ptx::to_shared(&smem.hdr.acc_ready),
                  uint32_t(acc_ready_phase));
acc_ready_phase ^= 1;
```

Picking the buffer only works out an address. The wait is what allows the warp to read. PTX also has a fence for this kind of hand-over from one thread to another, `tcgen05.fence::after_thread_sync`, and its own example puts it between such a wait and the load. This kernel compiles without one. So read this as what the code does, not as proof that the order is guaranteed.

All 128 threads of the CTA then read their own row, band by band, and store it straight to C ({doc}`Tensor trace <tensor_trace>` has that code). After the second band, one lane of each warp arrives on the even CTA's `acc_free`, the subject of [the next section](#the-accumulator-handoff). The four warps don't wait for one another between bands, because each thread reads its own lane and writes its own row of C.

#### All four together

A tile takes 32 A/B slots and 43 scale slots. 32 isn't a multiple of 6, and 43 isn't a multiple of 7, so each tile starts at a different place in both rings:

| Tile of this cluster | First A/B slot | First scale slot | Accumulator |
|---|---|---|---|
| 0 | 0 | 0 | 0 |
| 1 | 2 | 1 | 1 |
| 2 | 4 | 2 | 0 |
| 3 | 0 | 3 | 1 |
| 4 | 2 | 4 | 0 |

The first A/B slot comes round again every 3 tiles and the first scale slot every 7. Tile 7 starts in scale slot 0 like tile 0, but in the other phase, so the slot number alone isn't enough. That is why the MMA warp has to carry its slots and phases from tile to tile. The producers do the same with `slot` and `free_phase`, and since all of them count the same slots, they agree without a message.

## The accumulator handoff

There are two accumulator buffers but only one `acc_ready` and one `acc_free`. That works because the MMA warp can never get more than one tile ahead.

The MMA warp waits for `acc_free` once per tile, at its first group:

[`gemm9.cuh`, lines 672–676](https://github.com/pranjalssh/fast.cu/blob/2dfe5e26aecfd9e5f27bf9d5837deea01acda24b/gb300/nvfp4/gemm9.cuh#L672-L676). Comments marked `>>` are added here.

```cpp
// The tile's first MMA overwrites the accumulator buffer this tile owns;
// the @216 "buffer free" wait runs once, before the first group.
// >> the parity this tile waits for
const uint32_t acc_wait_parity = d_parity;
d_parity ^= 1u;
// >> and the buffer it writes: they flip together
const uint32_t d_tmem = d_parity * uint32_t(D_STRIDE) + taddr;
```

[`gemm9.cuh`, lines 722–725](https://github.com/pranjalssh/fast.cu/blob/2dfe5e26aecfd9e5f27bf9d5837deea01acda24b/gb300/nvfp4/gemm9.cuh#L722-L725). Comments marked `>>` are added here.

```cpp
{
    const uint32_t acc_bar = smbase + ACC_FREE_OFF;
    // >> the wait is skipped for every group after the first
    mbar_wait_gated_relaxed(acc_bar, acc_wait_parity, !need_acc_wait);
}
```

Its state starts with `d_parity = 1`, so the first tile waits for parity 1 on a fresh barrier, which passes at once. The second tile waits for parity 0, which completes only when the 8 epilogue warps have released the first tile. So tile $t + 1$ always waits for the epilogue of tile $t$.

The epilogue doesn't make it wait long. It releases a buffer after two of its eight bands, the ones that hold the 36 columns the two buffers share:

[`gemm9.cuh`, lines 125–136](https://github.com/pranjalssh/fast.cu/blob/2dfe5e26aecfd9e5f27bf9d5837deea01acda24b/gb300/nvfp4/gemm9.cuh#L125-L136). Comments marked `>>` are added here.

```cpp
static __device__ __forceinline__ void tcgen05_wait_ld_then_arrive_release(
        uint64_t* bar, uint32_t cta_rank, bool do_arrive) {
    const uint32_t mapped = mapa_shared_cluster(to_shared(bar), cta_rank);
    asm volatile(
        "{\n\t"
        ".reg .pred %%pdo;\n\t"
        "setp.ne.s32 %%pdo, %1, 0;\n\t"
        // >> first wait for this thread's tensor memory loads to finish
        "tcgen05.wait::ld.sync.aligned;\n\t"
        // >> then arrive on the even CTA's acc_free, with release ordering
        "@%%pdo mbarrier.arrive.release.cta.shared::cluster.b64 _, [%0], 1;\n\t"
        "}\n\t"
        :: "r"(mapped), "r"((int)do_arrive) : "memory");
}
```

Two bands, because one isn't enough. The shared columns are 220 to 255, 36 of them, and a band is 32 wide:

| | Buffer 0 | Buffer 1 |
|---|---|---|
| Columns | 0–255 | 220–475 |
| Order of the bands | 7, 6, 5, 4, 3, 2, 1, 0 | 0, 1, 2, 3, 4, 5, 6, 7 |
| First band covers | 224–255 | 220–251 |
| Second band covers | 192–223 | 252–283 |
| Still to be read after the release | 0–191 | 284–475 |

After the first band, four shared columns are still unread. After the second, none are, and what is left lies outside the other buffer.

So the overlap gives the MMA warp most of an epilogue to run ahead. Once all eight epilogue warps have two bands out, and the next tile's first inputs are there, its MMAs may start while the other six bands are still being read. The block-scaled kernel's {doc}`overlapping case <../block-scaled/pipelines>` releases its accumulator early for the same reason, with the same limit: one tile ahead. There the shared part is 48 columns, because its scales for a K step of 256 take 48, and two pieces of 32 cover that as well.

After each tile, the MMA warp commits to `acc_ready`, multicast to both CTAs, and at the end it waits for the last release:

[`gemm9.cuh`, lines 1494–1508](https://github.com/pranjalssh/fast.cu/blob/2dfe5e26aecfd9e5f27bf9d5837deea01acda24b/gb300/nvfp4/gemm9.cuh#L1494-L1508). Comments marked `>>` are added here.

```cpp
for (int t = cluster_id; t < total_tiles; t += num_clusters) {
    st = mainloop_tile(taddr, smbase, st, commit_mask,
                       uint32_t(full_groups),
                       uint32_t(tail_cells),
                       uint32_t(b64), uint32_t(t_win)
                       );
    // The outer role branch already leaves exactly one issuer.
    // >> one commit per tile, to both CTAs' acc_ready
    asm volatile(
        "tcgen05.commit.cta_group::2.mbarrier::arrive::one"
        ".shared::cluster.multicast::cluster.b64 [%0], %1;"
        :: "r"(smbase + uint32_t(MB_ACC_READY)),
           "h"(uint16_t(0x3)) : "memory");
}
// Drain the final tile's buffer-free arrive before exiting.
// >> before exiting, wait until the epilogue has released the last tile
mbar_wait_relaxed(smbase + uint32_t(MB_ACC_FREE), st.d_parity);
```

## No C store pipeline

The epilogue converts and stores each band straight from registers. There is no shared memory buffer for C to reuse, so nothing to track. In CUTLASS's terms, the C store pipeline is replaced by the stores themselves.

## The end of the kernel

The producers end by waiting until their last slot has been consumed, then arm its `ready` barrier once more, with no load behind it:

[`gemm9.cuh`, lines 1417–1427](https://github.com/pranjalssh/fast.cu/blob/2dfe5e26aecfd9e5f27bf9d5837deea01acda24b/gb300/nvfp4/gemm9.cuh#L1417-L1427). Comments marked `>>` are added here.

```cpp
// Drain: wait for the last-filled slot to be consumed, then hand
// it one clean-shutdown expect_tx.
{
    const int t_slot  = (slot == 0) ? CD_AB_SLOTS - 1 : slot - 1;
    const int t_phase = (slot == 0) ? free_phase : (free_phase ^ 1);
    // >> wait for the last slot to be freed
    ptx::mbar_wait_parity(&smem.hdr.ab_free[t_slot],
                                  uint32_t(t_phase));
    if (m_pair == 0)
        // >> the code calls this a clean-shutdown expect_tx
        ptx::mbar_arrive_expect_tx_cluster(
                &smem.hdr.ab_ready[t_slot], AB_TX);
}
```

Nothing waits on that barrier afterwards. The code doesn't say why the extra `expect_tx` is needed.

Then the epilogue warps of each CTA meet, and warp 0 of each CTA tells the other CTA it has finished before freeing tensor memory for the pair:

[`gemm9.cuh`, lines 1623–1636](https://github.com/pranjalssh/fast.cu/blob/2dfe5e26aecfd9e5f27bf9d5837deea01acda24b/gb300/nvfp4/gemm9.cuh#L1623-L1636). Comments marked `>>` are added here.

```cpp
// Teardown: only the epilogue warps rendezvous per CTA; warp 0 then runs
// the cross-peer dealloc handshake. Producer and MMA warps exit freely —
// their drains above already order their work.
if (wg == 0) {
    // >> the four epilogue warps of this CTA
    ptx::bar_sync(3, 128);
    if (warp_id == 0) {
        ptx::tcgen05_relinquish_2sm();
        const uint32_t peer_rank = crank ^ 1u;
        // All 32 lanes arrive the PEER's count-32 barrier = one flip.
        // >> all 32 lanes arrive on the other CTA's barrier, which expects 32
        ptx::mbar_arrive_cluster_release(&smem.hdr.dealloc, peer_rank);
        // >> and wait until the other CTA has done the same
        ptx::mbar_wait_parity(&smem.hdr.dealloc, 0);
        // >> then free all 512 columns
        ptx::tcgen05_dealloc_2sm(taddr, N_ALLOC_COLS);
    }
}
```

That is the same race that gau-nernst's [v5](https://gau-nernst.github.io/tcgen05/#2-sm-mma) left open and v6 closed with a cluster barrier: neither CTA may free tensor memory while the other could still use it.

## Backpressure

The chain is shorter than in the block-scaled kernel, because the epilogue has no C ring to wait for:

1. a slow epilogue releases its buffer late
2. the MMA warp waits on `acc_free` at the start of the next tile
3. it stops consuming and freeing slots
4. the A/B and scale rings fill
5. the TMA warps wait on `free`

How far the loads get depends on where the MMA warp stops. It waits for `acc_free` only after it has copied the new tile's first scale slot and seen its first A/B slot full (lines 697–725). So if every slot of the last tile has been freed, the TMA warps can still load 6 A/B slots of the new tile, and 8 scale slots: the 7 in the ring and the one already copied. Both come to K = 1,536. Then they wait too. This is one possible sequence, and which part stalls first depends on how long each one takes.

Once all eight warps have arrived on `acc_free`, a slow store of the other six bands can't hold up the next tile's MMAs any more. It can still hold up the tile after that, because the same warps have to finish this tile before they can read and release the next one. A slow store of the first band can hold up even the next tile: a warp stores that band before it loads the second, and only then releases. So what counts is when each warp reaches its release, not whether the whole epilogue is shorter than a tile's MMAs.

:::{admonition} Mix-up
:class: mixup

**First version:** The cost of a slow epilogue "shows up only if it takes longer than a whole tile's MMAs".

**Corrected:** A delay before the release costs time however short the epilogue is.

**The trap:** Comparing two totals hides where the release sits. Say the MMAs take 100 and the epilogue 30. A stall of 10 in the first band moves the release by 10, though the epilogue still takes only 40. Ask when the next tile is allowed to start, not how long this one lasts.
:::
