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
| `dealloc` | epilogue warp 0 of each CTA, on its own copy | the 32 lanes of the other CTA's epilogue warp 0, at the end |

So the odd CTA's `ab_ready` and `sf_ready` are never used. Its loads count on the even CTA's barrier, because the address of every load and `expect_tx` has bit 24 cleared (line 163).

## A ring slot, from empty to empty

1. The producer waits on the slot's `free` barrier, starting at phase 1 so that the first round passes at once.
2. The even CTA's producer arms `ready` with the bytes of both CTAs. Both producers issue their loads.
3. The MMA warp waits on `ready`, then issues the MMAs or the copies that read the slot.
4. After the last of them, the MMA warp issues `tcgen05.commit` to `free`, multicast to both CTAs. It arrives when everything issued before it has finished, not when the commit is issued. The commit usually comes right after that last operation. The exception is the second A/B slot of each group: its last reader is step 5, but its commit waits until the next scale copies have been issued. The code's comment calls that a measured placement (line 811).

The A/B and scale rings run on their own, with separate slots and phases. In one group the MMA warp waits 3 times on `ab_ready` and 4 times on `sf_ready`, interleaved in the order its eight steps need them (see the {doc}`article's section 4 <../pranjal-nvfp4>`).

### Waits that leave out `.acquire`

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
        // >> no .acquire: used by the MMA warp, and by the epilogue for acc_ready
        "WAIT_%=: mbarrier.try_wait.parity.shared.b64 p, [%0], %1, 10000000;\n\t"
        "@!p bra WAIT_%=;\n\t}\n"
        :: "r"(bar_smem), "r"(parity) : "memory");
}
```

The producers' waits use `.acquire` (line 149). The MMA warp's don't: what it does after a wait is to issue `tcgen05` operations, and the comment relies on their own ordering. The code says the `.acquire` form disturbed the timing of the issuing warp. The epilogue's wait on `acc_ready` uses the same form (line 1527). There too the next thing the warp does with the data is a `tcgen05` operation, the load from tensor memory.

### The tail

In the last group of a tile, both sides skip the same slots. The producers stop early:

[`gemm9.cuh`, lines 1383–1383](https://github.com/pranjalssh/fast.cu/blob/2dfe5e26aecfd9e5f27bf9d5837deea01acda24b/gb300/nvfp4/gemm9.cuh#L1383-L1383).

```cpp
if (g == full_groups && sub >= t_win) break;
```

and the MMA warp's tail code uses only the slots it needs. Neither waits on, arrives on or advances past a skipped slot, so the cursors on both sides stay in step without any message between them.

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

So the overlap gives the MMA warp most of an epilogue to run ahead: the next tile's MMAs start as soon as two bands are out, and the other six are read while they run. The block-scaled kernel's {doc}`overlapping case <../block-scaled/pipelines>` releases its accumulator early for the same reason, with the same limit: one tile ahead. There the shared part is 48 columns, because its scales for a K step of 256 take 48, and two pieces of 32 cover that as well.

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

That is the same race that gau-nernst's {doc}`v5 <../gau-nernst>` left open and v6 closed with a cluster barrier: neither CTA may free tensor memory while the other could still use it.

## Backpressure

The chain is shorter than in the block-scaled kernel, because the epilogue has no C ring to wait for:

1. a slow epilogue releases its buffer late
2. the MMA warp waits on `acc_free` at the start of the next tile
3. it stops consuming and freeing slots
4. the A/B and scale rings fill
5. the TMA warps wait on `free`

How far the loads get depends on where the MMA warp stops. It waits for `acc_free` only after it has copied the new tile's first scale slot and seen its first A/B slot full (lines 697–725). So if every slot of the last tile has been freed, the TMA warps can still load 6 A/B slots of the new tile, and 8 scale slots: the 7 in the ring and the one already copied. Both come to K = 1,536. Then they wait too. This is one possible sequence, and which part stalls first depends on how long each one takes.

Because only the first two bands decide the release, a slow store of the other six bands doesn't hold the MMA warp back. The cost of an uncoalesced epilogue shows up only if it takes longer than a whole tile's MMAs.
