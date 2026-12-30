# Sizes and buffers

These four pages take apart NVIDIA's [`dense_gemm_persistent.py`](https://github.com/NVIDIA/cutlass/blob/3476ddb7bd6ca4161a0169103ceaa20ce0eb891f/examples/python/CuTeDSL/blackwell/dense_gemm_persistent.py) at CUTLASS commit `3476ddb`: first its sizes, then its tensors, its scheduler and its pipelines. It is a persistent kernel with a TMA warp, an MMA warp, four epilogue warps, pairs of CTAs and two accumulators. gau-nernst's last kernel, v6, has the same design, and is set beside it wherever the two differ. Only the pinned file is traced, never the article's description of v6.

Where gau-nernst's v6 is mentioned, the facts come from reading [`matmul_v6.cu`](https://github.com/gau-nernst/learn-cuda/blob/3b90ac9b3f624bdf1f6f78d02dcd533675d36573/02e_matmul_sm100/matmul_v6.cu), which has no licence, so it is described and not quoted.

Every buffer in the kernel has a fixed size, and those sizes decide how far one warp can get ahead of the next. So they come first.

## The settings

The numbers below are for the settings in the example command at the top of NVIDIA's file, with gau-nernst's v6 beside them. Run without arguments, the file uses much smaller ones: 256 × 256 × 512, 32-bit inputs, one CTA per tile and no TMA store.

| | NVIDIA's example | gau-nernst's v6 |
|---|---|---|
| A, B and C | FP16 | BF16 |
| M × N × K | 8192 × 8192 × 8192 | 4096 × 4096 × 4096 |
| MMA tile, over a pair of CTAs | 256 × 128 | 256 × 256 |
| Cluster | 2 × 1, one pair | 2 × 1, one pair |
| Storing C | TMA store, through shared memory | direct 16-byte stores from registers |

## The tile

C is cut into tiles of `bM × bN`, and a pair of CTAs computes one tile together. Each CTA holds half of the tile's rows. The third size, `bK`, is how much of K is loaded at a time. One K16 multiply covers 16 values along K, and the code puts four of them into one K step:

[`dense_gemm_persistent.py`, lines 330–342](https://github.com/NVIDIA/cutlass/blob/3476ddb7bd6ca4161a0169103ceaa20ce0eb891f/examples/python/CuTeDSL/blackwell/dense_gemm_persistent.py#L330-L342). Comments marked `>>` are added here.

```py
# Compute mma/cluster/tile shapes
mma_inst_shape_k = cute.size(tiled_mma.shape_mnk, mode=[2])
# >> four multiplies per K step
mma_inst_tile_k = 4
self.mma_tiler = (
    self.mma_tiler[0],
    self.mma_tiler[1],
    # >> bK = 16 × 4 = 64
    mma_inst_shape_k * mma_inst_tile_k,
)
self.cta_tile_shape_mnk = (
    # >> each CTA's part: half of bM
    self.mma_tiler[0] // cute.size(tiled_mma.thr_id.shape),
    self.mma_tiler[1],
    self.mma_tiler[2],
)
```

| | In the code | NVIDIA, 256 × 128 | gau-nernst v6, 256 × 256 |
|---|---|---|---|
| Output tile for the pair | `bM × bN` | 256 × 128 | 256 × 256 |
| Each CTA's part of the tile | `cta_tile_shape_mnk` | 128 × 128 | 128 × 256 |
| One K step | `bK` | 64 | 64 |
| K steps per tile | `k_tile_cnt` | 8192 / 64 = 128 | 4096 / 64 = 64 |
| Threads per CTA | `threads_per_cta` | 6 warps × 32 = 192 | 192 |
| One piece of output | `epi_tile` | 128 × 32, so 4 pieces per CTA | not staged in shared memory |

### How often each value is loaded

Within one output tile, a value of A or B is loaded into shared memory once, and the whole tile uses that copy. The next tile that needs it has to load it again. So the number of times a value is loaded from global memory is the number of output tiles that need it.

An element of A is needed by every tile in its row of C, so its count depends on N. An element of B is needed by every tile in its column of C, so its count depends on M. The CTAs of a cluster share their loads, so each count is divided by the size of the cluster, `cM × cN`, in that direction:

| | Times loaded | NVIDIA, 256 × 128 | gau-nernst v6, 256 × 256 |
|---|---|---|---|
| One element of A | N / (columns per CTA × `cN`) | 8192 / 128 = 64 | 4096 / 256 = 16 |
| One element of B | M / (rows per CTA × `cM`) | 8192 / (128 × 2) = 32 | 4096 / (128 × 2) = 16 |

These count loads by TMA, for sizes that divide evenly into tiles. A load may be served by L2, so they aren't a measure of DRAM traffic.

A pair is a 2 × 1 cluster, so `cM` = 2 and `cN` = 1. A single CTA with a 128 × 128 tile would load each element of B 64 times, the same as A. The pair halves that for B, because the two CTAs cover 256 rows of C with one copy of the B tile, half in each. A is no better off, because a pair is no wider along N than one CTA.

Sharing means two different things here. Inside a pair, B is **split**: each CTA loads only its own half, and the multiply reads both. Between the pairs of a larger cluster, a tile is **multicast**: it is loaded once and written into the shared memory of every pair that needs it. Both halve the loads, but splitting also halves the space B takes in each CTA, and multicast doesn't. {doc}`Pranjal's H100 kernel <../pranjal-h100/sizes>` shares B across its pair the second way, so each of its CTAs still holds a whole B tile.

## Shared memory: input and output stages

One input stage holds what a CTA needs for one K step: its 128 rows of A, and half of the B tile, because the pair shares B.

| | NVIDIA, 256 × 128 | gau-nernst v6, 256 × 256 |
|---|---|---|
| A: 128 × 64, 2 bytes each | 16,384 | 16,384 |
| B: half the tile's columns × 64, 2 bytes each | 64 rows: 8,192 | 128 rows: 16,384 |
| **One input stage** | **24,576** | **32,768** |

One output stage holds one 128 × 32 piece of C in FP16, 8,192 bytes, on its way from registers to global memory.

The code first sets aside two output stages, then fits in as many input stages as it can, and gives what is left back to the output:

[`dense_gemm_persistent.py`, lines 147–186](https://github.com/NVIDIA/cutlass/blob/3476ddb7bd6ca4161a0169103ceaa20ce0eb891f/examples/python/CuTeDSL/blackwell/dense_gemm_persistent.py#L147-L186). Comments marked `>>` are added here.

```py
# Default ACC stages
# >> always two accumulators
num_acc_stage = 2

# Default C stages
# >> two output stages, but only with the TMA store
num_c_stage = 2 if use_tma_store else 0

# Calculate smem layout and size for one stage of A, B, and C with 1-stage
a_smem_layout_stage_one = utils.sm100.make_smem_layout_a(
    tiled_mma, mma_tiler_mnk, a_dtype, 1
)
b_smem_layout_staged_one = utils.sm100.make_smem_layout_b(
    tiled_mma, mma_tiler_mnk, b_dtype, 1
)

ab_bytes_per_stage = cute.size_in_bytes(
    a_dtype, a_smem_layout_stage_one
) + cute.size_in_bytes(b_dtype, b_smem_layout_staged_one)
mbar_helpers_bytes = 1024

c_bytes_per_stage = cute.size_in_bytes(c_dtype, c_smem_layout)
c_bytes = c_bytes_per_stage * num_c_stage

# Calculate A/B stages:
# Start with total smem per CTA (capacity / occupancy)
# Subtract reserved bytes and initial C stages bytes
# Divide remaining by bytes needed per A/B stage
# >> fit as many input stages as possible
num_ab_stage = (
    smem_capacity // occupancy - (mbar_helpers_bytes + c_bytes)
) // ab_bytes_per_stage

# Refine epilogue stages:
# Calculate remaining smem after allocating for A/B stages and reserved bytes
# Add remaining unused smem to epilogue
# >> give what is left to the output
if use_tma_store:
    num_c_stage += (
        smem_capacity
        - occupancy * ab_bytes_per_stage * num_ab_stage
        - occupancy * (mbar_helpers_bytes + c_bytes)
    ) // (occupancy * c_bytes_per_stage)
return num_acc_stage, num_ab_stage, num_c_stage
```

For NVIDIA's example:

- A CTA has 232,448 bytes of shared memory, 227 KB.
- 1,024 for barriers and 16,384 for two output stages come off, which leaves 215,040.
- 215,040 / 24,576 = 8.75, so there are **8 input stages**.
- 18,432 bytes are left, which is two more output stages: **4 output stages**.

gau-nernst's v6 stores C straight from registers, so it keeps no output stages. NVIDIA's code has the same option, and with the TMA store turned off `num_c_stage` is 0. For v6's 256 × 256 tile that gives (232,448 − 1,024) / 32,768 = 7.06, so **7 input stages**, which is exactly what `matmul_v6.cu` uses. Its shared memory is $7 \times 32{,}768 = 229{,}376$ bytes, with its barriers declared separately.

**What the 1,024 bytes are for.** They are set aside for barriers, and the kernel uses 172 of them:

[`dense_gemm_persistent.py`, lines 590–597](https://github.com/NVIDIA/cutlass/blob/3476ddb7bd6ca4161a0169103ceaa20ce0eb891f/examples/python/CuTeDSL/blackwell/dense_gemm_persistent.py#L590-L597). Comments marked `>>` are added here.

```py
@cute.struct
class SharedStorage:
    # >> 8 full and 8 empty, 8 bytes each: 128
    ab_full_mbar_ptr: cute.struct.MemRange[cutlass.Int64, self.num_ab_stage * 2]
    # >> 2 full and 2 empty: 32
    acc_full_mbar_ptr: cute.struct.MemRange[
        cutlass.Int64, self.num_acc_stage * 2
    ]
    # >> one for the end, when the pair frees tensor memory: 8
    tmem_dealloc_mbar_ptr: cutlass.Int64
    # >> where the address of the allocated columns is left: 4
    tmem_holding_buf: cutlass.Int32
```

## Tensor memory: accumulators

A CTA has tensor memory of 128 lanes by 512 columns, with 32 bits in each cell. An FP32 accumulator takes one lane for each of the CTA's 128 rows, and one column for each column of its tile.

| | Columns |
|---|---|
| NVIDIA, 256 × 128: two 128-column accumulators | 256 of 512 |
| gau-nernst v6, 256 × 256: two 256-column accumulators | 512 of 512 |

The code always keeps **2 accumulators**. It doesn't work this out from the space left, as it does for the input stages. The widest tile it allows is 256, and two of those fill the 512 columns exactly, so there is always room. The multiply can fill one while the epilogue empties the other. gau-nernst's v6 allocates all 512 columns for the same two accumulators.

## What changes with the tile

These come from running the file's own set-up code on each tile, in FP16. There are 2 accumulators every time:

| MMA tile | One input stage | Input stages | Tensor memory columns | Output stages |
|---|---|---|---|---|
| 128 × 128, one CTA | 32,768 | 6 | 256 | 4 |
| 256 × 128, a pair | 24,576 | 8 | 256 | 4 |
| 256 × 192, a pair | 28,672 | 7 | 384 used, 512 allocated | 3 |
| 256 × 256, a pair | 32,768 | 6 | 512 | 4 |
| 256 × 256, a pair, direct stores | 32,768 | 7 | 512 | 0 |

The first two rows show what the pair is for. Both leave each CTA with a 128 × 128 part of C, but in a pair it stores only half of B, so 8 stages fit in place of 6.

## What the counts decide

- **8 input stages, 128 K steps per tile:** the TMA warp can run 8 K steps ahead of the MMA warp. That is a small part of one tile, so the buffers are there mainly to hide the time a load takes, and running ahead into the next tile matters much less.
- **2 accumulators:** the MMA warp can start the next tile while the epilogue reads this one, but it can't get two tiles ahead.
- **4 output stages, or none with direct stores:** with the TMA store, the epilogue can fill one stage while earlier ones are stored. Without it, each epilogue thread writes to global memory itself, as v6 does.

When one of these runs out, the warp that fills it has to wait. That is backpressure, and {doc}`Pipelines <pipelines>` follows it from the output back to the input.

## What the block-scaled kernel adds

The next section takes apart NVIDIA's {doc}`block-scaled kernel <../block-scaled/sizes>`. It is this kernel with 4-bit inputs and scale factors, and its sizes change like this:

| | This kernel | The block-scaled kernel |
|---|---|---|
| A and B | FP16 | 4-bit values, with one 8-bit scale factor for every 16 |
| One K step | 4 multiplies of 16 = 64 | 4 multiplies of 64 = 256 |
| K steps per tile, in NVIDIA's example | 128 | 4 |
| One input stage, 256 × 128 | A and B: 24,576 bytes | A, B and their scale factors: 28,672 bytes |
| Input stages | 8, a small part of one tile | 7, almost two tiles |
| Tensor memory | accumulators only. The kernel allocates the 256 columns they need | accumulators and scale factors, 288 columns. The kernel allocates all 512 whatever it uses |
| A 256-wide tile | two separate accumulators, 512 columns | one stage with two overlapping positions, because two accumulators need 512 columns and the scale factors 48 more |
