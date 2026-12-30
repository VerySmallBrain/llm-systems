# Sizes and buffers

These pages compare gau-nernst's last kernel, v6, with NVIDIA's [`dense_gemm_persistent.py`](https://github.com/NVIDIA/cutlass/blob/3476ddb7bd6ca4161a0169103ceaa20ce0eb891f/examples/python/CuTeDSL/blackwell/dense_gemm_persistent.py) at CUTLASS commit `3476ddb`. NVIDIA's kernel has the same design: a persistent kernel with a TMA warp, an MMA warp, four epilogue warps, pairs of CTAs and two accumulators. It is the plain version of the {doc}`block-scaled kernel <../block-scaled/sizes>` that already has its own pages, so these pages describe only what differs from it. Only the pinned file is traced, never the article's description of v6.

Where gau-nernst's v6 is mentioned, the facts come from reading [`matmul_v6.cu`](https://github.com/gau-nernst/learn-cuda/blob/3b90ac9b3f624bdf1f6f78d02dcd533675d36573/02e_matmul_sm100/matmul_v6.cu), which has no licence, so it is described and not quoted.

## The settings

The numbers below are for the settings in NVIDIA's own example command, with gau-nernst's v6 beside them:

| | NVIDIA's example | gau-nernst's v6 |
|---|---|---|
| A, B and C | FP16 | BF16 |
| M × N × K | 8192 × 8192 × 8192 | 4096 × 4096 × 4096 |
| MMA tile, over a pair of CTAs | 256 × 128 | 256 × 256 |
| Cluster | 2 × 1, one pair | 2 × 1, one pair |
| Storing C | TMA store, through shared memory | direct 16-byte stores from registers |

## The tile

The tile is set up the same way as in the block-scaled kernel. Only K changes, because a K16 multiply covers 16 values of 2 bytes, not 64 values of half a byte:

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

| | NVIDIA, 256 × 128 | gau-nernst v6, 256 × 256 |
|---|---|---|
| Each CTA's part of the tile | 128 × 128 | 128 × 256 |
| One K step, `bK` | 64 | 64 |
| K steps per tile | 8192 / 64 = 128 | 4096 / 64 = 64 |

In the block-scaled example a tile took 4 K steps, so the 7 stages held almost two tiles. Here a tile takes 128 K steps, so the stages hold a small part of one tile. Running ahead across tiles matters much less, and the buffers are there to hide the time a load takes.

**How often each value is loaded** follows the same rule as on the {doc}`block-scaled page <../block-scaled/sizes>`. With a 256 × 128 tile over a pair, each element of A is loaded N / 128 = 64 times and each element of B M / 256 = 32 times. gau-nernst's v6 tile is 256 wide, so each element of A is loaded 4096 / 256 = 16 times and each element of B 4096 / 256 = 16 times.

## Shared memory: input and output stages

There are no scale factors, so an input stage holds only A and B:

| | NVIDIA, 256 × 128 | gau-nernst v6, 256 × 256 |
|---|---|---|
| A: 128 × 64, 2 bytes each | 16,384 | 16,384 |
| B: half the tile's columns × 64, 2 bytes each | 64 rows: 8,192 | 128 rows: 16,384 |
| **One input stage** | **24,576** | **32,768** |

The formula is the same as in the block-scaled kernel, with no scale factors:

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

For NVIDIA's example, with an output piece of 128 × 32 in FP16, 8,192 bytes, as in the block-scaled example:

- 232,448 bytes, less 1,024 for barriers and 16,384 for two output stages, leaves 215,040.
- 215,040 / 24,576 = 8.75, so there are **8 input stages**.
- 18,432 bytes are left, which is two more output stages: **4 output stages**.

gau-nernst's v6 stores C straight from registers, so it keeps no output stages. NVIDIA's code has the same option, and with the TMA store turned off `num_c_stage` is 0. For v6's 256 × 256 tile that gives (232,448 − 1,024) / 32,768 = 7.06, so **7 input stages**, which is exactly what `matmul_v6.cu` uses. Its shared memory is $7 \times 32{,}768 = 229{,}376$ bytes, with its barriers declared separately.

## Tensor memory: accumulators

Without scale factors, tensor memory holds only the accumulators. Each takes one column for each column of its CTA's tile.

| | Columns |
|---|---|
| NVIDIA, 256 × 128: two 128-column accumulators | 256 of 512 |
| gau-nernst v6, 256 × 256: two 256-column accumulators | 512 of 512 |

This is the main difference from the block-scaled kernel. There, a 256-wide tile needs 512 columns for two accumulators plus 48 for the scale factors, so it falls back to one stage with two overlapping positions. Here 512 columns fit exactly, so `num_acc_stage` is always 2 and there is no overlapping case. gau-nernst's v6 allocates all 512 columns for the same two accumulators.

## What the counts decide

- **8 input stages, 128 K steps per tile:** the TMA warp can run 8 K steps ahead of the MMA warp, a small part of one tile.
- **2 accumulators:** as in the block-scaled kernel, the MMA warp can start the next tile while the epilogue reads this one, but it can't get two tiles ahead.
- **4 output stages, or none with direct stores:** with the TMA store, the epilogue can fill one stage while earlier ones are stored. Without it, each epilogue thread writes to global memory itself, as v6 does.
