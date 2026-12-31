# Sizes and buffers

These four pages follow NVIDIA's [`dense_blockscaled_gemm_persistent.py`](https://github.com/NVIDIA/cutlass/blob/3476ddb7bd6ca4161a0169103ceaa20ce0eb891f/examples/python/CuTeDSL/blackwell/dense_blockscaled_gemm_persistent.py), a kernel that multiplies two matrices of 4-bit numbers on a Blackwell GPU: first its sizes, then its tensors, its scheduler and its pipelines.

Every buffer in this kernel has a fixed size, and those sizes decide how far each warp can run ahead. So they come first.

The numbers below are for the settings NVIDIA suggests at the top of the file:

| Setting | Value |
|---|---|
| A and B | 4-bit values, with one 8-bit scale factor for every 16 |
| C | FP16 |
| M × N × K | 8192 × 8192 × 1024 |
| MMA tile | 256 × 128, shared by a pair of CTAs |
| Cluster | 2 × 1, which is one pair |

## The tile

| | In the code | Size |
|---|---|---|
| Output tile for the pair | `bM × bN` | 256 × 128 |
| Each CTA's part of it | `cta_tile_shape_mnk` | 128 × 128 |
| One K step | `bK` | 256, done as four multiplies of 64 |
| K steps per output tile | `k_tile_cnt` | 1024 / 256 = 4 |
| One piece of output | `epi_tile` | 128 × 32, so 4 pieces per CTA |

### How often each value is loaded

Within one output tile, each value is loaded into shared memory once. Everything computed in that tile shares that copy, so the value is not reloaded. The next tile that needs it has to load it again.

So to find how many times one value is loaded from global memory, count the output tiles that need it.

**One CTA on its own** computes a 128 × 128 tile:

| | Needed by | Times loaded |
|---|---|---|
| One element of A | every tile in its row of C | N / 128 = 64 |
| One element of B | every tile in its column of C | M / 128 = 64 |

This is the same rule as in the simplest tiled CUDA kernel, where each block computes one tile from its own shared memory.

**A pair** covers 256 rows, and each CTA loads half of the B tile. So each element of B is loaded 8192 / 256 = 32 times. A stays at 64, because a pair is no wider along N than one CTA. That is what the pair is for: B is loaded half as often, while each CTA still holds only 128 rows of the output.

**The general rule** covers a cluster of `cM × cN` CTAs. They share their loads, so each count is divided by the cluster's size in the matching direction:

| | Times loaded |
|---|---|
| One element of A | N / (columns per CTA × `cN`) |
| One element of B | M / (rows per CTA × `cM`) |

A goes with N, and B goes with M. One pair is a 2 × 1 cluster, so `cM` = 2 and `cN` = 1, which gives the 64 and 32 above. A 4 × 2 cluster would load each element of A 32 times and each element of B 16 times.

Rows per CTA is 128 here, not `bM`. `bM` is 256 because it already counts both CTAs of the pair.

## Shared memory: input and output stages

One input stage holds everything a CTA needs for one K step:

| | Values | Bytes |
|---|---|---|
| A | 128 × 256, half a byte each | 16,384 |
| B | 64 × 256, half a byte each | 8,192 |
| SFA | 128 × 16 | 2,048 |
| SFB | 128 × 16 | 2,048 |
| **One input stage** | | **28,672** |

B is only 64 rows because the pair shares it: each CTA stores half. SFB is not halved the same way. Each CTA stores the scale factors for all 128 rows of the B tile.

One output stage holds one 128 × 32 piece in FP16, which is 8,192 bytes.

The code reserves two output stages first, then fits in as many input stages as it can. Any space left goes back to the output:

```py
num_ab_stage = (
    smem_capacity // occupancy - (mbar_helpers_bytes + c_bytes)
) // ab_bytes_per_stage
```

- A CTA has 232,448 bytes of shared memory (227 KB).
- Take off 1,024 for barriers and 16,384 for two output stages. That leaves 215,040.
- 215,040 / 28,672 = 7.5, so there are **7 input stages**.
- 14,336 bytes are left, enough for one more output stage. That makes **3 output stages**.

## Tensor memory: accumulators

A CTA has 512 columns of tensor memory. One 128 × 128 accumulator takes 128 columns, one for each column of its output tile.

| | Columns |
|---|---|
| Two accumulators | 256 |
| SFA | 16 |
| SFB | 16 |
| **Used** | **288 of 512** |

These are the columns the kernel uses. It allocates all 512, whatever the tile, so here the other 224 are left empty.

One K step has 2,048 bytes of SFA. `tcgen05.cp` writes the same scales into all four groups of 32 lanes, so a column holds only 32 × 4 = 128 different bytes. 2,048 / 128 = 16 columns. The code gets there another way: 128 rows / 32, times 4 multiplies. SFB is the same here, and twice that for a 256-wide tile.

The code keeps **2 accumulators**, as two separate pipeline stages, for every tile except a 256-wide one. It doesn't work this out from the space left, as it does for the input stages. The multiply can fill one while the epilogue empties the other.

A 256-wide tile breaks this. Two accumulators would take 512 columns on their own, and the scale factors need 48 more, which makes 560. The code then sets `num_acc_stage` to 1: one pipeline stage with two accumulator positions, which overlap by 48 columns. That is the `overlapping_accum` case, and it is why that case has to release its accumulator early.

## What changes with the tile

| MMA tile | One input stage, per CTA | Input stages | Accumulators | Output stages |
|---|---|---|---|---|
| 128 × 128, one CTA | 36,864 bytes | 5 | 2 | 5 |
| 256 × 128, a pair | 28,672 bytes | 7 | 2 | 3 |
| 256 × 192, a pair | 34,816 bytes | 6 | 2 | 2 |
| 256 × 256, a pair | 38,912 bytes | 5 | 1 stage, 2 overlapping positions | 4 |

## What the counts decide

- **7 input stages, 4 K steps per tile:** the loading warp can get nearly two output tiles ahead of the multiply.
- **2 accumulators:** the multiply can start the next tile before the epilogue has finished this one, but it can't get two tiles ahead.
- **3 output stages:** the epilogue can fill one stage while earlier ones are still being stored.

When one of these runs out, the warp that fills it has to wait. That is backpressure, and Pipelines follows it from the output back to the input.
