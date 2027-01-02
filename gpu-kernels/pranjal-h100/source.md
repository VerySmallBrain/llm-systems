# Complete source

## Pranjal's `matmul_11.cuh`, with your names

This is Pranjal Shankhdhar's [`matmul_11.cuh`](https://github.com/pranjalssh/fast.cu/blob/2dfe5e26aecfd9e5f27bf9d5837deea01acda24b/h100/matmul/matmul_11.cuh) at commit `2dfe5e2`, complete, copyright (c) 2024 Pranjal Shankhdhar, used under its [MIT licence](https://github.com/VerySmallBrain/llm-systems/blob/main/LICENSE-fast-cu). Only the names of some variables are changed, most of them to the ones in {doc}`Variable name changes <../cuda-gemm/names>`. No line was added or moved, so line numbers are the same as in his file.

**The names that changed.** These mean the same thing in both kernels:

| Pranjal | Here | What it is |
|---|---|---|
| `block_k_iter` | `NK_iter` | which K tile |
| `num_blocks_k` | `NK` | how many K tiles |
| `d` | `TMTN_acc` | the running totals in a thread's registers |
| `sA` | `BMBK_shared` | the tiles of A in shared memory, `BM` rows with `BK` values each |
| `sB` | `BNBK_shared` | the tiles of B in shared memory, `BN` columns with `BK` values each |
| `lane` | `warp_linear_thread_idx` | a thread's place in its warp |

All of these new names are on the Variable name changes page, except `BNBK_shared`. In CUDA C++ the B tile is `BKBN_shared`, and the letters are swapped here because this one is stored the other way round. `M`, `N`, `K`, `BM`, `BN` and `BK` were already the same.

**The names that stay his.** This is the starting list. Each one comes close to one of yours, but isn't the same thing, so your name would be misleading here:

| Pranjal | Closest in CUDA C++ | The difference |
|---|---|---|
| `num_block_m`, `num_block_n` | `blockIdx.y`, `blockIdx.x` | they come from a list, and change while the block runs |
| `wg_idx` | `cuda_block_row_warp_idx` | it counts warpgroups, which are 4 warps each |
| `B_WG_M` | `WM` | the rows of a warpgroup, not of a warp |
| `tid` | `cuda_block_linear_thread_idx` | the thread's place in its warpgroup, not in the block |
| `k_it` | `BK_iter` | each step is 16 values of K, not 1 |
| `bk` | `BK_iter` | each step is 64 values of K, not 1. `BK` is 64, so it takes one step |
| `m_it` | `NLM_iter` | goes down the 64 rows of a warpgroup one `wgmma` at a time, not down a warp one layer at a time. One `wgmma` covers all 64 rows, so it takes one step and is always 0 |
| `warp` | `cuda_block_linear_warp_idx` | the warp's place in its warpgroup, 0 to 3, not in the block |
| `row` | `cuda_block_row_idx` | the row of a thread's output inside its warpgroup's 64 rows, not inside the block's 128 |
| `col` | `cuda_block_col_idx` | the same idea: the column of a thread's output inside the block. It is only the first of four: the thread also holds the columns 1, 8 and 9 further on |
| `w` | `NLN_iter` | each step moves 16 columns across the block, and it holds the column itself: 0, 16, 32, up to 240 |
| `WGMMA_M`, `WGMMA_N`, `WGMMA_K` | `WM`, `WN` | the size of one `wgmma`: 64 × 256, and 16 values of K |

**The names that were his, but now we changed.** These are new names, made the same way as yours:

| Pranjal | Here | What it is |
|---|---|---|
| `num_block_m`, `num_block_n` | `grid_row_cuda_block_idx`, `grid_col_cuda_block_idx` | which block tile of C this block is computing, counted down and across the grid. They do the job of `blockIdx.y` and `blockIdx.x` |
| `tid` | `warpgroup_linear_thread_idx` | a thread's place in its warpgroup, counted straight through from 0 to 127. It is one level up from `warp_linear_thread_idx` |
| `B_WG_M` | `WGM` | how many rows one warpgroup covers: `BM / 2 = 64`. It is one level up from `WM` |
| `k_it` | `BK_wgmma_iter` | goes through `BK` one `wgmma` at a time, so 16 values of K at a time. `BK_iter` goes through it 1 value at a time |
| `wgmma_sA`, `wgmma_sB` | `wgmma_BMBK_shared`, `wgmma_BNBK_shared` | where one `wgmma` starts in the tiles of A and B |

**The names with nothing to match.** These come with the tensor cores, TMA, the pipeline and the schedule, so CUDA C++ has nothing like them:

| Pranjal | What it is |
|---|---|
| `qidx`, `QSIZE` | which space in shared memory a K tile is in, and how many spaces there are: 3 |
| `full`, `empty` | the two barriers of each space |
| `p` | which lap of the spaces this is, 0 or 1 in turn |
| `num_consumers` | how many warpgroups multiply: 2 |
| `num_regs` | registers per thread: 24 for the loading warpgroup, 240 for the multiplying ones |
| `CLUSTER_M`, `CLUSTER_N`, `CLUSTERS` | how many blocks a cluster has down M, across N, and in total: 2, 1 and 2 |
| `rank` | first which cluster this is, then which block of the cluster |
| `rank_m`, `rank_n` | the block's place in its cluster, down M and across N |
| `col_mask` | which blocks of the cluster get a multicast tile of B, one bit each |
| `mask` | the same for a tile of A. It isn't used here, because `CLUSTER_N` is 1 |
| `tensorMapA`, `tensorMapB`, `tensorMapC` | describe A, B and C in global memory to TMA |
| `smem`, `s` | all of the block's shared memory, and the same memory with named parts |
| `sC` | the block's tile of C in shared memory, before TMA stores it |
| `block_sC` | where one warpgroup's half of `sC` starts |
| `yo` | the row where step `m_it` starts inside that half. Always 0 here |
| `dspace`, `space` | the lists of tiles for every cluster, in global memory, and this cluster's own list, in shared memory |
| `schedule` | reads the next tile from that list |

`i` is only a loop counter.

**How the change was checked.** Both files were compiled for the H100 (`sm_90a`) with NVIDIA's `nvcc` 13.5, and the machine code is identical, byte for byte. It hasn't been run on a GPU.

```{literalinclude} matmul_11.cuh
:language: cuda
:lineno-start: 1
```

## NVIDIA's `dense_gemm_persistent.py`

NVIDIA's [`dense_gemm_persistent.py`](https://github.com/NVIDIA/cutlass/blob/c01754ffdfe8dfb16b5e26b73ffea8028f687a55/examples/python/CuTeDSL/cute/hopper/kernel/dense_gemm/dense_gemm_persistent.py) for Hopper, complete and unchanged, at CUTLASS commit `c01754f`, with NVIDIA's copyright and BSD-3-Clause licence at the top.

This is NVIDIA's kernel in the CuTe DSL, not Pranjal's. {doc}`Beside NVIDIA's CuTe DSL <cute-dsl>` sets it next to Pranjal's `matmul_11.cuh`, stage by stage. The four pages in between take apart `matmul_11.cuh`, whose full source is above.

NVIDIA's Blackwell file on {doc}`gau-nernst's Complete source page <../gau-nernst/source>` has the same name. It is a different kernel: this one multiplies with `wgmma` and keeps its accumulators in registers, that one multiplies with `tcgen05` and keeps them in tensor memory.

```{literalinclude} dense_gemm_persistent.py
:language: python
```
