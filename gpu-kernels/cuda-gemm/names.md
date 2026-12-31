# Variable name changes

The names on the left are from [CUDA-GEMM-Optimization](https://github.com/leimao/CUDA-GEMM-Optimization) at commit `747e49b`, copyright (c) 2023 Lei Mao, used under its [MIT licence](https://github.com/VerySmallBrain/llm-systems/blob/main/LICENSE-leimao).

| Lei Mao | Notes |
|---|---|
| `BLOCK_TILE_SIZE_Y` | `BM` |
| `BLOCK_TILE_SIZE_X` | `BN` |
| `BLOCK_TILE_SIZE_K` | `BK` |
| `THREAD_TILE_SIZE_Y` | `TM` |
| `THREAD_TILE_SIZE_X` | `TN` |
| `m` | `M` |
| `n` | `N` |
| `k` | `K` |
| `NUM_THREADS` | removed in the vectorized loader, kept in the plain loader |
| `num_thread_block_tiles` | `NK` |
| `thread_block_tile_idx` | `NK_iter` |
| `A_thread_block_tile` | `BMBK_shared` |
| `A_thread_block_tile_transposed` | `BKBM_shared` |
| `B_thread_block_tile` | `BKBN_shared` |
| `C_thread_results` | `TMTN_acc` |
| `A_vals` | `TM_reg_cache` |
| `B_vals` | `TN_reg_cache` |
| `NUM_VECTOR_UNITS` | `NE_PER_VEC` |
| `VECTORIZED_THREAD_TILE_SIZE_X` | `NV_PER_TN` |
| `k_i` | `BK_iter` |
| `thread_tile_row_idx` | `TM_iter` |
| `thread_tile_col_vector_idx` | `TN_vec_iter` |
| `thread_tile_col_idx` | `TN_iter` |
| `C_row_idx` | `MN_row_idx` |
| `C_col_idx` | `MN_col_idx` |
| `C_row_vector_vals` | `MN_vec_cache` |
| `C_thread_results_row_vector_vals` | `TMTN_vec_cache` |
| `thread_linear_idx` | `cuda_block_linear_thread_idx` |
| `A_thread_block_tile_row_idx`, in the kernel | removed |
| `A_thread_block_tile_col_idx`, in the kernel | removed |
| `B_thread_block_tile_row_idx`, in the kernel | removed |
| `B_thread_block_tile_col_idx`, in the kernel | removed |

| Lei Mao | Notes |
|---|---|
| `A_row_idx` | `MK_row_idx` |
| `A_col_idx` | `MK_col_idx` |
| `A_thread_block_tile_row_idx` | `BMBK_row_idx` |
| `A_thread_block_tile_col_idx` | `BMBK_col_vec_idx` |
| `A_thread_block_tile_col_idx`, in the plain loader | `BMBK_col_idx` |
| `A_row_vector_vals` | `MK_vector_cache` |

| Lei Mao | Notes |
|---|---|
| `B_row_idx` | `KN_row_idx` |
| `B_col_idx` | `KN_col_idx` |
| `B_thread_block_tile_row_idx` | `BKBN_row_idx` |
| `B_thread_block_tile_col_idx` | `BKBN_col_vec_idx` |
| `B_thread_block_tile_col_idx`, in the plain loader | `BKBN_col_idx` |
| `B_row_vector_vals` | `KN_vector_cache` |

| Lei Mao | Notes |
|---|---|
| `WARP_TILE_SIZE_X` | `WN` |
| `WARP_TILE_SIZE_Y` | `WM` |
| `NUM_WARPS_X` | `NW_PER_BN` |
| `NUM_WARPS_Y` | `NW_PER_BM` |
| `NUM_THREADS_PER_WARP_X` | `NT_PER_WN` |
| `NUM_THREADS_PER_WARP_Y` | `NT_PER_WM` |
| `NUM_THREAD_TILES_PER_WARP_X` | `NLN_PER_WN` |
| `NUM_THREAD_TILES_PER_WARP_Y` | `NLM_PER_WM` |

| Lei Mao | Notes |
|---|---|
| | added: `LM = NT_PER_WM * TM` |
| | added: `NLM_PER_WM = WM / LM` |
| | added: `LN = NT_PER_WN * TN;` |
| | added: `NLN_PER_WN = WN / LN;` |

| Lei Mao | Notes |
|---|---|
| `NUM_THREADS_X` | removed |
| `NUM_THREADS_Y` | removed |

| Lei Mao | Notes |
|---|---|
| `warp_linear_idx` | `cuda_block_linear_warp_idx` |
| `warp_row_idx` | `cuda_block_row_warp_idx` |
| `warp_col_idx` | `cuda_block_col_warp_idx` |
| `thread_linear_idx_in_warp` | `warp_linear_thread_idx` |
| `thread_linear_row_idx_in_warp` | `layer_row_thread_idx` |
| `thread_linear_col_idx_in_warp` | `layer_col_thread_idx` |
| `thread_tile_repeat_row_idx` | `NLM_iter` |
| `thread_tile_repeat_col_idx` | `NLN_iter` |

Add new variables under `cuda_block_linear_thread_idx`:

| Lei Mao | Notes |
|---|---|
| | added: `cuda_block_row_idx = cuda_block_linear_thread_idx / (BN / TN) * TM` |
| | added: `cuda_block_col_idx = cuda_block_linear_thread_idx % (BN / TN) * TN` |

Names for the number of block tiles down and across C. They are the two sides of the launcher's grid, because each CUDA thread block computes one block tile. (The non-coalesced naive kernel has the two sides swapped.)

| Lei Mao | Notes |
|---|---|
| `grid_dim.y` | `NB_PER_M`, which is `M / BM` rounded up |
| `grid_dim.x` | `NB_PER_N`, which is `N / BN` rounded up |
