# Tensor trace

The code from Pranjal's `matmul_11.cuh` on this page uses your variable names: {doc}`all the changes <source>`.

How each operand gets from global memory to the Tensor Cores and back, in `matmul_11.cuh`. The kernel is plain CUDA, so its "tensors" are pointers, tensor maps and index formulas. Each one is written below as a shape and a stride in elements, in the order the code builds them. Equivalences and how each shape is made go in the left column.

Running numbers: $B_M = 128$, $B_N = 256$, $B_K = 64$, `QSIZE = 3`, two consumers, clusters of 2 along M.

## Main loop I: GMEM to SMEM (A)

### *A → d_tma_map_A* → TMA box → BMBK_shared stage

The host describes A to TMA as a 3D tensor even though it is a matrix, because a TMA box can only be 64 BF16 (128 bytes) wide when it is swizzled:

[`matmul_11.cuh`, lines 32–50](https://github.com/pranjalssh/fast.cu/blob/2dfe5e26aecfd9e5f27bf9d5837deea01acda24b/h100/matmul/matmul_11.cuh#L32-L50). Comments marked `>>` are added here.

```cpp
template <int BlockMajorSize, int BlockMinorSize, bool swizzle=true>
__host__ static inline CUtensorMap create_tensor_map(bf16* gmem_ptr, int global_height, int global_width) {
    CUtensorMap tma_map;
    void* gmem_address = (void*)gmem_ptr;
    static_assert(BlockMinorSize >= 64);
    assert(global_width % 64 == 0);
    // >> (64, rows, width / 64): dimension 0 is 64 elements of K
    uint64_t gmem_prob_shape[5] = {64, (uint64_t)global_height, (uint64_t)global_width/64, 1, 1};
    // >> strides of dimensions 1 and 2, in bytes
    uint64_t gmem_prob_stride[5] = {sizeof(bf16) * global_width, 64*sizeof(bf16), 0, 0, 0};
    // >> the box: 64 along K, BlockMajorSize rows, BlockMinorSize / 64 slabs of 64
    uint32_t smem_box_shape[5] = {64, uint32_t(BlockMajorSize), uint32_t(BlockMinorSize/64), 1, 1};
    uint32_t smem_box_stride[5] = {1, 1, 1, 1, 1};

    CUresult result = cuTensorMapEncodeTiled(
        &tma_map, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 3, gmem_address, gmem_prob_shape,
        gmem_prob_stride, smem_box_shape, smem_box_stride, CU_TENSOR_MAP_INTERLEAVE_NONE,
        swizzle ? CU_TENSOR_MAP_SWIZZLE_128B : CU_TENSOR_MAP_SWIZZLE_NONE, CU_TENSOR_MAP_L2_PROMOTION_NONE, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);

    assert(result == CUDA_SUCCESS);
    return tma_map;
}
```

[`matmul_11.cuh`, lines 612–614](https://github.com/pranjalssh/fast.cu/blob/2dfe5e26aecfd9e5f27bf9d5837deea01acda24b/h100/matmul/matmul_11.cuh#L612-L614).

```cpp
d_tma_map_A = create_tensor_map<BM, BK>(A, M, K);
d_tma_map_B = create_tensor_map<BN, BK>(B, N, K);
d_tma_map_C = create_tensor_map<BN, BM, false>(C, N, M);
```

| Name := shape : stride | Description |
|---|---|
| `A`<br>`:= (M, K) : (K, 1)` | GMEM, row-major, BF16. |
| `d_tma_map_A`<br>`:= (64, M, K/64) : (1, K, 64)`<br>made by `create_tensor_map<BM, BK>(A, M, K)` | The same memory seen as slabs of 64 along K. Element $(k_0, m, k_1)$ is $A[m][64k_1 + k_0]$. |
| TMA box<br>`:= (64, 128, 1)` | What one copy moves: 64 values of K for 128 rows. 16,384 bytes. |
| coordinate<br>`{0, grid_row_cuda_block_idx·BM, NK_iter·BK/64}` | Where the box starts. Built inside `load_async`. |

[`matmul_11.cuh`, lines 213–232](https://github.com/pranjalssh/fast.cu/blob/2dfe5e26aecfd9e5f27bf9d5837deea01acda24b/h100/matmul/matmul_11.cuh#L213-L232). Comments marked `>>` are added here.

```cpp
__device__ static inline void load_async(bf16 *dst, void const* src_tma_map, uint64_t* bar, int global_col_idx, int global_row_idx) {
    uint64_t tma_ptr  = reinterpret_cast<uint64_t>(src_tma_map);
    uint32_t mbar_ptr = static_cast<uint32_t>(__cvta_generic_to_shared(bar));
    uint32_t dst_ptr  = static_cast<uint32_t>(__cvta_generic_to_shared(dst));

    // We use 3d tiling to load from GMEM to SMEM. 2d tiling only works for tiles <= 64 columns.
    // For larger tiles, we need 3d tiling:
    // First dimension: 64 (columns)
    // Second dimension: Row
    // Third dimension: Column / 64
    // I spent a lot of time figuring this out. Hope this gets documented at some point.
    asm volatile (
        "cp.async.bulk.tensor.3d.shared::cluster.global.tile.mbarrier::complete_tx::bytes"
        " [%0], [%1, {%3, %4, %5}], [%2];"
        :
        : "r"(dst_ptr), "l"(tma_ptr), "r"(mbar_ptr),
        // >> {k0 = 0, row, col / 64}
        "n"(0), "r"(global_row_idx), "r"(global_col_idx/64)
        : "memory"
    );
}
```

### TMA box → *BMBK_shared[qidx]*

| Name := shape : stride | Description |
|---|---|
| `s.A`<br>`:= (64, 128, QSIZE) : (1, 64, 8192)` | SMEM ring of A, logically. Element $(k, m, q)$ is the box's $(k, m)$ in stage $q$. 3 × 16,384 bytes. |
| `&BMBK_shared[qidx*BK*BM]` | Stage `qidx`. **Destination of the copy.** |
| physical position of $(k, m)$ in a stage | byte $128m + 16\,((\lfloor k/8 \rfloor) \oplus (m \bmod 8)) + 2(k \bmod 8)$: the 128-byte swizzle swaps 16-byte chunks within each row, by the row's position in its group of 8 (counting from a 1,024-byte boundary). |

Each row of the box is 128 bytes, the width of the swizzle, so one swizzle row holds one row of A for the whole K step.

## Main loop I: GMEM to SMEM (B)

### *B → d_tma_map_B* → TMA box → BNBK_shared stage

B is column-major $K \times N$, so in memory it is $N$ rows of $K$: the same shape of problem as A, with $N$ in place of $M$.

| Name := shape : stride | Description |
|---|---|
| `B`<br>`:= (N, K) : (K, 1)` | GMEM, column-major $K \times N$, BF16. |
| `d_tma_map_B`<br>`:= (64, N, K/64) : (1, K, 64)`<br>made by `create_tensor_map<BN, BK>(B, N, K)` | Slabs of 64 along K. |
| TMA box<br>`:= (64, 256, 1)` | 64 values of K for 256 columns. 32,768 bytes. |
| `s.B`<br>`:= (64, 256, QSIZE) : (1, 64, 16384)` | SMEM ring of B, swizzled like A. |
| `&BNBK_shared[qidx*BK*BN]` | Stage `qidx`. **Destination of the copy**, in both CTAs of the pair: rank 0 issues it with the multicast mask `0b11`. |

[`matmul_11.cuh`, lines 413–419](https://github.com/pranjalssh/fast.cu/blob/2dfe5e26aecfd9e5f27bf9d5837deea01acda24b/h100/matmul/matmul_11.cuh#L413-L419).

```cpp
if constexpr (CLUSTER_M > 1) {
    if (rank_m == 0) {
        load_async_multicast(&BNBK_shared[qidx*BK*BN], &tensorMapB, &full[qidx], NK_iter*BK, grid_col_cuda_block_idx*BN, col_mask << rank_n);
    }
} else {
    load_async(&BNBK_shared[qidx*BK*BN], &tensorMapB, &full[qidx], NK_iter*BK, grid_col_cuda_block_idx*BN);
}
```

## Main loop II: SMEM to the Tensor Cores

### BMBK_shared stage → *consumer slice* → *K slice* → descriptor

| Name := shape : stride | Description |
|---|---|
| `wgmma_BMBK_shared`<br>`= BMBK_shared + qidx·BK·BM + 64·wg_idx·64`<br>`:= (64, 64) : (1, 64)` | This consumer's 64 rows of the stage. Consumer 0 takes rows 0–63, consumer 1 rows 64–127, which is 8,192 bytes further. |
| `&wgmma_BMBK_shared[BK_wgmma_iter*WGMMA_K]`<br>`:= (16, 64)` | The K slice for `wgmma` number `BK_wgmma_iter`: 16 values of K, 32 bytes along each swizzled row. `BK_wgmma_iter` = 0 to 3. |
| `wgmma_BNBK_shared`<br>`= BNBK_shared + qidx·BK·BN`<br>`:= (64, 256) : (1, 64)` | The whole B stage. Both consumers read the same B. |
| `&wgmma_BNBK_shared[BK_wgmma_iter*WGMMA_K]`<br>`:= (16, 256)` | B's K slice. |
| `desc_a`, `desc_b`<br>`= make_smem_desc(ptr)` | 64-bit matrix descriptors: address / 16 in bits 0–13, leading byte offset 16 / 16 = 1 in bits 16–29, stride byte offset 1,024 / 16 = 64 in bits 32–45, and bit 62 for the 128-byte swizzle. |

[`matmul_11.cuh`, lines 10–18](https://github.com/pranjalssh/fast.cu/blob/2dfe5e26aecfd9e5f27bf9d5837deea01acda24b/h100/matmul/matmul_11.cuh#L10-L18). Comments marked `>>` are added here.

```cpp
__device__ uint64_t make_smem_desc(bf16* ptr) {
    // Convert shared memory pointer to integer
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
    // >> bits 0–13: the start address, in units of 16 bytes
    uint64_t desc = matrix_descriptor_encode(addr);
    // >> bits 16–29: leading byte offset
    desc |= matrix_descriptor_encode((uint64_t)16) << 16;
    // >> bits 32–45: 1,024 bytes from one group of 8 rows to the next
    desc |= matrix_descriptor_encode((uint64_t)1024) << 32;
    // >> bit 62: 128-byte swizzle
    desc |= 1llu << 62; // 128B swizzle
    return desc;
}
```

[`matmul_11.cuh`, lines 469–490](https://github.com/pranjalssh/fast.cu/blob/2dfe5e26aecfd9e5f27bf9d5837deea01acda24b/h100/matmul/matmul_11.cuh#L469-L490). Comments marked `>>` are added here.

```cpp
for (int NK_iter = 1; NK_iter < NK; ++NK_iter, ++qidx) {
    if (qidx == QSIZE) {qidx = 0; p ^= 1; };
    wait(&full[qidx], p);
    warpgroup_arrive();
    #pragma unroll
    for (int m_it = 0; m_it < WGM/WGMMA_M; ++m_it) {
        // >> this consumer's 64 rows of stage qidx
        bf16 *wgmma_BMBK_shared = BMBK_shared + qidx*BK*BM + 64*(m_it + wg_idx*WGM/WGMMA_M)*WGMMA_M;
        bf16 *wgmma_BNBK_shared = BNBK_shared + qidx*BK*BN;
        #pragma unroll
        // >> one pass: BK = 64 is one swizzle column
        for (int bk = 0; bk < BK; bk += 64) {
            #pragma unroll
            for (int BK_wgmma_iter = 0; BK_wgmma_iter < 64/WGMMA_K; ++BK_wgmma_iter) {
                // >> four m64n256k16, 16 apart along K
                wgmma<WGMMA_N, 1, 1, 1, 0, 0>(TMTN_acc[m_it], &wgmma_BMBK_shared[BK_wgmma_iter*WGMMA_K], &wgmma_BNBK_shared[BK_wgmma_iter*WGMMA_K]);
            }
            wgmma_BMBK_shared += 64*BM;
            wgmma_BNBK_shared += 64*BN;
        }
    }
    warpgroup_commit_batch();
    warpgroup_wait();
    if (warpgroup_linear_thread_idx < CLUSTERS) arrive_cluster(&empty[qidx], warpgroup_linear_thread_idx);
}
```

:::{admonition} Going further
:class: my-more

The stride byte offset of 1,024 is the distance between groups of 8 rows: $8 \times 128$ bytes. For a K-major operand with the 128-byte swizzle, the leading byte offset isn't used by the hardware, so its value 16 here has no effect. The loop over `bk` would move by `64·BM` and `64·BN` elements to the next 64-wide column of a stage if $B_K$ were larger than 64. With $B_K = 64$ it runs once.
:::

## Main loop II: Tensor Cores to registers

### *wgmma.m64n256k16* → TMTN_acc[0][w16][r]

| Name := shape | Description |
|---|---|
| D of one consumer<br>`:= (64, 256)` FP32 | The consumer's 64 rows by the tile's 256 columns. |
| `TMTN_acc[WGM/64][BN/16][8]`<br>`= TMTN_acc[1][16][8]` | The 128 values one thread holds. |
| row of `TMTN_acc[0][w16][r]` | $16 \cdot \text{warp} + \lfloor \text{warp\_linear\_thread\_idx}/4 \rfloor + 8\,[r \in \{2, 3, 6, 7\}]$ |
| column of `TMTN_acc[0][w16][r]` | $16 \cdot w16 + 2\,(\text{warp\_linear\_thread\_idx} \bmod 4) + (r \bmod 2) + 8\,[r \ge 4]$ |

![Where each thread of a warp keeps its values of one 16 × 16 block of D](d-fragment.svg)

The first `wgmma` of each tile has `ScaleD = 0`, so it overwrites D instead of adding to it. That is why `TMTN_acc` is never cleared:

[`matmul_11.cuh`, line 446](https://github.com/pranjalssh/fast.cu/blob/2dfe5e26aecfd9e5f27bf9d5837deea01acda24b/h100/matmul/matmul_11.cuh#L446).

```cpp
wgmma<WGMMA_N, 0, 1, 1, 0, 0>(TMTN_acc[m_it], &wgmma_BMBK_shared[0], &wgmma_BNBK_shared[0]);
```

## Epilogue: registers to GMEM (C)

### TMTN_acc[0][w16][r] → *sC* → TMA store box → C

| Name := shape : stride | Description |
|---|---|
| `s.C`<br>`:= (64, 256, 2) : (1, 64, 16384)` | SMEM staging tile of C, one $64 \times 256$ half per consumer, each column-major. 65,536 bytes, not swizzled. |
| `block_sC`<br>`= sC + wg_idx·64·256` | This consumer's half. |
| `ST(i, j, v)`<br>`block_sC[j·64 + i] = v` | Writes value $v$ at row $i$, column $j$ of the half. Rows and columns from the table above. |
| `d_tma_map_C`<br>`:= (64, N, M/64) : (1, M, 64)`<br>made by `create_tensor_map<BN, BM, false>(C, N, M)` | C column-major: element $(m_0, n, m_1)$ is $C[64m_1 + m_0][n]$. No swizzle, to match `sC`. |
| TMA store box<br>`:= (64, 256, 2)` | 128 rows by 256 columns: the whole CTA tile in one copy, both halves of `sC`. |
| coordinate<br>`{0, grid_col_cuda_block_idx·BN, grid_row_cuda_block_idx·BM/64}` | Where the tile goes. **Destination of the store.** |

[`matmul_11.cuh`, lines 494–530](https://github.com/pranjalssh/fast.cu/blob/2dfe5e26aecfd9e5f27bf9d5837deea01acda24b/h100/matmul/matmul_11.cuh#L494-L530). Comments marked `>>` are added here.

```cpp
int warp_linear_thread_idx = warpgroup_linear_thread_idx % 32, warp = warpgroup_linear_thread_idx / 32;
int row = warp*16 + warp_linear_thread_idx / 4;

// >> consumer wg_idx's half of sC
bf16* block_sC = sC + wg_idx*WGM*BN;
#pragma unroll
for (int m_it = 0; m_it < WGM/WGMMA_M; ++m_it) {
    int yo = m_it*WGMMA_M;
    #pragma unroll
    for (int w = 0; w < WGMMA_N; w+=16) {
        int col = w + 2*(warpgroup_linear_thread_idx % 4);
        // >> column-major inside the half: 64 rows per column
        #define ST(i, j, v) block_sC[(j)*WGM + (i) + yo] = v

        ST(row, col, TMTN_acc[m_it][w/16][0]);
        ST(row+8, col, TMTN_acc[m_it][w/16][2]);


        ST(row, col+1, TMTN_acc[m_it][w/16][1]);
        ST(row+8, col+1, TMTN_acc[m_it][w/16][3]);


        ST(row, col+8, TMTN_acc[m_it][w/16][4]);
        ST(row+8, col+8, TMTN_acc[m_it][w/16][6]);


        ST(row, col+9, TMTN_acc[m_it][w/16][5]);
        ST(row+8, col+9, TMTN_acc[m_it][w/16][7]);

        #undef ST
    }
}
// Wait for all 256 consumer threads to reach here
// >> both consumers have written their half
asm volatile("bar.sync 1, 256;\n");

if (threadIdx.x == 128) {
    // >> one store for the whole 128 × 256 tile
    store_async(&tensorMapC, (bf16*)&sC[0], grid_row_cuda_block_idx*BM, grid_col_cuda_block_idx*BN);
    asm volatile("cp.async.bulk.commit_group;");
}
```

[`matmul_11.cuh`, lines 234–246](https://github.com/pranjalssh/fast.cu/blob/2dfe5e26aecfd9e5f27bf9d5837deea01acda24b/h100/matmul/matmul_11.cuh#L234-L246). Comments marked `>>` are added here.

```cpp
__device__ static inline void store_async(void const* dst_tma_map, bf16 *src, int global_col_idx, int global_row_idx) {
    uint64_t tma_ptr  = reinterpret_cast<uint64_t>(dst_tma_map);
    uint32_t src_ptr  = static_cast<uint32_t>(__cvta_generic_to_shared(src));

    asm volatile (
        "cp.async.bulk.tensor.3d.global.shared::cta.tile.bulk_group"
        " [%0, {%2, %3, %4}], [%1];"
        :
        : "l"(tma_ptr), "r"(src_ptr),
        // >> {m0 = 0, column n, m / 64}
        "n"(0), "r"(global_row_idx), "r"(global_col_idx / 64)
        : "memory"
    );
}
```

## The whole chain at a glance

| From | To | Moved by | Shape per move |
|---|---|---|---|
| A in GMEM | `BMBK_shared[qidx]` | TMA, by the producer of each CTA | 64 × 128 |
| B in GMEM | `BNBK_shared[qidx]` in both CTAs | TMA multicast, by the producer of rank 0 | 64 × 256 |
| `BMBK_shared`, `BNBK_shared` | `TMTN_acc` in registers | `wgmma.m64n256k16`, by each consumer | 16 × 64 of A, 16 × 256 of B |
| `TMTN_acc` | `sC` | ordinary stores, by every consumer thread | 128 values per thread |
| `sC` | C in GMEM | TMA store, by thread 128 | 128 × 256 |
