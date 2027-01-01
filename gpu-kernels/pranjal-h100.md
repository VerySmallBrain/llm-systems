# Outperforming cuBLAS on H100

:::{admonition} Overview
:class: overview

- Eleven kernels take a BF16 matrix multiplication on an H100 from 32 TFLOP/s, Simon Boehm's last kernel in BF16, to 764 TFLOP/s, 107% of cuBLAS at size 4096.
- The big steps are Hopper's own hardware: `wgmma` Tensor Core instructions, TMA loads, warp specialisation with a producer and two consumers, and persistent blocks.
- The last steps are smaller and about memory: cheaper barriers, clusters that share a tile by multicast, asynchronous stores, and an order of tiles that keeps L2 warm.
:::

This page follows the structure of Pranjal Shankhdhar's [Outperforming cuBLAS on H100: a Worklog](https://cudaforfun.substack.com/p/outperforming-cublas-on-h100-a-worklog) (November 2024), in new words. The code is from their repository [fast.cu](https://github.com/pranjalssh/fast.cu/tree/2dfe5e26aecfd9e5f27bf9d5837deea01acda24b/h100) at commit `2dfe5e2`, quoted under its MIT licence. Each kernel *n* of the article is the file `matmul_n.cuh`. The diagrams are drawn for this page.

The final kernel, `matmul_11.cuh`, is also taken apart on its own pages: {doc}`complete source <pranjal-h100/source>`, {doc}`sizes <pranjal-h100/sizes>`, {doc}`tensor trace <pranjal-h100/tensor_trace>`, {doc}`scheduler <pranjal-h100/scheduler>` and {doc}`pipelines <pranjal-h100/pipelines>`. A sixth page, {doc}`Beside NVIDIA's CuTe DSL <pranjal-h100/cute-dsl>`, sets it next to NVIDIA's CuTe DSL version of the same kernel.

**The running example.**

| | Value |
|---|---|
| Operation | $C = AB$, BF16 in and out, FP32 accumulation |
| Layouts | A row-major ($M \times K$), B and C column-major |
| Size | $M = N = K = 4096$, values from a normal distribution |
| GPU | H100 SXM, CUDA 12.6 |
| Timing | average of 8 runs after a warm-up; FLOP/s $= 2MNK / t$ |

The values matter as well as the sizes. A multiply does the same work whatever the numbers are, but random ones flip more transistors, draw more power and can slow the chip down. Normally distributed values are the hard, honest case, which is why the article uses them, citing Horace He. BF16 against ordinary FP16 makes no difference here.

The kernels are written for large matrices and assume the sizes are multiples of the tiles. They are not a replacement for cuBLAS, which also has to handle small matrices, long K and matrix-vector products.

## 1. A recap of the tiled algorithm

$C$ is cut into $B_M \times B_N$ tiles, one per thread block. A tile needs a $B_M \times K$ strip of A and a $K \times B_N$ strip of B, which are too large for shared memory, so the block walks along $K$ in chunks of $B_K$. Each chunk gives a partial $B_M \times B_N$ product, and the partial products add up in registers. Boehm's later kernels go one level further and move part of each chunk into registers. From kernel 2 on that level is gone, because `wgmma` reads A and B straight from shared memory. The tiling is the structure of every kernel in {doc}`Simon Boehm's rung <boehm>`.

The benchmark checks each kernel against cuBLAS before timing it, which also warms the GPU up:

[`matmul.cu`, lines 172–231](https://github.com/pranjalssh/fast.cu/blob/2dfe5e26aecfd9e5f27bf9d5837deea01acda24b/h100/matmul.cu#L172-L231). Comments marked `>>` are added here.

```cpp
for (int kernel_num : {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12}) {
  // for (int kernel_num : {0, 11}) {
  // Give the GPU some rest to avoid thermal throttling
  // >> a pause between kernels, against thermal throttling
  sleep(5);
  std::cout << "KERNEL " << kernel_num << std::endl;
  // Verify against cuBLAS. Also serves as a warmup step.
  if (run_verif) {
    memset(C, 0, sizeof(bf16) * max_size * max_size);
    cudaCheck(cudaMemcpy(dC, C, sizeof(bf16) * max_size * max_size, cudaMemcpyHostToDevice));
    cudaCheck(cudaMemcpy(dC_ref, C, sizeof(bf16) * max_size * max_size, cudaMemcpyHostToDevice));
    memset(DB, ~0, sizeof(int) * max_size * 128);
    cudaCheck(cudaMemcpy(dDB, DB, sizeof(int) * max_size * 128,
      cudaMemcpyHostToDevice));
    run_kernel(0, m, n, k, dA, dB, dC_ref); // cuBLAS
    // >> the check run, also the warm-up
    run_kernel(kernel_num, m, n, k, dA, dB, dC, dDB); // Executes the kernel, modifies the result matrix
    cudaCheck(cudaDeviceSynchronize());
    cudaCheck(cudaGetLastError()); // Check for async errors during kernel run
    cudaMemcpy(C, dC, sizeof(bf16) * max_size * max_size, cudaMemcpyDeviceToHost);
    cudaMemcpy(C_ref, dC_ref, sizeof(bf16) * max_size * max_size, cudaMemcpyDeviceToHost);

    if (kernel_num > 1 && !verify_matrix(C_ref, C, m * n)) {
      std::cout << "~~~~~~~~~~~~~~~~ Failed to pass the correctness verification against cuBLAS. ~~~~~~~~~~~~~~~~" << std::endl;
      printf("%f\n", __bfloat162float(C_ref[m]));
    }

    cudaMemcpy(DB, dDB, sizeof(int) * max_size * 8, cudaMemcpyDeviceToHost);

    int i = 0;
    long sumLoad = 0, cntLoad = 0;
    long sumCompute = 0, cntCompute = 0;
    long sumStore = 0, cntStore = 0;
    int times = 0;
    while (DB[i] != ~0) {
      sumLoad += DB[i], cntLoad += DB[i + 1];
      sumCompute += DB[i + 2], cntCompute += DB[i + 3];
      sumStore += DB[i + 4], cntStore += DB[i + 5];
      i += 6;
      times++;
    }
    if (times > 0) {
      printf("Load: %f, Compute: %f,  Store: %f, Datapoints: %d\n", (sumLoad + .0) / cntLoad, (sumCompute + .0) / cntCompute, (sumStore + .0) / cntStore, times);
    }

  }

  // Benchmark
  cudaEventRecord(start);
  // >> 8 timed runs
  for (int j = 0; j < repeat_times; j++) {
    run_kernel(kernel_num, m, n, k, dA, dB, dC);
  }
  cudaEventRecord(stop);
  cudaEventSynchronize(start);
  cudaEventSynchronize(stop);
  cudaEventElapsedTime(&elapsed_time, start, stop);

  long flops = (2LL * m) * (n * k);
  printf(
      "Average elapsed time: (%7.6f) s, performance: (%7.1f) TFLOPS. size: (%ld).\n\n",
      elapsed_time / 1000.0 / repeat_times,
      (repeat_times * flops * 1e-9) / elapsed_time, m);
```

## 2. What the H100 has

| | H100 SXM |
|---|---|
| SMs | 132 |
| Threads per block | at most 1,024 |
| Tensor Cores per SM | 4 |
| Memory | 80 GB HBM3 at 3.35 TB/s |
| Shared memory and L1 per SM | 256 KB |
| Registers per SM | 65,536 |
| L2 | 50 MB, in two partitions. An SM reads from the nearer one and data can be copied into both, so the article counts it as 25 MB in effect |

Simon Boehm's best kernel gets about 32 TFLOP/s here, up from 21 on an A100. The code hasn't changed, the chip has: more SMs, faster clocks and memory, and a larger L2. cuBLAS gets 716.

### 2.1 Tensor Cores

A Tensor Core does a small matrix multiply in one instruction. CUDA has three families of them: `mma`, `wmma` and, new with Hopper, `wgmma`. Only `wgmma` reaches Hopper's full speed, and it is only available from PTX.

`wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16` computes $D \mathrel{+}= AB$ with A of $64 \times 16$, B of $16 \times 16$, both BF16 in shared memory, and D of $64 \times 16$ in FP32 registers. A and B take $(64 \cdot 16 + 16 \cdot 16) \cdot 2 = 2.5$ KB. D has $64 \cdot 16 = 1{,}024$ values. One thread can hold at most 255 registers (the article rounds this to 256), so D is spread over a *warpgroup*, four warps of 128 threads: $1{,}024 / 128 = 8$ registers each.

![One wgmma: A and B in shared memory, D spread over the four warps of a warpgroup](pranjal-h100/wgmma-shape.svg)

### 2.2 Asynchrony

`mma_async` returns before the multiply is done. So a warpgroup can issue several in a row, and the SM's four Tensor Cores work on them together. Batching them like this is needed to keep the Tensor Cores busy.

### 2.3 Instruction sizes

$m = 64$ and $k = 16$ are fixed, and $n$ can be any multiple of 8 from 8 to 256. In the article's experience, one instruction with a large $n$ is faster than several small ones. At $n = 256$, a $B_K = 64$ chunk of A and B takes 40 KB of shared memory, and D takes 128 registers per thread.

## 3. Kernel 1: Simon Boehm's kernel in BF16

The first kernel is Boehm's warptiling kernel, kernel 10 on his page, with `bf16` in place of `float` and the same settings:

[`matmul_1.cuh`, lines 135–144](https://github.com/pranjalssh/fast.cu/blob/2dfe5e26aecfd9e5f27bf9d5837deea01acda24b/h100/matmul/matmul_1.cuh#L135-L144).

```cpp
void runKernel1(int M, int N, int K, bf16 *A, bf16 *B, bf16 *C) {
  const uint K10_NUM_THREADS = 128;
  const uint K10_BN = 128;
  const uint K10_BM = 128;
  const uint K10_BK = 16;
  const uint K10_WN = 64;
  const uint K10_WM = 64;
  const uint K10_WNITER = 4;
  const uint K10_TN = 4;
  const uint K10_TM = 8;
```

It reaches about 32 TFLOP/s. That isn't a fair comparison, because cuBLAS uses Tensor Cores for BF16, which Boehm's FP32 kernels can't. He estimated that Tensor Cores would give about 3.5 times more, but didn't write that kernel.

## 4. Kernel 2: Tensor Core instructions

### 4.1 The plan

Each block has 128 threads, one warpgroup, and computes a $64 \times 64$ tile, the size of one `m64n64k16`. It walks along K in chunks of $B_K = 64$: load the chunk into shared memory, run four `wgmma` of $k = 16$, and at the end store D.

### 4.2 Loads with TMA

`wgmma` reads its operands from shared memory in a fixed, swizzled layout. The swizzle avoids conflicts between the memory banks. But the layout is awkward to produce by hand, and NVIDIA's documentation describes it wrongly, according to the article. The Tensor Memory Accelerator (TMA) solves both problems. It is a copy engine that moves a multi-dimensional tile between global and shared memory and applies the swizzle on the way. One thread issues the copy, and the others wait on a barrier.

The host describes each matrix to TMA once, as a *tensor map*. Here the box is $B_K$ elements along K by $B_M$ rows, with the 128-byte swizzle:

[`matmul_2.cuh`, lines 34–48](https://github.com/pranjalssh/fast.cu/blob/2dfe5e26aecfd9e5f27bf9d5837deea01acda24b/h100/matmul/matmul_2.cuh#L34-L48). Comments marked `>>` are added here.

```cpp
template <int BlockMajorSize, int BlockMinorSize>
void create_tensor_map(CUtensorMap *tma_map, bf16* gmem_ptr, int blocks_height, int blocks_width) {
    void* gmem_address = (void*)gmem_ptr;
    // >> innermost dimension: K, BlockMinorSize · blocks_width elements
    uint64_t gmem_prob_shape[5] = {(uint64_t)BlockMinorSize*blocks_width, (uint64_t)BlockMajorSize*blocks_height, 1, 1, 1};
    uint64_t gmem_prob_stride[5] = {sizeof(bf16), sizeof(bf16) * BlockMinorSize*blocks_width, 0, 0, 0};
    // >> one box: BK along K, BM (or BN) rows
    uint32_t smem_box_shape[5] = {uint32_t(BlockMinorSize), uint32_t(BlockMajorSize), 1, 1, 1};
    uint32_t smem_box_stride[5] = {1, 1, 1, 1, 1};

    CUresult result = cuTensorMapEncodeTiled(
        tma_map, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, gmem_address, gmem_prob_shape,
        gmem_prob_stride + 1, smem_box_shape, smem_box_stride, CU_TENSOR_MAP_INTERLEAVE_NONE,
        // >> the swizzle wgmma expects
        CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_NONE, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);

    assert(result == CUDA_SUCCESS);
}
```

Inside the kernel, `wgmma` finds its operand through a 64-bit *matrix descriptor*: the shared memory address, the distance between 8-row groups (1,024 bytes, eight rows of 128 bytes) and the swizzle mode.

[`matmul_2.cuh`, lines 9–17](https://github.com/pranjalssh/fast.cu/blob/2dfe5e26aecfd9e5f27bf9d5837deea01acda24b/h100/matmul/matmul_2.cuh#L9-L17). Comments marked `>>` are added here.

```cpp
__device__ uint64_t make_smem_desc(bf16* ptr) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
    uint64_t desc = 0x0000000000000000;
    desc |= matrix_descriptor_encode(addr);
    // >> leading-dimension byte offset, encoded
    desc |= matrix_descriptor_encode((uint64_t)16) << 16;
    // >> stride byte offset: 8 rows × 128 bytes
    desc |= matrix_descriptor_encode((uint64_t)1024) << 32;
    // >> 128-byte swizzle
    desc |= 1llu << 62; // 128B swizzle
    return desc;
  }
```

The main loop: thread 0 issues both copies and tells each barrier how many bytes to expect, and every thread waits.

[`matmul_2.cuh`, lines 112–135](https://github.com/pranjalssh/fast.cu/blob/2dfe5e26aecfd9e5f27bf9d5837deea01acda24b/h100/matmul/matmul_2.cuh#L112-L135). Comments marked `>>` are added here.

```cpp
for (int block_k_iter = 0; block_k_iter < num_blocks_k; ++block_k_iter) {
    // Load
    if (threadIdx.x == 0) {
        // >> TMA copy of the A chunk; its bytes count on barA
        cde::cp_async_bulk_tensor_2d_global_to_shared(&sA[0], tensorMapA, block_k_iter*BK, num_block_m*BM, barA);
        // >> thread 0 also arrives, saying how many bytes are coming
        tokenA = cuda::device::barrier_arrive_tx(barA, 1, sizeof(sA));
        cde::cp_async_bulk_tensor_2d_global_to_shared(&sB[0], tensorMapB, block_k_iter*BK, num_block_n*BN, barB);
        tokenB = cuda::device::barrier_arrive_tx(barB, 1, sizeof(sB));
    } else {
        // >> the other 127 threads just arrive
        tokenA = barA.arrive();
        tokenB = barB.arrive();
    }
    barA.wait(std::move(tokenA));
    barB.wait(std::move(tokenB));
    __syncthreads();

    // Compute
    // >> fence before the first wgmma of a batch
    warpgroup_arrive();
    // >> four wgmma of k = 16 cover BK = 64; each moves 16 elements (32 bytes) along the swizzled row
    wgmma64<1, 1, 1, 0, 0>(d, &sA[0], &sB[0]);
    wgmma64<1, 1, 1, 0, 0>(d, &sA[WGMMA_K], &sB[WGMMA_K]);
    wgmma64<1, 1, 1, 0, 0>(d, &sA[2*WGMMA_K], &sB[2*WGMMA_K]);
    wgmma64<1, 1, 1, 0, 0>(d, &sA[3*WGMMA_K], &sB[3*WGMMA_K]);
    // >> close the batch and wait for it
    warpgroup_commit_batch();
    warpgroup_wait<0>();
}
```

:::{admonition} Going further
:class: my-more

Moving the descriptor 16 elements along K, from `&sA[0]` to `&sA[WGMMA_K]`, works because a whole row of the chunk, 64 BF16 values, is exactly one 128-byte swizzle row. The hardware applies the swizzle to the address it computes, so stepping the start address by 32 bytes inside the row gives the right K slice. CuTe does the same in the {doc}`Colfax WGMMA article <colfax/hopper-1>`.
:::

### 4.3 Storing the output tile

Each thread knows which entries of D it holds from its thread number and register number. For one $16 \times 16$ block, thread $t$ of warp $w$ has rows $16w + \lfloor t/4 \rfloor$ and that plus 8, and columns $2(t \bmod 4)$, the next one, and the same plus 8.

![Which entries of a 16 × 16 block of D each lane holds, and in which register](pranjal-h100/d-fragment.svg)

[`matmul_2.cuh`, lines 137–165](https://github.com/pranjalssh/fast.cu/blob/2dfe5e26aecfd9e5f27bf9d5837deea01acda24b/h100/matmul/matmul_2.cuh#L137-L165). Comments marked `>>` are added here.

```cpp
// Store
{
    int tid = threadIdx.x;
    int lane = tid % 32;
    int warp = tid / 32;
    // >> rows warp·16 + lane/4 and that + 8
    uint32_t row = warp*16 + lane / 4;
    // >> C is column-major: column n starts n·M elements in
    bf16 *block_C = C + num_block_n*BN*M + num_block_m*BM;

    for (int m_it = 0; m_it < BM/WGMMA_M; ++m_it) {
        for (int n_it = 0; n_it < BN/WGMMA_N; ++n_it) {
            for (int w = 0; w < WGMMA_N/16; ++w) {
                // >> columns 16w + 2·(lane % 4), +1, +8, +9
                int col = 16*w + 2*(tid % 4);
                #define IDX(i, j) ((j + n_it*WGMMA_N)*M + ((i) + m_it*WGMMA_M))

                block_C[IDX(row, col)] = d[w][0];
                block_C[IDX(row, col+1)] = d[w][1];
                block_C[IDX(row+8, col)] = d[w][2];
                block_C[IDX(row+8, col+1)] = d[w][3];

                block_C[IDX(row, col+8)] = d[w][4];
                block_C[IDX(row, col+9)] = d[w][5];
                block_C[IDX(row+8, col+8)] = d[w][6];
                block_C[IDX(row+8, col+9)] = d[w][7];

                #undef IDX
            }
        }
    }
}
```

This kernel reaches 317 TFLOP/s, ten times kernel 1. The article notes that an A6000 can reach 92% throughput without Tensor Cores, while on an H100 high throughput needs them.

## 5. Kernel 3: larger output tiles

A larger tile is built from several `wgmma`. With $B_M = B_N = 128$ and $B_K = 64$, the warpgroup issues two `m64n128k16` down M for each of the four steps of K. The article's advice is to make $B_N$ the largest $n$ the instruction allows.

[`matmul_3.cuh`, lines 320–330](https://github.com/pranjalssh/fast.cu/blob/2dfe5e26aecfd9e5f27bf9d5837deea01acda24b/h100/matmul/matmul_3.cuh#L320-L330). Comments marked `>>` are added here.

```cpp
warpgroup_arrive();
#pragma unroll
for (int m_it = 0; m_it < B_WG_M/WGMMA_M; ++m_it) {
    // >> rows 64·m_it of the A chunk
    bf16 *wgmma_sA = sA + BK*(m_it + wg_idx*B_WG_M/WGMMA_M)*WGMMA_M;
    #pragma unroll
    // >> four steps of 16 along K
    for (int k_it = 0; k_it < BK/WGMMA_K; ++k_it) {
        // >> WGMMA_N = BN = 128: one instruction covers the whole width
        wgmma<WGMMA_N, 1, 1, 1, 0, 0>(d[m_it], &wgmma_sA[k_it*WGMMA_K], &sB[k_it*WGMMA_K]);
    }
}
warpgroup_commit_batch();
warpgroup_wait<0>();
```

[`matmul_3.cuh`, lines 383–387](https://github.com/pranjalssh/fast.cu/blob/2dfe5e26aecfd9e5f27bf9d5837deea01acda24b/h100/matmul/matmul_3.cuh#L383-L387).

```cpp
void runKernel3(int M, int N, int K, bf16 *A, bf16 *B, bf16 *C, int *DB) {
    constexpr int BM = 128;
    constexpr int BN = 128;
    constexpr int BK = 64;
    constexpr int NUM_THREADS = 128;
```

That gives 423 TFLOP/s.

## 6. Profiling

Kernel 3 does three things: load a chunk, multiply it, and at the end store the tile. To see which costs most, it can time each part with `clock()` and write the sums to a global array, one entry per block, which the host averages:

[`matmul_3.cuh`, lines 295–317](https://github.com/pranjalssh/fast.cu/blob/2dfe5e26aecfd9e5f27bf9d5837deea01acda24b/h100/matmul/matmul_3.cuh#L295-L317). Comments marked `>>` are added here.

```cpp
int sumLoad = 0, cntLoad = 0;
int sumCompute = 0, cntCompute = 0;
int sumStore = 0, cntStore = 0;
for (int block_k_iter = 0; block_k_iter < num_blocks_k; ++block_k_iter) {
    // >> cycles since some fixed point, per thread
    clock_t start = clock();
    // Load
    if (threadIdx.x == 0) {
        cde::cp_async_bulk_tensor_2d_global_to_shared(&sA[0], tensorMapA, block_k_iter*BK, num_block_m*BM, barA);
        tokenA = cuda::device::barrier_arrive_tx(barA, 1, BK*BM*sizeof(bf16));
        cde::cp_async_bulk_tensor_2d_global_to_shared(&sB[0], tensorMapB, block_k_iter*BK, num_block_n*BN, barB);
        tokenB = cuda::device::barrier_arrive_tx(barB, 1, BK*BN*sizeof(bf16));
    } else {
        tokenA = barA.arrive();
        tokenB = barB.arrive();
    }
    barA.wait(std::move(tokenA));
    barB.wait(std::move(tokenB));
    __syncthreads();
    if constexpr (DBG) {
        // >> time from the start of the step to the end of the load wait
        sumLoad += clock() - start;
        cntLoad++;
        start = clock();
    }
```

[`matmul_3.cuh`, lines 369–378](https://github.com/pranjalssh/fast.cu/blob/2dfe5e26aecfd9e5f27bf9d5837deea01acda24b/h100/matmul/matmul_3.cuh#L369-L378). Comments marked `>>` are added here.

```cpp
if constexpr (DBG) {
    sumStore += clock() - start;
    cntStore++;
    // >> one thread per block writes its six numbers
    if (threadIdx.x == 63) {
        int i = blockIdx.x*6;
        DB[i] = sumLoad; DB[i + 1] = cntLoad;
        DB[i + 2] = sumCompute; DB[i + 3] = cntCompute;
        DB[i + 4] = sumStore; DB[i + 5] = cntStore;
    }
}
```

| | Cycles |
|---|---|
| Load one chunk | 1,415 |
| Tensor Core work on one chunk | 703 |
| Store the tile, once | 4,572 |

Loading a chunk takes twice as long as multiplying it, and here the two run one after the other. So the Tensor Cores sit idle for about two thirds of the loop, $1415 / (1415 + 703)$. The store is slow but happens only once per tile. These numbers belong to a $128 \times 128$ tile. A chunk's bytes grow with $B_M + B_N$ and its work with $B_M \cdot B_N$, so a larger tile shifts the balance towards the Tensor Cores.

:::{admonition} Where the code and the article differ
:class: my-word

The article says the store is 6.4 times slower than the work done once per chunk, and that the load and compute loop runs 128 times. In `matmul_3.cuh` with $K = 4096$ and $B_K = 64$, the loop runs $4096 / 64 = 64$ times. $4572 / 703 \approx 6.5$ matches the store against the Tensor Core time alone; against a load it is $4572 / 1415 \approx 3.2$, the figure kernel 6 uses.
:::

## 7. Kernel 4: hiding load latencies

The Tensor Cores sit idle while a chunk loads. *Warp specialisation* fixes that: one warpgroup, the *producer*, only loads, and the others, the *consumers*, only multiply. Kernel 4 has one of each. A ring of `QSIZE` shared memory stages sits between them, each with two barriers: `full[i]` says stage $i$ holds data, `empty[i]` says it can be overwritten. The consumers begin by marking every stage empty, so the producer can run a full ring ahead before it has to wait.

![A ring of five stages between the producer and the consumers, each stage with a full and an empty barrier](pranjal-h100/producer-consumer.svg)

[`matmul_4.cuh`, lines 289–333](https://github.com/pranjalssh/fast.cu/blob/2dfe5e26aecfd9e5f27bf9d5837deea01acda24b/h100/matmul/matmul_4.cuh#L289-L333). Comments marked `>>` are added here.

```cpp
if (threadIdx.x == 0) {
    for (int i = 0; i < QSIZE; ++i) {
        // >> every consumer thread and the producer arrive on both barriers
        init(&full[i], num_consumers * 128 + 1);
        init(&empty[i], num_consumers * 128 + 1);
    }
    cde::fence_proxy_async_shared_cta();
}
__syncthreads();

// Producer
if (wg_idx == 0) {
    constexpr int num_regs = (num_consumers <= 2 ? 24 : 32);
    if (tid == 0) {
        int qidx = 0;
        for (int block_k_iter = 0; block_k_iter < num_blocks_k; ++block_k_iter, ++qidx) {
            if (qidx == QSIZE) qidx = 0;
            // >> producer: wait until stage qidx is free
            empty[qidx].wait(empty[qidx].arrive());
            cde::cp_async_bulk_tensor_2d_global_to_shared(&sA[qidx*BK*BM], tensorMapA, block_k_iter*BK, num_block_m*BM, full[qidx]);
            cde::cp_async_bulk_tensor_2d_global_to_shared(&sB[qidx*BK*BN], tensorMapB, block_k_iter*BK, num_block_n*BN, full[qidx]);
            // >> then arrive on full with the byte count
            barrier::arrival_token _ = cuda::device::barrier_arrive_tx(full[qidx], 1, (BK*BN+BK*BM)*sizeof(bf16));
        }
    }
} else {
    // >> consumers start by marking every stage empty
    for (int i = 0; i < QSIZE; ++i) {
        barrier::arrival_token _ = empty[i].arrive();
    }
    float d[BM/WGMMA_M][WGMMA_N/16][8];
    memset(d, 0, sizeof(d));
    int qidx = 0;
    for (int block_k_iter = 0; block_k_iter < num_blocks_k; ++block_k_iter, ++qidx) {
        if (qidx == QSIZE) qidx = 0;
        // >> consumer: wait until stage qidx is full
        full[qidx].wait(full[qidx].arrive());
        warpgroup_arrive();
        #pragma unroll    
        for (int m_it = 0; m_it < BM/WGMMA_M; ++m_it) {
            bf16 *wgmma_sA = sA + qidx*BK*BM + BK*m_it*WGMMA_M;
            #pragma unroll
            for (int k_it = 0; k_it < BK/WGMMA_K; ++k_it) {
                wgmma<WGMMA_N, 1, 1, 1, 0, 0>(d[m_it], &wgmma_sA[k_it*WGMMA_K], &sB[qidx*BK*BN + k_it*WGMMA_K]);
            }
        }
        warpgroup_commit_batch();
        warpgroup_wait<0>();
        // >> and release it when the wgmma batch is done
        barrier::arrival_token _ = empty[qidx].arrive();
    }
```

[`matmul_4.cuh`, lines 365–370](https://github.com/pranjalssh/fast.cu/blob/2dfe5e26aecfd9e5f27bf9d5837deea01acda24b/h100/matmul/matmul_4.cuh#L365-L370).

```cpp
void runKernel4(int M, int N, int K, bf16 *A, bf16 *B, bf16 *C, int *DB) {
    constexpr int BM = 128;
    constexpr int BN = 128;
    constexpr int BK = 64;
    constexpr int NUM_THREADS = 128*2;
    constexpr int QSIZE = 5;
```

With a $128 \times 128$ tile and five stages this reaches 498 TFLOP/s.

## 8. Kernel 5: pushing the tile size

### 8.1 One consumer runs out of registers

A $128 \times 256$ tile should be faster still, but with one consumer the compiler warns that it is short of registers, and the kernel falls to 123 TFLOP/s. The block as a whole needs only $128 \cdot 256 = 32{,}768$ registers for D, half the SM. The limit is per thread: 128 threads holding $32{,}768$ values means 256 each, more than a thread can hold once it also needs addresses and loop counters. The compiler spills registers to memory in between the `wgmma` instructions. That forces them to run one after another, and the batching that keeps four Tensor Cores busy is lost.

### 8.2 Two consumer warpgroups

The fix is a second consumer. Each takes half of the tile, $64 \times 256$, with the same B chunk, so each thread holds 128 accumulators. The block now has $3 \cdot 128 = 384$ threads, and the barriers expect correspondingly more arrivals. Shared memory is tighter with the larger tile, so `QSIZE` drops from 5 to 3. That gives 610 TFLOP/s.

![The 128 × 256 tile split between two consumer warpgroups of 64 rows each](pranjal-h100/two-consumers.svg)

The profiler shows 168 registers per thread, $168 \cdot 384 = 64{,}512$ in all. The compiler gives every thread the same number, as if loading took as many as multiplying, but the producer needs very few. PTX's `setmaxnreg` moves registers between warpgroups: the producer gives up all but 24 and each consumer takes 240, which is again $24 \cdot 128 + 240 \cdot 128 \cdot 2 = 64{,}512$. That brings the kernel to 631 TFLOP/s. The article's theory is fewer register bank conflicts, and it invites other explanations.

[`matmul_5.cuh`, lines 308–345](https://github.com/pranjalssh/fast.cu/blob/2dfe5e26aecfd9e5f27bf9d5837deea01acda24b/h100/matmul/matmul_5.cuh#L308-L345). Comments marked `>>` are added here.

```cpp
// Producer
if (wg_idx == 0) {
    constexpr int num_regs = (num_consumers <= 2 ? 24 : 32);
    // >> the producer keeps 24 registers per thread
    warpgroup_reg_dealloc<num_regs>();
    if (tid == 0) {
        int qidx = 0;
        for (int block_k_iter = 0; block_k_iter < num_blocks_k; ++block_k_iter, ++qidx) {
            if (qidx == QSIZE) qidx = 0;
            empty[qidx].wait(empty[qidx].arrive());
            cde::cp_async_bulk_tensor_2d_global_to_shared(&sA[qidx*BK*BM], tensorMapA, block_k_iter*BK, num_block_m*BM, full[qidx]);
            cde::cp_async_bulk_tensor_2d_global_to_shared(&sB[qidx*BK*BN], tensorMapB, block_k_iter*BK, num_block_n*BN, full[qidx]);
            barrier::arrival_token _ = cuda::device::barrier_arrive_tx(full[qidx], 1, (BK*BN+BK*BM)*sizeof(bf16));
        }
    }
} else {
    constexpr int num_regs = (num_consumers == 1 ? 256 : (num_consumers == 2 ? 240 : 160));
    // >> each consumer takes 240
    warpgroup_reg_alloc<num_regs>();
    --wg_idx;
    for (int i = 0; i < QSIZE; ++i) {
        barrier::arrival_token _ = empty[i].arrive();
    }
    float d[B_WG_M/WGMMA_M][WGMMA_N/16][8];
    memset(d, 0, sizeof(d));
    int qidx = 0;
    for (int block_k_iter = 0; block_k_iter < num_blocks_k; ++block_k_iter, ++qidx) {
        if (qidx == QSIZE) qidx = 0;
        full[qidx].wait(full[qidx].arrive());
        warpgroup_arrive();
        #pragma unroll    
        for (int m_it = 0; m_it < B_WG_M/WGMMA_M; ++m_it) {
            // >> consumer wg_idx takes rows 64·wg_idx of the A chunk
            bf16 *wgmma_sA = sA + qidx*BK*BM + BK*(m_it + wg_idx*B_WG_M/WGMMA_M)*WGMMA_M;
            #pragma unroll
            for (int k_it = 0; k_it < BK/WGMMA_K; ++k_it) {
                wgmma<WGMMA_N, 1, 1, 1, 0, 0>(d[m_it], &wgmma_sA[k_it*WGMMA_K], &sB[qidx*BK*BN + k_it*WGMMA_K]);
            }
        }
        warpgroup_commit_batch();
        warpgroup_wait<0>();
```

[`matmul_5.cuh`, lines 379–384](https://github.com/pranjalssh/fast.cu/blob/2dfe5e26aecfd9e5f27bf9d5837deea01acda24b/h100/matmul/matmul_5.cuh#L379-L384).

```cpp
void runKernel5(int M, int N, int K, bf16 *A, bf16 *B, bf16 *C, int *DB) {
    constexpr int BM = 128;
    constexpr int BN = 256;
    constexpr int BK = 64;
    constexpr int NUM_THREADS = 128*3;
    constexpr int QSIZE = 3;
```

## 9. Kernel 6: hiding store latencies

### 9.1 Persistent blocks

Section 6 showed the store taking 4,572 cycles, enough time to load $4572 / 1415 \approx 3.2$ chunks. In kernels 2 to 5 a block's store is followed by nothing: the block ends, and the next block has to start its loads from scratch. Kernel 6 launches one block per SM instead, and each block computes tile after tile. While the consumers store one tile, the producer is already loading the next. The two don't get in each other's way: here the store goes from registers to global memory, and the loads go into shared memory.

### 9.2 Scheduling and L2

With 132 blocks each taking tiles in a simple order, this first fell to 400 TFLOP/s. The tiles running at the same moment were far apart in $C$, so they shared few rows of A or columns of B, and L2 kept missing.

The fix is to hand out tiles in groups. With 128 blocks, a group of $16 \times 8$ tiles is exactly one tile per block, so as long as the blocks keep pace, they all work inside one compact region of $C$ and share 16 rows of A tiles and 8 columns of B tiles. No barrier holds them together: they keep pace because the tiles take about the same time. That gives 660 TFLOP/s and an L2 hit rate of 83%, against about 70% for cuBLAS. A group whose sides are powers of two also keeps the arithmetic that finds a block's next tile simple. With all 132 SMs, the four left over have to start on the next group, out of step with the rest. That gave 655: more SMs, and slower.

![The 32 × 16 grid of tiles, walked one 16 × 8 group at a time by 128 persistent blocks](pranjal-h100/tile-groups.svg)

[`matmul_6.cuh`, lines 284–312](https://github.com/pranjalssh/fast.cu/blob/2dfe5e26aecfd9e5f27bf9d5837deea01acda24b/h100/matmul/matmul_6.cuh#L284-L312). Comments marked `>>` are added here.

```cpp
template<int NUM_SM, int BM, int BN, int TM, int TN>
struct Schedule<1, NUM_SM, BM, BN, TM, TN> {
    int block;
    int it;
    int total_blocks_m;
    int total_blocks_n;

    __device__ __forceinline__ Schedule(int M, int N, int _block) {
        block = _block;
        it = 0;
        total_blocks_m = M/BM;
        total_blocks_n = N/BN;
        assert(total_blocks_m%TM == 0 && total_blocks_n%TN == 0);
    }

    __device__ __forceinline__ int next() {
        // >> the it-th tile of block b is number it·NUM_SM + b
        int num = it*NUM_SM + block;
        if (num >= total_blocks_m*total_blocks_n) return -1;

        // >> which 16 × 8 group ...
        int cur_tile = num / (TM*TN);
        // >> ... and where inside it
        int cur_tile_pos = num % (TM*TN);
        int m = TM*(cur_tile / (total_blocks_n/TN));
        int n = TN*(cur_tile % (total_blocks_n/TN));
        // >> m = position / 8, n = position % 8 inside the group
        m += cur_tile_pos / TN;
        n += cur_tile_pos % TN;
        ++it;
        return m*total_blocks_n + n;
    }
};
```

[`matmul_6.cuh`, lines 421–427](https://github.com/pranjalssh/fast.cu/blob/2dfe5e26aecfd9e5f27bf9d5837deea01acda24b/h100/matmul/matmul_6.cuh#L421-L427).

```cpp
void runKernel6(int M, int N, int K, bf16 *A, bf16 *B, bf16 *C, int *DB) {
    constexpr int BM = 128;
    constexpr int BN = 256;
    constexpr int BK = 64;
    constexpr int NUM_THREADS = 128*3;
    constexpr int QSIZE = 3;
    constexpr int NUM_SM = 128;
```

:::{admonition} Where the code and the article differ
:class: my-word

The article says the first attempt at kernel 6 fell from "about 640" TFLOP/s to 400, though it measured kernel 5 at 631.

It first launches 132 blocks, one per SM, and only later settles on 128. The code of kernel 6, and of every kernel after it, has `NUM_SM = 128`, so four SMs stay idle by design.
:::

## 10. Kernel 7: faster barriers

### 10.1 Two barrier APIs

Kernels 2 to 6 use `cuda::barrier`, the API the CUDA programming guide recommends. Each arrival returns a token, and every thread that waits has to arrive first, so each stage's barriers count $256 + 1 = 257$ arrivals per round.

The PTX `mbarrier` instructions have no CUDA wrapper, but they need no tokens. A wait takes a *phase bit*: each barrier alternates between phase 0 and phase 1 every time it completes, and a thread waits for the phase it expects. The article calls having to track that bit by hand a leak in the abstraction. In return, only one thread of each consumer arrives, and the producer's arrival is the one that sets the byte count. So the counts drop from 257 to 1 for `full` and 2 for `empty`, three arrivals in all.

![With cuda::barrier every thread arrives on both barriers; with mbarrier one arrival per role is enough](pranjal-h100/barrier-arrivals.svg)

The barriers live in shared memory as plain 64-bit words, and are set up once for the whole kernel, however many tiles each block computes.

[`matmul_7.cuh`, lines 255–310](https://github.com/pranjalssh/fast.cu/blob/2dfe5e26aecfd9e5f27bf9d5837deea01acda24b/h100/matmul/matmul_7.cuh#L255-L310). Comments marked `>>` are added here.

```cpp
__device__ static __forceinline__ void init_barrier(uint64_t* bar, int thread_count, int transaction_count) {
    uint32_t bar_ptr = static_cast<uint32_t>(__cvta_generic_to_shared(bar)); 
    asm volatile (
        // >> the arrival count; the bytes come from expect_tx
        "mbarrier.init.shared::cta.b64 [%0], %1;\n"
        :: "r"(bar_ptr), "r"(thread_count+transaction_count)
    );
}

__device__ static __forceinline__ void expect_bytes(uint64_t* bar, uint32_t bytes) {
    uint32_t bar_ptr = static_cast<uint32_t>(__cvta_generic_to_shared(bar)); 
    // >> arrive and say how many bytes the TMA copies will bring
    asm volatile ("mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _, [%0], %1;\n"
        :: "r"(bar_ptr), "r"(bytes));
}

__device__ static inline void load_async(bf16 *dst, void const* const src_tma_map, uint64_t* bar, int global_col_idx, int global_row_idx) {
    uint64_t tma_ptr  = reinterpret_cast<uint64_t>(src_tma_map);
    uint32_t mbar_ptr = static_cast<uint32_t>(__cvta_generic_to_shared(bar));
    uint32_t dst_ptr  = static_cast<uint32_t>(__cvta_generic_to_shared(dst));

    // TODO(aleksa): cluster -> cta reduces scope, and should thus improve perf - but requires PTX 8.6
    asm volatile (
        "cp.async.bulk.tensor.5d.shared::cluster.global.tile.mbarrier::complete_tx::bytes"
        " [%0], [%1, {%3, %4, %5, 0, 0}], [%2];"
        :
        : "r"(dst_ptr), "l"(tma_ptr), "r"(mbar_ptr),
        "n"(0), "r"(global_row_idx), "r"(global_col_idx/64)
        : "memory"
    );
}

__device__ static __forceinline__ void wait(uint64_t* bar, int kPhaseBit) {
    uint32_t mbar_ptr = static_cast<uint32_t>(__cvta_generic_to_shared(bar)); 
    asm volatile (
        "{\n"
        ".reg .pred                P1;\n"
        "LAB_WAIT:\n"
        // >> spin until the barrier has completed the phase that matches kPhaseBit
        "mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 P1, [%0], %1;\n"
        "@P1                       bra.uni DONE;\n"
        "bra.uni                   LAB_WAIT;\n"
        "DONE:\n"
        "}\n"
        :: "r"(mbar_ptr),
        "r"(kPhaseBit)
    );
}

__device__ static __forceinline__ void arrive(uint64_t* bar, uint32_t count=1) {
    uint32_t mbar_ptr = static_cast<uint32_t>(__cvta_generic_to_shared(bar)); 
    asm volatile (
        "mbarrier.arrive.release.cta.shared::cta.b64 _, [%0], %1;\n"
        :
        : "r"(mbar_ptr), "r"(count)
        : "memory"
    );
}

```

[`matmul_7.cuh`, lines 361–423](https://github.com/pranjalssh/fast.cu/blob/2dfe5e26aecfd9e5f27bf9d5837deea01acda24b/h100/matmul/matmul_7.cuh#L361-L423). Comments marked `>>` are added here.

```cpp
if (threadIdx.x == 0) {
    for (int i = 0; i < QSIZE; ++i) {
        // >> full: one arrival, the producer's
        init_barrier(&full[i], 1, 0);
        // >> empty: one arrival per consumer
        init_barrier(&empty[i], num_consumers, 0);
    }
}
__syncthreads();

Schedule<1, NUM_SM, BM, BN, 16, 8> schedule(M, N, blockIdx.x);

// Producer
if (wg_idx == 0) {
    constexpr int num_regs = (num_consumers <= 2 ? 24 : 32);
    warpgroup_reg_dealloc<num_regs>();
    if (tid == 0) {
        int p = 0;
        int qidx = 0;
        int num_block_m, num_block_n;
        while (schedule.next(num_block_m, num_block_n)) {
            for (int block_k_iter = 0; block_k_iter < num_blocks_k; ++block_k_iter, ++qidx) {
                // >> the stage index wraps: flip the phase this role waits for
                if (qidx == QSIZE) { qidx = 0; p ^= 1; }
                wait(&empty[qidx], p);
                expect_bytes(&full[qidx], (BK*BN+BK*BM)*sizeof(bf16));
                load_async(&sA[qidx*BK*BM], &tensorMapA, &full[qidx], block_k_iter*BK, num_block_m*BM);
                load_async(&sB[qidx*BK*BN], &tensorMapB, &full[qidx], block_k_iter*BK, num_block_n*BN);
            }   
        }
    }
} else {
    constexpr int num_regs = (num_consumers == 1 ? 256 : (num_consumers == 2 ? 240 : 160));
    warpgroup_reg_alloc<num_regs>();
    float d[B_WG_M/WGMMA_M][WGMMA_N/16][8];
    --wg_idx;
    for (int i = 0; i < QSIZE; ++i) {
        // >> only thread 0 of each consumer arrives
        if (tid == 0) arrive(&empty[i], 1);
    }
    int p = 0;
    int qidx = 0;
    int num_block_m, num_block_n;
    while (schedule.next(num_block_m, num_block_n)) {
        memset(d, 0, sizeof(d));
        for (int block_k_iter = 0; block_k_iter < num_blocks_k; ++block_k_iter, ++qidx) {
            if (qidx == QSIZE) {qidx = 0; p ^= 1; };
            wait(&full[qidx], p);
            warpgroup_arrive();
            #pragma unroll
            for (int m_it = 0; m_it < B_WG_M/WGMMA_M; ++m_it) {
                bf16 *wgmma_sA = sA + qidx*BK*BM + 64*(m_it + wg_idx*B_WG_M/WGMMA_M)*WGMMA_M;
                bf16 *wgmma_sB = sB + qidx*BK*BN;
                #pragma unroll
                for (int bk = 0; bk < BK; bk += 64) {
                    #pragma unroll
                    for (int k_it = 0; k_it < 64/WGMMA_K; ++k_it) {
                        wgmma<WGMMA_N, 1, 1, 1, 0, 0>(d[m_it], &wgmma_sA[k_it*WGMMA_K], &wgmma_sB[k_it*WGMMA_K]);
                    }
                    wgmma_sA += 64*BM;
                    wgmma_sB += 64*BN;
                }
            }
            warpgroup_commit_batch();
            warpgroup_wait<0>();
            if (tid == 0) arrive(&empty[qidx], 1);
        }
```

The article calls this a 10% boost, to 704 TFLOP/s, 98% of cuBLAS. From 660 it is 6.7%.

## 11. Kernel 8: thread block clusters

### 11.1 Clusters

A *cluster* is a group of blocks that are guaranteed to run at the same time on different SMs, can wait for one another, and can read and write one another's shared memory. Kernel 8 declares clusters of two. The code in this section is quoted from `matmul_11.cuh`, where these parts do the same as in `matmul_8.cuh`:

[`matmul_11.cuh`, lines 343–344](https://github.com/pranjalssh/fast.cu/blob/2dfe5e26aecfd9e5f27bf9d5837deea01acda24b/h100/matmul/matmul_11.cuh#L343-L344).

```cpp
template<int BM, int BN, int BK, int NUM_THREADS, int QSIZE, int NUM_SM, int CLUSTER_M, int CLUSTER_N>
__global__  __launch_bounds__(NUM_THREADS) void  __cluster_dims__(CLUSTER_M * CLUSTER_N, 1, 1) matmulKernel11(int M, int N, int K, const __grid_constant__ CUtensorMap tensorMapC, const __grid_constant__ CUtensorMap tensorMapA, const __grid_constant__ CUtensorMap tensorMapB, int* dspace) {
```

### 11.2 TMA multicast

Two tiles of C stacked along M need different chunks of A but the same chunk of B. With *multicast*, one TMA copy delivers the B chunk to the shared memory of both blocks at once, so L2 serves it once instead of twice.

![Two CTAs stacked along M: each loads its own A chunk, and rank 0 multicasts the shared B chunk to both](pranjal-h100/cluster-multicast.svg)

The copy is the same TMA instruction with `.multicast::cluster` and a bit mask of the blocks to deliver to:

[`matmul_11.cuh`, lines 288–301](https://github.com/pranjalssh/fast.cu/blob/2dfe5e26aecfd9e5f27bf9d5837deea01acda24b/h100/matmul/matmul_11.cuh#L288-L301).

```cpp
__device__ static inline void load_async_multicast(bf16 *dst, void const* src_tma_map, uint64_t* bar, int global_col_idx, int global_row_idx, uint16_t cluster_mask) {
    uint64_t tma_ptr  = reinterpret_cast<uint64_t>(src_tma_map);
    uint32_t mbar_ptr = static_cast<uint32_t>(__cvta_generic_to_shared(bar));
    uint32_t dst_ptr  = static_cast<uint32_t>(__cvta_generic_to_shared(dst));

    asm volatile (
        "cp.async.bulk.tensor.3d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.multicast::cluster"
        " [%0], [%1, {%3, %4, %5}], [%2], %6;"
        :
        : "r"(dst_ptr), "l"(tma_ptr), "r"(mbar_ptr),
        "n"(0), "r"(global_row_idx), "r"(global_col_idx/64), "h"(cluster_mask)
        : "memory"
    );
}
```

Because one block now writes into the other's shared memory, the `empty` barriers are cluster-wide. A stage may be overwritten only when the consumers of both blocks are done with it, so each block's `empty[i]` counts $2 \cdot 2 = 4$ arrivals, and `mapa` turns a local barrier address into the other block's:

[`matmul_11.cuh`, lines 275–286](https://github.com/pranjalssh/fast.cu/blob/2dfe5e26aecfd9e5f27bf9d5837deea01acda24b/h100/matmul/matmul_11.cuh#L275-L286).

```cpp
__device__ void arrive_cluster(uint64_t* bar, uint32_t cta_id, uint32_t count=1) {
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(bar));
    // Call arrive on barrier stored in SM number `cta_id`
    // Use mapa.shared instruction to access other SM's barrier.
    asm volatile(
        "{\n"
        ".reg .b32 remAddr32;\n"
        "mapa.shared::cluster.u32  remAddr32, %0, %1;\n"
        "mbarrier.arrive.shared::cluster.b64  _, [remAddr32], %2;\n"
        "}"
        :: "r"(smem_addr), "r"(cta_id), "r"(count));
}
```

[`matmul_11.cuh`, lines 367–374](https://github.com/pranjalssh/fast.cu/blob/2dfe5e26aecfd9e5f27bf9d5837deea01acda24b/h100/matmul/matmul_11.cuh#L367-L374). Comments marked `>>` are added here.

```cpp
if (threadIdx.x == 0) {
    for (int i = 0; i < QSIZE; ++i) {
        init_barrier(&full[i], 0, 1);
        // >> 2 consumers × 2 CTAs
        init_barrier(&empty[i], 0, num_consumers*CLUSTERS);
    }
}
// >> every CTA's barriers exist before anyone arrives on them remotely
asm volatile("barrier.cluster.arrive;\n" : :);
asm volatile("barrier.cluster.wait;\n" : :);
```

The producer of rank 0 issues the B copy, and each producer issues its own A copy. Both producers still tell their own `full` barrier to expect A and B:

[`matmul_11.cuh`, lines 399–419](https://github.com/pranjalssh/fast.cu/blob/2dfe5e26aecfd9e5f27bf9d5837deea01acda24b/h100/matmul/matmul_11.cuh#L399-L419). Comments marked `>>` are added here.

```cpp
for (int block_k_iter = 0; block_k_iter < num_blocks_k; ++block_k_iter, ++qidx) {
    if (qidx == QSIZE) { qidx = 0; p ^= 1;}
    wait(&empty[qidx], p);

    // >> A and B bytes, in both CTAs: the multicast B counts on each
    expect_bytes(&full[qidx], (BK*BN+BK*BM)*sizeof(bf16));
    if constexpr (CLUSTER_N > 1) {
        uint32_t mask = ((1 << CLUSTER_N) - 1) << (rank_m * CLUSTER_N);
        if (rank_n == 0) {
            load_async_multicast(&sA[qidx*BK*BM], &tensorMapA, &full[qidx], block_k_iter*BK, num_block_m*BM, mask);
        }
    } else {
        load_async(&sA[qidx*BK*BM], &tensorMapA, &full[qidx], block_k_iter*BK, num_block_m*BM);
    }

    // >> CLUSTER_M = 2: B is shared down M
    if constexpr (CLUSTER_M > 1) {
        if (rank_m == 0) {
            // >> mask 0b11: deliver to ranks 0 and 1
            load_async_multicast(&sB[qidx*BK*BN], &tensorMapB, &full[qidx], block_k_iter*BK, num_block_n*BN, col_mask << rank_n);
        }
    } else {
        load_async(&sB[qidx*BK*BN], &tensorMapB, &full[qidx], block_k_iter*BK, num_block_n*BN);
    }
```

With pairs of blocks stacked along M this reaches 734 TFLOP/s, 102% of cuBLAS. Pairs along M worked best, which the article puts down to evening out the $128 \times 256$ tile: the pair covers $256 \times 256$. A pair side by side would share A in place of B, and a 2 × 2 cluster would share both. The article gives no figures for those, only that larger clusters were much slower, probably because synchronising more SMs costs more.

## 12. Kernel 9: micro-optimisations

Three small changes:

- **Store order.** Writes that follow one another go to nearby addresses.
- **A cache hint.** `__stwt` writes C with a *write-through* hint, so that C doesn't push A and B out of the caches.
- **No zeroing.** The first `wgmma` of each tile is told not to add the old value of D, so D doesn't need clearing between tiles.

[`matmul_9.cuh`, lines 545–559](https://github.com/pranjalssh/fast.cu/blob/2dfe5e26aecfd9e5f27bf9d5837deea01acda24b/h100/matmul/matmul_9.cuh#L545-L559). Comments marked `>>` are added here.

```cpp
int col = w + 2*(tid % 4);
#define IDX(i, j) ((j)*M + ((i) + yo))
// >> __stwt: store, writing through rather than keeping the line
#define ST(i, j, v) __stwt(&block_C[IDX(i, j)], v);

// >> row + 8 first, then row: consecutive stores land in neighbouring columns
ST(row+8, col, d[m_it][w/16][2]);
ST(row, col, d[m_it][w/16][0]);

ST(row+8, col+1, d[m_it][w/16][3]);
ST(row, col+1, d[m_it][w/16][1]);

ST(row+8, col+8, d[m_it][w/16][6]);
ST(row, col+8, d[m_it][w/16][4]);

ST(row+8, col+9, d[m_it][w/16][7]);
ST(row, col+9, d[m_it][w/16][5]);
```

[`matmul_9.cuh`, line 483](https://github.com/pranjalssh/fast.cu/blob/2dfe5e26aecfd9e5f27bf9d5837deea01acda24b/h100/matmul/matmul_9.cuh#L483).

```cpp
wgmma<WGMMA_N, 0, 1, 1, 0, 0>(d[m_it], &wgmma_sA[0], &wgmma_sB[0]);
```

Together: 734 to 747 TFLOP/s.

## 13. Kernel 10: asynchronous stores

Instead of writing C straight from registers, the consumers write their tile into shared memory and one thread hands it to TMA, which stores it while the consumers move on. The cost is shared memory that the input stages can no longer use, so it wasn't obvious beforehand that this would pay. The code is again from `matmul_11.cuh`. Kernel 10 differs here only in the number of its named barrier.

![C goes from registers to shared memory and out with a TMA store, while the consumers already work on the next tile](pranjal-h100/async-store.svg)

[`matmul_11.cuh`, lines 492–530](https://github.com/pranjalssh/fast.cu/blob/2dfe5e26aecfd9e5f27bf9d5837deea01acda24b/h100/matmul/matmul_11.cuh#L492-L530). Comments marked `>>` are added here.

```cpp
// >> thread 128 waits here until its previous store is complete; the other 255 have nothing to wait for
asm volatile("cp.async.bulk.wait_group 0;");

int lane = tid % 32, warp = tid / 32;
int row = warp*16 + lane / 4;

// >> each consumer writes its 64 rows of the tile
bf16* block_sC = sC + wg_idx*B_WG_M*BN;
#pragma unroll
for (int m_it = 0; m_it < B_WG_M/WGMMA_M; ++m_it) {
    int yo = m_it*WGMMA_M;
    #pragma unroll
    for (int w = 0; w < WGMMA_N; w+=16) {
        int col = w + 2*(tid % 4);
        // >> sC is column-major with 64 rows per consumer, the layout the C tensor map expects
        #define ST(i, j, v) block_sC[(j)*B_WG_M + (i) + yo] = v

        ST(row, col, d[m_it][w/16][0]);
        ST(row+8, col, d[m_it][w/16][2]);


        ST(row, col+1, d[m_it][w/16][1]);
        ST(row+8, col+1, d[m_it][w/16][3]);


        ST(row, col+8, d[m_it][w/16][4]);
        ST(row+8, col+8, d[m_it][w/16][6]);


        ST(row, col+9, d[m_it][w/16][5]);
        ST(row+8, col+9, d[m_it][w/16][7]);

        #undef ST
    }
}
// Wait for all 256 consumer threads to reach here
// >> both consumers are done writing
asm volatile("bar.sync 1, 256;\n");

if (threadIdx.x == 128) {
    // >> one thread issues the store of the whole 128 × 256 tile
    store_async(&tensorMapC, (bf16*)&sC[0], num_block_m*BM, num_block_n*BN);
    asm volatile("cp.async.bulk.commit_group;");
}
```

That is about 2% more, 758 TFLOP/s.

:::{admonition} Going further
:class: my-more

Two details of this store are looser than the PTX rules. `cp.async.bulk.wait_group` waits only for the bulk groups of the thread that runs it, and only thread 128 commits one. So the other 255 consumer threads don't actually wait before writing `sC` again. For thread 128 the wait is stricter than it needs to be: without `.read` it lasts until the whole store is complete, not just until TMA has finished reading `sC`. And PTX asks for `fence.proxy.async.shared::cta` between ordinary writes to shared memory and a TMA store that reads them; the code has only `bar.sync`. What covers for this in practice is time: the next tile's 64 K steps lie between two stores. Nothing in the code enforces it. CUTLASS puts a proxy fence before every TMA store, as in the {doc}`Colfax TMA article <colfax/tma>`. [The page beside NVIDIA's version](pranjal-h100/cute-dsl.md#10-what-matmul_11-leaves-out-and-what-covers-it) adds the missing lines and tests them in a simulator.
:::

## 14. Kernel 11: Hilbert curves

In kernel 10 the groups of tiles still run in a fixed order, and two groups that follow one another don't always share rows or columns. The article shows how swapping two of them would fix that. Kernel 11 goes further and orders all the tiles along a *Hilbert curve* over the grid of cluster tiles. Neighbours on the curve are always neighbours in the grid, and any stretch of the curve covers a compact patch. The host walks the curve and deals the tiles to the 64 clusters in turn, so clusters that keep pace work on a short stretch of it.

![An 8 × 8 Hilbert curve: each quarter fills a 4 × 4 square before moving on](pranjal-h100/hilbert.svg)

[`matmul_11.cuh`, lines 535–598](https://github.com/pranjalssh/fast.cu/blob/2dfe5e26aecfd9e5f27bf9d5837deea01acda24b/h100/matmul/matmul_11.cuh#L535-L598). Comments marked `>>` are added here.

```cpp
// Rotate/flip quadrant appropriately
void rot(int n, int& x, int& y, int rx, int ry) {
    if (ry == 0) {
        if (rx == 1) {
            x = n-1 - x;
            y = n-1 - y;
        }
        // Swap x and y
        int t = x;
        x = y;
        y = t;
    }
}

// Convert distance along curve to (x,y) point
void d2xy(int n, int d, int& x, int& y) {
    int rx, ry, s, t = d;
    x = y = 0;
    // >> one level of the curve per bit of the distance d
    for (s = 1; s < n; s *= 2) {
        rx = 1 & (t/2);
        ry = 1 & (t ^ rx);
        rot(s, x, y, rx, ry);
        x += s * rx;
        y += s * ry;
        t /= 4;
    }
}

void createHilbert(int M, int N, int CORES, int *space) {
    int dim = (1 << (32 - __builtin_clz(max(M, N) - 1)));
    int core = 0;
    std::vector<std::string> v(dim, std::string(dim, '.'));
    memset(space, -1, sizeof(int)*CORES*SPACE_LEN);
    int FCORES = 64;
    int total = 0;
    std::vector<std::vector<int>> pos(CORES, std::vector<int>());
    // >> walk the whole curve, keeping the points inside the grid
    for (int i = 0; i < dim*dim; ++i) {
        int x, y;
        d2xy(dim, i, x, y);
        if (x < M && y < N) {
            assert(loc < SPACE_LEN);
            assert(v[x][y] == '.');
            v[x][y] = '*';
            ++total;
            // >> tile (x, y) goes to the next cluster in turn
            pos[core].push_back((x << 16) | y);
            ++core;
            if (core == FCORES) {core = 0;}
        }
    }
    core = FCORES;
    // >> balance the lists if there are more clusters than 64
    for (int i = 0; i < FCORES; ++i) {
        if (pos.back().size() >= pos[0].size()-1) break;
        pos[core].push_back(pos[i].back());
        pos[i].pop_back();
        ++core;
        if (core == CORES) {core = FCORES;}
    }
    for (int i = 0; i < CORES; ++i) {
        for (int j = 0; j < pos[i].size(); ++j) {
            space[i*SPACE_LEN + j] = pos[i][j];
        }
    }
    assert(total == M*N);
}
```

The lists go to the GPU once, and each cluster copies its own into shared memory and reads it in order:

[`matmul_11.cuh`, lines 309–332](https://github.com/pranjalssh/fast.cu/blob/2dfe5e26aecfd9e5f27bf9d5837deea01acda24b/h100/matmul/matmul_11.cuh#L309-L332).

```cpp
template<int NUM_SM, int BM, int BN, int TM, int TN>
struct Schedule<2, NUM_SM, BM, BN, TM, TN> {
    int it;
    int *space;

    __device__ __forceinline__ Schedule(int M, int N, int block, int *_space) {
        it = 0;
        space = _space;
    }

    __device__ __forceinline__ bool next(int &block_m, int& block_n) {
        if (it >= SPACE_LEN) {
            return false;
        }
        int now = space[it];
        if (now == -1) {
            return false;
        }
        block_m = now >> 16;
        block_n = (now & ((1<<16)-1));
        ++it;
        return true;
    }
};
```

[`matmul_11.cuh`, lines 600–622](https://github.com/pranjalssh/fast.cu/blob/2dfe5e26aecfd9e5f27bf9d5837deea01acda24b/h100/matmul/matmul_11.cuh#L600-L622). Comments marked `>>` are added here.

```cpp
void runKernel11(int M, int N, int K, bf16 *A, bf16 *B, bf16 *C, int *DB) {
    constexpr int BM = 128;
    constexpr int BN = 256;
    constexpr int BK = 64;
    constexpr int NUM_THREADS = 128*3;
    constexpr int QSIZE = 3;
    constexpr int CLUSTER_M = 2;
    constexpr int CLUSTER_N = 1;
    constexpr int NUM_SM = 128;
    static_assert(NUM_SM % (CLUSTER_M*CLUSTER_N) == 0);

    if (_prev_m != M) {
        d_tma_map_A = create_tensor_map<BM, BK>(A, M, K);
        d_tma_map_B = create_tensor_map<BN, BK>(B, N, K);
        d_tma_map_C = create_tensor_map<BN, BM, false>(C, N, M);
        _prev_m = M;
        _prev_n = N;
        _prev_k = K;
        int *space;
        space = (int*)malloc(sizeof(int)*NUM_SM*SPACE_LEN);
        // >> 4096 / 256 = 16 by 4096 / 256 = 16 cluster tiles, 64 clusters
        createHilbert(CEIL_DIV(M, BM*CLUSTER_M), CEIL_DIV(N, BN*CLUSTER_N), NUM_SM/CLUSTER_M/CLUSTER_N, space);
        cudaCheck(cudaMalloc((void **)&_dspace, sizeof(int)*NUM_SM*SPACE_LEN));
        cudaCheck(cudaMemcpy(_dspace, space, sizeof(int)*NUM_SM*SPACE_LEN, cudaMemcpyHostToDevice));
```

That is 764 TFLOP/s, about 1% more, and 107% of cuBLAS.

:::{admonition} Going further
:class: my-more

The repository also has a `matmul_12.cuh`, not in the article. It writes C to shared memory with `stmatrix`, which stores a whole $8 \times 8$ BF16 fragment per instruction in the layout that `wgmma` leaves it in, pads each consumer's part of `sC` by 8 elements against bank conflicts, and lets each consumer issue its own TMA store.
:::

## 15. Conclusion

Against cuBLAS, the final kernel is 2% faster at $N = 512$, 17% at 1024, 7 to 8% at 2048 and 4096, and 1.5% at 8192. It doesn't win everywhere: across the whole range of sizes it is sometimes slower. Small matrices are limited by memory, so there is little to gain. Very large ones are limited by power: at 700 W the H100 can't run all its Tensor Cores flat out. What L2 draws, the Tensor Cores can't have, so settings that move power from one to the other might lift both kernels. The article believes that extensive autotuning could bring it level with cuBLAS.

Its reading list is short: the lectures *Programming Massively Parallel Processors*, Boehm's blog, the GPU MODE Discord, NVIDIA's Hopper whitepaper, the CUTLASS documentation and the FlashAttention-3 paper.

## 16. Appendix: Tensor Core instructions

### 16.1 The instruction

`wgmma` takes D as a list of registers and A and B as descriptors. `m64n16k16` lists 8 registers per thread, and larger $n$ lists more, $n/2$ in all: 128 for `m64n256k16`.

[`matmul_11.cuh`, lines 57–102](https://github.com/pranjalssh/fast.cu/blob/2dfe5e26aecfd9e5f27bf9d5837deea01acda24b/h100/matmul/matmul_11.cuh#L57-L102). Comments marked `>>` are added here.

```cpp
template<int ScaleD, int ScaleA, int ScaleB, int TransA, int TransB>
__device__ __forceinline__ void wgmma256(float d[16][8], bf16* sA, bf16* sB) {
    uint64_t desc_a = make_smem_desc(&sA[0]);
    uint64_t desc_b = make_smem_desc(&sB[0]);
    asm volatile(
        "{\n"
        // >> m64n256k16: 128 FP32 registers per thread for D
        "wgmma.mma_async.sync.aligned.m64n256k16.f32.bf16.bf16 "
        "{%0,   %1,   %2,   %3,   %4,   %5,   %6,   %7,   "
        " %8,   %9,   %10,  %11,  %12,  %13,  %14,  %15,  "
        " %16,  %17,  %18,  %19,  %20,  %21,  %22,  %23,  "
        " %24,  %25,  %26,  %27,  %28,  %29,  %30,  %31,  "
        " %32,  %33,  %34,  %35,  %36,  %37,  %38,  %39,  "
        " %40,  %41,  %42,  %43,  %44,  %45,  %46,  %47,  "
        " %48,  %49,  %50,  %51,  %52,  %53,  %54,  %55,  "
        " %56,  %57,  %58,  %59,  %60,  %61,  %62,  %63,  "
        " %64,  %65,  %66,  %67,  %68,  %69,  %70,  %71,  "
        " %72,  %73,  %74,  %75,  %76,  %77,  %78,  %79,  "
        " %80,  %81,  %82,  %83,  %84,  %85,  %86,  %87,  "
        " %88,  %89,  %90,  %91,  %92,  %93,  %94,  %95,  "
        " %96,  %97,  %98,  %99,  %100, %101, %102, %103,  "
        " %104, %105, %106, %107, %108, %109, %110, %111,  "
        " %112, %113, %114, %115, %116, %117, %118, %119,  "
        " %120, %121, %122, %123, %124, %125, %126, %127},"
        " %128,"
        " %129,"
        " %130,    %131,  %132,  %133,  %134;\n"
        "}\n"
        :   "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[0][4]), "+f"(d[0][5]), "+f"(d[0][6]), "+f"(d[0][7]),
            "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]), "+f"(d[1][4]), "+f"(d[1][5]), "+f"(d[1][6]), "+f"(d[1][7]),
            "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]), "+f"(d[2][4]), "+f"(d[2][5]), "+f"(d[2][6]), "+f"(d[2][7]),
            "+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3]), "+f"(d[3][4]), "+f"(d[3][5]), "+f"(d[3][6]), "+f"(d[3][7]),
            "+f"(d[4][0]), "+f"(d[4][1]), "+f"(d[4][2]), "+f"(d[4][3]), "+f"(d[4][4]), "+f"(d[4][5]), "+f"(d[4][6]), "+f"(d[4][7]),
            "+f"(d[5][0]), "+f"(d[5][1]), "+f"(d[5][2]), "+f"(d[5][3]), "+f"(d[5][4]), "+f"(d[5][5]), "+f"(d[5][6]), "+f"(d[5][7]),
            "+f"(d[6][0]), "+f"(d[6][1]), "+f"(d[6][2]), "+f"(d[6][3]), "+f"(d[6][4]), "+f"(d[6][5]), "+f"(d[6][6]), "+f"(d[6][7]),
            "+f"(d[7][0]), "+f"(d[7][1]), "+f"(d[7][2]), "+f"(d[7][3]), "+f"(d[7][4]), "+f"(d[7][5]), "+f"(d[7][6]), "+f"(d[7][7]),
            "+f"(d[8][0]), "+f"(d[8][1]), "+f"(d[8][2]), "+f"(d[8][3]), "+f"(d[8][4]), "+f"(d[8][5]), "+f"(d[8][6]), "+f"(d[8][7]),
            "+f"(d[9][0]), "+f"(d[9][1]), "+f"(d[9][2]), "+f"(d[9][3]), "+f"(d[9][4]), "+f"(d[9][5]), "+f"(d[9][6]), "+f"(d[9][7]),
            "+f"(d[10][0]), "+f"(d[10][1]), "+f"(d[10][2]), "+f"(d[10][3]), "+f"(d[10][4]), "+f"(d[10][5]), "+f"(d[10][6]), "+f"(d[10][7]),
            "+f"(d[11][0]), "+f"(d[11][1]), "+f"(d[11][2]), "+f"(d[11][3]), "+f"(d[11][4]), "+f"(d[11][5]), "+f"(d[11][6]), "+f"(d[11][7]),
            "+f"(d[12][0]), "+f"(d[12][1]), "+f"(d[12][2]), "+f"(d[12][3]), "+f"(d[12][4]), "+f"(d[12][5]), "+f"(d[12][6]), "+f"(d[12][7]),
            "+f"(d[13][0]), "+f"(d[13][1]), "+f"(d[13][2]), "+f"(d[13][3]), "+f"(d[13][4]), "+f"(d[13][5]), "+f"(d[13][6]), "+f"(d[13][7]),
            "+f"(d[14][0]), "+f"(d[14][1]), "+f"(d[14][2]), "+f"(d[14][3]), "+f"(d[14][4]), "+f"(d[14][5]), "+f"(d[14][6]), "+f"(d[14][7]),
            "+f"(d[15][0]), "+f"(d[15][1]), "+f"(d[15][2]), "+f"(d[15][3]), "+f"(d[15][4]), "+f"(d[15][5]), "+f"(d[15][6]), "+f"(d[15][7])
        // >> the descriptors, then ScaleD (add to D or not), the signs of A and B, and whether each is transposed
        : "l"(desc_a), "l"(desc_b), "n"(int32_t(ScaleD)), "n"(int32_t(ScaleA)),
            "n"(int32_t(ScaleB)), "n"(int32_t(TransA)), "n"(int32_t(TransB)));
}
```

### 16.2 Batching wgmma

Because `wgmma` is asynchronous, a warpgroup issues a batch and waits once for all of it: `wgmma.fence` before the batch, `wgmma.commit_group` after it, and `wgmma.wait_group 0` to wait.

[`matmul_11.cuh`, lines 20–30](https://github.com/pranjalssh/fast.cu/blob/2dfe5e26aecfd9e5f27bf9d5837deea01acda24b/h100/matmul/matmul_11.cuh#L20-L30).

```cpp
__device__ void warpgroup_arrive() {
    asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
}

__device__ void warpgroup_commit_batch() {
    asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
}

__device__ void warpgroup_wait() {
    asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
}
```

## Licence

The code above is from [fast.cu](https://github.com/pranjalssh/fast.cu), copyright (c) 2024 Pranjal Shankhdhar, used under its [MIT licence](https://github.com/VerySmallBrain/llm-systems/blob/main/LICENSE-fast-cu).
