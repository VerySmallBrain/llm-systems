# Simon Boehm: from naive to warptiling

:::{admonition} Overview
:class: overview

- Ten steps take a single-precision matrix multiplication on an RTX A6000 from about 1% of cuBLAS to about 94%, using only CUDA cores and no Tensor Cores.
- Almost every step does the same thing in a new way: it makes each value fetched from a slower memory serve more multiply-adds before it is thrown away.
- The steps go from global memory to shared memory (kernels 2 and 3), then from shared memory to registers (kernels 4 to 6), then into the warp (kernel 10).
:::

This page follows the structure of Simon Boehm's [How to Optimize a CUDA Matmul Kernel for cuBLAS-like Performance: a Worklog](https://siboehm.com/articles/22/CUDA-MMM) (December 2022), in new words. The code is from his repository [SGEMM_CUDA](https://github.com/siboehm/SGEMM_CUDA/tree/5a7dcc513d951ba764d51bc9d587b3163f3a894d) at commit `5a7dcc5`, quoted under its MIT licence. The kernel numbers on this page are the file numbers in that repository, which are also the article's. The diagrams are drawn for this page.

**The running example.** Unless a section says otherwise:

| | Value |
|---|---|
| Operation | $C \leftarrow \alpha AB + \beta C$, FP32, row-major |
| Shapes | $A$ is $M \times K$, $B$ is $K \times N$, $C$ is $M \times N$ |
| Size | $M = N = K = 4092$ in the article's arithmetic, 4096 in its benchmarks |
| GPU | RTX A6000 (Ampere, 84 SMs) |

## 1. Introduction and the results

The aim is to learn what makes a GPU kernel fast, not to replace cuBLAS. So the kernels stay in plain CUDA and FP32, and they leave out the Tensor Cores. With TF32 or BF16 inputs cuBLAS would use Tensor Cores and run two and a half to three and a half times faster, which is a different problem.

The article's results at size 4096 on the A6000:

| Kernel | GFLOP/s | Share of cuBLAS |
|---|---|---|
| 1: Naive | 309.0 | 1.3% |
| 2: Global memory coalescing | 1,986.5 | 8.5% |
| 3: Shared memory caching | 2,980.3 | 12.8% |
| 4: 1D blocktiling | 8,474.7 | 36.5% |
| 5: 2D blocktiling | 15,971.7 | 68.7% |
| 6: Vectorized memory access | 18,237.3 | 78.4% |
| 9: Autotuning | 19,721.0 | 84.8% |
| 10: Warptiling | 21,779.3 | 93.7% |
| 0: cuBLAS | 23,249.6 | 100% |

Kernels 7 and 8 are tried in section 9 and dropped, and kernels 11 and 12 come after the article.

## 2. Kernel 1: one thread per output

### 2.1 The CUDA model in brief

A kernel is launched as a grid of blocks, and each block is a group of up to 1,024 threads. Every block runs on one SM, and the threads of a block can share that SM's shared memory. Each thread finds its own place from `blockIdx` and `threadIdx`. The simplest plan gives every entry of $C$ its own thread.

### 2.2 The code

The launch makes 32 × 32 blocks and enough of them to cover $C$:

[`runner.cu`, lines 152–157](https://github.com/siboehm/SGEMM_CUDA/blob/5a7dcc513d951ba764d51bc9d587b3163f3a894d/src/runner.cu#L152-L157).

```cpp
void run_sgemm_naive(int M, int N, int K, float alpha, float *A, float *B,
                     float beta, float *C) {
  dim3 gridDim(CEIL_DIV(M, 32), CEIL_DIV(N, 32));
  dim3 blockDim(32, 32);
  sgemm_naive<<<gridDim, blockDim>>>(M, N, K, alpha, A, B, beta, C);
}
```

Each thread computes one dot product of length $K$:

[`1_naive.cuh`, lines 15–29](https://github.com/siboehm/SGEMM_CUDA/blob/5a7dcc513d951ba764d51bc9d587b3163f3a894d/src/kernels/1_naive.cuh#L15-L29). Comments marked `>>` are added here.

```cpp
__global__ void sgemm_naive(int M, int N, int K, float alpha, const float *A,
                            const float *B, float beta, float *C) {
  // >> x picks the row of C, so it changes from one thread to the next
  const uint x = blockIdx.x * blockDim.x + threadIdx.x;
  // >> y picks the column of C
  const uint y = blockIdx.y * blockDim.y + threadIdx.y;

  // if statement is necessary to make things work under tile quantization
  // >> threads past the edge of C do nothing
  if (x < M && y < N) {
    float tmp = 0.0;
    for (int i = 0; i < K; ++i) {
      tmp += A[x * K + i] * B[i * N + y];
    }
    // C = α*(A@B)+β*C
    C[x * N + y] = alpha * tmp + beta * C[x * N + y];
  }
}
```

When $M$ or $N$ isn't a multiple of 32, the last blocks stick out past the matrix. The article calls this *tile quantization*: those threads still run, and the `if` stops them writing outside $C$.

![Each thread reads one row of A and one column of B and writes one entry of C](boehm/naive-access.svg)

### 2.3 How fast it could be

The article works out the floor for $M = N = K = 4092$:

| | Amount | Time on the A6000 |
|---|---|---|
| Work | $2 \cdot 4092^3 + 4092^2 \approx 137$ GFLOP | about 4.5 ms at 30 TFLOP/s |
| Smallest possible reads | $3 \cdot 4092^2 \cdot 4$ B $\approx 201$ MB | |
| Smallest possible writes | $4092^2 \cdot 4$ B $\approx 67$ MB | |
| Smallest possible traffic | about 268 MB | about 0.34 ms at 768 GB/s |

The extra $4092^2$ FLOPs are for the $\beta C$ term. So a good kernel should be limited by arithmetic, not by memory, and the target is roughly 4.5 ms. Kernel 1 takes about half a second, roughly 300 GFLOP/s.

It is that slow because, without any reuse, every thread reads $2 \cdot 4092$ floats and the grid as a whole moves about 548 GB. Caches catch some of it, but the access pattern below wastes most of the rest.

:::{admonition} Going further
:class: my-more

The 0.44 ms that the article quotes for Tensor Cores is the same 137 GFLOP at the A6000's Tensor Core rate. It shows how far the FP32 path is from the chip's peak, even when it reaches cuBLAS.
:::

## 3. Kernel 2: global memory coalescing

### 3.1 Warps, and what a warp reads

The 32 threads with neighbouring `threadIdx` values form a *warp*, which is the unit that is scheduled and executed. In a 2D block, the thread number is `threadIdx.x + blockDim.x * threadIdx.y`, so `threadIdx.x` changes fastest within a warp. An A6000 SM has four warp schedulers.

When the 32 threads of a warp load addresses that sit next to each other, the hardware merges them into a few large transactions of 32, 64 or 128 bytes. That merging is *coalescing*. 32 neighbouring floats are 128 bytes, which one transaction can serve. The addresses don't need to be in thread order, only close together.

In kernel 1, neighbouring threads have neighbouring `x`, which is the row. So a warp reads 32 different rows of A, each $K$ floats from the next, and writes 32 entries of C that are $N$ floats apart. Nothing can be merged.

### 3.2 The change

Kernel 2 keeps everything except the mapping from thread to output. The block becomes one-dimensional with 1,024 threads, and the thread number is split into a row and a column so that neighbouring threads get neighbouring columns:

[`2_kernel_global_mem_coalesce.cuh`, lines 9–24](https://github.com/siboehm/SGEMM_CUDA/blob/5a7dcc513d951ba764d51bc9d587b3163f3a894d/src/kernels/2_kernel_global_mem_coalesce.cuh#L9-L24). Comments marked `>>` are added here.

```cpp
template <const uint BLOCKSIZE>
__global__ void sgemm_global_mem_coalesce(int M, int N, int K, float alpha,
                                          const float *A, const float *B,
                                          float beta, float *C) {
  // >> threads 0 to 31 share a row
  const int cRow = blockIdx.x * BLOCKSIZE + (threadIdx.x / BLOCKSIZE);
  // >> and take 32 neighbouring columns
  const int cCol = blockIdx.y * BLOCKSIZE + (threadIdx.x % BLOCKSIZE);

  // if statement is necessary to make things work under tile quantization
  if (cRow < M && cCol < N) {
    float tmp = 0.0;
    for (int i = 0; i < K; ++i) {
      tmp += A[cRow * K + i] * B[i * N + cCol];
    }
    C[cRow * N + cCol] = alpha * tmp + beta * C[cRow * N + cCol];
  }
}
```

![In kernel 1 a warp owns a column of C, and in kernel 2 it owns a row](boehm/coalescing.svg)

Now a warp shares one row of A, which is a single value per step that every thread reads, and it reads 32 neighbouring floats of B and writes 32 neighbouring floats of C. Memory throughput goes from about 15 GB/s to about 110 GB/s, and the kernel from about 300 to about 2,000 GFLOP/s.

The compiled machine code (SASS) is the same as kernel 1's apart from the index arithmetic. Coalescing happens in the hardware while the program runs, so the speedup is invisible in the instructions.

## 4. Kernel 3: shared memory cache-blocking

### 4.1 Shared memory

Each SM has a block of on-chip shared memory. On the A6000 that is 100 KB per SM (102,400 bytes in the occupancy table below), of which one block may use 48 KB, and it shares its space with the L1 cache. Shared memory is much faster than global memory: the article quotes about 12,080 GiB/s against 750 GiB/s for a Volta GPU, the only figures it could find.

### 4.2 The change

A block now computes a 32 × 32 tile of C. It walks along K in chunks of 32. At each step every thread copies one float of A and one of B into shared memory, the block waits, and then every thread adds 32 products from shared memory to its result. Each value of A and B is read from global memory once per block instead of 32 times.

![The block's strip of A and strip of B are read chunk by chunk along K](boehm/smem-blocking.svg)

[`3_kernel_shared_mem_blocking.cuh`, lines 11–57](https://github.com/siboehm/SGEMM_CUDA/blob/5a7dcc513d951ba764d51bc9d587b3163f3a894d/src/kernels/3_kernel_shared_mem_blocking.cuh#L11-L57). Comments marked `>>` are added here.

```cpp
template <const int BLOCKSIZE>
__global__ void sgemm_shared_mem_block(int M, int N, int K, float alpha,
                                       const float *A, const float *B,
                                       float beta, float *C) {
  // the output block that we want to compute in this threadblock
  const uint cRow = blockIdx.x;
  const uint cCol = blockIdx.y;

  // allocate buffer for current block in fast shared mem
  // shared mem is shared between all threads in a block
  __shared__ float As[BLOCKSIZE * BLOCKSIZE];
  __shared__ float Bs[BLOCKSIZE * BLOCKSIZE];

  // the inner row & col that we're accessing in this thread
  // >> consecutive threads take consecutive columns, so the loads below are coalesced
  const uint threadCol = threadIdx.x % BLOCKSIZE;
  const uint threadRow = threadIdx.x / BLOCKSIZE;

  // advance pointers to the starting positions
  A += cRow * BLOCKSIZE * K;                    // row=cRow, col=0
  B += cCol * BLOCKSIZE;                        // row=0, col=cCol
  C += cRow * BLOCKSIZE * N + cCol * BLOCKSIZE; // row=cRow, col=cCol

  float tmp = 0.0;
  for (int bkIdx = 0; bkIdx < K; bkIdx += BLOCKSIZE) {
    // Have each thread load one of the elements in A & B
    // Make the threadCol (=threadIdx.x) the consecutive index
    // to allow global memory access coalescing
    // >> each thread loads one float of the A chunk and one of the B chunk
    As[threadRow * BLOCKSIZE + threadCol] = A[threadRow * K + threadCol];
    Bs[threadRow * BLOCKSIZE + threadCol] = B[threadRow * N + threadCol];

    // block threads in this block until cache is fully populated
    // >> wait until the whole chunk is in shared memory
    __syncthreads();
    A += BLOCKSIZE;
    B += BLOCKSIZE * N;

    // execute the dotproduct on the currently cached block
    for (int dotIdx = 0; dotIdx < BLOCKSIZE; ++dotIdx) {
      tmp += As[threadRow * BLOCKSIZE + dotIdx] *
             Bs[dotIdx * BLOCKSIZE + threadCol];
    }
    // need to sync again at the end, to avoid faster threads
    // fetching the next block into the cache before slower threads are done
    // >> wait until everyone is done with this chunk before it is overwritten
    __syncthreads();
  }
  C[threadRow * N + threadCol] =
      alpha * tmp + beta * C[threadRow * N + threadCol];
}
```

The two chunks take $2 \cdot 32 \cdot 32 \cdot 4 = 8$ KB. Compiling with `--ptxas-options=-v` reports 37 registers per thread and 8,192 bytes of shared memory. The launcher also sets the L1/shared carveout to the largest shared memory, since this kernel never reads global memory except through shared memory.

The article's text gives about 2,200 GFLOP/s for this kernel, about 50% better than kernel 2. Its table gives 2,980.3.

### 4.3 Occupancy

*Occupancy* is the number of warps resident on an SM, as a share of the most it can hold (48 on the A6000). Three resources limit how many blocks fit:

| Limit | Per SM | Kernel 3 asks for | Blocks that fit |
|---|---|---|---|
| Shared memory | 102,400 B | 8,192 B + 1,024 B reserved per block = 9,216 B | 11 |
| Threads | 1,536 | 1,024 | 1 |
| Registers | 65,536 | $37 \cdot 32 = 1{,}184$ per warp, rounded up to 1,280; $1{,}280 \cdot 32$ warps = 40,960 | 1 |

So one block runs per SM, with 32 of 48 warps, an occupancy of 66%. That is high enough that occupancy isn't the problem.

### 4.4 What the profiler shows

The instruction mix is mostly shared memory loads (`LDS`) and few fused multiply-adds (`FMA`). In the PTX of the inner loop, each `fma` needs two `ld.shared` first. Most warps stall on *MIO throttle*, which means the queue for memory instructions is full. A roofline plot agrees: kernel 3 already gets more bandwidth than cuBLAS, but does far fewer FLOPs per byte (cuBLAS reaches about 245 FLOPs per byte).

:::{admonition} Going further
:class: my-more

The article cites Vasily Volkov's thesis on latency hiding, which shows that throughput can stop improving long before occupancy is full: once enough independent work is in flight, more warps don't help. That is why the later kernels lower occupancy and raise the work per thread.
:::

So the next kernels cut the shared memory loads per multiply-add.

## 5. Kernel 4: 1D blocktiling

Each thread now computes a column of $TM = 8$ results. The block tile is $B_M \times B_N = 64 \times 64$ and the K chunk $B_K = 8$, so each step caches $64 \cdot 8 + 8 \cdot 64 = 1{,}024$ floats, 4 KB. The block has $64 \cdot 64 / 8 = 512$ threads, exactly one per float of each chunk.

[`runner.cu`, lines 181–191](https://github.com/siboehm/SGEMM_CUDA/blob/5a7dcc513d951ba764d51bc9d587b3163f3a894d/src/runner.cu#L181-L191).

```cpp
void runSgemm1DBlocktiling(int M, int N, int K, float alpha, float *A, float *B,
                           float beta, float *C) {
  const uint BM = 64;
  const uint BN = 64;
  const uint BK = 8;
  const uint TM = 8;
  dim3 gridDim(CEIL_DIV(N, BN), CEIL_DIV(M, BM));
  dim3 blockDim((BM * BN) / TM);
  sgemm1DBlocktiling<BM, BN, BK, TM>
      <<<gridDim, blockDim>>>(M, N, K, alpha, A, B, beta, C);
}
```

[`4_kernel_1D_blocktiling.cuh`, lines 12–80](https://github.com/siboehm/SGEMM_CUDA/blob/5a7dcc513d951ba764d51bc9d587b3163f3a894d/src/kernels/4_kernel_1D_blocktiling.cuh#L12-L80). Comments marked `>>` are added here.

```cpp
template <const int BM, const int BN, const int BK, const int TM>
__global__ void sgemm1DBlocktiling(int M, int N, int K, float alpha,
                                   const float *A, const float *B, float beta,
                                   float *C) {
  // If we flip x and y here we get ~30% less performance for large matrices.
  // The current, 30% faster configuration ensures that blocks with sequential
  // blockIDs access columns of B sequentially, while sharing the same row of A.
  // The slower configuration would share columns of A, but access into B would
  // be non-sequential. So the faster configuration has better spatial locality
  // and hence a greater L2 hit rate.
  // >> blockIdx.x moves along N, so neighbouring blocks share a row of A
  const uint cRow = blockIdx.y;
  const uint cCol = blockIdx.x;

  // each warp will calculate 32*TM elements, with 32 being the columnar dim.
  // >> 512 threads: 64 columns × 8 groups of 8 rows
  const int threadCol = threadIdx.x % BN;
  const int threadRow = threadIdx.x / BN;

  // allocate space for the current blocktile in SMEM
  __shared__ float As[BM * BK];
  __shared__ float Bs[BK * BN];

  // Move blocktile to beginning of A's row and B's column
  A += cRow * BM * K;
  B += cCol * BN;
  C += cRow * BM * N + cCol * BN;

  // todo: adjust this to each thread to load multiple entries and
  // better exploit the cache sizes
  assert(BM * BK == blockDim.x);
  assert(BN * BK == blockDim.x);
  // >> each thread copies one float of the A chunk and one of the B chunk
  const uint innerColA = threadIdx.x % BK; // warp-level GMEM coalescing
  const uint innerRowA = threadIdx.x / BK;
  const uint innerColB = threadIdx.x % BN; // warp-level GMEM coalescing
  const uint innerRowB = threadIdx.x / BN;

  // allocate thread-local cache for results in registerfile
  float threadResults[TM] = {0.0};

  // outer loop over block tiles
  for (uint bkIdx = 0; bkIdx < K; bkIdx += BK) {
    // populate the SMEM caches
    As[innerRowA * BK + innerColA] = A[innerRowA * K + innerColA];
    Bs[innerRowB * BN + innerColB] = B[innerRowB * N + innerColB];
    __syncthreads();

    // advance blocktile
    A += BK;
    B += BK * N;

    // calculate per-thread results
    // >> the dot-product loop is outside, so one value of Bs serves all TM results
    for (uint dotIdx = 0; dotIdx < BK; ++dotIdx) {
      // we make the dotproduct loop the outside loop, which facilitates
      // reuse of the Bs entry, which we can cache in a tmp var.
      // >> 1 load from Bs ...
      float tmpB = Bs[dotIdx * BN + threadCol];
      for (uint resIdx = 0; resIdx < TM; ++resIdx) {
        threadResults[resIdx] +=
            // >> ... and TM loads from As, for TM multiply-adds
            As[(threadRow * TM + resIdx) * BK + dotIdx] * tmpB;
      }
    }
    __syncthreads();
  }

  // write out the results
  for (uint resIdx = 0; resIdx < TM; ++resIdx) {
    C[(threadRow * TM + resIdx) * N + threadCol] =
        alpha * threadResults[resIdx] +
        beta * C[(threadRow * TM + resIdx) * N + threadCol];
  }
}
```

![A thread reads one value of Bs and eight values of As for every step of the dot product](boehm/blocktile-1d.svg)

This kernel runs at about 8,600 GFLOP/s, 2.2 times kernel 3. Counting loads per result shows why:

| | Global memory loads per result | Shared memory loads per result |
|---|---|---|
| Kernel 3 | $K/32$ steps × 2 = $K/16$ | $K/32 \cdot 32 \cdot 2 = 2K$ |
| Kernel 4 | $K/8$ steps × 2, shared by 8 results = $K/32$ | $K/8 \cdot 8 \cdot (1 + 8) / 8 = 9K/8$ |

The warp stalls on memory drop a lot, though the profiler plot's axis changed between the two kernels, so they need reading carefully. The comment at the top of the kernel adds that swapping `blockIdx.x` and `blockIdx.y` costs about 30% on large matrices: with this order, blocks launched together share a row of A and read neighbouring columns of B, so more of their reads hit in L2.

## 6. Side note: what the compiler does anyway

If the loops are written the other way round, results outside and the dot product inside, and without the `tmpB` variable, the source asks for $B_K \cdot TM \cdot 2 = 128$ shared memory loads per step instead of 72. It runs exactly as fast.

The reason is that all the loop bounds are known when the kernel is compiled. The compiler unrolls both loops completely, sees that the same `Bs` value is loaded eight times, and keeps it in a register. The SASS for both versions has the same loads.

The SASS also shows something else. The loads from `Bs` have become 128-bit `LDS.128` instructions, because the four values the unrolled loop needs sit next to each other. The loads from `As` stay 32-bit, because neighbouring values of a column of `As` are $B_K$ floats apart. That is the hint for kernel 6.

## 7. Raising arithmetic intensity

*Arithmetic intensity* is the number of FLOPs per byte moved between global and shared memory, counting loads and stores. Every kernel does the same FLOPs, so the only way to raise it is to load less per result.

Computing more results per thread does that, and the shape of the thread's results matters. A column of 16 results needs 16 values of A and 1 of B per step of K. A 4 × 4 square of the same 16 results needs 4 of each.

![Sixteen results as a column need 17 loads per step of K, as a square only 8](boehm/arith-intensity.svg)

So while a kernel is limited by memory, the plan is to give each thread more results, arranged as squarely as possible.

## 8. Kernel 5: 2D blocktiling

Each thread now computes an $8 \times 8$ square of results ($TM = TN = 8$). For large matrices the block tile is $128 \times 128$ with $B_K = 8$, so a block has $128 \cdot 128 / 64 = 256$ threads.

[`runner.cu`, lines 193–215](https://github.com/siboehm/SGEMM_CUDA/blob/5a7dcc513d951ba764d51bc9d587b3163f3a894d/src/runner.cu#L193-L215).

```cpp
void runSgemm2DBlocktiling(int M, int N, int K, float alpha, float *A, float *B,
                           float beta, float *C) {
  const uint BK = 8;
  const uint TM = 8;
  const uint TN = 8;
  if (M >= 128 and N >= 128) {
    const uint BM = 128;
    const uint BN = 128;
    dim3 gridDim(CEIL_DIV(N, BN), CEIL_DIV(M, BM));
    dim3 blockDim((BM * BN) / (TM * TN));
    sgemm2DBlocktiling<BM, BN, BK, TM, TN>
        <<<gridDim, blockDim>>>(M, N, K, alpha, A, B, beta, C);
  } else {
    // this is a hacky solution to the underlying problem
    // of not having proper bounds checking in the kernel
    const uint BM = 64;
    const uint BN = 64;
    dim3 gridDim(CEIL_DIV(N, BN), CEIL_DIV(M, BM));
    dim3 blockDim((BM * BN) / (TM * TN));
    sgemm2DBlocktiling<BM, BN, BK, TM, TN>
        <<<gridDim, blockDim>>>(M, N, K, alpha, A, B, beta, C);
  }
}
```

Loading is more work now, because the chunk of A has $128 \cdot 8 = 1{,}024$ floats and there are only 256 threads. Each thread loads four, at rows `innerRowA`, `innerRowA + strideA`, and so on, so that each pass covers whole rows and stays coalesced.

The compute changes more. For each step of the dot product, a thread copies a column of 8 values of `As` into `regM` and a row of 8 values of `Bs` into `regN`, then adds their outer product to its 64 results:

[`5_kernel_2D_blocktiling.cuh`, lines 12–102](https://github.com/siboehm/SGEMM_CUDA/blob/5a7dcc513d951ba764d51bc9d587b3163f3a894d/src/kernels/5_kernel_2D_blocktiling.cuh#L12-L102). Comments marked `>>` are added here.

```cpp
template <const int BM, const int BN, const int BK, const int TM, const int TN>
__global__ void __launch_bounds__((BM * BN) / (TM * TN), 1)
    sgemm2DBlocktiling(int M, int N, int K, float alpha, const float *A,
                       const float *B, float beta, float *C) {
  const uint cRow = blockIdx.y;
  const uint cCol = blockIdx.x;

  const uint totalResultsBlocktile = BM * BN;
  // A thread is responsible for calculating TM*TN elements in the blocktile
  // >> 128 · 128 / (8 · 8) = 256 threads
  const uint numThreadsBlocktile = totalResultsBlocktile / (TM * TN);

  // ResultsPerBlock / ResultsPerThread == ThreadsPerBlock
  assert(numThreadsBlocktile == blockDim.x);

  // BN/TN are the number of threads to span a column
  // >> 16 columns of threads, each 8 columns of C wide
  const int threadCol = threadIdx.x % (BN / TN);
  const int threadRow = threadIdx.x / (BN / TN);

  // allocate space for the current blocktile in smem
  __shared__ float As[BM * BK];
  __shared__ float Bs[BK * BN];

  // Move blocktile to beginning of A's row and B's column
  A += cRow * BM * K;
  B += cCol * BN;
  C += cRow * BM * N + cCol * BN;

  // calculating the indices that this thread will load into SMEM
  const uint innerRowA = threadIdx.x / BK;
  const uint innerColA = threadIdx.x % BK;
  // calculates the number of rows of As that are being loaded in a single step
  // by a single block
  // >> 256 / 8 = 32 rows of As per pass, so 4 passes for 128 rows
  const uint strideA = numThreadsBlocktile / BK;
  const uint innerRowB = threadIdx.x / BN;
  const uint innerColB = threadIdx.x % BN;
  // for both As and Bs we want each load to span the full column-width, for
  // better GMEM coalescing (as opposed to spanning full row-width and iterating
  // across columns)
  // >> 256 / 128 = 2 rows of Bs per pass, so 4 passes for 8 rows
  const uint strideB = numThreadsBlocktile / BN;

  // allocate thread-local cache for results in registerfile
  float threadResults[TM * TN] = {0.0};
  // register caches for As and Bs
  float regM[TM] = {0.0};
  float regN[TN] = {0.0};

  // outer-most loop over block tiles
  for (uint bkIdx = 0; bkIdx < K; bkIdx += BK) {
    // populate the SMEM caches
    for (uint loadOffset = 0; loadOffset < BM; loadOffset += strideA) {
      As[(innerRowA + loadOffset) * BK + innerColA] =
          A[(innerRowA + loadOffset) * K + innerColA];
    }
    for (uint loadOffset = 0; loadOffset < BK; loadOffset += strideB) {
      Bs[(innerRowB + loadOffset) * BN + innerColB] =
          B[(innerRowB + loadOffset) * N + innerColB];
    }
    __syncthreads();

    // advance blocktile
    A += BK;     // move BK columns to right
    B += BK * N; // move BK rows down

    // calculate per-thread results
    for (uint dotIdx = 0; dotIdx < BK; ++dotIdx) {
      // block into registers
      // >> 8 loads from As ...
      for (uint i = 0; i < TM; ++i) {
        regM[i] = As[(threadRow * TM + i) * BK + dotIdx];
      }
      // >> ... and 8 loads from Bs ...
      for (uint i = 0; i < TN; ++i) {
        regN[i] = Bs[dotIdx * BN + threadCol * TN + i];
      }
      // >> ... feed 64 multiply-adds
      for (uint resIdxM = 0; resIdxM < TM; ++resIdxM) {
        for (uint resIdxN = 0; resIdxN < TN; ++resIdxN) {
          threadResults[resIdxM * TN + resIdxN] +=
              regM[resIdxM] * regN[resIdxN];
        }
      }
    }
    __syncthreads();
  }

  // write out the results
  for (uint resIdxM = 0; resIdxM < TM; ++resIdxM) {
    for (uint resIdxN = 0; resIdxN < TN; ++resIdxN) {
      C[(threadRow * TM + resIdxM) * N + threadCol * TN + resIdxN] =
          alpha * threadResults[resIdxM * TN + resIdxN] +
          beta * C[(threadRow * TM + resIdxM) * N + threadCol * TN + resIdxN];
    }
  }
}
```

![One step of the dot product is an outer product of eight values of A and eight of B](boehm/blocktile-2d.svg)

Another doubling, to about 16 TFLOP/s. Per result:

| | Global memory loads per result | Shared memory loads per result |
|---|---|---|
| Kernel 4 | $K/32$ | $9K/8$ |
| Kernel 5 | $K/8$ steps × 8 loads, shared by 64 results = $K/64$ | $K/8 \cdot 8 \cdot 16 / 64 = K/4$ |

The profiler still shows too many stalls waiting on memory.

:::{admonition} Going further
:class: my-more

The launcher falls back to a $64 \times 64$ block tile when $M$ or $N$ is under 128, and its comment calls this a workaround for the kernel having no bounds checks. None of kernels 4 to 10 handles a matrix whose size isn't a multiple of its tiles, so they are teaching kernels, not drop-in replacements for cuBLAS.
:::

## 9. Kernel 6: vectorized shared and global memory access

### 9.1 Transposing As

Section 6 showed that loads from `As` stay 32-bit because the values a thread needs are a column of `As`. Storing `As` transposed, $B_K \times B_M$ instead of $B_M \times B_K$, puts them next to each other, and the compiler then uses `LDS.128` for both matrices. The transpose costs nothing extra, because each value is written to shared memory once anyway, and it can go in any position.

![Stored transposed, the values one thread needs from As sit next to each other](boehm/as-transpose.svg)

This alone gives about 500 GFLOP/s, roughly 3%.

### 9.2 Vectorized global memory access

The other half is to load and store global memory 128 bits at a time with `float4`. The compiler won't do this by itself even for fully unrolled loads, because it can't prove that a `float*` is 16-byte aligned. Casting to `float4*` is a promise that it is, and the SASS then uses `LDG.E.128` and `STG.E.128` instead of the 32-bit `LDG.E` and `STG.E`.

[`6_kernel_vectorize.cuh`, lines 12–97](https://github.com/siboehm/SGEMM_CUDA/blob/5a7dcc513d951ba764d51bc9d587b3163f3a894d/src/kernels/6_kernel_vectorize.cuh#L12-L97). Comments marked `>>` are added here.

```cpp
template <const int BM, const int BN, const int BK, const int TM, const int TN>
__global__ void sgemmVectorize(int M, int N, int K, float alpha, float *A,
                               float *B, float beta, float *C) {
  const uint cRow = blockIdx.y;
  const uint cCol = blockIdx.x;

  // BN/TN are the number of threads to span a column
  const int threadCol = threadIdx.x % (BN / TN);
  const int threadRow = threadIdx.x / (BN / TN);

  // allocate space for the current blocktile in smem
  __shared__ float As[BM * BK];
  __shared__ float Bs[BK * BN];

  // Move blocktile to beginning of A's row and B's column
  A += cRow * BM * K;
  B += cCol * BN;
  C += cRow * BM * N + cCol * BN;

  // calculating the indices that this thread will load into SMEM
  // we'll load 128bit / 32bit = 4 elements per thread at each step
  // >> 4 floats per thread: 8 / 4 = 2 threads cover a row of the A chunk
  const uint innerRowA = threadIdx.x / (BK / 4);
  const uint innerColA = threadIdx.x % (BK / 4);
  const uint innerRowB = threadIdx.x / (BN / 4);
  const uint innerColB = threadIdx.x % (BN / 4);

  // allocate thread-local cache for results in registerfile
  float threadResults[TM * TN] = {0.0};
  float regM[TM] = {0.0};
  float regN[TN] = {0.0};

  // outer-most loop over block tiles
  for (uint bkIdx = 0; bkIdx < K; bkIdx += BK) {
    // populate the SMEM caches
    // transpose A while loading it
    // >> one 128-bit load of four neighbouring floats of a row of A
    float4 tmp =
        reinterpret_cast<float4 *>(&A[innerRowA * K + innerColA * 4])[0];
    // >> written down a column of As, which stores As transposed
    As[(innerColA * 4 + 0) * BM + innerRowA] = tmp.x;
    As[(innerColA * 4 + 1) * BM + innerRowA] = tmp.y;
    As[(innerColA * 4 + 2) * BM + innerRowA] = tmp.z;
    As[(innerColA * 4 + 3) * BM + innerRowA] = tmp.w;

    // >> B needs no transpose: a 128-bit load and a 128-bit store
    reinterpret_cast<float4 *>(&Bs[innerRowB * BN + innerColB * 4])[0] =
        reinterpret_cast<float4 *>(&B[innerRowB * N + innerColB * 4])[0];
    __syncthreads();

    // advance blocktile
    A += BK;     // move BK columns to right
    B += BK * N; // move BK rows down

    // calculate per-thread results
    for (uint dotIdx = 0; dotIdx < BK; ++dotIdx) {
      // block into registers
      for (uint i = 0; i < TM; ++i) {
        // >> neighbouring values of As now, so the compiler can use LDS.128
        regM[i] = As[dotIdx * BM + threadRow * TM + i];
      }
      for (uint i = 0; i < TN; ++i) {
        regN[i] = Bs[dotIdx * BN + threadCol * TN + i];
      }
      for (uint resIdxM = 0; resIdxM < TM; ++resIdxM) {
        for (uint resIdxN = 0; resIdxN < TN; ++resIdxN) {
          threadResults[resIdxM * TN + resIdxN] +=
              regM[resIdxM] * regN[resIdxN];
        }
      }
    }
    __syncthreads();
  }

  // write out the results
  for (uint resIdxM = 0; resIdxM < TM; resIdxM += 1) {
    for (uint resIdxN = 0; resIdxN < TN; resIdxN += 4) {
      // load C vector into registers
      // >> C is read and written 128 bits at a time too
      float4 tmp = reinterpret_cast<float4 *>(
          &C[(threadRow * TM + resIdxM) * N + threadCol * TN + resIdxN])[0];
      // perform GEMM update in reg
      tmp.x = alpha * threadResults[resIdxM * TN + resIdxN] + beta * tmp.x;
      tmp.y = alpha * threadResults[resIdxM * TN + resIdxN + 1] + beta * tmp.y;
      tmp.z = alpha * threadResults[resIdxM * TN + resIdxN + 2] + beta * tmp.z;
      tmp.w = alpha * threadResults[resIdxM * TN + resIdxN + 3] + beta * tmp.w;
      // write back
      reinterpret_cast<float4 *>(
          &C[(threadRow * TM + resIdxM) * N + threadCol * TN + resIdxN])[0] =
          tmp;
    }
  }
```

That brings it to about 19 TFLOP/s. The profiler still points at three things: bank conflicts in shared memory, which cuBLAS avoids, more occupancy than the kernel needs, and no double buffering. Kernels 7 and 8 try to remove the bank conflicts, by rearranging how `Bs` is stored and by padding its rows with an extra column. They do remove them, but run slower overall, so the article skips them.

:::{admonition} Going further
:class: my-more

The `float4` casts rely on $K$ and $N$ being multiples of 4 and on the matrices starting at 16-byte aligned addresses. Salykov's kernels, the next rung, avoid the assumption: their global loads are 32 bits each, and the one version that loads 128 bits from global memory is used only after a run-time check of the alignment.
:::

## 10. Kernel 9: autotuning

Kernel 6 has five numbers that could be chosen differently: $B_M$, $B_N$, $B_K$ for the tile cached in shared memory, and $TM$, $TN$ for the tile held in registers. A script tries every sensible combination, about 400 once the ones that break the vector loads are removed (for example, $B_M \cdot B_K$ must be a multiple of $4 \cdot$ the number of threads), and checks that each gives the right answer.

| GPU | Best setting | Result |
|---|---|---|
| A6000 | $B_M = B_N = 128$, $B_K = 16$, $TM = TN = 8$ | 19 → 20 TFLOP/s, about 5% |
| A100 SXM4 40 GB | $B_M = B_N = 64$, $B_K = 16$, $TM = TN = 4$ | 12.6 TFLOP/s, against 12 with the A6000's setting and 14.7 for cuBLAS |

The A100's FP32 peak is 19.5 TFLOP/s and the A6000's 38.7, which explains the lower numbers there. The best setting differs from one GPU to the next, and the article can't say why these values win. It guesses that cuBLAS keeps a table of which kernel to use on which GPU.

The repository keeps both settings, with the A100's commented out:

[`runner.cu`, lines 289–303](https://github.com/siboehm/SGEMM_CUDA/blob/5a7dcc513d951ba764d51bc9d587b3163f3a894d/src/runner.cu#L289-L303).

```cpp
void runSgemmAutotuned(int M, int N, int K, float alpha, float *A, float *B,
                       float beta, float *C) {
  // A100
  // const uint K9_BK = 16;
  // const uint K9_TM = 4;
  // const uint K9_TN = 4;
  // const uint K9_BM = 64;
  // const uint K9_BN = 64;
  // A6000
  const uint K9_BK = 16;
  const uint K9_TM = 8;
  const uint K9_TN = 8;
  const uint K9_BM = 128;
  const uint K9_BN = 128;
  dim3 blockDim(K9_NUM_THREADS);
```

:::{admonition} Where the code and the article differ
:class: my-word

The article presents kernel 9 as kernel 6 with tuned numbers. The repository's kernel 9 also restructures the thread's results: each thread covers its share of the block tile in $W_{M,\text{iter}} \times W_{N,\text{iter}}$ steps of $16\,TM \times 16\,TN$. With the A6000 setting, $16 \cdot 8 = 128$ is the whole block tile, so there is one step and the mapping is kernel 6's. With the A100's $TM = TN = 4$ and $B_M = B_N = 64$, it is also one step. So the extra loops matter only for settings where $B_M > 16\,TM$.

[`9_kernel_autotuned.cuh`, lines 20–29](https://github.com/siboehm/SGEMM_CUDA/blob/5a7dcc513d951ba764d51bc9d587b3163f3a894d/src/kernels/9_kernel_autotuned.cuh#L20-L29).

```cpp
// size of warptile
constexpr int WM = TM * 16;
constexpr int WN = TN * 16;
// iterations of warptile
constexpr int WMITER = CEIL_DIV(BM, WM);
constexpr int WNITER = CEIL_DIV(BN, WN);

// Placement of the thread in the warptile
const int threadCol = threadIdx.x % (WN / TN);
const int threadRow = threadIdx.x / (WN / TN);
```
:::

## 11. Kernel 10: warptiling

### 11.1 Why warps matter

A warp never appears in CUDA source, but it matters to performance in three ways:

- **Scheduling.** Warps are what the four schedulers of an SM pick from, so the warps of a block are spread over them.
- **Bank conflicts.** Shared memory bank conflicts only happen between threads of the same warp.
- **The register cache.** Recent GPUs keep a small cache of recently used registers, and a warp that works on a compact tile uses it better.

A warp's number within the block is `threadIdx.x / 32`.

:::{admonition} Where the code and the article differ
:class: my-word

The article writes the warp id with `%`, as `threadIdx.x % warpSize`. That gives the lane within the warp, not the warp. The code divides (line 109 below), which is the right formula. It also defines its own `WARPSIZE = 32`, because the built-in `warpSize` is not a compile-time constant.
:::

### 11.2 Three levels of tiling

Kernel 10 adds a level between the block and the thread:

1. **Block tile.** Different blocks run on different SMs.
2. **Warp tile.** Different warps run on different schedulers, and interleave on the same one.
3. **Thread tile.** The independent multiply-adds of one thread give a little instruction-level parallelism.

A warp owns a $W_M \times W_N$ part of the block tile. It doesn't cover it in one go: it covers a *warp subtile* of $W_{\text{SUBM}} \times W_{\text{SUBN}}$ at a time and steps $W_{M,\text{iter}} \times W_{N,\text{iter}}$ times. Inside a subtile, each of the 32 lanes owns a $TM \times TN$ thread tile. So each thread computes $W_{M,\text{iter}} \cdot W_{N,\text{iter}}$ thread tiles.

The repository's setting for the A6000 makes this concrete:

[`runner.cu`, lines 344–353](https://github.com/siboehm/SGEMM_CUDA/blob/5a7dcc513d951ba764d51bc9d587b3163f3a894d/src/runner.cu#L344-L353).

```cpp
const uint K10_NUM_THREADS = 128;
const uint K10_BN = 128;
const uint K10_BM = 128;
const uint K10_BK = 16;
const uint K10_WN = 64;
const uint K10_WM = 64;
const uint K10_WNITER = 4;
const uint K10_TN = 4;
const uint K10_TM = 8;
dim3 blockDim(K10_NUM_THREADS);
```

$$
W_{M,\text{iter}} = \frac{W_M W_N}{32 \cdot TM \cdot TN \cdot W_{N,\text{iter}}} = \frac{64 \cdot 64}{32 \cdot 8 \cdot 4 \cdot 4} = 1,
\qquad W_{\text{SUBM}} = \frac{64}{1} = 64,
\qquad W_{\text{SUBN}} = \frac{64}{4} = 16.
$$

| Level | Shape | Count |
|---|---|---|
| Block tile | 128 × 128 | one per block, 128 threads |
| Warp tile | 64 × 64 | 4 per block, in a 2 × 2 grid |
| Warp subtile | 64 × 16 | 4 per warp, side by side along N |
| Thread tile | 8 × 4 | one per lane in each subtile: lanes in 8 rows of 4 |
| Results per thread | $1 \cdot 4 \cdot 8 \cdot 4 = 128$ | $128 \cdot 128 = 16{,}384$ per block |

![The block tile splits into four warp tiles; each warp covers its tile in four subtiles; each lane owns an 8 × 4 thread tile in every subtile](boehm/warptiling.svg)

![Thread 101 followed from the block tile to warp 3, to layer (0, 2), to its own register tile, with the formula for the jump at each step: row 64 + 0 + 8 = 72, column 64 + 32 + 4 = 100](boehm/warp-layers.svg)

### 11.3 The code

[`10_kernel_warptiling.cuh`, lines 100–159](https://github.com/siboehm/SGEMM_CUDA/blob/5a7dcc513d951ba764d51bc9d587b3163f3a894d/src/kernels/10_kernel_warptiling.cuh#L100-L159). Comments marked `>>` are added here.

```cpp
template <const int BM, const int BN, const int BK, const int WM, const int WN,
          const int WNITER, const int TM, const int TN, const int NUM_THREADS>
__global__ void __launch_bounds__(NUM_THREADS)
    sgemmWarptiling(int M, int N, int K, float alpha, float *A, float *B,
                    float beta, float *C) {
  const uint cRow = blockIdx.y;
  const uint cCol = blockIdx.x;

  // Placement of the warp in the threadblock tile
  // >> the warp's number, by division
  const uint warpIdx = threadIdx.x / WARPSIZE; // the warp this thread is in
  // >> 2 × 2 warps in a 128 × 128 block tile
  const uint warpCol = warpIdx % (BN / WN);
  const uint warpRow = warpIdx / (BN / WN);

  // size of the warp subtile
  // >> 64·64 / (32·8·4·4) = 1
  constexpr uint WMITER = (WM * WN) / (WARPSIZE * TM * TN * WNITER);
  constexpr uint WSUBM = WM / WMITER; // 64/2=32
  constexpr uint WSUBN = WN / WNITER; // 32/2=16

  // Placement of the thread in the warp subtile
  const uint threadIdxInWarp = threadIdx.x % WARPSIZE;         // [0, 31]
  // >> lane % 4: 4 columns of threads in a 16-wide subtile
  const uint threadColInWarp = threadIdxInWarp % (WSUBN / TN); // i%(16/4)
  // >> lane / 4: 8 rows of threads in a 64-tall subtile
  const uint threadRowInWarp = threadIdxInWarp / (WSUBN / TN); // i/4

  // allocate space for the current blocktile in SMEM
  __shared__ float As[BM * BK];
  __shared__ float Bs[BK * BN];

  // Move blocktile to beginning of A's row and B's column
  A += cRow * BM * K;
  B += cCol * BN;
  // Move C_ptr to warp's output tile
  C += (cRow * BM + warpRow * WM) * N + cCol * BN + warpCol * WN;

  // calculating the indices that this thread will load into SMEM
  // we'll load 128bit / 32bit = 4 elements per thread at each step
  const uint innerRowA = threadIdx.x / (BK / 4);
  const uint innerColA = threadIdx.x % (BK / 4);
  // >> 128 threads × 4 floats / 16 = 32 rows of A per pass
  constexpr uint rowStrideA = (NUM_THREADS * 4) / BK;
  const uint innerRowB = threadIdx.x / (BN / 4);
  const uint innerColB = threadIdx.x % (BN / 4);
  constexpr uint rowStrideB = NUM_THREADS / (BN / 4);

  // allocate thread-local cache for results in registerfile
  // >> 1 × 8 × 4 × 4 = 128 results per thread
  float threadResults[WMITER * TM * WNITER * TN] = {0.0};
  // we cache into registers on the warptile level
  float regM[WMITER * TM] = {0.0};
  float regN[WNITER * TN] = {0.0};

  // outer-most loop over block tiles
  for (uint bkIdx = 0; bkIdx < K; bkIdx += BK) {
    wt::loadFromGmem<BM, BN, BK, rowStrideA, rowStrideB>(
        N, K, A, B, As, Bs, innerRowA, innerColA, innerRowB, innerColB);
    __syncthreads();
    wt::processFromSmem<BM, BN, BK, WM, WN, WMITER, WNITER, WSUBM, WSUBN, TM,
                        TN>(regM, regN, threadResults, As, Bs, warpRow, warpCol,
                            threadRowInWarp, threadColInWarp);
    A += BK;     // move BK columns to right
    B += BK * N; // move BK rows down
    __syncthreads();
  }
```

The compute moves into a helper. For each step of the dot product, it fills the registers for the whole warp tile first, then does all the multiply-adds:

[`10_kernel_warptiling.cuh`, lines 46–85](https://github.com/siboehm/SGEMM_CUDA/blob/5a7dcc513d951ba764d51bc9d587b3163f3a894d/src/kernels/10_kernel_warptiling.cuh#L46-L85). Comments marked `>>` are added here.

```cpp
template <const int BM, const int BN, const int BK, const int WM, const int WN,
          const int WMITER, const int WNITER, const int WSUBM, const int WSUBN,
          const int TM, const int TN>
__device__ void
processFromSmem(float *regM, float *regN, float *threadResults, const float *As,
                const float *Bs, const uint warpRow, const uint warpCol,
                const uint threadRowInWarp, const uint threadColInWarp) {
  for (uint dotIdx = 0; dotIdx < BK; ++dotIdx) {
    // populate registers for whole warptile
    // >> TM values for each subtile row step
    for (uint wSubRowIdx = 0; wSubRowIdx < WMITER; ++wSubRowIdx) {
      for (uint i = 0; i < TM; ++i) {
        regM[wSubRowIdx * TM + i] =
            As[(dotIdx * BM) + warpRow * WM + wSubRowIdx * WSUBM +
               threadRowInWarp * TM + i];
      }
    }
    // >> TN values for each of the WNITER subtiles
    for (uint wSubColIdx = 0; wSubColIdx < WNITER; ++wSubColIdx) {
      for (uint i = 0; i < TN; ++i) {
        regN[wSubColIdx * TN + i] =
            Bs[(dotIdx * BN) + warpCol * WN + wSubColIdx * WSUBN +
               threadColInWarp * TN + i];
      }
    }

    // execute warptile matmul
    // >> every multiply-add for this dotIdx
    for (uint wSubRowIdx = 0; wSubRowIdx < WMITER; ++wSubRowIdx) {
      for (uint wSubColIdx = 0; wSubColIdx < WNITER; ++wSubColIdx) {
        // calculate per-thread results
        for (uint resIdxM = 0; resIdxM < TM; ++resIdxM) {
          for (uint resIdxN = 0; resIdxN < TN; ++resIdxN) {
            threadResults[(wSubRowIdx * TM + resIdxM) * (WNITER * TN) +
                          (wSubColIdx * TN) + resIdxN] +=
                regM[wSubRowIdx * TM + resIdxM] *
                regN[wSubColIdx * TN + resIdxN];
          }
        }
      }
    }
  }
}
```

The loop over $B_K$ is now the outside loop of the compute, so everything inside it is independent work. That is what makes double buffering possible next.

### 11.4 Results

After autotuning, kernel 10 runs at 21.7 TFLOP/s, 93.7% of cuBLAS. At sizes 2048 and 4096 it is within a few percent of cuBLAS, but at small sizes it is much slower.

:::{admonition} Where the code and the article differ
:class: my-word

The article says autotuning took this kernel from 19.7 to 21.7 TFLOP/s on an A100. That can't be the A100: its FP32 peak is 19.5 TFLOP/s, as section 10 says. The numbers match the A6000 results table, and the repository's active setting is the A6000's, with the A100's commented out above it.
:::

One idea didn't help: reordering which block computes which tile to improve L2 reuse, a *thread swizzle*. L2 hit rates were already about 80%, so it was removed.

cuBLAS is fast at every size because it picks a different kernel for each. Tracing it with Nsight Systems on square sizes up to 4096 found 16 different kernels. A few of them:

| Size | cuBLAS kernel | Time |
|---|---|---|
| 128 | `ampere_sgemm_32x32_sliced1x4_nn` | 15.295 μs |
| 256 | `ampere_sgemm_64x32_sliced1x4_nn` and `splitKreduce_kernel` | 12.416 μs + 6.912 μs |
| 512 | `ampere_sgemm_32x32_sliced1x4_nn` | 41.728 μs |
| 1024 | `ampere_sgemm_128x64_nn` | 165.953 μs |
| 2048 | `ampere_sgemm_128x64_nn` | 1.247 ms |
| 4096 | `ampere_sgemm_128x64_nn` | 9.290 ms |

At size 256 cuBLAS splits K across blocks, which gives enough blocks to fill the GPU, and a second kernel adds up the partial results. That is *split-K*.

:::{admonition} Going further
:class: my-more

Split-K is the simplest answer to too few tiles for too many SMs. Stream-K, in the Colfax articles, divides K unevenly so that every SM gets the same amount of work, and Pranjal's H100 rung meets the same problem with persistent blocks.
:::

## 12. Still to do in the article

The article ends with three ideas it hadn't finished:

- **Double buffering**, from global to shared memory and from shared memory to registers, as CUTLASS does. Hopper's asynchronous loads straight into shared memory and warp specialisation would help here and save registers. The repository's kernels 11 and 12 are attempts at the first kind.
- **No bank conflicts**, by changing how the tiles are laid out in shared memory.
- **Reading Triton's PTX** for matrix multiplication, to see what it does differently.

## 13. Conclusion

Working through a kernel step by step taught more about the GPU than reading would have. Once a kernel was drawn clearly, writing it was easy.

The effort grew quickly. The first six kernels took two weekends and reached about 80% of peak. Autotuning and warptiling took four more weekends for about 94%, and the last 6% was left for later.

## Licence

The code above is from [SGEMM_CUDA](https://github.com/siboehm/SGEMM_CUDA), copyright (c) 2023 Simon Boehm, used under its [MIT licence](https://github.com/VerySmallBrain/llm-systems/blob/main/LICENSE-sgemm-cuda).
