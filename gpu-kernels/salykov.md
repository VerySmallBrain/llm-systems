# Amanzhol Salykov: matching cuBLAS in FP32

:::{admonition} Overview
:class: overview

- A single-precision matrix multiplication for the RTX 3090 that runs as fast as cuBLAS, written in CUDA with inline PTX.
- Its design is CUTLASS's: a 128 × 128 tile per block, a 32 × 64 tile per warp and an 8 × 8 tile per thread, with every buffer doubled so that the next loads overlap the current arithmetic.
- The details carry most of the speed: a transposed and padded copy of A in shared memory, buffers placed so that one XOR swaps them, a lane layout that avoids bank conflicts, and C written back through shared memory.
:::

This page follows the structure of Amanzhol Salykov's [Advanced Matrix Multiplication Optimization on NVIDIA GPUs](https://salykova.github.io/sgemm-gpu) (January 2025), in new words. The code is from his repository [sgemm.cu](https://github.com/salykova/sgemm.cu/tree/a94d769bf5a020547271bd86e5643cc3cfc19430) at commit `a94d769`, quoted under its MIT licence. The diagrams are drawn for this page.

**The running example.** Unless a section says otherwise:

| | Value |
|---|---|
| Operation | $C \leftarrow \alpha AB + \beta C$, FP32, row-major |
| Block tile | $m_s \times n_s \times k_s = 128 \times 128 \times 8$ |
| Threads per block | 256: 8 warps |
| Results per thread | 8 × 8 |
| GPU | RTX 3090 (GA102, Ampere) |

## 1. What the article sets out to do

The author credits the overall design to NVIDIA's engineers, through cuBLAS and CUTLASS, and sees his own part as turning it into CUDA and PTX that a learner can read. The aim is to teach, not to beat cuBLAS on every shape.

The kernels were tuned and tested on an RTX 3090, and should also run well on the other GA102 cards (RTX 3080, A10, A40, A6000) and on Ada, Volta and Turing GPUs. The article's results are plots, for locked and for unlocked clocks, against cuBLAS and against Simon Boehm's kernels. The text gives no absolute TFLOP/s.

## 2. Introduction: where the existing tutorials stop

The step-by-step tutorials, Simon Boehm's (the rung before this one) and Lei Mao's, reach 50 to 70% of cuBLAS on the author's measurements. Some faster projects exist, but they come without explanation. CUTLASS is fast and general, but hard to learn from.

The fastest hand-written kernels go further, down to SASS, the GPU's own machine code. Scott Gray's MaxAs assembler for Maxwell reached about 98% of the GM204's peak and beat cuBLAS by about 5% on average. The author prefers PTX, which is portable across GPUs and still lets him pick the exact instructions.

For readers new to CUDA, the article points to four introductory NVIDIA blog posts: on CUDA C++, on global memory access, on shared memory and on vectorised memory access.

## 3. How to benchmark a GPU kernel

Timings on a GPU change with its clock, its temperature and what is already in its caches. The article recommends Nsight Compute, which locks the clocks, empties the caches and turns on persistence mode by itself, and then shows how to do the same by hand on Ubuntu.

**Locking the clocks.** `nvidia-smi base-clocks` gives the RTX 3090's base core clock, 1395 MHz, and `nvidia-smi -q -d SUPPORTED_CLOCKS` lists the memory clocks, here 9501 MHz. The repository's script locks both:

[`lock_clocks.sh`, lines 1–6](https://github.com/salykova/sgemm.cu/blob/a94d769bf5a020547271bd86e5643cc3cfc19430/scripts/lock_clocks.sh#L1-L6).

```bash
#!/bin/bash

base_clock=$(nvidia-smi base-clocks | grep -Eo '[0-9]{2,4}')
memory_clock=$(nvidia-smi -q -d SUPPORTED_CLOCKS | grep "Memory" | grep -om1 "[0-9]\+")
sudo nvidia-smi --lock-gpu-clocks=${base_clock}
sudo nvidia-smi --lock-memory-clocks=${memory_clock}
```

The matching `--reset-gpu-clocks` and `--reset-memory-clocks` undo it. Persistence mode keeps the driver loaded between runs.

**Watching for throttling.** While a benchmark runs, `nvidia-smi --query-gpu` can print the power draw, the clocks and a throttle reason as a bit mask. A sample run shows 308.50 W at 1395 MHz and 9501 MHz. A mask of `0x0` means no throttling and `0x1` means the GPU is idle. Anything else means the clock is being held down, most often by the power limit.

**Timing.** CUDA events are recorded before and after each launch, and L2 is flushed between launches by writing a buffer as large as L2 (the idea comes from nvbench):

[`helper_cuda.h`, lines 70–83](https://github.com/salykova/sgemm.cu/blob/a94d769bf5a020547271bd86e5643cc3cfc19430/common/helper_cuda.h#L70-L83).

```cpp
void
l2flush() {
    int dev_id{};
    int m_l2_size{};
    void* buffer;
    checkCudaErrors(cudaGetDevice(&dev_id));
    checkCudaErrors(cudaDeviceGetAttribute(&m_l2_size, cudaDevAttrL2CacheSize, dev_id));
    if (m_l2_size > 0) {
        checkCudaErrors(cudaMalloc(&buffer, static_cast<std::size_t>(m_l2_size)));
        int* m_l2_buffer = reinterpret_cast<int*>(buffer);
        checkCudaErrors(cudaMemset(m_l2_buffer, 0, static_cast<std::size_t>(m_l2_size)));
        checkCudaErrors(cudaFree(m_l2_buffer));
    }
}
```

**How many runs.** Sizes go from 1024 to 12,800 in steps of 128. Small sizes are fast and noisy, so they get more runs: $\max(4, \lfloor 1000\, e^{-(s - 1024)/3100} \rfloor)$ for size $s$. For $s = 4096$ that is 371 runs, and the average is taken over the second half, 185 of them:

[`benchmark.cu`, lines 141–181](https://github.com/salykova/sgemm.cu/blob/a94d769bf5a020547271bd86e5643cc3cfc19430/benchmark.cu#L141-L181). Comments marked `>>` are added here.

```cpp
        // >> 371 runs at size 4096
        int n_iter = std::max((int)(1000*exp((-matsize + matsize_min)/3100.0)), 4);
        std::vector<float> elapsed_time_ms(n_iter, 0);

        cudaEvent_t start, stop;
        checkCudaErrors(cudaEventCreate(&start));
        checkCudaErrors(cudaEventCreate(&stop));

        for (int j = 0; j < n_iter; j++) {
            checkCudaErrors(cudaEventRecord(start));
#if CUBLAS == 1
            cublasSgemm(handle,
                        CUBLAS_OP_N,
                        CUBLAS_OP_N,
                        n,
                        m,
                        k,
                        &alpha,
                        B_device,
                        ldb,
                        A_device,
                        lda,
                        &beta,
                        C_device,
                        ldc);
#else
            sgemm(m, n, k, &alpha, A_device, lda, B_device, ldb, &beta, C_device, ldc);
#endif
            checkCudaErrors(cudaEventRecord(stop));
            checkCudaErrors(cudaEventSynchronize(stop));
            checkCudaErrors(cudaEventElapsedTime(&elapsed_time_ms[j], start, stop));
            checkCudaErrors(cudaGetLastError());
            // Flush L2 cache
            // >> flush L2 after every run
            l2flush();
        }

        float avg_elapsed_time_ms = 0;
        // >> discard the first half as warm-up
        int midpoint_idx = n_iter / 2;
        for (int j = midpoint_idx; j < n_iter; j++) {
            avg_elapsed_time_ms += elapsed_time_ms[j];
        }
        avg_elapsed_time_ms = avg_elapsed_time_ms / (n_iter - midpoint_idx);
```

One more warning from the article: measure on native Linux, not under WSL.

## 4. Memory layout

All three matrices are row-major. Element $(i, j)$ of a matrix with *leading dimension* $ld$ is at `ptr[i * ld + j]`, and the leading dimension can be larger than the number of columns when rows are padded. With $A$ of shape $m \times k$ and $B$ of shape $k \times n$, the usual values are $lda = k$, $ldb = n$ and $ldc = n$.

cuBLAS works in column-major order. A row-major matrix read as column-major is its transpose, and $C^\top = B^\top A^\top$. So a row-major product is cuBLAS's product with $A$ and $B$ swapped, which is how the benchmark calls it:

[`benchmark.cu`, lines 150–164](https://github.com/salykova/sgemm.cu/blob/a94d769bf5a020547271bd86e5643cc3cfc19430/benchmark.cu#L150-L164). Comments marked `>>` are added here.

```cpp
#if CUBLAS == 1
            // >> n, m, k and B before A: the row-major product as a column-major one
            cublasSgemm(handle,
                        CUBLAS_OP_N,
                        CUBLAS_OP_N,
                        n,
                        m,
                        k,
                        &alpha,
                        B_device,
                        ldb,
                        A_device,
                        lda,
                        &beta,
                        C_device,
                        ldc);
```

A 128-bit load needs a 16-byte aligned address, so for vector loads the leading dimensions must be multiples of 4 floats (or of 2 for 64-bit loads). Matrices that don't meet this can be padded with zeros, or the kernel can check at run time and pick a version without vector loads. Old versions of cuBLAS, before 11, needed multiples of 8 for FP16 Tensor Core operations for the same reason.

## 5. PTX

`nvcc` first compiles CUDA to PTX, a virtual instruction set, and then `ptxas` turns PTX into SASS for one GPU. Writing PTX inline, inside `asm volatile(...)`, is not faster in itself. It only helps when it does something the compiler wouldn't. Here it fixes exactly which load and store instructions are used, which addresses they use, and how edges are handled.

The repository keeps every instruction the kernels use as a macro in one header.

### 5.1 Global loads

A 32-bit load from global memory is `ld.global.f32`. The `"=f"` constraint says the output is a float register and `"l"` that the address is a 64-bit integer. `volatile` stops the compiler from moving or deleting the instruction.

### 5.2 Global stores

The store is `st.global.f32`, with the same constraints the other way round.

### 5.3 From global to shared memory

Before Ampere, data went through registers: a load from global memory, then `st.shared` into shared memory. Shared memory instructions want a shared memory address, not a generic one, and `cvta.to.shared.u64` converts it:

[`helper_cuda ptx.h`, lines 3–4](https://github.com/salykova/sgemm.cu/blob/a94d769bf5a020547271bd86e5643cc3cfc19430/common/helper_cuda%20ptx.h#L3-L4).

```cpp
#define CVTA_TO_SHARED_PTX(addr, smem_ptr) \
    asm volatile("cvta.to.shared.u64 %0, %1;" : "=l"(addr) : "l"(smem_ptr));
```

On Ampere, `cp.async` copies from global to shared memory without passing through registers. Section 7.3 uses it.

### 5.4 Vectorised shared memory access

`ld.shared.v4.f32` and `st.shared.v4.f32` move four floats in one instruction:

[`helper_cuda ptx.h`, lines 25–37](https://github.com/salykova/sgemm.cu/blob/a94d769bf5a020547271bd86e5643cc3cfc19430/common/helper_cuda%20ptx.h#L25-L37).

```cpp
#define STS128_PTX(reg0, reg1, reg2, reg3, addr)                               \
    {                                                                          \
        asm volatile("st.shared.v4.f32 [%0], {%1, %2, %3, %4};\n\t"            \
                     :                                                         \
                     : "l"(addr), "f"(reg0), "f"(reg1), "f"(reg2), "f"(reg3)); \
    }

#define LDS128_PTX(reg0, reg1, reg2, reg3, addr)                      \
    {                                                                 \
        asm volatile("ld.shared.v4.f32 {%0, %1, %2, %3}, [%4];\n\t"   \
                     : "=f"(reg0), "=f"(reg1), "=f"(reg2), "=f"(reg3) \
                     : "l"(addr));                                    \
    }
```

### 5.5 Predication

Threads at the edge of the matrix must not read or write outside it. Instead of an `if`, which can split a warp into two paths, each access gets a *predicate*: `setp.ne.u32` sets it from a guard value, and the instruction runs only `@p`, when it is set. The variant used for the first tile also writes 0 when the guard is off, so that values past the edge don't add anything:

[`helper_cuda ptx.h`, lines 6–23](https://github.com/salykova/sgemm.cu/blob/a94d769bf5a020547271bd86e5643cc3cfc19430/common/helper_cuda%20ptx.h#L6-L23). Comments marked `>>` are added here.

```cpp
#define LDG32_GUARD_PTX(reg, ptr, guard)               \
    {                                                  \
        asm volatile("{.reg .pred p;\n\t"              \
                     // >> p = (guard != 0)
                     "setp.ne.u32 p, %2, 0;\n\t"       \
                     "@p ld.global.f32 %0, [%1];}\n\t" \
                     : "=f"(reg)                       \
                     : "l"(ptr), "r"(guard));          \
    }

#define LDG32_GUARD_MOV0_PTX(reg, ptr, guard)          \
    {                                                  \
        asm volatile("{.reg .pred p;\n\t"              \
                     "setp.ne.u32 p, %2, 0;\n\t"       \
                     // >> out of bounds: the register gets 0 ...
                     "@!p mov.b32 %0, 0;\n\t"          \
                     // >> ... in bounds: the load runs
                     "@p ld.global.f32 %0, [%1];}\n\t" \
                     : "=f"(reg)                       \
                     : "l"(ptr), "r"(guard));          \
    }
```

## 6. The design

The work splits into three parts: moving tiles from global to shared memory, loading from shared memory into registers and doing the arithmetic, and storing the results.

### 6.1 From global to shared memory

Each block computes one $m_s \times n_s$ tile of $C$ and walks along $K$ in $K/k_s$ steps. Each step brings an $m_s \times k_s$ tile of $A$ and a $k_s \times n_s$ tile of $B$ into shared memory. With two copies of each, the next tiles can arrive while the current ones are in use, at the cost of twice the shared memory.

The block tile is $128 \times 128 \times 8$ with 256 threads. On the 3090 that was the best choice for $1024 \le M = N = K \le 2500$. For larger square matrices, 128 × 256, 128 × 128 and 256 × 128 all did well.

**The tile of A.** $128 \cdot 8 / 256 = 4$ floats per thread. Eight neighbouring threads share four neighbouring rows: thread $t$ reads column $t \bmod 8$ of rows $4\lfloor t/8 \rfloor$ to $4\lfloor t/8 \rfloor + 3$. In shared memory the tile is stored transposed, $k_s$ rows of $m_s$, so the four values a thread read are now side by side and go in with one `st.shared.v4.f32`.

![Threads read A along K and write their four values side by side in the transposed copy](salykov/a-tile-transpose.svg)

[`128x128x8.cuh`, lines 52–71](https://github.com/salykova/sgemm.cu/blob/a94d769bf5a020547271bd86e5643cc3cfc19430/src/kernels/128x128x8.cuh#L52-L71). Comments marked `>>` are added here.

```cpp
    // >> column k = t % 8
    int ldg_a_start_x = threadIdx.x % 8;
    // >> first of four neighbouring rows
    int ldg_a_start_y = blockIdx.y * 128 + 4 * (threadIdx.x / 8);
    int ldg_a_start = ldg_a_start_x + ldg_a_start_y * lda;
    const float* ldg_a_ptr = A + ldg_a_start;
    int ldg_a_offsets_y[4];
    int ldg_a_offsets[4];
#pragma unroll
    for (int i = 0; i < 4; i++) {
        // >> rows +0, +1, +2, +3
        ldg_a_offsets_y[i] = i;
    }
#pragma unroll
    for (int i = 0; i < 4; i++) {
        ldg_a_offsets[i] = ldg_a_offsets_y[i] * lda;
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        int m_idx = ldg_a_start_y + ldg_a_offsets_y[i];
        // if global memory access is in-bounds, flip corresponding bit
        // >> one bit per row: is it inside the matrix?
        if (m_idx < m) { ldg_a_bitmask ^= (0x1 << i); }
    }
```

[`128x128x8.cuh`, lines 94–97](https://github.com/salykova/sgemm.cu/blob/a94d769bf5a020547271bd86e5643cc3cfc19430/src/kernels/128x128x8.cuh#L94-L97). Comments marked `>>` are added here.

```cpp
// >> shared memory column: the row of A
int sts_a_start_x = 4 * (threadIdx.x / 8);
// >> shared memory row: the column k of A
int sts_a_start_y = threadIdx.x % 8;
// >> smem_a_ld = 132, not 128
int sts_a_start = sts_a_start_x + sts_a_start_y * smem_a_ld;
float* sts_a_ptr = smem_a_ptr + sts_a_start;
```

**Why 132.** Shared memory has 32 banks, and float $i$ lives in bank $i \bmod 32$. A warp's 16-byte stores are served eight threads at a time, as four transactions of 128 bytes. With rows of 128 floats, the eight threads of a transaction write the same four columns of eight different rows, and every row starts on bank 0: all eight hit banks 0 to 3. Padding each row to 132 floats moves row $r$ to start on bank $4r$, so the eight threads cover all 32 banks once.

![With 128-float rows the eight stores all hit banks 0 to 3; with 132-float rows each takes its own four banks](salykov/bank-padding.svg)

**Why the buffers are oversized.** One copy of A needs only $132 \cdot 8 \cdot 4 = 4{,}224$ bytes. The code gives each copy 8,192 bytes ($2^{13}$) and aligns the whole array to 16,384 bytes ($2^{14}$). Then the two copies differ in exactly one bit of their address, and `addr ^= 8192` swaps them: one instruction, no branch and no extra register. The space wasted is $2 \cdot 8 \cdot 128 \cdot 4$ bytes, which the article accepts.

[`128x128x8.cuh`, lines 25–33](https://github.com/salykova/sgemm.cu/blob/a94d769bf5a020547271bd86e5643cc3cfc19430/src/kernels/128x128x8.cuh#L25-L33). Comments marked `>>` are added here.

```cpp
// >> 2 · 256 · 8 floats = 16,384 bytes for the two copies of A
const int smem_a_padding = 256;
const int smem_a_size = smem_a_padding * 8;
const int smem_a_ld = 132; // leading dimension
// >> 2 · 128 · 8 floats = 8,192 bytes for the two copies of B
const int smem_b_padding = 128;
const int smem_b_size = smem_b_padding * 8;
const int smem_b_ld = 128; // leading dimension

// >> aligned to 16,384, so bit 13 picks the A copy and bit 12 the B copy
__shared__ float __align__(2 * smem_a_size * sizeof(float))
    smem_ptr[2 * (smem_a_size + smem_b_size)];
```

![Two copies of A at offsets 0 and 8,192, two of B at 16,384 and 20,480: one XOR swaps each pair](salykov/double-buffer-xor.svg)

**The tile of B.** It needs no transpose: it is already $k_s \times n_s$ with $n_s$ along the row. 32 neighbouring threads read 32 neighbouring floats of one row, and each thread takes four values 32 floats apart. 32 neighbouring floats fall in 32 different banks, so no padding is needed. The tile is $8 \cdot 128 = 1{,}024$ floats, already a power of two, so `^= 4096` swaps its copies.

[`128x128x8.cuh`, lines 73–107](https://github.com/salykova/sgemm.cu/blob/a94d769bf5a020547271bd86e5643cc3cfc19430/src/kernels/128x128x8.cuh#L73-L107). Comments marked `>>` are added here.

```cpp
    // >> 32 neighbouring columns for the 32 lanes of a warp
    int ldg_b_start_x = blockIdx.x * 128 + threadIdx.x % 32;
    // >> row k = warp number
    int ldg_b_start_y = threadIdx.x / 32;
    int ldg_b_start = ldg_b_start_x + ldg_b_start_y * ldb;
    const float* ldg_b_ptr = B + ldg_b_start;
    int ldg_b_offsets_x[4];
    int ldg_b_offsets[4];
#pragma unroll
    for (int i = 0; i < 4; i++) {
        // >> four values, 32 columns apart
        ldg_b_offsets_x[i] = 32 * i;
    }
#pragma unroll
    for (int i = 0; i < 4; i++) {
        ldg_b_offsets[i] = ldg_b_offsets_x[i];
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        int n_idx = ldg_b_start_x + ldg_b_offsets_x[i];
        // if global memory access is in-bounds, flip corresponding bit
        if (n_idx < n) { ldg_b_bitmask ^= (0x1 << i); }
    }

    int sts_a_start_x = 4 * (threadIdx.x / 8);
    int sts_a_start_y = threadIdx.x % 8;
    int sts_a_start = sts_a_start_x + sts_a_start_y * smem_a_ld;
    float* sts_a_ptr = smem_a_ptr + sts_a_start;

    int sts_b_start_x = threadIdx.x % 32;
    int sts_b_start_y = threadIdx.x / 32;
    int sts_b_start = sts_b_start_x + sts_b_start_y * smem_b_ld;
    float* sts_b_ptr = smem_b_ptr + sts_b_start;
    int sts_b_offsets[4];
#pragma unroll
    for (int i = 0; i < 4; i++) {
        sts_b_offsets[i] = 32 * i;
    }
```

### 6.2 From shared memory to registers, and the arithmetic

The eight warps share the $128 \times 128$ tile as a $4 \times 2$ grid of $32 \times 64$ warp tiles. At each of the $k_s = 8$ steps, a warp needs one column of 32 values of A and one row of 64 values of B, and it adds their outer product to its tile.

Each thread holds an $8 \times 8$ accumulator, $16 \times 16$ threads covering the 128 × 128 tile. But the 64 results are not one $8 \times 8$ square: they are four $4 \times 4$ blocks, at rows $4y$ and $16 + 4y$ and columns $4x$ and $32 + 4x$ of the warp tile. So each thread loads its 8 values of A as two 16-byte vectors 16 floats apart, and its 8 values of B as two vectors 32 floats apart.

The lanes are placed in a zigzag: $x = 2\lfloor \ell/8 \rfloor + (\ell \bmod 2)$ and $y = \lfloor \ell/2 \rfloor \bmod 4$ for lane $\ell$.

![Eight warps of 32 × 64 in the block tile; inside a warp, lanes are placed in pairs so each group of eight covers a 4 × 2 patch](salykov/warp-lane-layout.svg)

[`128x128x8.cuh`, lines 151–178](https://github.com/salykova/sgemm.cu/blob/a94d769bf5a020547271bd86e5643cc3cfc19430/src/kernels/128x128x8.cuh#L151-L178). Comments marked `>>` are added here.

```cpp
// >> 0..7, in pairs of neighbouring lanes
int lane_id_mapped_x = 2 * (lane_id / 8) + (lane_id % 2);
// >> 0..3
int lane_id_mapped_y = (lane_id / 2) % 4;
// >> 2 warps across N ...
int warp_id_mapped_x = 64 * (warp_id % 2);
// >> ... and 4 down M
int warp_id_mapped_y = 32 * (warp_id / 2);

int lds_a_start = 4 * lane_id_mapped_y + warp_id_mapped_y;
int lds_b_start = 4 * lane_id_mapped_x + warp_id_mapped_x;
float* lds_a_ptr = smem_a_ptr + lds_a_start;
float* lds_b_ptr = smem_b_ptr + lds_b_start;

// Convert from generic to .shared state space
CVTA_TO_SHARED_PTX(lds_a_addr, lds_a_ptr);
CVTA_TO_SHARED_PTX(lds_b_addr, lds_b_ptr);

// Load first fragments from shared memory
// {
// >> rows 4y .. 4y+3 of the warp tile
LDS128_PTX(frag_a[0][0], frag_a[0][1], frag_a[0][2], frag_a[0][3], lds_a_addr);
// >> rows 16+4y .. 16+4y+3
LDS128_PTX(frag_a[0][4],
           frag_a[0][5],
           frag_a[0][6],
           frag_a[0][7],
           lds_a_addr + 16 * sizeof(float));
// >> columns 4x .. 4x+3
LDS128_PTX(frag_b[0][0], frag_b[0][1], frag_b[0][2], frag_b[0][3], lds_b_addr);
// >> columns 32+4x .. 32+4x+3
LDS128_PTX(frag_b[0][4],
           frag_b[0][5],
           frag_b[0][6],
           frag_b[0][7],
           lds_b_addr + 32 * sizeof(float));
```

The article gives two reasons for this layout without spelling out the mapping: it avoids bank conflicts, and it avoids a limit on *broadcasting* a 16-byte vector to more than a few threads at once. In terms of the code: a group of eight lanes covers four values of $y$ and two of $x$. Its 16-byte loads of A ask for four different vectors and its loads of B for two, each shared by a few lanes, and the different vectors are in different banks.

**Registers are double-buffered too.** `frag_a[2][8]` and `frag_b[2][8]` hold two steps' fragments. While the FMAs of step $k$ use one, the loads of step $k + 1$ fill the other. The global loads for the next tile are issued at the start of the step, into registers, and written to the other shared memory copy only after the eight steps of arithmetic. So the K loop needs only one `__syncthreads()` per tile:

[`128x128x8.cuh`, lines 190–263](https://github.com/salykova/sgemm.cu/blob/a94d769bf5a020547271bd86e5643cc3cfc19430/src/kernels/128x128x8.cuh#L190-L263). Comments marked `>>` are added here.

```cpp
    for (int block_k = 0; block_k < n_blocks_k; block_k++) {

        // Prefetch next blocks from global memory
        // {
// >> next tile of A and B into registers; nothing waits for these yet
#pragma unroll
        for (int i = 0; i < 4; i++) {
            bool guard_m = (ldg_a_bitmask & (0x1 << i));
            LDG32_GUARD_PTX(ldg_a_buffer[i], ldg_a_ptr + ldg_a_offsets[i], (unsigned)guard_m);

            bool guard_n = (ldg_b_bitmask & (0x1 << i));
            LDG32_GUARD_PTX(ldg_b_buffer[i], ldg_b_ptr + ldg_b_offsets[i], (unsigned)guard_n);
        }
        // }
#pragma unroll
        for (int warp_k = 0; warp_k < 8; warp_k += 1) {
            // >> the fragment for the next step
            int prefetch = (warp_k + 1) % 8;
            int frag_idx = warp_k & 1;
            int frag_next_idx = (warp_k + 1) & 1;

            // Prefetch next fragments from shared memory
            // {
            LDS128_PTX(frag_a[frag_next_idx][0],
                       frag_a[frag_next_idx][1],
                       frag_a[frag_next_idx][2],
                       frag_a[frag_next_idx][3],
                       lds_a_addr + prefetch * smem_a_ld * sizeof(float));
            LDS128_PTX(frag_a[frag_next_idx][4],
                       frag_a[frag_next_idx][5],
                       frag_a[frag_next_idx][6],
                       frag_a[frag_next_idx][7],
                       lds_a_addr + (prefetch * smem_a_ld + 16) * sizeof(float));
            LDS128_PTX(frag_b[frag_next_idx][0],
                       frag_b[frag_next_idx][1],
                       frag_b[frag_next_idx][2],
                       frag_b[frag_next_idx][3],
                       lds_b_addr + prefetch * smem_b_ld * sizeof(float));
            LDS128_PTX(frag_b[frag_next_idx][4],
                       frag_b[frag_next_idx][5],
                       frag_b[frag_next_idx][6],
                       frag_b[frag_next_idx][7],
                       lds_b_addr + (prefetch * smem_b_ld + 32) * sizeof(float));
            // }

            // Update the accumulator
            // {
#pragma unroll
            // >> 8 × 8 FMAs on this step's fragment
            for (int i = 0; i < 8; i++) {
#pragma unroll
                for (int j = 0; j < 8; j++) {
                    accumulator[i][j] += frag_a[frag_idx][i] * frag_b[frag_idx][j];
                }
            }
            // }
        }

        // Store prefetched blocks to shared memory
        // {
        // >> the loads have long arrived: write them to the other copy
        STS128_PTX(ldg_a_buffer[0], ldg_a_buffer[1], ldg_a_buffer[2], ldg_a_buffer[3], sts_a_addr);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            STS32_PTX(ldg_b_buffer[i], sts_b_addr + i * 32 * sizeof(float));
        }
        // >> the one barrier of the step
        __syncthreads();
        // }

        // Switch shared memory buffers
        // >> swap both copies with one XOR each
        sts_a_addr ^= 8192;
        sts_b_addr ^= 4096;
        lds_a_addr ^= 8192;
        lds_b_addr ^= 4096;

        // Move pointers to next blocks
        ldg_a_ptr += 8;
        ldg_b_ptr += 8 * n;
```

![Global loads go out first, eight steps of FMAs overlap them and the shared memory loads of the next step, then one store, one barrier and a swap](salykov/kblock-pipeline.svg)

:::{admonition} Where the code goes past the article
:class: my-word

The article assumes $K$ is a multiple of $k_s$ and guards the edges with predicates. The code also handles any $K$: it makes the *first* tile the short one, of size $K - 8 \cdot \lfloor (K + 7)/8 - 1 \rfloor$, loads it with guards that write 0 past the end, and then every later tile is a full 8.

[`128x128x8.cuh`, lines 116–118](https://github.com/salykova/sgemm.cu/blob/a94d769bf5a020547271bd86e5643cc3cfc19430/src/kernels/128x128x8.cuh#L116-L118).

```cpp
// if (k % 8 == 0) {n_blocks_k = k/8 - 1} else {n_blocks_k = k/8;}
int n_blocks_k = (k + 7) / 8 - 1;
int first_block_k_size = k - 8 * n_blocks_k;
```

At step $k = 7$ of each tile, the prefetch reads row 0 of the copy that is about to be swapped out, and after the swap the same fragment is loaded again from the new copy. So one fragment load in eight is wasted. The 128 × 256 kernel in section 7.3 loops only to $k = 6$ and does the last step's FMAs on their own, which removes it.
:::

Before the store, every accumulator is multiplied by $\alpha$.

### 6.3 Coalesced stores through shared memory

The results don't go straight to global memory. A lane's 64 results are scattered over four 4 × 4 blocks, so a warp storing them directly would touch many separate pieces of a row. Instead each warp stages one 4 × 4 block per lane in shared memory, as a $16 \times 32$ tile of 512 floats. Then lane $\ell$ reads column $\ell$ of that tile, row by row, so each of the 16 stores writes 32 neighbouring floats of $C$. Four passes cover the four blocks.

With $\beta \ne 0$, each lane first reads its entry of $C$, with the same coalesced pattern, scales it by $\beta$ and adds it. The copy through shared memory costs little next to what coalescing saves.

![Each lane writes a 4 × 4 block into a 16 × 32 staging tile, then the warp writes whole rows of 32 floats](salykov/epilogue-staging.svg)

[`128x128x8.cuh`, lines 334–384](https://github.com/salykova/sgemm.cu/blob/a94d769bf5a020547271bd86e5643cc3cfc19430/src/kernels/128x128x8.cuh#L334-L384). Comments marked `>>` are added here.

```cpp
    uint64_t sts_c_addr;
    // >> 512 floats per warp, a 16 × 32 tile
    int sts_c_offset = 512 * warp_id + 4 * 32 * lane_id_mapped_y + 4 * lane_id_mapped_x;
    CVTA_TO_SHARED_PTX(sts_c_addr, smem_ptr + sts_c_offset);

    // >> lane l reads column l
    float* lds_c_ptr = (float*)((smem_ptr + 512 * warp_id + lane_id));

    int m_idx = blockIdx.y * 128 + warp_id_mapped_y;
    int n_idx = blockIdx.x * 128 + warp_id_mapped_x + lane_id;
    float* stg_c_ptr = C + m_idx * ldc + n_idx;

    if (m_idx < m) {
#pragma unroll 1
        // >> rows 0–3 or 16–19 of each block of 4 ...
        for (int i = 0; i < 2; ++i) {
#pragma unroll 1
            // >> ... columns 0–3 or 32–35
            for (int j = 0; j < 2; ++j) {
                __syncthreads();
#pragma unroll 2
                for (int p = 0; p < 4; ++p) {
                    // >> four st.shared.v4: the lane's 4 × 4 block
                    STS128_PTX(accumulator[i * 4 + p][j * 4],
                               accumulator[i * 4 + p][j * 4 + 1],
                               accumulator[i * 4 + p][j * 4 + 2],
                               accumulator[i * 4 + p][j * 4 + 3],
                               sts_c_addr + p * 8 * sizeof(float4));
                }
                __syncthreads();
#pragma unroll 4
                // >> 16 rows, 32 neighbouring floats per warp each time
                for (int p = 0; p < 16; ++p) {
                    int m_edge = m - (m_idx + i * 16);
                    int n_pos = n_idx + j * 32;
                    bool guard = p < m_edge && n_pos < n;
                    // if (beta != 0.0) {compute (beta*C + accumulator) and write to global memory}
                    if (beta != 0) {
                        float c;
                        LDG32_GUARD_MOV0_PTX(c,
                                             stg_c_ptr + (i * 16 + p) * n + j * 32,
                                             (unsigned)guard);
                        c *= beta;
                        STG32_GUARD_PTX(c + lds_c_ptr[p * 32],
                                        stg_c_ptr + (i * 16 + p) * n + j * 32,
                                        (unsigned)guard);
                    }
                    // if (beta == 0.0) {directly store the accumulator to global memory}
                    else {
                        STG32_GUARD_PTX(lds_c_ptr[p * 32],
                                        stg_c_ptr + (i * 16 + p) * n + j * 32,
                                        (unsigned)guard);
                    }
                }
            }
        }
    }
```

:::{admonition} Where the code and the article differ
:class: my-word

The article describes leading dimensions `lda`, `ldb` and `ldc`. The kernel uses them to set up its pointers, but it steps B by `8 * n` between tiles (line 263) and writes C with a row stride of `n` (line 368), not `ldb` and `ldc`. So it is only right when $ldb = ldc = n$, which is how the benchmark and tests call it. The 128 × 256 kernel does the same.

The `__syncthreads()` calls of the store sit inside `if (m_idx < m)`, which is decided per warp. When $M$ is not a multiple of 128, some warps of the last row of blocks skip the barrier while the others wait at it. CUDA leaves that case undefined, so the edge case relies on the hardware's behaviour.
:::

## 7. Performance

### 7.1 128 × 128 × 8

With locked clocks the kernel beats cuBLAS. With unlocked clocks it is 3 to 4% faster on average, but draws about 12% more power. Above $m = n = k = 4000$ it runs close to the power limit, the clock drops, and the lead goes. So the article judges a kernel by its power as well as its speed.

The launch asks for two blocks per SM:

[`128x128x8.cuh`, lines 4–5](https://github.com/salykova/sgemm.cu/blob/a94d769bf5a020547271bd86e5643cc3cfc19430/src/kernels/128x128x8.cuh#L4-L5).

```cpp
__global__
__launch_bounds__(256, 2) void sgemm_128x128x8(int m,
```

### 7.2 With texture loads

`tex1Dfetch` reads global memory through the texture path. A read outside the texture returns 0, so the tile loads need no predicates, which makes the code simpler and slightly faster. Each thread fetches one `float4` of A and one of B:

[`128x128x8_texld.cuh`, lines 39–45](https://github.com/salykova/sgemm.cu/blob/a94d769bf5a020547271bd86e5643cc3cfc19430/src/kernels/128x128x8_texld.cuh#L39-L45). Comments marked `>>` are added here.

```cpp
// >> two float4 cover the 8 values of K
int texld_a_offset_x = threadIdx.x % 2;
// >> 128 rows, one per pair of threads
int texld_a_offset_y = blockIdx.y * 128 + threadIdx.x / 2;
int texld_a_offset = texld_a_offset_x + texld_a_offset_y * lda / 4;

// >> 32 float4 cover 128 columns
int texld_b_offset_x = (blockIdx.x * 128) / 4 + threadIdx.x % 32;
// >> 8 rows, one per warp
int texld_b_offset_y = threadIdx.x / 32;
int texld_b_offset = texld_b_offset_x + texld_b_offset_y * ldb / 4;
```

A `float4` fetch needs both leading dimensions to be multiples of 4 and both pointers 16-byte aligned. The host code checks that and uses the plain kernel otherwise:

[`sgemm.cuh`, lines 49–89](https://github.com/salykova/sgemm.cu/blob/a94d769bf5a020547271bd86e5643cc3cfc19430/src/sgemm.cuh#L49-L89). Comments marked `>>` are added here.

```cpp
#else
    dim3 grid;
    dim3 threads(256);
    grid.x = div_ceil(n, 128);
    grid.y = div_ceil(m, 128);
    // >> lda and ldb multiples of 4, A and B 16-byte aligned
    bool is_aligned = (((unsigned)lda & 3u) == 0) && (((unsigned)ldb & 3u) == 0)
                      && (((unsigned long)A & 15u) == 0) && (((unsigned long)B & 15u) == 0);
    if (is_aligned) {
        memset(&texDesc, 0, sizeof(texDesc));
        texDesc.readMode = cudaReadModeElementType;
        texDesc.normalizedCoords = 0;
        memset(&resDesc, 0, sizeof(resDesc));
        resDesc.resType = cudaResourceTypeLinear;
        resDesc.res.linear.desc.f = cudaChannelFormatKindFloat;
        resDesc.res.linear.desc.x = 32;
        resDesc.res.linear.desc.y = 32;
        resDesc.res.linear.desc.z = 32;
        resDesc.res.linear.desc.w = 32;
        resDesc.res.linear.devPtr = A;
        resDesc.res.linear.sizeInBytes = m * lda * sizeof(float);
        cudaCreateTextureObject(&tex_a, &resDesc, &texDesc, NULL);
        resDesc.res.linear.devPtr = B;
        resDesc.res.linear.sizeInBytes = k * ldb * sizeof(float);
        cudaCreateTextureObject(&tex_b, &resDesc, &texDesc, NULL);
        sgemm_texld_128x128x8<<<grid, threads>>>(m,
                                                 n,
                                                 k,
                                                 *alpha,
                                                 tex_a,
                                                 lda,
                                                 tex_b,
                                                 ldb,
                                                 *beta,
                                                 C,
                                                 ldc);
        cudaDestroyTextureObject(tex_a);
        cudaDestroyTextureObject(tex_b);
    } else {
        sgemm_128x128x8<<<grid, threads>>>(m, n, k, *alpha, A, lda, B, ldb, *beta, C, ldc);
    }
#endif
```

### 7.3 128 × 256 × 8 with cp.async

This kernel doubles $n_s$ and uses `cp.async.ca.shared.global` to copy straight from global to shared memory, so the next tile no longer occupies registers on its way. Each warp tile becomes $64 \times 64$ and each thread holds a $16 \times 8$ accumulator. The A tile is still transposed: each `cp.async` moves a single float to its transposed place.

[`helper_cuda ptx.h`, lines 57–73](https://github.com/salykova/sgemm.cu/blob/a94d769bf5a020547271bd86e5643cc3cfc19430/common/helper_cuda%20ptx.h#L57-L73).

```cpp
#define CP_ASYNC_GUARD_PTX(addr, ptr, guard)                          \
    {                                                                 \
        asm volatile("{.reg .pred p;\n\t"                             \
                     "setp.ne.u32 p, %2, 0;\n\t"                      \
                     "@p cp.async.ca.shared.global [%0], [%1], 4;}\n" \
                     :                                                \
                     : "l"(addr), "l"(ptr), "r"(guard));              \
    }

#define CP_ASYNC_IGNORE_SRC_PTX(addr, ptr, guard)                     \
    {                                                                 \
        asm volatile("{.reg .pred p;\n\t"                             \
                     "setp.eq.u32 p, %2, 0;\n\t"                      \
                     "cp.async.ca.shared.global [%0], [%1], 4, p;}\n" \
                     :                                                \
                     : "l"(addr), "l"(ptr), "r"(guard));              \
    }
```

[`128x256x8.cuh`, lines 166–247](https://github.com/salykova/sgemm.cu/blob/a94d769bf5a020547271bd86e5643cc3cfc19430/src/kernels/128x256x8.cuh#L166-L247). Comments marked `>>` are added here.

```cpp
    for (int block_ks = 0; block_ks < n_blocks_k; block_ks++) {
#pragma unroll
        // >> steps 0 to 6 prefetch; the last step is done after the loop
        for (int warp_k = 0; warp_k < 7; warp_k += 1) {
            unsigned prefetch = warp_k + 1;
            unsigned frag_idx = warp_k & 1;
            unsigned frag_next_idx = (warp_k + 1) & 1;

            LDS128_PTX(frag_b[frag_next_idx][0],
                       frag_b[frag_next_idx][1],
                       frag_b[frag_next_idx][2],
                       frag_b[frag_next_idx][3],
                       lds_b_addr + prefetch * smem_b_ld * sizeof(float));
            LDS128_PTX(frag_b[frag_next_idx][4],
                       frag_b[frag_next_idx][5],
                       frag_b[frag_next_idx][6],
                       frag_b[frag_next_idx][7],
                       lds_b_addr + (prefetch * smem_b_ld + 32) * sizeof(float));

            LDS128_PTX(frag_a[frag_next_idx][0],
                       frag_a[frag_next_idx][1],
                       frag_a[frag_next_idx][2],
                       frag_a[frag_next_idx][3],
                       lds_a_addr + prefetch * smem_a_ld * sizeof(float));
            LDS128_PTX(frag_a[frag_next_idx][4],
                       frag_a[frag_next_idx][5],
                       frag_a[frag_next_idx][6],
                       frag_a[frag_next_idx][7],
                       lds_a_addr + (prefetch * smem_a_ld + 16) * sizeof(float));

            LDS128_PTX(frag_a[frag_next_idx][8],
                       frag_a[frag_next_idx][9],
                       frag_a[frag_next_idx][10],
                       frag_a[frag_next_idx][11],
                       lds_a_addr + (prefetch * smem_a_ld + 32) * sizeof(float));

            LDS128_PTX(frag_a[frag_next_idx][12],
                       frag_a[frag_next_idx][13],
                       frag_a[frag_next_idx][14],
                       frag_a[frag_next_idx][15],
                       lds_a_addr + (prefetch * smem_a_ld + 48) * sizeof(float));

            // >> the copies for the next tile go out during the first four steps
            if (warp_k < 4) {
                bool guard = ldg_a_bitmask & (0x1 << warp_k);
                CP_ASYNC_GUARD_PTX(sts_a_addr + warp_k * 32 * sizeof(float),
                                   ldg_a_ptr + ldg_a_offsets[warp_k],
                                   (unsigned)guard)

                guard = ldg_b_bitmask & (0x1 << 0);
                CP_ASYNC_GUARD_PTX(sts_b_addr + warp_k * 2 * 256 * sizeof(float),
                                   ldg_b_ptr + warp_k * 2 * ldb,
                                   (unsigned)guard)
                guard = ldg_b_bitmask & (0x1 << 1);
                CP_ASYNC_GUARD_PTX(sts_b_addr + (warp_k * 2 * 256 + 128) * sizeof(float),
                                   ldg_b_ptr + warp_k * 2 * ldb + 128,
                                   (unsigned)guard)
            }


#pragma unroll
            for (int i = 0; i < 16; i++) {
#pragma unroll
                for (int j = 0; j < 8; j++) {
                    accumulator[i][j] += frag_a[frag_idx][i] * frag_b[frag_idx][j];
                }
            }
        }

#pragma unroll
        for (int i = 0; i < 16; i++) {
#pragma unroll
            for (int j = 0; j < 8; j++) {
                accumulator[i][j] += frag_a[1][i] * frag_b[1][j];
            }
        }

        // >> wait for every cp.async of this thread, then the one barrier
        WAIT_ALL_PTX;
        __syncthreads();

        sts_a_addr ^= 8192;
        sts_b_addr ^= 8192;
        lds_a_addr ^= 8192;
        lds_b_addr ^= 8192;
```

Putting `cp.async` into the 128 × 128 kernel alone made it slower. The article suggests that `cp.async` has a longer latency, or that the compiler optimises it less well. Together with the larger tile it wins on both speed and power.

### 7.4 Which kernel runs

The final dispatch uses 128 × 128 × 8 when $m$ and $n$ are both at most 2500, and 128 × 256 × 8 otherwise. That holds on Ampere and later. On older GPUs, which have no `cp.async`, the host code uses the texture kernel when the alignment check passes and the plain 128 × 128 × 8 kernel when it fails:

[`sgemm.cuh`, lines 35–48](https://github.com/salykova/sgemm.cu/blob/a94d769bf5a020547271bd86e5643cc3cfc19430/src/sgemm.cuh#L35-L48).

```cpp
#if GPUCC >= 80
    static_assert(__CUDACC_VER_MAJOR__ > 11
                      || ((__CUDACC_VER_MAJOR__ == 11) && (__CUDACC_VER_MINOR__ >= 5)),
                  "For devices with compute compatibility >= 80, install CUDA >= 11.5");
    dim3 grid;
    dim3 threads(256);
    grid.y = div_ceil(m, 128);
    if (m > 2500 || n > 2500) {
        grid.x = div_ceil(n, 256);
        sgemm_128x256x8<<<grid, threads>>>(m, n, k, *alpha, A, lda, B, ldb, *beta, C, ldc);
    } else {
        grid.x = div_ceil(n, 128);
        sgemm_128x128x8<<<grid, threads>>>(m, n, k, *alpha, A, lda, B, ldb, *beta, C, ldc);
    }
```

## Licence

The code above is from [sgemm.cu](https://github.com/salykova/sgemm.cu), copyright (c) 2024 Aman Salykov, used under its [MIT licence](https://github.com/VerySmallBrain/llm-systems/blob/main/LICENSE-sgemm-cu).
