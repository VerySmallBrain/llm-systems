# tcgen05 for dummies

:::{admonition} Overview
:class: overview

- Six versions of a BF16 matrix multiplication for the B200, in plain CUDA and inline PTX, go from 255 TFLOP/s to 1,476 TFLOP/s, 98% of cuBLAS at size 4096.
- Blackwell's new pieces do most of it: `tcgen05.mma`, which reads both operands from shared memory and writes its result to a new *tensor memory*, the 128-byte swizzle, and the 2-SM MMA that splits one multiply over two SMs.
- The rest is the familiar Hopper machinery: a pipeline of TMA loads, warp specialisation, and persistent blocks with two accumulators.
:::

This page follows the structure of gau-nernst's [tcgen05 for dummies](https://gau-nernst.github.io/tcgen05/) (21 December 2025, with its swizzle section corrected on 8 April 2026), in new words.

**About the code.** The article's own kernels are in the repository [learn-cuda](https://github.com/gau-nernst/learn-cuda/tree/3b90ac9b3f624bdf1f6f78d02dcd533675d36573/02e_matmul_sm100), at the commit the article pins, `3b90ac9`. That repository has no licence, so none of its code is reproduced here: each section links to its file instead. Where NVIDIA's [CUTLASS](https://github.com/NVIDIA/cutlass) does the same thing, its code is quoted in its place, under its BSD-3-Clause licence, at commit `c01754f`:

| Article | Closest NVIDIA code |
|---|---|
| v1, v2: one stage, TMA, tensor memory, swizzle | [`02_mma_tma_sm100.cu`](https://github.com/NVIDIA/cutlass/blob/c01754ffdfe8dfb16b5e26b73ffea8028f687a55/examples/cute/tutorial/blackwell/02_mma_tma_sm100.cu), CuTe C++ |
| v3: pipelining | [`fp16_gemm_0.py`](https://github.com/NVIDIA/cutlass/blob/c01754ffdfe8dfb16b5e26b73ffea8028f687a55/examples/python/CuTeDSL/cute/blackwell/tutorial/tutorial_gemm/fp16_gemm_0.py), CuTe DSL |
| v4: warp specialisation | [`fp16_gemm_2.py`](https://github.com/NVIDIA/cutlass/blob/c01754ffdfe8dfb16b5e26b73ffea8028f687a55/examples/python/CuTeDSL/cute/blackwell/tutorial/tutorial_gemm/fp16_gemm_2.py) |
| v5: 2-SM MMA | [`04_mma_tma_2sm_sm100.cu`](https://github.com/NVIDIA/cutlass/blob/c01754ffdfe8dfb16b5e26b73ffea8028f687a55/examples/cute/tutorial/blackwell/04_mma_tma_2sm_sm100.cu) and [`fp16_gemm_1.py`](https://github.com/NVIDIA/cutlass/blob/c01754ffdfe8dfb16b5e26b73ffea8028f687a55/examples/python/CuTeDSL/cute/blackwell/tutorial/tutorial_gemm/fp16_gemm_1.py) |
| v6: persistent, two accumulators | [`fp16_gemm_3.py`](https://github.com/NVIDIA/cutlass/blob/c01754ffdfe8dfb16b5e26b73ffea8028f687a55/examples/python/CuTeDSL/cute/blackwell/tutorial/tutorial_gemm/fp16_gemm_3.py) |

NVIDIA's files use FP16 where the article uses BF16. On Blackwell both go through the same instruction kind, so the code is otherwise the same. They are the closest match, not the same code: CuTe builds the descriptors and layouts that the article writes out bit by bit. Where only the article's own code shows a step, the page says so.

NVIDIA's full persistent kernel, `dense_gemm_persistent.py`, has the same design as the article's last version. It is taken apart on its own pages, with that version beside it: {doc}`complete source <gau-nernst/source>`, {doc}`sizes <gau-nernst/sizes>`, {doc}`tensor trace <gau-nernst/tensor_trace>`, {doc}`scheduler <gau-nernst/scheduler>` and {doc}`pipelines <gau-nernst/pipelines>`. A sixth page, {doc}`Beside NVIDIA's CuTe DSL <gau-nernst/cute-dsl>`, gives NVIDIA's kernel the article's sizes and compares the two stage by stage. The diagrams are drawn for this page.

**The running example.**

| | Value |
|---|---|
| Operation | $C = AB^\top$, BF16 in and out, FP32 accumulation |
| Layouts | A is $M \times K$ and B is $N \times K$, both K-major, as in PyTorch's `nn.Linear` |
| Size | $M = N = K = 4096$ |
| GPU | B200 on Modal, 148 SMs |
| Reference | cuBLAS through PyTorch 2.9.1 and CUDA 13: 1,506.74 TFLOP/s |

## 1. Recap: a fast matrix multiplication

$C$ is cut into tiles, and each block owns one. It walks along K, loading a tile of A and a tile of B and multiplying them. There are many good reasons to tile. The article gives what it calls a "dumb" one: the Tensor Cores are themselves a small matrix multiply engine, so the problem is cut into pieces that suit them.

What changes from one GPU generation to the next is the instruction for each half:

| | Load | Compute |
|---|---|---|
| Ampere (sm80) | `cp.async` | `mma` |
| Hopper (sm90) | TMA, `cp.async.bulk.tensor` | `wgmma.mma_async` |
| Blackwell (sm100) | TMA | `tcgen05.mma` |

## 2. A basic tcgen05 kernel

### 2.1 TMA and mbarrier

`cp.async` moves at most 16 bytes per thread per instruction. TMA moves a whole tile, issued by one thread, described on the host by a *tensor map*. `cuTensorMapEncodeTiled` takes the global shape, the global strides in bytes (the innermost has an implied stride of one element), the box to copy and the data type. The kernel gives TMA only the coordinates of the box.

TMA works in what PTX calls the *async proxy*. The article's picture of that is a separate device: the threads of the CTA and TMA only see each other's data after an explicit synchronisation. The barrier below is that synchronisation.

An *mbarrier* is an 8-byte word in shared memory with two counts:

- **arrivals**, set when it is created. For a TMA load it is 1, the thread that issues the copy.
- **transaction bytes**, raised by `mbarrier.arrive.expect_tx` and lowered as the copied bytes land.

When both reach zero, the current *phase* completes and the next begins. A wait names the phase by its parity, 0 or 1, and a waiting thread flips its own parity bit each time.

NVIDIA's single-stage tutorial does exactly this, with one barrier for TMA and one for the MMA:

[`02_mma_tma_sm100.cu`, lines 286–337](https://github.com/NVIDIA/cutlass/blob/c01754ffdfe8dfb16b5e26b73ffea8028f687a55/examples/cute/tutorial/blackwell/02_mma_tma_sm100.cu#L286-L337). Comments marked `>>` are added here.

```cpp
// Barrier Initialization
// Barriers in SMEM initialized by a single thread.
if (elect_one_warp && elect_one_thr) {
  cute::initialize_barrier(shared_storage.mma_barrier, /* num_ctas */ 1);
  // >> one arrival: the thread that issues TMA
  cute::initialize_barrier(shared_storage.tma_barrier, /* num_threads */ 1);
}
// >> each side keeps its own parity bit
int mma_barrier_phase_bit = 0;  // Each barrier has an associated phase_bit.
int tma_barrier_phase_bit = 0;  // Each barrier has an associated phase_bit.
__syncthreads();                // Make sure all threads observe barrier initialization.

// Step 2: The Mainloop.

// Set mma accumulate option to zero so that the first MMA instruction will clear the TMEM accumulator.
tiled_mma.accumulate_ = UMMA::ScaleOut::Zero;

// Execute a MmaTile_M x MmaTile_N x GEMM_K GEMM
for (int k_tile = 0; k_tile < size<3>(tCgA); ++k_tile)
{
  // Step 2a: Load A and B tiles

  // TMA Load Operations:
  // - Execute asynchronous TMA loads with single thread
  // - Set transaction bytes and execute with barrier
  if (elect_one_warp && elect_one_thr) {
    // >> arrive and announce the bytes; the copies then count them down
    cute::set_barrier_transaction_bytes(shared_storage.tma_barrier, tma_transaction_bytes);
    copy(tma_atom_A.with(shared_storage.tma_barrier), tAgA(_,k_tile), tAsA); // Load MmaTile_M x MmaTile_K A tile
    copy(tma_atom_B.with(shared_storage.tma_barrier), tBgB(_,k_tile), tBsB); // Load MmaTile_N x MmaTile_K B tile
  }

  // Step 2b: Execute the MMAs for this tile

  // Wait for TMA loads to SMEM to complete
  // >> wait until this phase completes, then flip the bit
  cute::wait_barrier(shared_storage.tma_barrier, tma_barrier_phase_bit);
  tma_barrier_phase_bit ^= 1;

  // tcgen05.mma instructions require single-thread execution:
  // - Only one warp performs the MMA-related loop operations
  // - CuTe operations internally manage the single-thread execution of tcgen05.mma and tcgen05.cp
  // - No explicit elect_one_sync region is needed from the user
  if (elect_one_warp) {
    // Execute a MmaTile_M x MmaTile_N x MmaTile_K GEMM
    for (int k_block = 0; k_block < size<2>(tCrA); ++k_block) {
      gemm(tiled_mma, tCrA(_,_,k_block), tCrB(_,_,k_block), tCtAcc);
      tiled_mma.accumulate_ = UMMA::ScaleOut::One;
    }
    // Ensure MMAs are completed, only then we can reuse the A and B SMEM.
    // >> tcgen05.commit: the barrier completes when the MMAs have finished
    cutlass::arch::umma_arrive(&shared_storage.mma_barrier);
  }
  // Wait MMAs to complete to avoid overwriting the A and B SMEM.
  // >> only then may the next load overwrite A and B
  cute::wait_barrier(shared_storage.mma_barrier, mma_barrier_phase_bit);
  mma_barrier_phase_bit ^= 1;
}
```

### 2.2 Acquire and release

The wait is an *acquire* and the arrive a *release*. Writes made before a release are visible to whoever acquires after it, so once the wait returns, the bytes TMA wrote are safe to read by `tcgen05.mma` or by ordinary loads. Both qualifiers are the default for these instructions, but the article writes `.acquire` and `.release` out anyway, a habit from its author's multi-GPU HIP kernels.

### 2.3 Deciphering tcgen05

**Three generations of MMA.**

| | Instruction | A and B | C and D | Largest BF16 shape |
|---|---|---|---|---|
| Ampere | `mma` | registers | registers | m16n8k16 |
| Hopper | `wgmma` | shared memory | registers | m64n256k16 |
| Blackwell | `tcgen05.mma` | shared memory (A may be in tensor memory) | tensor memory | m128n256k16 |

The K of one instruction stays at 32 bytes, 16 BF16 values, while M and N grow. So each byte loaded feeds more multiply-adds.

**Tensor memory.** Each SM has 128 lanes by 512 columns of 32-bit cells, for FP32 or INT32 accumulators. It is allocated in whole columns, always all 128 lanes, by one warp, which gets back an address in shared memory. The kernel must free it before it exits. Threads reach it with `tcgen05.ld` and `tcgen05.st`, and `tcgen05.cp` copies into it from shared memory. In the article's experience a single allocation always starts at address 0.

![Tensor memory as 128 lanes by 512 columns, two accumulators of 256 columns, and the quarter of lanes each warp can read](gau-nernst/tmem.svg)

[`02_mma_tma_sm100.cu`, lines 229–244](https://github.com/NVIDIA/cutlass/blob/c01754ffdfe8dfb16b5e26b73ffea8028f687a55/examples/cute/tutorial/blackwell/02_mma_tma_sm100.cu#L229-L244). Comments marked `>>` are added here.

```cpp
// TMEM Allocation
// On SM100 architecture, accumulators are stored exclusively in tensor memory (TMEM).
// ThrMma's make_fragment_C() creates a TMEM tensor with the appropriate layout for the accumulator.
Tensor tCtAcc = cta_mma.make_fragment_C(tCgC);    // (MmaC, NumMma_M, NumMma_N)

uint32_t elect_one_thr  = cute::elect_one_sync();
uint32_t elect_one_warp = (threadIdx.x / 32 == 0);

// >> the 1-SM allocator
using TmemAllocator = cute::TMEM::Allocator1Sm;
TmemAllocator tmem_allocator{};

if (elect_one_warp) {
  // >> one warp allocates all 512 columns and writes the address to shared memory
  tmem_allocator.allocate(cute::TMEM::Sm100TmemCapacityColumns, &shared_storage.tmem_base_ptr);
}
// >> everyone waits for it
__syncthreads(); // Wait for all threads until warp0 allocates TMEM
tCtAcc.data() = shared_storage.tmem_base_ptr;
```

**The instruction descriptor.** A 32-bit word describes the multiply: the accumulator type (FP32), the types of A and B (BF16), and the shape, $N/8$ and $M/16$, each in its own bits. The article's v1 builds it by hand ([`matmul_v1.cu`](https://github.com/gau-nernst/learn-cuda/blob/3b90ac9b3f624bdf1f6f78d02dcd533675d36573/02e_matmul_sm100/matmul_v1.cu#L62)). In CuTe the MMA atom carries the same information, and the descriptor is built from it:

[`02_mma_tma_sm100.cu`, lines 410–412](https://github.com/NVIDIA/cutlass/blob/c01754ffdfe8dfb16b5e26b73ffea8028f687a55/examples/cute/tutorial/blackwell/02_mma_tma_sm100.cu#L410-L412). Comments marked `>>` are added here.

```cpp
// >> F16/BF16 inputs; A, B and accumulator types
TiledMMA tiled_mma = make_tiled_mma(SM100_MMA_F16BF16_SS<TypeA, TypeB, TypeC,                 // Mma's A, B, and Accumulator types
                                                         // >> M = 128, N = 256
                                                         128, 256,                            // Mma M and N dimensions
                                                         // >> both K-major
                                                         UMMA::Major::K, UMMA::Major::K>{});  // A and B layouts
```

**Issuing the MMA.** One thread issues `tcgen05.mma` with the accumulator's tensor memory address, descriptors for A and B, the instruction descriptor, and a flag that says whether to add to the accumulator. The first K step of a tile sets it to 0. `tcgen05.commit` then arrives on an mbarrier when every MMA issued before it is done. In the CuTe tutorial, that is `accumulate_ = Zero` before the loop, `One` after the first MMA, and `umma_arrive` (lines 299 to 332 above).

**The shared memory descriptor.** Each operand is passed as a 64-bit descriptor of its shared memory layout, and that is where the article got stuck. The layouts are built from *core matrices* of 8 rows by 16 bytes, and two strides join them: the *leading byte offset* (LBO) and the *stride byte offset* (SBO).

The article's first guess set LBO to 16 bytes and SBO to $8 \cdot B_K \cdot 2$ bytes, thinking of a plain row-major tile, and the results were wrong. The PTX diagrams of the canonical layouts didn't make the meaning clear. The key, from Modular's write-up, is that every core matrix must be contiguous in shared memory: 8 rows of 16 bytes in one 128-byte piece. So a K-major tile without swizzle has to be stored as columns of core matrices, not as rows.

![A K-major tile without swizzle as core matrices: each 8 × 16-byte block contiguous, SBO between row groups, LBO between 16-byte columns](gau-nernst/core-matrices.svg)

With that layout, SBO is 128 bytes, from one group of 8 rows to the next, and LBO is the height of the tile times 16 bytes, from one 16-byte column of K to the next. One K16 MMA reads two such columns, 32 bytes of K.

TMA can write the layout in two ways: $B_K/8$ two-dimensional copies with a box of $8 \times B_M$, or one three-dimensional copy over a view of A as $(8, M, K/8)$ with strides of $2K$ and 16 bytes and a box of $(8, B_M, B_K/8)$. The article's v1 has both ([`matmul_v1.cu`](https://github.com/gau-nernst/learn-cuda/blob/3b90ac9b3f624bdf1f6f78d02dcd533675d36573/02e_matmul_sm100/matmul_v1.cu#L100-L116) for the descriptor, [lines 169–171](https://github.com/gau-nernst/learn-cuda/blob/3b90ac9b3f624bdf1f6f78d02dcd533675d36573/02e_matmul_sm100/matmul_v1.cu#L169-L171) for the 3D tensor map). NVIDIA's examples never use this unswizzled layout for a GEMM, because CuTe picks the 128-byte swizzle of section 3 whenever a tile is wide enough, so there is no NVIDIA code to show here.

| Version | TFLOP/s | Share of cuBLAS |
|---|---|---|
| v1a: 2D TMA, 16-byte columns | 254.62 | 17% |
| v1b: 3D TMA, 16-byte columns | 252.81 | 17% |

The 3D copy was slightly slower here, and slightly faster with the 128-byte swizzle below, so some TMA layouts simply run better than others.

:::{admonition} Going further
:class: my-more

The article's descriptor also sets bit 46. On Blackwell the shared memory descriptor has a fixed *version* field there, which Hopper's descriptor doesn't have, and the swizzle mode moved to bits 61 to 63. That is why the 128-byte swizzle is the value 2 at bit 61 here, while Pranjal's Hopper kernel sets bit 62 for the same mode. CuTe's `UMMA::SmemDescriptor` fills both fields for you.
:::

### 2.4 The epilogue

A 128-row accumulator needs at least four warps to read it, even though TMA and MMA each need only one thread. The reason, from the PTX rules rather than the article, is that warp $w$ may reach only lanes $32(w \bmod 4)$ to $32(w \bmod 4) + 31$ of tensor memory.

The article reads 8 FP32 values per thread at a time with `tcgen05.ld.32x32b.x8`. The address has the lane in its upper 16 bits and the column in its lower 16. For each chunk: a `tcgen05.fence::after_thread_sync`, the load, a `tcgen05.wait::ld`, a conversion to BF16 that packs 8 values into 16 bytes, and a 16-byte store to global memory, which isn't coalesced. That runs $B_N / 8$ times. The article also had this fence in its main loop, copied from DeepGEMM, and wasn't sure it was needed there. In the article's tests this direct store was faster than a TMA store. Then, after a `__syncthreads()`, one warp frees the tensor memory.

The CuTe tutorial does the same with a copy atom for `tcgen05.ld`, here one 32-bit column per load, and adds $\beta C$:

[`02_mma_tma_sm100.cu`, lines 339–370](https://github.com/NVIDIA/cutlass/blob/c01754ffdfe8dfb16b5e26b73ffea8028f687a55/examples/cute/tutorial/blackwell/02_mma_tma_sm100.cu#L339-L370). Comments marked `>>` are added here.

```cpp
  // Step 3: The Epilogue.

  // Create the tiled copy operation for the accumulator (TMEM -> RMEM)
  // >> tcgen05.ld 32 lanes × 32 bits, repeated
  TiledCopy tiled_t2r_copy = make_tmem_copy(SM100_TMEM_LOAD_32dp32b1x{}, tCtAcc);
  ThrCopy   thr_t2r_copy   = tiled_t2r_copy.get_slice(threadIdx.x);

  Tensor tDgC = thr_t2r_copy.partition_D(tCgC);                   // (CpyD, NumCpy_M, NumCpy_N)
  Tensor tDrC = make_fragment_like(tDgC);                         // (CpyD, NumCpy_M, NumCpy_N)
  // Load C tensor GMEM -> RMEM
  copy(tDgC, tDrC);

  Tensor tDtAcc = thr_t2r_copy.partition_S(tCtAcc);               // (CpyS, NumCpy_M, NumCpy_N)
  Tensor tDgD   = thr_t2r_copy.partition_D(tCgD);                 // (CpyD, NumCpy_M, NumCpy_N)
  using AccType = typename decltype(tCtAcc)::value_type;
  Tensor tDrAcc = make_tensor<AccType>(shape(tDgD));              // (CpyD, NumCpy_M, NumCpy_N)
  // Load TMEM -> RMEM
  // >> TMEM to registers
  copy(tiled_t2r_copy, tDtAcc, tDrAcc);

  // AXPBY RMEM -> RMEM: tDrC = alpha * tDrAcc + beta * tDrC
  axpby(alpha, tDrAcc, beta, tDrC);
  // Store RMEM -> GMEM
  // >> registers to global memory, no staging
  copy(tDrC, tDgD);

  __syncthreads();

  // Release the right to allocate before deallocations so that the next CTA can rasterize
  // Then deallocate TMEM
  if (elect_one_warp) {
    // >> let the next CTA on this SM allocate, then free
    tmem_allocator.release_allocation_lock();
    tmem_allocator.free(shared_storage.tmem_base_ptr, cute::TMEM::Sm100TmemCapacityColumns);
  }
}
```

## 3. 128-byte loads and swizzling

Swizzling shuffles data in shared memory so that reads which happen together fall in different memory banks. The 128-byte swizzle is the widest TMA offers. TMA swizzles in 16-byte chunks: within each 128-byte row, the eight chunks are permuted by the row's position in a group of 8. Each row now holds 64 BF16 values of K.

![Chunk c of row r goes to chunk c XOR (r mod 8)](gau-nernst/swizzle-128b.svg)

The rule for the layout grows with it. Without a swizzle, each piece of 8 rows × 16 bytes has to be contiguous. With the 128-byte swizzle, each piece of 8 rows × 128 bytes is, shuffled inside in units of 16 bytes. The 64-byte and 32-byte modes shuffle less. The row that decides the shuffle is still 128 bytes of shared memory, so there two or four rows of the box share it.

All the canonical layouts, from no swizzle to 128 bytes, have the shape $((8, m), (16\text{ B}, 2k))$ and differ only in their strides. For the 128-byte mode, SBO is $8 \times 128 = 1{,}024$ bytes. LBO needn't be set, because PTX takes it as 1, one step of 16 bytes. The changes in the kernel are small:

- **Tensor map:** an inner dimension of 64 elements, 128 bytes, and `CU_TENSOR_MAP_SWIZZLE_128B`. In 3D the view is $(64, M, K/64)$ with strides of $2K$ and 128 bytes and a box of $(64, B_M, B_K/64)$.
- **Descriptor:** SBO = 1,024, and swizzle mode 2 in bits 61 to 63.
- **MMA:** inside each 64-wide column, two K16 MMAs 32 bytes apart. Across columns, a step of $B_M \cdot 128$ bytes. The descriptor holds one address, and it is worked out as if nothing were shuffled, from the first row. The hardware finds the other rows.

In CuTe this is one layout atom, and the layout it gives prints as `Sw<3,4,3>`, the same 3-bit XOR of 16-byte chunks:

[`02_mma_tma_sm100.cu`, lines 468–475](https://github.com/NVIDIA/cutlass/blob/c01754ffdfe8dfb16b5e26b73ffea8028f687a55/examples/cute/tutorial/blackwell/02_mma_tma_sm100.cu#L468-L475). Comments marked `>>` are added here.

```cpp
// A and B tensors are swizzled in SMEM to improve MMA performance.
//  * However, expressing swizzled layouts is very hard.
//  * CuTe provides tile_to_mma_shape functions for SM100 to create swizzled layouts for post-partitioned Mma Shapes
// >> the K-major 128-byte swizzle atom, tiled to the MMA's shape
auto sA_layout = UMMA::tile_to_mma_shape(UMMA::Layout_K_SW128_Atom<TypeA>{}, mma_shape_A);
auto sB_layout = UMMA::tile_to_mma_shape(UMMA::Layout_K_SW128_Atom<TypeB>{}, mma_shape_B);

// Print and inspect sA_layout and sB_layout for this example.
// >> Sw<3,4,3>: XOR bits 4–6 of the byte address with bits 7–9
print("sA_layout:\t"); print(sA_layout); print("\n");      // sA_layout:   Sw<3,4,3> o smem_ptr[16b](unset) o ((_128,_16),_1,_4):((_64,_1),_0,_16)
```

[`02_mma_tma_sm100.cu`, lines 246–251](https://github.com/NVIDIA/cutlass/blob/c01754ffdfe8dfb16b5e26b73ffea8028f687a55/examples/cute/tutorial/blackwell/02_mma_tma_sm100.cu#L246-L251). Comments marked `>>` are added here.

```cpp
if (thread0()) {
  print("tCsA:\t"); print(tCsA); print("\n");     // tCsA:   Sw<3,4,3>_smem_ptr[16b](SMEM_ADDR_A) o ((_128,_16),_1,_4):((_64,_1),_0,_16)
  print("tCsB:\t"); print(tCsB); print("\n");     // tCsB:   Sw<3,4,3>_smem_ptr[16b](SMEM_ADDR_B) o ((_256,_16),_1,_4):((_64,_1),_0,_16)
  // >> descriptors, one per K16 step, two apart in units of 16 bytes: 32 bytes
  print("tCrA:\t"); print(tCrA); print("\n");     // tCrA:   UMMA::DescriptorIterator o (_1,_1,_4):(_0,_0,_2)
  print("tCrB:\t"); print(tCrB); print("\n");     // tCrB:   UMMA::DescriptorIterator o (_1,_1,_4):(_0,_0,_2)
  print("tCtAcc:\t"); print(tCtAcc); print("\n"); // tCtAcc: tmem_[32b](TMEM_ADDR) o ((_128,_256),_1,_1):((_65536,_1),_0,_0)
```

| Version | TFLOP/s | Share of cuBLAS |
|---|---|---|
| v2a: 2D TMA, 128-byte swizzle | 681.20 | 45% |
| v2b: 3D TMA, 128-byte swizzle | 695.43 | 46% |

That is 2.7 times v1. The article makes three remarks. First, the code never computes a swizzled address: it only sets the tensor map and the descriptor, and stays right as long as TMA and the MMA agree. Second, the gain is probably not from bank conflicts. Each core matrix in v1 already spans all 32 banks. (That assumes the MMA reads one core matrix at a time, which isn't documented.) More likely the wider rows make TMA itself faster, though without Nsight Compute on Modal the article couldn't check. Third, the 128-byte mode is less about the swizzle itself than about the wider tile it allows.

## 4. Pipelining

The next change gives each of several stages its own shared memory buffer and its own mbarrier, and keeps loads for the coming stages in flight while the current one is multiplied. That is the Ampere-style pipeline: one thread issues everything, but the loads run ahead.

The article doesn't say how many stages it uses. Its v3 has two, with $B_N = 256$ and $B_K = 128$ ([`matmul_v3.cu`](https://github.com/gau-nernst/learn-cuda/blob/3b90ac9b3f624bdf1f6f78d02dcd533675d36573/02e_matmul_sm100/matmul_v3.cu#L242)). NVIDIA's first CuTe DSL tutorial is the same design with four stages: warp 0 issues the TMA loads and the MMAs, and `prefetch_stages` lets the loads run two stages ahead.

[`fp16_gemm_0.py`, lines 62–70](https://github.com/NVIDIA/cutlass/blob/c01754ffdfe8dfb16b5e26b73ffea8028f687a55/examples/python/CuTeDSL/cute/blackwell/tutorial/tutorial_gemm/fp16_gemm_0.py#L62-L70).

```py
io_dtype = cutlass.Float16
acc_dtype = cutlass.Float32
mma_inst_shape_mnk = (128, 256, 16)
mma_tiler_mnk = (128, 256, 64)
threads_per_cta = 128

# Pipeline stage configuration
ab_stages = 4
acc_stage = 1
```

[`fp16_gemm_0.py`, lines 135–154](https://github.com/NVIDIA/cutlass/blob/c01754ffdfe8dfb16b5e26b73ffea8028f687a55/examples/python/CuTeDSL/cute/blackwell/tutorial/tutorial_gemm/fp16_gemm_0.py#L135-L154). Comments marked `>>` are added here.

```py
# Pipeline configuration
num_tma_copy_bytes = cute.size_in_bytes(
    io_dtype, cute.select(a_smem_layout, mode=[0, 1, 2])
) + cute.size_in_bytes(io_dtype, cute.select(b_smem_layout, mode=[0, 1, 2]))
# >> one barrier pair per stage, counting TMA bytes and MMA commits
ab_producer, ab_consumer = pipeline.PipelineTmaUmma.create(
    num_stages=ab_stages,
    producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
    consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
    tx_count=num_tma_copy_bytes,
    barrier_storage=storage.ab_mbar_ptr.data_ptr(),
).make_participants()
# >> one more barrier: the accumulator is complete
acc_producer, acc_consumer = pipeline.PipelineUmmaAsync.create(
    num_stages=acc_stage,
    producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
    consumer_group=pipeline.CooperativeGroup(
        pipeline.Agent.Thread,
        threads_per_cta,
    ),
    barrier_storage=storage.acc_mbar_ptr.data_ptr(),
).make_participants()
```

[`fp16_gemm_0.py`, lines 232–270](https://github.com/NVIDIA/cutlass/blob/c01754ffdfe8dfb16b5e26b73ffea8028f687a55/examples/python/CuTeDSL/cute/blackwell/tutorial/tutorial_gemm/fp16_gemm_0.py#L232-L270). Comments marked `>>` are added here.

```py
num_k_tiles = cute.size(gA, mode=[2])
if warp_idx == 0:
    # Wait for a empty accumulator buffer
    acc_empty = acc_producer.acquire_and_advance()
    # >> the loop issues the loads of later iterations early
    for k_tile_idx in cutlass.range(num_k_tiles, prefetch_stages=ab_stages - 2):
        # Issue TMA loads
        # >> wait for a free stage, then load into it
        ab_empty = ab_producer.acquire_and_advance()
        cute.copy(
            tma_atom_a,
            tAgA[(None, ab_empty.count)],
            tAsA[(None, ab_empty.index)],
            tma_bar_ptr=ab_empty.barrier,
        )
        cute.copy(
            tma_atom_b,
            tBgB[(None, ab_empty.count)],
            tBsB[(None, ab_empty.index)],
            tma_bar_ptr=ab_empty.barrier,
        )

        # Execute one K-block worth of MMA instructions
        # >> wait for the stage to be full
        ab_full = ab_consumer.wait_and_advance()
        num_k_blocks = cute.size(tCrA, mode=[2])
        for k_block_idx in cutlass.range_constexpr(num_k_blocks):
            k_block_coord = (None, None, k_block_idx, ab_full.index)
            cute.gemm(
                tiled_mma,
                tCtAcc,
                tCrA[k_block_coord],
                tCrB[k_block_coord],
                tCtAcc,
            )
            tiled_mma.set(tcgen05.Field.ACCUMULATE, True)

        # Signal that the A/B buffers have been consumed and are ready for the next load
        # >> tcgen05.commit frees the stage when its MMAs finish
        ab_full.release()

    # Signal that the accumulator is fully computed
    # >> commit once more: the whole tile is done
    acc_empty.commit()
```

v3 reaches 939.61 TFLOP/s, 35% more than v2b.

## 5. Warp specialisation

Now one warp only issues TMA and another only issues MMAs, each from one elected thread (`elect.sync`), so the other 31 threads of those warps do nothing. The MMA warp also stops waiting for each stage's multiplies before it issues the next stage's. It only has to make sure that TMA doesn't refill a buffer the multiplies still read, which is what the second barrier of each stage is for. Each stage has a TMA barrier and an MMA barrier, both with one arrival. A fence makes the freshly initialised barriers visible to the asynchronous proxy that TMA and the Tensor Cores use.

![The TMA warp fills stages, the MMA warp empties them, and a third barrier hands the finished accumulator to the epilogue](gau-nernst/warp-roles.svg)

**The phase trick.** At the start every buffer is free, but the MMA has never committed to any of its barriers. So the TMA warp waits on them with the opposite parity: an mbarrier that is still in phase 0 counts a wait for parity 1 as already passed. Without that the TMA warp would wait forever. The article suggests keeping a separate phase variable per warp to keep this readable. CuTe's pipeline helpers do the same thing: a producer's state starts at the opposite phase.

**The end of the main loop.** The first try put a `__syncthreads()` after the main loop and then read the accumulator. That only proves the last MMA was issued, not that it finished, and the results kept failing the check. The fix is one more barrier, $2 \cdot$`NUM_STAGES`$ + 1$ in all: the MMA warp commits to it after its last MMA, and the epilogue waits for its phase 0.

NVIDIA's warp-specialised tutorial gives the warps fixed jobs:

[`fp16_gemm_2.py`, lines 145–152](https://github.com/NVIDIA/cutlass/blob/c01754ffdfe8dfb16b5e26b73ffea8028f687a55/examples/python/CuTeDSL/cute/blackwell/tutorial/tutorial_gemm/fp16_gemm_2.py#L145-L152). Comments marked `>>` are added here.

```py
# >> epilogue
epilogue_warp_ids = (
    0,
    1,
    2,
    3,
)
# >> MMA
mma_warp_id = 4
# >> TMA
tma_warp_id = 5
```

[`fp16_gemm_2.py`, lines 295–308](https://github.com/NVIDIA/cutlass/blob/c01754ffdfe8dfb16b5e26b73ffea8028f687a55/examples/python/CuTeDSL/cute/blackwell/tutorial/tutorial_gemm/fp16_gemm_2.py#L295-L308). Comments marked `>>` are added here.

```py
# Threads/warps participating in the accumulator pipeline
acc_pipeline_producer_group = pipeline.CooperativeGroup(pipeline.Agent.Thread)
acc_pipeline_consumer_group = pipeline.CooperativeGroup(
    pipeline.Agent.Thread,
    size=cute.size(cta_layout_vmnk, mode=[0]) * len(epilogue_warp_ids),
)

# >> the accumulator barrier: the MMA warp commits, the epilogue warps wait
acc_producer, acc_consumer = pipeline.PipelineUmmaAsync.create(
    barrier_storage=storage.acc_mbar_ptr.data_ptr(),
    num_stages=acc_stages,
    producer_group=acc_pipeline_producer_group,
    consumer_group=acc_pipeline_consumer_group,
    cta_layout_vmnk=cta_layout_vmnk,
).make_participants()
```

[`fp16_gemm_2.py`, lines 316–376](https://github.com/NVIDIA/cutlass/blob/c01754ffdfe8dfb16b5e26b73ffea8028f687a55/examples/python/CuTeDSL/cute/blackwell/tutorial/tutorial_gemm/fp16_gemm_2.py#L316-L376). Comments marked `>>` are added here.

```py
# TMA warp
if warp_idx == tma_warp_id:
    for k_tile_idx in range(num_k_tiles):
        # Wait for A/B buffers to be empty before loading into them
        # >> wait for a free stage
        handle = ab_producer.acquire_and_advance()

        # Issue TMA loads
        cute.copy(
            tma_atom_a,
            tAgA[(None, k_tile_idx)],
            tAsA[(None, handle.index)],
            tma_bar_ptr=handle.barrier,
            mcast_mask=tma_mcast_mask_a,
        )
        cute.copy(
            tma_atom_b,
            tBgB[(None, k_tile_idx)],
            tBsB[(None, handle.index)],
            tma_bar_ptr=handle.barrier,
            mcast_mask=tma_mcast_mask_b,
        )

    # This mbarrier_wait is preventing threadblocks within a set of dependent threadblocks within the cluster
    # (dependent in the context of the TMA/MMA synchronization pattern) to exit early making
    # a late tcgen05 commit_arrive illegal
    ab_producer.tail()

# MMA warp
elif warp_idx == mma_warp_id:
    # Wait for TMEM allocation and retrieve pointer
    tmem.wait_for_alloc()
    tmem_ptr = tmem.retrieve_ptr(acc_dtype)
    tCtAcc = cute.make_tensor(tmem_ptr, tCtAcc_fake.layout)

    # Wait for an empty accumulator buffer
    if is_leader_cta:
        acc_empty = acc_producer.acquire_and_advance()

        for k_tile_idx in range(num_k_tiles):
            # Wait for TMA copies to complete
            # >> wait for a full stage
            handle = ab_consumer.wait_and_advance()

            # Execute one K-block worth of MMA instructions
            num_k_blocks = cute.size(tCrA, mode=[2])
            for k_block_idx in cutlass.range_constexpr(num_k_blocks):
                k_block_coord = (None, None, k_block_idx, handle.index)
                cute.gemm(
                    tiled_mma,
                    tCtAcc,
                    tCrA[k_block_coord],
                    tCrB[k_block_coord],
                    tCtAcc,
                )
                tiled_mma.set(tcgen05.Field.ACCUMULATE, True)

            # Signal that the A/B buffers have been consumed and are ready for the next load
            # >> free the stage when the MMAs finish
            handle.release()

        # Signal that the accumulator is fully computed
        # >> the main loop is over: commit to the accumulator barrier
        acc_empty.commit()

```

v4 reaches 1,208.83 TFLOP/s, 29% more than v3 and 80% of cuBLAS.

:::{admonition} Going further
:class: my-more

NVIDIA's docstring for this tutorial adds a point: a kernel without warp specialisation can hide memory latency too, by prefetching as in section 4. What specialisation adds is that each kind of instruction, TMA, MMA and epilogue, issues from its own warp, so none waits behind the others.
:::

## 6. The 2-SM MMA

A cluster of two CTAs can run one MMA together. With `.cta_group::2`, MMA_M goes up to 256 while each CTA still holds $B_M = 128$ rows. Each CTA loads half of A and half of B, and keeps half of the output in its own tensor memory. MMA_N can still be 256.

![Each CTA holds 128 rows of A, half of B and 128 rows of the result; only CTA 0 issues the MMA](gau-nernst/two-sm-mma.svg)

Only CTA 0 issues the MMA. So both CTAs' TMA copies must count on CTA 0's barrier, which the article reaches by clearing the cluster-rank bit of the shared memory address (`& 0xFEFFFFFF`, a trick taken from CUTLASS code, in place of `mapa`) and arriving with `shared::cluster`. CTA 0's `tcgen05.commit` with `.cta_group::2` and a multicast mask of `0b11` then signals the MMA barrier in both CTAs. The PTX rule is that a multicast signal goes to the same offset in every destination CTA, so the shared memory layout must be the same in both.

The same rule explains how one CTA can multiply data that is in two places. CTA 0's descriptors hold only its own local addresses. The hardware reads the other half from the same offset in the other CTA. The article didn't find this in the PTX manual; it learnt it on the GPU MODE Discord. A descriptor couldn't name a remote address anyway, because it keeps only the low 18 bits. The article's guess is that each CTA's Tensor Cores use their own half of A, and read B half from their own shared memory and half from the other's. All the `tcgen05` instructions of a kernel must also agree: either every one uses `.cta_group::1`, or every one uses `.cta_group::2`, the allocation included. And CTA 1 has to keep the space for barriers it never uses, because giving it to something else would shift everything after it.

The block numbering changes too, so that the two CTAs of a cluster are neighbours along M: with `GROUP_M = 2`, $m = \lfloor b / (2 n_\text{grid}) \rfloor \cdot 2 + (b \bmod 2)$ and $n = \lfloor b/2 \rfloor \bmod n_\text{grid}$ ([`matmul_v5.cu`](https://github.com/gau-nernst/learn-cuda/blob/3b90ac9b3f624bdf1f6f78d02dcd533675d36573/02e_matmul_sm100/matmul_v5.cu#L34-L36)).

NVIDIA's C++ tutorial does the same over a larger cluster, with multicast on top. Both CTAs issue their TMA copies, only the leader announces and waits for the bytes, and the leader's commit is multicast:

[`04_mma_tma_2sm_sm100.cu`, lines 317–376](https://github.com/NVIDIA/cutlass/blob/c01754ffdfe8dfb16b5e26b73ffea8028f687a55/examples/cute/tutorial/blackwell/04_mma_tma_2sm_sm100.cu#L317-L376). Comments marked `>>` are added here.

```cpp
// Barrier Initialization
// Barriers in SMEM should be initialized by a single thread.
if (elect_one_warp && elect_one_thr) {
  // The number of CTAs that participates in multicast operation with this CTA (for both A and B matrices)
  int num_mcast_participants = size<1>(cluster_layout_vmnk) + size<2>(cluster_layout_vmnk) - 1;
  // >> the MMA barrier waits for one commit from each pair that uses this CTA's loads, its own pair included
  cute::initialize_barrier(shared_storage.mma_barrier, /* num_ctas */ num_mcast_participants);
  cute::initialize_barrier(shared_storage.tma_barrier, /* num_threads */ 1);
}
int mma_barrier_phase_bit = 0;  // Each barrier has an associated phase_bit.
int tma_barrier_phase_bit = 0;  // Each barrier has an associated phase_bit.
cute::cluster_sync();           // Make sure all CTAs in Cluster observe barrier init and TMEM alloc.

// Step 2: The Mainloop.

// Set mma accumulate option to zero so that the first MMA instruction will clear the TMEM accumulator.
tiled_mma.accumulate_ = UMMA::ScaleOut::Zero;

// Execute a MmaTile_M x MmaTile_N x GEMM_K GEMM
for (int k_tile = 0; k_tile < size<3>(tCgA); ++k_tile)
{
  // Step 2a: Load A and B tiles

  // TMA Load Operations:
  // - Execute asynchronous TMA loads with single thread
  // - Both peer and leader CTAs initiate TMA loads
  // >> a 2-SM TMA counts both CTAs' bytes on the leader's barrier
  // - Set expected transaction bytes. For 2SM TMA instructions, the transaction bytes counts both CTAs.
  // - Although TMAs are initiated by both peer and leader CTAs, the barrier is only set and waited by the leader CTA.
  // - Initiate asynchronous transfers with a multicast mask that includes all CTAs that participate in multicast.
  if (elect_one_warp && elect_one_thr) { // TMA loads are executed by one thread
    // >> only the leader announces the bytes
    if (elect_one_cta) { // Only the leader CTA waits for TMA transactions
      cute::set_barrier_transaction_bytes(shared_storage.tma_barrier, tma_transaction_bytes); // Set the expected transaction bytes for the TMA loads
    }
    copy(tma_atom_A.with(shared_storage.tma_barrier,tma_mcast_mask_a), tAgA(_,k_tile), tAsA); // Load MmaTile_M x MmaTile_K A tile
    copy(tma_atom_B.with(shared_storage.tma_barrier,tma_mcast_mask_b), tBgB(_,k_tile), tBsB); // Load MmaTile_N x MmaTile_K B tile
  }

  // Step 2b: Execute the MMAs for this tile

  // >> only the leader waits and issues the MMA
  if (elect_one_cta) {
    // Wait for TMA loads to complete on leader CTAs
    cute::wait_barrier(shared_storage.tma_barrier, tma_barrier_phase_bit);
    tma_barrier_phase_bit ^= 1;

    // tcgen05.mma instructions require single-thread execution:
    // - Only one warp performs the MMA-related loop operations
    // - CuTe operations internally manage the single-thread execution of tcgen05.mma and tcgen05.cp
    // - No explicit elect_one_sync region is needed from the user
    if (elect_one_warp) {
      // Execute a MmaTile_M x MmaTile_N x MmaTile_K GEMM
      for (int k_block = 0; k_block < size<2>(tCrA); ++k_block) {
          gemm(tiled_mma, tCrA(_,_,k_block), tCrB(_,_,k_block), tCtAcc);
          tiled_mma.accumulate_ = UMMA::ScaleOut::One;
      }
      // Ensure MMAs are completed, only then we can reuse the A and B SMEM.
      // >> the commit is multicast to every CTA that shares the data
      cutlass::arch::umma_arrive_multicast_2x1SM(&shared_storage.mma_barrier, mma_mcast_mask_c); // All multicasting CTAs encoded in mask.
    }
  }
  // Wait MMAs to complete to avoid overwriting the A and B SMEM.
  cute::wait_barrier(shared_storage.mma_barrier, mma_barrier_phase_bit);
  mma_barrier_phase_bit ^= 1;
```

[`04_mma_tma_2sm_sm100.cu`, lines 450–452](https://github.com/NVIDIA/cutlass/blob/c01754ffdfe8dfb16b5e26b73ffea8028f687a55/examples/cute/tutorial/blackwell/04_mma_tma_2sm_sm100.cu#L450-L452). Comments marked `>>` are added here.

```cpp
// >> the 2x1SM MMA: M = 256 over two CTAs
TiledMMA tiled_mma = make_tiled_mma(SM100_MMA_F16BF16_2x1SM_SS<TypeA, TypeB, TypeC,                 // Mma's A, B, and Accumulator types
                                                               256, 256,                            // Mma M and N dimensions
                                                               UMMA::Major::K, UMMA::Major::K>{});  // A and B layouts
```

The CuTe DSL tutorial `fp16_gemm_1.py` explains why the pair helps: each CTA needs only half of B per stage, so more stages fit.

[`fp16_gemm_1.py`, lines 52–59](https://github.com/NVIDIA/cutlass/blob/c01754ffdfe8dfb16b5e26b73ffea8028f687a55/examples/python/CuTeDSL/cute/blackwell/tutorial/tutorial_gemm/fp16_gemm_1.py#L52-L59).

```py
1. The 2CTA MMA can reduce B tensor smem size which allows larger ab stages to hide dram latency.

For both 1CTA & 2CTA, one stage of A tensor smem size is 128x64xsizeof(float16)=16KB
Situation for B is different.
For 1CTA, one stage of B tensor smem size is 256x64xsizeof(float16)=32KB,
while for 2CTA, we can only take half size, i.e. 16KB.
So, the maxmimum AB stage for 1CTA is 227 // (16 + 32) = 4, while for 2CTA is 227 // (16 + 16) = 7.
The latency hiding capability is 512 * (4 - 1) = 1.5K cycles for 1CTA, while 512 * (7 - 1) = 3K cycles for 2CTA.
```

v5 reaches 1,302.29 TFLOP/s, only 8% more than v4, which the article finds disappointing. It also notes a race it introduced: leaving out a cluster barrier before freeing tensor memory. The results still passed the check.

## 7. A persistent kernel with static scheduling

**Looking inside the kernel.** Without Nsight Compute, the article times events inside the kernel: each warp reads a clock register at the start and end of each step, the times go to global memory, and the host writes them as a Chrome trace to view in Perfetto ([`profiler.h`](https://github.com/gau-nernst/learn-cuda/blob/3b90ac9b3f624bdf1f6f78d02dcd533675d36573/02e_matmul_sm100/profiler.h)). In v5's trace, the Tensor Cores sat idle during each tile's epilogue and set-up.

**The change.** v6 launches 148 CTAs, one per SM, and each walks the tiles with a stride of 148, so set-up happens once. Tensor memory holds two accumulators: with $B_N \le 256$, two of them fit in 512 columns. Six warps share the work: one for TMA, one for MMA, and four for the epilogue, the fewest that can read all of tensor memory. Two producer and consumer pairs connect them: TMA to MMA through shared memory, and MMA to the epilogue through tensor memory. The first turns once per K step, the second once per tile.

One detail changes in the main loop. Until now a stage was simply the K step modulo the number of stages. Now the TMA and MMA warps keep going from tile to tile, so the stage number has to carry on across tiles instead of starting again at 0.

![While the epilogue reads one accumulator, the MMA warp fills the other with the next tile](gau-nernst/persistent-tmem.svg)

NVIDIA's persistent tutorial has the same six warps, two accumulator stages and a static scheduler:

[`fp16_gemm_3.py`, lines 77–83](https://github.com/NVIDIA/cutlass/blob/c01754ffdfe8dfb16b5e26b73ffea8028f687a55/examples/python/CuTeDSL/cute/blackwell/tutorial/tutorial_gemm/fp16_gemm_3.py#L77-L83).

```py
# Pipeline stage configuration
ab_stages = 6
epi_stages = 2
acc_stages = 2

# Scheduler
scheduler_type = utils.StaticPersistentTileScheduler
```

[`fp16_gemm_3.py`, lines 301–309](https://github.com/NVIDIA/cutlass/blob/c01754ffdfe8dfb16b5e26b73ffea8028f687a55/examples/python/CuTeDSL/cute/blackwell/tutorial/tutorial_gemm/fp16_gemm_3.py#L301-L309).

```py
# Cluster wait before starting work
pipeline_init_wait(cluster_shape_mn=cluster_shape_mnk)

tile_sched = scheduler_type.create(
    tile_sched_params, cute.arch.block_idx(), cute.arch.grid_dim()
)
work_tile = tile_sched.initial_work_tile_info()

#
```

[`fp16_gemm_3.py`, lines 366–412](https://github.com/NVIDIA/cutlass/blob/c01754ffdfe8dfb16b5e26b73ffea8028f687a55/examples/python/CuTeDSL/cute/blackwell/tutorial/tutorial_gemm/fp16_gemm_3.py#L366-L412). Comments marked `>>` are added here.

```py
# MMA warp
elif warp_idx == mma_warp_id:
    # Wait for TMEM allocation and retrieve pointer
    tmem.wait_for_alloc()
    tmem_ptr = tmem.retrieve_ptr(acc_dtype)
    # (MMA, MMA_M, MMA_N, STAGE)
    tCtAcc_base = cute.make_tensor(tmem_ptr, tCtAcc_fake.layout)

    while work_tile.is_valid_tile:
        # >> only the leader CTA of the pair runs the MMAs
        if is_leader_cta:
            # Wait for accumulator buffer empty
            # >> wait until one of the two accumulators is free
            acc_empty = acc_producer.acquire_and_advance()

            # Set tensor memory buffer for current tile
            # (MMA, MMA_M, MMA_N)
            # >> the accumulator for this tile: stage 0 or 1
            tCtAcc = tCtAcc_base[(None, None, None, acc_empty.index)]

            tiled_mma.set(tcgen05.Field.ACCUMULATE, False)
            for k_tile_idx in range(num_k_tiles):
                # Wait for TMA copies to complete
                handle = ab_consumer.wait_and_advance()

                # Execute one K-block worth of MMA instructions
                num_k_blocks = cute.size(tCrA, mode=[2])
                for k_block_idx in cutlass.range_constexpr(num_k_blocks):
                    k_block_coord = (None, None, k_block_idx, handle.index)
                    cute.gemm(
                        tiled_mma,
                        tCtAcc,
                        tCrA[k_block_coord],
                        tCrB[k_block_coord],
                        tCtAcc,
                    )
                    tiled_mma.set(tcgen05.Field.ACCUMULATE, True)

                # Signal that the A/B buffers have been consumed and are ready for the next load
                handle.release()

            # Signal that the accumulator is fully computed
            # >> hand this accumulator to the epilogue
            acc_empty.commit()

        # Advance to next tile
        tile_sched.advance_to_next_work()
        work_tile = tile_sched.get_current_work()

    # Wait for accumulator buffer empty
    acc_producer.tail()
```

[`fp16_gemm_3.py`, lines 441–455](https://github.com/NVIDIA/cutlass/blob/c01754ffdfe8dfb16b5e26b73ffea8028f687a55/examples/python/CuTeDSL/cute/blackwell/tutorial/tutorial_gemm/fp16_gemm_3.py#L441-L455). Comments marked `>>` are added here.

```py
while work_tile.is_valid_tile:
    # Get tile coord from tile scheduler
    cur_tile_coord = work_tile.tile_idx
    mma_tile_coord_mnl = (
        cur_tile_coord[0] // cute.size(tiled_mma.thr_id.shape),
        cur_tile_coord[1],
        cur_tile_coord[2],
    )

    # Wait for accumulator buffer full
    # >> wait until the accumulator of this tile is complete
    acc_full = acc_consumer.wait_and_advance()

    # Set tensor memory buffer for current tile
    # (MMA, MMA_M, MMA_N)
    tCtAcc = tCtAcc_base[(None, None, None, acc_full.index)]
```

v6 reaches 1,475.93 TFLOP/s, 13% more than v5 and 98% of cuBLAS. Its trace shows much less idle time on TMA and the Tensor Cores, though the overlap with the epilogue is not perfect, which may be the profiler's own cost.

:::{admonition} What the code adds
:class: my-word

- **Stages:** the article doesn't give v6's number of stages. `matmul_v6.cu` runs 7, with $B_N = 256$, $B_K = 64$ and pairs of CTAs, each CTA holding half of B ([launch](https://github.com/gau-nernst/learn-cuda/blob/3b90ac9b3f624bdf1f6f78d02dcd533675d36573/02e_matmul_sm100/matmul_v6.cu#L362-L384)). That is $7 \times (128 + 128) \times 64 \times 2$ bytes = 224 KiB of shared memory, with no room kept for C. NVIDIA's tutorial runs 6 stages and keeps two C buffers for its TMA store.
- **Barriers:** besides one TMA and one MMA barrier per stage, v6 keeps two pairs for the accumulators: one per accumulator that CTA 0's commit marks full in both CTAs, and one on CTA 0 that the four epilogue warps of both CTAs, eight arrivals, mark read.
- **Warp numbers:** the epilogue is warps 2 to 5, so they reach the lane quarters 2, 3, 0 and 1. NVIDIA puts the epilogue in warps 0 to 3, so each warp's number is its quarter. Both cover all 128 lanes, because the rule goes by warp number mod 4.
:::

## 8. Closing remarks

| Version | TFLOP/s |
|---|---|
| cuBLAS (PyTorch 2.9.1, CUDA 13) | 1,506.74 |
| v1a: basic tcgen05, 2D 16-byte TMA | 254.62 |
| v1b: 3D 16-byte TMA | 252.81 |
| v2a: 2D 128-byte TMA | 681.20 |
| v2b: 3D 128-byte TMA | 695.43 |
| v3: pipelining | 939.61 |
| v4: warp specialisation | 1,208.83 |
| v5: 2-SM MMA | 1,302.29 |
| v6: persistent, static scheduling | 1,475.93 |

The kernel doesn't beat cuBLAS, which reaches about 1,700 TFLOP/s on a larger shape on Modal. Two ideas weren't tried: swizzling the order of blocks for L2 reuse, as in {doc}`Pranjal's H100 rung <pranjal-h100>`, and Cluster Launch Control, as in the Colfax articles. The article's view is that Blackwell's dedicated hardware makes a GEMM easier to write than on earlier GPUs, but that mixing `tcgen05` with ordinary CUDA-core work, as attention does, may be harder, because synchronising with the asynchronous proxy costs time.

The article credits DeepGEMM and Modular's Blackwell series.

## Licence

The code above is from NVIDIA's [CUTLASS](https://github.com/NVIDIA/cutlass), copyright (c) 2024 - 2026 NVIDIA CORPORATION & AFFILIATES, used under its [BSD-3-Clause licence](https://github.com/VerySmallBrain/llm-systems/blob/main/LICENSE-cutlass). gau-nernst's own code is linked, not reproduced, because its repository has no licence.
