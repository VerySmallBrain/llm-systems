# TMA: the Tensor Memory Accelerator

:::{admonition} Overview
:class: overview

- TMA is a copy engine on Hopper and later GPUs. It moves a whole tile between global and shared memory while the threads carry on with other work.
- One thread describes the copy, and the hardware works out every address, stride and out-of-bounds check from a descriptor built on the host.
- A load is waited on with an mbarrier that counts bytes. A store is preceded by a proxy fence and waited on with bulk groups. Multicast sends one load to several CTAs of a cluster.
:::

This page follows the structure of Colfax Research's [TMA tutorial](https://research.colfax-intl.com/tutorial-hopper-tma/), in new words. Where the article shows code, NVIDIA's own examples take its place, at CUTLASS commit `c01754f`:

- [`wgmma_tma_sm90.cu`](https://github.com/NVIDIA/cutlass/blob/c01754ffdfe8dfb16b5e26b73ffea8028f687a55/examples/cute/tutorial/hopper/wgmma_tma_sm90.cu) for loading, the way CuTe does it in C++.
- [`tma_store.py`](https://github.com/NVIDIA/cutlass/blob/c01754ffdfe8dfb16b5e26b73ffea8028f687a55/examples/python/CuTeDSL/experimental/primitives/tma/tma_store.py) for storing, written with the bare TMA primitives in CuTe DSL.
- [`tma_multicast.py`](https://github.com/NVIDIA/cutlass/blob/c01754ffdfe8dfb16b5e26b73ffea8028f687a55/examples/python/CuTeDSL/experimental/primitives/tma/tma_multicast.py) for multicast.

None of them is the article's own program, so this is the closest match rather than the same code. The diagrams are drawn for this page.

**The running example.** Most numbers below come from `wgmma_tma_sm90.cu`, which loads FP16 tiles of A and B for a GEMM:

| | Value |
|---|---|
| Tile of A | $b_M \times b_K = 128 \times 64$ FP16, 16,384 bytes |
| Tile of B | $b_N \times b_K = 128 \times 64$ FP16, 16,384 bytes |
| Bytes one stage waits for | 32,768 |
| Stages in shared memory | 3 |
| Threads per CTA | 128, one warpgroup |

## 1. Why TMA

Before Hopper, a CTA loaded a tile by having every thread compute a few addresses and issue a few loads. That costs registers for the addresses, instructions for the index arithmetic, and a bounds check per thread at the edge of the matrix.

TMA moves that work into hardware. The host builds a *tensor map*, a descriptor that knows the matrix's base address, shape, strides and the box to copy. In the kernel, one thread hands the engine the descriptor, a coordinate and a shared memory address, and then the engine does the rest. Two things follow.

- **The copy is asynchronous.** The issuing thread doesn't wait, so one warp can keep a stream of loads going while others compute. This is what makes warp specialization possible, as in Pipelining and the Blackwell articles.
- **The threads are free.** No registers hold addresses, and predication at the edges is the engine's job.

Because the engine works on its own, its memory accesses go through a separate path, the *async proxy*. Ordinary loads and stores by threads go through the *generic proxy*. Every synchronisation rule on this page comes from keeping the two paths in order.

![Thread 0 hands a descriptor and coordinates to the TMA engine, which copies the tile and counts bytes on an mbarrier while the other threads wait](tma/tma-load-flow.svg)

The PTX behind it is `cp.async.bulk.tensor` for loads and stores, and `cp.reduce.async.bulk.tensor` for stores that reduce. The article covers three things in order: loading, storing, and two extras, reducing stores and multicast loads.

## 2. TMA load

### 2.1 The task

Cut a matrix into tiles of $b_M \times b_K$ and give one tile to each CTA, so CTA $(i, j)$ ends up with tile $(i, j)$ in its shared memory. In NumPy terms, a reshape of an $M \times K$ array into $(M/b_M) \times b_M \times (K/b_K) \times b_K$, with CTA $(i,j)$ taking `[i, :, j, :]`. For now take $M$ and $K$ to be multiples of the tile. Section 2.5 drops that.

A TMA load has two halves: the descriptor is built on the host, and the copy is issued in the kernel. That split is what sets TMA apart from an ordinary CuTe `TiledCopy`, which is set up entirely inside the kernel.

### 2.2 The host builds the descriptor

`make_tma_atom` (or `make_tma_copy`, which wraps it in a `TiledCopy`) takes three things: which copy to do, the global tensor, and the shared memory layout of one tile. The last two give the descriptor, a `CUtensorMap`. The first picks the PTX instruction, here a plain load.

[`wgmma_tma_sm90.cu`, lines 299–306](https://github.com/NVIDIA/cutlass/blob/c01754ffdfe8dfb16b5e26b73ffea8028f687a55/examples/cute/tutorial/hopper/wgmma_tma_sm90.cu#L299-L306).

```cpp
// Define the TMAs
// Create Global memory tensors for TMA inspection
Tensor mA = make_tensor(A, make_shape(M,K), dA);
Tensor mB = make_tensor(B, make_shape(N,K), dB);

// Create TMA Atoms with the desired copy operation on the source and destination
Copy_Atom tmaA = make_tma_atom(SM90_TMA_LOAD{}, mA, sA(_,_,0), make_shape(bM,bK));
Copy_Atom tmaB = make_tma_atom(SM90_TMA_LOAD{}, mB, sB(_,_,0), make_shape(bN,bK));
```

The atom's last argument is the box, $b_M \times b_K$ for A. The shared layout is `sA(_,_,0)`, one stage of the three-stage buffer, so the descriptor describes one stage's worth of data.

A descriptor travels to the kernel as a kernel parameter, and it has to stay there: the engine reads it from parameter memory. So it is declared `CUTLASS_GRID_CONSTANT ... const` (`__grid_constant__ const` in plain CUDA), one per tensor that TMA copies.

[`wgmma_tma_sm90.cu`, lines 70–77](https://github.com/NVIDIA/cutlass/blob/c01754ffdfe8dfb16b5e26b73ffea8028f687a55/examples/cute/tutorial/hopper/wgmma_tma_sm90.cu#L70-L77).

```cpp
__global__ static
__launch_bounds__(decltype(size(TiledMma{}))::value)
void
gemm_device(ProblemShape shape_MNK, CtaTiler cta_tiler,
            TA const* A, CUTLASS_GRID_CONSTANT TmaA const tma_a,
            TB const* B, CUTLASS_GRID_CONSTANT TmaB const tma_b,
            TC      * C, CStride dC, TiledMma mma,
            Alpha alpha, Beta beta)
```

### 2.3 Coordinates instead of pointers

In the kernel, the global tensors for A and B are not made from pointers. They come from the atom:

[`wgmma_tma_sm90.cu`, lines 97–107](https://github.com/NVIDIA/cutlass/blob/c01754ffdfe8dfb16b5e26b73ffea8028f687a55/examples/cute/tutorial/hopper/wgmma_tma_sm90.cu#L97-L107).

```cpp
// Represent the full tensors
auto [M, N, K] = shape_MNK;
Tensor mA = tma_a.get_tma_tensor(make_shape(M,K));                   // (M,K) TMA Tensor
Tensor mB = tma_b.get_tma_tensor(make_shape(N,K));                   // (N,K) TMA Tensor
Tensor mC = make_tensor(make_gmem_ptr(C), make_shape(M,N), dC);      // (M,N)

// Get the appropriate blocks for this thread block
auto cta_coord = make_coord(blockIdx.x, blockIdx.y, _);              // (m,n,k)
Tensor gA = local_tile(mA, cta_tiler, cta_coord, Step<_1, X,_1>{});  // (BLK_M,BLK_K,k)
Tensor gB = local_tile(mB, cta_tiler, cta_coord, Step< X,_1,_1>{});  // (BLK_N,BLK_K,k)
Tensor gC = local_tile(mC, cta_tiler, cta_coord, Step<_1,_1, X>{});  // (BLK_M,BLK_N)
```

:::{admonition} My question
:class: my-q

**Why is it important that `local_tile(...)` partitions the `ArithTuple` coordinate tensor rather than `gmem_tensor` itself? If `gmem_tensor_coord_cta` already has dimensions `[CTA_M, CTA_N]`, why does this distinction matter?**

Because the shape says how big the tile is, not what its elements are. Tiling `gmem_tensor` would give a view of the matrix values of type `T`. Tiling the coordinate tensor from `get_tma_tensor(...)` gives a tile of the same `[CTA_M, CTA_N]` shape whose elements are `ArithTuple` coordinates that TMA understands.

So at the point where `gmem_tensor_coord_cta` exists, the CTA has chosen *where* its tile lies in the matrix's coordinate space, but no data has moved. The values are fetched only when the later TMA `copy(...)` is issued with those coordinates.

For example, take a CTA that owns the $2 \times 2$ region starting at `(128,256)`. Tiling `gmem_tensor` refers to the values at `(128,256)`, `(128,257)`, `(129,256)` and `(129,257)`. Tiling the coordinate tensor gives those four coordinates themselves, which `copy(...)` then hands to TMA.

The trap is to read `local_tile(gmem_tensor_coord, Tile<Int<CTA_M>, Int<CTA_N>>{}, ...)` as the familiar CUDA GEMM step of taking a tiled view over the matrix data. It is a tiled view over TMA coordinates. In NVIDIA's code above, `gA` and `gB` are tiles of coordinates in the same way, while `gC` is a tile of real data.
:::

:::{admonition} My question
:class: my-q

**Why did the ordinary CUDA GEMM involve a GMEM dereference even though the code did not explicitly use `*`, and why is the emphasis on the `ArithTuple` in TMA not immediately obvious?**

Because indexing is a dereference in C and C++: `A[i]` means `*(A + i)`. So `As[ty][tx] = A[row * K + col]` computes a global address and reads the value there in the same expression.

That is why the `ArithTuple` is easy to overlook. In ordinary CUDA GEMM there is never an object that holds the coordinate `(row,col)` without also reading `A`: the index is computed and used at once. CuTe and TMA pull these apart. The `ArithTuple` lets the coordinates be represented and tiled on their own, and the global memory access waits for the TMA `copy(...)`.
:::

`get_tma_tensor` returns a tensor whose entries are coordinates, not values. Each entry is an `ArithTuple`, a tuple of integers such as $(m, k)$, and its strides are written with basis vectors, so moving one step along a mode adds 1 to one of the coordinates. `local_tile` then picks this CTA's tile out of that coordinate tensor in the usual way. The result, `gA`, has the shape of a tile but holds the coordinates of the tile's elements, which is exactly what a TMA instruction takes. Nothing has been read from memory at this point. C, by contrast, is an ordinary pointer-backed tensor, because this kernel writes C with plain stores.

The extra `k` mode of `gA` runs over all the tiles along K, since this CTA walks across the whole K extent.

### 2.4 Issuing the copy and waiting for it

`tma_partition` matches the source coordinates to the shared memory destination. The `Int<0>{}` and `Layout<_1>{}` arguments say there is no multicast. `group_modes<0,2>` folds the two tile modes into one, so mode 0 is "everything TMA copies in one go" and mode 1 is the stage or the K tile.

[`wgmma_tma_sm90.cu`, lines 128–136](https://github.com/NVIDIA/cutlass/blob/c01754ffdfe8dfb16b5e26b73ffea8028f687a55/examples/cute/tutorial/hopper/wgmma_tma_sm90.cu#L128-L136). Comments marked `>>` are added here.

```cpp
auto [tAgA, tAsA] = tma_partition(tma_a, Int<0>{}, Layout<_1>{},
                                  group_modes<0,2>(sA), group_modes<0,2>(gA));  // (TMA,k) and (TMA,PIPE)

auto [tBgB, tBsB] = tma_partition(tma_b, Int<0>{}, Layout<_1>{},
                                  group_modes<0,2>(sB), group_modes<0,2>(gB));  // (TMA,k) and (TMA,PIPE)

// The TMA is responsible for copying everything in mode-0 of tAsA and tBsB
// >> bytes of one stage of A plus one stage of B: 16,384 + 16,384 = 32,768
constexpr int tma_transaction_bytes = sizeof(make_tensor_like(tensor<0>(tAsA)))
                                    + sizeof(make_tensor_like(tensor<0>(tBsB)));
```

:::{admonition} My question
:class: my-q

**What does `tma_load.get_slice(0)` actually do?**

It picks participant 0's role in the `TiledCopy`. It does not choose the global source coordinates. Those were already fixed by `get_tma_tensor(...)` and narrowed to the CTA's tile by `local_tile(...)`, giving `gmem_tensor_coord_cta`. `partition_S(gmem_tensor_coord_cta)` then applies participant 0's mapping to that tile.

Without multicast the copy has only one participant, so the choice is empty, but CuTe still goes through the general `TiledCopy` interface. It starts to matter with multicast, where `get_slice(block_rank_in_cluster)` gives each CTA its own part of the copy.

The article's kernel writes `get_slice` and `partition_S`/`partition_D` out. NVIDIA's code does the same thing in one call, `tma_partition`, with `Int<0>{}` as the rank and `Layout<_1>{}` as the cluster layout.
:::

:::{admonition} My question
:class: my-q

**Why is the destination partition also obtained from `tma_load_per_cta` with `tma_load_per_cta.partition_D(smem_tensor)`?**

Because a slice is a complete copy mapping, source and destination together, and the same mapping has to be applied to both sides. `partition_S(...)` applies it to the source and `partition_D(...)` to the destination.

`smem_tensor` describes the whole shared tile. `partition_D(smem_tensor)` picks the part and the arrangement that match this participant's values, so that each source element selected by `partition_S(...)` is paired with the right destination. Only the `copy(...)` that follows moves anything.
:::

:::{admonition} Going further
:class: my-more

**impossible question, what are the auto**

Still to be worked out: the type behind each `auto` in the kernel.
:::

The barrier is where a load becomes something the threads can wait on. An mbarrier is a 64-bit object in shared memory with an arrival count, a byte count and a phase bit.

[`wgmma_tma_sm90.cu`, lines 149–180](https://github.com/NVIDIA/cutlass/blob/c01754ffdfe8dfb16b5e26b73ffea8028f687a55/examples/cute/tutorial/hopper/wgmma_tma_sm90.cu#L149-L180). Comments marked `>>` are added here.

```cpp
// Initialize Barriers
int warp_idx = cutlass::canonical_warp_idx_sync();
int lane_predicate = cute::elect_one_sync();
uint64_t* producer_mbar = smem.tma_barrier;
uint64_t* consumer_mbar = smem.mma_barrier;

using ProducerBarType = cutlass::arch::ClusterTransactionBarrier;  // TMA
using ConsumerBarType = cutlass::arch::ClusterBarrier;             // MMA
CUTE_UNROLL
for (int pipe = 0; pipe < K_PIPE_MAX; ++pipe) {
  if ((warp_idx == 0) && lane_predicate) {
    // >> one arrival expected: the thread that issues the copy
    ProducerBarType::init(&producer_mbar[pipe],   1);
    ConsumerBarType::init(&consumer_mbar[pipe], 128);
  }
}
// Ensure barrier init is complete on all CTAs
cluster_sync();

// Start async loads for all pipes
CUTE_UNROLL
for (int pipe = 0; pipe < K_PIPE_MAX; ++pipe)
{
  if ((warp_idx == 0) && lane_predicate)
  {
    // Set expected Tx Bytes after each reset / init
    // >> arrives once and says how many bytes to expect
    ProducerBarType::arrive_and_expect_tx(&producer_mbar[pipe], tma_transaction_bytes);
    // >> the engine counts the bytes it writes against this barrier
    copy(tma_a.with(producer_mbar[pipe]), tAgA(_,k_tile), tAsA(_,pipe));
    copy(tma_b.with(producer_mbar[pipe]), tBgB(_,k_tile), tBsB(_,pipe));
  }
  --k_tile_count;
  ++k_tile;
}
```

Step by step, in PTX terms:

1. **Initialise** with an arrival count of 1, because one thread will arrive (`mbarrier.init`). The phase starts at 0.
2. **Arrive and set the byte count.** `arrive_and_expect_tx` arrives once and tells the barrier how many bytes are on their way (`mbarrier.arrive.expect_tx`).
3. **Copy.** The copy names the barrier, and the engine decrements its byte count as data lands (`complete_tx::bytes`).
4. **Wait.** The phase completes when both the arrival count and the byte count reach zero. Threads wait on the phase they expect (`mbarrier.try_wait.parity`), 0 the first time round.

After the wait, everything the engine wrote is visible to the waiting threads. A barrier that is used again has to be waited on with the other phase, which is what `read_state.phase()` tracks in the main loop:

:::{admonition} My question
:class: my-q

**In this `tma_load_kernel`, is the kernel body executed once per CTA or once per thread?**

Once per thread. Every thread of the CTA runs the whole body. The CTA is just the group those threads belong to.

`if (threadIdx.x == 0)` keeps part of the body to thread 0, and `__shared__` declarations such as `smem_data` and `tma_load_mbar` make one object per CTA that all its threads share.
:::

:::{admonition} My question
:class: my-q

**If only thread 0 issues the TMA load, how can the other threads in the CTA access the data that it loads into shared memory?**

Because thread 0 only *issues* the load. It does not own the memory the data lands in. `__shared__ T smem_data[...]` is one allocation per CTA, and every thread can read it.

Each thread builds its own `smem_tensor` with `make_tensor(make_smem_ptr(smem_data), smem_layout)`. These are separate CuTe objects, but none holds a copy of the tile. `make_smem_ptr(smem_data)` is a shared memory pointer to the common `smem_data`, and `make_tensor(...)` pairs it with the layout to make a `Tensor<Engine, Layout>` view of that storage.

So when thread 0 passes its `smem_tensor` to `copy(...)`, the destination is not private to thread 0. The view only tells CuTe where the shared storage is and how coordinates map onto it. Underneath, CuTe gets the address back out of the view: `dst.data()` gives the tensor's storage object, which refers to `smem_data`, and `cute::raw_pointer_cast(dst.data())` unwraps it to the raw shared memory pointer the TMA instruction needs. Nothing is allocated or copied on the way.

TMA therefore writes into the CTA's shared memory. Once the transaction has completed and the threads have synchronised, every other thread reads the values through its own view of the same `smem_data`. The distinction is between issuing the load and owning the destination.
:::

:::{admonition} My question
:class: my-q

**What are the different roles of `__syncthreads()` and `wait_barrier(...)` after only thread 0 sets up and issues the TMA operation?**

`__syncthreads()` brings the *threads* back together after thread 0's branch. `wait_barrier(...)` waits for the *TMA transfer*.

The threads split at `if (threadIdx.x == 0)`: thread 0 initialises the mbarrier and issues the copy, and the others skip ahead. `__syncthreads()` holds every thread until all have arrived, so no thread can reach `wait_barrier(...)` before thread 0 has finished the setup and issued the request.

But reaching `__syncthreads()` says nothing about the transfer itself, which may still be in flight. `wait_barrier(...)` waits until the engine has finished the tracked bytes, and it makes those shared memory writes visible to the threads that waited. So the first tells us that thread 0 has *issued* the copy, and the second that TMA has *finished* it.

NVIDIA's code has the same two roles. Its `cluster_sync()` after barrier initialisation plays the part of `__syncthreads()`, and `ProducerBarType::wait` plays the part of `wait_barrier`.
:::

[`wgmma_tma_sm90.cu`, lines 223–226](https://github.com/NVIDIA/cutlass/blob/c01754ffdfe8dfb16b5e26b73ffea8028f687a55/examples/cute/tutorial/hopper/wgmma_tma_sm90.cu#L223-L226).

```cpp
// Wait for Producer to complete
int read_pipe = read_state.index();
ProducerBarType::wait(&producer_mbar[read_pipe], read_state.phase());

```

`PipelineState` holds the stage index and the phase, and flips the phase each time the index wraps. The CUTLASS pipeline classes in later articles wrap the same bookkeeping.

`wgmma_tma_sm90.cu` initialises the barriers and then calls `cluster_sync()`, because it is launched with clusters of 2, even though nothing here is multicast. In a single-CTA kernel a `__syncthreads()` does that job.

### 2.5 Edge tiles and strides

The divisibility assumption isn't needed. Because the copy works in coordinates, nothing ever forms an out-of-range pointer, and the engine skips elements that fall outside the tensor. Out-of-bounds elements of a load are filled with zeros.

What the engine does need is a well-formed tensor in global memory:

- the base address aligned to 16 bytes
- one mode with stride 1
- every other stride a multiple of 16 bytes

For a row-major FP32 matrix of $M \times K$, the row stride is $4K$ bytes, so $K$ has to be a multiple of 4. For FP16, $K$ has to be a multiple of 8. Otherwise the matrix needs padding. CUTLASS checks this when it builds the descriptor.

:::{admonition} My question
:class: my-q

**What stride and starting-address alignment assumptions does a simple TMA load impose?**

The global tensor must start at a 16-byte aligned address, have one mode with stride 1, and have every other stride a multiple of 16 bytes.

For a row-major FP32 tensor with stride `(N, 1)`, each float is 4 bytes, so the non-contiguous stride is `N × 4` bytes, and the condition becomes `N % 4 == 0`.
:::

The bare-primitive examples make the rule visible, because they fill in the tensor map by hand and give the stride in units of 16 bytes:

[`tma_store.py`, lines 198–205](https://github.com/NVIDIA/cutlass/blob/c01754ffdfe8dfb16b5e26b73ffea8028f687a55/examples/python/CuTeDSL/experimental/primitives/tma/tma_store.py#L198-L205). Comments marked `>>` are added here.

```py
tma_src_desc = cuda.create_tensor_map_tiled(
    global_address=src.iterator.toint(),
    dtype=cutlass.Float16,
    # >> TMA lists the stride-1 mode first: K, then M
    global_dims=[src.shape[1], src.shape[0]],  # [K, M]
    # >> FP16, so K * 2 bytes per row, counted in 16-byte units
    global_strides=[src.shape[1] * 2 // 16],  # row stride in 16-B units
    box_dims=[TILE_K, TILE_M],
    swizzle=cuda.TensorMapSwizzle.s128b,
)
```

## 3. TMA store

### 3.1 The task

The store is the load in reverse: each CTA has a tile in shared memory and writes it to its place in global memory. NVIDIA's `tma_store.py` makes the round trip in one kernel. It loads a $128 \times 64$ FP16 tile, adds a constant in every thread, writes the result to a second shared buffer, and stores that with TMA.

[`tma_store.py`, lines 77–80](https://github.com/NVIDIA/cutlass/blob/c01754ffdfe8dfb16b5e26b73ffea8028f687a55/examples/python/CuTeDSL/experimental/primitives/tma/tma_store.py#L77-L80).

```py
TILE_M = 128  # rows per thread block
TILE_K = 64  # cols per tile; s128b requires TILE_K * 2 == 128
_TILE_BYTES = TILE_M * TILE_K * 2  # fp16 = 2 bytes/elem
_THREADS = 128  # 4 warps
```

:::{admonition} My question
:class: my-q

**In the TMA store kernel, shared memory has shape CTA_M × CTA_N, but it is initialized using `for (int j = 0; j < CTA_N; ++j) { smem_data(threadIdx.x, j) = threadIdx.x; }`. There is no loop over `threadIdx.x`, no `i += blockDim.x` chunking, and `blockIdx` is not used in this loop. How does this fill the entire SMEM tile, and how could it instead be filled with arbitrary values?**

The launch gives one thread per row, so the rows are covered in parallel and the loop covers the columns.

The kernel is launched with `<<<dim3{M / CTA_M, N / CTA_N, 1}, CTA_M>>>`, so each CTA has threads `0` to `CTA_M - 1`, all running the `j` loop at once. `threadIdx.x` picks a row and `j` walks along its `CTA_N` columns. Thread 0 fills `(0,0), (0,1), ..., (0,CTA_N-1)`, thread 1 fills `(1,0), (1,1), ..., (1,CTA_N-1)`, and so on. No `i += blockDim.x` loop is needed because there is exactly one thread per row.

The value written doesn't have to be `threadIdx.x`: `smem_data(threadIdx.x, j) = f(threadIdx.x, j)` fills the tile with whatever `f` gives.

`blockIdx.x` and `blockIdx.y` play no part in filling the tile. They come in later, in `local_tile(..., make_coord(blockIdx.x, blockIdx.y))`, to decide which `CTA_M × CTA_N` region of global memory the finished tile is stored into.

NVIDIA's `tma_store.py` fills its tile the same way, with 128 threads for 128 rows: `row = warp * 32 + lane`, and a loop over the 64 columns.
:::

### 3.2 The fence

For a load, the engine writes and the threads read, so the threads wait on a barrier afterwards. For a store, the threads write and the engine reads, so the ordering has to come *before* the copy. A barrier would be the wrong tool. What is needed is a fence that makes the threads' writes, made through the generic proxy, visible to the async proxy:

[`tma_store.py`, lines 169–186](https://github.com/NVIDIA/cutlass/blob/c01754ffdfe8dfb16b5e26b73ffea8028f687a55/examples/python/CuTeDSL/experimental/primitives/tma/tma_store.py#L169-L186). Comments marked `>>` are added here.

```py
# >> every thread has finished writing smem_out
prims.barrier_cta_sync(0)

dst_ptr = tma_dst_desc.get_ptr()

# fence_proxy: bridge generic proxy (thread stores) → async proxy (TMA reads)
# >> generic-proxy writes become visible to the async proxy
prims.fence_proxy(prims.Proxy.ASYNC_SHARED, space=prims.SharedSpace.shared_cta)

# TMA store: smem_out -> global dst
# >> one thread issues the store
if prims.elect_sync():
    prims.cp_async_bulk_tensor_global_shared_cta(
        dst_ptr,
        smem_out,
        (coord_k, coord_m),
    )

# Commit + wait: all threads must participate (NOT inside elect_sync!)
# >> the whole warp commits and waits, not only the elected thread
prims.cp_async_bulk_commit_group()
prims.cp_async_bulk_wait_group(0)
```

In PTX this is `fence.proxy.async.shared::cta`: scope `cta` because only this CTA's threads wrote, and kind `async.shared` because the reader is the engine and the data is in shared memory. CuTe's C++ calls it `tma_store_fence()`. A generic fence such as `__threadfence_block()` orders only generic accesses, so the engine could still read stale data.

:::{admonition} My question
:class: my-q

**What is the key distinction between an mbarrier and a memory fence in TMA loads and stores, and how do `tma_store_fence()`, `tma_store_arrive()`, and `tma_store_wait()` relate when shared memory is reused?**

An mbarrier tells you that asynchronous work has *finished*. A fence makes earlier writes *visible* to work that comes after it. Neither does the other's job.

For a TMA **load**, TMA writes shared memory and the threads consume it, so the mbarrier answers "has TMA finished writing shared memory?"

For a TMA **store**, the threads write shared memory and TMA consumes it. `__syncthreads()` makes sure every thread has finished writing, and `tma_store_fence()` makes those writes visible to the asynchronous TMA path before the store is issued. That is about visibility and ordering between the two access paths, not about waiting for the store.

Once the store is issued, completion matters only if the buffer will be reused. `tma_store_arrive()` puts the issued stores into a completion group without blocking, and `tma_store_wait()` waits for that group, so TMA has finished reading shared memory before the threads overwrite it.

The whole sequence: threads write shared memory → `__syncthreads()` → `tma_store_fence()` → TMA store → `tma_store_arrive()` → `tma_store_wait()` → reuse shared memory.
:::

:::{admonition} My question
:class: my-q

**Why does NVIDIA use the word proxy in the TMA memory model, why are ordinary CUDA accesses called the generic proxy while TMA uses the async proxy, and how do `mbarrier`, `tma_store_fence()`, `tma_store_arrive()`, and `tma_store_wait()` fit into this model?**

A proxy names the path a memory access takes. Ordinary loads and stores by threads take the normal path, the **generic proxy**. TMA takes the **async proxy**, because the issuing thread only starts the operation and separate hardware carries it out. The same shared memory can be reached through either path, which is why they need ordering between them.

On that model, each tool has one job: the proxy fence orders the two paths, the `mbarrier` tracks when a TMA load has completed, and store arrive and wait track when a TMA store has completed.
:::

![Threads write shared memory, a sync and a proxy fence order those writes before the TMA store, and a bulk group tracks when the engine has finished reading](tma/tma-store-flow.svg)

### 3.3 Waiting for the store

A store has no mbarrier. Instead the issued stores are gathered into a *bulk group*:

- `commit_group` closes the group of stores issued so far (`cp.async.bulk.commit_group`). CuTe's C++ calls it `tma_store_arrive()`.
- `wait_group(n)` waits until at most $n$ groups are still reading shared memory (`cp.async.bulk.wait_group`). CuTe's C++ calls it `tma_store_wait<n>()`.

This matters only when the shared buffer is about to be overwritten. The article's kernel exits straight after the store, so it can leave both out. `tma_store.py` keeps them, and its comment points out that the whole warp has to call them, not just the elected thread.

## 4. A closer look

### 4.1 Load and store side by side

| | Load | Store |
|---|---|---|
| Direction | global → shared | shared → global |
| Who writes shared memory | the engine | the threads |
| How the threads synchronise | mbarrier with a byte count | proxy fence, then bulk groups |
| When | after the copy | before the copy, and before reuse |

### 4.2 The PTX underneath

CuTe chooses the instruction from the rank of the tensor. For a rank-2 load into shared memory with a barrier it is

```text
cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes
    [smem], [tensor_map, {c0, c1}], [mbar];
```

and the operands are the destination, the descriptor with one coordinate per mode, and the barrier. Every TMA operation is one of the `cp.async.bulk` family. The `.tensor` forms take a descriptor, and the plain forms copy a contiguous range of bytes.

### 4.3 Stores that reduce

A store overwrites its destination. A reducing store combines with it instead: add, min, max, and the bitwise `and`, `or`, `xor`, `inc` and `dec`. Split-K GEMM needs add, to sum partial results from several CTAs into one output tile, and attention kernels often need max and min. Without it, the kernel would read the destination, combine in registers and write back, three trips through global memory.

In CuTe C++ the change is one argument: `SM90_TMA_REDUCE_ADD` in place of `SM90_TMA_STORE`, which issues `cp.reduce.async.bulk.tensor`. The synchronisation is the same as for a store.

None of the three NVIDIA examples on this page uses a reducing store, so there is no NVIDIA code for this part.

### 4.4 Multicast

In a GEMM, the CTAs in one row of the output grid all need the same tile of A. With clusters, one TMA load can write that tile into the shared memory of several CTAs at once. The tile is read from global memory, or from L2, once rather than once per CTA. The PTX adds `.multicast::cluster` and a 16-bit mask of the receiving CTAs.

:::{admonition} My question
:class: my-q

**How does a CTA cluster differ from a warp, and how can the hierarchy be understood in terms of output elements?**

They sit at opposite ends of one hierarchy: **CTA cluster → CTA (thread block) → warp → thread**. A warp is 32 threads inside a CTA. A CTA is a larger group of threads made of several warps. A cluster is a group of CTAs that are scheduled together and can use cluster-level features to cooperate.

The output can be seen in the same steps, but that is a *work-mapping* hierarchy, not the hardware one: **cluster tile → CTA tile → warp tile → thread tile → element**. A cluster can own a large region of the output, split among its CTAs, then warps, then threads.

The catch is that one thread does not have to mean one output element. A thread may accumulate a small `TM × TN` tile in registers. So **CTA cluster → CTA → warp → thread** is how the work runs, and **cluster tile → CTA tile → warp tile → thread tile → element** is how the output is handed out over it.
:::

:::{admonition} My question
:class: my-q

**Why does the GPU hierarchy contain so many different levels of thread and CTA cooperation, and what role does each level serve?**

Because each level trades off differently between the cost of communicating, the scope of synchronisation and the resources available. On Hopper a useful version is **CTA cluster → CTA → warpgroup → warp → thread**, though not every kernel uses every level.

- A **warp** is 32 threads, the smallest unit that executes together. Threads in it run under SIMT and can swap values cheaply with shuffles, without shared memory or a CTA-wide barrier.
- A **warpgroup** is 4 warps, 128 threads. It matters for WGMMA, where all 128 threads take part in one Tensor Core operation. It sits between warp and CTA, but it is mainly the *scope of a collective operation*, not a scheduling level in the way a warp or CTA is.
- A **CTA**, or thread block, is one or more warps that can cooperate through the CTA's shared memory and CTA-wide barriers such as `__syncthreads()`. That is a larger domain than a warp, and correspondingly more expensive.
- A **CTA cluster** groups CTAs so they can cooperate while staying separate blocks. On Hopper they can synchronise across the cluster and use **Distributed Shared Memory (DSM)**, where one CTA reads another CTA's shared memory.

Going up from **warp → warpgroup → CTA → CTA cluster**, more threads can cooperate on a larger working set, but synchronisation and communication become less local and more expensive. In a tiled GEMM the work maps onto the same steps, **thread tile → warp tile → warpgroup tile → CTA tile → cluster tile**, as in the question above.
:::

The article's version spreads the work. It launches clusters of $1 \times 1 \times 2$ and cuts each tile in two. CTA rank $r$ in the cluster loads half $r$ and sends it to both CTAs, so each CTA issues half the copy and receives all of it. Each CTA still has its own barrier, expecting the full tile's bytes, because the full tile arrives in its own shared memory.

![Two CTAs each load half a tile and multicast it, so both shared memories receive the whole tile and each CTA's barrier counts the full tile](tma/tma-multicast.svg)

Three things change in the kernel:

:::{admonition} My question
:class: my-q

**In conventional CUDA, a block of threads cooperatively loads a tile into shared memory using a flattened-thread scheme such as `i`, `i + blockDim.x`, `i + 2 * blockDim.x`, and so on. How should ordinary TMA and TMA multicast be understood in relation to this model?**

Ordinary TMA keeps the one-CTA-to-one-tile relationship and changes only who moves the bytes. Multicast is what breaks the one-to-one relationship, without turning several CTAs into one group of loading threads.

In conventional CUDA, the CTA responsible for a tile is also the one whose shared memory receives it. Its threads split the transfer, often with `for (int i = threadIdx.x; i < TILE_SIZE; i += blockDim.x)`. That scheme is local to the CTA, because `threadIdx` is defined within a CTA and each CTA has its own shared memory. If CTA 0 and CTA 1 both need the same global data, each does its own cooperative load into its own buffer. They don't pool their thread indices to fill one tile.

**Ordinary TMA keeps that relationship.** A CTA still has its own global tile to bring into its own shared memory. What changes is how: instead of the threads dividing the transfer with `threadIdx.x`, one thread issues a `copy(...)` describing the tensor transfer, and the TMA hardware moves the bytes asynchronously.

**Multicast changes the one-to-one part.** Each CTA still has its own shared memory, so there is no single tile owned jointly by several CTAs. Instead one transfer can land in several CTAs' shared memory within a cluster. `block_rank_in_cluster` says which CTA is running the code, `get_slice(block_rank_in_cluster)` uses that rank to pick the CTA's role in the copy, and the multicast mask says which CTAs receive it.

So this is not the flattened-thread scheme stretched across CTAs. `threadIdx.x` divides byte-moving work among threads in one CTA. `get_slice(block_rank_in_cluster)` picks a CTA-level mapping for a transfer whose bytes the hardware moves.
:::

:::{admonition} My question
:class: my-q

**In TMA multicast, is `get_slice(0)` actually linked to CTA 0, and if so, does that mean the data selected by slice 0 belongs to CTA 0? Under what condition could slice 0 and slice 1 be interchangeable?**

Yes, slice 0 is linked to CTA 0, but only as a participant in the copy, not as the owner of the data. CTA 0 has `block_rank_in_cluster == 0` and calls `get_slice(0)`, and CTA 1 calls `get_slice(1)`. `partition_S()` applies that slice's mapping to choose source coordinates, while the multicast mask, separately, decides which CTAs receive the transfer. The article describes the rank as the offset used when slicing the global tensor.

So the slices are different mappings, but for a given transfer they can be interchangeable. Suppose slice 0 maps to global elements 1–4 and slice 1 to 5–8, and both are multicast to CTA 0 and CTA 1. If instead slice 1 mapped to 1–4 and slice 0 to 5–8, and the **same source elements are still selected, land in the same destination positions, and go out with the same multicast mask**, the result is the same. The slice number says which CTA runs a piece of the copy. It gives the data no CTA identity.
:::

:::{admonition} My question
:class: my-q

**Is preserving the effective data mapping sufficient to say that slice 0 and slice 1 are fully interchangeable?**

No. Those conditions give **functional** equivalence, the same data in the same places in the same CTAs. They don't give **performance** equivalence, which is easy to miss if interchangeability is judged only by where the data ends up.

Swapping slice assignments can change which CTA issues which transfer, and so can change the communication or execution pattern in the cluster. Two assignments can give exactly the same numbers and still run differently. Fully interchangeable needs both: the same source coordinates, destinations and multicast recipients, and the same performance. If swapping changes the performance, the answer is no, even though the result is correct.
:::

:::{admonition} My question
:class: my-q

**Does a CTA cluster have shared memory that is common to all CTAs? If each CTA has its own shared memory, why is `cluster_sync()` needed?**

No. Each CTA owns its own shared memory, but CTAs in a cluster can reach each other's through Distributed Shared Memory (DSMEM): CTA 0 can access CTA 1's shared memory and the other way round. Ownership is per CTA, access is cluster-wide.

That is why `cluster_sync()` is needed. Once CTA 0 can touch state in CTA 1's shared memory, it may need to know that CTA 1 has set that state up and reached the right point first.

In multicast, each CTA still has its own `tma_load_mbar` and its own destination. Multicast doesn't create a tile owned by the cluster. It lets one cluster-level operation reach several CTAs' separate shared memory.
:::

:::{admonition} My question
:class: my-q

**Does TMA multicast increase the number of bytes delivered compared with an ordinary TMA load?**

Not per CTA. Multicast changes how many CTAs receive the data, not the byte count each receiving CTA's barrier waits for.

Suppose an ordinary load brings a 16 KB tile into one CTA. Multicast to two CTAs puts the same 16 KB tile into each of them. The transaction count stays 16 KB. It doesn't become 32 KB because two CTAs receive the data.

The barrier makes this clear. The `mbarrier` lives in shared memory, so it belongs to one CTA. Each CTA has its own barrier and its own destination, and the expected byte count on a barrier describes the bytes arriving in *that* CTA. So with a 16 KB tile sent to two CTAs, TMA fills two separate destinations, and each barrier waits for 16 KB.
:::

:::{admonition} Going further
:class: my-more

The answer above holds when every CTA counts on its own barrier, as in the article. NVIDIA's `tma_multicast.py` counts differently. With `group=CTA_2`, the peer CTA's completion is routed to the leader's barrier, so the leader's single barrier expects `global_tx_bytes() * n_ctas`, twice the tile, and the non-leader learns its data has arrived through the cluster barrier instead. The bytes each CTA receives are the same. What changes is which barrier counts them.
:::

:::{admonition} My question
:class: my-q

**Why does multicast TMA code call `__syncthreads()` and `cluster_sync()` after thread 0 initializes each CTA's mbarrier?**

So that every CTA's barrier is set up before any CTA issues a multicast that could signal it.

Each CTA has its own shared memory and its own mbarrier, and the barrier goes with the data arriving in that CTA's shared memory, not with the CTA that issued the copy. If CTA 0 multicasts into CTA 0 and CTA 1, TMA has to signal the barrier in *each* destination CTA as its part completes. So CTA 1's barrier takes part even though CTA 1 didn't issue that copy.

After thread 0 initialises its CTA's barrier, `__syncthreads()` synchronises the CTA, and `cluster_sync()` synchronises the cluster, so all CTAs have initialised before anyone issues a multicast. These calls establish that the initialisation has *happened* across the threads and CTAs. They do not provide the separate cross-proxy visibility that TMA needs to use those new barriers.
:::

:::{admonition} My question
:class: my-q

**Why is `fence_barrier_init()` still required after `__syncthreads()` and `cluster_sync()`, and how is it different from `tma_store_fence()`?**

Because the barrier has to be *visible to the asynchronous TMA hardware*, not just initialised. `fence_barrier_init()` publishes the barrier. `tma_store_fence()` publishes matrix data.

An mbarrier doesn't notice completion by watching shared memory. Each TMA transaction is tied to a barrier, and the TMA hardware updates that barrier as the transaction completes. A barrier initialised by ordinary thread code therefore has to be properly published to the asynchronous machinery before TMA can use it. `__syncthreads()` and `cluster_sync()` show that the threads and CTAs have reached the right point. `fence_barrier_init()` gives the ordering and visibility of the barrier's state for the TMA interaction that follows.

`tma_store_fence()` is also a visibility and ordering fence, but for something else. Before a store, threads have written the actual matrix data into shared memory, and TMA is about to read it. That fence makes those writes visible to the store.

Neither fence waits for completion. That is done separately, by waiting on the mbarrier for a load, or with `tma_store_arrive()` and `tma_store_wait()` for a store. NVIDIA's examples call the same fence `fence_mbarrier_init()`, and `tma_store.py` uses it even in a single CTA, before the `barrier_cta_sync`.
:::

1. **Cluster synchronisation.** A CTA may now write into another CTA's shared memory and signal that CTA's barrier. So every CTA must have initialised its barrier before any CTA issues a copy, and the initialisation must be made visible to the async proxy. At the end, no CTA may exit while a multicast into it could still be in flight.
2. **The mask.** A bit per receiving CTA. For two CTAs it is `0b11`.
3. **The slice.** `block_rank_in_cluster()` reads `%cluster_ctarank`, and the CTA uses its rank to choose its part of the tile. If both CTAs chose the same part, half of each tile would stay empty.

NVIDIA's `tma_multicast.py` makes a different choice from the article on one point. Only the leader CTA issues the copy, of the whole tile, and only the leader's barrier is used:

[`tma_multicast.py`, lines 155–209](https://github.com/NVIDIA/cutlass/blob/c01754ffdfe8dfb16b5e26b73ffea8028f687a55/examples/python/CuTeDSL/experimental/primitives/tma/tma_multicast.py#L155-L209). Comments marked `>>` are added here.

```py
cta_rank = cute.arch.block_idx_in_cluster()
is_leader = cta_rank == cutlass.Int32(0)

# Derived runtime values from the hardware cluster size register.
n_ctas = cute.arch.cluster_size()  # Int32: number of blocks in cluster
multicast_mask = (cutlass.Int32(1) << n_ctas) - cutlass.Int32(1)
# >> the leader's barrier waits for both CTAs' bytes
leader_txcount = tma_src_desc.global_tx_bytes() * n_ctas

# ---- Initialise mbarrier (leader only) ----------------------------
# Only the leader block's mbar is used; non-leaders' are never initialised.
if is_leader:
    if warp_idx == 0:
        if prims.elect_sync():
            prims.mbarrier_init(mbar, 1)

# Fence mbar init, then cluster-sync so all blocks see the init before
# any block attempts an arrive/wait on the leader's mbar.
# >> the barrier initialisation is made visible to the async proxy
prims.fence_mbarrier_init()
# >> every CTA has initialised before anyone issues
prims.barrier_cluster_arrive_relaxed()
prims.barrier_cluster_wait()

# ---- Producer: leader issues TMA multicast -----------------------
if is_leader:
    if warp_idx == 0:
        if prims.elect_sync():
            # txcount = descriptor bytes × cluster_size: each receiving
            # block contributes one complete_tx worth of bytes.
            prims.mbarrier_arrive_expect_tx(mbar, leader_txcount)
        if prims.elect_sync():
            # Multicast: delivers same tile into each block's shared memory.
            # group=CTA_2 routes all complete_tx signals to the leader's
            # mbar (wrapper clears bit 24 of mbar pointer automatically).
            prims.cp_async_bulk_tensor_shared_cluster_global(
                smem,
                tma_src_desc.get_ptr(),
                (coord_k, coord_m),  # TMA column-major: innermost (K) first
                mbar,
                [],  # im2col_offsets (empty for tiled copy)
                multicast_mask=multicast_mask,  # plain int; wrapper converts to Int16
                # >> routes the peer CTA's byte count to the leader's barrier
                group=prims.CTAGroup.CTA_2,
            )

# ---- Consumer: leader waits, then cluster-sync -------------------
# Leader waits for all cluster_size complete_tx signals to arrive.
if is_leader:
    if warp_idx == 0:
        parity = cutlass.Int32(0)
        while not prims.mbarrier_try_wait_parity(
            mbar, parity, time_limit=10_000_000
        ):
            pass

# All blocks sync: non-leaders now know their shared memory is populated.
# >> tells the non-leader that its shared memory is filled
prims.barrier_cluster_arrive_relaxed()
prims.barrier_cluster_wait()
```

So the byte count is the tile size times 2. Both CTAs' shared memory fills, and `group=CTA_2` sends the peer's completion signal to the leader's barrier, which counts both. The non-leader learns that its data has arrived from the second cluster barrier. The file only supports clusters of 2, since this routing works within a pair of CTAs.

The host side gives the cluster shape at launch:

[`tma_multicast.py`, lines 252–261](https://github.com/NVIDIA/cutlass/blob/c01754ffdfe8dfb16b5e26b73ffea8028f687a55/examples/python/CuTeDSL/experimental/primitives/tma/tma_multicast.py#L252-L261).

```py
kernel(
    tma_src_desc,
    dst,
    cutlass.Int32(0),  # coord_m: tile row offset
    cutlass.Int32(0),  # coord_k: tile col offset
).launch(
    grid=(cluster_size, 1, 1),  # one cluster, cluster_size blocks
    block=(_THREADS, 1, 1),
    cluster=(cluster_size, 1, 1),
)
```

Clusters must divide the grid evenly. At most 8 CTAs per cluster is portable, and 16 is allowed on H100 as a non-portable size.

## 5. What the article leaves for later

The article stops at these four operations. Swizzling the shared memory layout, the interleaved layouts, and feeding TMA tiles into WGMMA are left to the later Hopper articles. `wgmma_tma_sm90.cu` already shows the last of these, and it is the main file for the Pipelining article.

The example code above is from NVIDIA's [CUTLASS](https://github.com/NVIDIA/cutlass), copyright (c) 2024 - 2026 NVIDIA CORPORATION & AFFILIATES, used under its [BSD-3-Clause licence](https://github.com/VerySmallBrain/llm-systems/blob/main/LICENSE-cutlass).
