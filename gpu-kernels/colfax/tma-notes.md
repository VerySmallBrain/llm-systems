# TMA: my notes

Notes on Colfax Research's [TMA tutorial](https://research.colfax-intl.com/tutorial-hopper-tma/). The code blocks are the article's, which the questions refer to.

:::{admonition} Question
:class: question

How does a CTA cluster differ from a warp, and how can the hierarchy be understood in terms of output elements?
:::

The hardware execution hierarchy is **CTA cluster → CTA (thread block) → warp → thread**. A **warp** is a group of 32 threads within a CTA. A **CTA**, or thread block, is a larger group of threads containing multiple warps. A **CTA cluster** is then a group of CTAs that are scheduled together and can cooperate using cluster-level features.

This can be related to the output tensor, but that is a **work-mapping hierarchy rather than the literal hardware hierarchy**. For a tiled GEMM, the output can be viewed as **cluster tile → CTA tile → warp tile → thread tile → element**. A cluster can therefore own a large region of the output, subdivided among CTAs, then warps, then individual threads.

The important caveat is that **one thread does not necessarily map to one output element**. For example, a single thread may accumulate a small `TM × TN` output tile in registers. Thus, **CTA cluster → CTA → warp → thread** describes the execution hierarchy, while **cluster tile → CTA tile → warp tile → thread tile → element** describes how output work can be mapped onto that hierarchy.

:::{admonition} Question
:class: question

Why does the GPU hierarchy contain so many different levels of thread and CTA cooperation, and what role does each level serve?
:::

Modern NVIDIA GPUs provide several nested cooperation domains because each level offers a different balance of **communication cost, synchronization scope, and available resources**. For Hopper-style programming, a useful hierarchy is **CTA cluster → CTA → warpgroup → warp → thread**, although not every kernel uses every level.

A **warp** consists of **32 threads** and is the smallest major collective execution unit. Threads within a warp execute under SIMT and can exchange values using inexpensive warp-level operations such as shuffles. Many operations can therefore be coordinated without using CTA-wide shared-memory synchronization.

A **warpgroup** on Hopper consists of **4 warps, or 128 threads**. This level is particularly important for operations such as WGMMA, where the 128 threads collectively participate in a Tensor Core matrix operation. It sits between the warp and CTA levels, but it is not a general scheduling hierarchy in exactly the same sense as a warp or CTA; it is primarily an important **collective-operation scope**.

A **CTA**, also called a **thread block**, contains one or more warps. Threads and warps within the CTA can cooperate using the CTA's shared memory and CTA-wide barriers such as `__syncthreads()`. This provides a larger cooperation domain than a warp, but communication and synchronization are correspondingly more expensive.

A **CTA cluster** groups multiple CTAs so that they can cooperate while remaining separate thread blocks. On architectures such as Hopper, clustered CTAs can use cluster synchronization and **Distributed Shared Memory (DSM)**, allowing one CTA to access shared memory belonging to another CTA in the same cluster.

The hierarchy can therefore be viewed as progressively larger cooperation domains: **warp → warpgroup → CTA → CTA cluster**. Moving upward generally allows more threads to cooperate and provides access to a larger collective working set, but synchronization and communication become less local and more expensive.

For a tiled GEMM, this execution hierarchy can also correspond to increasingly large regions of work: **thread tile → warp tile → warpgroup tile → CTA tile → cluster tile**. This second hierarchy describes the **mapping of computation onto the hardware**, rather than the hardware hierarchy itself.

:::{admonition} Question
:class: question

In conventional CUDA, a block of threads cooperatively loads a tile into shared memory using a flattened-thread scheme such as `i`, `i + blockDim.x`, `i + 2 * blockDim.x`, and so on. How should ordinary TMA and TMA multicast be understood in relation to this model?
:::

In conventional CUDA, there is normally a one to one relationship between the CTA responsible for a tile and the CTA local shared memory buffer receiving that tile. The threads within the CTA cooperatively perform the transfer, often using a loop such as `for (int i = threadIdx.x; i < TILE_SIZE; i += blockDim.x)`. Here, `threadIdx.x` and `blockDim.x` divide the memory transfer work among the threads of that CTA. This scheme is fundamentally CTA local because `threadIdx` is defined within a CTA and each CTA has its own shared memory allocation. If CTA 0 and CTA 1 both require the same GMEM data, they would conventionally perform separate cooperative loads into their own SMEM buffers rather than combining their thread indices to cooperatively fill one shared memory tile.

**Ordinary TMA preserves this same one CTA to one CTA local tile relationship.** A CTA still has a particular GMEM tile to transfer into its own SMEM buffer. What changes is how the bytes are moved. Instead of the threads explicitly dividing the transfer using `threadIdx.x`, one thread issues a `copy(...)` operation that describes the tensor transfer and TMA hardware performs the actual byte movement asynchronously. The CTA therefore remains responsible for receiving its own tile in its own shared memory, but its threads no longer have to distribute the individual memory operations among themselves.

**TMA multicast changes the one to one nature of the transfer.** Each CTA still has its own shared memory allocation, so multicast does not create one SMEM tile jointly owned by several CTAs. Instead, TMA hardware can make a transfer participate across multiple CTA local SMEM destinations within a cluster. `block_rank_in_cluster` identifies which CTA within the cluster is executing the code. That rank is then used by `get_slice(block_rank_in_cluster)` to select that CTA's role in the TMA copy mapping, while the multicast mask specifies which CTAs participate as destinations of the multicast transfer. This should not be viewed as extending the conventional flattened thread loading scheme across CTAs. `threadIdx.x` divides explicit byte moving work among CUDA threads within one CTA. `get_slice(block_rank_in_cluster)` instead selects a CTA level mapping for a transfer whose bytes are moved by TMA hardware. TMA multicast therefore allows the scope of the hardware managed transfer to involve multiple CTA local SMEM destinations without turning the CTAs themselves into one larger cooperative group of byte loading threads.

:::{admonition} Question
:class: question

In TMA multicast, is `get_slice(0)` actually linked to CTA 0, and if so, does that mean the data selected by slice 0 belongs to CTA 0? Under what condition could slice 0 and slice 1 be interchangeable?
:::

Yes, `get_slice(0)` is linked to CTA 0 in this code because CTA 0 obtains `block_rank_in_cluster == 0` and therefore calls `get_slice(0)`; CTA 1 similarly calls `get_slice(1)`. However, this is a link between the **CTA and its role in the `TiledCopy` mapping**, not ownership of the data. Slice 0 does not mean "CTA 0's data." `partition_S()` applies that slice's mapping to the GMEM tensor to determine the source coordinates, while the multicast mask independently determines which CTAs receive that transfer. The tutorial explicitly describes the CTA rank as specifying the offset used when slicing the GMEM tensor.

The slices are therefore different mappings in general, but they can be **interchangeable for a particular transfer**. For example, suppose slice 0 maps to GMEM elements 1–4 and slice 1 maps to 5–8, and both transfers are multicast to CTA 0 and CTA 1. If the mapping were instead constructed so slice 1 maps to 1–4 and slice 0 maps to 5–8, while the **same source elements are ultimately selected, they land at the same destination positions, and the same multicast mask is used**, the final result is equivalent. Thus, the slice number identifies which CTA participant executes a particular copy mapping; it does not give the transferred data an intrinsic CTA identity.

So the distinction is: **slice 0 is associated with CTA 0 as a copy participant, but the data selected through slice 0 is not thereby "CTA 0's data."** If swapping the slice assignments preserves the complete effective mapping, including the source coordinates, destination placement, and multicast recipients, the assignments can be **functionally interchangeable** and produce the same result.

:::{admonition} Question
:class: question

Is preserving the effective data mapping sufficient to say that slice 0 and slice 1 are fully interchangeable?
:::

No. The previous conditions establish **functional equivalence**, meaning that the same source data reaches the same destination positions in the same recipient CTAs. They do not establish **performance equivalence**, which is an additional condition that can be missed if interchangeability is judged only from the final data placement.

Changing the slice assignments can change which CTA issues a particular transfer and therefore potentially change the communication or execution pattern within the cluster. Two assignments may consequently produce exactly the same numerical result while having different performance characteristics. In that case they are functionally interchangeable, but they are **not fully interchangeable** from a performance perspective.

Therefore, the complete condition for treating two slice assignments as interchangeable is stronger than simply preserving the result. They must preserve the required source coordinates, destination placement, and multicast recipients **and also preserve the relevant performance characteristics**. If swapping the slices changes performance, then the answer to whether they are fully interchangeable is **no**, even though the computation remains functionally correct.

## TMA kernel

```cpp
template <typename T, int CTA_M, int CTA_N>
void host_fn(T* data, int M, int N) {
  using namespace cute;
 
  // create the GMEM tensor
  auto gmem_layout = make_layout(make_shape(M, N), LayoutRight{});
  auto gmem_tensor = make_tensor(make_gmem_ptr(T), gmem_layout);
 
  // create the SMEM layout
  auto smem_layout = make_layout(make_shape(CTA_M, CTA_N), LayoutRight{});
 
  // create the TMA object
  auto tma_load = make_tma_copy(SM90_TMA_LOAD{}, gmem_tensor, smem_layout);
 
  // invoke the kernel
  tma_load_kernel<CTA_M, CTA_N>
                 <<<dim3{M / CTA_M, N / CTA_N, 1}, 1>>>
                 (tma_load, gmem_tensor, smem_layout);
}
```

```cpp
template <typename T, int CTA_M, int CTA_N, class TmaLoad, class GmemTensor>
void tma_load_kernel(__grid_constant__ const TmaLoad tma_load, GmemTensor gmem_tensor) {
  using namespace cute;
  constexpr int tma_transaction_bytes = CTA_M * CTA_N * sizeof(T);
 
  __shared__ T smem_data[CTA_M * CTA_N];
  __shared__ uint64_t tma_load_mbar;
 
  auto smem_layout = make_layout(make_shape(CTA_M, CTA_N), LayoutRight{});
  auto smem_tensor = make_tensor(make_smem_ptr(smem_data), smem_layout);
 
  if (threadIdx.x == 0) {
    auto gmem_tensor_coord = tma_load.get_tma_tensor(shape(gmem_tensor));
 
    auto gmem_tensor_coord_cta = local_tile(
        gmem_tensor_coord,
        Tile<Int<CTA_M>, Int<CTA_N>>{},
        make_coord(blockIdx.x, blockIdx.y));
 
    initialize_barrier(tma_load_mbar, /* arrival count */ 1);
 
    set_barrier_transaction_bytes(tma_load_mbar, tma_transaction_bytes);
 
    auto tma_load_per_cta = tma_load.get_slice(0);
    copy(tma_load.with(tma_load_mbar),
         tma_load_per_cta.partition_S(gmem_tensor_coord_cta),
         tma_load_per_cta.partition_D(smem_tensor));
  }
  __syncthreads();
  wait_barrier(tma_load_mbar, /* phase */ 0);
 
  // after this line, the TMA load is finished
}
```

:::{admonition} Question
:class: question

In this `tma_load_kernel`, is the kernel body executed once per CTA or once per thread?
:::

It is executed **once per thread**. Every thread in the CTA enters `tma_load_kernel(...)` and runs the same function body independently.

The CTA is the group containing those threads. Code such as `if (threadIdx.x == 0)` restricts part of the kernel to thread 0, while declarations using `__shared__`, such as `smem_data` and `tma_load_mbar`, create storage that is shared by all threads in that CTA.

:::{admonition} Question
:class: question

If only thread 0 issues the TMA load, how can the other threads in the CTA access the data that it loads into shared memory?
:::

The key is that thread 0 is the only thread that **issues the TMA operation**, but it does not own the memory into which TMA loads the data. The destination begins with `__shared__ T smem_data[...]`, which creates one shared-memory allocation per CTA. Because the allocation is `__shared__`, every thread in that CTA can access the same `smem_data`.

Each thread constructs its own `smem_tensor` using `make_tensor(make_smem_ptr(smem_data), smem_layout)`. These are separate local CuTe objects, but they do not contain separate copies of the shared-memory tile. `make_smem_ptr(smem_data)` produces a CuTe shared-memory pointer referring to the common `smem_data`, while `make_tensor(...)` combines that pointer with the layout to create a `Tensor<Engine, Layout>` view of the storage.

Thread 0 then enters `if (threadIdx.x == 0)` and uses its `smem_tensor` when issuing `copy(...)`. This does not make the destination private to thread 0, because its `smem_tensor` is only a **non-owning view of the CTA-wide `smem_data`**. The view tells CuTe where the shared storage is and how tensor coordinates map onto that storage.

At the lower level, CuTe can recover the actual destination address from this view. `dst.data()` extracts the tensor's underlying CuTe storage object, which ultimately refers to `smem_data`, and `cute::raw_pointer_cast(dst.data())` unwraps that CuTe pointer representation to obtain the raw shared-memory pointer needed by the TMA machinery. This does not create or copy any memory; it works back from the tensor view to the address of the original `__shared__` allocation.

TMA therefore writes into the **CTA's shared-memory allocation**, even though thread 0 was responsible for issuing the operation. After the TMA transaction has completed and the required synchronization has occurred, the other threads can use their own `smem_tensor` views to access the loaded values. Their views refer to the same `smem_data` that TMA populated.

Thus, the important distinction is between **issuing the load and owning the destination**. Thread 0 issues the TMA load, but `smem_data` belongs to the CTA as shared memory. Each thread's `smem_tensor` is simply its own pointer-and-layout view of that same storage, which is why data loaded through thread 0's view subsequently becomes accessible through the views held by all the other threads.

:::{admonition} Question
:class: question

What does `tma_load.get_slice(0)` actually do?
:::

`get_slice(0)` does **not determine the GMEM source coordinates**. Those have already been established by `get_tma_tensor(...)` and narrowed to the CTA's source tile by `local_tile(...)`, producing `gmem_tensor_coord_cta`. Instead, `get_slice(0)` selects **logical participant 0's role in the `TiledCopy` mapping**, after which `partition_S(gmem_tensor_coord_cta)` applies that participant mapping to the already selected source tile.

In this particular non-multicast example, the distinction is largely redundant because the TMA copy has only one logical participant, participant 0. There is therefore no meaningful choice between different slices, but CuTe still uses the general `TiledCopy` interface. The purpose becomes important with multicast and multiple CTA participants, where `get_slice(block_rank_in_cluster)` selects the copy mapping associated with each participant.

:::{admonition} Question
:class: question

Why is the destination partition also obtained from `tma_load_per_cta` with `tma_load_per_cta.partition_D(smem_tensor)`?
:::

Because `tma_load_per_cta` represents **participant 0's complete copy mapping**, not merely its source mapping. The same participant-to-value mapping must be applied consistently to both sides of the transfer, so `partition_S(...)` applies it to the source and `partition_D(...)` applies it to the destination.

The original `smem_tensor` describes the whole shared-memory destination tile. `partition_D(smem_tensor)` determines the destination portion and arrangement corresponding to the values assigned to this participant, ensuring that the source selected by `partition_S(...)` is matched with the correct destination. Only the subsequent `copy(...)` actually performs the transfer.

:::{admonition} Question
:class: question

impossible question, what are the auto
:::

tbc

:::{admonition} Question
:class: question

Why is it important that `local_tile(...)` partitions the `ArithTuple` coordinate tensor rather than `gmem_tensor` itself? If `gmem_tensor_coord_cta` already has dimensions `[CTA_M, CTA_N]`, why does this distinction matter?
:::

Knowing that `gmem_tensor_coord_cta` has tile dimensions `[CTA_M, CTA_N]` does not by itself tell us **what the elements of that tile represent**. The important distinction is between tiling the **data tensor** and tiling a **coordinate tensor**. If CuTe did `local_tile(gmem_tensor, ...)`, the resulting tile would be a view whose elements correspond to the actual matrix elements of type `T` in GMEM.

Instead, the code first calls `tma_load.get_tma_tensor(...)`, which produces a coordinate tensor whose elements are `ArithTuple` coordinates understood by TMA. `local_tile(...)` is then applied to this coordinate tensor rather than to `gmem_tensor`. Therefore, `gmem_tensor_coord_cta` has shape `[CTA_M, CTA_N]`, but its conceptual contents are **coordinates, not matrix values**.

This distinction matters because TMA does not require the CUDA threads to dereference those GMEM coordinates and load the values themselves. The code is preparing the coordinates that will later be supplied to the TMA operation. At the point where `gmem_tensor_coord_cta` exists, the CTA has therefore selected **where its tile lies in the GMEM tensor's coordinate space**, but no matrix data has yet been transferred from GMEM.

For example, suppose a CTA owns a `2 × 2` region beginning at `(128,256)`. Tiling `gmem_tensor` would produce a view referring to the matrix values located at `(128,256)`, `(128,257)`, `(129,256)`, and `(129,257)`. Tiling the TMA coordinate tensor instead produces a tile representing those **coordinates themselves**, which the later `copy(...)` uses to tell TMA where to fetch the corresponding matrix values.

This is why knowing the type and dimensions of `gmem_tensor_coord_cta` does not make the `ArithTuple` distinction obsolete. Its `[CTA_M, CTA_N]` shape tells us the **extent of the tile**, while its coordinate-tensor or `ArithTuple` nature tells us the **kind of information represented by its elements**. In particular, `gmem_tensor_coord_cta` is a coordinate `Tensor` obtained by tiling `gmem_tensor_coord`, not a GMEM-backed data `Tensor` obtained by tiling `gmem_tensor`.

The important warning is therefore not to interpret `local_tile(gmem_tensor_coord, Tile<Int<CTA_M>, Int<CTA_N>>{}, ...)` as the familiar CUDA GEMM operation of obtaining a tiled view directly over the matrix data. **It obtains a tiled view over TMA coordinates instead.** The actual matrix values corresponding to those coordinates are not fetched until the subsequent TMA `copy(...)` is issued.

:::{admonition} Question
:class: question

Why did the ordinary CUDA GEMM involve a GMEM dereference even though the code did not explicitly use `*`, and why is the emphasis on the `ArithTuple` in TMA not immediately obvious?
:::

In C/C++, array indexing implicitly performs a pointer dereference. An expression such as `A[i]` is equivalent to `*(A + i)`, so a CUDA GEMM statement such as `As[ty][tx] = A[row * K + col]` computes a GMEM address and **immediately reads the matrix value stored there**.

This makes the emphasis on the `ArithTuple` in TMA easy to overlook at first. In ordinary CUDA GEMM, there was no separate object representing the coordinate `(row,col)` without accessing `A`. The index was calculated and immediately used to dereference the matrix. CuTe and TMA separate these operations by allowing the `ArithTuple` to represent and tile **the coordinates themselves without accessing the corresponding values**. The actual GMEM access is deferred until the later TMA `copy(...)` operation.

:::{admonition} Question
:class: question

**What are the different roles of `__syncthreads()` and `wait_barrier(...)` after only thread 0 sets up and issues the TMA operation?**
:::

The threads diverge at `if (threadIdx.x == 0)`, where thread 0 initializes the mbarrier and issues the TMA copy while the other threads skip that section. `__syncthreads()` then **synchronizes the CTA after this thread 0 only section**, ensuring that no thread proceeds until every thread has reached the synchronization point. As a consequence, the other threads cannot reach `wait_barrier(...)` before thread 0 has finished the preceding setup and issued the TMA request.

However, reaching `__syncthreads()` does **not** mean that the asynchronous TMA transfer has completed. The TMA hardware may still be moving data after thread 0 has issued the request and reached the synchronization point. `wait_barrier(...)` therefore serves the separate purpose of waiting for the **TMA transaction itself to complete** and establishing visibility of its SMEM writes to the waiting threads.

Thus, `__syncthreads()` synchronizes the **CUDA threads after their divergent execution**, while `wait_barrier(...)` synchronizes those threads with the **asynchronous TMA operation**. The first tells us that thread 0 has finished issuing and setting up the operation, while the second tells us that TMA has actually finished the tracked transfer.

:::{admonition} Question
:class: question

**What stride and starting-address alignment assumptions does a simple TMA load impose?**
:::

TMA requires the **GMEM tensor's starting address to be 16-byte aligned**. The tensor must have a contiguous direction with stride 1, while its other strides must correspond to **multiples of 16 bytes**.

For example, a row-major FP32 tensor has stride `(N, 1)`. Since each float occupies 4 bytes, the non-contiguous stride is `N × 4` bytes, so the requirement becomes `N % 4 == 0`.

## TMA kernel, load from SMEM to GMEM

```cpp
template <typename T, int CTA_M=32, int CTA_N=32>
void host_fn(T* data, int M, int N) {
  using namespace cute;
 
  // create the GMEM tensor
  auto gmem_layout = make_layout(make_shape(M, N), LayoutRight{});
  auto gmem_tensor = make_tensor(make_gmem_ptr(T), gmem_layout);
 
  // create the SMEM layout
  auto smem_layout = make_layout(make_shape(CTA_M, CTA_N), LayoutRight{});
 
  // create the TMA object
  auto tma_store = make_tma_copy(SM90_TMA_STORE{}, gmem_tensor, smem_layout);
 
  // invoke the kernel
  tma_store_kernel<CTA_M, CTA_N>
                  <<<dim3{M / CTA_M, N / CTA_N, 1}, CTA_M>>>
                  (tma_store, gmem_tensor, smem_layout);
}
 
template <typename T, int CTA_M, int CTA_N, class TmaStore, class GmemTensor>
void tma_store_kernel(__grid_constant__ const TmaStore tma_store, GmemTensor gmem_tensor) {
  using namespace cute;
  __shared__ T smem_data[CTA_M * CTA_N];
 
  auto smem_layout = make_layout(make_shape(CTA_M, CTA_N), LayoutRight{});
  auto smem_tensor = make_tensor(make_smem_ptr(T), smem_layout);
 
  // fill the rows of smem_data
  for (int j = 0; j < CTA_N; ++j) {
    smem_data(threadIdx.x, j) = threadIdx.x;
  }
  
  __syncthreads();
  tma_store_fence();
 
  if (threadIdx.x == 0) {
    auto gmem_tensor_coord = tma_store.get_tma_tensor(shape(gmem_tensor));
 
    auto gmem_tensor_coord_cta = local_tile(
      gmem_tensor_coord,
      Tile<Int<CTA_M>, Int<CTA_N>>{},
      make_coord(blockIdx.x, blockIdx.y));
 
    auto tma_store_per_cta = tma_store.get_slice(0);
    copy(tma_store,
         tma_store_per_cta.partition_S(smem_tensor),
         tma_store_per_cta.partition_D(gmem_tensor_coord_per_cta));
    // tma_store_arrive();
  }
  // tma_store_wait<0>();
}
```

:::{admonition} Question
:class: question

In the TMA store kernel, shared memory has shape CTA_M × CTA_N, but it is initialized using `for (int j = 0; j < CTA_N; ++j) { smem_data(threadIdx.x, j) = threadIdx.x; }`. There is no loop over `threadIdx.x`, no `i += blockDim.x` chunking, and `blockIdx` is not used in this loop. How does this fill the entire SMEM tile, and how could it instead be filled with arbitrary values?
:::

The kernel is launched with CTA_M threads per CTA using `<<<dim3{M / CTA_M, N / CTA_N, 1}, CTA_M>>>`. Therefore, each CTA contains threads whose `threadIdx.x` values range from 0 through `CTA_M - 1`. All of these threads execute the `j` loop concurrently. `threadIdx.x` selects a different **row** for each thread, while `j` sequentially iterates through all CTA_N **columns** of that row.

For example, thread 0 fills `(0,0), (0,1), ..., (0,CTA_N-1)`, thread 1 fills `(1,0), (1,1), ..., (1,CTA_N-1)`, and so on. Thus, the two dimensions of SMEM are covered by **parallelism across `threadIdx.x` for the rows and the `j` loop for the columns**. There is no need for an `i += blockDim.x` loop because the launch deliberately provides exactly one thread for every SMEM row.

The value does not have to be `threadIdx.x`. To initialize the tile with arbitrary values, the assignment could instead be `smem_data(threadIdx.x, j) = f(threadIdx.x, j)`, where `f` generates the desired value for each row and column.

`blockIdx.x` and `blockIdx.y` do not participate in filling this CTA's SMEM tile. They are used later by `local_tile(..., make_coord(blockIdx.x, blockIdx.y))` to determine **which CTA_M × CTA_N region of GMEM this CTA's completed SMEM tile will be stored into by TMA**.

:::{admonition} Question
:class: question

What is the key distinction between an mbarrier and a memory fence in TMA loads and stores, and how do `tma_store_fence()`, `tma_store_arrive()`, and `tma_store_wait()` relate when shared memory is reused?
:::

For a TMA **load from GMEM to SMEM**, TMA asynchronously produces the SMEM data. An **mbarrier** allows CUDA threads to wait until that transfer has completed before consuming the data. It is therefore primarily a **completion mechanism**: it answers, **"Has TMA finished writing SMEM?"**

For a TMA **store from SMEM to GMEM**, CUDA threads first produce the SMEM data and TMA subsequently consumes it. `__syncthreads()` ensures the CUDA threads have completed their cooperative writes, while `tma_store_fence()` establishes the required **visibility of those CUDA-written SMEM values to the asynchronous TMA proxy** before the TMA store is issued. The fence is therefore about **memory visibility and ordering across the CUDA/generic and asynchronous TMA access paths**, not about waiting for the TMA store to complete.

After the TMA store is issued, completion becomes important if the SMEM buffer will be reused. `tma_store_arrive()` commits the previously issued TMA stores into a completion group without blocking. `tma_store_wait()` subsequently waits for the required group to complete, ensuring that TMA has finished consuming the SMEM data before CUDA threads overwrite that storage.

The sequence is therefore CUDA writes SMEM → `__syncthreads()` → `tma_store_fence()` → TMA store → `tma_store_arrive()` → `tma_store_wait()` → reuse SMEM.

The key distinction is: **the fence makes earlier SMEM writes visible to the subsequent TMA store, whereas the mbarrier or store completion-group mechanisms determine when asynchronous TMA work has completed.**

:::{admonition} Question
:class: question

Why does NVIDIA use the word **proxy** in the TMA memory model, why are ordinary CUDA accesses called the **generic proxy** while TMA uses the **async proxy**, and how do `mbarrier`, `tma_store_fence()`, `tma_store_arrive()`, and `tma_store_wait()` fit into this model?
:::

A **proxy** identifies the mechanism through which a memory operation occurs. Ordinary CUDA thread loads and stores use the **generic proxy**, the normal memory-access path of executing threads. TMA uses the **async proxy** because the issuing thread only initiates the operation, while separate hardware performs the tensor transfer asynchronously. The same SMEM can therefore be accessed through either proxy.

For a **TMA load from GMEM to SMEM**, TMA writes SMEM through the async proxy. An **mbarrier** tracks completion of this asynchronous transfer so CUDA threads know when the loaded SMEM data is ready to consume.

For a **TMA store from SMEM to GMEM**, CUDA threads first write SMEM through the generic proxy. After the threads synchronize, **`tma_store_fence()`** establishes the required ordering and visibility between those generic-proxy writes and the async proxy that subsequently reads SMEM for the TMA store.

If store completion must also be tracked, **`tma_store_arrive()` commits the issued TMA stores into a completion group**, and **`tma_store_wait()` waits for the required group to complete**, for example before reusing the SMEM buffer.

Thus, **proxy identifies the memory-access path, the proxy fence establishes visibility across those paths, `mbarrier` tracks TMA-load completion, and store arrive/wait tracks TMA-store completion.**

## TMA multicast kernel

```cpp
template <typename T, int CTA_M, int CTA_N, class ClusterShape,
          class TmaLoad, class GmemTensor>
void tma_load_kernel(__grid_constant__ const TmaLoad tma_load,
                     GmemTensor gmem_tensor) {
  using namespace cute;
  uint32_t block_rank_in_cluster = cute::block_rank_in_cluster();
  constexpr uint32_t cluster_size = size<2>(ClusterShape{}));
  constexpr uint16_t tma_mcast_mask = (uint16_t(1) << cluster_size) - 1;
  constexpr int tma_transaction_bytes = CTA_M * CTA_N * sizeof(T);
 
  __shared__ T smem_data[CTA_M * CTA_N];
  __shared__ uint64_t tma_load_mbar;
 
  auto smem_layout = make_layout(make_shape(CTA_M, CTA_N), LayoutRight{});
  auto smem_tensor = make_tensor(make_smem_ptr(T), smem_layout);
  auto gmem_tensor_coord = tma_load.get_tma_tensor(shape(gmem_tensor));
  auto gmem_tensor_coord_cta = local_tile(
        gmem_tensor_coord,
        Tile<Int<CTA_M>, Int<CTA_N>>{},
        make_coord(blockIdx.x, blockIdx.y));
 
  if (threadIdx.x == 0) {
    initialize_barrier(tma_load_mbar, /* arrival count */ 1);
  }
  __syncthreads();
  cute::cluster_sync();
  cutlass::arch::fence_barrier_init();
 
  if (threadIdx.x == 0) {
    set_barrier_transaction_bytes(tma_load_mbar, tma_transaction_bytes);
    auto tma_load_per_cta = tma_load.get_slice(block_rank_in_cluster);
    copy(tma_load.with(tma_load_mbar, tma_mcast_mask),
         tma_load_per_cta.partition_S(gmem_tensor_coord_per_cta),
         tma_load_per_cta.partition_D(smem_tensor));
  }
  __syncthreads();
  wait_barrier(tma_load_mbar, /* phase */ 0);
 
  // after this line, the TMA load is finished
 
  cute::cluster_sync();
}
```

:::{admonition} Question
:class: question

Does a CTA cluster have shared memory that is common to all CTAs? If each CTA has its own shared memory, why is `cluster_sync()` needed?
:::

A CTA cluster does not create one new shared-memory allocation shared by all CTAs. Instead, **CTA 0 and CTA 1 each own distinct shared-memory allocations, but because they belong to the same CTA cluster, CTA 0 can access CTA 1's shared memory and CTA 1 can access CTA 0's shared memory through Distributed Shared Memory (DSMEM).**

The key distinction is therefore **per-CTA ownership, cluster-wide accessibility**. This is why `cluster_sync()` is needed. Once CTA 0 can access state in CTA 1's shared memory, CTA 0 may need to know that CTA 1 has initialized that state and reached the appropriate execution point before accessing it.

In the TMA multicast example, each CTA still has its own `tma_load_mbar` and destination SMEM. Multicast does not create one cluster-owned SMEM tile; it allows a cluster-level operation to involve the separate shared-memory destinations of multiple CTAs.

:::{admonition} Question
:class: question

**Does TMA multicast increase the number of bytes delivered compared with an ordinary TMA load?**
:::

No. **Multicast changes how many CTA local SMEM destinations receive the data, not the transaction byte count used for each receiving CTA.**

Suppose an ordinary TMA load transfers a 16 KB tile into a CTA's SMEM. With multicast to two CTAs, the same 16 KB tile is delivered into each CTA's corresponding SMEM destination. You do **not** change the transaction count to 32 KB simply because two CTAs receive the data.

This becomes particularly clear from the barrier. The `mbarrier` used to wait for the TMA load resides in shared memory and is therefore **CTA local**. After the cluster level synchronization, each CTA still has its own barrier and its own SMEM destination. The expected transaction byte count on that barrier therefore describes the bytes that must arrive **for that CTA's local transfer**, not the sum of the bytes deposited across every CTA participating in the multicast.

So if a 16 KB tile is multicast to two CTAs, TMA physically deposits the data into two separate SMEM destinations, but **each CTA's barrier is waiting for 16 KB of delivered data**. Multicast increases the number of destinations receiving the same payload. It does not increase the transaction byte count from the perspective of each CTA's barrier.

:::{admonition} Question
:class: question

Why does multicast TMA code call `__syncthreads()` and `cluster_sync()` after thread 0 initializes each CTA's mbarrier?
:::

Each CTA has its **own shared memory and its own mbarrier**. The barrier is associated with TMA data arriving in that CTA's destination SMEM, rather than simply with the CTA that issues the multicast operation.

For example, if CTA 0 issues a multicast that writes into both CTA 0 and CTA 1's SMEM, TMA must signal the corresponding barrier in **each destination CTA** as its transaction completes. CTA 1's barrier therefore participates even though CTA 1 did not issue the multicast.

After thread 0 initializes its CTA's barrier, `__syncthreads()` provides local CTA synchronization. `cluster_sync()` then provides cluster-wide synchronization, ensuring that **all CTAs have performed their barrier initialization before any CTA proceeds to issue a multicast operation that may target another CTA**.

These synchronization operations establish that the required initialization has been performed across the participating threads and CTAs. They do **not**, however, provide the separate cross-proxy visibility guarantee required for the TMA async machinery to interact with those newly initialized barriers.

:::{admonition} Question
:class: question

Why is `fence_barrier_init()` still required after `__syncthreads()` and `cluster_sync()`, and how is it different from `tma_store_fence()`?
:::

An mbarrier does not detect completion by watching for changes to SMEM. The TMA transaction is explicitly associated with an mbarrier, and the TMA hardware updates/signals that barrier as the asynchronous transaction completes. Consequently, the barrier initialized by CUDA threads must be **properly published and visible to the asynchronous machinery before TMA can use it as a synchronization object**.

This is the purpose of `fence_barrier_init()`. Thread 0 initialized the mbarrier through normal CUDA execution. `__syncthreads()` and `cluster_sync()` establish that the participating threads and CTAs have reached the required synchronization point, while `fence_barrier_init()` provides the required **visibility/ordering of the initialized barrier state for subsequent asynchronous TMA interaction**. It is about publishing the **mbarrier state**, not the matrix data that TMA will transfer.

`tma_store_fence()` is also a visibility/ordering fence, but it protects something different. Before a TMA store, CUDA threads have written the **actual matrix data in SMEM** through ordinary CUDA accesses, and TMA is about to read that data asynchronously. `tma_store_fence()` makes those preceding CUDA-written SMEM values properly visible/ordered for the subsequent TMA store.

The distinction is therefore very clean: **`fence_barrier_init()` publishes an initialized synchronization object so asynchronous TMA can safely interact with and signal it; `tma_store_fence()` publishes CUDA-written SMEM data so asynchronous TMA can safely read that data for a store.** Neither fence is primarily a completion wait. Completion is handled separately—for example, by waiting on the mbarrier for a TMA load or by `tma_store_arrive()`/`tma_store_wait()` for TMA stores.
