# Blackwell 2: clusters, multicast and the 2-SM UMMA

:::{admonition} Overview
:class: overview

- CTAs in a cluster can load one tile from global memory into several CTAs' shared memory at once with TMA multicast. A CTA in a row shares A with the rest of its row, and a CTA in a column shares B with its column.
- Two neighbouring CTAs can run one UMMA together, the 2-SM UMMA. Each holds half of A, half of B and half of the accumulator, and only the even CTA of the pair issues it.
- Both need barriers that reach across CTAs: bit masks of the CTAs to signal, and arrival counts of the CTAs to wait for.
:::

This page follows the structure of Colfax Research's [Blackwell clusters tutorial](https://research.colfax-intl.com/cutlass-tutorial-gemm-with-thread-block-clusters-on-nvidia-blackwell-gpus/), in new words. The article walks through two of NVIDIA's CuTe tutorials, so the code below is those files, at CUTLASS commit `c01754f`:

- [`03_mma_tma_multicast_sm100.cu`](https://github.com/NVIDIA/cutlass/blob/c01754ffdfe8dfb16b5e26b73ffea8028f687a55/examples/cute/tutorial/blackwell/03_mma_tma_multicast_sm100.cu), a one-SM UMMA fed by TMA multicast.
- [`04_mma_tma_2sm_sm100.cu`](https://github.com/NVIDIA/cutlass/blob/c01754ffdfe8dfb16b5e26b73ffea8028f687a55/examples/cute/tutorial/blackwell/04_mma_tma_2sm_sm100.cu), the same with the 2-SM UMMA.

The diagrams are drawn for this page.

**The running example.** Both files use the problem from Blackwell 1 and a cluster of $4 \times 4 \times 1$:

| | Example 3 | Example 4 |
|---|---|---|
| Problem $M \times N \times K$ | $512 \times 1024 \times 256$ | the same |
| UMMA | $128 \times 256 \times 16$, one CTA | $256 \times 256 \times 16$, two CTAs |
| Per CTA, each stage | A $128 \times 64$, B $256 \times 64$ | A $128 \times 64$, B $128 \times 64$ |
| Cluster | $4 \times 4 \times 1$, 16 CTAs | the same, 8 pairs |
| Grid | $4 \times 4$, one cluster | the same |

## 1. Thread block clusters

A cluster is a group of CTAs that run on SMs close together, in the same GPC, at the same time. Clusters came with Hopper. CTAs in a cluster can read and write each other's shared memory, distributed shared memory, and synchronise through mbarriers that all of them can see.

### 1.1 Launching with clusters

The cluster shape is a `dim3` given at launch, $\langle x, y, z \rangle$. Up to 8 CTAs is portable, and H100 and B200 allow 16 if the kernel opts in. $\langle 1, 1, 1 \rangle$ is a cluster of one, and the cluster shape has to divide the grid. CUTLASS launches with `launch_kernel_on_cluster`, which takes the grid, block and cluster sizes, the shared memory size, the kernel and its arguments:

[`03_mma_tma_multicast_sm100.cu`, lines 569–571](https://github.com/NVIDIA/cutlass/blob/c01754ffdfe8dfb16b5e26b73ffea8028f687a55/examples/cute/tutorial/blackwell/03_mma_tma_multicast_sm100.cu#L569-L571).

```cpp
dim3 dimCluster(size<0>(cluster_shape), size<1>(cluster_shape), size<2>(cluster_shape));
dim3 dimGrid(size(ceil_div(Gemm_M, bM * size<1>(cluster_layout_vmnk))) * dimCluster.x,
             size(ceil_div(Gemm_N, bN * size<2>(cluster_layout_vmnk))) * dimCluster.y);
```

[`03_mma_tma_multicast_sm100.cu`, lines 588–589](https://github.com/NVIDIA/cutlass/blob/c01754ffdfe8dfb16b5e26b73ffea8028f687a55/examples/cute/tutorial/blackwell/03_mma_tma_multicast_sm100.cu#L588-L589).

```cpp
cutlass::ClusterLaunchParams params = {dimGrid, dimBlock, dimCluster, smemBytes};
cutlass::Status status = cutlass::launch_kernel_on_cluster(params, (void const*) kernel_ptr,
```

:::{admonition} Going further
:class: my-more

From my review: the opt-in for 16 CTAs is the attribute `cudaFuncAttributeNonPortableClusterSizeAllowed`. The example doesn't set it itself, because `launch_kernel_on_cluster` does: `cutlass/cluster_launch.hpp`, line 143 at the pinned commit, calls `cudaFuncSetAttribute(kernel_function, cudaFuncAttributeNonPortableClusterSizeAllowed, 1)`.
:::

In a GEMM the cluster's dimensions usually line up with M, N and K, with K being 1 unless the K loop is split. A cluster then covers a block of neighbouring output tiles, which helps both the caches and multicast.

### 1.2 TMA multicast

Multicast loads one tile into the shared memory of several CTAs of a cluster at once, which cuts global memory traffic. Each participating CTA loads its share and sends it to all the others. With 4 CTAs, each loads a quarter, so the cluster issues a quarter as many loads. Strictly, multicast is the hardware feature and splitting the tile among the CTAs is a way of using it, but the article treats the two as one, and so does this page.

## 2. Example 3: GEMM with TMA multicast

The example's cluster is $4 \times 4$. Draw a $2 \times 2$ cluster first, where each CTA computes a $b_M \times b_N$ tile, so the cluster covers $2b_M \times 2b_N$. Each K step, every CTA needs a $b_M \times b_K$ tile of A and a $b_N \times b_K$ tile of B. Without multicast that is 8 loads for the cluster. But the two CTAs in a row need the same A tile, and the two in a column the same B tile, so only 4 different tiles are needed. Each CTA takes part in two multicasts, one for A along its row and one for B along its column.

![A 2 × 2 cluster: the CTAs in a row share a tile of A, the CTAs in a column share a tile of B, so four loads feed eight tile slots](blackwell-2/cluster-share.svg)

:::{admonition} My question
:class: my-q

**In ordinary tiled CUDA GEMM, let one CTA compute a `BM × BN` output tile using a `BK`-wide reduction tile. Define `NBM = M/BM`, `NBN = N/BN`, and `NBK = K/BK`. For a fixed K partition, such as the first `BK`-wide partition, how many times are the corresponding regions of A and B loaded from GMEM? If TMA multicast instead groups output CTAs into `CM × CN` clusters aligned with the M/N output-tile grid, derive the remaining A and B loading multiplicities. Use the limiting case in which one cluster spans the entire output matrix to motivate the result. Is this a TMA-side or UMMA-side result?**

Without clusters, each A tile is loaded `NBN` times and each B tile `NBM` times. With `CM × CN` clusters, A is loaded `NBN/CN` times and B `NBM/CM` times. It is a TMA-side result.

**Ordinary GEMM.** A is cut into `NBM × NBK` tiles and B into `NBK × NBN`. For the first `BK` partition, the grid uses the leftmost `1/NBK` of A and the topmost `1/NBK` of B. Every CTA has its own shared memory, so every output CTA along N loads the same A tile itself: `NBN` loads. Likewise every output CTA along M loads the same B tile: `NBM` loads.

**One cluster over the whole output.** Every CTA that needs a given A tile, and every CTA that needs a given B tile, is then in the one cluster, and multicast hands each tile to all of them. Both counts fall to 1. Each tile is still fetched once for this K partition, but never twice.

**`CM × CN` clusters.** One cluster owns a `(CM × BM) × (CN × BN)` patch of C, and the grid holds `NBM/CM` clusters along M and `NBN/CN` along N. An A tile was loaded `NBN` times, once by each CTA along N. Each cluster holds `CN` of those CTAs, and multicast removes the repeats among them, so what is left is one load per cluster along N: `NBN/CN`. The same argument the other way gives B `NBM/CM`.

So multicast cuts A's repeats by a factor of `CN` and B's by `CM`. The repeats that remain are **between clusters**: multicast shares a load among the CTAs of one cluster, but each cluster still fetches what it needs.

This is a **TMA-side** result, about global-to-shared traffic. `umma_arrive_multicast` plays no part in it: it signals when MMAs have finished, so that the multicast buffers can be overwritten.
:::

:::{admonition} My question
:class: my-q

**Given that `CM × CN` TMA-multicast clustering reduces the per-K-partition loading multiplicities to `A: NBN/CN` and `B: NBM/CM`, how can this be visualized as the ordinary tiled GEMM reuse pattern repeating at the cluster level?**

The same pattern appears twice, once with CTAs as the tiles and once with clusters as the tiles.

At the CTA level, each CTA computes one `BM × BN` output tile. Across K it needs the A tiles of its output row and the B tiles of its output column, so the same A tile is wanted by `NBN` CTAs along N and the same B tile by `NBM` CTAs along M.

Multicast groups the CTAs into `CM × CN` clusters, each computing a `(CM × BM) × (CN × BN)` patch. Inside the patch it removes the repeated A loads across the `CN` CTA positions and the repeated B loads across the `CM` positions.

Now **zoom out and treat each cluster as one larger output tile**. For a K partition, a cluster needs the A region of its cluster row and the B region of its cluster column, and so do the other clusters in that row or column. Multicast doesn't cross cluster boundaries, so this reuse becomes repeated loading **between clusters**. The cluster grid is `NBM/CM` by `NBN/CN`, so each A region is loaded by the `NBN/CN` clusters along N and each B region by the `NBM/CM` clusters along M.

**CTAs tile a patch inside a cluster, and clusters tile the whole output. At both levels A is reused across N and B across M. Multicast removes the repeats inside a cluster and leaves the same pattern, with its repeats, between clusters.**
:::

### 2.1 Synchronising the loads

Two things must be waited for in every stage. All the loads into this CTA's shared memory must have arrived, whichever CTA issued them. And before a buffer is reused, all the MMAs that read it must have finished, including other CTAs' MMAs, since they read the same data in their own shared memory.

For the first, the PTX `cp.async.bulk.tensor` gets `.multicast::cluster`, a `.cta_group`, and a 16-bit `ctaMask`, where bit $i$ means the CTA of rank $i$ in the cluster receives the data. The rank, `%cluster_ctarank` or `cute::block_rank_in_cluster()`, counts the cluster column-major, M first:

$$
\text{rank} = m + 4n \quad \text{in a } 4 \times 4 \text{ cluster.}
$$

The file's own comment works an example, the CTA at $m = 1$, $n = 2$, rank 9. Its row along N is ranks 1, 5, 9 and 13, and its column along M is ranks 8 to 11:

[`03_mma_tma_multicast_sm100.cu`, lines 271–282](https://github.com/NVIDIA/cutlass/blob/c01754ffdfe8dfb16b5e26b73ffea8028f687a55/examples/cute/tutorial/blackwell/03_mma_tma_multicast_sm100.cu#L271-L282).

```cpp
// Each CTA with the same m-coord will load a portion of A
// Each CTA with the same n-coord will load a portion of B
// Multicast behavior for CTA 1,2 in the cluster
//   A multicast            B multicast
//    0  1  2  3             0  1  2  3
// 0  -  -  -  -          0  -  -  X  -
// 1  X  X  X  X          1  -  -  X  -
// 2  -  -  -  -          2  -  -  X  -
// 3  -  -  -  -          3  -  -  X  -
// tma_multicast_mask_A = 0x2222
// tma_multicast_mask_B = 0x0F00
// mma_multicast_mask_C = 0x2F22
```

![The 4 × 4 cluster by rank, with the row and column of the CTA at m = 1, n = 2 marked, and its masks for A, B and the MMA barrier](blackwell-2/cluster-masks.svg)

So its A mask is `0x2222` and its B mask `0x0F00`. For the CTA at rank 0 they would be `0x1111` and `0x000F`.

:::{admonition} Another example
:class: my-word

The article works the same thing for rank 11. `get_flat_coord` turns the rank, which says nothing about rows or columns by itself, into the coordinate `(V,M,N,K) = (0,3,2,0)`. `create_tma_multicast_mask<2>` varies mode 2, N, and keeps V, M and K, which selects ranks 3, 7, 11 and 15: `0x8888` for A, an M × K operand, which the CTAs differing only in N can share. `create_tma_multicast_mask<1>` varies mode 1, M, which selects ranks 8 to 11: `0x0F00` for B, a K × N operand, shared by the CTAs differing only in M.
:::

On the host, the multicast copy atoms say how many CTAs share each operand: A is split among the 4 CTAs along N, and B among the 4 along M.

[`03_mma_tma_multicast_sm100.cu`, lines 528–560](https://github.com/NVIDIA/cutlass/blob/c01754ffdfe8dfb16b5e26b73ffea8028f687a55/examples/cute/tutorial/blackwell/03_mma_tma_multicast_sm100.cu#L528-L560). Comments marked `>>` are added here.

```cpp
Copy_Atom tma_atom_A = make_tma_atom(
    SM90_TMA_LOAD_MULTICAST{},       // TMA load operation with multicast
    mA,                              // Source GMEM tensor
    sA_layout,                       // Destination SMEM layout
    select<0,2>(mma_tiler),          // MK Tiler for TMA operation
    // >> A is shared along N
    size<2>(cluster_layout_vmnk)     // The number of CTAs in the N-mode for multicasting
  );
Tensor mA_tma = tma_atom_A.get_tma_tensor(shape(mA));   // (Gemm_M, Gemm_K)

print("tma_atom_A:\t"); print(tma_atom_A); print("\n");
// tma_atom_A:     Copy_Atom
//  ThrID:        _1:_0
//  ValLayoutSrc: (_1,_8192):(_0,_1)
//  ValLayoutDst: (_1,_8192):(_0,_1)
//  ValLayoutRef: (_1,_8192):(_0,_1)
//  ValueType:    16b

Copy_Atom tma_atom_B = make_tma_atom(
    SM90_TMA_LOAD_MULTICAST{},      // TMA load operation with multicast
    mB,                             // Source GMEM tensor
    sB_layout,                      // Destination SMEM layout
    select<1,2>(mma_tiler),         // NK Tiler for TMA operation
    // >> B is shared along M
    size<1>(cluster_layout_vmnk)    // The number of CTAs in the M-mode for multicasting
  );
Tensor mB_tma = tma_atom_B.get_tma_tensor(shape(mB));   // (Gemm_N, Gemm_K)

print("tma_atom_B:\t"); print(tma_atom_B); print("\n");
// tma_atom_B:     Copy_Atom
//  ThrID:        _1:_0
//  ValLayoutSrc: (_1,_16384):(_0,_1)
//  ValLayoutDst: (_1,_16384):(_0,_1)
//  ValLayoutRef: (_1,_16384):(_0,_1)
//  ValueType:    16b
```

:::{admonition} In other words
:class: my-word

`select<0,2>(mma_tiler)` picks modes M and K of the `(M,N,K)` tiler, the shape of the A tile; it has nothing to do with the cluster's shape. `size<2>(cluster_layout_vmnk)` is the cluster's N extent, 4, the number of CTAs sharing A. That number is a choice of the GEMM, not a PTX rule: A depends on M and K but not on N, so all CTAs with the same M need the same A tile, and the obvious thing is to share it across the whole N extent of the cluster. Which four ranks they are comes later, from the mask.
:::

In the kernel, `tma_partition` takes the CTA's coordinate along the sharing mode and the layout of that mode, and gives this CTA its part. The masks come from `create_tma_multicast_mask`, which sets the bits of every CTA that differs from this one only in the listed modes:

[`03_mma_tma_multicast_sm100.cu`, lines 285–309](https://github.com/NVIDIA/cutlass/blob/c01754ffdfe8dfb16b5e26b73ffea8028f687a55/examples/cute/tutorial/blackwell/03_mma_tma_multicast_sm100.cu#L285-L309). Comments marked `>>` are added here.

```cpp
auto cta_in_cluster_coord_vmnk = cluster_layout_vmnk.get_flat_coord(int(cute::block_rank_in_cluster()));

// Project the cluster_layout for tma_A along the N-modes
auto [tAgA, tAsA] = tma_partition(tma_atom_A,
                                  get<2>(cta_in_cluster_coord_vmnk),          // The CTA coordinate along N mode of the cluster
                                  make_layout(size<2>(cluster_layout_vmnk)),  // The CTA layout along N mode of the cluster
                                  group_modes<0,3>(tCsA), group_modes<0,3>(tCgA));

// Project the cluster_layout for tma_B along the M-modes
auto [tBgB, tBsB] = tma_partition(tma_atom_B,
                                  get<1>(cta_in_cluster_coord_vmnk),          // The CTA coordinate along M mode of the cluster
                                  make_layout(size<1>(cluster_layout_vmnk)),  // The CTA layout along M mode of the cluster
                                  group_modes<0,3>(tCsB), group_modes<0,3>(tCgB));

// Project the cluster_layout and cta_coord along the N-mode to determine the multicast mask for A
// >> mode 2 is N: the CTAs in this row
uint16_t tma_mcast_mask_a = create_tma_multicast_mask<2>(cluster_layout_vmnk, cta_in_cluster_coord_vmnk);
// Project the cluster_layout and cta_coord along the M-mode to determine the multicast mask for B
// >> mode 1 is M: the CTAs in this column
uint16_t tma_mcast_mask_b = create_tma_multicast_mask<1>(cluster_layout_vmnk, cta_in_cluster_coord_vmnk);
// Project the cluster_layout and cta_coord along the VM + VN-modes to determine the multicast mask for C
uint16_t mma_mcast_mask_c = create_tma_multicast_mask<0,1>(cluster_layout_vmnk, cta_in_cluster_coord_vmnk) |
                            create_tma_multicast_mask<0,2>(cluster_layout_vmnk, cta_in_cluster_coord_vmnk);

// Calculate total bytes that TMA will transfer each tile to track completion
// >> the whole A and B tiles land in this CTA, whoever loaded them
int tma_transaction_bytes = sizeof(make_tensor_like(tAsA))
                          + sizeof(make_tensor_like(tBsB));
```

After `tma_partition`, every CTA's `tAgA` looks like a whole tile. Only the starting coordinate, the `ArithTuple` offset, differs from CTA to CTA. The byte count is for whole tiles, $128 \times 64 + 256 \times 64$ FP16 values, 49,152 bytes, because every CTA receives everything even though it loads a quarter.

:::{admonition} In other words
:class: my-word

`tma_partition` moves no data. It cuts the CTA's existing views of the A tile, `tCgA` in global memory and `tCsA` in shared memory, into the part this CTA loads. Its second and third arguments say where the CTA sits among the CTAs sharing A: `get<2>` of the coordinate, 2 for rank 11, and a layout of the 4 CTAs along N. `group_modes<0,3>` only regroups modes 0 to 2 of each view into one tile mode, so that CuTe can partition them; nothing moves or is flattened in memory.

The results print as `tAgA: ArithTuple(0,0) o (((_64,_128),_1),4)` and `tAsA: Sw<3,4,3>_smem_ptr[16b](…) o ((_8192,_1))`. `tAgA` holds global coordinates, not values, and keeps the $64 \times 128$ shape. `tAsA` shows the same tile as 8192 values, $64 \times 128$, with the swizzle `Sw<3,4,3>` still carrying the real address mapping. Neither shows a split such as $64 \times 32$. CuTe's `tma_partition` keeps the shape and moves the start: it ends with `domain_offset`, adding the CTA's place among the 4 times $8192/4 = 2048$ values. Rank 0 sits first, so its start is `(0,0)`.

Rank 1 prints `ArithTuple(0,128)`. That 128 is an M coordinate: `mA` prints as `(512,256):(_1@1,_1@0)`, so coordinate 0 is K and coordinate 1 is M, and the k-tile mode's stride `_64@0` steps along K. Rank 1 is $m = 1$, $n = 0$: the next M tile, which starts at row 128, and the first CTA along N, so it adds no offset of its own. A CTA that differs from rank 0 only in N shows the offset. For rank 4, $m = 0$, $n = 1$, 2048 values into the $64 \times 128$ tile is K 0 and M 32, so its start should be `(0,32)`: its share is rows 32 to 63 of the A tile. I worked that out from the code and didn't print it.
:::

The barrier and the loop:

[`03_mma_tma_multicast_sm100.cu`, lines 322–357](https://github.com/NVIDIA/cutlass/blob/c01754ffdfe8dfb16b5e26b73ffea8028f687a55/examples/cute/tutorial/blackwell/03_mma_tma_multicast_sm100.cu#L322-L357). Comments marked `>>` are added here.

```cpp
// Barrier Initialization
// Barriers in SMEM initialized by a single thread.
if (elect_one_warp && elect_one_thr) {
  // The number of CTAs that participates in multicast operation with this CTA (for both A and B matrices)
  // >> 4 + 4 − 1 = 7: this CTA's row and column
  int num_mcast_participants = size<1>(cluster_layout_vmnk) + size<2>(cluster_layout_vmnk) - 1;
  cute::initialize_barrier(shared_storage.mma_barrier, /* num_ctas */ num_mcast_participants);
  cute::initialize_barrier(shared_storage.tma_barrier, /* num_threads */ 1);
}
int mma_barrier_phase_bit = 0;  // Each barrier has an associated phase_bit.
int tma_barrier_phase_bit = 0;  // Each barrier has an associated phase_bit.
cute::cluster_sync();           // Make sure all threads across all CTAs in Cluster observe barrier initialization.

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
    // >> mbarrier.arrive.expect_tx with the bytes
    cute::set_barrier_transaction_bytes(shared_storage.tma_barrier, tma_transaction_bytes);
    // >> copy with this CTA's barrier and its multicast mask
    copy(tma_atom_A.with(shared_storage.tma_barrier,tma_mcast_mask_a), tAgA(_,k_tile), tAsA); // Load MmaTile_M x MmaTile_K A tile
    copy(tma_atom_B.with(shared_storage.tma_barrier,tma_mcast_mask_b), tBgB(_,k_tile), tBsB); // Load MmaTile_N x MmaTile_K B tile
  }

  // Step 2b: Execute the MMAs for this tile

  // Wait for TMA loads to SMEM to complete
  cute::wait_barrier(shared_storage.tma_barrier, tma_barrier_phase_bit);
  tma_barrier_phase_bit ^= 1;
```

An mbarrier keeps an arrival count, set at initialisation, and a transaction count in bytes. `set_barrier_transaction_bytes` is `mbarrier.arrive.expect_tx`: it makes the one arrival and adds the bytes, and the TMA copies, from whichever CTA, count them down. Then all threads wait on the phase, which flips each K tile.

:::{admonition} In other words
:class: my-word

**The election.** `elect_one_warp && elect_one_thr` picks one thread of one warp to set up the barrier and issue the copies. PTX's `elect.sync` elects one lane within a warp, so CUTLASS first picks the warp and then a lane in it. That is how this code gets one issuer per CTA. Any one thread would serve the barrier: Blackwell 1 notes that `threadIdx.x == 0` would do the same.

**The arrival count of 1.** Each CTA has its own barrier, because each CTA has its own destination in shared memory. The one arrival is made by `set_barrier_transaction_bytes`, whose PTX, `mbarrier.arrive.expect_tx`, registers the byte count and arrives once. After that the phase completes when the expected bytes have landed.

**The phase bit.** The barrier itself moves to a new phase when one completes and is ready for reuse. The wait is by parity, so the code tracks whether the current phase is even or odd. The bit follows the barrier's own phases; it adds no tracking of its own.

**`cluster_sync()` after initialisation.** A multicast writes into other CTAs' shared memory and signals their barriers. So before any CTA issues one, every CTA's barrier must be set up.

**The byte count.** The sum of A's and B's destination bytes, all that must land in *this* CTA's shared memory. It is not multiplied by the number of CTAs sharing: each barrier counts what arrives in its own CTA.

**No `commit_batch`.** These loads complete through the mbarrier, not through an async group, and PTX treats these as two separate ways of tracking completion. A commit is needed only for operations tracked by a group. Here the bytes of both copies count down the barrier, which in effect groups them.

**The wait.** It waits until the current phase completes, when A and B have both arrived. The TMA runs in the async proxy, so the issuing thread carrying on, or ordinary threads synchronising, proves nothing about the writes. PTX requires a completion wait before the result of an async copy is used.
:::

### 2.2 Synchronising after the UMMA

A CTA mustn't overwrite its A buffer until every CTA in its row has finished reading the copy of A in *its* shared memory, since it will load the next quarter of A into all of them. The same goes for B and its column. A `cluster_sync()` would work, but it waits for all 16 CTAs. Only $3 + 3$ others matter.

`tcgen05.commit` can arrive on barriers in other CTAs, given a mask. CUTLASS wraps it as `umma_arrive_multicast`:

[`03_mma_tma_multicast_sm100.cu`, lines 363–374](https://github.com/NVIDIA/cutlass/blob/c01754ffdfe8dfb16b5e26b73ffea8028f687a55/examples/cute/tutorial/blackwell/03_mma_tma_multicast_sm100.cu#L363-L374). Comments marked `>>` are added here.

```cpp
if (elect_one_warp) {
  // Execute a MmaTile_M x MmaTile_N x MmaTile_K GEMM
  for (int k_block = 0; k_block < size<2>(tCrA); ++k_block) {
    gemm(tiled_mma, tCrA(_,_,k_block), tCrB(_,_,k_block), tCtAcc);
    tiled_mma.accumulate_ = UMMA::ScaleOut::One;
  }
  // Ensure MMAs are completed, only then we can reuse the A and B SMEM.
  // >> one arrival on the barrier of every CTA in this one's row and column
  cutlass::arch::umma_arrive_multicast(&shared_storage.mma_barrier, mma_mcast_mask_c); // All multicasting CTAs encoded in mask.
}
// Wait MMAs to complete to avoid overwriting the A and B SMEM.
cute::wait_barrier(shared_storage.mma_barrier, mma_barrier_phase_bit);
mma_barrier_phase_bit ^= 1;
```

The mask is the union of the row and the column, `0x2F22` for rank 9 and `0x111F` for rank 0. Each CTA's barrier expects one arrival from each CTA in its row and column, itself included: $4 + 4 - 1 = 7$. In general, `size<1>(cluster_layout_vmnk) + size<2>(cluster_layout_vmnk) - 1`. `umma_arrive_multicast` elects its own thread, so no election is needed around it.

:::{admonition} In other words
:class: my-word

**The arrival count.** `initialize_barrier(shared_storage.mma_barrier, num_mcast_participants)` sets up a barrier that says: this CTA may not reuse its A and B buffers until every CTA whose MMA reads these shared tiles has finished. It counts arrivals only; no bytes are involved, unlike the TMA barrier.

**`if (elect_one_warp)`.** This picks the warp that drives the UMMAs. It doesn't launch 32 UMMAs: a UMMA is issued by one thread, and CUTLASS's MMA code does that election inside.

**`umma_arrive_multicast`.** This is `tcgen05.commit … mbarrier::arrive::one … multicast::cluster`. The hardware tracks the earlier `tcgen05` operations of the issuing thread and, only when they have actually finished, arrives once on each barrier in the mask.

**The wait.** All threads of the CTA wait on their own barrier. Its 7 arrivals can come from this CTA's UMMAs and from other CTAs' UMMAs, so several asynchronous, possibly remote completions become one local condition, `mbarrier.try_wait.parity` on the barrier. It is not a barrier over the whole cluster like `cluster_sync()`: a CTA waits only for the $M + N - 1$ CTAs that share its data.

**The phase bit.** It flips $0 \to 1 \to 0$ so that the same barrier can be reused every K tile without mistaking the last phase's completion for this one's.
:::

![The MMA barrier of rank 9: seven CTAs, its row and its column, each arrive once when their UMMAs on the shared tiles finish](blackwell-2/mma-barrier.svg)

Because each CTA waits only for the CTAs whose data it shares, some CTAs can run ahead and issue the next loads while others are still computing.

:::{admonition} My question
:class: my-q

**In a `4 × 4` Blackwell GEMM CTA cluster, each CTA's `mma_barrier` waits for MMA completions from the CTAs in its row and column: `4 + 4 - 1 = 7` arrivals rather than all 16 CTAs. How can one CTA proceed to the next K iteration while a CTA outside its seven direct contributors is still computing? If a slow CTA delays the CTAs in its row and column, and those CTAs are themselves dependencies of other rows and columns, can that delay eventually back-propagate through the whole cluster?**

A CTA can go on because its barrier needs only its seven direct contributors. And yes, a slow CTA can still hold it up indirectly, and a lasting delay can spread through the cluster. What matters is the difference between **direct barrier dependencies** and **backpressure passed along**.

`tcgen05.mma` is asynchronous, and `tcgen05.commit` arrives on the barrier only when the tracked MMAs have finished.

Take CTA `(0,0)` and a slow CTA `(3,3)`. They share no row and no column, so `(3,3)` gives `(0,0)` no arrival. But `(0,3)` gives `(0,0)` one, and `(3,3)` gives `(0,3)` one. Whether `(0,0)` blocks therefore depends on `(0,3)`:

- If `(0,3)` has already finished `UMMA(K)`, its arrival for `(0,0)` is already made. `(0,3)` may then block waiting for `(3,3)`, but that doesn't undo its arrival, so `(0,0)` can complete its K-stage barrier once its other arrivals are in.
- If `(0,3)` was already stalled at an earlier stage and **hasn't reached and finished `UMMA(K)`**, it can't make the arrival `(0,0)` needs, so `(0,0)` blocks. The delay has passed along: `(3,3)` holds up `(0,3)`, which holds up `(0,0)`.

So: **a CTA's barrier can't complete until all seven of its direct contributors have made their arrivals for that phase.** A contributor can itself be held up by a CTA outside the waiting CTA's row and column. The row and column sets overlap across the cluster, so a lasting skew can spread until the whole cluster is held back.

What the targeted barrier saves is an **immediate full-cluster synchronisation point**. If `(0,0)` already has its seven arrivals, `(3,3)` still computing doesn't make it wait just because both are in the cluster. A `cluster_sync()` would.

This is also how some K skew can live with multicast. The CTAs sharing an A or B load need to be close enough in K to use that transfer, but the 16 CTAs needn't run in lockstep. The targeted barriers allow some drift, and the overlapping dependencies and the next K stages limit how far it goes.
:::

## 3. Example 4: the 2-SM UMMA with multicast

The 2-SM UMMA lets two neighbouring CTAs in a cluster run one MMA together. It has no official name. The article calls it the 2-SM UMMA or pair-UMMA, and the ordinary kind the 1-SM UMMA. With it, an MMA's coordinate and a CTA's coordinate are no longer the same, and the CTAs are arranged in four dimensions, peer, M, N and K. CUDA grids have three, so some of the indexing is done by hand.

### 3.1 Clusters of CTA pairs

CTAs whose ranks differ only in bit 0, 0 and 1, 2 and 3, and so on, form a pair. The even one is the leader. Pairs are formed along the first mode of the cluster with size at least 2, which for $\langle 4, 4, 1 \rangle$ is M, and the 2-SM UMMA needs them along M.

The cluster layout is divided by the atom's thread layout, which is now 2:

[`04_mma_tma_2sm_sm100.cu`, lines 164–171](https://github.com/NVIDIA/cutlass/blob/c01754ffdfe8dfb16b5e26b73ffea8028f687a55/examples/cute/tutorial/blackwell/04_mma_tma_2sm_sm100.cu#L164-L171).

```cpp
Layout cluster_layout_vmnk = tiled_divide(make_layout(cluster_shape),
                                          make_tile(typename TiledMMA::AtomThrID{}));

// Construct the MMA grid coordinate from the CTA grid coordinate
auto mma_coord_vmnk = make_coord(blockIdx.x % size<0>(cluster_layout_vmnk), // Peer CTA coordinate
                                 blockIdx.x / size<0>(cluster_layout_vmnk), //    MMA-M coordinate
                                 blockIdx.y,                                //    MMA-N coordinate
                                 _);                                        //    MMA-K coordinate
```

With a cluster of $4 \times 4 \times 1$ that gives `((_2),_2,_4,_1)`: 8 pairs, arranged $2 \times 4$. Mode 0 is the peer, the CTA's place in its pair, and modes 1 to 3 are the MMA's coordinates. On Hopper an MMA belonged to one CTA. On Blackwell it can belong to a pair.

### 3.2 The 2-SM UMMA

Each CTA of the pair loads half of each operand and holds half of the accumulator. For $256 \times 256 \times 16$, each CTA loads $128 \times 16$ of A and $128 \times 16$ of B, and keeps a $128 \times 256$ accumulator in its own tensor memory. Neither CTA loads anything the other loads, and the pair does the work of a $256 \times 256$ MMA, with that size's arithmetic intensity. Two separate $128 \times 256$ MMAs would each hold all of B in their shared memory.

:::{admonition} My question
:class: my-q

**In the previous result, a `CM × CN` TMA-multicast cluster reduces the per-K-partition GMEM loading multiplicities to `A: NBN/CN` and `B: NBM/CM`. If pair-UMMA combines two physical CTAs into one larger logical MMA tile, how does this further reduce operand duplication?**

Inside a multicast cluster it doesn't reduce global memory loads any further. It halves the copies held in shared memory, of B, the operand shared along the pair's direction.

The pair extends the output tile along one dimension, and for the 2-SM UMMA that is always M. The two CTAs of a pair need different A rows but the same B columns. Two independent $128 \times 256$ CTAs stacked along M would each hold the whole B tile; one $256 \times 256$ pair-UMMA lets each hold half of it.

That saving is in shared memory. With `CM` counted in CTAs, the pair sits inside the cluster, and B multicast along M already shared one load among its CTAs, the pair's two included. So the global counts stay `A: NBN/CN` and `B: NBM/CM`, and example 4 still loads each B tile once per cluster column, as example 3 did. Only where nothing is multicast along M, as when the cluster is just the pair, does the pair halve B's global loads, from `NBM` to `NBM/2`.

Either way the pair adds another level to the same pattern: **pairing along M saves on B, and it never saves on A and B at once.**
:::

![The 2-SM UMMA: the even CTA holds rows 0 to 127 of A, half of B and the top half of the accumulator, the odd CTA the other halves](blackwell-2/pair-umma.svg)

The PTX is `tcgen05.mma` with `.cta_group::2`. M is 128 or 256, and the accumulator is always split along M, which is why the pair has to lie along M. The atom is built like the one-CTA one:

[`04_mma_tma_2sm_sm100.cu`, lines 450–464](https://github.com/NVIDIA/cutlass/blob/c01754ffdfe8dfb16b5e26b73ffea8028f687a55/examples/cute/tutorial/blackwell/04_mma_tma_2sm_sm100.cu#L450-L464).

```cpp
TiledMMA tiled_mma = make_tiled_mma(SM100_MMA_F16BF16_2x1SM_SS<TypeA, TypeB, TypeC,                 // Mma's A, B, and Accumulator types
                                                               256, 256,                            // Mma M and N dimensions
                                                               UMMA::Major::K, UMMA::Major::K>{});  // A and B layouts

// We can also print and inspect the tiled_mma
print(tiled_mma);
// TiledMMA
//   ThrLayoutVMNK:  (_2,_1,_1,_1):(_1,_0,_0,_0)
//   PermutationMNK: (_,_,_)
// MMA_Atom
//   ThrID:      _2:_1
//   Shape_MNK:  (_256,_256,_16)                      // MmaM, MmaN, MmaK (MmaK is constant for each instr.)
//   LayoutA_TV: (_2,(_128,_16)):(_128,(_1,_256))     // TV -> MmaCoordinate mapping for A matrix
//   LayoutB_TV: (_2,(_128,_16)):(_128,(_1,_256))     // TV -> MmaCoordinate mapping for B matrix
//   LayoutC_TV: (_2,(_128,_256)):(_128,(_1,_256))    // TV -> MmaCoordinate mapping for C matrix
```

The thread layout, `ThrID`, is `_2:_1`: two "threads", which are the two CTAs. Every layout has a mode 0 of size 2, the peer. Slicing works as before, but by peer coordinate:

[`04_mma_tma_2sm_sm100.cu`, lines 212–217](https://github.com/NVIDIA/cutlass/blob/c01754ffdfe8dfb16b5e26b73ffea8028f687a55/examples/cute/tutorial/blackwell/04_mma_tma_2sm_sm100.cu#L212-L217).

```cpp
auto mma_v = get<0>(mma_coord_vmnk);
ThrMMA cta_mma = tiled_mma.get_slice(mma_v);   // Use Peer CTA coordinate
Tensor tCgA = cta_mma.partition_A(gA);         // (MmaA, NumMma_M, NumMma_K, Tiles_K)
Tensor tCgB = cta_mma.partition_B(gB);         // (MmaB, NumMma_N, NumMma_K, Tiles_K)
Tensor tCgC = cta_mma.partition_C(gC);         // (MmaC, NumMma_M, NumMma_N)
Tensor tCgD = cta_mma.partition_C(gD);         // (MmaC, NumMma_M, NumMma_N)
```

Each CTA gets `tCgA` and `tCgB` of `((_128,_16),_1,_4,4)` and `tCgC` of `((_128,_256),_1,_1)`, its half. Only the even CTA issues the UMMA:

[`04_mma_tma_2sm_sm100.cu`, lines 279–280](https://github.com/NVIDIA/cutlass/blob/c01754ffdfe8dfb16b5e26b73ffea8028f687a55/examples/cute/tutorial/blackwell/04_mma_tma_2sm_sm100.cu#L279-L280).

```cpp
auto cta_in_cluster_coord_vmnk = cluster_layout_vmnk.get_flat_coord(int(cute::block_rank_in_cluster()));
auto elect_one_cta  = get<0>(cta_in_cluster_coord_vmnk) == Int<0>{};
```

### 3.3 The main loop

The loop does what example 3 does, with the pair taken into account. Four masks are built, and a fifth from two of them. The bytes cover the whole MMA. Both barriers are set up, the MMA barrier counting MMAs. After a `cluster_sync()`, each K tile goes:

[`04_mma_tma_2sm_sm100.cu`, lines 335–376](https://github.com/NVIDIA/cutlass/blob/c01754ffdfe8dfb16b5e26b73ffea8028f687a55/examples/cute/tutorial/blackwell/04_mma_tma_2sm_sm100.cu#L335-L376). Comments marked `>>` are added here.

```cpp
for (int k_tile = 0; k_tile < size<3>(tCgA); ++k_tile)
{
  // Step 2a: Load A and B tiles

  // TMA Load Operations:
  // - Execute asynchronous TMA loads with single thread
  // - Both peer and leader CTAs initiate TMA loads
  // - Set expected transaction bytes. For 2SM TMA instructions, the transaction bytes counts both CTAs.
  // - Although TMAs are initiated by both peer and leader CTAs, the barrier is only set and waited by the leader CTA.
  // - Initiate asynchronous transfers with a multicast mask that includes all CTAs that participate in multicast.
  if (elect_one_warp && elect_one_thr) { // TMA loads are executed by one thread
    // >> only the leader arms its barrier, with both CTAs' bytes
    if (elect_one_cta) { // Only the leader CTA waits for TMA transactions
      cute::set_barrier_transaction_bytes(shared_storage.tma_barrier, tma_transaction_bytes); // Set the expected transaction bytes for the TMA loads
    }
    // >> both CTAs issue their own half
    copy(tma_atom_A.with(shared_storage.tma_barrier,tma_mcast_mask_a), tAgA(_,k_tile), tAsA); // Load MmaTile_M x MmaTile_K A tile
    copy(tma_atom_B.with(shared_storage.tma_barrier,tma_mcast_mask_b), tBgB(_,k_tile), tBsB); // Load MmaTile_N x MmaTile_K B tile
  }

  // Step 2b: Execute the MMAs for this tile

  // >> only the leader waits and issues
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
      // >> the 2-SM commit, to every barrier in the mask
      cutlass::arch::umma_arrive_multicast_2x1SM(&shared_storage.mma_barrier, mma_mcast_mask_c); // All multicasting CTAs encoded in mask.
    }
  }
  // Wait MMAs to complete to avoid overwriting the A and B SMEM.
  // >> every CTA waits
  cute::wait_barrier(shared_storage.mma_barrier, mma_barrier_phase_bit);
  mma_barrier_phase_bit ^= 1;
```

**The masks.** The TMA masks are built as before. The MMA masks now include the peer mode:

[`04_mma_tma_2sm_sm100.cu`, lines 294–304](https://github.com/NVIDIA/cutlass/blob/c01754ffdfe8dfb16b5e26b73ffea8028f687a55/examples/cute/tutorial/blackwell/04_mma_tma_2sm_sm100.cu#L294-L304). Comments marked `>>` are added here.

```cpp
// Project the cluster_layout and cta_coord along the N-mode to determine the multicast mask for A
uint16_t tma_mcast_mask_a = create_tma_multicast_mask<2>(cluster_layout_vmnk, cta_in_cluster_coord_vmnk);
// Project the cluster_layout and cta_coord along the M-mode to determine the multicast mask for B
uint16_t tma_mcast_mask_b = create_tma_multicast_mask<1>(cluster_layout_vmnk, cta_in_cluster_coord_vmnk);
// Project the cluster_layout and cta_coord along the VM + VN-modes to determine the multicast mask for C
uint16_t mma_mcast_mask_c = create_tma_multicast_mask<0,1>(cluster_layout_vmnk, cta_in_cluster_coord_vmnk) |
                            create_tma_multicast_mask<0,2>(cluster_layout_vmnk, cta_in_cluster_coord_vmnk);

// Calculate total bytes that TMA will transfer each tile to track completion, accounting for TMA.2SM
// >> counted at the leader: both CTAs' halves
int tma_transaction_bytes = size<0>(cluster_layout_vmnk) * sizeof(make_tensor_like(tAsA))
                          + size<0>(cluster_layout_vmnk) * sizeof(make_tensor_like(tBsB));
```

For the CTA at rank 0, `tma_mcast_mask_a` is `0x1111`, `tma_mcast_mask_b` is `0x0005`, and `mma_mcast_mask_c` is `0x333F`. The TMA masks hold only CTAs of the same parity, because each CTA loads its own half and sends it to the CTAs that hold the same half. The MMA mask holds both parities, because an MMA reads both halves.

:::{admonition} My question
:class: my-q

**In pair-UMMA code, why does the TMA A multicast mask use `create_tma_multicast_mask<2>(...)`, while the A-side MMA-completion mask uses `create_tma_multicast_mask<0,2>(...)`? What do the extra mode `0` and the two different masks actually represent?**

The two masks answer different questions, and mode 0 is the peer, the CTA's place in its pair.

The TMA mask asks **which CTAs should receive this data**. For A, `<2>` varies N and selects the CTAs along N that need the same slice of A. The two CTAs of a pair hold different halves of the MMA tile and so need different slices, so the transfer of one slice doesn't vary mode 0.

The MMA mask asks **whose buffers depend on an MMA that uses this A tile**. `<0,2>` varies N, the CTAs sharing A, and mode 0, **both CTAs of each pair**. Mode 0 is needed because, although each CTA loaded its own half, **the 2-SM UMMA reads the whole pair's tile, both parities**. The MMA dependency is the TMA dependency together with the peer's.

For B the same holds: `<1>` gives the TMA destinations along M, and `<0,1>` adds both CTAs of each pair.

`mma_mcast_mask_c = mma_mcast_mask_a | mma_mcast_mask_b` joins the two, so when the pair-UMMA finishes, every barrier whose **A or B buffer** depended on it gets its arrival.

**The TMA masks say where this data goes. The MMA masks say whose buffers depend on the pair's MMA finishing.** Mode 0 appears only in the second, because the 2-SM UMMA ties the two CTAs together though their halves were loaded separately.
:::

:::{admonition} In other words
:class: my-word

From my review, a recipe for the MMA mask: a CTA's own two TMA masks, joined with its peer's two. For rank 0 that is `0x1111 | 0x0005` from rank 0 and `0x2222 | 0x000A` from rank 1, which gives `0x333F`, the mask the code builds.
:::

![Masks of rank 0 with 2-SM UMMA: TMA masks keep to CTAs of the same parity, the MMA mask covers both CTAs of every pair in its row and column](blackwell-2/pair-masks.svg)

:::{admonition} My question
:class: my-q

**In a 2SM UMMA where the MMA tile is split along M, why does TMA multicast operand A only to CTAs of the same parity, while the MMA dependency involves both even and odd CTAs?**

Because each CTA of the pair loads a different half of A, while the MMA reads both halves.

The split is along M: the MMA tile is twice as tall, and the even and odd CTAs take non-overlapping M halves. A is M × K, so the two CTAs need different rows of A. A load of one half only has to go to the CTAs that hold the same half, the CTAs of the same parity. The other parity gets the other half.

B is split between the pair too, though along N: each CTA loads half of B's N columns, 128 of 256. So B's multicast keeps to one parity as well, `0x0005` for rank 0. The split along N is of the operand B, not of the output; the accumulator is always split along M, so a pair split along N doesn't exist.

The MMA dependency is different. The 2-SM UMMA computes the whole tile made of both halves, so its dependency covers **both parities**.

**The TMA masks follow the halves each CTA loads; the MMA mask follows the whole 2-SM tile and so includes both parities.**
:::

**Synchronising the UMMA.** The leader issues, so the MMA barrier counts MMAs, not CTAs. Along M there are 2 pairs and along N 4, so each barrier expects $2 + 4 - 1 = 5$ arrivals, though 10 CTAs are involved:

[`04_mma_tma_2sm_sm100.cu`, lines 319–324](https://github.com/NVIDIA/cutlass/blob/c01754ffdfe8dfb16b5e26b73ffea8028f687a55/examples/cute/tutorial/blackwell/04_mma_tma_2sm_sm100.cu#L319-L324).

```cpp
if (elect_one_warp && elect_one_thr) {
  // The number of CTAs that participates in multicast operation with this CTA (for both A and B matrices)
  int num_mcast_participants = size<1>(cluster_layout_vmnk) + size<2>(cluster_layout_vmnk) - 1;
  cute::initialize_barrier(shared_storage.mma_barrier, /* num_ctas */ num_mcast_participants);
  cute::initialize_barrier(shared_storage.tma_barrier, /* num_threads */ 1);
}
```

The 10-bit mask lets the leader's commit arrive on its partner's barrier too, so every CTA learns when the MMA has finished. The commit is `umma_arrive_multicast_2x1SM`, not the 1-SM version, because the `cta_group::1` and `cta_group::2` commits track separate sets of operations.

:::{admonition} My question
:class: my-q

**In pair-UMMA, why can the MMA dependency mask involve the CTA-local shared memory of 10 CTAs, while the MMA barrier arrival count is only 5?**

The two numbers count different things: **CTAs whose buffers depend on the MMAs**, and **UMMA issuers**.

The mask covers every buffer the relevant UMMAs read: **10 CTAs**, both CTAs of five pairs. Each still has its own shared memory; a cluster doesn't merge them.

A 2-SM `tcgen05.mma` is issued differently. With `.cta_group::2`, **one thread of the pair issues the instruction for both CTAs**. The peer must be running, but it doesn't issue its own copy. In CUTLASS the issuer is the even CTA.

`umma_arrive_multicast_2x1SM` follows the same rule: **one arrival per pair-UMMA, from its even CTA**, not one from every CTA whose buffers are involved.

So 10 CTAs' buffers are involved, but they form only **5 pairs**, and `num_mcast_participants = 2 + 4 - 1 = 5`. **The mask says whose buffers depend on the MMAs finishing; the count says how many pair-UMMAs arrive. A pair has two CTAs but one issuer, so it arrives once.**
:::

**Synchronising the loads.** Each CTA loads only its half, but the leader's wait has to cover the whole MMA, both halves. So the odd CTA's loads must arrive on the even CTA's barrier, even though the odd CTA's mask doesn't include the leader. The TMA copy takes `.cta_group::2`, which lets it signal the barrier of either CTA of the pair. `cute::copy` clears bit 24 of the barrier's address with `Sm100MmaPeerBitMask`, `0xFEFFFFFF`, which turns any CTA's barrier address into its leader's: bit 24 is bit 0 of the CTA's rank, its place in the pair. This only works because every CTA has the same shared memory layout and the leader is always the even CTA.

:::{admonition} My question
:class: my-q

**In this pair-UMMA mainloop, what is the distinction between `elect_one_warp && elect_one_thr` and `elect_one_cta`, and why are the TMA `copy(...)` calls outside `elect_one_cta`?**

`elect_one_warp && elect_one_thr` picks one issuing thread **in each CTA**, and `elect_one_cta` picks the even CTA of each pair. The copies sit outside `elect_one_cta` because both CTAs load: each issues the transfers for its own part of the pair's operands.

Every CTA evaluates `elect_one_warp && elect_one_thr` for itself, so both the even and the odd CTA run the A and B `copy(...)` through their own elected thread. The masks keep the transfers apart: an even CTA multicasts to the even CTAs that need its half, and its odd peer to the matching odd CTAs.

`elect_one_cta` makes the even CTA the pair's leader for synchronisation. Only it calls `set_barrier_transaction_bytes(...)` and `wait_barrier(...)` on the TMA barrier. With `cta_group::2` the barrier a TMA signals may be in the issuing CTA or in its peer, and CUTLASS maps the peer's barrier address to the even CTA's, so the transfers of both CTAs count down the same leader barrier.

`cute::copy(...)` for SM100 does the mapping with `cast_smem_ptr_to_uint(mbar_ptr) & Sm100MmaPeerBitMask`, where `Sm100MmaPeerBitMask` is `0xFEFFFFFF`. That clears bit 24 of the cluster shared address, which in CUTLASS's address convention is bit 0 of the CTA's rank, the bit that tells even from odd. Clearing it turns the barrier address in either CTA into the **even CTA's**.

The mapping changes only where completion is counted, not where the data goes. The two CTAs still multicast their data to separate sets of CTAs of their own parity, but the counts from both land on the even CTA's `tma_barrier`, so one `wait_barrier(...)` there covers all the pair's loads.

How the operands are divided between the two CTAs is decided elsewhere. In this example `tma_atom_A` and `tma_atom_B` are built with `make_tma_atom_A_sm100(...)` and `make_tma_atom_B_sm100(...)` and `SM100_TMA_2SM_LOAD_MULTICAST{}`, which work out the partitioning and multicast direction from the 2-SM MMA. The atom gets a peer mode of size 2, `ThrID: _2:_1`, so the two CTAs run the same `copy(...)` from different places in the copy's mapping and issue complementary transfers, not the same one twice.

**`elect_one_warp && elect_one_thr` picks one TMA issuer per CTA; `elect_one_cta` picks the even CTA, which owns the pair's TMA synchronisation; the 2-SM TMA atom splits the transfer between the two CTAs; and `cta_group::2`, with CUTLASS's barrier-address mapping, sends both CTAs' completions to the even CTA's barrier.**
:::

:::{admonition} In other words
:class: my-word

The odd CTA needs no wait of its own on the loads, because it doesn't read them: the leader's UMMA does, and the leader waits for both CTAs' bytes. That is why the leader's byte count is `size<0>(cluster_layout_vmnk)`, 2, times its own tiles. The odd CTA waits only on the MMA barrier.
:::

The host side builds the atoms with `make_tma_atom_A_sm100` and `make_tma_atom_B_sm100`, which work out the multicast mode on their own, because the accumulator is always split along M:

[`04_mma_tma_2sm_sm100.cu`, lines 531–566](https://github.com/NVIDIA/cutlass/blob/c01754ffdfe8dfb16b5e26b73ffea8028f687a55/examples/cute/tutorial/blackwell/04_mma_tma_2sm_sm100.cu#L531-L566).

```cpp
Copy_Atom tma_atom_A = make_tma_atom_A_sm100(
    SM100_TMA_2SM_LOAD_MULTICAST{}, // TMA load operation -- Multicasting 2SM instruction.
    mA,                             // Source GMEM tensor
    sA_layout,                      // Destination SMEM layout
    mma_tiler,                      // MmaTiler_MNK. Unlike Sm90 interface where the tiler only included M and K modes.
    tiled_mma,                      // Sm100 also requires the TiledMma to perform CTA-level partitioning.
    cluster_layout_vmnk);           // ClusterLayout_VMNK. Unlike Sm90 interface where only the multicasting mode is passed.
                                    //   We have make_tma_atom_[A|B]_sm100 and which determines the multicast mode.
Tensor mA_tma = tma_atom_A.get_tma_tensor(shape(mA));   // (Gemm_M, Gemm_K)

print("tma_atom_A:\t"); print(tma_atom_A); print("\n");
// tma_atom_A:     Copy_Atom
//  ThrID:        _2:_1
//  ValLayoutSrc: (_2,_8192):(_8192,_1)
//  ValLayoutDst: (_2,_8192):(_8192,_1)
//  ValLayoutRef: (_2,_8192):(_8192,_1)
//  ValueType:    16b

// SM100 interface for creating TMA loads.
Copy_Atom tma_atom_B = make_tma_atom_B_sm100(
  SM100_TMA_2SM_LOAD_MULTICAST{}, // TMA load operation -- Multicasting 2SM instruction.
  mB,                             // Source GMEM tensor
  sB_layout,                      // Destination SMEM layout
  mma_tiler,                      // MmaTiler_MNK. Unlike Sm90 interface where the tiler only included M and K modes.
  tiled_mma,                      // Sm100 also requires the TiledMma to perform CTA-level partitioning.
  cluster_layout_vmnk);           // ClusterLayout_VMNK. Unlike Sm90 interface where only the multicasting mode is passed.
                                  //   We have make_tma_atom_[A|B]_sm100 and which determines the multicast mode.
Tensor mB_tma = tma_atom_B.get_tma_tensor(shape(mB));   // (Gemm_N, Gemm_K)

print("tma_atom_B:\t"); print(tma_atom_B); print("\n");
// tma_atom_B:     Copy_Atom
// ThrID:        _2:_1
// ValLayoutSrc: (_2,_8192):(_8192,_1)
// ValLayoutDst: (_2,_8192):(_8192,_1)
// ValLayoutRef: (_2,_8192):(_8192,_1)
// ValueType:    16b
```

The printed atom has `ThrID = _2:_1` and moves `(_2,_8192)`: two independent loads, one per CTA, of $128 \times 64$ values each, which is $128 \times 16$ for each of the 4 UMMAs in a K tile.

:::{admonition} My question
:class: my-q

**What additional mechanisms are implied by the pair-UMMA TMA code but are not visible directly in the mainloop `copy(...)` calls? In particular, how does `cute::copy(...)` know that the transfer is a 2SM operation, how are the A/B operands divided between the peer CTAs, and why must the CTAs use the same shared-storage layout?**

The copy atom makes it a 2-SM transfer, a setup step before the loop gives each CTA its half, and the address mapping needs the barrier at the same offset in both CTAs.

**How `copy` knows.** Not from `elect_one_cta` or the barrier address. The atom is built for `SM100_TMA_2SM_LOAD_MULTICAST`, so its traits pick a TMA instruction with `cta_group::2`. `copy(...)` takes no extra argument for it.

**How the operands are divided.** Before the loop, the 2-SM atom defines a copy mapping with two participants. Each CTA takes its participant's slice, and the mapping is applied to the source and destination tensors, through steps like `get_slice(...)`, `partition_S(...)` and `partition_D(...)`. That gives each CTA its own `tAgA`, `tAsA`, `tBgB` and `tBsB`. By the time `copy(..., tAgA(...), tAsA)` runs, the split is already made: the even and odd CTAs run the same statement on **complementary views**, and `copy(...)` splits nothing more.

**What `cta_group::2` changes.** With `cta_group::1`, the completion barrier belongs to the CTA holding the destination. With `cta_group::2`, it may be in that CTA or its peer, so a TMA issued by the odd CTA can count down the even CTA's barrier.

**Why the same shared-memory layout.** Each CTA keeps its own allocation; cluster addressing only lets them reach each other's. The address mapping changes the part of the address that selects the CTA and keeps the offset within it. So if `tma_barrier` is at offset `X` in the odd CTA, the mapped address is offset `X` in the even CTA, and both CTAs must keep their `tma_barrier` at that same offset for it to land on the right barrier.
:::

## 4. Summary

Example 3 multicasts each operand along a row or a column of the cluster and waits only for the CTAs that share data. Example 4 adds the 2-SM UMMA, where a pair of CTAs shares one MMA, and the masks, byte counts and barrier counts change to match. CuTe's layouts and helpers, `tiled_divide`, `tma_partition` and `create_tma_multicast_mask`, hide most of the index arithmetic. The next article turns to low-precision GEMM.

:::{admonition} Going further
:class: my-more

From my review, points the article leaves open:

- **Teardown.** Neither example ends with a `cluster_sync()`. What stops a CTA exiting while other CTAs' multicast loads or `umma_arrive_multicast` arrivals still target its barriers and shared memory? My reading is that each CTA's last waits already count every arrival and byte aimed at it, but neither the article nor the code says so.
- **Bit 24.** The claim that bit 24 of a shared memory address is the CTA's place in its pair comes from CUTLASS's `Sm100MmaPeerBitMask`. I haven't found a PTX or CUDA reference that states it.
- **The epilogue and tensor memory.** How the accumulator split along M is written out, and how tensor memory is allocated for a pair, aren't covered here.
:::

The example code above is from NVIDIA's [CUTLASS](https://github.com/NVIDIA/cutlass), copyright (c) 2024 - 2026 NVIDIA CORPORATION & AFFILIATES, used under its [BSD-3-Clause licence](https://github.com/VerySmallBrain/llm-systems/blob/main/LICENSE-cutlass).
