# Why a compiler, beside hand-written kernels

:::{admonition} Overview
:class: overview

- The dense kernels of the {doc}`GPU kernel programming <../gpu-kernels/index>` course are matrix products, and nearly every layer of Qwen3 is one. nano-vLLM doesn't contain those kernels. It calls a library that does.
- tinygrad has no such library. Its compiler writes each matrix product from the same loops as every other operation, with a short list of changes it is allowed to make.
- That list is much shorter than what NVIDIA's kernels do. What tinygrad gains is that it sees the whole model at once, so it can join steps that a library keeps apart.
:::

This page follows the questions that started the compiler course. They came up while reading the NVIDIA kernels from the Colfax articles, and each answer raised the next question. Each answer was checked against tinygrad v0.15.0's source and against kernels that tinygrad generated for an NVIDIA GPU. NVIDIA's compiler accepted them, and a CPU emulator ran them. They were not run on a GPU.

## How do the dense kernels map to nano-vLLM?

:::{admonition} Question
:class: question

The GPU kernel course has NVIDIA's dense kernels, written in CuTe DSL and CUDA C++. How does that map to anything that is in nano-vLLM?
:::

A dense kernel is a matrix product, $C=AB$, a GEMM in the library's name. Seven of the operations in a Qwen3 layer are matrix products with a weight: the query, key and value projections, the output projection, and the gate, up and down projections of the MLP. nano-vLLM packs them into four calls.

Attention contains two more products, $QK^\top$ for the scores and $PV$ for the output, where $P$ is the softmax of the scores. FlashAttention calculates both inside its own kernel, so they never appear as a call in nano-vLLM. After the last layer, the LM head is one more product, with the embedding table as its weight.

The four calls do most of a layer's arithmetic, up to a certain length. For each token of Qwen3-0.6B they take

$$
\underbrace{4096\times1024}_{\text{qkv}}+\underbrace{1024\times2048}_{\text{o}}+\underbrace{6144\times1024}_{\text{gate, up}}+\underbrace{1024\times3072}_{\text{down}}=15{,}728{,}640
$$

multiplications. That number doesn't depend on the other tokens. The two products inside attention do: for every key that a query sees, 16 heads multiply 128 features twice, which is $2\times16\times128=4{,}096$ multiplications. At 3,840 keys, $3{,}840\times4{,}096=15{,}728{,}640$, attention has caught up with the four calls. The rest of the layer is norms, the rotation, softmax and SiLU, which are small next to either.

nano-vLLM writes none of the kernels for these products itself. Its linear layers end in one call:

```python
# nano-vLLM, layers/linear.py — ColumnParallelLinear.forward(), which qkv_proj and gate_up_proj inherit
return F.linear(x, self.weight, self.bias)
```

`o_proj` and `down_proj` are `RowParallelLinear`, whose `forward()` makes the same call and then adds the results of the GPUs with `all_reduce()` when the model is split across several. For $N$ tokens of Qwen3-0.6B on one GPU, the four calls take and return these shapes, with each weight stored as (outputs, inputs):

| Call | Input | Weight | Output |
|---|---|---|---|
| `qkv_proj` | $(N,1024)$ | $(4096,1024)$: 2,048 rows for the 16 query heads, 1,024 each for the 8 key and 8 value heads | $(N,4096)$ |
| `o_proj` | $(N,2048)$, the 16 heads joined | $(1024,2048)$ | $(N,1024)$ |
| `gate_up_proj` | $(N,1024)$ | $(6144,1024)$: gate and up, 3,072 rows each | $(N,6144)$ |
| `down_proj` | $(N,3072)$, SiLU of the gate times up | $(1024,3072)$ | $(N,1024)$ |

On an NVIDIA GPU, PyTorch hands `F.linear` to NVIDIA's matrix library, cuBLAS. To nano-vLLM that call is a black box, in the same way that {doc}`FlashAttention is <../nano-vllm/attention>`. The kernels in the GPU kernel course are what is inside such a box: {doc}`Lei Mao's CUDA GEMM <../gpu-kernels/cuda-gemm/lead-up>` and {doc}`Simon Boehm's kernels <../gpu-kernels/boehm>` build one by hand from a naive loop, and the {doc}`Colfax pages <../gpu-kernels/colfax/hopper-1>` follow NVIDIA's own for Hopper and Blackwell.

So the map is one line long. Each `F.linear` in nano-vLLM is one dense kernel.

## And the Qwen3 written in compiler operations?

:::{admonition} Question
:class: question

Or the Qwen3 that is written completely in compiler operations, which is the spine of the tinygrad course? Where are its dense kernels?
:::

There are none written anywhere. In {doc}`Qwen3: nano-vLLM's model through the compiler <qwen3>`, a projection is

```python
# qwen3_tinygrad.py — Linear.__call__()
def __call__(self, x): return x @ self.weight.T
```

and `@` is a multiplication and a sum, the same two operations as the {doc}`small product <start>` that the first chapters follow. tinygrad keeps no library of finished kernels. Every kernel that runs, the matrix products included, is written by the compiler when it is needed, from the loops that {doc}`rangeify.py <rangeify>` creates. This is the difference that the course is about.

## From the code you write to the machine code

:::{admonition} Question
:class: question

How do tinygrad, the CuTe DSL in the NVIDIA kernel pages, CUTLASS and Triton all flow into the final machine code? Where do the paths cross and overlap?
:::

This picture is for NVIDIA GPUs only. On an AMD or Apple GPU, tinygrad and Triton write other low-level code, and CuTe and CUTLASS don't run.

```{image} nvidia-paths.svg
:alt: Four lanes. tinygrad's Tensor code and UOps go to CUDA C that tinygrad writes itself, then to NVRTC. CuTe DSL in Python, the block-scaled GEMM, goes to MLIR, from the cute and cute_nvgpu dialects to NVVM, then to libNVVM. CUTLASS and CuTe in C++, the Hopper .cu examples, go to CUDA C++ and through nvcc. Triton in Python, Unsloth's kernels, goes to Triton's IR and LLVM IR, then to LLVM. All four lanes meet at PTX, NVIDIA's text assembly. ptxas, or the driver when it loads PTX, turns PTX into SASS, the machine code for one chip, which the GPU runs. cuBLAS, behind nano-vLLM's F.linear, joins at SASS, because it ships most of its kernels already compiled. tinygrad's lane is marked as written by a compiler, the other three as written by a person.
:width: 640px
```

Every lane ends in the same two languages.

- **PTX** is NVIDIA's assembly language in text, one version for all of its chips. Each lane's compiler writes PTX: NVRTC for tinygrad's CUDA C, libNVVM after CuTe DSL's MLIR passes, nvcc for C++, and LLVM for Triton. tinygrad also has a second renderer, `PTXRenderer`, which writes PTX directly without CUDA C.
- **SASS** is the machine code of one chip. `ptxas` turns PTX into SASS. CuTe DSL and Triton call `ptxas` and load the finished code.

tinygrad gets to SASS in one of two ways, because it can drive an NVIDIA GPU in two ways.

| | `DEV=CUDA` | `DEV=NV` |
|---|---|---|
| Who talks to the GPU | NVIDIA's CUDA driver library | tinygrad's own driver code, without that library |
| What NVRTC is asked for | PTX | a cubin, which is SASS |
| Who turns PTX into SASS | the driver, inside `cuModuleLoadData()`, while loading | NVRTC itself, before anything is loaded |

`NV` comes before `CUDA` in tinygrad's list of devices. So a program that names no device on a machine with an NVIDIA GPU normally takes the second way.

```python
# renderer/cstyle.py — CUDARenderer.__init__(), used for both devices
# dev is "CUDA" or "NV". Only CUDA asks for PTX.
self.compiler = (NVCCCompiler if use_nvcc else NVRTCCompiler)(arch, ptx=iface.startswith("MOCK") or dev == "CUDA")
```

**cuBLAS joins the picture late.** Its kernels are compiled by NVIDIA before it ships. The copy of `libcublasLt.so.13` that PyTorch 2.16 installs here, version 13.4.3.11, holds 5,585 compiled SASS images for chips from `sm_75` to `sm_121`, 1,199 of them different from each other, and 290 in PTX. So when nano-vLLM calls `F.linear`, nothing is compiled: a finished kernel for the chip is picked and launched.

**Where the lanes differ is at the top.** In the three blue lanes, a person decided every tile, every copy and every wait, and the compiler below translates those decisions. In the green lane, the person wrote `x @ w`, and tinygrad's compiler made the decisions. The rest of this page shows the difference on real code.

## The same kind of kernel, generated and written

:::{admonition} Question
:class: question

"tinygrad generates the kernel" is hard to picture. What does a person write in each case, and what comes out?
:::

**In tinygrad, a person writes the product, not the kernel.**

```python
# mm.py, run with DEV=NULL:CUDA:sm_89 DEBUG=4
from tinygrad import Tensor, dtypes
a = Tensor.empty(256, 256, dtype=dtypes.half); b = Tensor.empty(256, 256, dtype=dtypes.half)
(a @ b).realize()
```

`a @ b` adds a multiplication and a sum to the graph. Nothing runs yet. At `realize()`, the passes of this course turn the graph into loops, choose splits for them, and the renderer prints text. `DEBUG=4` shows that text. The inputs `a` and `b` are $(256,256)$ in 16 bits, made with `Tensor.empty()` because only the text is wanted, and the product is $(256,256)$ in 16 bits too. In the kernel, `data1_65536` is `a`, `data2_65536` is `b` and `data0_65536` receives the product, 65,536 values each. The sums inside are kept in 32 bits, `float buf0[64]`. This is the start of what tinygrad v0.15.0 printed, for an RTX 4090, on a computer without a GPU. Lines left out are marked.

```c
extern "C" __global__ void __launch_bounds__(128) r_4_2_4_32_2_2_2_4_4_16(half* data0_65536, half* data1_65536, half* data2_65536) {
  float buf0[64];
  int gidx0 = blockIdx.x; /* 2 */
  int gidx1 = blockIdx.y; /* 4 */
  int lidx0 = threadIdx.x; /* 32 */
  int lidx1 = threadIdx.y; /* 4 */
  // ... 64 lines that set the 64 sums of this thread to 0
  for (int Lidx0 = 0; Lidx0 < 16; Lidx0++) {
    int alu70 = (alu0+alu1+alu2+((alu4<<9)+(Lidx0<<12)));
    half val0 = (*(data2_65536+(alu70+16)));
    // ... 15 more reads like it, and 16 reads of the other matrix, two values at a time, all from global memory
    // ... then 16 tensor core calls, __WMMA_8_16_16_f16_f32(), each one mma.sync.aligned.m16n8k16
  }
  // ... the 64 sums are converted to half and written
}
```

The name is the shape of the loops. Nobody at tinygrad chose 128 threads, 16 steps or 64 sums for this product. Those came out of the rules of thumb in `postrange.py`, which picked a tensor core, two splits into registers and one into threads.

**In CuTe DSL, a person writes the kernel.** This is part of the main loop of NVIDIA's {doc}`block-scaled GEMM <../gpu-kernels/block-scaled/source>`, which the GPU kernel course follows. One group of threads loads tiles:

```python
# dense_blockscaled_gemm_persistent.py, CUTLASS 3476ddb — the TMA load loop
for k_tile in cutlass.range(0, k_tile_cnt, 1, unroll=1):
    # Conditionally wait for AB buffer empty
    ab_pipeline.producer_acquire(
        ab_producer_state, peek_ab_empty_status
    )

    # TMA load A/B/SFA/SFB
    cute.copy(
        tma_atom_a,
        tAgA_slice[(None, ab_producer_state.count)],
        tAsA[(None, ab_producer_state.index)],
        tma_bar_ptr=ab_pipeline.producer_get_barrier(ab_producer_state),
        mcast_mask=a_full_mcast_mask,
    )
    # ... the same for B and the two tables of scales
```

and another group multiplies them as they arrive:

```python
# dense_blockscaled_gemm_persistent.py, CUTLASS 3476ddb — the MMA main loop, shortened
for k_tile in range(k_tile_cnt):
    if is_leader_cta:
        # Conditionally wait for AB buffer full
        ab_pipeline.consumer_wait(
            ab_consumer_state, peek_ab_full_status
        )
        # ... copy the scales from shared memory to tensor memory
        for kblock_idx in cutlass.range(num_kblocks, unroll_full=True):
            # ...
            cute.gemm(
                tiled_mma,
                tCtAcc,
                tCrA[kblock_coord],
                tCrB[kblock_coord],
                tCtAcc,
            )
        # Async arrive AB buffer empty
        ab_pipeline.consumer_release(ab_consumer_state)
```

{doc}`The pipelines page <../gpu-kernels/block-scaled/pipelines>` follows these two loops in full.

| | tinygrad | CuTe DSL |
|---|---|---|
| What a person writes | `a @ b` | the kernel: which threads load, which multiply, the tiles, the stages of the buffer and every wait |
| Who chooses the tiles | rules of thumb, or `BEAM` search, from four kinds of change | the author, with CuTe's layouts to describe them |
| Where $A$ and $B$ wait | in registers, read straight from global memory | in shared memory, in several stages, loaded by TMA |
| Tensor cores | `mma.sync`, one warp, $16\times8\times16$ | `tcgen05.mma` on Blackwell, with the accumulator in tensor memory |
| Pipelining | none: each step reads, then multiplies | the two loops above: loading and multiplying overlap, with a barrier for each stage |
| Lines for one product | 1 | the file has 3,152 |

## How can tinygrad generate something that complex?

:::{admonition} Question
:class: question

The dense kernels have so much organisation in them. How can tinygrad generate something that complex?
:::

It generates something much simpler. For each kernel, {doc}`postrange.py <postrange>` starts from the plain loops and applies changes from a fixed list. In v0.15.0 there are four kinds:

```python
# codegen/opt/__init__.py — OptOps
TC = auto(); SPLIT = auto(); PADTO = auto(); SWAP = auto() # noqa: E702
```

| Change | What it does | Its counterpart in the hand-written kernels |
|---|---|---|
| `SPLIT` to `UPCAST` | one thread computes several outputs, unrolled | the thread tile, a register tile |
| `SPLIT` to `LOCAL` | several threads share one block | the block tile |
| `SPLIT` to `LOCAL`, grouped | several threads share one sum, through shared memory | a split sum, rarely used in a GEMM |
| `TC` | the innermost $16\times8\times16$ product becomes one tensor core instruction | the `mma` instruction |
| `PADTO`, `SWAP` | pad a loop to a round size, exchange two loops | |

Rules of thumb choose from this list by default. With `BEAM=n`, tinygrad instead tries many combinations, compiles each one, times it on the device and keeps the fastest. {doc}`postrange.py <postrange>` explains both.

This is what came out for a $256\times256$ product in 16-bit floats, rendered for an RTX 4090 (`sm_89`) by the default rules.

```c
// tinygrad v0.15.0, DEV=NULL:CUDA:sm_89 — the start of the generated function
__device__ float4 __WMMA_8_16_16_f16_f32(half8 a, half4 b, float4 c){
  // ...
  asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32"
```

Its changes were a tensor core, two splits into registers and one into threads. The loop over the shared dimension has 16 steps. Each step reads its pieces of $A$ and $B$ straight from the GPU's main memory into registers and issues 16 tensor core instructions. There is no shared memory and no `__syncthreads()` in the whole function.

**Does it calculate the right product?** The amount of work can be checked by counting. There are 2 × 4 blocks of 128 threads, which is 32 warps of 32 threads. Each warp issues 16 instructions in each of 16 steps, so the kernel issues $32\times16\times16=8{,}192$ of them. One instruction multiplies a $16\times16$ piece by a $16\times8$ piece, which is $16\times8\times16=2{,}048$ multiplications. Together that is $8{,}192\times2{,}048=16{,}777{,}216=256^3$, exactly the number that the product needs.

The result was checked with {doc}`the CPU emulator of the GPU chapter <qwen3_gpu>`, which starts one real thread for each GPU thread and lets the 32 threads of a warp exchange their pieces at every `mma.sync`. On two random $256\times256$ matrices in 16 bits, it issued the same 8,192 instructions, and the largest error was 0.029, for results as large as 73.8. 16-bit floats near 73.8 are 0.0625 apart, so an error of up to 0.031 is only the rounding of the result.

That is the level of {doc}`the register-tiled kernels <../gpu-kernels/cuda-gemm/lead-up>` in the CUDA GEMM pages, with a tensor core added, and without their shared memory.

## Can it ever top NVIDIA's hand-tuned kernels?

:::{admonition} Question
:class: question

I don't see how that can ever top NVIDIA's hand-tuned kernels. Even with the wrappers on, they are so complex. There are so many pipelines going on.
:::

On one large matrix product on a new NVIDIA GPU, the source says it can't yet, because it lacks the instructions those kernels are built from.

| In the Colfax pages | In tinygrad v0.15.0 |
|---|---|
| {doc}`WGMMA <../gpu-kernels/colfax/hopper-1>`, the Hopper tensor core instruction for a whole warp group | not used. CUDA's list of tensor cores stops at `mma.sync`, and `get_cuda()` gives a Hopper or a Blackwell GPU the same list as an RTX 4090. |
| {doc}`UMMA and tensor memory <../gpu-kernels/colfax/blackwell-1>` on Blackwell | not used, for the same reason |
| {doc}`TMA <../gpu-kernels/colfax/tma>`, copies done by a separate unit | not used. No renderer writes a TMA copy. |
| {doc}`Pipelining <../gpu-kernels/colfax/hopper-2>`: load the next tile while the tensor cores work on this one | not done. No pass starts a copy ahead of time, and no renderer writes an asynchronous copy or a memory barrier. |
| Shared memory as a staging area for $A$ and $B$ | not done. In the code generator, shared memory is made in one place, `fix_group_for_reduce()`, for a sum split across threads. |

```python
# renderer/tc.py — get_cuda(), the tensor cores for an NVIDIA architecture
def get_cuda(arch): return cuda_sm89 if (ver:=int(arch[3:])) >= 89 else cuda_sm80 if ver >= 80 else cuda_sm75 if ver >= 75 else []
```

`sm_90`, Hopper, and `sm_100`, Blackwell, are both at least 89, so both get `cuda_sm89`: the Ampere instruction `mma.sync` and its FP8 form. So the pipelines you read in the Colfax pages are exactly the part that tinygrad's list of changes doesn't contain.

**The answer to "can it ever" is different.** A pipeline in a hand-written kernel belongs to that kernel. If the compiler learned to stage tiles and start copies early, as one more change on the list, every kernel it writes could use it, and `BEAM` search would try it. That is tinygrad's bet, and in this version it is a bet and not a result.

## Then what does a compiler win?

:::{admonition} Question
:class: question

If it can't beat cuBLAS on a matrix product, why write the kernels at all?
:::

A library sees one call at a time. A compiler sees the whole model, so it can decide where one kernel ends and the next begins. {doc}`The Qwen3 chapter <qwen3>` counts 18 kernels for one layer, and several of them join steps that nano-vLLM runs as separate calls:

- **Kernel 17** computes the second norm *inside* the gate and up projection, so the normalised hidden states are never written to memory.
- **Kernel 15** adds the residual in the same kernel as the output projection.
- **Kernel 18** joins SiLU, the product with `up` and the down projection. Here the compiler joined too much, and the same chapter shows why that made the layer almost three times slower.

So the honest comparison has two sides. For one large matrix product, NVIDIA's hand-written kernels use instructions that this compiler doesn't emit. For everything around the matrix products, the compiler writes kernels that no library has, because they belong to this model only.

The rest of the course follows the compiler from the first node of the graph to those kernels. {doc}`From a tensor product to C <start>` begins.
