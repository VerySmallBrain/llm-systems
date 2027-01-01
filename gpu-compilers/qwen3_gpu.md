# Qwen3 on a GPU: one sum, many threads

:::{admonition} Overview
:class: overview

- On a GPU, every output number gets its own thread. An RMSNorm has only one output per token, $\frac{1}{\text{RMS}}$, so one thread would add up all 1,024 squares alone.
- tinygrad splits such a sum among 16 threads. Each adds its own part, writes it into memory that the block shares, waits for the others, and one thread adds the 16 parts.
- The compiler does this only when a kernel has few outputs. In Qwen3 with five tokens, that is every norm and every projection: 7 of the 23 different kernels.
:::

Source files: [codegen/opt/heuristic.py](https://github.com/tinygrad/tinygrad/blob/v0.15.0/tinygrad/codegen/opt/heuristic.py), [codegen/\_\_init\_\_.py](https://github.com/tinygrad/tinygrad/blob/v0.15.0/tinygrad/codegen/__init__.py).

{doc}`gpudims.py <gpudims>` turns loops into threads for the one product that the book follows, where every output has a thread and the sum over $k$ stays a loop inside it. That works because the product has 16 outputs and a sum of only 3. A layer of Qwen3 has the opposite shape in many places. This chapter runs the model from {doc}`the Qwen3 chapter <qwen3>` for an NVIDIA GPU and follows the one kernel where the difference is clearest, the $\frac{1}{\text{RMS}}$ of the first norm.

The kernels were generated with `DEV=NULL:CUDA:sm_89`, which renders for an RTX 4090 without one, and compiled to PTX by NVIDIA's own compiler, NVRTC. They were not run on a GPU. The kernel below was also run on a CPU by a small emulator that starts one real thread for each GPU thread.

## Share one sum between threads

:::{admonition} Question
:class: question

Five tokens with 1,024 features each need five numbers, $\frac{1}{\text{RMS}}$ of each token. Giving each output its own thread starts five threads. How does the GPU get more threads to work on a sum of 1,024?
:::

### 1.1 See why one thread per output is too few

For token $t$, the first norm needs

$$
r_t=\frac{1}{\sqrt{\frac1{1024}\sum_{j=0}^{1023}x_{t,j}^2+\epsilon}}.
$$

This section uses the width of Qwen3-0.6B, 1,024 features, for one norm rendered on its own. The input is $x$ of shape $(5,1024)$ in 32 bits, the five tokens of the prompt as they reach the first norm. The output is $r$ of shape $(5,1)$, one number per token, which the norm then multiplies into every feature of its token. The sum over $j$ is the step that removes the 1,024: $(5,1024)\longrightarrow(5,1)$.

There are 5 outputs and 5,120 squares. With one thread per output, each of five threads adds 1,024 squares one after another, while a GPU can run thousands of threads at once.

### 1.2 Split the sum into parts

Write the feature index as $j=64\ell+i$, with $\ell\in\{0,\ldots,15\}$ and $i\in\{0,\ldots,63\}$. The sum becomes two sums:

$$
\sum_{j=0}^{1023}x_{t,j}^2=\sum_{\ell=0}^{15}\underbrace{\sum_{i=0}^{63}x_{t,64\ell+i}^2}_{\text{part }\ell}.
$$

Thread $\ell$ of token $t$ computes part $\ell$: 64 squares. Sixteen threads work on each token, 80 in all.

### 1.3 Meet in shared memory

The 16 parts are in 16 different threads, and a thread can't read another thread's variables. A **block**, the group of threads that run together, has a small memory that all of its threads can read and write: **shared memory**. Each thread writes its part there, and one thread adds the 16 parts.

One more step is needed. Threads don't run in step, so the thread that adds could read a part before its owner has written it. A **barrier** makes every thread of the block wait until all of them have reached it. So the order is: write the part, wait at the barrier, then add.

### 1.4 Only when the outputs are few

Splitting a sum costs a barrier and a second sum. It helps only when there are too few outputs to keep the GPU busy. tinygrad's rule of thumb splits a sum when the kernel has at most 2,048 outputs. These are the outputs of the kernels of one Qwen3 layer, for 5 tokens and the chapter's small model, which has 64 hidden features where Qwen3-0.6B has 1,024:

| Kernel | Outputs, 5 tokens | At most 2,048? |
|---|---|---|
| $\frac{1}{\text{RMS}}$ of each token | 5 | yes |
| packed projection, 128 features | 640 | yes |
| gate and up projection, 192 features | 960 | yes |
| down projection, 64 features | 320 | yes |

A decode step has one token, and a render of one such step of the small model gave every projection as a split sum of 16 threads. In Qwen3-0.6B a projection has more outputs: the packed projection has 4,096, which is more than 2,048. At one token it is split all the same, by the matrix-times-vector rule of the next section, in 8 parts: rendered on its own, $(1,1024)$ times a $(4096,1024)$ weight gave `r_256_8_4_4_128`, with shared memory.

## Source code and implementation

### Share one sum between threads

:::{admonition} Question
:class: question

Five tokens with 1,024 features each need five numbers, $\frac{1}{\text{RMS}}$ of each token. Giving each output its own thread starts five threads. How does the GPU get more threads to work on a sum of 1,024?
:::

#### 1.2 and 1.4 Choose the split

The split is one of the changes that {doc}`postrange.py <postrange>` can make. An earlier rule in the same function handles a matrix times a vector, but only when the number of outputs divides by 16, and 5 doesn't. So for five tokens the next rule decides:

```python
# codegen/opt/heuristic.py — hand_coded_optimizations()
# are we grouping? (requires local shape support)
# The product of the output sizes: 5 for the norm.
if resolve(prod(k.full_shape[i] for i in k.upcastable_dims()) <= (240 if k.ren.target.device == "QCOM" else 2048), False):
  # The first sum that can be split: j, of size 1,024.
  for axis in k.axes_of(AxisType.WEAK, reduce=True)[:3]:
    try:
      # 16 threads. True puts the thread number in the top part, j = 64 l + i.
      k.apply_opt(Opt(OptOps.SPLIT, axis, (16, AxisType.LOCAL, True)))
      break
    except KernelOptError: pass

# no more opt if we are grouping
if k.group_for_reduces: return k
```

`SPLIT` with `LOCAL` is the same change that {doc}`gpudims.py <gpudims>` uses for outputs. Used on a sum, it is called **grouping**, and the third value says which part of $j$ the thread gets. With `True`, $j=64\ell+i$, where $\ell$ is the thread. Without it, $j=16i+\ell$.

#### 1.3 Meet in shared memory

After the split, the sum has a part over $i$, inside one thread, and a part over $\ell$, across threads. `fix_group_for_reduce()` separates them.

```python
# codegen/__init__.py — fix_group_for_reduce()
threads = (AxisType.WARP, AxisType.LOCAL)
# l is a LOCAL range, i stays a loop.
reduce_gfr, reduce_r = partition(x.src[1:], lambda u: u.op is Ops.RANGE and u.axis_type in threads)
if len(reduce_gfr) == 0: return None

# do only the non grouped reduces early
# The sum over i, one part for each thread.
ret = x.replace(src=(x.src[0],)+tuple(reduce_r))
reduce_weak = [x.replace(arg=(AxisType.WEAK, x.axis_id[0]+100, *x.axis_id[1:])) for x in reduce_gfr]
# Store the 16 parts in LOCAL memory, which is shared memory.
buf = ret.stage(*reduce_gfr, arg=StageOpts(None, AddrSpace.LOCAL)).index(*reduce_weak)

# do the final reduce (if/barrier are added in gpudims step)
# A new loop over the 16 parts.
return buf.reduce(*reduce_weak, arg=(x.arg[0], 0))
```

The barrier is added by a later pass, for every load from shared memory that depends on stores to it:

```python
# codegen/__init__.py — add_raw_barrier()
# loads from a LOCAL buffer that depend (via AFTER) on stores to LOCAL memory need a workgroup barrier
# ...
return after.src[0].after(UOp(Ops.BARRIER, src=after.src[1:]))
```

This is the kernel, for 5 tokens and 1,024 features. Its input `data1_5120` is $x$, the 5 × 1,024 floats one token after another, and its output `data0_5` receives the 5 values of $r$. `gidx0` is the token and `lidx0` is $\ell$.

```c
extern "C" __global__ void __launch_bounds__(16) r_5_16_64(float* data0_5, float* data1_5120) {
  float buf0[1];
  float buf1[1];
  __shared__ __align__(16) float buf2[16];
  int gidx0 = blockIdx.x; /* 5 */
  int lidx0 = threadIdx.x; /* 16 */
  *(buf1+0) = 0.0f;
  for (int Lidx0 = 0; Lidx0 < 64; Lidx0++) {
    float val0 = (*(data1_5120+((lidx0<<6)+Lidx0+(gidx0<<10))));
    *(buf1+0) = ((*(buf1+0))+(val0*val0));
  }
  *(buf2+lidx0) = (*(buf1+0));
  __syncthreads();
  *(buf0+0) = 0.0f;
  for (int Lidx102 = 0; Lidx102 < 16; Lidx102++) {
    float val1 = (*(buf2+Lidx102));
    *(buf0+0) = ((*(buf0+0))+val1);
  }
  if ((lidx0==0)) {
    *(data0_5+gidx0) = (1/sqrt((((*(buf0+0))*0.0009765625f)+9.999999974752427e-07f)));
  }
}
```

Every step of Section 1 is a line.

| Step | Line |
|---|---|
| one block per token | `gidx0 = blockIdx.x`, 5 blocks |
| 16 threads per token | `__launch_bounds__(16)`, `lidx0 = threadIdx.x` |
| part $\ell$: 64 squares at $j=64\ell+i$ | the first loop, and `(lidx0<<6)+Lidx0`, where `<<6` multiplies by 64 |
| the token's row | `gidx0<<10`, 1,024 features per token |
| write the part | `*(buf2+lidx0) = ...`, into `__shared__` memory |
| wait | `__syncthreads()` |
| add the 16 parts | the second loop, over `buf2` |
| only one thread writes | `if ((lidx0==0))` |
| $\frac1{1024}$, $\epsilon$ and the root | `*0.0009765625f`, `+9.999999974752427e-07f`, `1/sqrt(...)` |

Every thread of the block runs the second loop and computes the same sum, and only thread 0 writes it. That is 16 times the work of the last step, but the step is only 16 additions.

On a GPU, `sqrt` stays one instruction. On a CPU, {doc}`the same square root <transcendental>` would be `__builtin_sqrtf()`, and an exponential would become a polynomial.

#### Check by running

The kernel above was compiled with `g++` under the CPU emulator from the GPU kernel course, which starts 16 real threads for each block and makes `__syncthreads()` a real barrier. On 5 rows of 1,024 values, $x_i=\sin(0.37\,i)+0.01\,(i\bmod7)$ for $i$ from 0 to 5,119, the largest difference from $\frac{1}{\sqrt{\text{mean}+\epsilon}}$ computed in 64 bits was $6.9\times10^{-8}$ of the value. With the `__syncthreads()` line deleted, the same run was wrong by a factor of up to 3, because thread 0 added parts that other threads hadn't written yet. The barrier is not optional.

## The whole layer on a GPU

:::{admonition} Question
:class: question

Which of Qwen3's kernels become split sums?
:::

With five tokens and the chapter's small model (64 hidden features, 4 query heads and 2 key heads of 16 features), the model gives 23 different CUDA kernels. 7 of them use shared memory, and each of the 7 is a split sum of 16 threads.

| Kernel | What it computes | Threads share |
|---|---|---|
| `r_5_16_4` | $\frac{1}{\text{RMS}}$ of each token, 64 features | 16 parts of 4 squares |
| `r_5_4_16`, `r_5_2_16` | $\frac{1}{\text{RMS}}$ of each query head and each key head | 16 parts of 1 square |
| `r_5_128_16_4` | the packed projection | 16 parts of 4 products |
| `r_5_64_16_4` | the output projection | 16 parts of 4 products |
| `r_5_192_16_4` | the gate and up projection | 16 parts of 4 products |
| `r_5_64_16_6` | SiLU, gate × up and the down projection | 16 parts of 6 products |

The names give the sizes. `r_5_192_16_4` is a sum (`r`) with 5 tokens, 192 output features, 16 threads and 4 values per thread, $16\times4=64$ input features. The last kernel also contains `exp2()`, because {doc}`the Qwen3 chapter <qwen3>` shows that SiLU is computed inside the down projection.

The attention kernels have no split sum. A row of scores has only five keys, so each output keeps its loop.

## What this chapter leaves out

**Longer prompts.** With 64 tokens, the first norm has 64 outputs, which divides by 16, so the matrix-times-vector rule splits it instead, in 8 parts with the thread in the low part of $j$. The projections have 4,096 outputs or more, and get tensor cores. Rendering with `DEV=NULL` also lets those 32-bit products use the TF32 tensor cores, which round the inputs to 10 bits of fraction. On a real CUDA device, `postrange.py` skips TF32 unless `ALLOW_TF32=1`, because its check compares the device's name with `"CUDA"` and `"NV"`, and the name here is `NULL`. So the 64-token kernels on this computer are not the ones a real GPU would get.

Warps, the groups of 32 threads that NVIDIA GPUs run together, and the `WARP` range type that tinygrad has for them. Tensor cores, which {doc}`the opening page <motivation>` shows for a larger product in 16 bits. How fast any of these kernels is: they were compiled, and run only on a CPU.
