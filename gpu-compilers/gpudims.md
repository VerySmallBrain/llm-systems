# gpudims.py: from loops to threads

:::{admonition} Overview
:class: overview

- On a GPU, every output number can be calculated by its own thread, so the output loops disappear.
- Each thread gets a number from the hardware and works out which $i$ and $j$ it belongs to.
- The hardware has three axes with a maximum size. Ranges are joined or split until they fit.
- The chapter ends with full traces: all 16 threads of the matrix multiplication, and two edge cases.
:::

Source file: [codegen/gpudims.py](https://github.com/tinygrad/tinygrad/blob/v0.15.0/tinygrad/codegen/gpudims.py).

This chapter shows code for CUDA, generated on a computer without a GPU. It was compiled by NVIDIA's compiler and run with {doc}`the CPU emulator of the GPU chapter <qwen3_gpu>`, which starts one real thread for each GPU thread. It was not run on a GPU.

## The idea in equations

A CPU visits the outputs one after another: $i$ and $j$ are loop variables. On a GPU, each output belongs to a thread, and the thread has to find $i$ and $j$ from the numbers that the hardware gives it.

**One thread for each output.** Split $j$ by the size of a block, 4. The block number holds the outer parts and the thread number the inner one:

$$
\begin{aligned}
i&=\text{block}_y,\qquad j=4\,\text{block}_x+\text{thread}_x\\[2pt]
Y_{ij}&=\sum_{k=0}^{2}X[3i+k]\,W[8k+j]
\end{aligned}
$$

The sum is the same as before. Only the source of $i$ and $j$ has changed: two hardware numbers and a multiplication in place of two loops. The sum over $k$ stays a loop inside the thread.

**When the ranges don't fit the hardware.** The hardware numbers $a,b,c$, with sizes $A,B,C$, are first joined into one number, and that number is split into the ranges that the program wants, of sizes $d_0,\ldots,d_n$:

$$
\text{flat}=(a\,B+b)\,C+c,\qquad r_m=\Bigl\lfloor\frac{\text{flat}}{d_{m+1}\cdots d_n}\Bigr\rfloor\bmod d_m
$$

This is correct whenever $ABC=d_0d_1\cdots d_n$, because then both sides count the same threads. It is the equation that {doc}`a reshape uses on memory positions <indexing>`.

## Where the output loops go

:::{admonition} Question
:class: question

A CPU goes through the 16 outputs in two loops. A GPU can start 16 threads. How does each thread know which output is its own?
:::

A GPU starts many copies of the same function. All copies run the same code with the same arguments, so they need something that differs. The hardware supplies it: the number of the thread.

Threads are started in **blocks**. Threads of one block run close together and can share fast memory. So each thread has two numbers, `blockIdx` and `threadIdx`, and each of these can have up to three axes, `x`, `y` and `z`.

{doc}`postrange.py <postrange>` prepares for this. On a device with threads, output ranges get the type `GLOBAL`, which means "one block for each value". A range can also be split, and the new part gets the type `LOCAL`: "one thread for each value, in the same block". Here $j$ is split by 4, so $j=4m+l$.

| Range | Size | Type | Becomes |
|---|---|---|---|
| $i$ | 2 | `GLOBAL` | `blockIdx.y` |
| $m$ | 2 | `GLOBAL` | `blockIdx.x` |
| $l$ | 4 | `LOCAL` | `threadIdx.x` |
| $k$ | 3 | `WEAK` | still a loop |

That gives $2\times2=4$ blocks of 4 threads: 16 threads, one for each output.

This is the kernel, without the lines in front that are the same for every CUDA program:

```c
extern "C" __global__ void __launch_bounds__(4) r_2_2_4_3(float* data0_16, float* data1_6, float* data2_24) {
  float buf0[1];
  int gidx0 = blockIdx.x; /* 2 */
  int gidx1 = blockIdx.y; /* 2 */
  int lidx0 = threadIdx.x; /* 4 */
  int alu0 = ((gidx0<<2)+lidx0);
  *(buf0+0) = 0.0f;
  for (int Lidx0 = 0; Lidx0 < 3; Lidx0++) {
    float val0 = (*(data1_6+((gidx1*3)+Lidx0)));
    float val1 = (*(data2_24+(alu0+(Lidx0<<3))));
    *(buf0+0) = ((*(buf0+0))+(val0*val1));
  }
  *(data0_16+(alu0+(gidx1<<3))) = (*(buf0+0));
}
```

Two `for` lines of the CPU version have become three lines that read a number. Everything inside them is the same as before.

The thread that calculates $Y_{1,5}$ has `gidx1` = 1, `gidx0` = 1 and `lidx0` = 1. Its column is $4\times1+1=5$. It reads positions 3, 4 and 5 of $X$ and 5, 13 and 21 of $W$, and writes to position $5+8=13$.

**Why does $k$ stay a loop?** The three products of one output go into one total. Three threads would each need their own total, and then someone would have to add those up. For large sums this is worth it, and tinygrad does it with memory that the block shares. For three products it is not.

**Why do the threads not wait for each other?** Each thread has its own `buf0`, reads arrays that nobody writes, and writes to a position that no other thread uses. No order between threads can change the result.

## Fit the ranges to the hardware

:::{admonition} Question
:class: question

A kernel can have five output ranges, or one with a million steps. The hardware has three axes of limited size. How do they fit?
:::

For threads in a block, CUDA allows sizes up to $(1024,1024,64)$, and at most 1,024 threads in all. For blocks it allows $(2{,}147{,}483{,}647,\ 65{,}535,\ 65{,}535)$. `CUDARenderer` holds the three sizes as `local_max` and `global_max`. The total of 1,024 isn't checked in this file. {doc}`The rules of thumb <postrange>` keep a block at 128 threads or fewer when they choose its size.

Two things can go wrong.

**Too many ranges.** Four ranges of 2, 2, 3 and 5 don't fit into three axes. Join two neighbours: $2\times2=4$, which leaves $(4,3,5)$.

**A range that is too long.** 4,096 steps don't fit into an axis of 1,024. Move factors to the next axis: $(4096,1)\rightarrow(2048,2)\rightarrow(1024,4)$.

In both cases, the hardware numbers are no longer the original ranges, and each thread has to calculate them back. This is the method from {doc}`indexing.py <indexing>` again: join the numbers into one position, then split it with division and remainder.

```python
# codegen/gpudims.py — get_grouped_dims(), for the four local ranges 2, 2, 3 and 5
# dims = (2, 2, 3, 5), max_sizes = (1024, 1024, 64)
else:
  # try to group first: (a, b, c, d) -> (ab, c, d)
  # limited = (4, 3, 5)
  limited = grouped if (grouped := _group_dims(dims, max_sizes)) else dims
  # check if grouping failed
  if len(limited) > len(max_sizes): raise RuntimeError(f"cannot limit dim {dims=}, {max_sizes=}")
  # try to split up dims: (a,) -> (b, c)
  if limited == dims: limited = _split_dims(dims, max_sizes)
# Keep hardware axes as ranges through index lowering. The axis id is the hardware dimension.
axis_type = AxisType.GLOBAL if prefix == "gidx" else AxisType.LOCAL
# Three hardware numbers: a below 4, b below 3 and c below 5.
raw_idxs = [UOp.range(s, i, axis_type) for i,s in enumerate(limited)]
# Join: a * 15 + b * 5 + c.
flat = sum(idx * math.prod(limited[i+1:]) for i,idx in enumerate(raw_idxs))
# Split into the four original ranges:
# flat // 30, (flat // 15) % 2, (flat // 5) % 3 and flat % 5.
# These simplify to a // 2, a % 2, b and c.
return [ssimplify(flat // math.prod(dims[i+1:])) if i == 0 else ssimplify((flat // math.prod(dims[i+1:])) % dims[i]) for i in range(len(dims))]
```

In our product everything fits, so joining and splitting cancel out, and {doc}`simplification <symbolic>` leaves $i$ as `gidx1`, $m$ as `gidx0` and $l$ as `lidx0`.

## Replace the ranges

`group_gpudims()` finds the `GLOBAL` and `LOCAL` ranges, calls the function above for each group, and puts the results where the ranges were.

```python
# codegen/gpudims.py — group_gpudims()
local_idxs = get_grouped_dims("lidx", local_shape, local_max)
# ...
idxs = get_grouped_dims("gidx", global_shape, global_max, reverse=True) + local_idxs
```

`reverse=True` gives the last range the first hardware axis. That is why $m$ got `blockIdx.x` and $i$ got `blockIdx.y`.

At this point the ranges are still ranges, so all later passes can treat their numbers like any other index. Only near the end does `pm_range_to_special` turn them into `special` nodes, which have no loop and no `end`. The {doc}`renderer <cstyle>` prints each one as a line that reads `blockIdx` or `threadIdx`.

```python
# codegen/gpudims.py — pm_range_to_special
(UPat(Ops.RANGE, name="r"), lambda r: r.replace(op=Ops.SPECIAL, arg=f"{'g' if r.axis_type is AxisType.GLOBAL else 'l'}idx{r.axis_id[-1]}")
 if r.axis_type in (AxisType.GLOBAL, AxisType.LOCAL) else None),
```

The program also tells the GPU how many threads to start. For this kernel that is 2 by 2 blocks of 4 threads.

## Full trace: all 16 threads

This is every thread of the kernel above. The numbers were printed by the running kernel, with one line added at its end. `gidx1`, `gidx0` and `lidx0` come from the hardware, `alu0` is $4\times$`gidx0`$+$`lidx0`, and the last column is what the thread writes.

| `gidx1` $=i$ | `gidx0` $=m$ | `lidx0` $=l$ | `alu0` $=j$ | reads $X$ at | reads $W$ at | writes |
|---|---|---|---|---|---|---|
| 0 | 0 | 0 | 0 | 0, 1, 2 | 0, 8, 16 | $Y[0]=7$ |
| 0 | 0 | 1 | 1 | 0, 1, 2 | 1, 9, 17 | $Y[1]=5$ |
| 0 | 0 | 2 | 2 | 0, 1, 2 | 2, 10, 18 | $Y[2]=0$ |
| 0 | 0 | 3 | 3 | 0, 1, 2 | 3, 11, 19 | $Y[3]=6$ |
| 0 | 1 | 0 | 4 | 0, 1, 2 | 4, 12, 20 | $Y[4]=-1$ |
| 0 | 1 | 1 | 5 | 0, 1, 2 | 5, 13, 21 | $Y[5]=2$ |
| 0 | 1 | 2 | 6 | 0, 1, 2 | 6, 14, 22 | $Y[6]=13$ |
| 0 | 1 | 3 | 7 | 0, 1, 2 | 7, 15, 23 | $Y[7]=-2$ |
| 1 | 0 | 0 | 0 | 3, 4, 5 | 0, 8, 16 | $Y[8]=16$ |
| 1 | 0 | 1 | 1 | 3, 4, 5 | 1, 9, 17 | $Y[9]=11$ |
| 1 | 0 | 2 | 2 | 3, 4, 5 | 2, 10, 18 | $Y[10]=3$ |
| 1 | 0 | 3 | 3 | 3, 4, 5 | 3, 11, 19 | $Y[11]=12$ |
| 1 | 1 | 0 | 4 | 3, 4, 5 | 4, 12, 20 | $Y[12]=-1$ |
| **1** | **1** | **1** | **5** | **3, 4, 5** | **5, 13, 21** | $\mathbf{Y[13]=8}$ |
| 1 | 1 | 2 | 6 | 3, 4, 5 | 6, 14, 22 | $Y[14]=31$ |
| 1 | 1 | 3 | 7 | 3, 4, 5 | 7, 15, 23 | $Y[15]=-2$ |

Each position from 0 to 15 is written once, so no two threads meet. The bold line is $Y_{1,5}$. Inside that thread, `buf0` goes 0, 12, 2, 8, exactly as on a CPU.

The four threads of one block share the same $m$, so they write four neighbours. The reads of $X$ are the same for all 8 threads of a token: 8 threads read `X[3]`. On a CPU, {doc}`splitting the loop <postrange>` lets one read serve four outputs. Here each thread reads for itself.

## Edge case 1: more ranges than axes

Only the numbers of a thread change, so the trace follows one thread. Four local ranges of 2, 2, 3 and 5 have become three hardware axes of 4, 3 and 5. Take the thread with $a=3$, $b=1$ and $c=4$.

| | Formula | Value | Simplified by tinygrad to |
|---|---|---|---|
| flat | $(3a+b)\times5+c=15a+5b+c$ | $45+5+4=54$ | |
| $r_0$, size 2 | $54\ //\ 30$ | 1 | $a\ //\ 2$ |
| $r_1$, size 2 | $(54\ //\ 15)\bmod2=3\bmod2$ | 1 | $a\bmod2$ |
| $r_2$, size 3 | $(54\ //\ 5)\bmod3=10\bmod3$ | 1 | $b$ |
| $r_3$, size 5 | $54\bmod5$ | 4 | $c$ |

Joining them again gives back the same thread: $1\times30+1\times15+1\times5+4=54$. Going through all 60 threads gives all 60 combinations of the four ranges, each once.

**What if they can't be joined?** Ranges of 30, 30, 30 and 30 have no pair whose product fits into 1,024 for the first axis and leaves three: $30\times30=900$ fits, so this case works too, as $(900,30,30)$. Ranges of 40, 40, 40 and 40 don't: $40\times40=1{,}600$ is too long for every axis. Then `get_grouped_dims()` raises `cannot limit dim`, and the kernel can't be built with those splits.

## Edge case 2: a range that is longer than an axis

One local range of 4,096 becomes two hardware axes of 1,024 and 4, and the range is calculated back as $4a+b$. The thread with $a=1{,}023$ and $b=3$ gets $4\times1{,}023+3=4{,}095$, the last step. Here tinygrad needs one multiplication and one addition in every thread that a longer axis wouldn't need.

A block of 4,096 threads is more than CUDA's limit of 1,024, so for CUDA this case only matters for blocks, whose second and third axes stop at 65,535.

**When threads do have to wait for each other.** Both traces above have one thread for each output. When a kernel has few outputs and a long sum, several threads share one sum. {doc}`Qwen3 on a GPU <qwen3_gpu>` follows that case, with shared memory and a barrier.

## Complete source code

```{literalinclude} source/gpudims.py
:language: python
```
