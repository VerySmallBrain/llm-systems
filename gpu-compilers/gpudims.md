# gpudims.py: from loops to threads

:::{admonition} Overview
:class: overview

- On a GPU, every output number can be calculated by its own thread, so the output loops disappear.
- Each thread gets a number from the hardware and works out which $i$ and $j$ it belongs to.
- The hardware has three axes with a maximum size. Ranges are joined or split until they fit.
:::

Source file: [codegen/gpudims.py](https://github.com/tinygrad/tinygrad/blob/v0.15.0/tinygrad/codegen/gpudims.py).

This chapter shows code for CUDA, generated on a computer without a GPU. The code was checked by reading it, and it was not run. The other chapters show code that did run.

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

For threads in a block, CUDA allows sizes up to $(1024,1024,64)$. Two things can go wrong.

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

## Complete source code

```{literalinclude} source/gpudims.py
:language: python
```
