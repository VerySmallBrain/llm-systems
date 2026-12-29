# rangeify.py: from a graph to kernels

:::{admonition} Overview
:class: overview

- Loops come from the shape of a result: one range for every axis that is written, and one for every axis that is summed.
- Each index is pushed down through the graph, one operation at a time, until it reaches memory.
- An intermediate result gets its own memory only when calculating it again would be expensive. Every write to memory becomes one kernel.
:::

Source file: [codegen/rangeify.py](https://github.com/tinygrad/tinygrad/blob/v0.15.0/tinygrad/codegen/rangeify.py).

A **kernel** is one compiled function that reads some memory, runs its loops and writes one result. This file decides how many kernels a program needs and what each of them does. `get_kernel_graph()` calls its steps in order.

```python
# codegen/rangeify.py — get_kernel_graph()
tsink = graph_rewrite(tsink, pm_insert_stages, ctx=count_uses(tsink), bottom_up=True, name="insert stages")
tsink = graph_rewrite(tsink, pm_add_ranges+pm_convert_index_to_where, walk=True, name="add ranges")
tsink = graph_rewrite(tsink, pm_push_ranges, bottom_up=True, name="push ranges")
tsink = graph_rewrite(tsink, pm_simplify_graph+pm_views+symbolic+pm_reduce_simplify, name="simplify graph")
# ...
tsink = graph_rewrite(tsink, pm_count_buffers, ctx={}, walk=True, name="count buffers")
tsink = graph_rewrite(tsink, pm_stage_to_store+pm_views+pm_push_ranges, ctx=next(UOp.unique_num), bottom_up=True, name="stage to store")
tsink = graph_rewrite(tsink, pm_split_kernels, bottom_up=True, name="split kernels")
```

In $Y=XW$ there is nothing to store on the way, so the steps about stages change nothing. We follow the product through the others first, and then use a second example that needs two kernels.

## Where the loops come from

:::{admonition} Question
:class: question

The graph for $Y=XW$ has shapes and no loops. How does the compiler know that it needs loops of 2, 8 and 3?
:::

A loop is needed in two places.

- **Writing a result.** $Y$ has shape $(2,8)$, and all 16 numbers must be written: one loop of 2 and one of 8.
- **Adding along an axis.** The sum runs over the 3 input features, so it needs a loop of 3.

Nothing else needs one. The multiplication has shape $(2,8,3)$, but its loops are the ones already created.

```python
# codegen/rangeify.py — the first two rules of pm_add_ranges
pm_add_ranges = PatternMatcher([
  # The store into Y: r = (range 2, range 8).
  # Write one number, Y[i, j], and end both loops after it.
  (UPat.var("dst").store(UPat.var("src")), lambda dst, src: dst.index(*(r:=new_ranges(dst.shape))).store(src.index(*r)).end(*r)),
  # The reduce: x has shape (3, 2, 8) and arg is (ADD, 1), so rr = (range 3,).
  # Its input is read at k, and the reduce now names the range it adds over.
  (UPat.var("x").reduce(name="r", allow_any_len=True), lambda r, x:
   x.index(*(rr:=new_ranges(x.shape[:r.arg[1]]))).reduce(*rr, *r.src[1:], arg=(r.arg[0], 0)) if r.arg[1] else None),
  # ...
```

**Why was the summed axis moved to the front?** The rule takes the first `r.arg[1]` axes of the input. The `permute [2 0 1]` in the graph exists only so that a reduce never has to say which axis it means.

The graph now contains ranges and indices. They sit at the top, as far from memory as possible.

```text
%4  = index %1 %2 %3        # Y[i, j]
%11 = permute %10 [2 0 1]
%12 = range 3
%13 = index %11 %12         # the permuted product at k
%14 = reduce %13 %12 op=add
%15 = index %14 %2 %3       # the sum at i, j
%16 = store %4 %15
%17 = end %16 %2 %3         # the loops over i and j finish here
```

`end` closes a loop. A range has no "body" written down anywhere. Everything that uses the range, up to the `end` or the reduce that finishes it, is inside the loop.

## How an index reaches memory

:::{admonition} Question
:class: question

"The sum at $(i,j)$" can't be read from memory, because no sum is stored. How does this turn into positions in $X$ and $W$?
:::

Ask for one number of a result, and the operation says which numbers of its inputs it needs. Each kind of operation answers in its own way, and each answer is one rule.

| Indexing this at the given indices | needs |
|---|---|
| a sum | its input, at the same indices |
| an elementwise operation, such as `mul` | every input at the same indices, but 0 where an input has length 1 |
| a reshape, permute, pad, ... | its input, at {doc}`converted indices <indexing>` |
| an index | the two lists of indices joined into one |
| memory | nothing more: this is a read |

For the example, the rules fire in this order.

| Step | Graph |
|---|---|
| start | $\text{sum}\bigl(\text{permute}(\text{mul})[k]\bigr)[i,j]$ |
| sum | $\text{sum}\bigl(\text{permute}(\text{mul})[k][i,j]\bigr)$ |
| index of an index | $\text{sum}\bigl(\text{permute}(\text{mul})[k,i,j]\bigr)$ |
| permute | $\text{sum}\bigl(\text{mul}[i,j,k]\bigr)$ |
| elementwise | $\text{sum}\bigl(X'[i,0,k]\times W'[0,j,k]\bigr)$ |
| movement | $\text{sum}\bigl(X[3i+k]\times W[8k+j]\bigr)$ |

$X'$ and $W'$ are the reshaped and permuted views. The table is `pm_push_ranges`:

```python
# codegen/rangeify.py — four rules of pm_push_ranges
# An index of an index: [k] and then [i, j] is [k, i, j].
(UPat.var("x").index(name="j", allow_any_len=True).index(name="i", allow_any_len=True), lambda i, j, x: x.index(*j.src[1:], *i.src[1:])),
# mul: index every source. X' has length 1 where j is, so it gets a 0 there.
(UPat(GroupOp.Elementwise, name="x").index(name="ind", allow_any_len=True),
lambda ind, x: x.replace(src=tuple(s if s.op is Ops.CONST else s.index(*broadcast_ranges(x, s, ind.src[1:])) for s in x.src))),
# sum: move the index inside.
(UPat.var("x").reduce(name="r", allow_any_len=True).index(name="ind", allow_any_len=True),
lambda ind, r, x: x.index(*ind.src[1:]).reduce(*r.src[1:], arg=r.arg)),
# reshape, permute, ...: indexing.py converts the indices.
(UPat(GroupOp.Movement, name="m", src=(UPat.var("x"),), allow_any_len=True).index(name="ind", allow_any_len=True),
lambda ind, m, x: x.index(*apply_movement_op(m.op, x.shape, m.marg, ind.src[1:]))),
```

Every rule has the same form. An index sits above an operation, and in the replacement it sits below. The indices can only move down, so the process ends when each one has reached memory.

**Before,** the product was one node of shape $(2,8,3)$. **After,** it is a multiplication of two single numbers. No memory for 48 products is ever requested, because no node with 48 numbers is left. This merging of operations into one set of loops is called **fusion**, and here it is not a separate step. It is what happens when indices are pushed down.

## When a result must be stored

:::{admonition} Question
:class: question

If every index can be pushed down to memory, why would an intermediate result ever be stored?
:::

Pushing an index through an operation means that the operation is calculated again for every index. That is free if each result is used once. It can be very expensive otherwise.

Divide each row of $X$ by its sum:

```python
# Inference script
y = x / x.sum(1, keepdim=True)
```

The sum of row 1 is $4+5+6=15$, and $\frac{1}{15}$ is used by all three numbers of that row. With everything pushed down, the inner loop would add up the whole row again for each of them.

| | Additions for one row of 3 | for one row of 1,000 |
|---|---|---|
| Sum calculated again for each number | $3\times3=9$ | 1,000,000 |
| Sum stored once | 3 | 1,000 |

Storing isn't free either. It needs memory, one more kernel, and a write and a read. For $x\times(x_0+1)$, where $x_0$ is the first column, calculating $x_0+1$ again is a single addition. That is cheaper than storing it.

So tinygrad decides in two steps.

### Mark the results that are used more than once

`count_uses()` goes from the final result back to memory and notes where each node is used. If two different places use a node, or if a node is repeated to fill at least twice its size, the node is a candidate. In the example, $\frac{1}{\text{sum}}$ has 2 numbers and is repeated to fill 6.

```python
# codegen/rangeify.py — count_uses()
for x in reversed(tsink.toposort()):
  # recip has shape (2, 1). SENTINEL means "used more than once", so mark it.
  if (use:=uses[x]) is SENTINEL and x.op in GroupOp.Elementwise|{Ops.REDUCE,Ops.SHRINK} and not x.is_virtual:
    stages.setdefault(x, x.stage(arg=StageOpts(device=x.device or tsink.device, removable=True)))
  # A kernel, a movement op, or a REDUCE are all distinct uses. If a uop receives >1 distinct use, it gets staged.
  if x in stages or kernel_boundary(x) or x.op is Ops.CALL or x.op in GroupOp.Movement|{Ops.REDUCE} and use is not SENTINEL: use = x
  for s in x.src:
    # x is the multiplication, with 6 numbers. s is recip, with 2. 6 >= 2 * 2, so it is repeated.
    src_use = SENTINEL if x.op in GroupOp.Broadcastable|{Ops.EXPAND} and x.max_numel() >= 2*s.max_numel() else use
    # A second, different use also gives SENTINEL.
    if uses.setdefault(s, src_use) is not src_use: uses[s] = SENTINEL
```

A `stage` node is put on top of each candidate. It means "this could be stored here". `removable=True` says that nothing is decided yet.

A stage also stops the indices. `pm_push_ranges` has no rule for it, so the part below the stage gets its own ranges instead. After the push there are two separate groups:

```text
%8  = range 2                      # row, for the stage
%10 = range 3                      # column, for the sum
%12 = index %6 %11                 # X[row*3 + column]
%13 = reduce %12 %10 op=add
%14 = recip %13
%16 = stage %14 %8 %15 device=CPU removable=true
%17 = index %16 %1 0               # read by the row of the outer loops
```

### Keep the stage only if repeating is expensive

`count_buffers()` looks below each stage. The stage becomes permanent in either of two cases:

- it contains a reduce over something in memory, so repeating it would repeat a whole loop, or
- it reads more than three different blocks of memory.

```python
# codegen/rangeify.py — count_buffers()
# For 1 / sum: buffers = [X] and reduce is true.
# For x0 + 1: buffers = [X] and reduce is false. The stage stays removable.
buffers, reduce = count_srcs(ctx, x.op, (prev_src:=x.src_without_body))
if x.op is Ops.STAGE and x.arg is not None and (len(buffers) > 3 or reduce):
  x = x.replace(arg=replace(x.arg, removable=False))
```

Then the next pass acts on the decision. A removable stage disappears, and the outer indices go straight through it. A permanent stage becomes real memory.

```python
# codegen/rangeify.py — stage_to_store()
def stage_to_store(st:UOp) -> UOp|None:
  if st.arg is None or st.arg.addrspace is not AddrSpace.GLOBAL: return None
  if st.arg.device is None: raise RuntimeError("global storage needs a device, give the STAGE one")
  # Room for two numbers: 1/6 and 1/15.
  alloc = UOp.alloc(st.shape, st.dtype, device=st.arg.device)
  # Write one number for each row, end the loop, and use the memory only after that.
  return alloc.base.after(alloc.index(*(r:=st.src[1:])).store(st.src[0]).end(*r)).view_as(st.shape) if not st.src[0].is_invalid else alloc
```

**What does `after` mean?** The outer calculation reads this memory, and nothing in that read says that it must wait until the numbers have been written. `a.after(b)` is the same memory as `a`, with the extra promise that `b` has already happened. It is the only way to state an order in a graph that has none, and it returns in {doc}`lowering a sum <lowering>`.

These are the results for some small programs.

| Program | Kernels | Reason |
|---|---|---|
| `x @ w` | 1 | nothing is used twice |
| `(x @ w).relu()` | 1 | each sum is used once |
| `x * (x[:, :1] + 1)` | 1 | repeated, but cheap to calculate again |
| `x / x.sum(1, keepdim=True)` | 2 | the sum of a row is used by the whole row |
| `(x @ w) @ w.T` | 2 | each number of the first product is used by many of the second |
| `(x @ w).softmax()` | 4 | the product, the row's maximum, the row's sum, the division |

## From one graph to kernels

:::{admonition} Question
:class: question

Now the graph contains loops, reads and writes, but it is still one graph. Where does one kernel end and the next begin?
:::

At every write. `pm_split_kernels` looks for a finished store and cuts the graph there. The kernel is everything the store needs, down to the places where it reads memory.

```python
# codegen/rangeify.py — split_kernel()
def split_kernel(s:UOp) -> UOp|None:
  # Codegen prefers that ranges are ordered and renumbered according to creation order.  Initial ID < 0 => a RANGE inserted by rangeify.
  # The range of the sum was created first: k is 0, i is 1, j is 2.
  rargs = [x.arg for x in s.toposort(gate=lambda x: not kernel_boundary(x)) if x.op is Ops.RANGE]
  rids = {arg:i for i,arg in enumerate(sorted(rargs, key=lambda arg: (arg[0], arg[1] < 0, abs(arg[1]))))}
  # Replace each block of memory by a parameter: Y is 0, X is 1, W is 2.
  s = graph_rewrite(s, pm_kernel_ranges, bpm=pm_kernel_args, ctx=(ctx:=SplitCtx(rids)), walk=True, name="kernel")
  # Close the loops, and return a call: this function, with these three blocks of memory.
  return s.end(*sorted([r for r in s.ranges if r.axis_type is not AxisType.DEVICE], key=lambda r: r.arg)).sink(arg=KernelInfo()).call(*ctx.args)
```

The numbering explains the names in the final C. `Lidx0` is $k$, `Lidx1` is $i$ and `Lidx2` is $j$.

The result is a function and a call to it:

```text
%1  = param 16 slot=0              # inside the function
%7  = param 6 slot=1
%12 = param 24 slot=2
...
%20 = sink %19                     # the end of the function
%23 = call %20 %0 %21 %22          # call it with the memory of Y, X and W
```

**Why replace the memory by parameters?** The function no longer mentions $X$, only "six numbers that arrive as argument 1". A second product with the same shapes builds exactly the same nodes, so it is {doc}`the same object <uop>`. Multiplying another $2\times3$ matrix by $W$ calls the C compiler zero times.

The division has two stores, so it becomes two functions. The second call receives the two stored numbers through an `after`, which is how the program knows which kernel runs first.

```text
%29 = call %28 %16 %15             # write 1/sum for each row
%30 = after %16 %29                # that memory, once the call has finished
%31 = call %14 %0 %15 %30          # multiply
```

{doc}`Trace 2 <trace_staged>` follows this example from start to finish.

## What this chapter leaves out

`pm_push_ranges` also handles stacks of values and values marked as invalid. `fix_store_hazard()` adds a stage when a program writes to memory that it still has to read, as in `x[:2] = x[1:3]`. `buffer_limit()` splits kernels for devices that allow only a few blocks of memory per kernel.

## Complete source code

```{literalinclude} source/rangeify.py
:language: python
```
