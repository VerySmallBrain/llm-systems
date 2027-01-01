# rangeify.py: from a graph to kernels

:::{admonition} Overview
:class: overview

- Loops come from the shape of a result: one range for every axis that is written, and one for every axis that is summed.
- Each index is pushed down through the graph, one operation at a time, until it reaches memory.
- An intermediate result gets its own memory only when calculating it again would be expensive. Every write to memory becomes one kernel.
- The chapter ends with two full traces: a division that needs two kernels, and an assignment that writes to memory it still has to read.
:::

Source file: [codegen/rangeify.py](https://github.com/tinygrad/tinygrad/blob/v0.15.0/tinygrad/codegen/rangeify.py).

A **kernel** is one compiled function that reads some memory, runs its loops and writes one result. This file decides how many kernels a program needs and what each of them does.

## The idea in equations

Write $A[i,j]$ for one number of a result $A$. To calculate that number, replace $A$ by its definition, and repeat with its inputs until only memory is left. Three replacements are enough.

$$
\begin{aligned}
f(A,B)[i,j]&=f\bigl(A[i,j],\,B[i,j]\bigr)&&\text{elementwise}\\
\Bigl(\sum_kA\Bigr)[i,j]&=\sum_kA[k,i,j]&&\text{sum}\\
\text{view}(A)[i,j]&=A\bigl[v(i,j)\bigr]&&\text{reshape, permute, ...}
\end{aligned}
$$

Here $v$ calculates the input's index from the output's index. For $Y=XW$ this gives a formula that contains only memory and indices:

$$
Y[i,j]=\sum_{k=0}^{2}X[3i+k]\times W[8k+j]
$$

A loop over every $i$ and $j$ around this formula is the kernel.

The second question is when to stop early. Suppose that a result has $n$ numbers, that each costs $c$ operations, and that they are read $m$ times in total.

| | Operations | Extra memory |
|---|---|---|
| Calculate it again at every read | $m\times c$ | none |
| Store it once | $n\times c$, and $n$ writes and $m$ reads | $n$ numbers |

If $m=n$, storing never helps. If $m$ is larger and $c$ contains a whole sum, storing wins quickly. tinygrad doesn't calculate these two costs. It uses a simple rule that follows them, described under {ref}`When a result must be stored <when-stored>`.

## The steps

`get_kernel_graph()` calls its steps in order.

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

(when-stored)=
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

`count_uses()` goes from the final result back to memory and notes where each node is used. If two different places use a node, or if a node is repeated to fill at least twice its size, the node is a candidate. In the example, $\frac{1}{\text{sum}}$ has 2 numbers and is repeated to fill 6. Only elementwise nodes, sums and slices can be candidates. A reshape, a permute or a repeat calculates nothing, so storing it would only copy numbers.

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
| `y[1:3] = y[:2]` | 2 | it writes to memory that it still has to read |
| `big.sum()`, with 32,768 numbers | 2 | 256 sums of 128 numbers, and then their sum |

The last two rows come from other rules. The first of them is the edge case at the end of this chapter. The second is `split_reduceop()` in `codegen/prepare.py`, which runs before this file. One output number means no loop around the sum that several threads could share. With 256 partial sums there is one. The rule applies from 32,768 added numbers for each output.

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

The full trace below follows this example from start to finish.

## Full trace: a result that has to be stored

Dividing each row of $X$ by its sum needs two kernels, because each sum is used three times. This trace follows the sum of token 1, 15, from the graph to the memory between the two kernels. Only the steps that differ from {doc}`the trace of one projection <trace_projection>` are explained.

### The program

:::{admonition} Question
:class: question

When one result is needed several times, how does it get from one kernel to the next?
:::

```python
# Inference script
X = Tensor([[1., 2, 3], [4, 5, 6]]).realize()
Y = X / X.sum(1, keepdim=True)
```

$$
\begin{bmatrix}1&2&3\\4&5&6\end{bmatrix}\longrightarrow
\begin{bmatrix}\frac16&\frac26&\frac36\\[2pt]\frac4{15}&\frac5{15}&\frac6{15}\end{bmatrix}
$$

A division is written as a multiplication by $\frac{1}{\text{sum}}$, so the graph contains a `recip` node.

### 1. Mark the shared result

`count_uses()` sees that `recip` has two numbers and fills six. It puts a {doc}`stage <rangeify>` on top of it.

```text
%0 = extern 6 slot=0          # memory for Y
%1 = reshape %0 [2 3]
%2 = extern 6 slot=1          # memory for X
%3 = reshape %2 [2 3]
%4 = permute %3 [1 0]
%5 = reduce %4 op=add pop=1   # the sum of each row
%6 = reshape %5 [2 1]
%7 = recip %6                 # 1 / sum, 2 x 1
%8 = stage %7 removable=true  # could be stored here
%9 = mul %3 %8                # 2 x 3
%10 = store %1 %9
%11 = after %0 %10
%12 = sink %11
```

### 2. Add and push ranges

The stage gets ranges of its own. After the push, the part below it reads $X$ with one pair of ranges, and the part above it with another.

```text
%0 = extern 6 slot=0
%1 = range 2                           # row, outer part
%2 = mul %1 3
%3 = range 3                           # column, outer part
%4 = add %2 %3
%5 = index %0 %4
%6 = extern 6 slot=1
%7 = index %6 %4                       # X[row*3 + column]
%8 = range 2                           # row, for the stage
%9 = mul %8 3
%10 = range 3                          # column, for the sum
%11 = add %9 %10
%12 = index %6 %11                     # X again, read for the sum
%13 = reduce %12 %10 op=add
%14 = recip %13
%15 = range 1                          # the axis of length 1
%16 = stage %14 %8 %15 removable=true  # still undecided
%17 = index %16 %1 0                   # the stored number for this row
%18 = mul %7 %17
%19 = store %5 %18
%20 = end %19 %1 %3
%21 = after %0 %20
%22 = sink %21
```

### 3. Decide

Below the stage there is a sum over $X$. Without a stage, each output would add its whole row again. `count_buffers()` therefore makes the stage permanent: `removable=true` disappears.

A second difference in this listing comes from the pass before it, `simplify graph`. A range of length 1 only ever has the value 0, so `range 1` was replaced by the constant 0. The line `%15 = range 1` is gone, and every later number is one smaller:

```text
...
%12 = index %6 %11
%13 = reduce %12 %10 op=add  # a sum over memory
%14 = recip %13
%15 = stage %14 %8 0         # no longer removable
%16 = index %15 %1 0         # read it at the row
%17 = mul %7 %16
...
```

### 4. Give it memory

`stage_to_store()` replaces the stage by memory for two numbers, a store, and an `after`.

```text
%0 = extern 6 slot=0
%1 = range 2
%2 = mul %1 3
%3 = range 3
%4 = add %2 %3
%5 = index %0 %4
%6 = extern 6 slot=1
%7 = index %6 %4
%8 = alloc 2 slot=8          # room for two numbers
%9 = range 2
%10 = index %8 %9
%11 = mul %9 3
%12 = range 3
%13 = add %11 %12
%14 = index %6 %13
%15 = reduce %14 %12 op=add  # the sum
%16 = recip %15              # 1 / sum
%17 = store %10 %16          # write it
%18 = end %17 %9 0           # end the loop over rows
%19 = after %8 %18           # the same memory, once it is filled
%20 = index %19 %1           # read it
%21 = mul %7 %20             # X times 1/sum
%22 = store %5 %21
%23 = end %22 %1 %3
%24 = after %0 %23
%25 = sink %24
```

### 5. Two kernels

There are two stores, so there are two functions. The end of the graph shows how they are connected:

```text
...
%14 = sink %13
%15 = extern 6 slot=1
%16 = alloc 2 slot=8       # room for two numbers
...
%28 = sink %27             # end of the first function
%29 = call %28 %16 %15     # first: fill it from X
%30 = after %16 %29        # the memory, after the first call
%31 = call %14 %0 %15 %30  # second: Y from X and the two numbers
%32 = after %0 %31
%33 = sink %32
```

The second call uses `%30`, not `%16`. That is the only thing that puts the calls in order.

The first kernel writes one number for each row:

```c
void r_2_3(unsigned char* restrict args_16) {
  float buf0[1];
  unsigned long val0 = (*(((unsigned long*)(args_16))+0));
  unsigned long val1 = (*(((unsigned long*)(args_16))+1));
  for (int Lidx1 = 0; Lidx1 < 2; Lidx1++) {
    *(buf0+0) = 0.0f;
    for (int Lidx0 = 0; Lidx0 < 3; Lidx0++) {
      float val2 = (*(((float*)(val1))+((Lidx1*3)+Lidx0)));
      *(buf0+0) = ((*(buf0+0))+val2);
    }
    *(((float*)(val0))+Lidx1) = (1.0f/(*(buf0+0)));
  }
}
```

The second one reads it, once for each row:

```c
void E_2_3(unsigned char* restrict args_24) {
  unsigned long val0 = (*(((unsigned long*)(args_24))+0));
  unsigned long val1 = (*(((unsigned long*)(args_24))+1));
  unsigned long val2 = (*(((unsigned long*)(args_24))+2));
  for (int Lidx0 = 0; Lidx0 < 2; Lidx0++) {
    float val3 = (*(((float*)(val2))+Lidx0));
    for (int Lidx1 = 0; Lidx1 < 3; Lidx1++) {
      int alu0 = ((Lidx0*3)+Lidx1);
      float val4 = (*(((float*)(val1))+alu0));
      *(((float*)(val0))+alu0) = (val4*val3);
    }
  }
}
```

`r` in the name stands for a kernel with a reduce, and `E` for one without.

### The kernels run

For token 1, in the first kernel:

| `Lidx0` | Position in $X$ | `val2` | `buf0` after |
|---|---|---|---|
| 0 | 3 | 4 | 4 |
| 1 | 4 | 5 | 9 |
| 2 | 5 | 6 | 15 |

It writes $\frac{1}{15}\approx0.0667$ to position 1 of the new memory. The second kernel reads that number into `val3` when `Lidx0` becomes 1, and uses it three times:

| `Lidx1` | `alu0` | `val4` | Written |
|---|---|---|---|
| 0 | 3 | 4 | $\frac{4}{15}\approx0.2667$ |
| 1 | 4 | 5 | $\frac{5}{15}\approx0.3333$ |
| 2 | 5 | 6 | $\frac{6}{15}=0.4$ |

The program returns `[[0.1667, 0.3333, 0.5], [0.2667, 0.3333, 0.4]]`, rounded to four digits.

Softmax does the same with $e^x$ in place of $x$, so it can't be finished in one pass over a row either. Every number needs the sum of its row, and that sum is known only at the end of the row.

## Edge case: writing to memory that is still being read

So far every program wrote its result to new memory. An assignment to a slice writes into memory that the same statement reads.

```python
# Inference script
y = Tensor([1., 2, 3, 4]).realize()
y[1:3] = y[:2]
```

The two numbers on the right are 1 and 2, so the answer must be `[1, 1, 2, 4]`. In equations, for $i$ from 0 to 1:

$$
y^{\text{new}}_{i+1}=y^{\text{old}}_i
$$

Nothing here is used twice, so no stage was marked, and the graph has one store. One kernel with one loop would run like this:

| $i$ | Reads | Value | Writes | $y$ after |
|---|---|---|---|---|
| 0 | $y_0$ | 1 | $y_1$ | `[1, 1, 3, 4]` |
| 1 | $y_1$ | **1**, not 2 | $y_2$ | `[1, 1, 1, 4]` |

The second step reads a number that the first step has already replaced. This is called a **hazard**. `fix_store_hazard()` looks for it just before the graph is split:

```python
# codegen/rangeify.py — fix_store_hazard()
reads = []
for r in src.toposort(gate=lambda x: not ((x.op is Ops.STAGE and x.arg is not None and x.arg.addrspace is AddrSpace.GLOBAL) or kernel_boundary(x))):
  # Every read from the memory that the store writes to. Here: y at i.
  if r.op is Ops.INDEX and r.buf_uop is dst.buf_uop: reads.append(r)
# The store writes y at i + 1. Node i is not node i + 1, so the value gets memory of its own first.
return None if all(r.src[1].get_idx() is ind.src[1].get_idx() for r in reads) else ind.store(split_graph(src, dst.device))
```

After this step there are two stores, with an `after` between them:

```text
%0 = extern 4          # y
%1 = range 2
%2 = add %1 1
%3 = index %0 %2       # y at i + 1
%4 = alloc 2           # new memory for two numbers
%5 = range 2
%6 = index %4 %5
%7 = index %0 %5       # y at i
%8 = store %6 %7       # first loop: copy y[:2]
%9 = end %8 %5
%10 = after %4 %9      # the copy, once it is complete
%11 = index %10 %1
%12 = store %3 %11     # second loop: write it to y[1:3]
%13 = end %12 %1
%14 = after %0 %13
%15 = sink %14
```

Two kernels run. The first copies 1 and 2 to the new memory, the second writes them to positions 1 and 2, and the program returns `[1, 1, 2, 4]`. With the rule switched off there is one kernel, and it returns `[1, 1, 1, 4]`.

**When is no copy needed?** When every read is at the position that is written, as in `y += 1`. The test compares the two indices with `is`, which works because {doc}`equal nodes are one object <uop>`.

**Is the copy always necessary when the indices differ?** No. `y[:2] = y[1:3]` reads ahead of the writes, and one loop that runs upwards would be right. tinygrad makes two kernels here as well. The loop may later be split over many threads, which have no order, so a proof that depends on the order would not last.

## What this chapter leaves out

`pm_push_ranges` also handles stacks of values and values marked as invalid. `buffer_limit()` splits kernels for devices that allow only a few blocks of memory per kernel.

## Complete source code

```{literalinclude} source/rangeify.py
:language: python
```
