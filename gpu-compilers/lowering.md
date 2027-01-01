# codegen: from a sum to a running total

:::{admonition} Overview
:class: overview

- A processor has no "add along an axis". A sum becomes one memory cell, a first value of 0 and an addition inside the loop.
- `after` nodes say when the cell is reset and when its final value may be read.
- Reads become visible: an index is an address, and a separate load fetches the number stored there.
- The chapter ends with full traces: the sum of the multiplication, and two edge cases, a maximum and a table lookup, whose sum needs no loop at all.
:::

Source file: [codegen/\_\_init\_\_.py](https://github.com/tinygrad/tinygrad/blob/v0.15.0/tinygrad/codegen/__init__.py).

`full_rewrite_to_sink()` takes one kernel from {doc}`rangeify.py <rangeify>` and applies about thirty passes to it. Two of them do most of the work for our product, and this chapter explains those two. A table at the end says what the others are for.

## The idea in equations

A sum over $n$ terms is the last number of a sequence $t_0,t_1,\ldots,t_n$, where each number comes from the one before:

$$
t_0=0,\qquad t_{k+1}=t_k+p_k,\qquad \sum_{k=0}^{n-1}p_k=t_n
$$

The left sides are different numbers, but only the newest one is ever needed. So one place in memory is enough. It holds $t_0$ before the loop, step $k$ replaces $t_k$ by $t_{k+1}$, and $t_n$ is left at the end.

The same works for any operation $\circ$ that combines numbers, if it starts from a value $e$ that changes nothing, $e\circ p=p$:

| Reduce | $\circ$ | $e$ |
|---|---|---|
| sum | $+$ | 0 |
| product | $\times$ | 1 |
| maximum | $\max$ | $-\infty$, or the smallest whole number of the type |

One memory cell brings a new problem. An equation is true at any time, but the content of a cell depends on *when* it is read. So the compiler has to state three orders that the equations took for granted: $t_0$ is written before the first step, every step reads what the step before it wrote, and the result is read after the last step. A kernel has one such sequence for each output $(i,j)$, so the cell must also be set back to $t_0$ for each of them.

## The kernel so far

At the start, the kernel for $Y=XW$ still has a sum in it.

```text
%15 = mul %10 %14              # X[i*3 + k] * W[k*8 + j]
%16 = reduce %15 %8 op=add     # add over k
%17 = store %5 %16             # Y[i*8 + j]
%18 = end %17 %1 %3
```

## From a sum to a loop

:::{admonition} Question
:class: question

A processor adds two numbers at a time. How does "add over $k$" become a loop with a running total?
:::

By hand, $Y_{1,5}$ is calculated with a total that starts at 0.

| Step | Product | Total |
|---|---|---|
| start | | 0 |
| $k=0$ | $4\times3=12$ | 12 |
| $k=1$ | $5\times(-2)=-10$ | 2 |
| $k=2$ | $6\times1=6$ | 8 |

The total must survive from one step to the next, so it needs a place in memory: one number, called the **accumulator**. Then four things happen: write 0, add in a loop, end the loop, read the result.

`lower_reduce()` builds exactly these.

```python
# codegen/__init__.py — lower_reduce()
def lower_reduce(ctx:itertools.count, r:UOp):
  # horizontal: int, how many leading axes of inp are reduced in place, the rest of the reduce is over the ranges in src[1:]
  # inp = X[i*3 + k] * W[k*8 + j], op = ADD, horizontal = 0
  inp, (op, horizontal) = r.src[0], r.arg
  # Nothing is added in place here, so vals = [inp] and ret = inp.
  vals = [inp.index(*idx) for idx in itertools.product(*[range(inp.max_shape[a]) for a in range(horizontal)])] if horizontal else [inp]
  ret = functools.reduce(lambda x,y: x.alu(op, y), vals)
  if len(r.src) == 1: return ret
  # One cell for the total, in a register.
  acc = UOp.alloc_like(r, next(ctx), AddrSpace.REG)
  # inp is inside i, j and k. The reduce ends k. Left: (i, j).
  input_ranges = tuple(x for x in inp.ranges if x not in r.src[1:])
  # 1. total = 0, inside the loops over i and j.
  acc_init = acc.after(*input_ranges).store(UOp.const(identity_element(op, r.dtype)))
  # The total after the reset, inside the loop over k.
  acc_initted = acc.after(acc_init, *r.src[1:])
  # 2. total = total + product.  3. End the loop over k.
  acc_out = acc_initted.store(acc_initted.alu(op, ret)).end(*r.src[1:])
  # 4. Read the total, but only after that loop has finished.
  return acc.after(acc_out).load()
```

**Before,** one node:

```text
%16 = reduce %15 %8 op=add
```

**After,** a cell, two stores, a loop end and a read:

```text
%7  = reshape %6 []            # the total
%8  = after %7 %1 %3
%9  = store %8 0.0             # total = 0
%10 = range 3
%11 = after %7 %9 %10
%20 = mul %15 %19              # the product, as before
%21 = add %11 %20
%22 = store %11 %21            # total = total + product
%23 = end %22 %10              # the loop over k ends
%24 = after %7 %23
%25 = load %24                 # the finished total
```

**Why start at 0?** Because adding 0 changes nothing. A reduce with another operation needs another first value: 1 for a product, and $-\infty$ for a maximum. `identity_element()` returns it, and the first edge case at the end of this chapter shows what a wrong one would do.

## Orders that the graph must state

:::{admonition} Question
:class: question

The graph has no order. What stops the compiler from setting the total to 0 only once, before all the loops?
:::

An ordinary node never has this problem. $3i+k$ gives the same answer whenever it is calculated. A cell in memory is different, because its content depends on what was written last.

The store of 0 reads nothing: no $i$, no $j$, no product. Judging by its sources alone, it belongs outside every loop, and running it once would be enough. The three `after` nodes in `lower_reduce()` each rule out one mistake.

| Node | Says |
|---|---|
| `acc.after(i, j)` | reset inside the loops over $i$ and $j$, so once for each output number |
| `acc.after(reset, k)` | use the total only after the reset, and again in every step of $k$ |
| `acc.after(end k)` | read the result only when the loop over $k$ has finished |

`after` generates no code. In the C, `%8`, `%11` and `%24` are all the same `*(buf0+0)`.

Removing the first one shows that it matters. The kernel still compiles and runs, and the total is never reset between two output numbers.

| | Token 0 |
|---|---|
| Correct | 7, 5, 0, 6, −1, 2, 13, −2 |
| Without `after(i, j)` | 7, 12, 12, 18, 17, 19, 32, 30 |

The second row is the running total of the first: $7+5=12$, then $12+0=12$, then $12+6=18$.

## Reads

:::{admonition} Question
:class: question

`index` already gives a position in $X$. Why does the graph need another node to read the number?
:::

An `index` stands for a place in memory. A store needs exactly that: a place to write to. A multiplication needs the number at that place. Until now, the graph used the same node for both.

`pm_add_loads` separates them. Every operation that calculates something gets a load on each source that is still a place.

```python
# codegen/__init__.py — pm_add_loads
def in_memory(u:UOp): return u.addrspace in (AddrSpace.GLOBAL, AddrSpace.LOCAL, AddrSpace.REG)
def maybe_load(u:UOp): return u.load() if in_memory(u) else u
pm_add_loads = PatternMatcher([
  # mul: both sources are places, so load both.
  # add: load the total. The product is already a number.
  (UPat(GroupOp.Elementwise|{Ops.WMMA,Ops.STACK}, name="x"),
   lambda x: None if is_shape_changing_bitcast(x) else x.replace(src=tuple(map(maybe_load, x.src)))),
  # store: src[0] is where to write, so it stays a place. Only the value is loaded.
  (UPat(Ops.STORE, name="x"), lambda x: x.replace(src=(x.src[0], maybe_load(x.src[1]))+x.src[2:])),
  # An index can itself be read from memory, as in x[y].
  (UPat(Ops.INDEX, name="x"), lambda x: x.replace(src=(x.src[0], *map(maybe_load, x.src[1:])))),
])
```

```text
%17 = index %14 %16        # the place X + i*3 + k
%18 = load %17             # the number stored there
%22 = index %19 %21
%23 = load %22
%24 = mul %18 %23
```

Making reads visible matters for speed. From here on the compiler can move a read out of a loop, share one read between two users, or join four neighbouring reads into one.

## The other passes

The kernel now has everything that the C needs. These passes also run. For our product each changes little or nothing, but other programs depend on them.

| Pass | What it does | In the example |
|---|---|---|
| `load collapse` | replaces a loop that searches for one index by a direct read, see the second edge case below | nothing to do |
| `split ranges` | splits a range to remove a division, see {doc}`indexing.py <indexing>` | nothing to do |
| `apply_opts` | chooses faster loops, see {doc}`postrange.py <postrange>` | switched off in this chapter |
| `expander` | writes out the copies for unrolled loops | nothing to do |
| `add local buffers` | turns each requested cell into a declared one | `alloc 1` becomes `buffer 1` |
| `group gpudims` | turns loops into threads, see {doc}`gpudims.py <gpudims>` | nothing to do on a CPU |
| `devectorize2` | splits operations on several numbers into single ones | the total gets an index of 0 |
| `memory_coalescing` | joins neighbouring reads into one wide read | nothing to do |
| `lower all index dtypes` | picks 32 or 64 bits for index arithmetic | 32 bits |
| `late decompositions` | replaces operations by cheaper or supported ones | `i*8` and `k*8` become shifts |
| `final rewrite` | gives each loop its own `end` | one `end` becomes two |

**Why are products replaced by shifts?** Moving the bits of a whole number three places to the left multiplies it by $2^3=8$. A shift is never slower than a multiplication, and on some processors it is faster. $3i$ stays a multiplication, because 3 is not a power of 2.

All of these are lists of rules for the {doc}`rewrite engine <rewrite>`. {doc}`The full trace <trace_projection>` shows the graph after each one that changes something.

## Full trace: the sum for $Y_{1,5}$

This is the whole kernel after the loads have been added, with the value of every line for $i=1$ and $j=5$. Lines inside the loop over $k$ have three values, for $k=0,1,2$.

```ini
# memory for Y, 16 numbers
%0 = param 16
# i = 1
%1 = range 2
# 1*8 = 8
%2 = mul %1 8
# j = 5
%3 = range 8
# 8+5 = 13
%4 = add %2 %3
# the place Y[13]
%5 = index %0 %4
# the cell for the total
%6 = buffer 1 addrspace=REG
# the cell, now that i and j are known
%7 = after %6 %1 %3
%8 = reshape %7 []
# t0 = 0
%9 = store %8 0.0
# k = 0, 1, 2
%10 = range 3
# the cell, after the reset and in step k
%11 = after %6 %9 %10
%12 = reshape %11 []
# the total so far: 0, 12, 2
%13 = load %12
# memory for X
%14 = param 6
# 1*3 = 3
%15 = mul %1 3
# 3, 4, 5
%16 = add %15 %10
# the places X[3], X[4], X[5]
%17 = index %14 %16
# 4, 5, 6
%18 = load %17
# memory for W
%19 = param 24
# 0, 8, 16
%20 = mul %10 8
# 5, 13, 21
%21 = add %20 %3
# the places W[5], W[13], W[21]
%22 = index %19 %21
# 3, -2, 1
%23 = load %22
# 12, -10, 6
%24 = mul %18 %23
# 0+12, 12-10, 2+6 = 12, 2, 8
%25 = add %13 %24
# the cell becomes 12, 2, 8
%26 = store %12 %25
# close the loop over k
%27 = end %26 %10
# the cell, after that loop
%28 = after %6 %27
%29 = reshape %28 []
# the finished total, 8
%30 = load %29
# Y[13] = 8
%31 = store %5 %30
# close the loops over i and j
%32 = end %31 %1 %3
%33 = sink %32
```

There are four loads and three stores. The cell `%6` is named once and reached through three different `after` nodes, `%7`, `%11` and `%28`, which are the three orders of the section above. Each load of the cell returns something different, 0 then 12 then 2 in the loop and 8 after it, although every one of them reads the same place.

## Edge case 1: a maximum

`X.max(1)` takes the largest number of each row. To see the first value matter, the signs are turned around first: `(X * -1).max(1)`, whose rows are $-1,-2,-3$ and $-4,-5,-6$. Only the lines that differ from the sum are shown, with the values for row 1.

```ini
# t0 = -infinity
%6 = store %5 -inf
...
# the largest so far: -infinity, -4, -4
%10 = load %9
...
# 4, 5, 6
%15 = load %14
# -4, -5, -6
%16 = mul %15 -1.0
# the larger of the two: -4, -4, -4
%17 = max %10 %16
# the cell becomes -4, -4, -4
%18 = store %9 %17
...
# -4
%22 = load %21
```

The result is `[-1, -4]`. With a first value of 0, as in a sum, every row would give 0, a number that isn't in the row at all. The sum and the maximum are the same code in `lower_reduce()`. Only the operation and the value from `identity_element()` change.

C has no operator for a maximum, so the late passes turn `max` into a comparison and a choice. The total is then used twice, and {doc}`the renderer <cstyle>` gives it a line of its own:

```c
*(buf0+0) = ((float)(-__builtin_inff()));
for (int Lidx0 = 0; Lidx0 < 3; Lidx0++) {
  float val2 = (*(((float*)(val1))+((Lidx1*3)+Lidx0)));
  float val3 = (*(buf0+0));
  float alu1 = (-val2);
  float alu2 = ((val3<alu1)?alu1:val3);
  *(buf0+0) = alu2;
}
```

**A NaN is lost here.** `val3<alu1` is false when one of the two is "not a number", so the cell keeps the value it had. {doc}`The decoding chapter <qwen3_decode>` has a box on what that does to the next token.

## Edge case 2: a sum that needs no loop

Reading row `ids[p]` of a table is the first thing a language model does. tinygrad has no operation for "the row whose number is in another array". It writes the lookup as a sum over all rows $r$ of the table $T$:

$$
\text{out}_{p,c}=\sum_{r=0}^{3}\begin{cases}T_{r,c}&\text{if }r=\text{ids}_p\\0&\text{otherwise}\end{cases}
$$

Exactly one term is not zero, so the sum is that row. Done as a loop it would be terribly slow: for Qwen3-0.6B's embedding, 151,936 steps for each feature of each token. The pass `load collapse` removes the loop before {doc}`the splits are chosen <postrange>` and before the sum above is lowered.

```python
# codegen/simplify.py — a rule of pm_reduce_load_collapse
# sum over r of (idx == r ? expr : 0)
(UPat.var("idx", dtypes.wints).eq(UPat(Ops.RANGE, name="r").or_casted("rc")).where(UPat.var("expr"), 0)
 .reduce(UPat.var("r"), arg=Ops.ADD),
 # expr with idx in place of r, if idx is a row of the table. Otherwise 0.
 lambda r,rc,idx,expr: None if r.overflows(rc.dtype) else
 (v:=(idx.cast(r.dtype) >= 0) & (idx.cast(r.dtype) < r.src[0])).where(expr.substitute({r:idx.cast(r.dtype).valid(v)}),0)),
```

The trace uses a table with the rows $(10,11),(20,21),(30,31),(40,41)$ and `ids` $=(2,0,3)$. Before the pass, for $p=0$ and $c=1$:

```ini
# the token's row number, ids[0] = 2
%10 = where %8 %9 %7
# r = 0, 1, 2, 3
%11 = range 4
%12 = cast %11
# 2 = r? no, no, yes, no
%13 = cmpeq %10 %12
# memory for the table
%14 = param 8
# 0, 2, 4, 6
%15 = mul %11 2
# 1, 3, 5, 7
%16 = add %15 %3
# T[1], T[3], T[5], T[7] = 11, 21, 31, 41
%17 = index %14 %16
# 0, 0, 31, 0
%18 = where %13 %17 0.0
# 31
%19 = reduce %18 %11 op=add
```

After it, no range over $r$ and no `reduce` are left. The row number itself goes into the position:

```ini
# ids[0] = 2
%11 = cast %10
# 2 < 0? no
%12 = cmplt %11 0
# so it is at least 0: yes
%13 = cmpeq %12 false
# 2 < 4? yes
%14 = cmplt %11 4
# a row of the table: yes
%15 = and %13 %14
# memory for the table
%16 = param 8
# 2*2 = 4
%17 = mul %11 2
# 1+4 = 5
%18 = add %3 %17
# 5
%19 = where %15 %18 invalid
# T[5] = 31
%20 = index %16 %19
# 31
%21 = where %15 %20 0.0
```

One read has replaced four, and it would be one read for a table of any size. The price is the check: the compiler doesn't know what `ids` will contain, so it can't prove that the row exists.

**What does the check do with a bad row number?** With `ids` $=(2,-1,7)$ the result is $(30,31),(40,41),(0,0)$. A negative number counts from the end, as in Python, so $-1$ is the last row. Row 7 doesn't exist, and it gives zeros without an error, because no term of the sum matches.

`Tensor.arange()` is a sum of this kind too, of ones. Its loop also disappears, which is why {doc}`the causal mask of Qwen3 <qwen3>` is one comparison and no table.
