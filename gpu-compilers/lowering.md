# codegen: from a sum to a running total

:::{admonition} Overview
:class: overview

- A processor has no "add along an axis". A sum becomes one memory cell, a first value of 0 and an addition inside the loop.
- `after` nodes say when the cell is reset and when its final value may be read.
- Reads become visible: an index is an address, and a separate load fetches the number stored there.
:::

Source file: [codegen/\_\_init\_\_.py](https://github.com/tinygrad/tinygrad/blob/v0.15.0/tinygrad/codegen/__init__.py).

`full_rewrite_to_sink()` takes one kernel from {doc}`rangeify.py <rangeify>` and applies about thirty passes to it. Two of them do most of the work for our product, and this chapter explains those two. A table at the end says what the others are for.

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

**Why start at 0?** Because adding 0 changes nothing. A reduce with another operation needs another first value: 1 for a product, and $-\infty$ for a maximum. `identity_element()` returns it.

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
| `load collapse` | replaces a loop that searches for one index by a direct read | nothing to do |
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

All of these are lists of rules for the {doc}`rewrite engine <rewrite>`. {doc}`Trace 1 <trace_projection>` shows the graph after each one that changes something.
