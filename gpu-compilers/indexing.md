# indexing.py: movement operations as index arithmetic

:::{admonition} Overview
:class: overview

- A reshape, transpose or pad moves no data. It changes which position of memory is read.
- Each operation takes the indices of its output and returns the indices of its input, so a chain is followed backwards, from the result to memory.
- A reshape joins the indices into one position and splits it again. Simplification then removes most of the arithmetic.
- The chapter starts with the equations, then shows the code with its values, and ends with full traces: the matrix multiplication and four edge cases.
:::

Source file: [codegen/indexing.py](https://github.com/tinygrad/tinygrad/blob/v0.15.0/tinygrad/codegen/indexing.py).

## The example

We continue with $Y=XW$, two tokens through the packed QKV weight. Memory has no rows or columns: $X$ is a line of 6 numbers and $W$ a line of 24.

| Position in $X$ | 0 | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|---|
| Value | 1 | 2 | 3 | 4 | 5 | 6 |

Before the numbers can be multiplied, five **movement operations** line them up. A movement operation changes the shape or order of a tensor and calculates nothing.

```text
# Before any loop exists. Two reshapes in a row are already joined into one.
%1 = reshape %0 [2 8]      # Y: 16 numbers, seen as 2 x 8
%3 = reshape %2 [2 1 3]    # X: 6 numbers, seen as 2 x 1 x 3
%5 = reshape %4 [1 3 8]    # W: 24 numbers, seen as 1 x 3 x 8
%6 = permute %5 [0 2 1]    # W: 1 x 8 x 3
%7 = mul %3 %6             # 2 x 8 x 3, one product per (i, j, k)
%8 = permute %7 [2 0 1]    # 3 x 2 x 8, the summed axis first
%9 = reduce %8 op=add pop=1
```

A **range** is one loop variable: `range 3` takes the values 0, 1 and 2. {doc}`rangeify.py <rangeify>` creates three of them.

| Range | Values | Meaning |
|---|---|---|
| $i$ | 0, 1 | token |
| $j$ | 0 to 7 | output feature |
| $k$ | 0, 1, 2 | input feature, the axis being summed |

## The idea in equations

:::{admonition} Question
:class: question

How can a tensor be reshaped, transposed or padded without moving any of its numbers?
:::

**Every number has one position.** To read row $r$ and column $c$ of $X$, skip $r$ full rows of three numbers, then move $c$ further along.

$$
\text{position}=3r+c
$$

Row 1, column 2 is at position $3\times1+2=5$, which holds 6. The multiplier 3 is the length of a row, because that is how many numbers lie between one row and the next.

**Work backwards from the output.** Suppose the program asks for the transpose of $X$, and then for the number in its row 2, column 1. There are two ways to answer.

- **Forwards:** build the transposed matrix in new memory, then read row 2, column 1.
- **Backwards:** ask which number of $X$ ends up there. Transposing swaps rows and columns, so it is row 1, column 2 of $X$. Read position 5.

Both ways read a 6. Working backwards needs no new memory and copies nothing. The compiler never applies an operation to the data. It applies a rule to the loop variables, once, while compiling.

**Each operation has one rule.** It turns the indices of the output into the indices of the input.

| Operation | Example | Output index → input index |
|---|---|---|
| Permute | `[2 0 1]` on the product | $(k,i,j)\to(i,j,k)$ |
| Reshape | 6 numbers to $2\times1\times3$ | $(i,0,k)\to3i+k$ |
| Expand | two copies of $X$ | $(s,r,c)\to(r,c)$ |
| Shrink | keep columns 1 and 2 of $X$ | $(r,c)\to(r,c+1)$ |
| Pad | one column of zeros on the left of $X$ | $(r,c)\to(r,c-1)$ if $c\ge1$, otherwise invalid |

- A **permute** states which input axis becomes each output axis. With `[2 0 1]`, output axis 0 is input axis 2, axis 1 is input axis 0 and axis 2 is input axis 1. The rule only reorders the indices and adds no arithmetic.
- An **expand** repeats a tensor along a new first axis. Every copy is the same, so the new index is dropped.
- A **shrink** keeps a window, so it adds the place where the window starts.
- A **pad** can ask for a column that doesn't exist. No arithmetic can fix this, because the zero isn't stored anywhere. The rule returns a condition with the index, and an invalid index means "don't read, use 0".

**A reshape joins the indices, then splits them.** It keeps the numbers in the same order and changes only where the rows end. So an output index and an input index refer to the same number exactly when they give the same position. Let the output shape be $(s_1,\ldots,s_n)$ with indices $(r_1,\ldots,r_n)$, and the input shape $(d_1,\ldots,d_m)$. Then

$$
\begin{aligned}
\text{join:}\quad P&=\sum_{a=1}^{n}r_a\prod_{b>a}s_b\\
\text{split:}\quad\text{input index }a&=\left(P\ //\prod_{b>a}d_b\right)\bmod d_a
\end{aligned}
$$

Each product counts how many numbers lie between two neighbouring entries of that axis. For $X$, joining gives $P=3i+3\times0+k=3i+k$, where the middle index is 0 because that axis has only one entry. The input is one axis of length 6, so there is nothing to split. For an input of shape $3\times2$, division separates the axes: position 5 is in row $5//2=2$ and column $5\bmod2=1$.

**The rules form a chain.** Each one takes a list of indices and returns a list of indices, so the result of one goes straight into the next. $W$ passes a permute and a reshape:

$$
\begin{aligned}
(0,j,k)&\ \xrightarrow{\ \text{permute }[0\ 2\ 1]\ }\ (0,k,j)\\
&\ \xrightarrow{\ \text{reshape }24\rightarrow1\times3\times8\ }\ 8k+j
\end{aligned}
$$

After the last rule no movement operation is left, and the matrix multiplication has become three positions:

$$
Y[8i+j]=\sum_{k=0}^{2}X[3i+k]\;W[8k+j]
$$

**The size of a range removes the remainder.** The split always ends with $\bmod$, so for $X$ it first gives $(3i+k)\bmod6$. $i$ is at most 1 and $k$ is at most 2, so $3i+k$ is at most 5, and the remainder changes nothing. The compiler has to prove that before it can drop it. {doc}`symbolic.py <symbolic>` explains this step in full, and also why $(3i+k)\bmod5$ would have to stay.

## The code, with its values

The values belong to $Y_{1,5}=8$, so $i=1$ and $j=5$. For the sum we take its last step, $k=2$. The compiler itself works with the names $i$, $j$ and $k$. The numbers are what each formula gives for this output.

### Where the function is called

`apply_movement_op()` is called from one rule in {doc}`rangeify.py <rangeify>`.

```python
# codegen/rangeify.py — pm_push_ranges, the rule for movement operations
# Look for a movement operation m, applied to x, that is being indexed.
(UPat(GroupOp.Movement, name="m", src=(UPat.var("x"),), allow_any_len=True).index(name="ind", allow_any_len=True),
# Replace it with x itself, indexed at the converted indices.
lambda ind, m, x: x.index(*apply_movement_op(m.op, x.shape, m.marg, ind.src[1:]))),
```

`ind.src[1:]` holds the indices of the output, and `x.shape` is the shape of the input. For the reshape of $X$:

- **Before:** the reshaped tensor, of shape $2\times1\times3$, is read at three indices.
- **After:** the six numbers in memory are read at one index.

$$
(i,0,k)\longrightarrow(3i+k)
$$

The movement operation `m` doesn't appear in the replacement, so each use of the rule removes one operation from the graph. If `x` is itself the result of another movement operation, the same rule fits again. It stops when `x` is memory.

### Permute

```python
# codegen/indexing.py — apply_movement_op()
# The product, 2 x 8 x 3, permuted to 3 x 2 x 8.
# arg = (2, 0, 1)
# rngs = [k, i, j] = [2, 1, 5]
# argsort((2, 0, 1)) = (1, 2, 0)
# rngs[1], rngs[2], rngs[0] = [i, j, k] = [1, 5, 2]
case Ops.PERMUTE: return tuple(rngs[p] for p in argsort(arg))
```

**Why `argsort(arg)` and not `arg`?** `arg` answers "which input axis is output axis 0?". The rule needs the opposite: "which output axis is input axis 0?". `argsort()` reverses the direction.

For the permute on the product, `argsort((2, 0, 1))` is `(1, 2, 0)`, a different order from `(2, 0, 1)` itself. For the permute on $W$, `argsort((0, 2, 1))` is `(0, 2, 1)` again, because swapping two axes and swapping them back restores the order. A program that only ever swaps two axes would therefore hide the mistake. With `arg` used directly, the example still compiles and runs without an error. Token 0 comes out as `[3, 12, 3, 12, 3, 12, 3, 12]` and token 1 as eight zeros.

### Reshape

The work is in `_apply_reshape()`. The example calls it three times: `[1]` for $Y$, `[2]` for $X$ and `[3]` for $W$. `p0` and `p1` stand for the ranges, for a reason explained below.

```python
# codegen/indexing.py — _apply_reshape()
@functools.cache
# [1] Y: in_shape = (16,), out_shape = (2, 8)
#     urngs = [p0, p1] = [1, 5]
# [2] X: in_shape = (6,), out_shape = (2, 1, 3)
#     urngs = [p0, 0, p1] = [1, 0, 2]
# [3] W: in_shape = (24,), out_shape = (1, 3, 8)
#     urngs = [0, p0, p1] = [0, 2, 5]
def _apply_reshape(in_shape:tuple[sint, ...], out_shape:tuple[sint, ...], urngs:UOp) -> UOp:
  # JOIN. acc is the distance between neighbours on the current axis.
  acc:sint = 1
  axes_in:list[UOp] = []
  # Start with the last axis, where neighbours are 1 apart.
  # [2] (sz, r) = (3, p1), then (1, 0), then (2, p0).
  for sz,r in reversed(tuple(zip(out_shape, urngs.src))):
    # [1] 1*p1, 8*p0         = 5, 8
    # [2] 1*p1, 3*0, 3*p0    = 2, 0, 3
    # [3] 1*p1, 8*p0, 24*0   = 5, 16, 0
    axes_in.append(acc*r)
    # [1] acc = 8, 16
    # [2] acc = 3, 3, 6
    # [3] acc = 8, 24, 24
    acc *= sz
  # [1] 0 + 1*p1 + 8*p0         = 13
  # [2] 0 + 1*p1 + 3*0 + 3*p0   = 5
  # [3] 0 + 1*p1 + 8*p0 + 24*0  = 21
  combined_axes = UOp.const(0).usum(axes_in)
  # SPLIT. Each input has one axis here, so the loop runs once.
  axes_out:list[UOp] = []
  # [1] sz = 16.  [2] sz = 6.  [3] sz = 24.
  for sz in reversed(in_shape):
    # [1] 13 % 16 = 13
    # [2] 5 % 6   = 5
    # [3] 21 % 24 = 21
    axes_out.append(combined_axes % sz)
    # What is left belongs to the axes before this one.
    # [1, 2, 3] 0, because there are none.
    combined_axes //= sz
  # this simplify is doing a lot of heavy lifting. this is the replacement for the reshape view merging code
  # [1] p0*8 + p1 = 13
  # [2] p0*3 + p1 = 5
  # [3] p0*8 + p1 = 21
  axes = graph_rewrite(UOp.sink(*reversed(axes_out)), symbolic+pm_simplify_valid, name="reshape").src
  # Nothing is padded, so drop_and_clauses() returns each index unchanged.
  return UOp.sink(*(drop_and_clauses(a, sz) for a,sz in zip(axes, in_shape)))
```

The first loop is the join. `acc` holds the product $\prod_{b>a}s_b$, the distance between two neighbouring entries of the current axis. For $X$, of shape $2\times1\times3$, it is 1 for the last axis, 3 for the middle axis and still 3 for the first axis, because the middle axis has length 1.

These lines do no arithmetic on numbers. `acc*r` builds a small graph that says "multiply by 3", because `p0` has no value until the loop runs. `% sz` adds another node. This is why the result of the first loop looks so clumsy, with `3 * 0` and `1 * p1` still in it.

### Rename the ranges first

`apply_movement_op()` doesn't pass the ranges on directly. It gives them temporary names, calls `_apply_reshape()`, then puts the original ranges back.

```python
# codegen/indexing.py — apply_movement_op()
case Ops.RESHAPE:
  # [2] rngs = [i, 0, k] = [1, 0, 2]
  sink = UOp.sink(*rngs).simplify() # NOTE: this applies any commutative flips to the rngs early
  # [1] {i: p0, j: p1}.  [2] {i: p0, k: p1}.  [3] {k: p0, j: p1}.
  subs = {r:r.replace(arg=(AxisType.PLACEHOLDER, i)) for i,r in enumerate(sink.ranges)}
  # [2] _apply_reshape returns [p0*3 + p1]. Restored: [i*3 + k] = [5].
  return _apply_reshape(in_shape, arg, sink.substitute(subs)).substitute({v:k for k,v in subs.items()}).src
```

**Why rename them only to change them back?** `_apply_reshape()` has a cache: called twice with equal arguments, it returns the stored answer the second time. Every matrix multiplication creates new ranges. If those were passed in, no two calls would be equal and the cache would never help. After renaming, every reshape from 6 numbers to $2\times1\times3$ looks the same.

The saving shows when one program contains three products of the same shape, each with its own matrices. They need nine reshapes in total.

| | Calculated | Found in the cache |
|---|---|---|
| With renaming | 3 | 6 |
| Without renaming | 9 | 0 |

### Expand, shrink and pad

```python
# codegen/indexing.py — apply_movement_op()
# Two copies of X: one new axis in front, arg = (2,).
# rngs = [s, r, c] = [1, 1, 2]
# Drop s: [r, c] = [1, 2], which is position 5 of X.
case Ops.EXPAND: return rngs[len(arg):]
```

```python
# codegen/indexing.py — apply_movement_op()
# Keep columns 1 and 2: arg = ((0, 2), (1, 2)), as (offset, size) per axis.
# rngs = [r, c] = [1, 0]
# Rows have offset 0, so r stays 1. Columns become c + 1 = 1.
# [1, 1] is position 4 of X.
case Ops.SHRINK: return tuple(a if off == 0 else a+off for a,(off,_) in zip(rngs, arg))
```

```python
# codegen/indexing.py — apply_movement_op()
# One column of zeros on the left: arg = ((0, 2), (1, 4)), as (offset, new size) per axis.
# [1] rngs = [1, 0]     [2] rngs = [1, 2]
case Ops.PAD:
  # Rows: size 2 stays 2 and the offset is 0, so r is unchanged.
  # Columns: c - 1, valid when c >= 1 and c < 3 + 1.
  # c is below 4 anyway, so only c >= 1 is kept.
  # [1] 0 >= 1 is false: invalid.  [2] 2 - 1 = 1.
  return tuple(r if (sz == sh and off == 0) else (r-off).valid(graph_rewrite((r >= off) & (r < (sh+off)),
    symbolic+pm_simplify_valid, name="pad")) for r,sh,(off,sz) in zip(rngs, in_shape, arg))
```

`valid()` attaches the condition. It builds "if the condition holds, use this index, otherwise use `invalid`". Later, `gate_index()` in `rangeify.py` moves the condition from the index to the value that is read, where `invalid` becomes 0. Reading the padded $X$ gives `[[0, 1, 2, 3], [0, 4, 5, 6]]`.

## Main trace: `X @ W`

:::{admonition} Question
:class: question

Each operation knows nothing about the others. How does a chain of them end as one short formula?
:::

These are all five calls in the matrix multiplication, in the order they happen.

| Call | Operation | Input shape | Indices in | Indices out | At $i=1$, $j=5$, $k=2$ |
|---|---|---|---|---|---|
| 1 | `reshape [2 8]`, $Y$ | `(16,)` | $i,\ j$ | $8i+j$ | $1, 5\to13$ |
| 2 | `permute [2 0 1]`, product | `(2, 8, 3)` | $k,\ i,\ j$ | $i,\ j,\ k$ | $2, 1, 5\to1, 5, 2$ |
| 3 | `reshape [2 1 3]`, $X$ | `(6,)` | $i,\ 0,\ k$ | $3i+k$ | $1, 0, 2\to5$ |
| 4 | `permute [0 2 1]`, $W$ | `(1, 3, 8)` | $0,\ j,\ k$ | $0,\ k,\ j$ | $0, 5, 2\to0, 2, 5$ |
| 5 | `reshape [1 3 8]`, $W$ | `(24,)` | $0,\ k,\ j$ | $8k+j$ | $0, 2, 5\to21$ |

The output of call 4 is the input of call 5. Between calls 2 and 3 the index passes through the multiplication. That is not a movement operation, so a different rule handles it: both inputs are read at the same $(i,j,k)$, except that an axis of length 1 is read at 0. $X$ has length 1 where $j$ is, so it doesn't use $j$. $W$ has length 1 where $i$ is, so it doesn't use $i$. In terms of the model: a token's features don't depend on which output is being calculated, and the weight is the same for every token.

### Inside call 3

`_apply_reshape()` hands a clumsy formula to the {doc}`simplifier <symbolic>`: `(0 + 1*p1 + 3*0 + 3*p0) % 6`. These are all ten steps it takes. The value column shows the same piece with `p0` $=i=1$ and `p1` $=k=2$, and no step changes it.

| Before | After | Value | Why |
|---|---|---|---|
| `1 * p1` | `p1` | 2 | times 1 changes nothing |
| `0 + p1` | `p1` | 2 | adding 0 changes nothing |
| `3 * 0` | `0` | 0 | both numbers are known |
| `p1 + 0` | `p1` | 2 | adding 0 changes nothing |
| `3 * p0` | `p0 * 3` | 3 | the constant goes last |
| `p1 + (p0 * 3)` | `(p0 * 3) + p1` | 5 | a fixed order for sums |
| `((p0 * 3) + p1) % 6` | `((p0 * 3) + p1) + ((0 * 6) * -1)` | 5 | **at most 5, so 6 fits 0 times** |
| `0 * 6` | `0` | 0 | both numbers are known |
| `0 * -1` | `0` | 0 | both numbers are known |
| `((p0 * 3) + p1) + 0` | `(p0 * 3) + p1` | 5 | adding 0 changes nothing |

What is left is `(p0 * 3) + p1`, which is $3\times1+2=5$.

The seventh step is the one that needs the sizes of the ranges. A remainder is written as "take away the 6s that fit". The bounds show that none fit, so 0 sixes are taken away, and the last three steps clean that up.

The authors' comment calls this "heavy lifting". Older versions of tinygrad had a separate class, `ShapeTracker`, to combine movement operations. Here ordinary algebra does that job.

### The result

The three formulas give the positions for all of $Y_{1,5}$: 3, 4 and 5 in $X$, which hold 4, 5 and 6, and 5, 13 and 21 in $W$, which hold 3, $-2$ and 1.

$$
4\times3+5\times(-2)+6\times1=8,\quad\text{written to position }8+5=13
$$

The same formulas appear in the C that tinygrad prints for this example. `<<3` is a multiplication by 8.

```c
float val3 = (*(((float*)(val1))+((Lidx1*3)+Lidx0)));    // X[i*3 + k]
float val4 = (*(((float*)(val2))+((Lidx0<<3)+Lidx2)));   // W[k*8 + j]
```

{doc}`The full trace <trace_projection>` follows the same numbers through the whole compiler.

## Edge case 1: flatten after a transpose

Some chains can't be reduced to multiplication and addition. Transpose $X$, then flatten it into six numbers, and read the result with one range $r$ from 0 to 5.

$$
\begin{aligned}
(r)&\ \xrightarrow{\text{reshape}}\ (r//2,\ r\bmod2)\\
&\ \xrightarrow{\text{permute}}\ (r\bmod2,\ r//2)\\
&\ \xrightarrow{\text{reshape}}\ 3(r\bmod2)+r//2
\end{aligned}
$$

| $r$ | 0 | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|---|
| Position read | 0 | 3 | 1 | 4 | 2 | 5 |
| Value | 1 | 4 | 2 | 5 | 3 | 6 |

Take output 4, which should be 3. The three calls give

$$
(4)\to(4//2,\ 4\bmod2)=(2,0)\to(0,2)\to3\times0+2=2
$$

and position 2 of $X$ does hold 3. The graph after `push ranges`:

```ini
# memory for the result
%0 = extern 6 slot=0
# r = 4
%1 = range 6
# place 4 in the result
%2 = index %0 %1
# memory for X
%3 = extern 6 slot=1
# 4%2 = 0
%4 = mod %1 2
# 0*3 = 0
%5 = mul %4 3
# 4//2 = 2
%6 = div %1 2
# 0+2 = 2
%7 = add %5 %6
# X[2] = 3
%8 = index %3 %7
# result[4] = 3
%9 = store %2 %8
# close the loop
%10 = end %9 %1
# the result, once it is written
%11 = after %0 %10
%12 = sink %11
```

The formula is right, but it divides on every read. A later pass, `pm_split_ranges`, removes the division. It replaces $r$ with two ranges, $r=2u+v$, where $u$ takes the values 0, 1, 2 and $v$ takes 0 and 1. Then $r//2=u$ and $r\bmod2=v$, and the position becomes $3v+u$. Output 4 is now $u=2$, $v=0$:

```ini
# memory for the result
%0 = param 6 slot=0
# u = 2
%1 = range 3
# 2*2 = 4
%2 = mul %1 2
# v = 0
%3 = range 2
# 4+0 = 4
%4 = add %2 %3
# place 4 in the result
%5 = index %0 %4
# memory for X
%6 = param 6 slot=1
# 0*3 = 0
%7 = mul %3 3
# 0+2 = 2
%8 = add %7 %1
# the place X[2]
%9 = index %6 %8
# X[2] = 3
%10 = load %9
# result[4] = 3
%11 = store %5 %10
# close the loops
%12 = end %11 %1 %3
%13 = sink %12
```

There is no `mod` or `div` left. One loop of 6 became two loops of 3 and 2, and the arithmetic became simpler.

## Edge case 2: padding

Add one column of zeros on the left of $X$. The result is `[[0, 1, 2, 3], [0, 4, 5, 6]]`. We follow two numbers of row 1: column 0, which is a new zero, and column 2, which should be 5. Each comment shows both.

| Call | Column 0 | Column 2 |
|---|---|---|
| indices of the output | $1, 0$ | $1, 2$ |
| `pad` | $1$, invalid | $1, 1$ |
| `reshape` to memory | invalid | $3\times1+1=4$ |

The graph after `push ranges`:

```ini
# memory for the result
%0 = extern 8 slot=0
# r = 1
%1 = range 2
# 1*4 = 4
%2 = mul %1 4
# c = 0, 2
%3 = range 4
# 4+0, 4+2 = 4, 6
%4 = add %2 %3
# places 4, 6 in the result
%5 = index %0 %4
# 0<1, 2<1? yes, no
%6 = cmplt %3 1
# the opposite: no, yes
%7 = cmpeq %6 false
# no, yes
%8 = and true %7
# memory for X
%9 = extern 6 slot=1
# 1*3 = 3
%10 = mul %1 3
# 3+0, 3+2 = 3, 5
%11 = add %10 %3
# 3-1, 5-1 = 2, 4
%12 = add %11 -1
# invalid, 4
%13 = where %7 %12 invalid
# nothing, X[4] = 5
%14 = index %9 %13
# 0, 5
%15 = where %8 %14 0.0
# result[4] = 0, result[6] = 5
%16 = store %5 %15
# close the loops
%17 = end %16 %1 %3
# the result, once it is written
%18 = after %0 %17
%19 = sink %18
```

The condition is used twice: in `%13` it makes the place invalid, and in `%15` it chooses 0. Later passes leave only one check. At the end, it sits on the load itself:

```ini
...
# 1*3 = 3
%9 = mul %2 3
# 3+0, 3+2 = 3, 5
%10 = add %9 %5
# 3-1, 5-1 = 2, 4
%11 = add %10 -1
# the places X[2], X[4]
%12 = index %8 %11
# 0.0, stored in 32 bits
%13 = cast 0.0
# 0, stored in 32 bits
%14 = cast 0
# 0<0, 0<2? no, yes
%15 = cmplt %14 %5
# 0 instead, X[4] = 5
%16 = load %12 %13 %15
# result[4] = 0, result[6] = 5
%17 = store %7 %16
...
```

**The check is not optional.** For column 0, the arithmetic gives position $3+0-1=2$. That is a real place in $X$: it holds 3, the last number of the row *above*. Without the check, the program would run and return a wrong number.

## Edge case 3: padding, then a reshape

`drop_and_clauses()` has work to do when an index already carries a condition, as it does when a pad and a reshape are chained. View $X$ as $2\times3\times1$, then add one row of zeros on top. The padded tensor has three rows, $r=0,1,2$. Row 0 is new, so the row index is valid only when $r\ge1$.

The reshape joins all the indices before splitting them. The condition on the row therefore ends up on the column index too. `[1]` is the call for the row and `[2]` is the call for the column.

```python
# codegen/indexing.py — drop_and_clauses()
# [1] the row:    axis = r - 1 if r >= 1, otherwise invalid.  sz = 2
# [2] the column: axis = c     if r >= 1, otherwise invalid.  sz = 3
def drop_and_clauses(axis:UOp, sz:sint) -> UOp:
  # [1, 2] Both indices carry a condition, so carry on.
  # In x @ w no index carries one, and every call returns on this line.
  if axis.op is not Ops.WHERE or not axis.src[2].is_invalid: return axis
  # [1] idx = r - 1.  [2] idx = c.  Both have valid = (r >= 1).
  idx, valid = axis.src[1], axis.src[0]
  # Keep a condition only if it mentions a range that the index uses.
  # [1] r - 1 uses r: keep = [r >= 1], drop = [].
  # [2] c doesn't use r: keep = [], drop = [r >= 1].
  keep, drop = partition(valid.split_uop(Ops.AND), lambda c: any(r in idx.ranges for r in c.ranges))
  # Is the index still inside 0 <= idx < sz with only the kept conditions?
  # [1] True.  [2] c is a range of 3 and sz = 3. True.
  in_bounds = uop_given_valid(kept:=UOp.const(True).uand(*keep), (idx >= 0) & (idx < sz), try_simplex=False).simplify()
  # [1] Nothing to drop. Return axis unchanged.
  # [2] Return c with no condition left.
  return idx.valid(kept) if drop and in_bounds is UOp.const(True) else axis
```

**Is it safe to discard the check?** Yes, because the row index still carries it. If either index is invalid, the whole read is replaced by 0. `in_bounds` checks one more thing: that the column index still stays between 0 and 2 once its condition is gone.

Column 1 of rows 0 and 2 shows the condition at work. The results are 0 and 5.

```ini
# memory for the result
%0 = extern 9 slot=0
# r = 0, 2
%1 = range 3
# 0*3, 2*3 = 0, 6
%2 = mul %1 3
# c = 1
%3 = range 3
# 0+1, 6+1 = 1, 7
%4 = add %2 %3
# places 1, 7 in the result
%5 = index %0 %4
# 0<1, 2<1? yes, no
%6 = cmplt %1 1
# the opposite: no, yes
%7 = cmpeq %6 false
# no, yes
%8 = and true %7
# memory for X
%9 = extern 6 slot=1
# 1-3, 7-3 = -2, 4
%10 = add %4 -3
# invalid, 4
%11 = where %7 %10 invalid
# nothing, X[4] = 5
%12 = index %9 %11
# 0, 5
%13 = where %8 %12 0.0
# result[1] = 0, result[7] = 5
%14 = store %5 %13
# the last axis = 0
%15 = range 1
# close the loops
%16 = end %14 %1 %3 %15
# the result, once it is written
%17 = after %0 %16
%18 = sink %17
```

Later, two loops become one. "Row 0" means the same as "position below 3", so the check can be made on the position, and the row and the column are not needed any more:

```ini
# memory for the result
%0 = param 9 slot=0
# position = 1, 7
%1 = range 9
# places 1, 7 in the result
%2 = index %0 %1
# memory for X
%3 = param 6 slot=1
# 1<3, 7<3? yes, no
%4 = cmplt %1 3
# the opposite: no, yes
%5 = cmpeq %4 false
# 1-3, 7-3 = -2, 4
%6 = add %1 -3
# invalid, 4
%7 = where %5 %6 invalid
# nowhere, X[4]
%8 = index %3 %7
# 0 instead, X[4] = 5
%9 = load %8
# result[1] = 0, result[7] = 5
%10 = store %2 %9
# close the loop
%11 = end %10 %1
%12 = sink %11
```

## Edge case 4: reversing

tinygrad has no rule for reversing an axis. `X.flip(1)` is built from the other operations. The idea fits in one picture: put the numbers on a diagonal, transpose, and read the diagonal again.

$$
\begin{bmatrix}0&0&1\\0&2&0\\3&0&0\end{bmatrix}
\ \xrightarrow{\text{transpose}}\ 
\begin{bmatrix}0&0&3\\0&2&0\\1&0&0\end{bmatrix}
$$

From top to bottom, the diagonal reads 1, 2, 3 before and 3, 2, 1 after. Pads, reshapes and shrinks put the numbers there and take them out again, which makes 14 operations. Nothing is ever built, because each one only changes the index. This is the longest chain in the chapter, followed for row 1, column 0:

| Operation | Input shape | Indices of the input | Value |
|---|---|---|---|
| `permute` | 3×2 | $c, r$ | 0, 1 |
| `reshape` | 3×1×2 | $c, 0, r$ | 0, 0, 1 |
| `shrink` | 3×2×2 | $c, 0, r$ | 0, 0, 1 |
| `reshape` | 6×2 | $2c, r$ | 0, 1 |
| `shrink` | 9×2 | $2c+2, r$ | 2, 1 |
| `reshape` | 3×3×2 | $c, 2-c, r$ | 0, 2, 1 |
| `permute` | 3×3×2 | $2-c, c, r$ | 2, 0, 1 |
| `reshape` | 9×2 | $6-2c, r$ | 6, 1 |
| `pad` | 6×2 | $4-2c, r$ | 4, 1 |
| `reshape` | 3×2×2 | $2-c, 0, r$ | 2, 0, 1 |
| `pad` | 3×1×2 | $2-c, 0, r$ | 2, 0, 1 |
| `reshape` | 3×2 | $2-c, r$ | 2, 1 |
| `permute` | 2×3 | $r, 2-c$ | 1, 2 |
| `reshape` | 6 | $3r+2-c$ | 5 |

The reversal happens at the `permute` of the $3\times3\times2$ square, where $c$ and $2-c$ change places. After that, the remaining rules undo the padding, and 14 operations end as one short formula:

$$
(r,c)\to3r+2-c
$$

The pads don't leave a condition behind, because the indices never reach the zeros. The graph after `push ranges`, for columns 0 and 2 of row 1:

```ini
# memory for the result
%0 = extern 6 slot=0
# r = 1
%1 = range 2
# 1*3 = 3
%2 = mul %1 3
# c = 0, 2
%3 = range 3
# 3+0, 3+2 = 3, 5
%4 = add %2 %3
# places 3, 5 in the result
%5 = index %0 %4
# memory for X
%6 = extern 6 slot=1
# 0*-1, 2*-1 = 0, -2
%7 = mul %3 -1
# 3+0, 3-2 = 3, 1
%8 = add %2 %7
# 3+2, 1+2 = 5, 3
%9 = add %8 2
# X[5] = 6, X[3] = 4
%10 = index %6 %9
# result[3] = 6, result[5] = 4
%11 = store %5 %10
# close the loops
%12 = end %11 %1 %3
# the result, once it is written
%13 = after %0 %12
%14 = sink %13
```

The result is `[[3, 2, 1], [6, 5, 4]]`, and it costs one extra multiplication and one extra addition.

## Complete source code

```{literalinclude} source/indexing.py
:language: python
```
