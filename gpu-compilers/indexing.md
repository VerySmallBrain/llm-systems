# indexing.py: movement operations as index arithmetic

:::{admonition} Overview
:class: overview

- A reshape, transpose or pad moves no data. It changes which position of memory is read.
- Each operation takes the indices of its output and returns the indices of its input, so a chain is followed backwards, from the result to memory.
- A reshape joins the indices into one position and splits it again. Simplification then removes most of the arithmetic.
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

## Turn output indices into input indices

:::{admonition} Question
:class: question

How can a tensor be reshaped, transposed or padded without moving any of its numbers?
:::

### 1.1 Find one number by its row and column

To read row $r$ and column $c$ of $X$, skip $r$ full rows of three numbers, then move $c$ further along.

$$
\text{position}=3r+c
$$

Row 1, column 2 is at position $3\times1+2=5$, which holds 6. The multiplier 3 is the length of a row, because that is how many numbers lie between one row and the next.

### 1.2 Work backwards from the output

Suppose the program asks for the transpose of $X$, and then for the number in its row 2, column 1. There are two ways to answer.

- **Forwards:** build the transposed matrix in new memory, then read row 2, column 1.
- **Backwards:** ask which number of $X$ ends up there. Transposing swaps rows and columns, so it is row 1, column 2 of $X$. Read position 5.

Both ways read a 6. Working backwards needs no new memory and copies nothing. It only needs a rule that turns an index of the output into an index of the input.

Every movement operation has such a rule. The compiler never applies the operation to the data. It applies the rule to the loop variables, once, while compiling.

### 1.3 Permute — reorder the indices

A permute states which input axis becomes each output axis. `permute [2 0 1]` on the $2\times8\times3$ product gives a $3\times2\times8$ tensor:

$$
\begin{aligned}
\text{output axis }0&=\text{input axis }2\\
\text{output axis }1&=\text{input axis }0\\
\text{output axis }2&=\text{input axis }1
\end{aligned}
$$

The sum reads this output at $(k,i,j)$. So input axis 2 is read at $k$, input axis 0 at $i$ and input axis 1 at $j$. Written in input order, the indices are $(i,j,k)$.

$$
(k,i,j)\ \longrightarrow\ (i,j,k)
$$

A permute only reorders the indices. It adds no arithmetic.

### 1.4 Reshape — join the indices, then split them

A reshape keeps the numbers in the same order and changes only where the rows end. An output index and an input index therefore refer to the same number exactly when they give the same position. This leads to a rule with two steps:

1. **Join** the output indices into one position.
2. **Split** that position into input indices.

For $X$, the reshape goes from 6 numbers to $2\times1\times3$. The multiplication reads it at $(i,0,k)$. The middle index is 0 because that axis has only one entry. Joining gives

$$
P=3i+3\times0+k=3i+k.
$$

The input has a single axis of length 6, so there is nothing to split and $P$ is the input index. It is also the position in memory. $W$ is read at $(0,k,j)$ in $1\times3\times8$, which gives $P=8k+j$.

When the input has several axes, division separates them. For an input of shape $3\times2$, position 5 is in row $5//2=2$ and column $5\bmod2=1$.

In general, let the output shape be $(s_1,\ldots,s_n)$ with indices $(r_1,\ldots,r_n)$, and the input shape $(d_1,\ldots,d_m)$. Then

$$
P=\sum_{a=1}^{n}r_a\prod_{b>a}s_b
$$

$$
\text{input index }a=\left(P\ //\prod_{b>a}d_b\right)\bmod d_a.
$$

Each product counts how many numbers lie between two neighbouring entries of that axis.

### 1.5 Expand, shrink and pad

**Expand** repeats a tensor along a new first axis. Every copy is the same, so the new index is dropped: $(r,s,t)\rightarrow(s,t)$.

**Shrink** keeps a window. To keep columns 1 and 2 of $X$, output column $c$ reads input column $c+1$.

**Pad** adds zeros around a tensor. With one column of zeros on the left of $X$, output column $c$ reads input column $c-1$. For $c=0$ that would be column $-1$, which doesn't exist. No arithmetic can fix this, because the zero isn't stored anywhere. The rule therefore returns an index together with a condition:

$$
(r,c)\ \longrightarrow\ \begin{cases}(r,\ c-1)&\text{if }c\ge1\\\text{invalid}&\text{otherwise}\end{cases}
$$

An invalid index means "don't read, use 0".

## Combine a chain of operations

:::{admonition} Question
:class: question

Each operation knows nothing about the others. How does a chain of them end as one short formula?
:::

### 2.1 Pass each result to the next rule

Every rule takes a list of indices and returns a list of indices, so the result of one rule can be passed straight to the next. $W$ goes through two operations on its way from memory to the multiplication: a reshape, then a permute. The compiler starts at the multiplication, so it applies the rule for the permute first and the rule for the reshape second.

$$
\begin{aligned}
(0,j,k)&\ \xrightarrow{\ \text{permute }[0\ 2\ 1]\ }\ (0,k,j)\\
&\ \xrightarrow{\ \text{reshape }24\rightarrow1\times3\times8\ }\ 8k+j
\end{aligned}
$$

After the last rule, no movement operation is left. The matrix multiplication has become three positions:

$$
Y[8i+j]=\sum_{k=0}^{2}X[3i+k]\;W[8k+j]
$$

Check the second output feature of token 1's key, at $i=1$, $j=5$. The sum reads positions 3, 4 and 5 of $X$, which hold 4, 5 and 6, and positions 5, 13 and 21 of $W$, which hold 3, $-2$ and 1. The result is $4\times3+5\times(-2)+6\times1=8$, written to position $8+5=13$ of $Y$.

### 2.2 When division remains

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

The formula is right, but it divides on every read. A later pass, `pm_split_ranges`, removes the division. It replaces $r$ with two ranges, $r=2u+v$, where $u$ takes the values 0, 1, 2 and $v$ takes 0 and 1. Then $r//2=u$ and $r\bmod2=v$, and the position becomes $3v+u$.

### 2.3 Use the size of a range to remove a remainder

The split step in section 1.4 always ends with a remainder. For $X$ it produces $(3i+k)\bmod6$, not $3i+k$. These give the same number for every $i$ and $k$, but the compiler has to prove that before it can drop the remainder.

The proof uses the size of each range. $i$ is at most 1 and $k$ is at most 2, so $3i+k$ is at most 5, and dividing by 6 changes nothing. {doc}`symbolic.py <symbolic>` explains this step in full, and also why $(3i+k)\bmod5$ would have to stay.

## Source code and implementation

### Complete source code

```{literalinclude} source/indexing.py
:language: python
```

### Turn output indices into input indices

:::{admonition} Question
:class: question

How can a tensor be reshaped, transposed or padded without moving any of its numbers?
:::

#### Where the function is called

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

#### 1.3 Permute — reorder the indices

```python
# codegen/indexing.py — apply_movement_op()
# The product, 2 x 8 x 3, permuted to 3 x 2 x 8.
# arg = (2, 0, 1), rngs = [k, i, j]
# argsort((2, 0, 1)) = (1, 2, 0)
# rngs[1], rngs[2], rngs[0] = [i, j, k]
case Ops.PERMUTE: return tuple(rngs[p] for p in argsort(arg))
```

**Why `argsort(arg)` and not `arg`?** `arg` answers "which input axis is output axis 0?". The rule needs the opposite: "which output axis is input axis 0?". `argsort()` reverses the direction.

For the permute on the product, `argsort((2, 0, 1))` is `(1, 2, 0)`, a different order from `(2, 0, 1)` itself. For the permute on $W$, `argsort((0, 2, 1))` is `(0, 2, 1)` again, because swapping two axes and swapping them back restores the order. A program that only ever swaps two axes would therefore hide the mistake. With `arg` used directly, the example still compiles and runs without an error. Token 0 comes out as `[3, 12, 3, 12, 3, 12, 3, 12]` and token 1 as eight zeros.

#### 1.4 Reshape — join the indices, then split them

The work is in `_apply_reshape()`. The example calls it three times: `[1]` for $Y$, `[2]` for $X$ and `[3]` for $W$. `p0` and `p1` stand for the ranges, for a reason explained below.

```python
# codegen/indexing.py — _apply_reshape()
@functools.cache
# [1] in_shape = (16,), out_shape = (2, 8),    urngs = [p0, p1]
# [2] in_shape = (6,),  out_shape = (2, 1, 3), urngs = [p0, 0, p1]
# [3] in_shape = (24,), out_shape = (1, 3, 8), urngs = [0, p0, p1]
def _apply_reshape(in_shape:tuple[sint, ...], out_shape:tuple[sint, ...], urngs:UOp) -> UOp:
  # JOIN. acc is the distance between neighbours on the current axis.
  acc:sint = 1
  axes_in:list[UOp] = []
  # Start with the last axis, where neighbours are 1 apart.
  # [2] (sz, r) = (3, p1), then (1, 0), then (2, p0).
  for sz,r in reversed(tuple(zip(out_shape, urngs.src))):
    # [1] 1 * p1, then 8 * p0.
    # [2] 1 * p1, then 3 * 0, then 3 * p0.
    # [3] 1 * p1, then 8 * p0, then 24 * 0.
    axes_in.append(acc*r)
    # [1] acc = 8, 16.  [2] acc = 3, 3, 6.  [3] acc = 8, 24, 24.
    acc *= sz
  # [1] 0 + 1 * p1 + 8 * p0
  # [2] 0 + 1 * p1 + 3 * 0 + 3 * p0
  # [3] 0 + 1 * p1 + 8 * p0 + 24 * 0
  combined_axes = UOp.const(0).usum(axes_in)
  # SPLIT. Each input has one axis here, so the loop runs once.
  axes_out:list[UOp] = []
  # [1] sz = 16.  [2] sz = 6.  [3] sz = 24.
  for sz in reversed(in_shape):
    # [2] (0 + 1 * p1 + 3 * 0 + 3 * p0) % 6
    axes_out.append(combined_axes % sz)
    # What is left belongs to the axes before this one.
    combined_axes //= sz
  # this simplify is doing a lot of heavy lifting. this is the replacement for the reshape view merging code
  # [1] [p0 * 8 + p1].  [2] [p0 * 3 + p1].  [3] [p0 * 8 + p1].
  axes = graph_rewrite(UOp.sink(*reversed(axes_out)), symbolic+pm_simplify_valid, name="reshape").src
  # Nothing is padded, so drop_and_clauses() returns each index unchanged.
  return UOp.sink(*(drop_and_clauses(a, sz) for a,sz in zip(axes, in_shape)))
```

The first loop is the join from section 1.4. `acc` holds the product $\prod_{b>a}s_b$, the distance between two neighbouring entries of the current axis. For $X$, of shape $2\times1\times3$, it is 1 for the last axis, 3 for the middle axis and still 3 for the first axis, because the middle axis has length 1.

These lines do no arithmetic on numbers. `acc*r` builds a small graph that says "multiply by 3", because `p0` has no value until the loop runs. `% sz` adds another node. This is why the result of the first loop looks so clumsy, with `3 * 0` and `1 * p1` still in it.

#### Rename the ranges first

`apply_movement_op()` doesn't pass the ranges on directly. It gives them temporary names, calls `_apply_reshape()`, then puts the original ranges back.

```python
# codegen/indexing.py — apply_movement_op()
case Ops.RESHAPE:
  # [2] rngs = [i, 0, k]
  sink = UOp.sink(*rngs).simplify() # NOTE: this applies any commutative flips to the rngs early
  # [1] {i: p0, j: p1}.  [2] {i: p0, k: p1}.  [3] {k: p0, j: p1}.
  subs = {r:r.replace(arg=(AxisType.PLACEHOLDER, i)) for i,r in enumerate(sink.ranges)}
  # [2] _apply_reshape returns [p0 * 3 + p1]. Restored: [i * 3 + k].
  return _apply_reshape(in_shape, arg, sink.substitute(subs)).substitute({v:k for k,v in subs.items()}).src
```

**Why rename them only to change them back?** `_apply_reshape()` has a cache: called twice with equal arguments, it returns the stored answer the second time. Every matrix multiplication creates new ranges. If those were passed in, no two calls would be equal and the cache would never help. After renaming, every reshape from 6 numbers to $2\times1\times3$ looks the same.

The saving shows when one program contains three products of the same shape, each with its own matrices. They need nine reshapes in total.

| | Calculated | Found in the cache |
|---|---|---|
| With renaming | 3 | 6 |
| Without renaming | 9 | 0 |

#### 1.5 Expand, shrink and pad

```python
# codegen/indexing.py — apply_movement_op()
# One new axis in front, arg = (2,). [r, s, t] becomes [s, t].
case Ops.EXPAND: return rngs[len(arg):]
```

```python
# codegen/indexing.py — apply_movement_op()
# Keep columns 1 and 2: arg = ((0, 2), (1, 2)), as (offset, size) per axis.
# Rows have offset 0, so r is unchanged. Columns become c + 1.
case Ops.SHRINK: return tuple(a if off == 0 else a+off for a,(off,_) in zip(rngs, arg))
```

```python
# codegen/indexing.py — apply_movement_op()
# One column of zeros on the left: arg = ((0, 2), (1, 4)), as (offset, new size) per axis.
case Ops.PAD:
  # Rows: size 2 stays 2 and the offset is 0, so r is unchanged.
  # Columns: c - 1, valid when c >= 1 and c < 3 + 1. c is below 4 anyway, so only c >= 1 is kept.
  return tuple(r if (sz == sh and off == 0) else (r-off).valid(graph_rewrite((r >= off) & (r < (sh+off)),
    symbolic+pm_simplify_valid, name="pad")) for r,sh,(off,sz) in zip(rngs, in_shape, arg))
```

`valid()` attaches the condition. It builds "if the condition holds, use this index, otherwise use `invalid`". Later, `gate_index()` in `rangeify.py` moves the condition from the index to the value that is read, where `invalid` becomes 0. Reading the padded $X$ gives `[[0, 1, 2, 3], [0, 4, 5, 6]]`.

### Combine a chain of operations

:::{admonition} Question
:class: question

Each operation knows nothing about the others. How does a chain of them end as one short formula?
:::

#### 2.1 Pass each result to the next rule

These are all five calls in the matrix multiplication, in the order they happen.

| Call | Operation | Input shape | Indices in | Indices out |
|---|---|---|---|---|
| 1 | `reshape [2 8]`, $Y$ | `(16,)` | $i,\ j$ | $8i+j$ |
| 2 | `permute [2 0 1]`, product | `(2, 8, 3)` | $k,\ i,\ j$ | $i,\ j,\ k$ |
| 3 | `reshape [2 1 3]`, $X$ | `(6,)` | $i,\ 0,\ k$ | $3i+k$ |
| 4 | `permute [0 2 1]`, $W$ | `(1, 3, 8)` | $0,\ j,\ k$ | $0,\ k,\ j$ |
| 5 | `reshape [1 3 8]`, $W$ | `(24,)` | $0,\ k,\ j$ | $8k+j$ |

The output of call 4 is the input of call 5. Between calls 2 and 3 the index passes through the multiplication. That is not a movement operation, so a different rule handles it: both inputs are read at the same $(i,j,k)$, except that an axis of length 1 is read at 0. $X$ has length 1 where $j$ is, so it doesn't use $j$. $W$ has length 1 where $i$ is, so it doesn't use $i$. In terms of the model: a token's features don't depend on which output is being calculated, and the weight is the same for every token.

The same formulas appear in the C that tinygrad prints for this example. `<<3` is a multiplication by 8.

```c
float val3 = (*(((float*)(val1))+((Lidx1*3)+Lidx0)));    // X[i*3 + k]
float val4 = (*(((float*)(val2))+((Lidx0<<3)+Lidx2)));   // W[k*8 + j]
```

#### 2.3 Use the size of a range to remove a remainder

One line of `_apply_reshape()` turns the clumsy graph into the short formula.

```python
# codegen/indexing.py — _apply_reshape()
# [2] Before: (0 + 1 * p1 + 3 * 0 + 3 * p0) % 6.  After: p0 * 3 + p1.
axes = graph_rewrite(UOp.sink(*reversed(axes_out)), symbolic+pm_simplify_valid, name="reshape").src
```

The rules are those of {doc}`symbolic.py <symbolic>`. `3 * 0` becomes 0, adding 0 does nothing and `1 * p1` becomes `p1`. That leaves `(p0 * 3 + p1) % 6`, whose bounds of 0 and 5 remove the remainder.

The authors' comment calls this "heavy lifting". Older versions of tinygrad had a separate class, `ShapeTracker`, to combine movement operations. Here ordinary algebra does that job.

#### Discard a check that another index already makes

`drop_and_clauses()` has work to do when an index already carries a condition, as it does when a pad and a reshape are chained. View $X$ as $2\times3\times1$, then add one row of zeros on top. The padded tensor has three rows, $r=0,1,2$. Row 0 is new, so the row index is valid only when $r\ge1$.

The reshape joins all the indices before splitting them. The condition on the row therefore ends up on the column index too. `[1]` is the call for the row and `[2]` is the call for the column.

```python
# codegen/indexing.py — drop_and_clauses()
# [1] axis = r - 1 if r >= 1, otherwise invalid.  sz = 2
# [2] axis = c     if r >= 1, otherwise invalid.  sz = 3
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
