# The full trace: one projection, from tensor to C

:::{admonition} Overview
:class: overview

- The product $Y=XW$ of two tokens and the packed QKV weight, with optimisations off.
- The graph after each step that changes it. The comment above each line shows its value while the program works out one output, $Y_{1,5}=8$.
- The numbers 4, 5, 6 and 3, −2, 1 go in at the first step and are still there in the last. Only the instructions around them change.
:::

The preceding chapters explain why each step exists. This one shows what the steps do to one program. Each heading links to the chapter that explains it.

## The program

:::{admonition} Question
:class: question

What happens to one line of tensor code on its way to a finished kernel?
:::

```python
# Inference script
X = Tensor([[1., 2, 3], [4, 5, 6]]).realize()
W = Tensor([[1., 0, 2, -1, 0, 3, 1, 2], [0, 1, -1, 2, 1, -2, 3, -2], [2, 1, 0, 1, -1, 1, 2, 0]]).realize()
Y = X @ W
Y.tolist()
```

`realize()` puts $X$ and $W$ into memory first, so the trace contains only the product. It was recorded with `NOOPT=1`.

We follow the output in row 1 and column 5:

$$
Y_{1,5}=4\times3+5\times(-2)+6\times1=12-10+6=8
$$

So $i=1$ and $j=5$ in every step below, and $k$ takes the values 0, 1 and 2.

### How to read a line

```ini
# 3+0, 3+1, 3+2 = 3, 4, 5
%9 = add %7 %8
```

`%9` is the name of this result. `add` is the operation, and `%7` and `%8` are the lines it uses. The `#` line above it is the same instruction with its numbers filled in. An instruction with three values runs three times, once for each $k$.

If you have read a kernel, you know most of these operations already. They have different names here:

| In the graph | In a kernel |
|---|---|
| `range 8` | a loop, or a grid of threads |
| `mul` and `add` on ranges, then `index` | working out an address, such as `sA + qidx*BK*BM` |
| `param` | an argument of the kernel |
| `buffer ... addrspace=REG` | a variable in registers, such as the accumulator |
| `load` and `store` | reading and writing memory |
| `call` | launching the kernel |

### The steps

The compiler ran 64 named passes on this program, and 31 of them changed something. These ten steps contain every change to the program itself. The {ref}`last table <all-changes>` lists all 31. In the listings, data types and devices are left out where they don't change, and the comments are added.

| Step | Pass | Nodes shown |
|---|---|---|
| 1 | tensor operations | 16 |
| 2 | `earliest rewrites` | 13 |
| 3 | `add ranges` | 20 |
| 4 | `push ranges` | 21 |
| 5 | `split kernels` | 26 |
| 6 | `remove reduces` | 29 |
| 7 | `add local buffers`, `add loads` | 34 |
| 8 | six small passes, then `add control flow` | 42 |
| 9 | `pack args` | 51 |
| 10 | `linearize/render` | the C |

The graph grows at almost every step. The first says *what* to calculate in a few large operations. The last says *how*, in many small ones.

**Every graph gives the same answer.** Each one was also run on its own by a small separate program, and all of them return the same 16 numbers. That is the rule every pass has to follow: change the form, keep the result.

## 1. The tensor graph

`X @ W` was split into reshapes, a permute, a multiplication and a sum when Python ran the line. {doc}`ops.py <uop>` describes the nodes.

There are no loops yet, so each line stands for a whole table of numbers. The comments show the part of the table that $Y_{1,5}$ needs.

```ini
# memory for Y: 16 numbers
%0 = extern 16 slot=0
# Y as 2 rows of 8
%1 = reshape %0 [2 8]
# memory for X: 1, 2, 3, 4, 5, 6
%2 = extern 6 slot=1
# 2 rows of 3
# row 1 = 4, 5, 6
%3 = reshape %2 [2 3]
# 2 x 1 x 3: room for j
# row 1 = 4, 5, 6
%4 = reshape %3 [2 1 3]
# memory for W: 24 numbers
%5 = extern 24 slot=2
# 3 rows of 8
# column 5 = 3, -2, 1
%6 = reshape %5 [3 8]
# 1 x 3 x 8: room for i
# column 5 = 3, -2, 1
%7 = reshape %6 [1 3 8]
# 1 x 8 x 3
# row 5 = 3, -2, 1
%8 = permute %7 [0 2 1]
# 2 x 8 x 3
# at 1, 5: 4*3, 5*-2, 6*1 = 12,
# -10, 6
%9 = mul %4 %8
# 3 x 2 x 8: k first
# the same 12, -10, 6
%10 = permute %9 [2 0 1]
# 2 x 8
# at 1, 5: 12 - 10 + 6 = 8
%11 = reduce %10 op=add pop=1
# write the sums into Y
%12 = store %1 %11
# Y, once it has been written
%13 = after %0 %12
# seen as 2 rows of 8
%14 = reshape %13 [2 8]
%15 = sink %14
```

An `extern` is a block of memory that comes from outside this program.

**What the reshapes are for.** `mul` can only multiply tables that line up. $X$ has the axes $i,k$ and $W$ has $k,j$. After lines `%4` and `%8`, both have the axes $i,j,k$, with length 1 where they don't depend on one of them. So `%9` holds all $2\times8\times3=48$ products, and three of them are ours: 12, −10 and 6.

## 2. Earliest rewrites

Two reshapes in a row are one reshape. $X$ goes straight from 6 numbers to $2\times1\times3$, and $W$ from 24 to $1\times3\times8$.

```ini
# memory for Y
%0 = extern 16 slot=0
# Y as 2 rows of 8
%1 = reshape %0 [2 8]
# memory for X: 1, 2, 3, 4, 5, 6
%2 = extern 6 slot=1
# was two reshapes
# row 1 = 4, 5, 6
%3 = reshape %2 [2 1 3]
# memory for W
%4 = extern 24 slot=2
# was two reshapes
# column 5 = 3, -2, 1
%5 = reshape %4 [1 3 8]
# row 5 = 3, -2, 1
%6 = permute %5 [0 2 1]
# at 1, 5: 4*3, 5*-2, 6*1 = 12,
# -10, 6
%7 = mul %3 %6
# k first
# the same 12, -10, 6
%8 = permute %7 [2 0 1]
# at 1, 5: 12 - 10 + 6 = 8
%9 = reduce %8 op=add pop=1
# write the sums into Y
%10 = store %1 %9
# Y, once it has been written
%11 = after %0 %10
%12 = sink %11
```

The values are the same as before. Nothing was calculated differently, there are only fewer lines.

**The code behind this step.** {doc}`The engine, line by line <engine>` follows the two reshapes of $X$ through tinygrad's code while they are joined.

## 3. Add ranges

{doc}`rangeify.py <rangeify>` creates one range for each axis that is written, and one for the sum. From here on, $i$, $j$ and $k$ exist.

```ini
# memory for Y
%0 = extern 16 slot=0
# Y as 2 rows of 8
%1 = reshape %0 [2 8]
# i = 1
%2 = range 2
# j = 5
%3 = range 8
# the place Y[1, 5]
%4 = index %1 %2 %3
# memory for X
%5 = extern 6 slot=1
# row 1 = 4, 5, 6
%6 = reshape %5 [2 1 3]
# memory for W
%7 = extern 24 slot=2
# column 5 = 3, -2, 1
%8 = reshape %7 [1 3 8]
# row 5 = 3, -2, 1
%9 = permute %8 [0 2 1]
# at 1, 5: 12, -10, 6
%10 = mul %6 %9
# k first
# the same 12, -10, 6
%11 = permute %10 [2 0 1]
# k = 0, 1, 2
%12 = range 3
# the whole 2 x 8 table for one k
%13 = index %11 %12
# the 2 x 8 table of sums
%14 = reduce %13 %12 op=add
# pick the sum at 1, 5 = 8
%15 = index %14 %2 %3
# Y[1, 5] = 8
%16 = store %4 %15
# close the loops over i and j
%17 = end %16 %2 %3
# Y, once it has been written
%18 = after %0 %17
%19 = sink %18
```

There are two groups of indices now, `[k]` and `[i, j]`, both far from memory. Line `%15` says "the sum at 1, 5", but nothing says yet which numbers of $X$ and $W$ that needs.

## 4. Push ranges

Each index moves down through the operations. {doc}`indexing.py <indexing>` converts it at every reshape and permute.

Here is one trip in full, for $k=2$. Read it from top to bottom. The index changes at each operation, and the number it points at doesn't.

| Now at | Index | Number | Why the index changed |
|---|---|---|---|
| `%11`, the permuted product, $3\times2\times8$ | $[2, 1, 5]$ | 6 | $k$, then $i$ and $j$ |
| `%10`, the product, $2\times8\times3$ | $[1, 5, 2]$ | 6 | the permute is undone: $k$ goes last |

The product needs one number from each side, so the trip splits in two. First the $W$ side:

| Now at | Index | Number | Why the index changed |
|---|---|---|---|
| `%9`, after the permute, $1\times8\times3$ | $[0, 5, 2]$ | 1 | an axis of length 1 only has position 0 |
| `%8`, before the permute, $1\times3\times8$ | $[0, 2, 5]$ | 1 | the last two axes swap back |
| `%7`, memory, 24 numbers | $2\times8+5=21$ | 1 | 2 full rows of 8, then 5 more |

And the $X$ side:

| Now at | Index | Number | Why the index changed |
|---|---|---|---|
| `%6`, after the reshape, $2\times1\times3$ | $[1, 0, 2]$ | 6 | an axis of length 1 only has position 0 |
| `%5`, memory, 6 numbers | $1\times3+2=5$ | 6 | 1 full row of 3, then 2 more |

So this product is $X_5\times W_{21}=6\times1=6$. The compiler does this once, with the names $i$, $j$ and $k$ in place of the numbers, and the same formulas then serve all 48 products:

```ini
# memory for Y
%0 = extern 16 slot=0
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
# memory for X
%6 = extern 6 slot=1
# 1*3 = 3
%7 = mul %1 3
# k = 0, 1, 2
%8 = range 3
# 3+0, 3+1, 3+2 = 3, 4, 5
%9 = add %7 %8
# X[3], X[4], X[5] = 4, 5, 6
%10 = index %6 %9
# memory for W
%11 = extern 24 slot=2
# 0*8, 1*8, 2*8 = 0, 8, 16
%12 = mul %8 8
# 0+5, 8+5, 16+5 = 5, 13, 21
%13 = add %12 %3
# W[5], W[13], W[21] = 3, -2, 1
%14 = index %11 %13
# 4*3, 5*-2, 6*1 = 12, -10, 6
%15 = mul %10 %14
# 12 - 10 + 6 = 8
%16 = reduce %15 %8 op=add
# Y[13] = 8
%17 = store %5 %16
# close the loops over i and j
%18 = end %17 %1 %3
# Y, once it has been written
%19 = after %0 %18
%20 = sink %19
```

**All reshapes and permutes are gone.** What is left is three positions, one multiplication and one sum.

## 5. Split kernels

The part up to the store becomes a function. The memory is passed to it as arguments.

```ini
# memory for Y
%0 = extern 16 slot=0
# argument 0: Y
%1 = param 16 slot=0
# i = 1
%2 = range 2
# 1*8 = 8
%3 = mul %2 8
# j = 5
%4 = range 8
# 8+5 = 13
%5 = add %3 %4
# the place Y[13]
%6 = index %1 %5
# argument 1: X
%7 = param 6 slot=1
# 1*3 = 3
%8 = mul %2 3
# k = 0, 1, 2
%9 = range 3
# 3+0, 3+1, 3+2 = 3, 4, 5
%10 = add %8 %9
# X[3], X[4], X[5] = 4, 5, 6
%11 = index %7 %10
# argument 2: W
%12 = param 24 slot=2
# 0*8, 1*8, 2*8 = 0, 8, 16
%13 = mul %9 8
# 0+5, 8+5, 16+5 = 5, 13, 21
%14 = add %13 %4
# W[5], W[13], W[21] = 3, -2, 1
%15 = index %12 %14
# 4*3, 5*-2, 6*1 = 12, -10, 6
%16 = mul %11 %15
# 12 - 10 + 6 = 8
%17 = reduce %16 %9 op=add
# Y[13] = 8
%18 = store %6 %17
# close the loops over i and j
%19 = end %18 %2 %4
%20 = sink %19
# memory for X
%21 = extern 6 slot=1
# memory for W
%22 = extern 24 slot=2
# run the function with Y, X and
# W
%23 = call %20 %0 %21 %22
# Y, once it has been written
%24 = after %0 %23
%25 = sink %24
```

Every value is the same as in step 4. What is new is the border around lines `%1` to `%20`: this is the kernel, and `%23` launches it. From here on, only the function is shown.

### Tried and thrown away

Before it goes on, the compiler tests an idea: could the loops over $i$ and $j$ be one loop of 16? For our output, the single number would be 13.

```ini
...
# one loop for i and j = 13
%1 = range 16
# the place Y[13]
%2 = index %0 %1
...
# 13//8 = 1
%4 = div %1 8
# 1*3 = 3
%5 = mul %4 3
...
# 3+0, 3+1, 3+2 = 3, 4, 5
%7 = add %5 %6
# X[3], X[4], X[5] = 4, 5, 6
%8 = index %3 %7
...
# 13%8 = 5
%11 = mod %1 8
# 0+5, 8+5, 16+5 = 5, 13, 21
%12 = add %10 %11
# W[5], W[13], W[21] = 3, -2, 1
%13 = index %9 %12
...
```

The answer would still be 8. But $i$ and $j$ now have to be recovered with a division and a remainder, so `merge_ranges()` drops this copy and keeps the two loops. It accepts a merge only if the simplified result no longer needs either of them.

## 6. Remove reduces

{doc}`The sum <lowering>` becomes a running total: reset, add in a loop, read. The one line `reduce` becomes a place for the total (`%6`), a reset (`%9`), an addition and a store inside the loop (`%21` and `%22`), the end of that loop (`%23`) and a final read (`%25`).

```ini
# argument 0: Y
%0 = param 16 slot=0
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
# room for one number: the total
%6 = alloc 1 slot=0 addrspace=REG
# the total, as one number
%7 = reshape %6 []
# the total, inside i and j
%8 = after %7 %1 %3
# total = 0
%9 = store %8 0.0
# k = 0, 1, 2
%10 = range 3
# the total, inside the k loop
%11 = after %7 %9 %10
# argument 1: X
%12 = param 6 slot=1
# 1*3 = 3
%13 = mul %1 3
# 3+0, 3+1, 3+2 = 3, 4, 5
%14 = add %13 %10
# X[3], X[4], X[5] = 4, 5, 6
%15 = index %12 %14
# argument 2: W
%16 = param 24 slot=2
# 0*8, 1*8, 2*8 = 0, 8, 16
%17 = mul %10 8
# 0+5, 8+5, 16+5 = 5, 13, 21
%18 = add %17 %3
# W[5], W[13], W[21] = 3, -2, 1
%19 = index %16 %18
# 4*3, 5*-2, 6*1 = 12, -10, 6
%20 = mul %15 %19
# 0+12, 12-10, 2+6 = 12, 2, 8
%21 = add %11 %20
# total = 12, 2, 8
%22 = store %11 %21
# close the loop over k
%23 = end %22 %10
# the total, after the k loop
%24 = after %7 %23
# the final total: 8
%25 = load %24
# Y[13] = 8
%26 = store %5 %25
# close the loops over i and j
%27 = end %26 %1 %3
%28 = sink %27
```

**`after` keeps the order.** The total is one place in registers that is written four times: first 0, then 12, 2 and 8. A graph has no first and last line, so `after` has to say which version is meant: `%8` before the loop, `%11` inside it and `%24` when it is done.

## 7. Add loads

Two passes. `add local buffers` gives the total a real buffer in registers in place of `alloc`:

```ini
# before: room for one number:
# the total
%6 = alloc 1 slot=0 addrspace=REG
# the total, as one number
%7 = reshape %6 []
# the total, inside i and j
%8 = after %7 %1 %3
# after: room for one number: the
# total
%6 = buffer 1 slot=1 addrspace=REG
# the total, inside i and j
%7 = after %6 %1 %3
# the total, as one number
%8 = reshape %7 []
```

Then each place in memory whose number is needed gets a {doc}`load <lowering>`. Until now, `X[3]` meant both the place and the number in it. From here on they are separate lines.

```ini
# argument 0: Y
%0 = param 16 slot=0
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
# room for one number: the total
%6 = buffer 1 slot=1 addrspace=REG
# the total, inside i and j
%7 = after %6 %1 %3
# the total, as one number
%8 = reshape %7 []
# total = 0
%9 = store %8 0.0
# k = 0, 1, 2
%10 = range 3
# the total, inside the k loop
%11 = after %6 %9 %10
# the total, as one number
%12 = reshape %11 []
# the total so far: 0, 12, 2
%13 = load %12
# argument 1: X
%14 = param 6 slot=1
# 1*3 = 3
%15 = mul %1 3
# 3+0, 3+1, 3+2 = 3, 4, 5
%16 = add %15 %10
# the places X[3], X[4], X[5]
%17 = index %14 %16
# read X: 4, 5, 6
%18 = load %17
# argument 2: W
%19 = param 24 slot=2
# 0*8, 1*8, 2*8 = 0, 8, 16
%20 = mul %10 8
# 0+5, 8+5, 16+5 = 5, 13, 21
%21 = add %20 %3
# the places W[5], W[13], W[21]
%22 = index %19 %21
# read W: 3, -2, 1
%23 = load %22
# 4*3, 5*-2, 6*1 = 12, -10, 6
%24 = mul %18 %23
# 0+12, 12-10, 2+6 = 12, 2, 8
%25 = add %13 %24
# total = 12, 2, 8
%26 = store %12 %25
# close the loop over k
%27 = end %26 %10
# the total, after the k loop
%28 = after %6 %27
# the total, as one number
%29 = reshape %28 []
# the final total: 8
%30 = load %29
# Y[13] = 8
%31 = store %5 %30
# close the loops over i and j
%32 = end %31 %1 %3
%33 = sink %32
```

## 8. The passes before the list

Six small passes change details, and a seventh fixes the order of the loops. None of them changes a value.

**`devectorize2`.** The total is reached with a position, like all other memory. It has only one, 0.

```ini
# before: the total, as one
# number
%8 = reshape %7 []
# after: the total
%8 = index %7 0
```

**`extra symbolic`.** Decimal constants get a size.

```ini
# before: total = 0
%9 = store %8 0.0
# after: 0.0, stored in 32 bits
%9 = cast 0.0
# total = 0
%10 = store %8 %9
```

**`lower all index dtypes`.** Whole numbers get a size too, 32 bits (`dtype=i32`, left out here).

```ini
# before: i = 1
%1 = range 2
# after: 2, stored in 32 bits
%1 = cast 2
# i = 1
%2 = range %1
```

**`late decompositions`.** Multiplying by 8 becomes a shift by 3 bits, because $8=2^3$. The compiler leaves $i\times3$ alone, since 3 is not a power of 2.

```ini
# before: 1*8 = 8
%3 = mul %2 8
# 0*8, 1*8, 2*8 = 0, 8, 16
%25 = mul %15 8
# after: 1<<3 = 8
%3 = shl %2 3
# 0<<3, 1<<3, 2<<3 = 0, 8, 16
%25 = shl %15 3
```

**`final rewrite`.** Each loop gets its own end, the inner one first.

```ini
# before: close the loops over i
# and j
%37 = end %36 %2 %5
# after: close the loop over j
%37 = end %36 %5
# close the loop over i
%38 = end %37 %2
```

**`cast consts`.** The remaining bare constants become lines of their own.

```ini
# before: 1<<3 = 8
%3 = shl %2 3
# after: 3, stored in 32 bits
%3 = cast 3
# 1<<3 = 8
%4 = shl %2 %3
```

**`add control flow`.** {doc}`add_control_flow() <linearizer>` states which loop goes inside which. It does this by making the size of a loop wait for the loop around it, in lines `%6` and `%16`. The whole graph is now:

```ini
# argument 0: Y
%0 = param 16 slot=0
# 2, stored in 32 bits
%1 = cast 2
# i = 1
%2 = range %1
# 3, stored in 32 bits
%3 = cast 3
# 1<<3 = 8
%4 = shl %2 %3
# 8, stored in 32 bits
%5 = cast 8
# 8, but only once i is open
%6 = after %5 %2
# j = 5
%7 = range %6
# 8+5 = 13
%8 = add %4 %7
# the place Y[13]
%9 = index %0 %8
# room for one number: the total
%10 = buffer 1 slot=1 addrspace=REG
# the total, inside i and j
%11 = after %10 %2 %7
# 0, stored in 32 bits
%12 = cast 0
# the total
%13 = index %11 %12
# 0.0, stored in 32 bits
%14 = cast 0.0
# total = 0
%15 = store %13 %14
# 3, but only once j is open
%16 = after %3 %7
# k = 0, 1, 2
%17 = range %16
# the total, inside the k loop
%18 = after %10 %15 %17
# the total
%19 = index %18 %12
# the total so far: 0, 12, 2
%20 = load %19
# argument 1: X
%21 = param 6 slot=1
# 1*3 = 3
%22 = mul %2 %3
# 3+0, 3+1, 3+2 = 3, 4, 5
%23 = add %22 %17
# the places X[3], X[4], X[5]
%24 = index %21 %23
# read X: 4, 5, 6
%25 = load %24
# argument 2: W
%26 = param 24 slot=2
# 0<<3, 1<<3, 2<<3 = 0, 8, 16
%27 = shl %17 %3
# 0+5, 8+5, 16+5 = 5, 13, 21
%28 = add %27 %7
# the places W[5], W[13], W[21]
%29 = index %26 %28
# read W: 3, -2, 1
%30 = load %29
# 4*3, 5*-2, 6*1 = 12, -10, 6
%31 = mul %25 %30
# 0+12, 12-10, 2+6 = 12, 2, 8
%32 = add %20 %31
# total = 12, 2, 8
%33 = store %19 %32
# close the loop over k
%34 = end %33 %17
# the total, after the k loop
%35 = after %10 %34
# the total
%36 = index %35 %12
# the final total: 8
%37 = load %36
# Y[13] = 8
%38 = store %9 %37
# close the loop over j
%39 = end %38 %7
# close the loop over i
%40 = end %39 %2
%41 = sink %40
```

## 9. Pack the arguments

The kernel receives one block of 24 bytes that holds three addresses of 8 bytes each. `pack_args()` adds the lines that read them. The addresses themselves are not in the graph. They are filled in when the kernel is launched, so the same kernel can be used again with other memory.

```ini
# three addresses, 8 bytes each
%0 = param 24 slot=0 name=args
# the same bytes, as three
# addresses
%1 = bitcast %0
# 0, stored in 32 bits
%2 = cast 0
# the place of address 0
%3 = index %1 %2
# address 0: where Y is
%4 = load %3
# argument 0: Y, at that address
%5 = refparam 16 %4 slot=0
...
# 1, stored in 32 bits
%25 = cast 1
# the place of address 1
%26 = index %1 %25
# address 1: where X is
%27 = load %26
# argument 1: X, at that address
%28 = refparam 6 %27 slot=1
...
# the place of address 2
%33 = index %1 %6
# address 2: where W is
%34 = load %33
# argument 2: W, at that address
%35 = refparam 24 %34 slot=2
...
```

The rest of the graph is unchanged.

## 10. The list and the C

{doc}`linearize() <linearizer>` puts the nodes in order, and {doc}`the renderer <cstyle>` prints them.

```c
void r_2_8_3(unsigned char* restrict args_24) {
  float buf0[1];
  unsigned long val0 = (*(((unsigned long*)(args_24))+0));
  unsigned long val1 = (*(((unsigned long*)(args_24))+1));
  unsigned long val2 = (*(((unsigned long*)(args_24))+2));
  for (int Lidx1 = 0; Lidx1 < 2; Lidx1++) {
    for (int Lidx2 = 0; Lidx2 < 8; Lidx2++) {
      *(buf0+0) = 0.0f;
      for (int Lidx0 = 0; Lidx0 < 3; Lidx0++) {
        float val3 = (*(((float*)(val1))+((Lidx1*3)+Lidx0)));
        float val4 = (*(((float*)(val2))+((Lidx0<<3)+Lidx2)));
        *(buf0+0) = ((*(buf0+0))+(val3*val4));
      }
      *(((float*)(val0))+((Lidx1<<3)+Lidx2)) = (*(buf0+0));
    }
  }
}
```

This is the same C with better names and the values for $Y_{1,5}$:

```c
// Simplified: names changed,
// addresses left out
// i = 1
for (int i = 0; i < 2; i++) {
  // j = 5
  for (int j = 0; j < 8; j++) {
    // total = 0
    total = 0.0f;
    // k = 0, 1, 2
    for (int k = 0; k < 3; k++) {
      // X[3], X[4], X[5] = 4, 5, 6
      float a = X[i*3 + k];
      // W[5], W[13], W[21] = 3, -2, 1
      float b = W[(k<<3) + j];
      // 0+12, 12-10, 2+6 = 12, 2, 8
      total = total + a*b;
    }
    // Y[13] = 8
    Y[(i<<3) + j] = total;
  }
}
```

**Where each line came from.** Every part of the C was added by one of the steps above.

| In the C | Added in step |
|---|---|
| the multiplication | 1 |
| the three loops | 3 |
| the positions `i*3 + k`, `k*8 + j` and `i*8 + j` | 4 |
| the function and its arguments | 5 |
| the total: reset, add, use at the end | 6 |
| reading `a` and `b` as separate lines | 7 |
| `<<3`, and which loop is inside which | 8 |
| `args_24`, `val0`, `val1` and `val2` | 9 |

## The kernel runs

:::{admonition} Question
:class: question

What are the values in each line when the kernel calculates $Y_{1,5}$?
:::

At that moment `Lidx1` is 1 and `Lidx2` is 5. The total is set to 0, and the inner loop runs three times.

| `Lidx0` | Position in $X$ | `val3` | Position in $W$ | `val4` | Product | `buf0` after |
|---|---|---|---|---|---|---|
| 0 | $1\times3+0=3$ | 4 | $0\times8+5=5$ | 3 | 12 | 12 |
| 1 | $1\times3+1=4$ | 5 | $1\times8+5=13$ | −2 | −10 | 2 |
| 2 | $1\times3+2=5$ | 6 | $2\times8+5=21$ | 1 | 6 | 8 |

The last line writes 8 to position $1\times8+5=13$. The other 15 outputs are calculated the same way, and `Y.tolist()` returns

```text
[[ 7,  5,  0,  6, -1,  2, 13, -2],
 [16, 11,  3, 12, -1,  8, 31, -2]]
```

With optimisations on, the graph is the same up to step 5. {doc}`postrange.py <postrange>` then writes out the loop over $k$, so there is no running total to reset or read.

(all-changes)=
## All 31 changes

"A copy" means that the pass worked on a small copy to test something, and the program itself stayed as it was.

| Pass | What it did here | Step |
|---|---|---|
| `drop after` | found the memory that will hold $Y$ | before 1 |
| `substitute bufferize` | made `Y` in Python point at that memory | before 1 |
| `export` | named the three blocks of memory `slot=0`, `1` and `2` | before 1 |
| `inline calls` | made the last lines refer to memory directly | 1 |
| `earliest rewrites` | joined pairs of reshapes | 2 |
| `add ranges` | added $i$, $j$ and $k$ | 3 |
| `reshape`, three times | converted one index each, for $Y$, $X$ and $W$ | 4 |
| `push ranges` | moved the indices down to memory | 4 |
| `reduce_collapse` | tested whether the sum can be worked out without a loop. It can't | a copy |
| `kernel` | replaced the memory with arguments | 5 |
| `split kernels` | made the function and its call | 5 |
| `schedule to linear`, `resolve linear call` | put the calls in a list. There is one | 5 |
| `reduce_collapse` | the same test again, inside the function | a copy |
| `check_merge` | tested one loop of 16 | 5, a copy |
| `remove reduces` | made the running total | 6 |
| `add local buffers` | gave the total a buffer | 7 |
| `expand broadcast / add loads` | added the reads | 7 |
| `devectorize2` | reached the total by position | 8 |
| `extra symbolic` | gave decimal constants a size | 8 |
| `lower all index dtypes` | gave whole numbers a size | 8 |
| `late decompositions` | turned the multiplications by 8 into shifts | 8 |
| `final rewrite` | gave each loop its own end | 8 |
| `cast consts` | made constants lines of their own | 8 |
| `add control flow` | fixed which loop is inside which | 8 |
| `pack args` | read the three addresses | 9 |
| `linearize/render` | made the list, the C and the compiled program | 10 |
| `precompile kernels` | put the compiled program into the call | after 10 |
| `link` | put the real memory back in place of the three slots | after 10 |

The other 33 passes found nothing to change. Many of them are for things this program doesn't have, such as images, several devices or GPU threads.
