# Trace 1: one projection, from tensor to C

:::{admonition} Overview
:class: overview

- The product $Y=XW$ of two tokens and the packed QKV weight, with optimisations off.
- The whole graph after each pass that matters, and what the pass changed.
- At the end, the values of the kernel for one output, $Y_{1,5}=8$.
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

The compiler ran 64 named passes on this program, and 31 of them changed the graph. These nine steps do the real work. In the listings, data types and devices are left out where they don't change, and the comments are added.

| Step | Pass | Nodes shown |
|---|---|---|
| 1 | tensor operations | 16 |
| 2 | `earliest rewrites` | 13 |
| 3 | `add ranges` | 20 |
| 4 | `push ranges` | 21 |
| 5 | `split kernels` | 26 |
| 6 | `remove reduces` | 29 |
| 7 | `add loads` | 34 |
| 8 | `add control flow` | 42 |
| 9 | `linearize/render` | the C |

The graph grows at almost every step. The first says *what* to calculate in a few large operations. The last says *how*, in many small ones.

## 1. The tensor graph

`X @ W` was split into reshapes, a permute, a multiplication and a sum when Python ran the line. {doc}`ops.py <uop>` describes the nodes.

```text
%0 = extern 16 slot=0          # memory for Y
%1 = reshape %0 [2 8]
%2 = extern 6 slot=1           # memory for X
%3 = reshape %2 [2 3]
%4 = reshape %3 [2 1 3]        # 2 x 1 x 3: room for j
%5 = extern 24 slot=2          # memory for W
%6 = reshape %5 [3 8]
%7 = reshape %6 [1 3 8]        # 1 x 3 x 8: room for i
%8 = permute %7 [0 2 1]        # 1 x 8 x 3
%9 = mul %4 %8                 # 2 x 8 x 3
%10 = permute %9 [2 0 1]       # 3 x 2 x 8: k first
%11 = reduce %10 op=add pop=1  # 2 x 8
%12 = store %1 %11             # write the sum into Y
%13 = after %0 %12
%14 = reshape %13 [2 8]
%15 = sink %14
```

An `extern` is a block of memory that comes from outside this program.

## 2. Earliest rewrites

Two reshapes in a row are one reshape. $X$ goes straight from 6 numbers to $2\times1\times3$, and $W$ from 24 to $1\times3\times8$.

```text
%0 = extern 16 slot=0
%1 = reshape %0 [2 8]
%2 = extern 6 slot=1
%3 = reshape %2 [2 1 3]  # was two reshapes
%4 = extern 24 slot=2
%5 = reshape %4 [1 3 8]  # was two reshapes
%6 = permute %5 [0 2 1]
%7 = mul %3 %6
%8 = permute %7 [2 0 1]
%9 = reduce %8 op=add pop=1
%10 = store %1 %9
%11 = after %0 %10
%12 = sink %11
```

## 3. Add ranges

{doc}`rangeify.py <rangeify>` creates one range for each axis that is written, and one for the sum.

```text
%0 = extern 16 slot=0
%1 = reshape %0 [2 8]
%2 = range 2                 # i
%3 = range 8                 # j
%4 = index %1 %2 %3          # Y[i, j]
%5 = extern 6 slot=1
%6 = reshape %5 [2 1 3]
%7 = extern 24 slot=2
%8 = reshape %7 [1 3 8]
%9 = permute %8 [0 2 1]
%10 = mul %6 %9
%11 = permute %10 [2 0 1]
%12 = range 3                # k
%13 = index %11 %12          # the permuted product at k
%14 = reduce %13 %12 op=add  # add over k
%15 = index %14 %2 %3        # the sum at i, j
%16 = store %4 %15
%17 = end %16 %2 %3          # end the loops over i and j
%18 = after %0 %17
%19 = sink %18
```

There are two groups of indices now, `[k]` and `[i, j]`, both far from memory.

## 4. Push ranges

Each index moves down through the operations. {doc}`indexing.py <indexing>` converts it at every reshape and permute.

```text
%0 = extern 16 slot=0
%1 = range 2                # i
%2 = mul %1 8
%3 = range 8                # j
%4 = add %2 %3              # i*8 + j
%5 = index %0 %4            # Y[i*8 + j]
%6 = extern 6 slot=1
%7 = mul %1 3
%8 = range 3                # k
%9 = add %7 %8              # i*3 + k
%10 = index %6 %9           # X[i*3 + k]
%11 = extern 24 slot=2
%12 = mul %8 8
%13 = add %12 %3            # k*8 + j
%14 = index %11 %13         # W[k*8 + j]
%15 = mul %10 %14           # one product
%16 = reduce %15 %8 op=add  # add over k
%17 = store %5 %16
%18 = end %17 %1 %3
%19 = after %0 %18
%20 = sink %19
```

**All reshapes and permutes are gone.** What is left is three positions, one multiplication and one sum.

## 5. Split kernels

The part up to the store becomes a function. The memory is passed to it as arguments.

```text
%0 = extern 16 slot=0      # memory for Y
%1 = param 16 slot=0       # argument 0
%2 = range 2
%3 = mul %2 8
%4 = range 8
%5 = add %3 %4
%6 = index %1 %5
%7 = param 6 slot=1        # argument 1
%8 = mul %2 3
%9 = range 3
%10 = add %8 %9
%11 = index %7 %10
%12 = param 24 slot=2      # argument 2
%13 = mul %9 8
%14 = add %13 %4
%15 = index %12 %14
%16 = mul %11 %15
%17 = reduce %16 %9 op=add
%18 = store %6 %17
%19 = end %18 %2 %4
%20 = sink %19             # end of the function
%21 = extern 6 slot=1      # memory for X
%22 = extern 24 slot=2     # memory for W
%23 = call %20 %0 %21 %22  # call the function with Y, X, W
%24 = after %0 %23
%25 = sink %24
```

From here on, only the function is shown.

## 6. Remove reduces

{doc}`The sum <lowering>` becomes a running total: reset, add in a loop, read.

```text
%0 = param 16 slot=0
%1 = range 2
%2 = mul %1 8
%3 = range 8
%4 = add %2 %3
%5 = index %0 %4
%6 = alloc 1 slot=0 addrspace=REG  # room for one number
%7 = reshape %6 []                 # the total
%8 = after %7 %1 %3                # inside i and j
%9 = store %8 0.0                  # total = 0
%10 = range 3                      # k
%11 = after %7 %9 %10              # after the reset, inside k
%12 = param 6 slot=1
%13 = mul %1 3
%14 = add %13 %10
%15 = index %12 %14
%16 = param 24 slot=2
%17 = mul %10 8
%18 = add %17 %3
%19 = index %16 %18
%20 = mul %15 %19                  # one product
%21 = add %11 %20                  # total + product
%22 = store %11 %21                # total = total + product
%23 = end %22 %10                  # end the loop over k
%24 = after %7 %23                 # after that loop
%25 = load %24                     # read the total
%26 = store %5 %25                 # write Y
%27 = end %26 %1 %3
%28 = sink %27
```

## 7. Add loads

Each place in memory whose number is needed gets a {doc}`load <lowering>`.

```text
%0 = param 16 slot=0
%1 = range 2
%2 = mul %1 8
%3 = range 8
%4 = add %2 %3
%5 = index %0 %4
%6 = buffer 1 slot=1 addrspace=REG
%7 = after %6 %1 %3
%8 = reshape %7 []
%9 = store %8 0.0
%10 = range 3
%11 = after %6 %9 %10
%12 = reshape %11 []
%13 = load %12       # read the total
%14 = param 6 slot=1
%15 = mul %1 3
%16 = add %15 %10
%17 = index %14 %16
%18 = load %17       # read X[i*3 + k]
%19 = param 24 slot=2
%20 = mul %10 8
%21 = add %20 %3
%22 = index %19 %21
%23 = load %22       # read W[k*8 + j]
%24 = mul %18 %23    # one product
%25 = add %13 %24
%26 = store %12 %25  # total = total + product
%27 = end %26 %10
%28 = after %6 %27
%29 = reshape %28 []
%30 = load %29       # read the final total
%31 = store %5 %30   # write Y
%32 = end %31 %1 %3
%33 = sink %32
```

## 8. The passes before the list

Several small passes change details. `lower all index dtypes` gives whole numbers a size of 32 bits, so 2 becomes `cast 2 dtype=i32`. `late decompositions` turns $8i$ and $8k$ into shifts, `shl`. `final rewrite` gives each loop its own end. Then {doc}`add_control_flow() <linearizer>` states which loop goes inside which.

```text
%0 = param 16 slot=0
%1 = cast 2
%2 = range %1 slot=1    # i
%3 = cast 3
%4 = shl %2 %3          # i*8, as a shift
%5 = cast 8
%6 = after %5 %2        # 8, but only once i is open
%7 = range %6 slot=2    # j
%8 = add %4 %7
%9 = index %0 %8
%10 = buffer 1 slot=1 addrspace=REG
%11 = after %10 %2 %7
%12 = cast 0
%13 = index %11 %12
%14 = cast 0.0
%15 = store %13 %14
%16 = after %3 %7       # 3, but only once j is open
%17 = range %16 slot=0  # k
%18 = after %10 %15 %17
%19 = index %18 %12
%20 = load %19
%21 = param 6 slot=1
%22 = mul %2 %3
%23 = add %22 %17
%24 = index %21 %23
%25 = load %24
%26 = param 24 slot=2
%27 = shl %17 %3        # k*8, as a shift
%28 = add %27 %7
%29 = index %26 %28
%30 = load %29
%31 = mul %25 %30
%32 = add %20 %31
%33 = store %19 %32
%34 = end %33 %17       # end k
%35 = after %10 %34
%36 = index %35 %12
%37 = load %36
%38 = store %9 %37
%39 = end %38 %7        # end j
%40 = end %39 %2        # end i
%41 = sink %40
```

## 9. The list and the C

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
