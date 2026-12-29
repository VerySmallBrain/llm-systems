# Trace 2: a result that has to be stored

:::{admonition} Overview
:class: overview

- Dividing each row of $X$ by its sum needs two kernels, because each sum is used three times.
- The trace follows the sum of token 1, 15, from the graph to the memory between the two kernels.
- Only the steps that differ from {doc}`Trace 1 <trace_projection>` are explained.
:::

## The program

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

## 1. Mark the shared result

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

## 2. Add and push ranges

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

## 3. Decide

Below the stage there is a sum over $X$. Without a stage, each output would add its whole row again. `count_buffers()` therefore makes the stage permanent. The only visible change is that `removable=true` disappears:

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

## 4. Give it memory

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

## 5. Two kernels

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

## The kernels run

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
