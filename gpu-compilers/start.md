# From a tensor product to C

:::{admonition} Overview
:class: overview

- One line of tensor code becomes three loops, three memory positions and a running total.
- tinygrad gets there by keeping the whole program as a graph and replacing small parts of it, step by step.
- Every chapter follows the same product and the same output number, $Y_{1,5}=8$.
:::

This chapter goes through the whole path once, without details. The later chapters each take one step of it. All code is from [tinygrad v0.15.0](https://github.com/tinygrad/tinygrad/tree/v0.15.0).

## The calculation

In nano-vLLM, a layer turns each token's input features into queries, keys and values with one packed multiplication, explained in {doc}`linear.py <../nano-vllm/linear>`. Here is a version small enough to do by hand. Two tokens go in with 3 input features each, one row of $X$ for each token.

$$
X=\begin{bmatrix}1&2&3\\4&5&6\end{bmatrix}
$$

The packed weight $W$ has one row for each input feature and one column for each output feature. There are two query heads, one key head and one value head, and each head owns 2 neighbouring columns.

$$
\small
W=\Bigg[\,
\underbrace{\begin{matrix}1&0\\0&1\\2&1\end{matrix}}_{\text{Q head 0}}
\quad
\underbrace{\begin{matrix}2&\text{-}1\\\text{-}1&2\\0&1\end{matrix}}_{\text{Q head 1}}
\quad
\underbrace{\begin{matrix}0&3\\1&\text{-}2\\\text{-}1&1\end{matrix}}_{\text{K head}}
\quad
\underbrace{\begin{matrix}1&2\\3&\text{-}2\\2&0\end{matrix}}_{\text{V head}}
\,\Bigg]
$$

So the queries take 4 columns, but they are 2 heads and not 4. A head's output for one token is a short vector, here of length 2. That length is the head dimension, and the total is $4\text{ heads}\times2=8$ output features.

The weight is stored input by output, $(3,8)$, so the product is simply $Y=XW$, of shape $(2,8)$. Token 1 goes in with the input features 4, 5 and 6, and comes out with 8 output features:

| Head | Output features | Token 1 in $Y$ |
|---|---|---|
| Query 0 | 0–1 | 16, 11 |
| Query 1 | 2–3 | 3, 12 |
| Key | 4–5 | −1, **8** |
| Value | 6–7 | 31, −2 |

We follow one of these numbers throughout: the 8, in row 1 and column 5. It is the second output feature of token 1's key. Like every output feature, it uses all 3 input features.

$$
\begin{aligned}
Y_{1,5}&=\sum_{k=0}^{2}X_{1,k}\,W_{k,5}\\
&=4\times3+5\times(-2)+6\times1\\
&=8
\end{aligned}
$$

In tinygrad the whole calculation is one line.

```python
# Inference script
y = x @ w
```

## What the processor needs

:::{admonition} Question
:class: question

What is missing from `x @ w` before a processor can run it?
:::

A processor can't multiply matrices. It can read one number from a position in memory, add, multiply, write one number back, and repeat. Memory has no rows or columns either: $X$ is a line of 6 numbers and $W$ a line of 24, stored row after row.

So the program has to become something like this.

```c
// Simplified from the C that tinygrad generates
for (int i = 0; i < 2; i++) {          // token
  for (int j = 0; j < 8; j++) {        // output feature
    float total = 0;
    for (int k = 0; k < 3; k++) {      // input feature
      total = total + X[i*3 + k] * W[k*8 + j];
    }
    Y[i*8 + j] = total;
  }
}
```

For $Y_{1,5}$, the inner loop reads positions 3, 4 and 5 of $X$ and positions 5, 13 and 21 of $W$. The total goes 0, 12, 2, 8, and the 8 is written to position 13 of $Y$.

`x @ w` mentions none of this. The compiler has to work out four things.

| Missing | In the C | Chapter |
|---|---|---|
| Which loops? | `i`, `j` and `k` | {doc}`rangeify.py <rangeify>` |
| Which positions? | `i*3 + k`, `k*8 + j`, `i*8 + j` | {doc}`indexing.py <indexing>` |
| Where do results wait? | `total` | {doc}`lowering a sum <lowering>` |
| In what order? | the order of the lines | {doc}`linearizer.py <linearizer>` |

## The program is a graph

Writing `x @ w` calculates nothing. tinygrad records what was asked for, as a graph. Each line below is one node. `%7` is a name for a result, and the other `%` numbers say which results it uses.

```text
%0 = buffer 6             # X, six numbers in memory
%1 = reshape %0 [2 3]
%2 = reshape %1 [2 1 3]
%3 = buffer 24            # W, twenty-four numbers in memory
%4 = reshape %3 [3 8]
%5 = reshape %4 [1 3 8]
%6 = permute %5 [0 2 1]   # now 1 x 8 x 3
%7 = mul %2 %6            # 2 x 8 x 3: one product for every i, j and k
%8 = permute %7 [2 0 1]   # the k axis first
%9 = reduce %8 op=add pop=1
```

There is no matrix multiplication in it. `@` was already split into simpler operations: line the numbers up, multiply them, add along one axis. The nodes are called **UOps**, and this text form is called UIR.

`%7` describes $2\times8\times3=48$ products. They are never stored. In the C above, each product is added to the total as soon as it is calculated.

Nothing runs until a result is needed, for example when `y.tolist()` is called. Because tinygrad waits, it sees the whole graph before it generates any code, and can combine steps that would otherwise each need their own loop.

## Six steps to C

Almost everything between the graph and the C is done in one way: find a small part of the graph, and replace it with an equal part that is closer to what a processor can do. One such pass over the graph is called a **rewrite**. These are the six that matter for this example.

| Step | Before | After |
|---|---|---|
| 1. Add ranges | no loops | `range 2`, `range 8` and `range 3` exist |
| 2. Push ranges | reshape and permute | `i*3 + k` and `k*8 + j` |
| 3. Split kernels | one graph | a function with parameters, and a call to it |
| 4. Remove reduces | "add along `k`" | start at 0, add, repeat |
| 5. Add loads | "the number at this position" | an explicit read from memory |
| 6. Linearize and render | a graph | a list of lines, then C |

After step 2, the reads of $X$ and $W$ look like this. `%1` is $i$, `%3` is $j$ and `%8` is $k$. An `extern` is a block of memory that comes from outside the program.

```text
%6  = extern 6
%7  = mul %1 3
%9  = add %7 %8
%10 = index %6 %9         # X[i*3 + k]
%11 = extern 24
%12 = mul %8 8
%13 = add %12 %3
%14 = index %11 %13       # W[k*8 + j]
```

The three positions in the C are already there. The remaining steps add the total, the reads and the order.

{doc}`The full trace <trace_projection>` shows the full graph after every step. Read it after the chapters, or keep it open beside them.
