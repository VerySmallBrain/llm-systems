# gradient.py: the backward pass

:::{admonition} Overview
:class: overview

- Every operation has a small rule: given the gradient of its output, return the gradients of its inputs.
- Applying these rules from the loss back to the weights builds a second graph out of ordinary operations.
- The backward graph is compiled by the same steps as the forward graph.
- The chapter ends with a full trace from $L=Y_{1,5}$ to the kernel that writes its gradient, and with two cases where a value is used more than once.
:::

Source file: [mixin/gradient.py](https://github.com/tinygrad/tinygrad/blob/v0.15.0/tinygrad/mixin/gradient.py).

## The example

To train the packed weight $W$, we need to know how each of its 24 numbers affects the loss. We use the simplest possible loss, one output number:

$$
\begin{aligned}
L&=Y_{1,5}\\
&=X_{1,0}W_{0,5}+X_{1,1}W_{1,5}+X_{1,2}W_{2,5}\\
&=4\times3+5\times(-2)+6\times1\\
&=8
\end{aligned}
$$

The gradients can be read off. If $W_{2,5}$ grows by a small amount $\epsilon$, then $L$ grows by $6\epsilon$, because $W_{2,5}$ is multiplied by $X_{1,2}=6$. In the same way, $X_{1,2}$ is multiplied by $W_{2,5}=1$.

$$
\begin{aligned}
\frac{\partial L}{\partial W_{k,5}}&=X_{1,k}=(4,5,6)\\[4pt]
\frac{\partial L}{\partial X_{1,k}}&=W_{k,5}=(3,-2,1)
\end{aligned}
$$

All other gradients are 0. The question is how a program finds these numbers from the graph alone.

## Carry a gradient from an output to its inputs

:::{admonition} Question
:class: question

How does the gradient of one output reach both matrices, through operations that know nothing about each other?
:::

### 1.1 Follow one operation backwards

Write $\bar a$ for the gradient of the loss with respect to a value $a$: how much $L$ changes when $a$ changes. We know $\bar c$ for the result of an operation and want $\bar a$ and $\bar b$ for its inputs. The chain rule gives

$$
\bar a=\bar c\,\frac{\partial c}{\partial a}.
$$

So each operation needs only its own derivative. It doesn't need to know what happens before or after it.

### 1.2 Multiply

For $c=ab$, the derivative with respect to $a$ is $b$.

$$
\bar a=\bar c\,b,\qquad\bar b=\bar c\,a
$$

With $a=6$, $b=1$ and $\bar c=1$, this gives $\bar a=1$ and $\bar b=6$. Each input receives the *other* input. This is why the forward values are still needed in the backward pass.

### 1.3 Sum

For $t=p_0+p_1+p_2$, raising any of the three by $\epsilon$ raises $t$ by $\epsilon$. Each input receives the gradient of the output unchanged.

$$
\bar p_0=\bar p_1=\bar p_2=\bar t
$$

A sum in the forward pass becomes a **copy** in the backward pass. The gradient has shape $(2,8)$, and it is repeated to $(3,2,8)$.

### 1.4 Reshape and permute

These calculate nothing, so there is no derivative. But the gradient arrives in the shape of the output, and it has to leave in the shape of the input. Each movement operation therefore does the opposite.

| Forward | Backward |
|---|---|
| reshape $(3,8)\rightarrow(1,3,8)$ | reshape $(1,3,8)\rightarrow(3,8)$ |
| permute by $p$ | permute by the reverse of $p$ |
| pad with zeros | cut the padding off |
| cut a piece out | pad with zeros, because the rest had no effect |

### 1.5 A value used many times

$X'$ has shape $(2,1,3)$, and the multiplication repeats it over 8 columns. $X_{1,2}$ takes part in all 8 outputs of token 1. If the loss depends on several of them, their effects add up.

A copy in the forward pass becomes a **sum** in the backward pass, the mirror image of section 1.3. The gradient of shape $(2,8,3)$ is added along the axis of 8, which gives $(2,1,3)$.

The same holds when two operations read one value. For $c=t\times t$ at $t=3$, the rule for multiplication gives $\bar t=3$ for the first input and 3 for the second. Both are the same node, and the gradient is $3+3=6$, which is $2t$.

## Visit the operations in the right order

:::{admonition} Question
:class: question

If a value is used in several places, when is its gradient complete?
:::

### 2.1 Go from the loss to the inputs

The gradient of $t$ is complete only when every operation that uses $t$ has sent its part. So those operations must be handled first. In the forward graph, each node comes after its sources. Going through the same list in reverse order guarantees that every user of a node comes before the node.

### 2.2 Skip what is not needed

If only the gradient of $W$ is asked for, the path to $X$ is useless work. Before the backward pass, one walk through the graph marks each node that depends on a requested value. Gradients are only sent to marked nodes.

## Source code and implementation

### Carry a gradient from an output to its inputs

:::{admonition} Question
:class: question

How does the gradient of one output reach both matrices, through operations that know nothing about each other?
:::

The rules are one more `PatternMatcher`. `ctx` is the gradient of the output, $\bar c$. Each rule returns one gradient for each source, or `None` for a source that has none, such as the shape of a reshape.

#### 1.2 Multiply

```python
# mixin/gradient.py — pm_gradient
# c = a * b, so src[0] is a and src[1] is b. Return (b * grad, a * grad).
(UPat(Ops.MUL, name="ret"), lambda ctx, ret: (ret.src[1]*ctx, ret.src[0]*ctx)),
```

**Nothing is calculated here.** `ret.src[1]*ctx` builds a new multiplication node, the same kind of node as in the forward graph. When all rules have run, the backward pass is a graph that waits to be compiled.

#### 1.3 Sum

```python
# mixin/gradient.py — reduce_gradient()
# ctx is (2, 8) and the input of the reduce was (3, 2, 8): repeat it 3 times.
if op == Ops.ADD: return (ctx._broadcast_to(ret.src[0].shape),)
```

The other two kinds of reduce have rules of their own. A maximum sends the gradient only to the largest input, or shares it between inputs that are equally large. A product sends it multiplied by all the others.

#### 1.4 Reshape and permute

```python
# mixin/gradient.py — pm_gradient
# W went from (3, 8) to (1, 3, 8). Send the gradient back as (3, 8).
(UPat(Ops.RESHAPE, name="ret"), lambda ctx, ret: (ctx.reshape(ret.src[0].shape), None)),
# The product was permuted by (2, 0, 1). argsort gives the reverse, (1, 2, 0).
(UPat(Ops.PERMUTE, name="ret"), lambda ctx, ret: (ctx.permute(argsort(ret.marg)), None)),
# A pad is undone by a shrink, and a shrink by a pad.
(UPat(Ops.PAD, name="ret"), lambda ctx, ret: (ctx.shrink(tuple([(p[0], s+p[0]) for s,p in zip(ret.src[0].shape, ret.marg)])), None, None)),
(UPat(Ops.SHRINK, name="ret"), lambda ctx, ret: (ctx._mop(Ops.PAD, tuple((p[0], s) for s,p in zip(ret.src[0].shape, ret.marg))), None, None)),
```

`argsort()` is the same function that {doc}`indexing.py <indexing>` uses to turn an output index into an input index. Both go through a permute in the opposite direction.

#### 1.5 A value used many times

This is not a rule for one operation, because it can happen to any of them. It is handled once, where the gradients are collected.

```python
# mixin/gradient.py — compute_gradient()
# k is a source of the current node and v is the gradient for it.
for k,v in zip(t0.src, lgrads):
  if v is None or k not in needed_grads: continue
  # a shaped edge's gradient is summed to its source's shape
  # k is X', (2, 1, 3), and v is (2, 8, 3): add along the axis of 8.
  if k._shape is not None and v._shape is not None and k._shape != v._shape:
    v = v.cast(sum_acc_dtype(v.dtype))._rop(Ops.ADD, broadcast_axes(k.shape, v.shape)).reshape(k.shape).cast(v.dtype)
  # t * t: the first 3 is stored, the second is added to it.
  grads[k] = grads[k] + v if k in grads else v
```

### Visit the operations in the right order

:::{admonition} Question
:class: question

If a value is used in several places, when is its gradient complete?
:::

#### 2.1 Go from the loss to the inputs

```python
# mixin/gradient.py — compute_gradient()
# The gradient of the loss with respect to itself is 1.
grads: dict[UOp, UOp] = {root: root_grad}
# walk is in forward order, so go through it backwards.
for t0 in reversed(walk):
```

These are the steps for $L=Y_{1,5}$. The loss is written as `(y * mask).sum()`, where `mask` is 1 at row 1, column 5 and 0 everywhere else.

| Operation | Gradient in | Gradients out |
|---|---|---|
| sum of all outputs | $()$ | $(2,8)$, all 1 |
| multiply by the mask | $(2,8)$ | $(2,8)$, 1 at $(1,5)$ |
| sum over $k$ | $(2,8)$ | $(3,2,8)$, copied 3 times |
| permute | $(3,2,8)$ | $(2,8,3)$ |
| multiply $X'\times W'$ | $(2,8,3)$ | $(2,8,3)$ for each input |
| permute of $W$ | $(1,8,3)$ | $(1,3,8)$ |
| reshape of $W$ | $(1,3,8)$ | $(3,8)$ |
| reshape of $X$ | $(2,1,3)$ | $(2,3)$ |

Between the multiplication and the last three rows, each gradient is summed to the shape of its input, as in section 1.5. The results are

$$
\frac{\partial L}{\partial X}=\begin{bmatrix}0&0&0\\3&-2&1\end{bmatrix}
$$

$$
\small
\frac{\partial L}{\partial W}=\left[\begin{array}{cc|cc|cc|cc}
0&0&0&0&0&4&0&0\\
0&0&0&0&0&5&0&0\\
0&0&0&0&0&6&0&0
\end{array}\right]
$$

which are the values from the start of the chapter. Changing $W_{2,5}$ by 0.001 and calculating the product again changes $Y_{1,5}$ by 0.006, so the slope is 6, as it should be.

#### 2.2 Skip what is not needed

```python
# mixin/gradient.py — compute_gradient()
needed_grads = {u for u in targets if not _no_gradient(u)}
walk: list[UOp] = []
for u in root.toposort(enter_calls=True):
  # Does one of the sources lead to X or W? Then so does u.
  # DETACH stops the search, so nothing below it receives a gradient.
  if u.op is not Ops.DETACH and not needed_grads.isdisjoint(u.src) and not _no_gradient(u):
    needed_grads.add(u)
    walk.append(u)
```

## Compile the backward graph

:::{admonition} Question
:class: question

What does the compiler do with a graph of gradients?
:::

The same as with any other graph. For the loss "sum of all of $Y$", the gradient with respect to $W$ is this:

```text
%2  = reshape %1 [2 1 3]        # X, as in the forward graph
%6  = permute %5 [1 2 0]        # ones, 2 x 8 x 3
%7  = mul %2 %6
%8  = reduce %7 op=add pop=1    # add over the two tokens
%10 = permute %9 [0 2 1]
%11 = reshape %10 [3 8]
```

It contains reshapes, permutes, one multiplication and one sum. {doc}`rangeify.py <rangeify>` pushes indices through it, and the kernel adds $X_{0,k}+X_{1,k}$ for each entry of $W$: $1+4=5$, $2+5=7$ and $3+6=9$.

A framework with a hand-written kernel for each operation also needs a hand-written backward kernel for each. Here the backward pass needs only the small rules above. The compiler creates the kernels.

## Full trace: the gradient of one output

The loss is $L=Y_{1,5}$, written as `((X @ W) * mask).sum()`, and only the gradient of $W$ is asked for. Each step shows the whole graph that exists at that moment, and the value that matters for $W_{2,5}$.

### 1. The forward graph

```text
%0 = buffer 6                 # X
%1 = reshape %0 [2 3]
%2 = reshape %1 [2 1 3]       # X'[1, 0, 2] = 6
%3 = buffer 24                # W
%4 = reshape %3 [3 8]         # W[2, 5] = 1
%5 = reshape %4 [1 3 8]
%6 = permute %5 [0 2 1]       # W'[0, 5, 2] = 1
%7 = mul %2 %6                # [1, 5, 2]: 6 * 1 = 6
%8 = permute %7 [2 0 1]       # [2, 1, 5] = 6
%9 = reduce %8 op=add pop=1   # [1, 5]: 12 - 10 + 6 = 8
%10 = buffer 16               # the mask
%11 = reshape %10 [2 8]       # [1, 5] = 1
%12 = mul %9 %11              # [1, 5]: 8 * 1 = 8
%13 = reduce %12 op=add pop=2 # the loss, 8
```

### 2. Mark what leads to W

The walk starts at `%4`, the node that Python calls `W`, and marks every node that reads a marked one: `%5`, `%6`, `%7`, `%8`, `%9`, `%12` and `%13`. Not marked are $X$ and the mask.

### 3. Go backwards through the marked nodes

| Node | Gradient in | Rule | Gradient out | For $W_{2,5}$ |
|---|---|---|---|---|
| `%13` sum of all | $()$, the number 1 | copy | $(2,8)$, all 1 | 1 at $(1,5)$ |
| `%12` times mask | $(2,8)$ | $\bar a=\bar c\,b$ | $(2,8)$, equal to the mask | $1\times1=1$ |
| `%9` sum over $k$ | $(2,8)$ | copy | $(3,2,8)$ | 1 at $(2,1,5)$ |
| `%8` permute | $(3,2,8)$ | reverse permute | $(2,8,3)$ | 1 at $(1,5,2)$ |
| `%7` $X'\times W'$ | $(2,8,3)$ | $\bar b=\bar c\,a$ | $(2,8,3)$ | $1\times6=6$ at $(1,5,2)$ |
| `%6` shape is smaller | $(2,8,3)$ | add over the 2 tokens | $(1,8,3)$ | $0\times3+1\times6=6$ |
| `%6` permute | $(1,8,3)$ | reverse permute | $(1,3,8)$ | 6 at $(0,2,5)$ |
| `%5` reshape | $(1,3,8)$ | reshape back | $(3,8)$ | 6 at $(2,5)$ |

The rule for a multiplication always returns two gradients. At `%12` the one for the mask is thrown away, and at `%7` the one for $X'$, because neither was marked.

**Why is there a sum at `%6`, when no rule for a sum ran?** $W'$ has length 1 on the token axis, and the multiplication repeated it over both tokens. That is the copy of section 1.5. Token 0 contributes $0\times3$, because its output is not part of the loss.

### 4. The backward graph

```text
%0 = buffer 6
%1 = reshape %0 [2 3]
%2 = reshape %1 [2 1 3]       # X', shared with the forward graph
%3 = buffer 16
%4 = reshape %3 [2 8]         # the mask
%5 = cast 1.0                 # the gradient of L with respect to L
%6 = expand %5 [2 8]
%7 = mul %4 %6                # [1, 5] = 1
%8 = expand %7 3              # 3 copies
%9 = permute %8 [1 2 0]       # [1, 5, 2] = 1
%10 = mul %2 %9               # [1, 5, 2]: 6 * 1 = 6
%11 = reduce %10 op=add pop=1 # [5, 2]: 0 + 6 = 6
%12 = reshape %11 [1 8 3]
%13 = permute %12 [0 2 1]
%14 = reshape %13 [3 8]       # [2, 5] = 6
```

$W$ isn't in it. The product is linear in $W$, so its slope doesn't depend on the value of $W$.

### 5. The kernel

{doc}`rangeify.py <rangeify>` and {doc}`the lowering steps <lowering>` turn this graph into one kernel. The multiplication by 1, the copies and the permutes have become part of the two index calculations.

```c
void r_3_8_2(unsigned char* restrict args_24) {
  float buf0[1];
  unsigned long val0 = (*(((unsigned long*)(args_24))+0));
  unsigned long val1 = (*(((unsigned long*)(args_24))+1));
  unsigned long val2 = (*(((unsigned long*)(args_24))+2));
  for (int Lidx1 = 0; Lidx1 < 3; Lidx1++) {
    for (int Lidx2 = 0; Lidx2 < 8; Lidx2++) {
      *(buf0+0) = 0.0f;
      for (int Lidx0 = 0; Lidx0 < 2; Lidx0++) {
        float val3 = (*(((float*)(val1))+((Lidx0*3)+Lidx1)));
        float val4 = (*(((float*)(val2))+((Lidx0<<3)+Lidx2)));
        *(buf0+0) = ((*(buf0+0))+(val3*val4));
      }
      *(((float*)(val0))+((Lidx1<<3)+Lidx2)) = (*(buf0+0));
    }
  }
}
```

For $W_{2,5}$, `Lidx1` is 2 and `Lidx2` is 5:

| `Lidx0`, the token | `val3`, from $X$ | `val4`, from the mask | Total |
|---|---|---|---|
| 0 | position $0\times3+2=2$, value 3 | position $0\times8+5=5$, value 0 | 0 |
| 1 | position $1\times3+2=5$, value 6 | position $1\times8+5=13$, value 1 | 6 |

It writes 6 to position $2\times8+5=21$. The forward product looped over the 2 tokens and 8 columns and added over the 3 features. Its backward pass loops over the 3 features and 8 columns and adds over the 2 tokens.

### Edge case: one node, twice in the same operation

$c=t\times t$ at $t=3$. Both sources of the multiplication are one node, and the rule returns two gradients for it:

```text
%0 = buffer 1                 # t = 3
%1 = cast 1.0
%2 = reshape %1 1
%3 = mul %0 %2                # 3 * 1 = 3, for the first source and for the second
%4 = add %3 %3                # 3 + 3 = 6
```

The two gradients are equal nodes, so they are {doc}`one object <uop>`, and the `add` reads it twice. If the code stored the gradient with `grads[k] = v`, without the addition, the answer would be 3, which is half of the true slope $2t=6$.

### Edge case: one value, used along two paths

Multiply each number by the sum of its row, and add everything: $L=\sum_r S_r\sum_cx_{r,c}$, with $S_r=\sum_cx_{r,c}$. For $x=\begin{bmatrix}1&2\\3&4\end{bmatrix}$ this is $3\times3+7\times7=58$. $x$ reaches the loss directly, and through the sum.

```text
%0 = buffer 4
%1 = reshape %0 [2 2]          # x
%2 = permute %1 [1 0]
%3 = reduce %2 op=add pop=1
%4 = reshape %3 [2 1]          # the sums of the rows, 3 and 7
%5 = cast 1.0
%6 = expand %5 [2 2]
%7 = mul %4 %6                 # the direct path: 3 or 7
%8 = mul %1 %6                 # the gradient for the sum, still 2 x 2
%9 = permute %8 [1 0]
%10 = reduce %9 op=add pop=1   # each sum was used by 2 columns: 1 + 2 and 3 + 4
%11 = reshape %10 [2 1]
%12 = reshape %11 2
%13 = expand %12 2
%14 = permute %13 [1 0]        # the path through the sum: 3 or 7
%15 = add %7 %14               # 6, 6 and 14, 14
```

By hand, $L=S_0^2+S_1^2$, so each number of row $r$ has the slope $2S_r$: 6 and 14. The addition `%15` can only be made after both paths have arrived. This is why section 2.1 insists on the order. The multiplication is handled first and gives the direct part, then the sum gives the other part, and only then does the walk reach $x$.
