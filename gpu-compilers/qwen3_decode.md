# Qwen3: decoding with a length that changes

:::{admonition} Overview
:class: overview

- At every new token, attention reads one more key. In the Qwen3 chapter that length is a fixed number in the graph, so every token is a new graph, and 5 kernels are compiled again.
- A **Variable** is a number that the graph holds by name, with its range. Its value is given at run time, so one graph and one set of kernels serve every position.
- **TinyJit** records the kernels of one step and replays them. It skips building and scheduling the graph, and a step falls from about 480 ms to 12 ms on a CPU.
:::

Source files: [uop/ops.py](https://github.com/tinygrad/tinygrad/blob/v0.15.0/tinygrad/uop/ops.py) for `UOp.variable()`, [engine/jit.py](https://github.com/tinygrad/tinygrad/blob/v0.15.0/tinygrad/engine/jit.py) for `TinyJit`, and [qwen3_decode.py](https://github.com/VerySmallBrain/llm-systems/blob/main/gpu-compilers/source/qwen3_decode.py), written for this chapter and printed at the end.

{doc}`The Qwen3 chapter <qwen3>` checks a prefill and two decode steps, and the logits are right. It doesn't say what each decode step costs. This chapter generates eight tokens after a five-token prompt with the same small model as {doc}`Qwen3: one training step <qwen3_training>`, three ways, and counts the kernels that each step compiles.

## Keep the shape the same

:::{admonition} Question
:class: question

The fifth decode step attends to 10 keys, the sixth to 11. The compiler makes kernels for one shape. How can one kernel serve every number of keys?
:::

### 1.1 See what changes from one token to the next

At position $p$, the new token's query meets the keys of positions $0$ to $p$:

$$
s_j=\tau\,q\cdot k_j,\qquad j=0,\ldots,p,\qquad o=\sum_{j=0}^{p}\operatorname{softmax}(s)_j\,v_j.
$$

One decode step takes one token id at position $p$ and returns the id of the next token. In each of the 2 layers, the new token's query is $(1,4,16)$, 4 heads of 16 features. The step writes its key and its value, $(1,2,16)$ each, into row $p$ of the two caches, which are $(64,2,16)$, one row for each position up to 64. Attention then reads rows $0$ to $p$, $(p+1,2,16)$, gives each of the 4 query heads $p+1$ scores, $(4,1,p+1)$, and returns $o$, $(1,4,16)$ again. After the last layer, the logits are $(1,128)$, and their largest entry is the next token.

The formula is the same at every step. Only the length $p+1$ changes. In the Qwen3 chapter, `context.cached_slots` is a list of the slots $0,\ldots,p$, so the gathered keys have shape $(p+1,2,16)$, and $p+1$ is a number written into the graph. A new number is a new graph.

### 1.2 Give the length a name

A Variable stands for a whole number that is known only when the kernel runs, together with the smallest and largest value it may take:

$$
\text{start\_pos}\in\{0,\ldots,63\}.
$$

The keys become the first $\text{start\_pos}+1$ rows of the cache, $(\text{start\_pos}+1,2,16)$, a shape whose size is an expression, not a number, and the scores become $(4,1,\text{start\_pos}+1)$. The compiler writes the loop over keys with the Variable as its bound, and the value arrives as one more argument of the kernel. {doc}`symbolic.py <symbolic>` already simplifies such expressions, because the size of every range in this book is a graph node, and a node can be a constant or a Variable.

### 1.3 Count what is compiled

Eight tokens were generated after the prompt $(5,17,99,3,64)$, first with the fixed lengths of the Qwen3 chapter and then with a Variable. Both gave the same eight tokens, 85, 16, 66, 98, 16, 10, 16 and 66. Each run started with empty caches.

| Step | Fixed length: new kernels | Variable: new kernels |
|---|---|---|
| 1, position 5 | 58 | 55 |
| 2, position 6 | 5 | 0 |
| 3 to 8 | 5 each | 0 each |

The first step compiles everything, the prefill included. After that, the fixed version compiles 5 kernels at every step: the gathered keys and values, the scores, their maximum, the sum of their exponentials, and the weights times the values. These are exactly the kernels whose sizes contain $p+1$. Their names show it, `r_4_8_2_8` at the third step and `r_4_9_2_8` at the fourth: 4 heads, 8 and then 9 keys. With the Variable, nothing after the first step is new.

## Replay the kernels

:::{admonition} Question
:class: question

With the Variable, no kernel is compiled again. What is left that still costs time at every token?
:::

### 2.1 Building the graph again

Each step still runs the Python of the model, which builds a graph of about 960 nodes for this two-layer model, and the scheduler has to find that it has seen this graph before. The kernels are found in a cache, but the work to get there is done again.

### 2.2 Record once, replay after

`TinyJit` wraps the function of one step, whose inputs are the token, a tensor of one `int32`, and the bound Variable, and whose output is the next token. On the first call it runs the function normally. On the second it records the list of kernels that ran and the buffers they used. From the third call on, it doesn't run the function at all: it runs the recorded kernels with the new inputs and the new value of each Variable.

| Step, in ms on one CPU | Fixed length | Variable | Variable and `TinyJit` |
|---|---|---|---|
| 1 | 864 | 847 | 855 |
| 2 | 435 | 245 | 235 |
| 3 to 8 | 473 to 493 | 58 to 63 | 11 to 14 |

The second step of the JIT is the recording. From the third on, a step takes about 12 ms, and it gives the same tokens.

### 2.3 Pass the Variable in

A JIT sees only what its function receives. In the first version of this chapter's program, the step read the bound Variable from `context`, a global object, and the JIT was given only the token. The replays from the third step on used the position of the step that had been recorded, so each of them wrote its key into the same slot and attended to the same keys. The third token still happened to be right, and from the fourth on they were wrong: 91, 26, 60, 32 and 67 instead of 98, 16, 10, 16 and 66. Passing the bound Variable as an argument fixed it. The JIT reads its value at every call and gives it to the kernels.

## Source code and implementation

### Keep the shape the same

:::{admonition} Question
:class: question

The fifth decode step attends to 10 keys, the sixth to 11. The compiler makes kernels for one shape. How can one kernel serve every number of keys?
:::

#### 1.2 Give the length a name

```python
# qwen3_decode.py — the Variable, bound to one position at each step
start_pos = UOp.variable("start_pos", 0, MAX - 1)      # MAX = 64
# ...
token = (jit_step if MODE == "jit" else step)(tok, start_pos.bind(p)).item()
```

`UOp.variable()` makes a node with a name and its range, and `bind(p)` returns a copy of it that carries the value $p$. So the bound nodes of two steps are not the same node. What makes the graphs the same happens when a graph is prepared for scheduling:

```python
# uop/ops.py — UOp.variable()
# a Variable is a scalar ALU PARAM with a name and a value range; binding it sets the val payload on the arg
return UOp(Ops.PARAM, src=(UOp(Ops.STACK),), arg=ParamArg(-1, dtype, name=name, vmin_vmax=(min_val, max_val), addrspace=AddrSpace.ALU))
```

```python
# tensor.py — to_extern()
# realized storage and bound Variables are runtime state
# Each becomes an EXTERN, numbered in order: the value is left out of the graph.
if not (x.is_bound_var or (x.op is Ops.BUFFER and x.addrspace is AddrSpace.GLOBAL)): return None
return ctx.externs.setdefault(x, x.as_extern(len(ctx.externs)))
```

A bound Variable is replaced by a numbered `EXTERN` node, just as a buffer of weights is. The value travels beside the graph. So the graph that is scheduled and compiled is the same at position 6 and at position 60, and it is found in the cache.

Attention and the rotation read the position from the Variable. These two functions replace the ones in `qwen3_tinygrad.py` for decoding.

```python
# qwen3_decode.py — attention at one position
def attention_at_pos(self, q, k, v):
  p = context.pos
  # Slot p of the cache, (1, 2, 16), receives this token's key and value.
  self.k_cache[p:p+1].assign(k); self.v_cache[p:p+1].assign(v)
  # The first p + 1 slots: a shape of (start_pos + 1, 2, 16).
  return q3.flash_attn(q, self.k_cache[:p+1], self.v_cache[:p+1], self.scale, causal=False)
```

```python
# qwen3_decode.py — the rotation at one position
def rotate_at_pos(self, positions, q, k):
  # Row start_pos of the table of cosines and sines.
  cos, sin = self.cos_sin_cache[context.pos:context.pos+1].chunk(2, dim=-1)
  return self.apply(q, cos, sin), self.apply(k, cos, sin)
```

This is the loop over keys in the kernel that finds each head's largest score, for the 4 heads, in C for a CPU. `val0` is the Variable, read from the arguments.

```c
int val0 = (*(((int*)(args_24))+4));
// ...
for (int Lidx0 = 0; Lidx0 < (val0+1); Lidx0++) {
  float val5 = (*(((float*)(val1))+Lidx0));
  // ... the running maximum of each head's scores
}
```

`self.k_cache[p:p+1]` and `self.k_cache[:p+1]` are {doc}`shrinks <indexing>` whose bounds are expressions in the Variable. The cache has 64 slots, so a shrink to `start_pos+1` is valid for every value in the range $0$ to $63$. That is what the range of the Variable is for.

tinygrad's own language model code does the same. `llm/model.py` writes and reads its cache through `start_pos`, and the loop in `llm/runner.py` makes the Variable once and binds it at each step:

```python
# llm/runner.py
v_start_pos = UOp.variable("start_pos", 0, self.max_context - 1)
# ...
out = self(inp, (v_start_pos.bind(start_pos),), temp).realize()
```

### Replay the kernels

:::{admonition} Question
:class: question

With the Variable, no kernel is compiled again. What is left that still costs time at every token?
:::

#### 2.2 Record once, replay after

```python
# engine/jit.py — _TinyJit.__call__(), shortened
input_buf_uops, var_vals, expected = _prepare_jit_inputs(args, kwargs)
if not JIT or self.cnt == 0:
  # First call: run the function as usual.
  ret = self.fxn(*args, **kwargs)
elif self.cnt == 1:
  # Second call: run it again and record every kernel it schedules.
  # ...
elif self.cnt >= 2:
  # Later calls: replay the recording with the new inputs and Variable values.
  ret = self.run(input_buf_uops, var_vals)
```

#### 2.3 Pass the Variable in

`var_vals`, the values given to the replayed kernels, come from `_prepare_jit_inputs(args, kwargs)`: from the arguments of the call. A Variable that the function reads from anywhere else keeps the value it had when the kernels were recorded.

```python
# qwen3_decode.py — the step that the JIT wraps
def step(tok, pos):
  context.is_prefill, context.pos = False, pos
  return model.compute_logits(model(tok, None))[-1].argmax().realize()
jit_step = TinyJit(step)
```

### When the logits are not numbers

`argmax()` at the end of `step()` picks the next token. It is written with the operations of this book: find the maximum $M$ of the $n$ logits, mark every logit that is equal to it, and give each marked position $i$ the weight $n-i$. The largest weight belongs to the first maximum.

$$
\operatorname{argmax}(\ell)=n-\max_i\bigl[\ell_i=M\bigr]\,(n-i),\qquad M=\max_i\ell_i
$$

If a logit is NaN, "not a number", this breaks, because NaN is equal to nothing, not even to itself.

:::{admonition} Bug
:class: bug

**NaN becomes a token that doesn't exist.** When no logit is equal to the maximum, every weight is 0, and tinygrad's `argmax()` returns $n-0=n$. Valid token ids end at $n-1$.

```python
# mixin/op.py — argmax()
m = self.eq(self.max(axis=axis, keepdim=True))
idx = m * self.arange(self.shape[axis], 0, -1).reshape(self.shape[axis], *[1]*(self.ndim-axis-1))
return (self.shape[axis] - idx.max(axis=axis, keepdim=keepdim)).cast(dtypes.int32)
```

**When it shows:** one NaN is enough. With a single NaN in one weight of the small Qwen3, all 128 logits became NaN, and the next token was 128. The valid ids are 0 to 127. The next step then looks up row 128 of the embedding table. tinygrad returns zeros for a row that isn't there, so the program goes on without an error. PyTorch's `argmax()` returns 0 here, which is no better as a token, but it does exist.

With only some NaN logits, the answer depends on how the kernel was optimised:

| `argmax` of | tinygrad | tinygrad, `NOOPT=1` | PyTorch |
|---|---|---|---|
| NaN, 1, 2 | 3, which doesn't exist | 2 | 0 |
| 1, NaN, 2 | 2 | 2 | 1 |
| 1, 2, NaN | 1 | 1 | 2 |
| NaN, NaN, NaN | 3, which doesn't exist | 3, which doesn't exist | 0 |

The reason is the comparison inside {doc}`the maximum <lowering>`, `(a<b)?b:a`. It is false when one side is NaN, so it keeps `a`, and which number is `a` depends on the order of the calculation.

**Fix in your own code:** replace NaN before the `argmax()`. This gives PyTorch's answer in all four rows:

```python
logits.isnan().where(float("inf"), logits).argmax()
```

It only keeps the id in range. To find the cause, check `logits.isnan().any().item()` after a step and stop there.

**How sure is this?** The behaviour is certain. tinygrad's authors know about it: their tests call a maximum with NaN undefined, list `argmax()` with NaN as an expected failure, and say that an index out of range is not an error. So it may stay as it is. Versions after v0.15.0 were not checked.

Found by Claude.
:::

## What this chapter leaves out

tinygrad's own decode loop in `llm/` also uses a Variable for the number of new tokens, so that one prefill kernel serves prompts of different lengths, and `function()`, which compiles a whole model as one call. The times are from one CPU, with the kernels compiled by clang, and a replayed step still runs 38 kernels. On a GPU the times would be different. The CUDA kernels of the Variable version were run on a CPU by {doc}`the emulator of the GPU chapter <qwen3_gpu>`, and they gave the same eight tokens.

## Complete source code

```{literalinclude} source/qwen3_decode.py
:language: python
```
