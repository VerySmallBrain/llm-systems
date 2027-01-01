# Qwen3: one training step

:::{admonition} Overview
:class: overview

- {doc}`gradient.py <gradient>` has one small rule for each kind of operation. Qwen3 is made of thirteen kinds, so thirteen rules build its whole backward pass.
- One training step of the {doc}`Qwen3 chapter's model <qwen3>`, on tinygrad alone, gives the same 18 weight gradients as 64-bit PyTorch, to within 1.3 parts in a million, and the loss falls from 6.35 to 3.11.
- Qwen3 differs from the Llama models that Unsloth trains in two places that matter here: the norm on every query and key head, and the embedding that is also the output layer.
:::

Source files: [mixin/gradient.py](https://github.com/tinygrad/tinygrad/blob/v0.15.0/tinygrad/mixin/gradient.py) and [qwen3_train.py](https://github.com/VerySmallBrain/llm-systems/blob/main/gpu-compilers/source/qwen3_train.py), written for this chapter and printed at the end.

{doc}`gradient.py <gradient>` follows one product backwards. This chapter gives the same rules the whole model and checks what comes out. The {doc}`Unsloth course <../unsloth/index>` derives the same gradients by hand for Llama, one kernel at a time, and each of its chapters has a box that puts tinygrad's version beside the hand derivation. The boxes rely on the table in the first section below.

## The operations and their rules

:::{admonition} Question
:class: question

The backward pass of a whole model is built from rules for single operations. Which operations does Qwen3 consist of, and what is the rule for each?
:::

### 1.1 What a rule is

Every node of the graph is one operation, $c=f(a,b)$. Its rule receives $\bar c$, the gradient of the loss with respect to $c$, and returns $\bar a$ and $\bar b$. By the chain rule,

$$
\bar a=\bar c\,\frac{\partial c}{\partial a},\qquad \bar b=\bar c\,\frac{\partial c}{\partial b}.
$$

A rule is called a **local gradient rule** because it needs nothing from the rest of the graph: only $\bar c$, the inputs of its own node and sometimes its own output. {doc}`gradient.py <gradient>` applies the rules from the loss back to the weights. Where a value is used several times, the gradients that arrive at it are added.

### 1.2 The thirteen operations of Qwen3

The backward pass of one training step visits 340 nodes of thirteen kinds. These are the thirteen, each with its rule as tinygrad writes it.

| Operation | Forward | Rule: what the inputs receive | Nodes | Where Qwen3 uses it |
|---|---|---|---|---|
| `ADD` | $c=a+b$ | $\bar a=\bar c,\ \bar b=\bar c$ | 27 | residual, $+\epsilon$, $1+2^{-x/\ln2}$ |
| `MUL` | $c=ab$ | $\bar a=\bar c\,b,\ \bar b=\bar c\,a$ | 87 | every product, every scale |
| `RECIP` | $c=1/a$ | $\bar a=-\bar c\,c^2$ | 13 | $1/\text{RMS}$, sigmoid, softmax |
| `SQRT` | $c=\sqrt a$ | $\bar a=\bar c/(2c)$ | 9 | every RMSNorm |
| `EXP2` | $c=2^a$ | $\bar a=\bar c\,c\ln2$ | 5 | softmax, SiLU, the loss |
| `LOG2` | $c=\log_2a$ | $\bar a=\bar c/(a\ln2)$ | 1 | the loss |
| `WHERE` | $c=m\,?\,a:b$ | $\bar a=m\,?\,\bar c:0,\ \bar b=m\,?\,0:\bar c$ | 4 | the embedding lookup, the causal mask, the loss |
| `REDUCE` (sum) | $c=\sum_ka_k$ | $\bar a_k=\bar c$ for every $k$ | 31 | matrix products, means, softmax |
| `RESHAPE` | new shape | $\bar a$ = $\bar c$ in the old shape | 66 | splitting heads, flattening |
| `PERMUTE` | reorder axes | $\bar c$ reordered back | 70 | transposes, matrix products |
| `EXPAND` | repeat along an axis | $\bar c$ summed along that axis | 4 | one key head for two query heads |
| `SHRINK` | cut out a piece | $\bar c$ padded with zeros | 19 | `split()`, `chunk()`, `logits[:-1]` |
| `STACK` | join pieces | each piece gets its part of $\bar c$ | 4 | `cat()` in the rotation |

The counts are from the step below, and three of them can be checked by hand.

- **`SQRT`, 9.** Each of the 2 layers has 4 norms, before attention, before the MLP, on the queries and on the keys. The final norm is the ninth.
- **`EXP2`, 5.** Each layer has one softmax and one SiLU, and the loss has one exponential.
- **`RECIP`, 13.** The 9 norms, plus a sigmoid and a softmax in each layer.

### 1.3 Three operations that don't appear

- **`SIN`.** The rotary table is computed once and stored, as {doc}`the Qwen3 chapter <qwen3>` explains, so no sine lies between a weight and the loss.
- **`MAX`.** Softmax subtracts each row's largest score, and tinygrad marks that maximum with `detach()`. The walk stops at a `DETACH`, so the maximum gets no gradient. It doesn't need one: subtracting the same number from a whole row doesn't change the softmax.
- **Integers.** An integer has no gradient, so the token ids, the positions and the comparisons made from them are skipped. The lookup `embed_tokens[input_ids]` is built as a `WHERE` that keeps row $t$ of the table where the position's token is $t$ and 0 elsewhere, of shape $(6,128,64)$, followed by a sum over the 128 rows. The gradient reaches the table through those two rules, and the integer ids only choose where.

## Run one training step

:::{admonition} Question
:class: question

Do these thirteen rules give the right gradients for the whole model, and does one step of training lower the loss?
:::

### 2.1 The example

The model is the Qwen3 of {doc}`the Qwen3 chapter <qwen3>`, made small: 2 layers, 64 hidden features, 4 query heads and 2 key heads of 16 features, an MLP of 96 features and a vocabulary of 128 tokens. Its 18 weights are random. The input is six tokens,

$$
(5,\ 17,\ 99,\ 3,\ 64,\ 17),
$$

and each of the first five positions predicts the token after it. The loss is the mean cross-entropy over those five predictions.

The weights are in 32 bits: each norm weight is $1$ plus $0.1$ times a standard normal, and every other weight is $0.2$ times one, with the seed 3 of `qwen3_train.py`. These are the shapes on the way to the loss.

| Step | Before | After |
|---|---|---|
| the lookup in the table | 6 token ids, `int32`, and the table, $(128,64)$ | $(6,64)$, one row per position |
| two layers and the final norm | $(6,64)$ | $(6,64)$ |
| the output layer, the same table transposed | $(6,64)$ | logits, $(6,128)$ |
| `logits[:-1]` | $(6,128)$ | $(5,128)$ |
| cross-entropy against `ids[1:]`, 5 ids | $(5,128)$ | the loss, one number |

`logits[:-1]` drops the last position because its next token isn't in the input. Without it, six predictions would meet five targets.

The backward pass starts from the loss, with $\overline{\text{loss}}=1$, and ends at 18 gradients, each of the shape of its weight. They are the table, $(128,64)$; in each layer, the packed projection $(128,64)$, the output projection $(64,64)$, the gate and up projection $(192,64)$, the down projection $(64,96)$ and four norm weights, $(64)$ twice and $(16)$ twice; and the final norm, $(64)$.

### 2.2 Build, realise and update

The gradients are 18 new graphs built from the loss graph by the rules. Nothing is calculated until the loss and all 18 gradients are realised together. The compiler then cuts the combined graph into kernels like any other.

| | Kernels |
|---|---|
| forward pass alone | 39 |
| forward and backward pass together | 95 |

One step of gradient descent, $W\leftarrow W-0.05\,\bar W$, changes every weight. The loss falls from 6.3480 to 3.1111.

### 2.3 Compare with a framework that differentiates for itself

The same model was written in PyTorch, in 64 bits, with the same weights, and differentiated by PyTorch's autograd. The two agree.

| Check | Result |
|---|---|
| Loss | 6.3480 in both |
| Largest difference in any of the 18 gradients, relative to that gradient's largest entry | $1.3\times10^{-6}$ |
| Modules loaded by the tinygrad run | no `torch`, no `triton`, no `numpy` |

$1.3\times10^{-6}$ is the rounding of 32-bit arithmetic through two layers.

**On CUDA kernels the step gives the same losses.** tinygrad's CUDA kernels for this program, the forward and the backward pass, were run on a CPU by {doc}`the emulator of the GPU chapter <qwen3_gpu>`. The program launched 207 kernels, and the loss again fell from 6.3480 to 3.1111.

**Can the check fail?** With the sign of one rule reversed, `RECIP` returning $+\bar c\,c^2$, the largest difference rose to 47 times the gradient itself. So the comparison notices a wrong rule.

## Where Qwen3 is not Llama

:::{admonition} Question
:class: question

The Unsloth course derives these gradients by hand for Llama. What does Qwen3 add that Llama doesn't have?
:::

### 3.1 A norm on every head

Qwen3 normalises each query head and each key head before the rotation:

$$
q_h\leftarrow\frac{q_h}{\text{RMS}(q_h)}\circ w_q,\qquad k_h\leftarrow\frac{k_h}{\text{RMS}(k_h)}\circ w_k,
$$

where $\text{RMS}$ is taken over the 16 features of one head. Llama has no such step. Its backward pass is the RMSNorm backward pass again, over 16 features instead of 64, once for every token and head. This is why Qwen3 has 4 norms per layer and Llama 2. {doc}`The Unsloth norm chapter <../unsloth/rms_layernorm>` derives that backward pass by hand, and its box runs it at a head's size.

### 3.2 An embedding that is also the output layer

Qwen3 uses one table twice: to look up each input token, and, transposed, to turn the last hidden states into logits. Both uses send a gradient to the table, and {doc}`the rule for a value used twice <gradient>` adds them.

- The lookup sends a gradient only to the rows of tokens in the input: 5 rows, because token 17 appears twice.
- The output layer sends a gradient to every row, because every token's logit enters the softmax of the loss.

So all 128 rows of the table have a gradient. Llama-2-7B keeps two separate tables, and in Unsloth both are frozen.

## Source code and implementation

### The operations and their rules

:::{admonition} Question
:class: question

The backward pass of a whole model is built from rules for single operations. Which operations does Qwen3 consist of, and what is the rule for each?
:::

#### 1.2 The rules

The rules for the thirteen operations are entries of `pm_gradient`. These are the ones that {doc}`gradient.py <gradient>` doesn't show.

```python
# mixin/gradient.py — pm_gradient
# 1/a: -1/a^2 times the incoming gradient, written with the output ret = 1/a.
(UPat(Ops.RECIP, name="ret"), lambda ctx, ret: (-ctx * ret * ret,)),
(UPat(Ops.LOG2, name="ret"), lambda ctx, ret: (ctx / (ret.src[0] * math.log(2)),)),
# 2^a: the output itself, times ln 2.
(UPat(Ops.EXP2, name="ret"), lambda ctx, ret: (ret * ctx * math.log(2),)),
# sqrt(a): 1 / (2 sqrt(a)), again with the output.
(UPat(Ops.SQRT, name="ret"), lambda ctx, ret: (ctx / (ret*2),)),
(UPat(Ops.ADD), lambda ctx: (ctx, ctx)),
# The condition gets no gradient. Each branch gets the gradient where it was chosen, and 0 elsewhere.
(UPat(Ops.WHERE, name="ret"), lambda ctx, ret: (None, ret.src[0].where(ctx, ctx.const_like(0)), ret.src[0].where(ctx.const_like(0), ctx))),
# A repeat in the forward pass: summed by compute_gradient() to the input's shape.
(UPat(Ops.EXPAND), lambda ctx: (ctx, None)),
# cat() joins pieces: piece i gets slice i of the gradient.
(UPat(Ops.STACK, name="ret"), lambda ctx, ret: tuple(ctx[i] for i in range(len(ret.src)))),
```

`RECIP`, `EXP2` and `SQRT` use `ret`, their own output, where the derivative could be written with the input. $\frac{d}{da}\frac1a=-\frac1{a^2}=-\left(\frac1a\right)^2$, and the output is already in the graph, so no new reciprocal is needed.

#### 1.3 Stop at `DETACH` and at integers

```python
# mixin/gradient.py — compute_gradient() and _no_gradient()
# an int or bool value has no gradient
def _no_gradient(u:UOp) -> bool: return dtypes.is_int(u.dtype) or dtypes.is_bool(u.dtype)
# ...
  if u.op is not Ops.DETACH and not needed_grads.isdisjoint(u.src) and not _no_gradient(u):
```

```python
# mixin/op.py — _softmax()
# The row maximum is detached: nothing behind it is differentiated.
m = self - self.max(axis=axis, keepdim=True).detach()
```

### Run one training step

:::{admonition} Question
:class: question

Do these thirteen rules give the right gradients for the whole model, and does one step of training lower the loss?
:::

#### 2.2 Build, realise and update

```python
# qwen3_train.py — the step
weights = [getattr(o, a) for o, a in params.values()]
loss = loss_fn()
# 18 new graphs, one for each weight. Nothing is computed yet.
grads = loss.gradient(*weights)
# One schedule for the loss and all 18 gradients: 95 kernels.
Tensor.realize(loss, *grads)
```

`Tensor.gradient()` calls `compute_gradient()` with the loss as the root and the weights as targets. `Tensor.backward()` does the same for every tensor in the graph and stores the results in `.grad`. The explicit list here makes the targets visible.

**Don't realise the loss first.** `realize()` replaces a tensor's graph with its buffer. A gradient asked for afterwards finds a buffer with no sources, and every gradient is zero. This is why the loss and the gradients are realised in the same call.

#### 2.3 Check

[qwen3_train_check.py](https://github.com/VerySmallBrain/llm-systems/blob/main/gpu-compilers/source/qwen3_train_check.py) runs `qwen3_train.py`, reads its weights and gradients, and differentiates the same model with PyTorch in 64 bits. It is the only file of this chapter that uses PyTorch, so when the check runs, the module list printed by `qwen3_train.py` shows `torch` as loaded. Run `qwen3_train.py` on its own to see the list without it.

### Where Qwen3 is not Llama

:::{admonition} Question
:class: question

The Unsloth course derives these gradients by hand for Llama. What does Qwen3 add that Llama doesn't have?
:::

#### 3.1 A norm on every head

```python
# qwen3_tinygrad.py — Qwen3Attention.__call__()
# (6, 4, 16) and (6, 2, 16). RMSNorm's mean is over the last axis, the 16 features of one head.
q, k = self.q_norm(q), self.k_norm(k)
```

`RMSNorm` is the same class as the norm of the hidden states. Only the size of the last axis differs, 16 instead of 64, so the same rules produce the same backward graph at a smaller size.

#### 3.2 An embedding that is also the output layer

```python
# qwen3_tinygrad.py — Qwen3ForCausalLM
# The lookup.
hidden_states, residual = self.embed_tokens[input_ids], None
# ...
# The output layer: the same table, transposed.
def compute_logits(self, hidden_states): return hidden_states @ self.embed_tokens.T   # tied weights
```

Both lines read `self.embed_tokens`, the same node. `compute_gradient()` reaches it twice and adds the two gradients, in the line `grads[k] = grads[k] + v if k in grads else v` that {doc}`gradient.py <gradient>` explains.

## What this chapter leaves out

An optimiser with state, such as Adam, and learning-rate schedules. The step here is plain gradient descent, which is enough to check the gradients. Training in 16 bits and the memory that the backward pass needs are not measured. {doc}`The Qwen3 chapter <qwen3>` runs only the forward pass in `bfloat16`.

## Complete source code

```{literalinclude} source/qwen3_train.py
:language: python
```
