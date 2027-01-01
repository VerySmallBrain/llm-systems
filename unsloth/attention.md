# Attention: what Unsloth hands to xFormers or FlashAttention

:::{admonition} Overview
:class: overview

- Unsloth writes its own normalisation, rotation, projections and loss, but not attention. It passes queries, keys and values to a library and takes back one output per token and head.
- At commit `808211931` Unsloth calls `flash-attn` when it is installed and the GPU is an Ampere or newer, and xFormers otherwise. `pyproject.toml` adds `flash-attn` only in its install options whose names end in `_ampere`.
- On an Ampere or newer GPU, FlashAttention computes the attention either way, because xFormers carries a copy of it and prefers it. xFormers' own kernel runs only on older GPUs.
- Both libraries compute attention one tile at a time and keep only one number per query row for the backward pass. The backward pass rebuilds the attention weights instead of storing them.
:::

Source files: [models/llama.py](https://github.com/unslothai/unsloth/blob/808211931/unsloth/models/llama.py), lines 162 to 271, and [models/_utils.py](https://github.com/unslothai/unsloth/blob/808211931/unsloth/models/_utils.py), lines 28 to 42. Both are printed in full on {ref}`the source page <unsloth-models-llama-py>`.

{doc}`The FlashAttention notes <papers>` derive the backward pass element by element and follow one query row through two key blocks. This chapter places that algorithm on the path of P: where the call happens, which library receives it, what shapes go in and out, and what the two runs of each layer during a training step do differently. {doc}`attention.py <../nano-vllm/attention>` in the nano-vLLM course covers the same step for serving, where the library is treated as a black box.

## Model parameters and mathematical objective

| Parameter | Symbol | Value |
| --- | --- | --- |
| Tokens in P | $N$ | $5$ |
| Query heads | $h_q$ | $32$ |
| Key and value heads | $h_{kv}$ | $32$ |
| Features per head | $d$ | $128$ |
| Score scale | $\tau=1/\sqrt d$ | $1/\sqrt{128}=0.0884$ |

The objective is to follow one head of the first decoder layer from its rotated queries and keys, of shape $(5,128)$ each, to its output of shape $(5,128)$, and then back from the gradient of that output to the gradients of the queries, keys and values.

## Attend within one head

:::{admonition} Question
:class: question

Given that every query compares itself with every earlier key, how can the attention output and its gradient be computed without ever storing the $N\times N$ table of attention weights?
:::

### 1.1 Score every query against every key

For one head, with $Q,K\in\mathbb R^{5\times128}$ the rotated queries and keys,

$$
S=\tau\,QK^T\in\mathbb R^{5\times5},\qquad S_{ij}=\tau\sum_{k=0}^{127}Q_{ik}K_{jk}.
$$

Row $i$ belongs to the query of token $T_i$, and column $j$ to the key of token $T_j$. The dot product removes the feature dimension, so the table has one number for each pair of tokens.

**Why the scale?** Each score is a sum of 128 products. If the features are of order 1, the sum grows like $\sqrt{128}$, and the softmax in the next step would put almost all its weight on the largest score. Multiplying by $1/\sqrt{128}$ keeps the scores of order 1 whatever the head size.

### 1.2 Let each token see only the past

A token may only use the tokens before it and itself. The scores above the diagonal are set to $-\infty$, so their exponentials are 0.

$$
S_{ij}=-\infty\quad\text{for }j>i.
$$

| Query | Keys it can see | Scores kept |
| --- | --- | --- |
| $T_0$ | $T_0$ | 1 |
| $T_1$ | $T_0,T_1$ | 2 |
| $T_2$ | $T_0$ to $T_2$ | 3 |
| $T_3$ | $T_0$ to $T_3$ | 4 |
| $T_4$ | $T_0$ to $T_4$ | 5 |

That is $1+2+3+4+5=15$ of the 25 scores in each head.

### 1.3 Normalise each row, then mix the values

$$
P_{ij}=\frac{e^{S_{ij}}}{\sum_k e^{S_{ik}}},\qquad O=PV\in\mathbb R^{5\times128}.
$$

Row $i$ of $O$ is a weighted average of the value rows that token $T_i$ can see, with the weights in row $i$ of $P$. The output has the shape of the queries: attention changes what each token's vector holds, not how many tokens or features there are.

### 1.4 Compute the rows one tile at a time

$P$ has 25 entries per head for P, but a batch of 2,048 tokens gives $2048\times2048=4194304$ per head. In 16 bits that is 8 MiB per head, 256 MiB for the 32 heads of one layer, and 8 GiB for all 32 layers.

FlashAttention never builds $P$. It splits the keys and values into blocks of $B_c$ rows and the queries into blocks of $B_r$ rows, and for each query row it keeps three running quantities while the key blocks go past:

| Quantity | Shape for one head | Meaning |
| --- | --- | --- |
| $m_i$ | one number per query | The largest score seen so far |
| $l_i$ | one number per query | The sum of $e^{S_{ij}-m_i}$ over the keys seen so far |
| $o_i$ | $d$ numbers per query | The sum of $e^{S_{ij}-m_i}v_j$ over the keys seen so far, not yet divided by $l_i$ |

When a new block raises the maximum, both sums are multiplied by $e^{m_{\text{old}}-m_{\text{new}}}$, so that all exponentials stay relative to the same maximum. The new block's terms are then added. After the last block, $o_i$ is divided by $l_i$ once.

**Why do the notes divide after every block?** {doc}`The FlashAttention notes <papers>` follow the first paper, which stores the output already divided by the sum so far. A divided output can't be rescaled by the exponential alone. It has to be multiplied by the old $l$ first, and divided by the new one afterwards.

$$
o_{\text{new}}=\frac{l_{\text{old}}\,e^{m_{\text{old}}-m_{\text{new}}}\,o_{\text{old}}+\sum_{j\in\text{block}}e^{S_{ij}-m_{\text{new}}}v_j}{l_{\text{new}}}.
$$

Version 2 of the library, the one that runs here, avoids the repeated multiplication and division by keeping the undivided sum. Take the notes' example, one query row with four scores in two blocks of two.

| After | $m$ | $l$ | $o$, undivided (the library) | $o$, divided (the notes) |
| --- | --- | --- | --- | --- |
| Block 1 | $2$ | $1.368$ | $(1,\ 0.368)$ | $(0.731,\ 0.269)$ |
| Block 2 | $3$ | $1.585$ | $(1.532,\ 1.135)$ | $(0.966,\ 0.716)$ |
| The last division | | | $(0.966,\ 0.716)$ | Already done |

Both give the softmax of all four scores at once.

:::{admonition} Mix-up
:class: mixup

**First version:** The table said that $o_i$ is already divided by $l_i$, and the text below it multiplied everything by $e^{m_{\text{old}}-m_{\text{new}}}$.

**Corrected:** That factor alone is right only for the undivided sum. With a divided $o$, the example would end at $(0.904,\ 0.693)$ instead of $(0.966,\ 0.716)$.

**The trap:** The paper and the library each have a consistent rule. Taking the table from one and the update from the other reads just as smoothly, and only putting numbers in shows the difference.
:::

**Which loop is on the outside?** The notes load one key block and pass every query block through it. In version 2.3.2, one group of 128 GPU threads owns one block of queries in one head and goes through the key blocks that those queries can see, so $m$, $l$ and $o$ can stay in registers until the block is finished. On an A100, with a causal mask and heads of 128 features, a tile is 128 queries by 64 keys. P's five tokens fit in a single tile per head, so nothing is ever rescaled. A sequence of 2,048 tokens has $16\times32=512$ tiles per head, and the causal mask leaves $2+4+\dots+32=272$ of them to compute.

At the end, each query row keeps only

$$
L_i=m_i+\log l_i=\log\sum_j e^{S_{ij}},
$$

the log of its softmax denominator. For P that is 5 numbers per head instead of 25, and for 2,048 tokens it is 2,048 instead of 4,194,304.

### 1.5 Rebuild the weights for the backward pass

The backward pass receives $dO$, of shape $(5,128)$ per head. {doc}`The FlashAttention notes <papers>` derive the five gradients. Written with the scale,

$$
dV=P^TdO,\qquad dP=dO\,V^T,\qquad dS=P\circ\big(dP-D\mathbf 1^T\big),\qquad dQ=\tau\,dS\,K,\qquad dK=\tau\,dS^TQ,
$$

with $D_i=do_i^To_i$, the dot product of row $i$ of the output with its own gradient.

Every formula needs $P$, and $P$ wasn't kept. The backward pass recomputes one tile of scores at a time from $Q$ and $K$, and turns it into weights with the stored $L$:

$$
P_{ij}=e^{S_{ij}-L_i}.
$$

**Why is this exact?** $L_i$ is the full log-denominator of row $i$, not a running one. Subtracting it gives the final probability directly, with no second pass over the row.

:::{admonition} tinygrad beside Unsloth: attention's backward pass, built by the rules
:class: tg-side

Unsloth hands attention to a library, so it derives nothing here. The {doc}`FlashAttention notes <papers>` derive the backward pass by hand: $dV=P^TdO$, $dP=dO\,V^T$, $dS=P\circ(dP-D\mathbf 1^T)$, $dQ=\tau\,dS\,K$ and $dK=\tau\,dS^TQ$. tinygrad writes attention as ordinary operations and differentiates them with {doc}`its rules <../gpu-compilers/qwen3_training>`. Everything in this box ran on tinygrad v0.15.0 alone, with no PyTorch and no Triton loaded.

**Forward.** The attention of the {doc}`Qwen3 chapter <../gpu-compilers/qwen3>`:

```python
# qwen3_tinygrad.py — flash_attn()
repeat = q.shape[1] // k.shape[1]
k, v = [t.repeat_interleave(repeat, dim=1).transpose(0, 1) for t in (k, v)]
scores = q.transpose(0, 1) @ k.transpose(1, 2) * scale
if causal: scores = (Tensor.arange(k.shape[1]) <= Tensor.arange(q.shape[0]).unsqueeze(1)).where(scores, -float("inf"))
return (scores.softmax(-1) @ v).transpose(0, 1)
```

**In and out.** The check passed $q$ of shape $(7,4,16)$, 7 tokens and 4 query heads of 16 features, and $k$ and $v$ of $(7,2,16)$, 2 key heads, all in 32 bits from a standard normal, with the scale $\tau=16^{-1/2}=0.25$. `repeat_interleave()` copies each key head for its two query heads, $(7,2,16)\longrightarrow(7,4,16)$, and the transposes put the head first, $(4,7,16)$. The scores are $(4,7,7)$, one row of 7 keys for each query of each head, and the mask sets the 21 entries above the diagonal of each head to $-\infty$. Softmax keeps $(4,7,7)$, the product with $v$ gives $(4,7,16)$, and the last transpose returns $O$ to $(7,4,16)$. Without the copy, $(4,7,16)$ would meet $(2,16,7)$, and tinygrad stops with a shape mismatch. The backward pass receives $dO$, $(7,4,16)$, and returns $dq$, $(7,4,16)$, and $dk$ and $dv$, $(7,2,16)$ each.

**Backward.** Each formula of the notes comes from rules that every other box uses.

- $dV=P^TdO$ and $dP=dO\,V^T$: the multiplication and the sum of $P\,V$.
- $dS=P\circ(dP-D\mathbf 1^T)$: softmax is $e^{S-m}\cdot\frac1{\sum e^{S-m}}$. The `RECIP` of the sum sends every entry of the row the same number, which is $D_i$, and `EXP2` multiplies by $P$. The maximum $m$ is detached, as in the loss.
- The mask: `WHERE` gives a masked score no gradient, where the notes' $P_{ij}=0$ does the same.
- $dQ$ and $dK$: the product of $Q$ and $K^T$, with `MUL` by the scale $\tau$.
- The shared key heads: `repeat_interleave()` is an `EXPAND`, so each key head receives the sum of the gradients of its two query heads. The notes treat one head, and Llama-2-7B has no shared heads. Qwen3 and Mistral do.

**What tinygrad keeps.** The notes explain that FlashAttention doesn't store $P$ and rebuilds it from $L_i=\text{lse}_i$. tinygrad doesn't know that trick. For 7 tokens, it wrote 11 kernels for the forward and backward pass together. It stores the scores $S$, each row's maximum and the reciprocal of each row's sum, and five of the kernels compute the exponentials again from them, so $P$ itself is never stored. It does store $dP$ and $dS$, each as large as $S$. It doesn't tile the rows or keep a running maximum, so this is not FlashAttention: every array of scores sits in memory whole, $n\times n$ for each head.

**Checked** against the notes' formulas written out in 64 bits, one head at a time: 7 tokens, 4 query heads, 2 key heads, 16 features and the causal mask. Each entry is the largest difference divided by the largest value of the reference.

| | tinygrad |
|---|---|
| $O$ | $5.3\times10^{-8}$ |
| $dQ$ | $1.3\times10^{-7}$ |
| $dK$, summed over the 2 query heads of each key head | $1.5\times10^{-7}$ |
| $dV$, the same | $5.9\times10^{-8}$ |

xFormers and flash-attn need an NVIDIA GPU, so there is no Unsloth column. The programs are in [side_by_side](https://github.com/VerySmallBrain/llm-systems/tree/main/gpu-compilers/source/side_by_side).
:::

## Source code and implementation

### Attend within one head

:::{admonition} Question
:class: question

Given that every query compares itself with every earlier key, how can the attention output and its gradient be computed without ever storing the $N\times N$ table of attention weights?
:::

#### Choose the library once, at import

```python
# _utils.py — module level, run once when Unsloth is imported
# Get Flash Attention v2 if Ampere (RTX 30xx, A100)
major_version, minor_version = torch.cuda.get_device_capability()
# 8 for an A100 or an RTX 30xx, 7 for a T4 or V100.
if major_version >= 8:
    try:
        from flash_attn import flash_attn_func
        HAS_FLASH_ATTENTION = True
    except:
        # Not installed. Only the _ampere install
        # options in pyproject.toml include it.
        HAS_FLASH_ATTENTION = False
else:
    # Tri Dao's benchmark shows xformers is faster for now.
    HAS_FLASH_ATTENTION = False
pass
# Imported in every case, because the fallback
# and the mask objects come from here.
import xformers.ops.fmha as xformers
xformers_attention = xformers.memory_efficient_attention
from xformers import __version__ as xformers_version
```

**Which library runs?** It depends on how Unsloth was installed. `pyproject.toml` at this commit has these install options.

| Options | xFormers | `flash-attn` |
| --- | --- | --- |
| `cu118`, `cu121`, `cu118_torch211`, `cu121_torch211`, `colab` | Yes | No |
| `cu118_ampere`, `cu121_ampere`, `cu118_ampere_torch211`, `cu121_ampere_torch211`, `colab_ampere` | Yes | Yes |
| `kaggle`, `conda` | No | No |

With `kaggle` or `conda`, the environment has to provide xFormers itself, because `_utils.py` imports it in every case and the import fails without it. Unsloth calls `flash-attn` only where it is installed and the GPU has compute capability 8 or more. On a T4 or a V100, it calls xFormers even with `flash-attn` installed. `from_pretrained()` prints the choice, as `FA = True` or `FA = False`.

**Does `FA = False` mean that FlashAttention doesn't run?** No. `memory_efficient_attention()` is a dispatcher. It holds a list of kernels and uses the first one that accepts the inputs. The version in Unsloth's install options, 0.0.22.post7, ships a compiled copy of FlashAttention 2.3.2 and tries it first. A comment in Unsloth's own xFormers branch, quoted below, says the same: "Also has Flash Attention v2 dispatching".

| GPU | `flash-attn` installed? | Unsloth calls | What computes attention |
| --- | --- | --- | --- |
| T4, V100 | Either | xFormers | xFormers' own kernel, CUTLASS |
| A100, RTX 30xx, RTX 40xx | No | xFormers | FlashAttention 2.3.2, from xFormers |
| A100, RTX 30xx, RTX 40xx | Yes | `flash_attn_func()` | FlashAttention, from `flash-attn` |

The first two rows come from running xFormers' dispatcher itself on P's shapes, strides and types, with the GPU's capability reported as 7.0, 7.5, 8.0, 8.6 and 8.9. That needs no GPU, because the dispatcher looks only at the description of the inputs. On the older two it chose `cutlassF` forwards and `cutlassB` backwards. On the other three it chose `flshattF@v2.3.2` and `flshattB@v2.3.2`, in `bfloat16` and in `float16`. It also explains a line in [Unsloth's own benchmark](https://www.unsloth.ai/blog/mistral-benchmark), which found no noticeable effect from switching to FlashAttention.

:::{admonition} Mix-up
:class: mixup

**First version:** FlashAttention runs only where `flash-attn` is installed. Otherwise attention runs in xFormers, which is something else.

**Corrected:** `flash-attn` decides which package Unsloth calls. On a recent GPU both packages run FlashAttention.

**The trap:** `HAS_FLASH_ATTENTION` looks like the name of an algorithm and is the name of an import. Unsloth's code can't show what a library does with the call, so this had to be read in xFormers.
:::

#### Build the causal mask once per step

The mask is not a tensor. `LlamaForCausalLM_fast_forward()` creates a marker object and passes it down through every layer.

```python
# llama.py — LlamaForCausalLM_fast_forward()
# The trainer passes no mask of its own.
if causal_mask is None:
    # An instruction to xFormers: hide every key
    # after the query. No N x N tensor is made.
    causal_mask = xformers.attn_bias.LowerTriangularMask()
```

xFormers applies it inside its kernel, tile by tile, which is what Section 1.2 needs. A tile that lies entirely above the diagonal holds no visible score at all.

#### 1.1–1.3 Hand the heads to the library

Inside `LlamaAttention_fast_forward()`, the queries and keys have just been rotated by {doc}`rope_embedding.py <rope_embedding>`. Each of $Q$, $K$ and $V$ has shape $(1,32,5,128)$: batch, heads, tokens, features.

```python
# llama.py — LlamaAttention_fast_forward()
# Attention module
# HAS_FLASH_ATTENTION is False without flash-attn
# or on a GPU older than Ampere.
if (not HAS_FLASH_ATTENTION):
    # Xformers memory efficient attention
    # Also has Flash Attention v2 dispatching
    # (batch_size, n_heads, seq_len, head_dim) -> (batch_size, seq_len, n_heads, head_dim)
    # (1, 32, 5, 128) -> (1, 5, 32, 128) each.
    Q = Q.transpose(1, 2)
    K = K.transpose(1, 2)
    V = V.transpose(1, 2)

    # Group query attention
    # Llama-2-7B: n_groups is 1, so this is skipped.
    if n_groups != 1:
        # ... explained below
    pass
    # (1, 5, 32, 128): one output per token and head.
    A = xformers_attention(Q, K, V, attn_bias = causal_mask)
    A = A.view(bsz, q_len, n_heads, head_dim)

elif HAS_FLASH_ATTENTION:
    # Flash Attention
    # (batch_size, n_heads, seq_len, head_dim) -> (batch_size, seq_len, n_heads, head_dim)
    Q = Q.transpose(1, 2)
    K = K.transpose(1, 2)
    V = V.transpose(1, 2)

    # Flash Attention v2 auto supports grouped query attention
    # causal = True does what the mask object does for xFormers.
    A = flash_attn_func(Q, K, V, causal = True)
else:
    # ... PyTorch's own attention, never reached
```

**Why transpose first?** Both libraries take the tokens before the heads, $(B,N,H,d)$. The transpose only exchanges two strides, so no data moves. The library reads each head's $(5,128)$ slice of $Q$ with a stride of $32\times128=4096$ elements between tokens.

**Where are $\tau$ and the softmax?** Inside the call. Neither function is given a scale, and both default to $1/\sqrt d$, which is $1/\sqrt{128}$ here. The scores, the mask, the running maximum and sum of Section 1.4 and the division by $l$ all happen inside the kernel.

**Why can the third branch never run?** The first test is `not HAS_FLASH_ATTENTION` and the second is `HAS_FLASH_ATTENTION`. One of them is always true.

The output is joined back into $(1,5,4096)$ and passed to `apply_lora_o()`, the output projection of {doc}`fast_lora.py <fast_lora>`:

```python
# llama.py — LlamaAttention_fast_forward(), continued
# (1, 5, 32, 128) -> (1, 5, 4096)
attn_output = A.reshape(bsz, q_len, self.hidden_size)
attn_output = self.apply_o(self, attn_output)
# Nobody receives the N x N weights.
attn_weights = None
return attn_output, attn_weights, past_key_value
```

#### 1.4–1.5 Run each layer twice in a training step

{doc}`llama.py <llama>` explains that every decoder layer runs inside `torch.utils.checkpoint.checkpoint()`. So attention is called twice in each layer during one training step.

| Run | When | Gradients recorded? | What the library keeps |
| --- | --- | --- | --- |
| First | The forward pass, for the loss | No | Nothing that survives the layer |
| Second | The backward pass reaches the layer | Yes | $L$ for each query row, with $Q$, $K$, $V$ and $O$, until its backward pass runs |

A run of one training step at this commit on a CPU, described under "Check by running" below, recorded exactly this. With two layers, xFormers' function was called four times: twice with gradients switched off and twice with them on, always with the `LowerTriangularMask`.

The backward pass of attention is the library's own. Unsloth defines no `backward()` for it. When PyTorch reaches the attention output during the second run, it calls the backward of xFormers or FlashAttention, which rebuilds each tile of $P$ from $L$ as Section 1.5 describes, and returns $dQ$, $dK$ and $dV$. $dQ$ and $dK$ then go to {doc}`rope_embedding.py <rope_embedding>`, which rotates them back.

#### Group query attention

Mistral 7B has 32 query heads and 8 key and value heads, so four query heads share each key and value head. For FlashAttention nothing changes, because `flash_attn_func` accepts fewer key and value heads. For xFormers, the code depends on which of the two runs it is in.

```python
# llama.py — LlamaAttention_fast_forward(), the xFormers branch
# Mistral 7B: n_kv_heads = 8, n_groups = 4.
if n_groups != 1:
    # (1, N, 8, 128) -> (1, N, 8, 1, 128)
    K = K  .view(bsz, q_len, n_kv_heads,        1, head_dim)
    V = V  .view(bsz, q_len, n_kv_heads,        1, head_dim)
    # -> (1, N, 8, 4, 128). A view: each key head
    # appears four times with a stride of 0.
    K = K.expand(bsz, q_len, n_kv_heads, n_groups, head_dim)
    V = V.expand(bsz, q_len, n_kv_heads, n_groups, head_dim)
    if hidden_states.requires_grad:
        # Xformers does not support backward, so we have to convert
        # GQA to MQA by cloning K and V
        # The second run: (1, N, 32, 128), copied.
        K = K.reshape(bsz, q_len, n_heads, head_dim) # A copy will be made
        V = V.reshape(bsz, q_len, n_heads, head_dim) # A copy will be made
    else:
        # Xformers does support the forward pass though
        # The first run: queries grouped as (1, N, 8, 4, 128).
        Q = Q.view(bsz, q_len, n_kv_heads, n_groups, head_dim)
pass
```

**Which branch does each run take?** In the first run, gradients are switched off, so the norm's output `hidden_states` doesn't require a gradient and the queries are grouped. In the second run they are switched on, and the keys and values are copied out to one per query head. The comments in the source name the reason: the xFormers version Unsloth targeted could run the grouped layout forwards but not backwards. Its dispatcher confirms it. For the grouped layout it found a forward kernel on every GPU above, and no backward kernel on any.

The run on a small model with 4 query heads and 2 key and value heads confirmed both: the first calls received tensors of shape $(1,5,2,2,16)$, the second $(1,5,4,16)$, and the gradients matched Hugging Face's.

**What does the copy cost?** For Mistral 7B and 2,048 tokens, $K$ and $V$ grow from 8 heads to 32, from 4 MiB each to 16 MiB each in 16 bits. The copy exists only inside one layer's second run.

#### Check by running

Unsloth's unmodified code at this commit ran one training step on a CPU, on a Llama model with 2 layers, a hidden size of 64 and 4 heads of 16 features. Triton's interpreter ran the kernels, and xFormers' function was replaced by PyTorch's own attention with the same causal mask, because xFormers needs an NVIDIA GPU. Every adapter's second matrix was set to random values, so that no gradient was zero by construction.

| Model | Loss, Unsloth | Loss, Hugging Face and PEFT | Largest difference in the 28 adapter gradients |
| --- | --- | --- | --- |
| 4 key and value heads | 4.856474 | 4.856474 | $6.0\times10^{-8}$ |
| 2 key and value heads | 4.751173 | 4.751173 | $4.5\times10^{-8}$ |

With one sign in the norm's backward kernel reversed on purpose, the largest difference rose to 0.064, so the comparison can fail.

This checks Unsloth's side of the call: the layout, the mask, the grouping and which run takes which branch. It doesn't check xFormers or FlashAttention themselves. {doc}`The FlashAttention notes <papers>` check the algorithm they implement against autograd. Their compiled kernels haven't been run, because they need a GPU. What is said above about version 2.3.2 comes from its source, `flash_fwd_kernel.h` and `flash_fwd_launch_template.h`.
