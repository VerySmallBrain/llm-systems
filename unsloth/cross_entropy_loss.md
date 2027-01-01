# cross_entropy_<wbr>loss.py: turning logits into their own gradient

:::{admonition} Overview
:class: overview

- The loss for one token is the log of a sum over the vocabulary, minus one logit.
- Its gradient is the predicted probabilities, with 1 taken away from the correct token.
- The gradient is written over the logits, so the largest tensor in the model never needs a second copy.
:::

Source file: [kernels/cross_entropy_loss.py](https://github.com/unslothai/unsloth/blob/808211931/unsloth/kernels/cross_entropy_loss.py).

{doc}`Supervised fine-tuning <../post-training/sft>` explains why the loss is a cross-entropy and why prompt tokens are masked. {doc}`llama.py <llama>` lined up the labels with the logits. This chapter begins with P's logits, of shape $(1,5,32000)$, and its shifted labels, $[-100,T_2,T_3,T_4,-100]$.

## Compute the loss and its gradient

:::{admonition} Question
:class: question

A row holds 32000 logits and one correct token. What is the loss for that row, and how does it change with each of the 32000 logits?
:::

### 1.1 Compute the loss of one row

Consider the row of one token. Let $x\in\mathbb R^{32000}$ denote its logits, $v\in\{0,\ldots,31999\}$ a vocabulary ID and $y$ the ID of the correct next token. Softmax turns the logits into probabilities.

$$
p_v=\frac{e^{x_v}}{\sum_{u=0}^{31999}e^{x_u}},\qquad\sum_{v=0}^{31999}p_v=1.
$$

The loss is minus the log of the probability given to $y$.

$$
\ell=-\log p_y=\underbrace{\log\sum_{u=0}^{31999}e^{x_u}}_{\operatorname{lse}(x)}-x_y.
$$

**The softmax has gone.** The log of a quotient is a difference, so the loss needs one sum over the vocabulary and one logit. The sum is called the log-sum-exp.

$$
\underbrace{x}_{32000}\longrightarrow\underbrace{\operatorname{lse}(x)}_{1}\longrightarrow\underbrace{\ell}_{1}
$$

### 1.2 Keep the exponentials in range

A logit of 100 has an exponential of about $10^{43}$, which is too large for a 32-bit number. The result would be infinite. Subtracting the row's largest logit, $m$, before taking the exponentials avoids this.

$$
\operatorname{lse}(x)=m+\log\sum_u e^{x_u-m}.
$$

The largest exponent is now 0, so the largest term in the sum is 1. For the logits $(1000,999)$, the direct calculation gives infinity and this one gives $1000.31$.

### 1.3 Differentiate the loss

Differentiate the two parts separately. The derivative of the log-sum-exp with respect to $x_v$ is the probability $p_v$. The derivative of $x_y$ is 1 for the correct token and 0 for the others.

$$
\frac{\partial\ell}{\partial x_v}=p_v-\mathbf 1\{v=y\},\qquad
p_v=e^{x_v-\operatorname{lse}(x)}.
$$

The second equation recovers any one probability from its own logit and the log-sum-exp, without repeating the sum.

**Reduce the vocabulary to three tokens.** Their logits are $(2,1,0.1)$, and token 0 is correct.

| | Token 0 | Token 1 | Token 2 |
| --- | --- | --- | --- |
| Logit $x_v$ | $2$ | $1$ | $0.1$ |
| Probability $p_v$ | $0.659$ | $0.242$ | $0.099$ |
| Gradient | $-0.341$ | $0.242$ | $0.099$ |

The log-sum-exp is $2.417$, so the loss is $2.417-2=0.417$. Training moves against the gradient. It raises the logit of the correct token and lowers the others in proportion to the probability they were given. The three gradients add up to zero.

**The same result through the softmax.** The {doc}`FlashAttention notes <papers>` differentiate a softmax in general. For one row, with $dp$ the gradient of the probabilities,

$$
dx_v=p_v\,(dp_v-D),\qquad D=\sum_u p_u\,dp_u.
$$

Here the loss reads only one probability, $\ell=-\log p_y$. So $dp_v=-1/p_y$ for $v=y$, and $dp_v=0$ for every other token. The shared number is

$$
D=p_y\cdot\Big(-\frac1{p_y}\Big)=-1,
$$

and substituting,

$$
dx_v=p_v\Big(-\frac{\mathbf 1_{\{v=y\}}}{p_y}+1\Big)=p_v-\mathbf 1_{\{v=y\}}.
$$

The two routes agree. The direct one is what the kernel uses, because it never forms $dp$ or a division by $p_y$, which could be a very small number.

### 1.4 Average over the tokens that count

P has three supervised rows. With $\ell_i$ denoting the loss of row $i$, the final loss is

$$
C=\frac{0+\ell_1+\ell_2+\ell_3+0}{3}.
$$

Consequently, the gradient of each supervised row is divided by 3, and an ignored row has a gradient of zero.

:::{admonition} tinygrad beside Unsloth: the logits' own gradient, built by the rules
:class: tg-side

Unsloth's kernel writes $dC/dx=p-\text{onehot}$ straight from Section 1.3's result, with no logarithm and no division by $p_y$. tinygrad reaches the same numbers through the logarithm and the exponential, using {doc}`their rules <../gpu-compilers/qwen3_training>`. Everything in this box ran on tinygrad v0.15.0 alone, with no PyTorch and no Triton loaded.

**Forward.** tinygrad's own loss, with Unsloth's rule for ignored labels:

```python
# tinygrad — the loss over the rows whose label isn't -100
loss = logits.sparse_categorical_crossentropy(labels, ignore_index=-100)
```

```python
# tinygrad, mixin/op.py — sparse_categorical_crossentropy(), shortened
log_probs = self.log_softmax()
loss_mask = Y.ne(ignore_index)
y = Y.unsqueeze(-1)._one_hot_along_dim(self.shape[-1], dim=-1)
loss = (log_probs * y).sum(-1)
unreduced = loss_mask.where(loss, 0)
return -unreduced.sum() / loss_mask.sum()
```

`log_softmax()` is $x_j-m-\log\sum_ke^{x_k-m}$, with the row's largest logit $m$ detached. So the loss is Section 1.4's average of $\ell_i=\text{lse}_i-x_{i,y_i}$ over the rows that count.

**In and out.** The check passed logits $x$ of shape $(5,50)$ in 32 bits, 3 times a standard normal, and labels $(-100,3,17,42,-100)$ in `int32`, so $n=3$ rows count. `log_softmax()` keeps the shape, $(5,50)$. The one-hot rows are $(5,50)$, and the sum over classes gives one log-probability per row, $(5,)$. `where()` sets the two ignored rows to 0, and the sum divided by $n$ gives the loss, one number. Without the mask, a label of $-100$ matches no class, so its row already adds 0, but the division is by 5 instead of 3: on these logits, tinygrad's loss was then $0.6$ times the right one. The backward pass starts from the loss, with a gradient of 1, and returns $dx$ of shape $(5,50)$, whose first and last rows are 0. This chapter's own example has logits of $(5,32000)$, converted to 32 bits.

**Backward, one rule at a time**, for one row that counts, among $n$ such rows.

1. The mean: the row's loss receives $\frac1n$. `WHERE` gives an ignored row 0.
2. `MUL` by the one-hot row and the sum over classes: $\log p_y$ receives $-\frac1n$, every other $\log p_j$ receives 0.
3. $\log p_j=x_j-m-\text{lse}$: $x_y$ receives $-\frac1n$ directly, and $\text{lse}$ receives $+\frac1n$.
4. `LOG2` and `MUL` by $\ln2$: the sum of exponentials $S$ receives $\frac1{nS}$. The sum copies it to every class, and `EXP2` multiplies by $e^{x_j-m}$. So $x_j$ receives $\frac1n\,e^{x_j-m}/S=\frac1n\,p_j$.
5. $m$ is detached and receives nothing. It doesn't need to, because every $p_j$ is unchanged when the whole row moves.

$$
dx_j=\frac1n\big(p_j-\mathbf 1_{\{j=y\}}\big),
$$

Section 1.3 and 1.4 together. The division by $p_y$ that Section 1.3 avoids never appears here either: the rule for $\log$ divides by $S$, a sum of exponentials relative to the largest, which is at least 1.

**Kernels.** For 5 rows of 50 classes, tinygrad writes six. In order, they find each row's largest logit, count the labels that aren't $-100$, add up the exponentials, compute the loss, give each row its factor, $\frac1{nS}$ or 0, and finally write $dx$, computing every exponential again from the stored maximum and sum. Unsloth does the same in two: its forward kernel stores one number per row, $\text{lse}$, and its backward kernel computes each $p_j=e^{x_j-\text{lse}}$ again from it. Both recompute the probabilities rather than store them. Unsloth writes $dx$ over the logits. tinygrad writes a new array.

**An empty batch behaves the same.** With every label $-100$, tinygrad's loss is $0/0$, NaN, and every gradient is 0, as the check at the end of this chapter reports for Unsloth.

**Checked** against PyTorch's `cross_entropy` with `ignore_index=-100` in 64 bits, on 5 rows of 50 classes with labels $(-100, 3, 17, 42, -100)$. Each entry is the largest difference divided by the largest value of the reference.

| | tinygrad | Unsloth's kernels |
|---|---|---|
| loss | $2.6\times10^{-8}$ | $9.3\times10^{-8}$ |
| $dx$ | $9.3\times10^{-8}$ | $3.2\times10^{-7}$ |

The programs are in [side_by_side](https://github.com/VerySmallBrain/llm-systems/tree/main/gpu-compilers/source/side_by_side).
:::

## Source code and implementation

```python
import triton
import triton.language as tl
import torch
from .utils import calculate_settings, MAX_FUSED_SIZE
from transformers.models.llama.modeling_llama import logger


@triton.jit
def _cross_entropy_forward(logits_ptr, logits_row_stride,
                           loss_ptr,
                           lse_ptr,
                           labels_ptr,
                           n_cols,
                           BLOCK_SIZE: tl.constexpr,):
    """
        Cross Entropy Loss = 1/n sum [ -yi log(Pi) ]
        Pi = exp(xi) / sum(exp(xi))
        CE_i = -y log(p) = -y log[ exp(x) / sum(exp(x)) ]
             = -y [ x - log[sum(exp(x))] ]
             = y * (log[sum(exp(x))] - x)
        If y == 0: CE_i = 0
        If y == 1: CE_i = logsumexp - x
    """
    row_idx = tl.program_id(0)
    logits_ptr += row_idx * logits_row_stride
    loss_ptr   += row_idx
    lse_ptr    += row_idx
    labels_ptr += row_idx

    col_offsets = tl.arange(0, BLOCK_SIZE)
    mask = col_offsets < n_cols

    # TODO: Fixup int32 locations to int64
    label_idx = tl.load(labels_ptr).to(tl.int32)
    logits = tl.load(logits_ptr + col_offsets, mask = mask, other = -float("inf")).to(tl.float32)
    max_logits = tl.max(logits, 0)
    # Maximum stops overflow
    lse = tl.log(tl.sum(tl.exp(logits - max_logits), 0)) + max_logits
    tl.store(lse_ptr, lse)

    if label_idx != -100:
        logits_label = tl.load(logits_ptr + label_idx).to(tl.float32)
        loss = lse - logits_label
    else:
        loss = 0.0
    tl.store(loss_ptr, loss)
pass


@triton.jit
def _cross_entropy_backward(logits_ptr, logits_row_stride,
                            dloss_ptr,   dloss_row_stride,
                            lse_ptr,
                            labels_ptr,
                            n_cols,
                            BLOCK_SIZE: tl.constexpr,):
    """
        CE_i = -y log(P) = y * (log[sum(exp(x))] - x)
        dC/dx = d/dx (y * log[sum(exp(x))] - x * y)

        From https://en.wikipedia.org/wiki/LogSumExp
        d/dx logsumexp = exp(x) / sum(exp(x)) = softmax(x)

        dC/dx = y * exp(x) / sum(exp(x)) - d/dx (x * y)
        dC/dx = y * exp[ log[exp(x) / sum(exp(x))] ] using x = exp(log(x)) trick
        dC/dx = y * exp[x - logsumexp] - d/dx (x * y)

        If y == 0: dC/dx = 0
        If y == 1 and x == label: dC/dlabel = exp[x - logsumexp] - 1
        If y == 1 and x != label: dC/dx     = exp[x - logsumexp]
    """
    row_idx = tl.program_id(0)
    logits_ptr += row_idx * logits_row_stride
    dloss_ptr  += row_idx *  dloss_row_stride
    col_offsets = tl.arange(0, BLOCK_SIZE)
    mask = col_offsets < n_cols
    # TODO: Fixup int32 locations to int64
    label_idx = tl.load(labels_ptr + row_idx).to(tl.int32)

    if label_idx != -100:
        dloss = tl.load(dloss_ptr)
    else:
        dloss = 0.0
    logits = tl.load(logits_ptr + col_offsets, mask = mask, other = 0).to(tl.float32)
    lse = tl.load(lse_ptr + row_idx)
    probs = tl.exp(logits - lse)

    probs = tl.where(col_offsets == label_idx, probs - 1.0, probs)
    tl.store(logits_ptr + col_offsets, dloss * probs, mask = mask)
pass


class Fast_CrossEntropyLoss(torch.autograd.Function):
    @staticmethod
    def forward(ctx, logits, labels):
        n_rows, n_cols = logits.shape
        BLOCK_SIZE, num_warps = calculate_settings(n_cols)
        losses    = torch.empty(n_rows, dtype = torch.float32, device = "cuda")
        logsumexp = torch.empty(n_rows, dtype = torch.float32, device = "cuda")

        _cross_entropy_forward[(n_rows,)](
            logits, logits.stride(0),
            losses,
            logsumexp,
            labels,
            n_cols,
            BLOCK_SIZE = BLOCK_SIZE,
            num_warps  = num_warps,
        )

        ctx.BLOCK_SIZE = BLOCK_SIZE
        ctx.num_warps = num_warps
        ctx.save_for_backward(logits, logsumexp, labels)
        return losses
    pass

    @staticmethod
    def backward(ctx, dlosses):
        logits, logsumexp, labels = ctx.saved_tensors
        n_rows, n_cols = logits.shape

        _cross_entropy_backward[(n_rows,)](
            logits,   logits.stride(0),
            dlosses, dlosses.stride(0),
            logsumexp,
            labels,
            n_cols,
            BLOCK_SIZE = ctx.BLOCK_SIZE,
            num_warps  = ctx.num_warps,
        )
        return logits, None, None,
    pass
pass


slow_cross_entropy_loss = torch.nn.functional.cross_entropy
def fast_cross_entropy_loss(logits, labels):
    """
    Arguments:
        logits: (batch, seq_len, vocab_size)
        labels: (batch, seq_len,)
    Returns:
        losses: float
    """
    batch, seq_len, d = logits.shape
    assert(labels.shape == (batch, seq_len))

    # Prelim support Qwen, Deepseek other large vocab sizes > 2^16
    if d > MAX_FUSED_SIZE:
        logger.warning_once(
            f"Unsloth: Vocab size of {d} exceeds the max CUDA blocksize of {MAX_FUSED_SIZE}.\n"\
            "For now, Unsloth will use Pytorch's CrossEntropyLoss, which will entail a\n"\
            "25% increase in memory usage and be slower. Make an issue on \n"\
            "Unsloth's Github page if you want a faster and more memory efficient kernel!"
        )
        loss = slow_cross_entropy_loss(
            logits.float().view(batch*seq_len, d), # Must cast to float32 for numerical stability
            labels.view(-1),
        )
        return loss
    else:
        loss = Fast_CrossEntropyLoss.apply(
            logits.view(batch*seq_len, d),
            labels.view(-1),
        )
        n_items = torch.count_nonzero(labels != -100)
        return loss.sum() / n_items
    pass
pass
```

### Compute the loss and its gradient

:::{admonition} Question
:class: question

A row holds 32000 logits and one correct token. What is the loss for that row, and how does it change with each of the 32000 logits?
:::

#### 1.4 Flatten the batch and average the result

`LlamaForCausalLM_fast_forward()` calls this function with the logits and the shifted labels.

```python
# cross_entropy_loss.py — fast_cross_entropy_loss()
# logits: (1, 5, 32000) in bfloat16.
# labels: [[-100, T2, T3, T4, -100]]
def fast_cross_entropy_loss(logits, labels):
    batch, seq_len, d = logits.shape
    # (1, 5) == (1, 5). One label for every row.
    assert(labels.shape == (batch, seq_len))

    # Prelim support Qwen, Deepseek other large vocab sizes > 2^16
    # 32000 > 65536 is false,
    # so take the else branch.
    if d > MAX_FUSED_SIZE:
        # ... PyTorch's own loss,
        # discussed at the end
    else:
        # Five losses. The first
        # and the last are 0.
        loss = Fast_CrossEntropyLoss.apply(
            # (5, 32000)
            logits.view(batch*seq_len, d),
            # (5,)
            labels.view(-1),
        )
        # 3
        n_items = torch.count_nonzero(labels != -100)
        # (0 + l1 + l2 + l3 + 0) / 3
        return loss.sum() / n_items
```

The last line is ordinary PyTorch, so PyTorch supplies its gradient. It sends $1/3$ back to each of the five losses, including the two that are zero.

#### Launch one program for each row

```python
# cross_entropy_loss.py — Fast_CrossEntropyLoss.forward()
# logits: (5, 32000). labels: (5,).
def forward(ctx, logits, labels):
    n_rows, n_cols = logits.shape
    # 32000 rounds up to 32768, with 32 warps.
    BLOCK_SIZE, num_warps = calculate_settings(n_cols)
    # Two 32-bit numbers for each row.
    losses    = torch.empty(n_rows, dtype = torch.float32, device = "cuda")
    logsumexp = torch.empty(n_rows, dtype = torch.float32, device = "cuda")

    # Five programs.
    _cross_entropy_forward[(n_rows,)](
        logits, logits.stride(0),
        losses,
        logsumexp,
        labels,
        n_cols,
        BLOCK_SIZE = BLOCK_SIZE,
        num_warps  = num_warps,
    )

    ctx.BLOCK_SIZE = BLOCK_SIZE
    ctx.num_warps = num_warps
    # The logits themselves,
    # not the probabilities.
    ctx.save_for_backward(logits, logsumexp, labels)
    return losses
```

#### 1.1–1.2 Compute the loss of one row

Follow program 1, whose label is $T_2$. The comments also carry the three-token vocabulary from Section 1.3.

```python
# cross_entropy_loss.py — _cross_entropy_forward(), program 1
def _cross_entropy_forward(logits_ptr, logits_row_stride,
                           loss_ptr,
                           lse_ptr,
                           labels_ptr,
                           n_cols,
                           BLOCK_SIZE: tl.constexpr,):
    # 1
    row_idx = tl.program_id(0)
    # 1 * 32000 = 32000, where row 1 begins.
    logits_ptr += row_idx * logits_row_stride
    # The other three have one
    # number for each row.
    loss_ptr   += row_idx
    lse_ptr    += row_idx
    labels_ptr += row_idx

    # 0 to 32767
    col_offsets = tl.arange(0, BLOCK_SIZE)
    # False for the last 768.
    mask = col_offsets < n_cols

    # The ID of T2.
    label_idx = tl.load(labels_ptr).to(tl.int32)
    # The whole row. The last 768
    # positions become -inf.
    logits = tl.load(logits_ptr + col_offsets, mask = mask, other = -float("inf")).to(tl.float32)
    # max(2, 1, 0.1) = 2
    max_logits = tl.max(logits, 0)
    # Maximum stops overflow
    # log(e^0 + e^-1 + e^-1.9) + 2 =
    # 0.417 + 2 = 2.417
    lse = tl.log(tl.sum(tl.exp(logits - max_logits), 0)) + max_logits
    # Keep one number for the backward pass.
    tl.store(lse_ptr, lse)

    # Programs 1, 2 and 3 enter this branch.
    if label_idx != -100:
        # One more read, at the correct token. 2
        logits_label = tl.load(logits_ptr + label_idx).to(tl.float32)
        # 2.417 - 2 = 0.417
        loss = lse - logits_label
    else:
        # Programs 0 and 4.
        loss = 0.0
    tl.store(loss_ptr, loss)
```

**Why is `other` minus infinity here, when the other kernels use zero?** The block has 32768 positions and the row has 32000 logits, so 768 positions have nothing behind them. `tl.load()` fills them with `other`. The kernel then adds up exponentials. Zero would add 768 extra terms to the sum, as if the vocabulary had 768 more tokens with a logit of 0. The exponential of minus infinity is 0, so these positions add nothing.

#### 1.3–1.4 Compute the gradient of one row

```python
# cross_entropy_loss.py — _cross_entropy_backward(), program 1
# ... the arguments,
# and the same row and mask as above
label_idx = tl.load(labels_ptr + row_idx).to(tl.int32)

if label_idx != -100:
    # 1/3, from the average.
    dloss = tl.load(dloss_ptr)
else:
    # Programs 0 and 4 replace their 1/3 with 0.
    dloss = 0.0
# (2, 1, 0.1)
logits = tl.load(logits_ptr + col_offsets, mask = mask, other = 0).to(tl.float32)
# 2.417, from the forward pass.
lse = tl.load(lse_ptr + row_idx)
# (0.659, 0.242, 0.099)
probs = tl.exp(logits - lse)

# Take 1 from the correct token:
# (-0.341, 0.242, 0.099)
probs = tl.where(col_offsets == label_idx, probs - 1.0, probs)
# logits: (2, 1, 0.1) -> (-0.114, 0.081, 0.033)
tl.store(logits_ptr + col_offsets, dloss * probs, mask = mask)
```

`dloss` is the gradient of the final loss with respect to this row's loss. Multiplying by it applies the average from Section 1.4. For the two ignored rows it is 0, so their whole row becomes zero whatever the probabilities are.

**Why was the log-sum-exp saved, and not the probabilities?** The probabilities are another 32000 numbers for each row, as many as the logits. The log-sum-exp is a single number, and with it the kernel can recompute each probability from its own logit.

**Why is `other = 0` safe this time?** This kernel does no sum. The result is stored with the same mask, so whatever is computed at the last 768 positions is never written.

### Write the gradient over the logits

:::{admonition} Question
:class: question

For a batch of 2,048 tokens the logits take 125 MiB. How many tensors of that size does the loss need?
:::

#### Return the same tensor

```python
# cross_entropy_loss.py — Fast_CrossEntropyLoss.backward()
# dlosses = [1/3, 1/3, 1/3, 1/3, 1/3]
def backward(ctx, dlosses):
    logits, logsumexp, labels = ctx.saved_tensors
    # 5, 32000
    n_rows, n_cols = logits.shape

    # logits is both the input and the output.
    _cross_entropy_backward[(n_rows,)](
        logits,   logits.stride(0),
        dlosses, dlosses.stride(0),
        logsumexp,
        labels,
        n_cols,
        BLOCK_SIZE = ctx.BLOCK_SIZE,
        num_warps  = ctx.num_warps,
    )
    # By now, logits holds the gradient
    # of the logits.
    return logits, None, None,
```

The LM head's backward pass takes the gradient from here. The final norm and the LM head are frozen, so the only thing they need to pass on is the gradient of their input.

**What does the caller's `outputs.logits` contain now?** The gradient as well. The model returned that tensor to the trainer, and both names refer to the same memory. Comparing it before and after `loss.backward()` confirms this. If you want the logits for a metric, copy them before the backward pass.

**Would PyTorch notice if `backward()` ran twice?** Not here. {doc}`fast_lora.py <fast_lora>` overwrites $X$ with one of PyTorch's own operations, so PyTorch can tell that a saved tensor has changed. This tensor is changed by a Triton kernel, which writes to memory without telling PyTorch. Running the loss alone, keeping the graph and calling `backward()` a second time returns a different gradient and raises no error, because the kernel has treated the first gradient as logits.

#### Count the copies

Hugging Face 4.36 prepares the same step with two lines that each produce a large tensor.

```python
# transformers — LlamaForCausalLM.forward(), version 4.36
# Every logit, converted to 32 bits.
logits = logits.float()
# ...
# All rows except the last,
# copied into new memory.
shift_logits = logits[..., :-1, :].contiguous()
```

| For 2,048 tokens | Hugging Face | Unsloth |
| --- | --- | --- |
| Logits in 16 bits | 125 MiB | 125 MiB |
| All logits converted to 32 bits | 250 MiB | – |
| A copy with the last row removed | 250 MiB | – |
| Log-sum-exp, one number per row | – | 8 KiB |
| Gradient | A new tensor | Written over the logits |

Unsloth's kernel also does its arithmetic in 32 bits, but only one row at a time inside each program. Its own [benchmark](https://www.unsloth.ai/blog/mistral-benchmark) shows what this step is for. It cut the peak memory by 17.8% and the time by only 0.4%.

This is also why {doc}`llama.py <llama>` shifts the labels instead of the logits. A shortened copy of the logits would be a new tensor, and the original would stay alive beside it.

### Fall back for a large vocabulary

:::{admonition} Question
:class: question

What happens when a row of logits is too long for one Triton program?
:::

```python
# cross_entropy_loss.py — fast_cross_entropy_loss(), d = 151936
# 151936 > 65536
if d > MAX_FUSED_SIZE:
    # ... a warning, shown once
    # torch.nn.functional.cross_entropy
    loss = slow_cross_entropy_loss(
        # A 32-bit copy of every logit.
        logits.float().view(batch*seq_len, d), # Must cast to float32 for numerical stability
        labels.view(-1),
    )
    return loss
```

One program has to hold a whole row, because it adds up the whole row. Llama's 32000 tokens fit. Qwen3 has 151936, which is over the limit, so a model with that vocabulary would use PyTorch's own loss. The answer is the same, and the 32-bit copy of the logits comes back.

#### Check by running

The file at commit `808211931` ran unchanged on a CPU, with Triton's interpreter, against PyTorch's `cross_entropy()`, with the first row of each case labelled $-100$.

| Rows | Vocabulary | Path | Largest difference, loss | Largest difference, gradient |
| --- | --- | --- | --- | --- |
| 5 | 32000, P's | Kernel | $9.5\times10^{-7}$ | $1.9\times10^{-10}$ |
| 3 | 7 | Kernel | $0$ | $3.0\times10^{-8}$ |
| 4 | 65536, the largest block | Kernel | $9.5\times10^{-7}$ | $2.6\times10^{-10}$ |
| 2 | 65537 | PyTorch, with the warning | – | – |

The three-token row of Section 1.3 gave a loss of 0.417 and the gradient $(-0.341,\ 0.242,\ 0.099)$. The logits $(1000,999)$ with token 1 correct gave $1000.313-999=1.313$, with no overflow.

**What if every label in the batch is $-100$?** Then `n_items` is 0, and `loss.sum() / n_items` is $0/0$. The run returned a loss of NaN, and so did PyTorch's own loss for the same batch. The gradients were all zero, because the backward kernel multiplies every ignored row by 0 before `dlosses` is used. A trainer that logs the loss shows NaN for such a step even though the weights don't change. It can happen when the prompt fills the whole example, so that no answer token is left after truncation.
