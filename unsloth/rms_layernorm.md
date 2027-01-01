# rms_layernorm.py: a gradient through a shared scale

:::{admonition} Overview
:class: overview

- RMSNorm divides a token's features by one shared number, so every output depends on every input.
- The gradient is therefore a rescaled copy of what arrives, with the part that points along the input removed.
- One Triton program handles one token in each direction. The forward pass leaves one number per token for the backward pass.
:::

Source file: [kernels/rms_layernorm.py](https://github.com/unslothai/unsloth/blob/808211931/unsloth/kernels/rms_layernorm.py).

{doc}`layernorm.py <../nano-vllm/layernorm>` explains the forward calculation. This chapter uses the same symbols and derives the gradient. Each decoder layer normalises its hidden states twice, before attention and before the MLP, and the model does so once more before the LM head.

## Differentiate through the shared scale

:::{admonition} Question
:class: question

Every output feature is divided by a number that depends on all 4096 inputs. Given that changing one input moves every output, how can the gradient be computed without a $4096\times4096$ matrix for each token?
:::

### 1.1 Normalise one token

Each token is normalised on its own, so consider one row of the hidden states. Let $x\in\mathbb R^{4096}$ denote its features, $w\in\mathbb R^{4096}$ the learned weights and $i,j\in\{0,\ldots,4095\}$ feature indices. With $H=4096$,

$$
a=\frac{1}{\sqrt{\frac1H\sum_{j=0}^{4095}x_j^2+\epsilon}},\qquad y_i=a\,x_i\,w_i.
$$

$a$ is the reciprocal of the root mean square. **It is one number for the whole token**, and every output feature is multiplied by it.

### 1.2 Find both paths from one input

The input $x_i$ affects the loss along two paths.

1. **Directly.** It appears in its own output, $y_i=a\,x_iw_i$.
2. **Through the scale.** It changes $a$, and $a$ multiplies all 4096 outputs.

For the second path, differentiate $a$ with respect to $x_i$.

$$
\frac{\partial a}{\partial x_i}=-\frac{a^3x_i}{H}.
$$

The steps are short. Write the mean of the squares as $s=\frac1H\sum_j x_j^2$, so that $a=(s+\epsilon)^{-1/2}$. Only one term of the sum contains $x_i$, so $\partial s/\partial x_i=2x_i/H$. Then

$$
\frac{\partial a}{\partial x_i}
=-\tfrac12(s+\epsilon)^{-3/2}\cdot\frac{2x_i}{H}
=-\frac{a^3x_i}{H},
$$

because $(s+\epsilon)^{-3/2}=a^3$.

The minus sign says that a larger input raises the root mean square, so every output is divided by more.

### 1.3 Add the two paths

This is the same kind of derivation as the {doc}`FlashAttention notes <papers>`, element by element. Fix one input feature $x_i$ and ask which outputs it reaches. Through $a$ it reaches every output $y_j$, so the index that stays free, and that the chain rule sums over, is $j$.

$$
y_j=a\,x_j\,w_j
$$

Apply the chain rule

$$
\frac{\partial\phi}{\partial x_i}
=
\sum_j
\frac{\partial\phi}{\partial y_j}
\frac{\partial y_j}{\partial x_i}
$$

Both $a$ and $x_j$ can depend on $x_i$, so the product rule gives two terms. $x_j$ depends on $x_i$ only when $j=i$.

$$
\frac{\partial y_j}{\partial x_i}
=w_j\Big(a\,\mathbf 1_{\{j=i\}}+x_j\frac{\partial a}{\partial x_i}\Big)
=w_j\Big(a\,\mathbf 1_{\{j=i\}}-\frac{a^3x_ix_j}{H}\Big)
$$

Rewrite, with $dy_j=\partial\phi/\partial y_j$ and $dx_i=\partial\phi/\partial x_i$

$$
dx_i
=\sum_j dy_j\,w_j\,a\,\mathbf 1_{\{j=i\}}-\sum_j dy_j\,w_j\frac{a^3x_ix_j}{H}
=a\,w_i\,dy_i-\frac{a^3x_i}{H}\sum_j x_jw_j\,dy_j
$$

The first sum keeps only its $j=i$ term. The second can't be simplified, because every output passes back through $a$. In matrix form, the Jacobian of one token is

$$
J=\frac{\partial y}{\partial x}=a\operatorname{diag}(w)-\frac{a^3}{H}\,(w\circ x)\,x^T,
\qquad dx=J^Tdy,
$$

a diagonal matrix minus a matrix of rank one. The softmax Jacobian in the FlashAttention notes has the same shape, $\operatorname{diag}(P_i)-P_iP_i^T$, and the same thing happens to it: the rank-one part collapses to one shared number per row.

Let $dy\in\mathbb R^{4096}$ be the gradient that arrives at the token's output. The direct path contributes $a\,w_i\,dy_i$. The path through the scale collects the effect of $a$ on every output $j$.

$$
dx_i=a\,w_i\,dy_i-\frac{a^3x_i}{H}\sum_{j=0}^{4095}x_jw_j\,dy_j.
$$

Let $\hat x=a\,x$ denote the normalised input before the weights are applied. Two of the three factors of $a$ go into $\hat x_i$ and $\hat x_j$, which leaves

$$
dx_i=a\Big(w_i\,dy_i-\frac{\hat x_i}{H}\underbrace{\sum_{j=0}^{4095}w_j\,dy_j\,\hat x_j}_{\text{one number}}\Big).
$$

**This is where the large matrix disappears.** The full table of derivatives $\partial y_j/\partial x_i$ would have $4096\times4096=16777216$ entries for each token. The sum above doesn't depend on $i$. It is computed once for each token and used for all 4096 features.

### 1.4 See what the subtraction removes

Reduce the token to two features, $x=(3,4)$. Take weights of 1, no $\epsilon$, and an arriving gradient of $dy=(1,0)$.

| Step | Calculation | Value |
| --- | --- | --- |
| Mean of the squares | $(9+16)/2$ | $12.5$ |
| $a$ | $1/\sqrt{12.5}$ | $0.283$ |
| $\hat x$ | $0.283\times(3,4)$ | $(0.849,\ 1.131)$ |
| $\sum_j w_j\,dy_j\hat x_j$ | $1\times0.849+0$ | $0.849$ |
| $dx_0$ | $0.283\,(1-0.849\times0.849/2)$ | $0.181$ |
| $dx_1$ | $0.283\,(0-1.131\times0.849/2)$ | $-0.136$ |

Now multiply this gradient by the input, feature by feature, and add. The result is $3(0.181)+4(-0.136)=0$.

**Why is the gradient at right angles to the input?** Making $x$ twice as long doubles its root mean square as well, so the output stays the same. Moving along $x$ can't change the loss, and the gradient has nothing in that direction. The subtraction in Section 1.3 is what removes it. With $\epsilon$ included, this is very nearly true instead of exactly.

:::{admonition} tinygrad beside Unsloth: the same gradient, built by rules
:class: tg-side

The derivation above is Unsloth's, worked out by hand and written into a Triton kernel. tinygrad gets the same formula without anyone deriving it: it applies {doc}`one small rule for each operation <../gpu-compilers/qwen3_training>` to the forward pass. Everything in this box ran on tinygrad v0.15.0 alone, with no PyTorch and no Triton loaded.

**Forward.** The RMSNorm of the {doc}`Qwen3 chapter <../gpu-compilers/qwen3>`, one line:

```python
# qwen3_tinygrad.py — RMSNorm.__call__()
out = x * (x.square().mean(-1, keepdim=True) + self.eps).rsqrt() * self.weight
```

In the graph that is eight operations: `MUL` for $x_jx_j$, a sum and a `MUL` by $\frac1H$ for the mean, `ADD` for $\epsilon$, `SQRT`, `RECIP`, then two `MUL`s by $x$ and by $w$. With $s=\frac1H\sum_jx_j^2$, $q=\sqrt{s+\epsilon}$ and $a=1/q$, these are the $a$ and $y_i=a\,x_iw_i$ of Section 1.1.

**In and out.** The check below passed $x$ of shape $(5,96)$ in 32 bits, 5 tokens of 96 features drawn from a standard normal, $w$ of shape $(96)$ with values near 1, $1+0.1$ times a standard normal, and $\epsilon=10^{-5}$. The mean removes the feature axis, $(5,96)\longrightarrow(5,1)$: one $a$ per token. `keepdim=True` keeps it as a column, so that $a$ multiplies all 96 features of its own token. Without it, $a$ would be $(5)$, and tinygrad stops with `shape mismatch: objects cannot be broadcast to a single shape ((5, 96), (5,))`. $y$ is $(5,96)$ again. The backward pass receives $dy$, $(5,96)$, and returns $dx$, $(5,96)$, and, when asked, $dw$, $(96)$. This chapter's own example has the same roles at $(1,5,4096)$ in `bfloat16`.

**Backward, one rule at a time.** Each step below is one entry of the rule table, applied from the output back.

1. `MUL` by $w$ and by $x$: $x_i$ receives $a\,w_i\,dy_i$ directly. $a$ is one number copied to all $H$ features, and a copy in the forward pass is a sum in the backward pass, so $a$ receives $\bar a=\sum_jx_jw_j\,dy_j$.
2. `RECIP`, $a=1/q$: $\bar q=-\bar a\,a^2$.
3. `SQRT`, $q=\sqrt{s+\epsilon}$: $\overline{s+\epsilon}=\bar q/(2q)=-\bar a\,a^3/2$.
4. `ADD` passes it on unchanged, and the mean gives each square $x_j^2$ the share $-\bar a\,a^3/(2H)$.
5. `MUL`, $x_i\cdot x_i$: both inputs are the same node, so $x_i$ receives $x_i\cdot(-\bar a\,a^3/2H)$ twice, and the two are added.

Adding the two paths,

$$
dx_i=a\,w_i\,dy_i-\frac{a^3x_i}{H}\sum_jx_jw_j\,dy_j,
$$

which is Section 1.3's result, term for term. The "one number" that makes the large matrix disappear is $\bar a$. tinygrad finds it for the same reason as the hand derivation: `keepdim=True` makes $a$ one number per token, and its gradient is one sum per token.

**Kernels.** For 5 tokens of 96 features, in C for a CPU without optimisations, tinygrad writes four kernels for $y$ and $dx$ together.

| tinygrad kernel | What it computes | In Unsloth |
|---|---|---|
| `r_5_96` | $q=\sqrt{s+\epsilon}$ for each token, stored | the forward kernel stores $r=1/q$ |
| `E_5_96` | $y=x/q\cdot w$ | the forward kernel |
| `r_5_96` | $\sum_jx_jw_j\,dy_j$, times $-\frac1{2Hq^3}$, for each token | the backward kernel's `rowsum_dY_normed` |
| `E_5_96` | $dx$ | the backward kernel, written over `dY` |

The last kernel ends in `((val8*val9)/val6)+alu1+alu1`: $w_i\,dy_i/q$, plus the same term twice, the two contributions of step 5. Unsloth does the same work in two kernels, because each of its programs holds a whole token and keeps the sum in its registers. tinygrad stores $q$ and divides by it where Unsloth stores $1/q$ and multiplies.

**Unsloth asks for $dx$ only, and so can tinygrad.** The norm's weight is frozen, so `Fast_RMS_Layernorm.backward()` returns `None` for it. tinygrad computes only the gradients it is asked for. Asked for $w$ as well, it adds one kernel, which sums $dy\cdot\hat x$ over the tokens.

**Qwen3's norm on each head.** {doc}`Qwen3 <../gpu-compilers/qwen3>` normalises every query head and key head, which Llama doesn't. It is the same function over the last 16 features, and Unsloth's kernel handles it as rows of 16: both were run on 5 tokens with 4 heads.

**Checked.** Both sides received the same inputs, in 32 bits, and were compared with PyTorch's autograd in 64 bits. Each entry is the largest difference divided by the largest value of the reference.

| | tinygrad | Unsloth's kernels |
|---|---|---|
| $y$, 5 tokens of 96 features | $7.8\times10^{-8}$ | $9.8\times10^{-8}$ |
| $dx$ | $1.2\times10^{-7}$ | $1.3\times10^{-7}$ |
| $dw$, which Unsloth doesn't compute | $7.1\times10^{-8}$ | |
| $dq$ through the norm on 4 heads of 16 | $7.9\times10^{-8}$ | $7.9\times10^{-8}$ |

**In `bfloat16`, the type of P's hidden states.** The two sides then differ in where they round. tinygrad does what the line says: $x$ is `bfloat16`, so the result of each operation is rounded to `bfloat16` before the next one reads it. Only the sum is collected in 32 bits. Unsloth's kernel converts $x$ and $w$ to 32 bits, does everything there and rounds once. On the same $(5,96)$ inputs in `bfloat16`:

| tinygrad's forward line | Differs from Unsloth in $y$ | in $dx$ | Average error of $y$, tinygrad and Unsloth | of $dx$ |
|---|---|---|---|---|
| As above | 242 of 480 | 276 of 480 | 0.31% and 0.14% | 0.36% and 0.14% |
| With `x.float()`, and one cast at the end | 0 | 0 | 0.14% and 0.14% | 0.14% and 0.14% |

So a gradient built by rules can carry exactly Unsloth's 16-bit numbers. What decides it is the forward pass, which has to say where the 32-bit part begins and ends. The rule for a cast is a cast back, so the backward pass then stays in 32 bits over the same stretch. This ran on tinygrad's CPU backend, with Unsloth's kernel in the emulator described at the end of this chapter.

96 isn't a power of two, so Unsloth's program of 128 lanes masks 32 of them. The programs are in [side_by_side](https://github.com/VerySmallBrain/llm-systems/tree/main/gpu-compilers/source/side_by_side), and Unsloth's kernels ran through Triton's interpreter on a CPU.
:::

## Source code and implementation

```python
import triton
import triton.language as tl
import torch
from .utils import calculate_settings


@triton.jit
def _rms_layernorm_forward(
    Y, Y_row_stride,
    X, X_row_stride,
    W, W_row_stride,
    r, r_row_stride,
    n_cols, eps,
    BLOCK_SIZE : tl.constexpr
):
    row_idx = tl.program_id(0)
    col_offsets = tl.arange(0, BLOCK_SIZE)
    mask = col_offsets < n_cols

    Y += row_idx * Y_row_stride
    X += row_idx * X_row_stride
    r += row_idx * r_row_stride

    X_row = tl.load(X + col_offsets, mask = mask, other = 0).to(tl.float32)
    W_row = tl.load(W + col_offsets, mask = mask, other = 0).to(tl.float32)

    row_var = tl.sum(X_row * X_row, axis = 0) / n_cols
    inv_var = 1 / tl.sqrt(row_var + eps)
    tl.store(r, inv_var)
    normed = X_row * inv_var
    output = normed * W_row
    tl.store(Y + col_offsets, output, mask = mask)
pass


@triton.jit
def _rms_layernorm_backward(
    #dX, dX_row_stride,
    dY, dY_row_stride,
    X,   X_row_stride,
    W,   W_row_stride,
    r,   r_row_stride,
    dW, dW_row_stride,
    n_cols, eps,
    BLOCK_SIZE : tl.constexpr,
):
    row_idx = tl.program_id(0)
    col_offsets = tl.arange(0, BLOCK_SIZE)
    mask = col_offsets < n_cols

    #dX += row_idx * dX_row_stride + col_offsets
    dY += row_idx * dY_row_stride
    X  += row_idx *  X_row_stride
    r  += row_idx *  r_row_stride

    dY_row = tl.load(dY + col_offsets, mask = mask, other = 0).to(tl.float32)
    X_row  = tl.load(X  + col_offsets, mask = mask, other = 0).to(tl.float32)
    W_row  = tl.load(W  + col_offsets, mask = mask, other = 0).to(tl.float32)

    # row_var = tl.sum(X_row * X_row, axis = 0) / n_cols
    # inv_var = 1 / tl.sqrt(row_var + eps)
    inv_var = tl.load(r).to(tl.float32)
    normed = X_row * inv_var

    dY_W = dY_row * W_row
    rowsum_dY_normed = tl.sum(dY_W * normed, axis = 0)
    output = inv_var/n_cols * (n_cols*dY_W - normed*rowsum_dY_normed)
    #tl.store(dX, output, mask = mask)
    tl.store(dY + col_offsets, output, mask = mask)
pass


class Fast_RMS_Layernorm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, X, W, eps):
        shape = X.shape
        dim = shape[-1]
        X = X.view(-1, dim)
        n_rows, n_cols = X.shape
        BLOCK_SIZE, num_warps = calculate_settings(n_cols)
        Y = torch.empty((n_rows, n_cols), dtype = X.dtype, device = "cuda")

        r = torch.empty(n_rows, dtype = torch.float32, device = "cuda")
        _rms_layernorm_forward[(n_rows,)](
            Y, Y.stride(0),
            X, X.stride(0),
            W, W.stride(0),
            r, r.stride(0),
            n_cols, eps,
            BLOCK_SIZE = BLOCK_SIZE,
            num_warps  = num_warps,
        )
        ctx.eps = eps
        ctx.BLOCK_SIZE = BLOCK_SIZE
        ctx.num_warps  = num_warps
        ctx.save_for_backward(X, W, r)
        return Y.view(*shape)
    pass

    @staticmethod
    def backward(ctx, dY):
        shape = dY.shape
        dim = shape[-1]
        dY = dY.view(-1, dim)
        X, W, r = ctx.saved_tensors
        n_rows, n_cols = dY.shape
        dW = X

        # dX = torch.empty_like(dY)
        # dX = dY
        _rms_layernorm_backward[(n_rows,)](
            #dX, dX.stride(0),
            dY, dY.stride(0),
            X,  X .stride(0),
            W,  W .stride(0),
            r,  r .stride(0),
            dW, dW.stride(0),
            n_cols, ctx.eps,
            BLOCK_SIZE = ctx.BLOCK_SIZE,
            num_warps  = ctx.num_warps,
        )
        #dX = dX.view(*shape)
        dX = dY.view(*shape)
        # X, W, eps
        return dX, None, None
    pass
pass


def fast_rms_layernorm(layernorm, X):
    W   = layernorm.weight
    eps = layernorm.variance_epsilon
    out = Fast_RMS_Layernorm.apply(X, W, eps)
    return out
pass
```

### Differentiate through the shared scale

:::{admonition} Question
:class: question

Every output feature is divided by a number that depends on all 4096 inputs. Given that changing one input moves every output, how can the gradient be computed without a $4096\times4096$ matrix for each token?
:::

#### Give each program a whole token

`LlamaDecoderLayer_fast_forward()` calls `fast_rms_layernorm(self.input_layernorm, hidden_states)`.

```python
# rms_layernorm.py — fast_rms_layernorm()
# layernorm is Hugging Face's module.
# Only its values are used.
def fast_rms_layernorm(layernorm, X):
    # (4096,) in bfloat16, frozen.
    W   = layernorm.weight
    eps = layernorm.variance_epsilon
    # The module's own forward() never runs.
    out = Fast_RMS_Layernorm.apply(X, W, eps)
    return out
```

**Which $\epsilon$ does P's model pass?** `fast_rms_layernorm()` reads it from the module, and Transformers set it when it built the layer.

```python
# transformers/models/llama/modeling_llama.py, version 4.36.2 — LlamaDecoderLayer.__init__()
self.input_layernorm = LlamaRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
self.post_attention_layernorm = LlamaRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
```

```python
# transformers/models/llama/modeling_llama.py, version 4.36.2 — LlamaRMSNorm.__init__()
# eps = config.rms_norm_eps. The default of 1e-6 isn't used.
def __init__(self, hidden_size, eps=1e-6):
    # ...
    self.weight = nn.Parameter(torch.ones(hidden_size))
    self.variance_epsilon = eps
```

The checkpoint's `config.json` gives `rms_norm_eps` as $10^{-5}$, so every norm in P's model adds $10^{-5}$ to the mean of the squares. The small model used to check this chapter had $10^{-6}$, which is why the check below mentions both.

**How much does it change the scale?** Write $a$ with $\epsilon$ taken out of the root.

$$
a=(s+\epsilon)^{-1/2}=s^{-1/2}\Bigl(1+\frac{\epsilon}{s}\Bigr)^{-1/2}
\approx s^{-1/2}\Bigl(1-\frac{\epsilon}{2s}\Bigr).
$$

So $\epsilon$ makes $a$ smaller by a fraction of about $\epsilon/(2s)$. For that fraction to reach 1%, with $\epsilon=10^{-5}$,

$$
\frac{10^{-5}}{2s}=0.01
\quad\Longrightarrow\quad
s=5\times10^{-4},
\qquad
\sqrt s\approx0.022 .
$$

A token whose features have a root mean square above about 0.022 is scaled almost exactly by $1/\sqrt s$. A smaller one is scaled by noticeably less, and a token of zeros gives $a=\epsilon^{-1/2}\approx316$ instead of a division by zero. The same $\epsilon$ is inside $a^3$ in the gradient of Section 1.2, so the backward pass uses the same $a$ as the forward pass.

`apply()` creates `ctx` and enters `forward()`, as {doc}`fast_lora.py <fast_lora>` explains.

```python
# rms_layernorm.py — Fast_RMS_Layernorm.forward()
# X: (1, 5, 4096) in bfloat16,
# the residual stream.
def forward(ctx, X, W, eps):
    shape = X.shape
    # 4096
    dim = shape[-1]
    # (5, 4096): one row for each token.
    X = X.view(-1, dim)
    n_rows, n_cols = X.shape
    # 4096 and 8. 4096 is already
    # a power of two.
    BLOCK_SIZE, num_warps = calculate_settings(n_cols)
    # The normalised hidden states get
    # memory of their own.
    Y = torch.empty((n_rows, n_cols), dtype = X.dtype, device = "cuda")

    # Five 32-bit numbers,
    # one scale for each token.
    r = torch.empty(n_rows, dtype = torch.float32, device = "cuda")
    # A grid of five programs.
    _rms_layernorm_forward[(n_rows,)](
        Y, Y.stride(0),
        X, X.stride(0),
        W, W.stride(0),
        r, r.stride(0),
        n_cols, eps,
        BLOCK_SIZE = BLOCK_SIZE,
        num_warps  = num_warps,
    )
    ctx.eps = eps
    ctx.BLOCK_SIZE = BLOCK_SIZE
    ctx.num_warps  = num_warps
    # X is the input, not the output.
    # r is 20 bytes.
    ctx.save_for_backward(X, W, r)
    # (1, 5, 4096)
    return Y.view(*shape)
```

**Why five programs, when the MLP's activation used pieces of 1,024?** {doc}`swiglu.py <swiglu>` could cut its tensor anywhere, because its features are independent. Here every output needs the sum over its whole row. A piece of 1,024 would hold a quarter of a token's features and compute the wrong root mean square.

#### 1.1 Normalise, and keep the scale

Follow program 3, which handles $T_3$. The comments also carry the two-feature token from Section 1.4.

```python
# rms_layernorm.py — _rms_layernorm_forward(), program 3
def _rms_layernorm_forward(
    Y, Y_row_stride,
    X, X_row_stride,
    W, W_row_stride,
    r, r_row_stride,
    n_cols, eps,
    BLOCK_SIZE : tl.constexpr
):
    # 3
    row_idx = tl.program_id(0)
    # 0 to 4095
    col_offsets = tl.arange(0, BLOCK_SIZE)
    # True everywhere,
    # because the block is exactly one row.
    mask = col_offsets < n_cols

    # Move each pointer to row 3:
    # 3 * 4096 = 12288.
    Y += row_idx * Y_row_stride
    X += row_idx * X_row_stride
    # r has one number for each row: 3 * 1 = 3.
    r += row_idx * r_row_stride

    # W is not moved. Every token uses
    # the same weights.
    X_row = tl.load(X + col_offsets, mask = mask, other = 0).to(tl.float32)
    W_row = tl.load(W + col_offsets, mask = mask, other = 0).to(tl.float32)

    # Mean of the squares: (9 + 16) / 2 = 12.5
    row_var = tl.sum(X_row * X_row, axis = 0) / n_cols
    # a = 1 / sqrt(12.5) = 0.283
    inv_var = 1 / tl.sqrt(row_var + eps)
    # Keep a for the backward pass.
    tl.store(r, inv_var)
    # x-hat = (0.849, 1.131)
    normed = X_row * inv_var
    output = normed * W_row
    tl.store(Y + col_offsets, output, mask = mask)
```

`tl.sum(..., axis = 0)` reduces the 4096 squares held by this program to one number. The names of the next two values are a little misleading. `row_var` is a mean square and not a variance, because no mean is subtracted. `inv_var` is the reciprocal of its square root, which is $a$.

**What would go wrong if this were done in 16 bits?** The largest `float16` value is 65,504, so the square of a feature of about 256 or more would become infinite. $255.9^2=65484$ still fits, and $256^2=65536$ doesn't. `bfloat16` can hold the squares, but it keeps only two or three significant digits. Adding 4096 of them would lose the small ones.

`X` stays in 16 bits in memory, and the 32-bit copy exists only inside the program. Hugging Face converts the whole tensor to 32 bits and works on that. This is what each version keeps for the backward pass, for one token.

| | Hugging Face | `Fast_RMS_Layernorm` |
| --- | --- | --- |
| Token features | One 32-bit copy, 16,384 bytes | One 16-bit copy, 8,192 bytes |
| Scale | 4 bytes | 4 bytes |

These numbers were measured, not worked out. PyTorch can report every tensor that autograd saves for the backward pass, and Transformers 4.36.2's `LlamaRMSNorm` and Unsloth's function were each run on two tokens of 4096 features in `bfloat16`, with the norm weight frozen. Hugging Face saved one 32-bit tensor of 32,768 bytes, the two tokens converted to 32 bits, which its squaring and its multiplication by $a$ share, plus 8 bytes of scales. Unsloth saved the 16-bit input, 16,384 bytes, and the same 8 bytes. Both also keep a reference to the norm weight, which is not a copy. So Unsloth keeps half as much for each token.

#### 1.3 Compute the gradient

PyTorch calls `backward()` with the gradient of the normalised hidden states. For the norm before the MLP, this is the $dX$ that `LoRA_MLP` returned.

```python
# rms_layernorm.py — Fast_RMS_Layernorm.backward()
# dY: (1, 5, 4096),
# the gradient of the norm's output.
def backward(ctx, dY):
    shape = dY.shape
    dim = shape[-1]
    # (5, 4096)
    dY = dY.view(-1, dim)
    X, W, r = ctx.saved_tensors
    n_rows, n_cols = dY.shape
    # Fills an argument that
    # the kernel never uses.
    dW = X

    # There is no torch.empty() for the result.
    _rms_layernorm_backward[(n_rows,)](
        dY, dY.stride(0),
        X,  X .stride(0),
        W,  W .stride(0),
        r,  r .stride(0),
        dW, dW.stride(0),
        n_cols, ctx.eps,
        BLOCK_SIZE = ctx.BLOCK_SIZE,
        num_warps  = ctx.num_warps,
    )
    # dY now holds dX.
    # This is a new name, not a copy.
    dX = dY.view(*shape)
    # X, W, eps
    return dX, None, None
```

The kernel receives `X`, `W` and `r` from the forward pass, and `dY` as both input and output.

```python
# rms_layernorm.py — _rms_layernorm_backward(), program 3
# ... the arguments,
# and the same row and mask as above
dY += row_idx * dY_row_stride
X  += row_idx *  X_row_stride
r  += row_idx *  r_row_stride

# Read the whole row of dY before
# anything is written.
dY_row = tl.load(dY + col_offsets, mask = mask, other = 0).to(tl.float32)
X_row  = tl.load(X  + col_offsets, mask = mask, other = 0).to(tl.float32)
W_row  = tl.load(W  + col_offsets, mask = mask, other = 0).to(tl.float32)

# row_var = tl.sum(X_row * X_row, axis = 0) / n_cols
# inv_var = 1 / tl.sqrt(row_var + eps)
# a = 0.283, from the forward pass.
inv_var = tl.load(r).to(tl.float32)
# x-hat = (0.849, 1.131)
normed = X_row * inv_var

# w dy = (1, 0)
dY_W = dY_row * W_row
# The shared sum: 1 * 0.849 + 0 * 1.131 = 0.849
rowsum_dY_normed = tl.sum(dY_W * normed, axis = 0)
# 0.283 / 2 * (2 * 1 - 0.849 * 0.849) =  0.181
# 0.283 / 2 * (2 * 0 - 1.131 * 0.849) = -0.136
output = inv_var/n_cols * (n_cols*dY_W - normed*rowsum_dY_normed)
# dY: (1, 0) -> (0.181, -0.136)
tl.store(dY + col_offsets, output, mask = mask)
```

The line for `output` is the last equation of Section 1.3 with $1/H$ taken outside the bracket.

$$
\frac{a}{H}\Big(H\,w_i\,dy_i-\hat x_i\sum_j w_j\,dy_j\,\hat x_j\Big).
$$

**Why was $a$ saved?** The two commented-out lines in the source show the alternative, which would add up the squares of all 4096 features a second time. They were already commented out in the first version that Unsloth published. Storing one 32-bit number for each token avoids that.

**Why can the backward pass write over its input when the forward pass can't?** `dY` is finished with once its row has been read. The forward pass reads the residual stream, and the decoder layer adds that same tensor back a few lines later.

**Is it always safe to write over a gradient that PyTorch hands over?** No. PyTorch's documentation tells authors of a `backward()` never to do it, because PyTorch may hand the same tensor to someone else. The decoder layer contains such a case. `residual + hidden_states` passes one gradient back along both of its paths, and a run confirmed that both received the same tensor at the same address. If the function on one path wrote over it, the residual path would carry the wrong gradient down the whole model.

The norm is never on the receiving end of that addition. Its output goes only into the projections of {doc}`LoRA_QKV or LoRA_MLP <fast_lora>`, or for the last norm into the LM head, and the gradient that comes back was written for it alone. The functions that do receive the shared tensor are `LoRA_W` for attention's output and `LoRA_MLP`, and neither writes to it. So the shortcut is safe because of where the kernel sits, not because of anything the kernel checks. Calling `Fast_RMS_Layernorm` as the last step before a residual addition would break it.

**Why is there no gradient for `W`?** The norm weights are frozen, so the second returned value is `None`. An earlier design may have trained them. The kernel still accepts a `dW` argument, and `backward()` passes `X` in its place because nothing reads it.

The returned gradient belongs to the norm's input, which is the residual stream. {doc}`The trace <trace_training_step>` shows where it is added to the gradient that skipped the block.

#### Check by running

The file at commit `808211931` ran unchanged on a CPU, with Triton's interpreter executing each program, and was compared with a plain PyTorch norm differentiated by autograd.

| Input | Type | Largest difference, output | Largest difference, gradient |
| --- | --- | --- | --- |
| $(1,5,4096)$, P's shape | 32-bit | $0$ | $9.5\times10^{-7}$ |
| $(2,3,37)$, a row that isn't a power of two | 32-bit | $4.8\times10^{-7}$ | $3.0\times10^{-7}$ |
| $(1,1,1)$, one feature | 32-bit | $0$ | $1.3\times10^{-7}$ |
| $(1,5,4096)$ | `bfloat16`, in Triton's interpreter | $0.0625$ | $0.031$ |

The `bfloat16` differences are one or two steps of that format at these magnitudes. They belong to the interpreter and not to the kernel, as the next question shows. The two-feature token of Section 1.4 gave $\hat x=(0.849,1.131)$ and $dx=(0.181,-0.136)$, and $x\cdot dx$ came out as exactly 0. With $\epsilon=10^{-6}$ it came out as $1.2\times10^{-7}$, nearly but not exactly 0.

**Where does the kernel round to `bfloat16`?** The outputs in the last row of the table don't come from the kernel as a GPU would run it. Triton's interpreter computes `bfloat16` differently from a GPU. Its store from `float32` to `bfloat16` cuts off the extra bits, where a GPU rounds to the nearest value, and only 525 of 1,024 test values came out the same as PyTorch's conversion. Its product of two `bfloat16` tensors matched PyTorch's in none of 1,024 values.

:::{admonition} Mix-up
:class: mixup

**First version:** The `bfloat16` row shows the kernel's own rounding error, one or two steps of that format.

**Corrected:** The row shows the interpreter's arithmetic. The kernel's rounding has to be read from the instructions it compiles to.

**The trap:** The differences had the size that rounding to `bfloat16` would give, so they looked right. The interpreter had never been tried on a case with a known `bfloat16` answer, so the check couldn't fail.
:::

Triton can compile a kernel for a GPU that isn't present. Triton 2.1.0, the version of January 2024, compiled `_rms_layernorm_forward` for an A100 (`sm_80`), with `X` and `W` in `bfloat16`, `BLOCK_SIZE = 4096` and 8 warps, the settings that P's shape gets. Each of the 256 threads handles 16 of the 4096 features. These are the instructions in one thread's PTX.

| Instruction | Count | What it does |
| --- | --- | --- |
| `cvt.f32.bf16` | 32 | Converts the 16 values of `X` and 16 of `W` that the thread loads to `float32` |
| `mul.f32`, `fma.rn.f32`, `add.f32` | 57 | The squares, their sum, the scaling and the product with $w$, all in `float32` |
| `sqrt.approx.ftz.f32`, `div.full.f32` | 1 and 2 | The square root, and the two divisions, one in `row_var` and one in `inv_var = 1 / tl.sqrt(row_var + eps)` |
| `cvt.rn.bf16.f32` | 16 | Rounds each of the thread's 16 outputs to the nearest `bfloat16`, once, before it is stored |

So each output is rounded once. Hugging Face's module rounds twice.

```python
# transformers/models/llama/modeling_llama.py, version 4.36.2 — LlamaRMSNorm.forward()
def forward(self, hidden_states):
    input_dtype = hidden_states.dtype
    hidden_states = hidden_states.to(torch.float32)
    variance = hidden_states.pow(2).mean(-1, keepdim=True)
    hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
    # First rounding: the normalised features go back to bfloat16.
    # Second: the product with the bfloat16 weight.
    return self.weight * hidden_states.to(input_dtype)
```

The two orders give different bits. In PyTorch, with the kernel's order written out (everything in `float32`, one rounding at the end) and Hugging Face's module run directly, on $(1,5,4096)$ inputs with $\epsilon=10^{-5}$:

| | One rounding, the kernel's order | Hugging Face |
| --- | --- | --- |
| Outputs that differ between the two | 5,160 of 20,480, each by one step | |
| Mean error against `float64` | $1.11\times10^{-3}$ | $1.49\times10^{-3}$ |
| Largest error against `float64` | $0.0145$ | $0.0203$ |

So in `bfloat16`, Unsloth's norm and Hugging Face's don't give the same numbers, and Unsloth's is the more accurate. The written-out order uses PyTorch's exact reciprocal square root, where the kernel uses `sqrt.approx` and a division, so this isn't the kernel's output bit for bit. That would need a GPU.

**Can the kernel's own source be run with the right rounding?** Yes, with a different emulator. One was written for this check. It runs the unmodified kernel, one program at a time, with PyTorch tensors in place of Triton's blocks, so PyTorch does the `bfloat16` conversions and rounds them to the nearest value. Against plain 64-bit autograd, the four kernel files agreed to within $6\times10^{-7}$ in 32 bits. In `bfloat16`, on $(1,5,4096)$ inputs:

| Norm in `bfloat16` | Differs from Hugging Face | Average error, Unsloth | Average error, Hugging Face |
| --- | --- | --- | --- |
| Output | 5,127 of 20,480 | 0.14% | 0.19% |
| Gradient $dX$ | 5,305 of 20,480 | 0.14% | 0.19% |

The error is measured against 64-bit arithmetic, as a share of the average size of a value. This agrees with the written-out order, and it adds the gradient, which wasn't compared before. The emulator takes an exact square root, so a GPU may still differ in a few values that lie close to a rounding boundary.

The same run confirmed the in-place write. After `backward()`, the gradient tensor that PyTorch had passed in held $dX$, and the input's `.grad` was the same memory.
