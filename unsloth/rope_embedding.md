# rope_embedding.py: rotating the gradient back

:::{admonition} Overview
:class: overview

- RoPE rotates pairs of features. The gradient passes back through the opposite rotation.
- One Triton kernel serves both passes. Only the sign of the sine changes.
- The rotation is written over its input, so it needs no memory of its own.
:::

Source file: [kernels/rope_embedding.py](https://github.com/unslothai/unsloth/blob/808211931/unsloth/kernels/rope_embedding.py).

{doc}`rotary_embedding.py <../nano-vllm/rotary_embedding>` explains what RoPE does and why. nano-vLLM only runs it forwards. Training also needs the gradient, and that is what this chapter adds.

The queries of P have shape $(1,5,32,128)$, for one example, five tokens, 32 heads and 128 features in each head. The keys have the same shape and are treated in the same way.

## Rotate the gradient back

:::{admonition} Question
:class: question

Attention returns a gradient for each rotated query. The adapters belong to the projection that produced the query before it was rotated. How is one gradient obtained from the other?
:::

### 1.1 Rotate one pair of features

Within a head, let $j\in\{0,\ldots,63\}$ denote a feature pair. Hugging Face pairs feature $j$ with feature $j+64$ and treats the two as a point in a plane. RoPE turns that point by an angle $\phi$, which is the token's position multiplied by a frequency that depends on $j$. For one pair $(a,b)$,

$$
\begin{aligned}
a'&=a\cos\phi-b\sin\phi,\\
b'&=a\sin\phi+b\cos\phi.
\end{aligned}
$$

The same calculation in matrix form is

$$
\begin{bmatrix}a'\\b'\end{bmatrix}
=\underbrace{\begin{bmatrix}\cos\phi&-\sin\phi\\ \sin\phi&\cos\phi\end{bmatrix}}_{R_\phi}
\begin{bmatrix}a\\b\end{bmatrix}.
$$

### 1.2 Send the gradient back through one pair

Attention supplies $da'$ and $db'$, the gradients of the two rotated features. The input $a$ contributes to both of them, with weight $\cos\phi$ in $a'$ and $\sin\phi$ in $b'$. The input $b$ contributes $-\sin\phi$ and $\cos\phi$. Adding the two paths for each input gives

$$
\begin{aligned}
da&=\cos\phi\,da'+\sin\phi\,db',\\
db&=-\sin\phi\,da'+\cos\phi\,db'.
\end{aligned}
$$

$$
\begin{bmatrix}da\\db\end{bmatrix}
=\begin{bmatrix}\cos\phi&\sin\phi\\ -\sin\phi&\cos\phi\end{bmatrix}
\begin{bmatrix}da'\\db'\end{bmatrix}
=R_\phi^\top\begin{bmatrix}da'\\db'\end{bmatrix}.
$$

Compare this matrix with $R_\phi$. The cosines are the same and the sines have changed sign. Replacing $\phi$ with $-\phi$ does exactly that, because $\cos(-\phi)=\cos\phi$ and $\sin(-\phi)=-\sin\phi$.

$$
\boxed{R_\phi^\top=R_{-\phi}}
$$

**The gradient is turned through the same angle in the opposite direction.**

The same result, element by element over a whole head, in the form of the {doc}`FlashAttention notes <papers>`. Write one head of one token as $q\in\mathbb R^{128}$ and its rotated version as $q'$. For $j\in\{0,\ldots,63\}$,

$$
q'_j=q_j\cos\phi_j-q_{j+64}\sin\phi_j,\qquad
q'_{j+64}=q_j\sin\phi_j+q_{j+64}\cos\phi_j.
$$

Fix one input feature, $q_j$ with $j<64$, and ask which outputs it reaches. Only two: $q'_j$ and $q'_{j+64}$. The chain rule therefore sums over those two and no others.

$$
\frac{\partial\phi}{\partial q_j}
=\frac{\partial\phi}{\partial q'_j}\frac{\partial q'_j}{\partial q_j}
+\frac{\partial\phi}{\partial q'_{j+64}}\frac{\partial q'_{j+64}}{\partial q_j}
=\cos\phi_j\,(dq')_j+\sin\phi_j\,(dq')_{j+64}
$$

and for the second feature of the pair,

$$
\frac{\partial\phi}{\partial q_{j+64}}
=-\sin\phi_j\,(dq')_j+\cos\phi_j\,(dq')_{j+64}.
$$

The loss here is written $\phi$, as in those notes, and the angle of pair $j$ is $\phi_j$. Each pair is independent of the other 63, so the Jacobian of one head is a $128\times128$ matrix with only $4\times64=256$ entries that aren't zero, in 64 blocks of $2\times2$.

**Why does undoing a rotation give the gradient?** The backward pass always needs the transpose of the matrix, and for most matrices the transpose and the inverse are different. A rotation is a special case where the two are equal, because it changes no lengths.

### 1.3 Follow one pair with real numbers

Take the token $T_2$, at position 2, and its first pair, $j=0$. The frequency of that pair is 1, so the angle is $\phi=2$ radians, with $\cos\phi=-0.416$ and $\sin\phi=0.909$. Suppose the pair is $(1,0)$ and the gradient that comes back is also $(1,0)$.

| | First feature | Second feature |
| --- | --- | --- |
| The pair before rotation | $1$ | $0$ |
| After rotation, by $+2$ radians | $-0.416$ | $0.909$ |
| Gradient of the rotated pair | $1$ | $0$ |
| After rotation, by $-2$ radians | $-0.416$ | $-0.909$ |

The two results differ only in the sign of the sine term.

:::{admonition} tinygrad beside Unsloth: rotating back, found by the rules
:class: tg-side

Unsloth's backward pass for RoPE is the forward kernel with the sine negated, `sin1 = -sin1`, chosen by hand because a rotation's transpose is its inverse. tinygrad has no rule for rotations. It reaches the same result from the rules for multiplication, addition and moving data, {doc}`listed here <../gpu-compilers/qwen3_training>`. Everything in this box ran on tinygrad v0.15.0 alone, with no PyTorch and no Triton loaded.

**Forward.** The rotation of the {doc}`Qwen3 chapter <../gpu-compilers/qwen3>`:

```python
# qwen3_tinygrad.py — RotaryEmbedding.apply()
x1, x2 = x.chunk(2, dim=-1)
return (x1 * cos - x2 * sin).cat(x2 * cos + x1 * sin, dim=-1)
```

`chunk()` is two `SHRINK`s, each cutting 8 features out of 16, and `cat()` is a `STACK`. Written for one pair, with $c=\cos\phi$ and $s=\sin\phi$: $y_1=c\,x_1-s\,x_2$ and $y_2=s\,x_1+c\,x_2$, Section 1.1's rotation.

**In and out.** The check passed $q$ of shape $(1,5,4,16)$ in 32 bits, 5 positions and 4 heads of 16 features, and `cos` and `sin` of shape $(1,5,1,8)$: one row for each of the positions 0 to 4, with the angles $p\,\theta_i$ for $\theta=10000$. `chunk()` cuts $(1,5,4,16)$ into two halves of $(1,5,4,8)$, and `cat()` joins the two rotated halves back into $(1,5,4,16)$. The 1 on the head axis of the table lets one row of angles serve all 4 heads of its position. A table of $(1,5,8)$ would line up its 5 positions with the 4 heads, and tinygrad stops with a shape mismatch. The backward pass receives $dy$, $(1,5,4,16)$, and returns $dq$ of the same shape. This chapter's own example has $Q$ at $(1,5,32,128)$ in `bfloat16`.

**Backward, one rule at a time.**

1. `STACK` hands each half its own part of the gradient, $dy_1$ and $dy_2$.
2. `MUL` and `ADD`: $x_1$ appears in $y_1$ with $c$ and in $y_2$ with $s$, so it receives $c\,dy_1+s\,dy_2$. $x_2$ appears with $-s$ and with $c$, so it receives $-s\,dy_1+c\,dy_2$.
3. `SHRINK`: each half's gradient is padded back to 16 features with zeros, and the two padded halves are added.

$$
\begin{bmatrix}dx_1\\dx_2\end{bmatrix}=\begin{bmatrix}c&s\\-s&c\end{bmatrix}\begin{bmatrix}dy_1\\dy_2\end{bmatrix},
$$

the rotation by $-\phi$ of Section 1.2. Nobody told tinygrad that the matrix was a rotation. The transpose came out of step 2: each input collects the coefficients it was multiplied by, which is what a transpose is.

**Kernels.** One for the forward pass and one for the backward pass, as in Unsloth. The forward kernel computes both halves in one loop and picks the formula with `(Lidx0<1)?...:...`, which is the `STACK`. The backward kernel reads with conditions such as `(7<Lidx2)?...:0.0f`, the zeros of step 3. Unsloth writes its result over its input. tinygrad writes a new array.

**Checked** against PyTorch's autograd in 64 bits, for 5 positions, 4 heads of 16 features and the table of $\theta=10000$. Each entry is the largest difference divided by the largest value of the reference.

| | tinygrad | Unsloth's kernel |
|---|---|---|
| rotated $q$ | $4.0\times10^{-8}$ | $6.4\times10^{-8}$ |
| $dq$ | $7.0\times10^{-8}$ | $7.0\times10^{-8}$ |

Unsloth's kernel was given the table the way Hugging Face builds it, each half of the angles repeated, and it reads only the first half. Given the same inputs in `bfloat16`, the two sides agreed bit for bit, forwards and backwards, because both round after each multiplication and each addition. The programs are in [side_by_side](https://github.com/VerySmallBrain/llm-systems/tree/main/gpu-compilers/source/side_by_side).
:::

## Source code and implementation

```python
import triton
import triton.language as tl
import torch
from .utils import calculate_settings


@triton.heuristics({"BACKWARD_PASS": lambda args: args["BACKWARD_PASS"],})
@triton.jit
def _rope_embedding(
    Q,     Q_row_stride,
    cos, cos_row_stride,
    sin, sin_row_stride,
    seqlen, head_dim,
    BACKWARD_PASS: tl.constexpr,
    BLOCK_SIZE : tl.constexpr,
):
    row_position  = tl.program_id(0)
    head_position = tl.program_id(1)
    col_offsets  = tl.arange(0, BLOCK_SIZE)
    half_head_dim = head_dim // 2
    mask = col_offsets < half_head_dim

    # TODO: Fixup int32 locations to int64
    rot_position = row_position % seqlen

    Q   += row_position*  Q_row_stride + head_position*head_dim
    cos += rot_position*cos_row_stride
    sin += rot_position*sin_row_stride

    Q1   = tl.load(Q   + half_head_dim*0 + col_offsets, mask = mask, other = 0)
    sin1 = tl.load(sin + half_head_dim*0 + col_offsets, mask = mask, other = 0)
    cos1 = tl.load(cos + half_head_dim*0 + col_offsets, mask = mask, other = 0)

    Q2   = tl.load(Q   + half_head_dim*1 + col_offsets, mask = mask, other = 0)
    # RoPE repeats sin and cos so 128 = [64, 64].

    if BACKWARD_PASS:
        """
            Q * cos + rotate_half(Q) * sin
            is equivalent to
            Q * cos + Q @ R * sin
            where R is a rotation matrix [ 0,  I]
                                         [-I,  0]
            dC/dY = dY * cos + dY @ R.T * sin
            where R.T is again the same  [ 0, -I]
            but the minus is transposed. [ I,  0]
        """
        sin1 = -sin1
    
    # RoPE repeats sin and cos so 128 = [64, 64].
    tl.store(Q + half_head_dim*0 + col_offsets, Q1*cos1 - Q2*sin1, mask = mask)
    tl.store(Q + half_head_dim*1 + col_offsets, Q2*cos1 + Q1*sin1, mask = mask)
pass


class Fast_RoPE_Embedding(torch.autograd.Function):
    @staticmethod
    def forward(ctx, Q, cos, sin):
        cos, sin = cos.squeeze(), sin.squeeze()
        batch, seq_len, n_heads, head_dim = Q.shape
        Q = Q.view(batch*seq_len, n_heads*head_dim)
        n_rows, n_cols = Q.shape
        assert(seq_len <= cos.shape[0])

        # [TODO] Changing blocksize to head_dim//2 seems to have
        # some concurrency / un-deterministic issues.
        BLOCK_SIZE, num_warps = calculate_settings(head_dim) # (head_dim//2)
        _rope_embedding[(n_rows, n_heads,)](
              Q,   Q.stride(0),
            cos, cos.stride(0),
            sin, sin.stride(0),
            seq_len, head_dim,
            BACKWARD_PASS = False,
            BLOCK_SIZE = BLOCK_SIZE,
            num_warps  = num_warps,
        )
        ctx.BLOCK_SIZE = BLOCK_SIZE
        ctx.num_warps  = num_warps
        ctx.cos = cos # Don't need save_for_backward since a view
        ctx.sin = sin
        return Q.view(batch, seq_len, n_heads, head_dim)
    pass

    @staticmethod
    def backward(ctx, dY):
        batch, seq_len, n_heads, head_dim = dY.shape
        dY = dY.reshape(batch*seq_len, n_heads*head_dim)
        # Cannot be .view since the problem lies with dK since
        # K.T's strides are incorrect.
        n_rows, n_cols = dY.shape

        cos = ctx.cos
        sin = ctx.sin

        _rope_embedding[(n_rows, n_heads,)](
            dY,  dY .stride(0),
            cos, cos.stride(0),
            sin, sin.stride(0),
            seq_len, head_dim,
            BACKWARD_PASS = True,
            BLOCK_SIZE = ctx.BLOCK_SIZE,
            num_warps  = ctx.num_warps,
        )
        dY = dY.view(batch, seq_len, n_heads, head_dim)
        return dY, None, None,
    pass
pass


def fast_rope_embedding(Q, K, cos, sin):
    # We need (batch, [seqlen, n_heads], head_dim)
    Q = Fast_RoPE_Embedding.apply(Q.transpose(1, 2), cos, sin).transpose(1, 2)
    K = Fast_RoPE_Embedding.apply(K.transpose(1, 2), cos, sin).transpose(1, 2)
    # We need (batch, [n_heads, seqlen], head_dim)
    return Q, K
pass


class Slow_RoPE_Embedding(torch.autograd.Function):
    @staticmethod
    def forward(ctx, Q, cos, sin, position_ids):
        if position_ids is not None:
            # The first two dimensions of cos and sin are always 1, so we can `squeeze` them.
            cos = cos.squeeze(1).squeeze(0)  # [seq_len, dim]
            sin = sin.squeeze(1).squeeze(0)  # [seq_len, dim]
            cos = cos[position_ids].unsqueeze(1)  # [bs, 1, seq_len, dim]
            sin = sin[position_ids].unsqueeze(1)  # [bs, 1, seq_len, dim]

        # Q * cos + rotate_half(Q) * sin
        half = Q.shape[-1]//2
        RH_Q = torch.cat((-Q[..., half:], Q[..., :half]), dim = -1)
        Q *= cos
        RH_Q *= sin
        Q += RH_Q
        ctx.save_for_backward(cos, sin)
        return Q
    pass

    @staticmethod
    def backward(ctx, dY):
        cos, sin = ctx.saved_tensors
        # Q * cos + rotate_half.T(Q) * sin
        half = dY.shape[-1]//2
        # We reverse the minus sign for R.T
        RH_dY = torch.cat((dY[..., half:], -dY[..., :half]), dim = -1)
        dY *= cos
        RH_dY *= sin
        dY += RH_dY
        return dY, None, None, None
    pass
pass


def inplace_rope_embedding(Q, K, cos, sin, position_ids):
    Q = Slow_RoPE_Embedding.apply(Q, cos, sin, position_ids)
    K = Slow_RoPE_Embedding.apply(K, cos, sin, position_ids)
    return Q, K
pass
```

### Rotate the gradient back

:::{admonition} Question
:class: question

Attention returns a gradient for each rotated query. The adapters belong to the projection that produced the query before it was rotated. How is one gradient obtained from the other?
:::

#### Put each token back in one row

`LlamaAttention_fast_forward()` has already split the queries into heads and exchanged the token and head dimensions. It calls the function below with `Q` and `K` of shape $(1,32,5,128)$.

```python
# rope_embedding.py — fast_rope_embedding()
def fast_rope_embedding(Q, K, cos, sin):
    # We need (batch, [seqlen, n_heads], head_dim)
    # (1, 32, 5, 128) -> (1, 5, 32, 128),
    # rotate, and back.
    Q = Fast_RoPE_Embedding.apply(Q.transpose(1, 2), cos, sin).transpose(1, 2)
    K = Fast_RoPE_Embedding.apply(K.transpose(1, 2), cos, sin).transpose(1, 2)
    # We need (batch, [n_heads, seqlen], head_dim)
    return Q, K
```

**What does each transposition cost?** Nothing. A transposition moves no data. It only exchanges two strides, the numbers that say how far apart neighbouring entries are in memory.

```python
# Illustration: the strides of Q
Q = torch.zeros(1, 5, 4096).view(1, 5, 32, 128)
Q.stride()             # (20480, 4096, 128, 1)
Q = Q.transpose(1, 2)  # The attention function does this.
Q.stride()             # (20480, 128, 4096, 1)
Q = Q.transpose(1, 2)  # fast_rope_embedding() undoes it.
Q.stride()             # (20480, 4096, 128, 1)
Q.view(5, 4096)        # Works. Each row is one token again.
```

After the second transposition, the 32 heads of one token are again next to each other in memory. The kernel relies on that.

#### Launch one program for each token and head

```python
# rope_embedding.py — Fast_RoPE_Embedding.forward()
# Q: (1, 5, 32, 128) in bfloat16.
def forward(ctx, Q, cos, sin):
    # (max_positions, 128).
    # Some versions add two 1s in front.
    cos, sin = cos.squeeze(), sin.squeeze()
    batch, seq_len, n_heads, head_dim = Q.shape
    # (5, 4096): one row for each token,
    # holding all its heads.
    Q = Q.view(batch*seq_len, n_heads*head_dim)
    n_rows, n_cols = Q.shape
    # 5 <= max_positions.
    # Every position has a row of angles.
    assert(seq_len <= cos.shape[0])

    # [TODO] Changing blocksize to head_dim//2 seems to have
    # some concurrency / un-deterministic issues.
    # 128 and 4
    BLOCK_SIZE, num_warps = calculate_settings(head_dim) # (head_dim//2)
    # 5 rows by 32 heads: 160 programs.
    _rope_embedding[(n_rows, n_heads,)](
          Q,   Q.stride(0),
        cos, cos.stride(0),
        sin, sin.stride(0),
        seq_len, head_dim,
        BACKWARD_PASS = False,
        BLOCK_SIZE = BLOCK_SIZE,
        num_warps  = num_warps,
    )
    ctx.BLOCK_SIZE = BLOCK_SIZE
    ctx.num_warps  = num_warps
    # References to two tables that
    # every layer shares.
    ctx.cos = cos # Don't need save_for_backward since a view
    ctx.sin = sin
    # The same memory that came in,
    # now holding rotated queries.
    return Q.view(batch, seq_len, n_heads, head_dim)
```

There is no `torch.empty()` in this function. The kernel receives `Q` as its input and its output.

**Where do the two tables come from?** Transformers builds them once, when it creates the model. Each has one row for every position and 128 columns. Row 2 of `cos` holds the cosines of the 64 angles for position 2, written out twice, because Hugging Face's own formula multiplies all 128 features at once. nano-vLLM builds the same angles in {doc}`get_rope() <../nano-vllm/rotary_embedding>`, without the repetition.

**How large are the tables, and in which type?** Transformers builds them in the constructor of `LlamaRotaryEmbedding`.

```python
# transformers/models/llama/modeling_llama.py, version 4.36.2 — LlamaRotaryEmbedding
# dim = 128, max_position_embeddings = 4096, base = 10000.
inv_freq = 1.0 / (self.base ** (torch.arange(0, self.dim, 2).float().to(device) / self.dim))
self.register_buffer("inv_freq", inv_freq, persistent=False)
# ...
self._set_cos_sin_cache(
    seq_len=max_position_embeddings, device=self.inv_freq.device, dtype=torch.get_default_dtype()
)

def _set_cos_sin_cache(self, seq_len, device, dtype):
    self.max_seq_len_cached = seq_len
    t = torch.arange(self.max_seq_len_cached, device=device, dtype=self.inv_freq.dtype)

    freqs = torch.outer(t, self.inv_freq)
    # Different from paper, but it uses a different permutation in order to obtain the same calculation
    emb = torch.cat((freqs, freqs), dim=-1)
    self.register_buffer("cos_cached", emb.cos().to(dtype), persistent=False)
    self.register_buffer("sin_cached", emb.sin().to(dtype), persistent=False)
```

The length is `max_position_embeddings`, which {doc}`llama.py <llama>` sets to $\max(2048,4096)=4096$ for P's script, not to the 2048 positions the script trains on. So each table is $(4096,128)$.

The angles are computed in `float32`, because `inv_freq` is. The tables are then stored in the default type at the moment the model is built. `from_pretrained()` sets that default to its `torch_dtype` while it builds the model, so with Unsloth's `bfloat16` both tables are `bfloat16`, 1,048,576 bytes each. `bfloat16` keeps 8 significant bits, so a stored cosine can differ from the one computed by up to half a step:

$$
|\cos\theta|\in[\tfrac12,1)\ \Longrightarrow\ \text{step}=2^{-8},\qquad
\text{error}\le2^{-9}\approx0.00195 .
$$

Row 2, pair 0 has $\theta=2$. The cosine computed is $-0.4161468$, and the table holds $-0.4160156$. Over the whole $(4096,128)$ table, the largest difference is exactly $2^{-9}$, and the largest relative difference is $0.0039\approx2^{-8}$, as the bound for 8 significant bits gives.

Unsloth's own `from_pretrained()` on the small Llama gave tables of shape $(64,16)$, its `max_position_embeddings` by its head size, in `bfloat16`, with `inv_freq` in `float32`.

#### 1.1–1.2 Rotate in either direction

Follow the program for row 2 and head 1. The comments marked `[F]` belong to the forward pass, where `Q` points to the queries. Those marked `[B]` belong to the backward pass, where the same argument points to their gradient. The values are those of pair 0 from Section 1.3.

```python
# rope_embedding.py — _rope_embedding(), row 2, head 1
def _rope_embedding(
    Q,     Q_row_stride,
    cos, cos_row_stride,
    sin, sin_row_stride,
    seqlen, head_dim,
    BACKWARD_PASS: tl.constexpr,
    BLOCK_SIZE : tl.constexpr,
):
    # 2
    row_position  = tl.program_id(0)
    # 1
    head_position = tl.program_id(1)
    # 0 to 127
    col_offsets  = tl.arange(0, BLOCK_SIZE)
    # 64
    half_head_dim = head_dim // 2
    # True for the first 64 offsets,
    # one for each pair.
    mask = col_offsets < half_head_dim

    # 2 % 5 = 2, the position of T2
    # within its example.
    rot_position = row_position % seqlen

    # 2 * 4096 + 1 * 128 = 8320,
    # where head 1 of T2 begins.
    Q   += row_position*  Q_row_stride + head_position*head_dim
    # 2 * 128 = 256, row 2 of each table.
    cos += rot_position*cos_row_stride
    sin += rot_position*sin_row_stride

    # Features 0 to 63 of the head.
    # Pair 0: a = 1.
    Q1   = tl.load(Q   + half_head_dim*0 + col_offsets, mask = mask, other = 0)
    # Pair 0: 0.909
    sin1 = tl.load(sin + half_head_dim*0 + col_offsets, mask = mask, other = 0)
    # Pair 0: -0.416
    cos1 = tl.load(cos + half_head_dim*0 + col_offsets, mask = mask, other = 0)

    # Features 64 to 127. Pair 0: b = 0.
    Q2   = tl.load(Q   + half_head_dim*1 + col_offsets, mask = mask, other = 0)
    # RoPE repeats sin and cos so 128 = [64, 64].

    # [F] False, so sin1 stays at 0.909.
    # [B] True.
    if BACKWARD_PASS:
        # ... the source's comment,
        # discussed below
        # [B] 0.909 -> -0.909
        sin1 = -sin1

    # [F] 1 * -0.416 - 0 *  0.909 = -0.416
    # [B] 1 * -0.416 - 0 * -0.909 = -0.416
    tl.store(Q + half_head_dim*0 + col_offsets, Q1*cos1 - Q2*sin1, mask = mask)
    # [F] 0 * -0.416 + 1 *  0.909 =  0.909
    # [B] 0 * -0.416 + 1 * -0.909 = -0.909
    tl.store(Q + half_head_dim*1 + col_offsets, Q2*cos1 + Q1*sin1, mask = mask)
```

One program rotates 64 pairs, which make up one head of one token. All four loads finish before the first store, so writing over `Q` is safe.

**Why take the remainder of the row number?** With a second example in the batch, rows 5 to 9 hold its tokens. Its first token is in row 5, and its position is $5\bmod5=0$. The kernel receives no positions at all. It assumes that every example starts at position 0 and has the same length. That is true of a padded training batch and untrue of nano-vLLM's packed prompts.

**Why does the head number not appear in `cos` or `sin`?** All 32 heads of one token are at the same position, so they use the same angles. The head changes only the address in `Q`.

**Why is half of each block unused?** The program handles 64 pairs, but its block has 128 offsets. The comment in `forward()` explains the choice. A block of `head_dim//2` gave results that weren't always the same from run to run, so the authors kept the larger size and masked the rest.

**How does the source's own comment put it?** It writes the forward pass for a whole head as $Q\cos+QR\sin$. The matrix $R$ swaps the two halves of the head and changes one sign. With $I$ denoting the $64\times64$ identity,

$$
R=\begin{bmatrix}0&I\\-I&0\end{bmatrix},\qquad
R^\top=\begin{bmatrix}0&-I\\I&0\end{bmatrix}=-R.
$$

Going backwards uses $R^\top$. Since $R^\top=-R$, changing the sign of the sine is enough. This $R$ is not the rotation matrix $R_\phi$ from Section 1.1. It is only the part that multiplies the sine.

**Does the test on `BACKWARD_PASS` slow the kernel down?**

```python
# rope_embedding.py — _rope_embedding()
@triton.heuristics({"BACKWARD_PASS": lambda args: args["BACKWARD_PASS"],})
@triton.jit
```

The type `tl.constexpr` marks a value that is known when the kernel is compiled. Triton compiles one version with `True` and another with `False`. The test is settled during compilation, so neither version contains it.

#### Receive the gradient from the attention library

```python
# rope_embedding.py — Fast_RoPE_Embedding.backward()
# dY: (1, 5, 32, 128),
# the gradient of the rotated queries.
def backward(ctx, dY):
    batch, seq_len, n_heads, head_dim = dY.shape
    # (5, 4096). Copies only if
    # the layout doesn't fit.
    dY = dY.reshape(batch*seq_len, n_heads*head_dim)
    # Cannot be .view since the problem lies with dK since
    # K.T's strides are incorrect.
    n_rows, n_cols = dY.shape

    cos = ctx.cos
    sin = ctx.sin

    # The same 160 programs,
    # with the sine reversed.
    _rope_embedding[(n_rows, n_heads,)](
        dY,  dY .stride(0),
        cos, cos.stride(0),
        sin, sin.stride(0),
        seq_len, head_dim,
        BACKWARD_PASS = True,
        BLOCK_SIZE = ctx.BLOCK_SIZE,
        num_warps  = ctx.num_warps,
    )
    # The gradient of the queries
    # before rotation.
    dY = dY.view(batch, seq_len, n_heads, head_dim)
    # Q, cos, sin
    return dY, None, None,
```

The forward pass could use `view()`, because it had arranged the strides itself. This gradient comes from the attention library, which decides how to lay it out. `reshape()` copies the data if the layout doesn't fit, where `view()` would stop with an error.

**Does the backward pass need the queries as they were before rotation?** The kernel wrote over them. The rotation's own gradient uses only the angles. The queries came from {doc}`LoRA_QKV <fast_lora>`, whose backward pass uses its input $X$ and the adapters, never its output. Consequently, nothing needs them.

With separate PyTorch operations, each multiplication and addition in the rotation would allocate another tensor the size of `Q`, and the same again for `K`. They would be freed soon afterwards, so the saving here is mostly in time. In [Unsloth's own benchmark](https://www.unsloth.ai/blog/mistral-benchmark), this kernel cut the training time by 7.6%, more than it reports for the norm or the loss.

### Rotate a token at any position

:::{admonition} Question
:class: question

During generation, one new token arrives at position 5 or 500. How is it rotated when the kernel always counts from zero?
:::

`inplace_rope_embedding()` handles this case. It passes `position_ids` to `Slow_RoPE_Embedding`, which performs the rotation with ordinary PyTorch operations. Suppose P has been processed and one new token arrives at position 5.

```python
# rope_embedding.py — Slow_RoPE_Embedding.forward()
# Q: (1, 32, 1, 128). position_ids = [[5]].
def forward(ctx, Q, cos, sin, position_ids):
    if position_ids is not None:
        # The first two dimensions of cos and sin are always 1, so we can `squeeze` them.
        cos = cos.squeeze(1).squeeze(0)  # [seq_len, dim]
        sin = sin.squeeze(1).squeeze(0)  # [seq_len, dim]
        # Pick row 5 of each table:
        # (1, 1, 1, 128).
        cos = cos[position_ids].unsqueeze(1)  # [bs, 1, seq_len, dim]
        sin = sin[position_ids].unsqueeze(1)  # [bs, 1, seq_len, dim]

    # Q * cos + rotate_half(Q) * sin
    # 64
    half = Q.shape[-1]//2
    # Each pair (a, b) becomes (-b, a).
    RH_Q = torch.cat((-Q[..., half:], Q[..., :half]), dim = -1)
    # (a cos, b cos)
    Q *= cos
    # (-b sin, a sin)
    RH_Q *= sin
    # (a cos - b sin, b cos + a sin)
    Q += RH_Q
    ctx.save_for_backward(cos, sin)
    return Q
```

`RH_Q` is the $QR$ of the kernel's comment. The three in-place lines build the two equations of Section 1.1 term by term. The backward function is the same except for one line, which moves the minus sign.

```python
# rope_embedding.py — Slow_RoPE_Embedding.backward()
# We reverse the minus sign for R.T
# Each pair (da', db') becomes (db', -da').
RH_dY = torch.cat((dY[..., half:], -dY[..., :half]), dim = -1)
```

This version is slower than the kernel, and it needs one extra tensor for `RH_Q`. It still updates `Q` in place.

**Is it right to multiply by `sin` after moving the halves?** In `forward()`, `RH_Q` is built first and then multiplied by `sin`, so the sine of position $j$ multiplies what came from feature $j+64$. That matches Section 1.1 only because the two halves of each row of `sin` are equal. Transformers 4.36 builds the tables as `torch.cat((freqs, freqs), dim=-1)`, so column $j$ and column $j+64$ hold the same angle. The backward function relies on the same fact.

**Does `backward()` keep the gradient it is given?** No. `dY *= cos` and `dY += RH_dY` write into the tensor that PyTorch passed in, as the kernel does in the fast path. The check below found the incoming gradient changed after the call.

#### Check by running

The file at commit `808211931` ran unchanged on a CPU, with Triton's interpreter, against Hugging Face's rotation, `q * cos + rotate_half(q) * sin`, differentiated by autograd.

| Queries and keys, $(B,N,H,d)$ | Forward | $dQ$ | $dK$ |
| --- | --- | --- | --- |
| $(1,5,32,128)$, P's shape | $0$ | $0$ | $0$ |
| $(2,3,4,16)$, two examples | $0$ | $0$ | $0$ |
| $(1,1,1,8)$, one token and one head | $0$ | $0$ | $0$ |
| $(1,7,3,128)$, an odd number of heads | $0$ | $0$ | $0$ |

The differences, in 32 bits, are exactly zero because the kernel performs the same multiplications in the same order. The example of Section 1.3, the pair $(1,0)$ of $T_2$ with $j=0$, came out as $(-0.416,\ 0.909)$. `Slow_RoPE_Embedding` at position 5 also matched exactly, forwards and backwards.

**What does the kernel require of its input?** The strides shown earlier. The same test passed a tensor that had been created as $(B,H,N,d)$ directly, instead of as a transposed $(B,N,H,d)$. `Q.view(batch*seq_len, n_heads*head_dim)` then failed with "view size is not compatible with input tensor's size and stride". `LlamaAttention_fast_forward()` always produces the transposed layout, so this never happens inside Unsloth.

**Does it round the same way in `bfloat16`?** The runs above were in 32 bits. In P's training run, `Q`, `cos` and `sin` are all `bfloat16`, and unlike the other three kernels this one never converts what it loads to `float32`. Triton's interpreter can't answer this: on its own it rounded `bfloat16` wrongly (see {doc}`the norm chapter <rms_layernorm>`). Triton's type rule and the compiled instructions can.

```python
# triton/language/semantic.py, version 3.1.0 — computation_type_impl()
# 4) return bf16 only if both operands are of bf16
if a_ty.is_bf16() or b_ty.is_bf16():
    if div_or_mod:
        return tl.float32
    if a_ty.is_bf16() and b_ty.is_bf16():
        return tl.bfloat16
    return tl.float32
```

So `Q1*cos1`, `Q2*sin1` and their difference are each a `bfloat16` result. Triton compiled `_rope_embedding` for an A100 (`sm_80`), with `BLOCK_SIZE = 128` and 4 warps as `calculate_settings(128)` gives, and these are the instructions for the first store, `Q1*cos1 - Q2*sin1`, in one thread.

```text
fma.rn.bf16 %rs16, %rs10, %rs11, c;   // c = -0.0:  Q1 * cos1, rounded
fma.rn.bf16 %rs17, %rs13, %rs14, c;   // c = -0.0:  Q2 * sin1, rounded
fma.rn.bf16 %rs18, %rs17, c, %rs16;   // c = -1.0:  %rs16 - %rs17, rounded
```

The comments are this course's. `fma.rn.bf16` computes $x\,y+z$ and rounds once to the nearest `bfloat16`. With $z=-0$ it is a plain product, and with $y=-1$ a subtraction, so there are three roundings, one after each operation. The second store, `Q2*cos1 + Q1*sin1`, compiles the same way with $+1$.

Hugging Face's expression in `bfloat16` also rounds after each operation: `q * cos`, `rotate_half(q) * sin`, then the sum. For the first half of a head, `rotate_half(q)` gives $-Q_2$, and

$$
\operatorname{rd}\bigl(\operatorname{rd}(Q_1c)+\operatorname{rd}(-Q_2s)\bigr)
=\operatorname{rd}\bigl(\operatorname{rd}(Q_1c)-\operatorname{rd}(Q_2s)\bigr),
$$

where $\operatorname{rd}$ rounds to the nearest `bfloat16`, because rounding to nearest is symmetric about zero. So on an A100 the kernel should give the same bits as Hugging Face's `bfloat16` rotation. Written out in PyTorch in the kernel's order, on $(1,32,5,128)$ queries with `bfloat16` tables, it gave exactly the same tensor. The same rotation computed in `float32` and rounded once differed from both in 2,339 of 20,480 values. Triton 2.1.0, the version of January 2024, has the same type rule and compiles the kernel to the same six `fma.rn.bf16` instructions.

The kernel's own source has since been run in `bfloat16` as well, in the emulator that {doc}`the norm chapter <rms_layernorm>` describes. On $(1,5,32,128)$ queries, the rotated queries and $dQ$ had the same bits as Hugging Face's in all 20,480 values. Neither check is a run on a GPU.
