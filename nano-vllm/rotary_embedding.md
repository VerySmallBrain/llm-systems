# rotary_embedding.py: rotary position embedding

:::{admonition} Overview
:class: overview

- RoPE treats the 128 features of a head as 64 two-dimensional vectors and rotates each one.
- The angle is the token's position times a frequency fixed for that feature pair.
- Rotating queries and keys makes the positional part of their dot product depend only on relative position.
:::

Source file: [layers/rotary_embedding.py](https://github.com/GeeeekExplorer/nano-vllm/blob/main/nanovllm/layers/rotary_embedding.py).

Motivation adapted from [RoPE video](https://youtu.be/GQPOtyITy54).

## Model parameters and mathematical objective

Use Qwen3-0.6B with tensor parallel world size $P=1$. [Model configuration](https://huggingface.co/Qwen/Qwen3-0.6B/blob/main/config.json).

| Parameter | Symbol | Value |
| --- | --- | --- |
| Hidden dimension | $H$ | 1024 |
| Query heads | $h_q$ | 16 |
| Key/value heads | $h_{kv}$ | 8 |
| Features per head | $d$ | 128 |
| Feature pairs per head | $d/2$ | 64 |
| RoPE base | $\mathrm{base}$ | $10^6$ |
| Configured maximum positions | $L_{\max}$ | 40960 |

The runtime sequence limit may be lower. Our objective is to trace exactly how a token's hidden representation becomes a position-encoded query or key, and why the resulting attention score depends explicitly on relative token position.

## Construct position-dependent rotations

:::{admonition} Question
:class: question

What is being rotated, and how do token position and feature-pair position determine the rotation angles?
:::

### 1.1 From hidden representations to query heads

Consider five illustrative tokens: The, cat, sat, on, grass. Treat The, cat as the prompt and sat, on, grass as the completion. These labels do not assert actual tokenizer output.

**Token position $p$ is the zero-based index in the entire sequence (prompt followed by completion), including any special tokens actually present.** If the prompt contains $L_{\mathrm{prompt}}$ tokens, completion token $c$ (zero-based within the completion) has position $p=L_{\mathrm{prompt}}+c$. Position does not reset when generation begins.

In this example the positions are $0,1,2,3,4$. Let $N=5$ for a forward pass containing the entire illustrative sequence. In a real forward pass, $N$ counts only the tokens currently processed, potentially from multiple sequences; the flattened tensor row index need not equal the sequence position $p$. The mathematical exposition below uses the single-sequence example so that row index and position coincide.

The input to the attention projection is a matrix:

$$
X\in\mathbb R^{N\times H}=\mathbb R^{5\times1024}.
$$

Each row $x_p\in\mathbb R^{1024}$ represents one token. The hidden vector is not yet a query vector.

The full query projection weight matrix and its output are

$$
W_q\in\mathbb R^{2048\times1024},\qquad Q^{\mathrm{flat}}=XW_q^T\in\mathbb R^{5\times2048}.
$$

There are 2048 output features because $h_qd=16\times128=2048$. The hidden dimension need not equal the total query dimension.

For an individual token $p$ and flat output feature $a$, the projection computes

$$
Q^{\mathrm{flat}}_{p,a}=\sum_{i=0}^{1023}X_{p,i}(W_q)_{a,i}.
$$

The weight indices are $a,i$, not $p$. The same learned weights transform every token row. If two input rows are identical, their projected rows are identical; the projection does not use the row index as a numerical positional input.

The 2048 output features are reshaped into 16 heads, each containing 128 features:

$$
Q^{\mathrm{proj}}\in\mathbb R^{5\times16\times128}.
$$

For head index $h=0,\ldots,15$ and within-head feature index $i=0,\ldots,127$,

$$
Q^{\mathrm{proj}}_{p,h,i}=Q^{\mathrm{flat}}_{p,128h+i}.
$$

In the actual Qwen3-0.6B path, the projected query and key heads undergo RMS normalisation before RoPE. Define $Q$ to be the normalised but unrotated query tensor, and $\widetilde Q$ its rotated counterpart. Both have shape $(5,16,128)$. The key tensors $K,\widetilde K$ have shape $(5,8,128)$; the value tensor has shape $(5,8,128)$ and is not rotated. Nano-vLLM computes the three projections together, but their mathematical roles remain distinct.

### 1.2 Select one token and one head

Select the token sat, at position $p=2$, and its first query head, $h=0$. Its original hidden vector is $x_2\in\mathbb R^{1024}$. After projection, reshaping and normalisation, select

$$
q=Q_{2,0,:}\in\mathbb R^{128}.
$$

The input and output of RoPE for this head are

$$
q=(q_0,q_1,\ldots,q_{127}),\qquad \widetilde q=(\widetilde q_0,\widetilde q_1,\ldots,\widetilde q_{127}).
$$

Both are 128-dimensional vectors. The question is how to rotate such a vector using ordinary two-dimensional rotations.

### 1.3 Nano-vLLM splitting — construct 64 planar vectors

Split the head into its first and second halves:

$$
q^{(1)}=(q_0,\ldots,q_{63}),\qquad q^{(2)}=(q_{64},\ldots,q_{127}).
$$

Each half has 64 elements. Pair corresponding coordinates from the two halves:

$$
(q_0,q_{64}),\ (q_1,q_{65}),\ \ldots,\ (q_{63},q_{127}).
$$

For pair index $j=0,\ldots,63$, define the two-dimensional column vector

$$
u_{p,h,j}=\begin{pmatrix}Q_{p,h,j}\\Q_{p,h,j+64}\end{pmatrix}\in\mathbb R^2.
$$

| Pair index $j$ | First coordinate | Second coordinate |
| --- | --- | --- |
| 0 | $Q_{2,0,0}$ | $Q_{2,0,64}$ |
| 1 | $Q_{2,0,1}$ | $Q_{2,0,65}$ |
| 16 | $Q_{2,0,16}$ | $Q_{2,0,80}$ |
| 63 | $Q_{2,0,63}$ | $Q_{2,0,127}$ |

Consider pair 16 in the table.

$$
u_{2,0,16}=
\begin{pmatrix}
Q_{2,0,16}\\
Q_{2,0,80}
\end{pmatrix}.
$$

The first feature occupies position 16 within the first half of the head. The second feature occupies position $80-64=16$ within the second half. Together, they constitute pair 16.

The two feature indices are always 64 apart, whichever pair we select. What changes from one pair to another is **their common position within their respective halves**, denoted by $j$. In this split, we can read $j$ directly from the first feature index or subtract 64 from the second. The separation of 64 tells us which features to pair. Both belong to the same token.

**The two scalar feature values are the coordinates of a single vector in a two-dimensional plane.** Each of the 64 planes is a coordinate subspace of the same 128-dimensional head.

Having constructed this vector, how far should we rotate it?

### 1.4 Determine the rotation angle — two independent notions of position

For our selected vector $u_{2,0,16}$, we have already established three indices.

| Index | Value | Interpretation |
| --- | --- | --- |
| $p$ | 2 | Position of “sat” within the token sequence |
| $h$ | 0 | First query head |
| $j$ | 16 | Position of the feature pair within the head |

Only two of these indices determine the rotation angle.

**The feature-pair position $j$ determines the angular frequency** $\theta_j$. This is the additional rotation, in radians, prescribed for every one-position advance in the token sequence.

$$
\theta_j=\mathrm{base}^{-2j/d}.
$$

**The token position $p$ determines how many such increments are applied.** The resulting rotation angle in radians is

$$
\phi_{p,j}=p\theta_j.
$$

For pair 16, substituting the Qwen3-0.6B parameters $\mathrm{base}=10^6$ and $d=128$ gives

$$
\theta_{16}=(10^6)^{-2(16)/128}=10^{-1.5}\approx 0.031623.
$$

Since “sat” occupies position $p=2$, we apply two such increments.

$$
\phi_{2,16}=2\theta_{16}\approx 0.063246\text{ radians}.
$$

For the first query head of “sat”, we therefore rotate

$$
\boxed{\begin{pmatrix}Q_{2,0,16}\\Q_{2,0,80}\end{pmatrix}
\quad\text{by}\quad 0.063246\text{ radians}}
$$

Notice that we have determined the rotation angle without inspecting either of the numerical feature values.

Let us now examine how each of the two positions independently influences this angle.

### Token position within the prompt and completion

Keep the feature-pair index fixed at $j=16$ and examine the corresponding pair in the first query head of each successive token. The frequency stays the same, so each step adds approximately $0.031623$ radians to the prescribed rotation.

For any fixed pair $j$, moving from token position $p$ to $p+1$ increases the rotation angle by $\theta_j$.

$$
\phi_{p+1,j}-\phi_{p,j}=\theta_j.
$$

More generally, the difference in prescribed rotations between positions $m$ and $n$ is

$$
\phi_{n,j}-\phi_{m,j}=(n-m)\theta_j.
$$

| Token | Position $p$ | Angle of pair 0 | Angle of pair 16 |
| --- | --- | --- | --- |
| The | 0 | 0 | 0 |
| cat | 1 | 1 | 0.031623 |
| sat | 2 | 2 | 0.063246 |
| on | 3 | 3 | 0.094868 |
| grass | 4 | 4 | 0.126491 |

These are rotation angles, not the final orientations of the actual feature vectors. Different tokens generally have different original feature values and orientations. All 64 pairs of one head of one token share the same $p$.

### Feature-pair position within the head

Return to the token “sat” at position $p=2$ and its first query head $h=0$. This time, keep the token position fixed and vary $j$ across the 64 feature pairs constructed in §1.3. For each pair, the frequency is

$$
\theta_j=(10^6)^{-2j/128}=10^{-6j/64}.
$$

| Pair $j$ | Coordinates | Frequency $\theta_j$ | Angle at $p=2$ |
| --- | --- | --- | --- |
| 0 | (0, 64) | 1 | 2 |
| 16 | (16, 80) | 0.031623 | 0.063246 |
| 32 | (32, 96) | 0.001 | 0.002 |
| 48 | (48, 112) | 0.000031623 | 0.000063246 |
| 63 | (63, 127) | 0.000001241 | 0.000002482 |

The ratio between successive frequencies is constant:

$$
\frac{\theta_{j+1}}{\theta_j}=\mathrm{base}^{-2/d}.
$$

Pair 16 rotates approximately 31.6 times more slowly than pair 0; pair 32 rotates 1000 times more slowly. The frequency schedule is shared by every query and key head and every token; it is not learned.

**Token position determines the accumulated angular displacement; feature-pair position determines the angular displacement per token advance.** Neither the head index nor the scalar feature values determines the rotation angle.

## Apply the rotary transformation

:::{admonition} Question
:class: question

How are position-dependent coefficients applied to query and key features while preserving the head representation?
:::

### 2.1 Rotate one planar vector — cosine and sine

For a selected pair, write its original coordinates as $a=Q_{p,h,j}$ and $b=Q_{p,h,j+64}$. Define $\phi=\phi_{p,j}$.

The original vector has magnitude $r=\sqrt{a^2+b^2}$. For a nonzero vector, let $\alpha$ be its original orientation, so

$$
a=r\cos\alpha,\qquad b=r\sin\alpha.
$$

Rotating the entire vector counterclockwise by $\phi$ changes its orientation to $\alpha+\phi$ while retaining radius $r$:

$$
a'=r\cos(\alpha+\phi),\qquad b'=r\sin(\alpha+\phi).
$$

Expanding the trigonometric addition identities gives

$$
a'=r\cos\alpha\cos\phi-r\sin\alpha\sin\phi.
$$

$$
b'=r\sin\alpha\cos\phi+r\cos\alpha\sin\phi.
$$

Substitute the original coordinates:

$$
a'=a\cos\phi-b\sin\phi.
$$

$$
b'=b\cos\phi+a\sin\phi.
$$

Equivalently,

$$
\begin{pmatrix}a'\\b'\end{pmatrix}=\begin{pmatrix}\cos\phi&-\sin\phi\\\sin\phi&\cos\phi\end{pmatrix}\begin{pmatrix}a\\b\end{pmatrix}.
$$

The two output scalars are the new coordinates of the same rotated vector. Both depend on both original coordinates; there are not two separate rotation angles.

:::{container} rope-figure rope-azimuth
A vector in one feature-pair plane rotates from angle $\alpha$ to $\alpha+p\theta_j$ while its radius stays the same.
:::

The azimuthal angle changes within the selected coordinate plane while the radius remains constant. The illustrated angle is schematic.

For the selected token sat and pair 0, $\phi=2$ radians. The two coefficients are $\cos(2)\approx-0.416147$ and $\sin(2)\approx0.909297$. Thus

$$
\widetilde Q_{2,0,0}\approx-0.416147Q_{2,0,0}-0.909297Q_{2,0,64}.
$$

$$
\widetilde Q_{2,0,64}\approx-0.416147Q_{2,0,64}+0.909297Q_{2,0,0}.
$$

These are actual model-derived rotation coefficients; no arbitrary feature values are assumed.

### Magnitude preservation

Squaring and adding the two rotated coordinates yields

$$
(a')^2+(b')^2=(a\cos\phi-b\sin\phi)^2+(b\cos\phi+a\sin\phi)^2.
$$

The cross terms cancel, leaving

$$
(a')^2+(b')^2=(a^2+b^2)(\cos^2\phi+\sin^2\phi)=a^2+b^2.
$$

Individual coordinate magnitudes can change; the joint vector magnitude does not. The zero vector remains zero. These identities hold in exact arithmetic; floating-point computations introduce rounding.

### 2.2 Repeat for every pair and reassemble the head

The fully indexed componentwise equations are

$$
\widetilde Q_{p,h,j}=Q_{p,h,j}\cos\phi_{p,j}-Q_{p,h,j+64}\sin\phi_{p,j}.
$$

$$
\widetilde Q_{p,h,j+64}=Q_{p,h,j+64}\cos\phi_{p,j}+Q_{p,h,j}\sin\phi_{p,j}.
$$

Repeat for all 64 pairs. The first output coordinate of each pair occupies the original first-half slot; the second occupies the original second-half slot. Thus 64 rotations produce 128 scalar outputs, not 64 outputs.

:::{container} rope-figure rope-planes
The same starting vector at positions 0 to 4 sweeps 229.18° in pair 0, 7.25° in pair 16 and 0.23° in pair 32.
:::

The diagram holds the starting vector fixed to isolate the positional transformation. Actual token representations need not have identical starting vectors.

The complete rotation can be represented by a single matrix in split-half coordinate order:

$$
R_p=\begin{pmatrix}\cos_p&-\sin_p\\\sin_p&\cos_p\end{pmatrix}\in\mathbb R^{128\times128}.
$$

Here $\cos_p$ and $\sin_p$ are diagonal matrices of shape $(64,64)$:

$$
\cos_p=\operatorname{diag}(\cos\phi_{p,0},\ldots,\cos\phi_{p,63}).
$$

$$
\sin_p=\operatorname{diag}(\sin\phi_{p,0},\ldots,\sin\phi_{p,63}).
$$

For the selected head, $\widetilde q=R_pq$. Since every pair preserves its magnitude, summing over pairs gives

$$
\lVert\widetilde q\rVert_2^2=\sum_{j=0}^{63}(\widetilde q_j^2+\widetilde q_{j+64}^2)=\lVert q\rVert_2^2.
$$

Nano-vLLM never constructs the dense matrix. It applies the two componentwise equations simultaneously to all tokens, heads and pairs. The complete output shapes remain $(N,16,128)$ for queries and $(N,8,128)$ for keys at $P=1$.

### 2.3 Why rotate queries and keys — relative token positioning

Consider an unrotated query head $q$ at position $m$ and a corresponding key head $k$ at position $n$ within the same prompt-plus-completion sequence, both in $\mathbb R^{128}$. In grouped-query attention, the selected query head uses its assigned key head.

For pair $j$, let $u_j=(q_j,q_{j+64})$ and $v_j=(k_j,k_{j+64})$. Let $\alpha_j$ be the original signed angle from $u_j$ to $v_j$ when both are nonzero. RoPE rotates the query pair by $m\theta_j$ and the key pair by $n\theta_j$. The resulting signed angular difference is

$$
\alpha_j+n\theta_j-m\theta_j=\alpha_j+(n-m)\theta_j.
$$

The dot product of the rotated pair vectors is therefore

$$
\lVert u_j\rVert\lVert v_j\rVert\cos(\alpha_j+(n-m)\theta_j).
$$

Summing the contributions of all pairs gives the full dot product. In matrix notation, orthogonality and composition of rotations imply

$$
R_m^TR_n=R_{n-m}.
$$

Consequently,

$$
(R_mq)^T(R_nk)=q^TR_{n-m}k.
$$

Equivalently,

$$
\sum_{j=0}^{63}\lVert u_j\rVert\lVert v_j\rVert\cos(\alpha_j+(n-m)\theta_j).
$$

A zero pair contributes zero regardless of angle. Attention computes the ordinary dot product, not an explicit angular-distance calculation. The positional transformation depends on relative displacement; the score also depends on the original learned content and need not decrease monotonically with distance. Values are not rotated.

**Absolute token positions determine individual rotations; relative token positions determine the rotational contribution to query–key interactions.**

## Source code and implementation

### Complete source code

```python
from functools import lru_cache
import torch
from torch import nn

def apply_rotary_emb(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> torch.Tensor:
    x1, x2 = torch.chunk(x.float(), 2, dim=-1)
    y1 = x1 * cos - x2 * sin
    y2 = x2 * cos + x1 * sin
    return torch.cat((y1, y2), dim=-1).to(x.dtype)

class RotaryEmbedding(nn.Module):

    def __init__(
        self,
        head_size: int,
        rotary_dim: int,
        max_position_embeddings: int,
        base: float,
    ) -> None:
        super().__init__()
        self.head_size = head_size
        assert rotary_dim == head_size
        inv_freq = 1.0 / (base**(torch.arange(0, rotary_dim, 2, dtype=torch.float) / rotary_dim))
        t = torch.arange(max_position_embeddings, dtype=torch.float)
        freqs = torch.einsum("i,j -> ij", t, inv_freq)
        cos = freqs.cos()
        sin = freqs.sin()
        cache = torch.cat((cos, sin), dim=-1).unsqueeze_(1)
        self.register_buffer("cos_sin_cache", cache, persistent=False)

    @torch.compile
    def forward(
        self,
        positions: torch.Tensor,
        query: torch.Tensor,
        key: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        cos_sin = self.cos_sin_cache[positions]
        cos, sin = cos_sin.chunk(2, dim=-1)
        query = apply_rotary_emb(query, cos, sin)
        key = apply_rotary_emb(key, cos, sin)
        return query, key

@lru_cache(1)
def get_rope(
    head_size: int,
    rotary_dim: int,
    max_position: int,
    base: float,
):
    rotary_emb = RotaryEmbedding(head_size, rotary_dim, max_position, base)
    return rotary_emb

```

### Construct position-dependent rotations

:::{admonition} Question
:class: question

What is being rotated, and how do token position and feature-pair position determine the rotation angles?
:::

#### 1.3 Nano-vLLM splitting — construct 64 planar vectors

The caller supplies projected, head-normalised query and key tensors. The argument `x` of `apply_rotary_emb(x, cos, sin)` is the entire query tensor on the first call and the entire key tensor on the second call, not a selected token or head. At $P=1$, their shapes are $(N,16,128)$ and $(N,8,128)$ respectively. Here $N$ counts all tokens processed in the current forward pass, potentially from multiple sequences.

`x1, x2 = torch.chunk(x.float(), 2, dim=-1)` first converts the input to FP32 and then splits the last dimension of length 128 into two halves of length 64. The token and head axes remain unchanged. For queries:

$$
\underbrace{(N,16,128)}_{x}\longrightarrow\underbrace{(N,16,64)}_{x_1},\quad\underbrace{(N,16,64)}_{x_2}
$$

The two halves contain feature indices 0–63 and 64–127 respectively. Pair $j$ consists of features $j$ and $j+64$; the pairing is fixed by index, not selected dynamically.

Let $X$ denote the input query or key tensor, and $X^{(1)},X^{(2)}$ the two halves:

$$
X^{(1)}_{b,h,j}=X_{b,h,j}.
$$

$$
X^{(2)}_{b,h,j}=X_{b,h,j+64}.
$$

The split does not create a separate explicit axis of length two; the two coordinates reside in separate tensors. For queries, each half has shape $(N,16,64)$; for keys, $(N,8,64)$.

#### 1.4 Determine the rotation angle — two independent notions of position

Initialisation — `RotaryEmbedding.__init__`

| Initialisation tensor | Shape | Meaning |
| --- | --- | --- |
| inv_freq | $(d/2,)$ | Pair frequencies |
| t | $(L_{\max},)$ | Supported positions |
| freqs | $(L_{\max},d/2)$ | Outer product of positions and frequencies |
| cos, sin | $(L_{\max},d/2)$ | Precomputed coefficients |
| cache | $(L_{\max},1,d)$ | Concatenated cosine and sine |

`torch.arange(0, rotary_dim, 2, dtype=torch.float)` generates $(0,2,4,\ldots,126)$. These are the exponents' numerators $2j$, not the coordinates being paired. Dividing by `rotary_dim` ($d=128$) produces the 64 exponents $2j/d$. Raising `base` ($10^6$) to these powers and taking the reciprocal implements

$$
\theta_j=\frac{1}{\mathrm{base}^{2j/d}},\qquad j=0,\ldots,63.
$$

Thus `inv_freq` is a vector of shape $(64,)$ containing $(\theta_0,\ldots,\theta_{63})$. Its entry $j$ determines the angular displacement per token advance of the feature pair $(j,j+64)$ within every query or key head.

`t = torch.arange(max_position_embeddings, dtype=torch.float)` produces the supported positions $0,\ldots,L_{\max}-1$, with shape $(40960,)$. Unlike the feature-pair index $j$, the index $p$ refers to the zero-based position in the complete prompt-plus-completion sequence, not the position within the completion alone.

`torch.einsum("i,j -> ij", t, inv_freq)` computes the outer product, not a dot product or reduction. The code's index i corresponds to the absolute token position $p$ within the prompt-plus-completion sequence; j corresponds to the feature-pair index $j$ within a single attention head.

$$
F=t\theta^T\in\mathbb R^{40960\times64}.
$$

Here $t$ and $\theta$ are treated as column vectors in the mathematical outer product. Explicitly,

$$
F=\begin{pmatrix}0\\1\\2\\\vdots\\40959\end{pmatrix}\begin{pmatrix}\theta_0&\theta_1&\cdots&\theta_{63}\end{pmatrix}.
$$

$$
F=\begin{pmatrix}0&0&\cdots&0\\\theta_0&\theta_1&\cdots&\theta_{63}\\2\theta_0&2\theta_1&\cdots&2\theta_{63}\\\vdots&\vdots&\ddots&\vdots\\40959\theta_0&40959\theta_1&\cdots&40959\theta_{63}\end{pmatrix}.
$$

The outer product multiplies every element of the position vector by every element of the frequency vector, without summation.

| Einstein summation expression | Meaning |
| --- | --- |
| `i` | Index into the vector of supported prompt-plus-completion positions |
| `j` | Index into the frequency vector for feature pairs within one head |
| `-> ij` | Retain both indices in the output; no reduction |

Equivalent PyTorch expressions are `torch.outer(t, inv_freq)` and `t[:, None] * inv_freq[None, :]`. The latter broadcasts tensors of shapes $(40960,1)$ and $(1,64)$ to $(40960,64)$.

Every matrix entry is

$$
F_{p,j}=p\theta_j=\phi_{p,j}.
$$

Each row contains the 64 rotation angles for one token position; each column contains the angles for one feature pair across all supported positions. For the token sat at $p=2$, entry $(2,16)$ is approximately 0.063246 radians. This is precisely the angle derived in Section 1.4, not the final orientation of the feature vector.

`cos = freqs.cos()` and `sin = freqs.sin()` apply cosine and sine elementwise to the angle matrix:

$$
\mathtt{cos}[p,j]=\cos(p\theta_j),\qquad \mathtt{sin}[p,j]=\sin(p\theta_j).
$$

Both arrays have shape $(40960,64)$. Here `cos` and `sin` are coefficient tables, not the diagonal matrices $\cos_p,\sin_p$ of Section 2.2. Their rows contain the diagonal entries of those matrices.

The same two precomputed coefficients are used for both coordinate updates in Section 2.1. Neither coefficient depends on the actual feature values $a,b$, so all coefficients can be calculated before any query or key arrives. The implementation does not compute the original orientation of the planar vector.

`torch.cat((cos, sin), dim=-1)` concatenates the tables along their feature-pair axis, producing a tensor of shape $(40960,128)$. Row $p$ contains

$$
\begin{gathered}
(\cos\phi_{p,0},\ldots,\cos\phi_{p,63},\\
\sin\phi_{p,0},\ldots,\sin\phi_{p,63}).
\end{gathered}
$$

The first 64 entries are cosine coefficients; the next 64 are sine coefficients. This is a coefficient cache, not a query or key tensor, despite its last dimension also being 128.

`unsqueeze_(1)` inserts a singleton head axis, changing the shape to $(40960,1,128)$. As established in Section 1.4, the rotation angle depends on $p,j$ but not on head index $h$. The singleton dimension enables the same coefficients to broadcast across all 16 query heads or all 8 key heads during the forward pass, without storing separate copies for each head.

The singleton dimension is used in the coefficient multiplications in `apply_rotary_emb` (the coefficient selection and broadcasting subsection).

Without the singleton axis, the selected cosine table would have shape $(N,64)$. PyTorch aligns axes from the right, treating that shape as $(1,N,64)$ when multiplying a three-dimensional tensor. The token axis would therefore align with the head axis instead of the token axis; this generally fails or produces incorrect broadcasting. Inserting the axis explicitly gives $(N,1,64)$, aligning token rows and feature pairs correctly while broadcasting over heads. The same mechanism works for keys with 8 heads. See the coefficient selection and broadcasting subsection for the broadcasting trace.

#### Register the coefficient cache

`self.register_buffer("cos_sin_cache", cache, persistent=False)` registers the fixed coefficient tensor as a module buffer. It follows module device transfers but is excluded from the state dictionary. It is not a trainable parameter: the frequency assignment is predetermined.

### Apply the rotary transformation

:::{admonition} Question
:class: question

How are position-dependent coefficients applied to query and key features while preserving the head representation?
:::

#### Select and broadcast rotation coefficients

The coefficient cache is constructed once in `RotaryEmbedding.__init__` and registered as the module buffer `self.cos_sin_cache`. It contains fixed cosine and sine coefficients for every supported absolute token position and feature pair, not query or key features. It is distinct from the KV cache.

`RotaryEmbedding.forward` retrieves the rows required by the current tokens, separates their cosine and sine coefficients, and passes them to `apply_rotary_emb`:

```python
cos_sin = self.cos_sin_cache[positions]
cos, sin = cos_sin.chunk(2, dim=-1)
query = apply_rotary_emb(query, cos, sin)
key = apply_rotary_emb(key, cos, sin)
```

`apply_rotary_emb` never accesses the cache or the position vector itself. It receives the selected coefficients as arguments and uses them to rotate the supplied features. Absolute position determines each individual rotation; relative position emerges only when attention compares rotated queries and keys (Section 2.3).

**Forward pass — `RotaryEmbedding.forward`**

The input tensors are the unrotated, head-normalised query and key tensors described in Section 1.1. In this subsection, $N$ is the number of tokens processed in the current forward pass, $b$ is a flattened token row index, $p_b$ is that token's absolute position in its own prompt-plus-completion sequence, $h$ denotes a head index in indexed equations, and $H_{\mathrm{heads}}$ denotes the number of heads of the input tensor (16 for queries or 8 for keys at $P=1$).

| Forward tensor | Shape | Meaning |
| --- | --- | --- |
| positions | $(N,)$ | Absolute sequence position of each current token |
| query | $(N,16,128)$ | Unrotated query heads |
| key | $(N,8,128)$ | Unrotated key heads |
| cos_sin | $(N,1,128)$ | Selected packed coefficient rows |
| cos, sin | $(N,1,64)$ | Selected coefficients for each pair |
| x | $(N,H_{\mathrm{heads}},128)$ | Query or key input to rotation |
| x1, x2 | $(N,H_{\mathrm{heads}},64)$ | Original coordinate halves |
| y1, y2 | $(N,H_{\mathrm{heads}},64)$ | Rotated coordinate halves |
| output | $(N,H_{\mathrm{heads}},128)$ | Reassembled rotated heads |

`cos_sin = self.cos_sin_cache[positions]` selects rows along the first axis of the coefficient cache.

The cache contains coefficients for all supported positions, with shape $(L_{\max},1,128)=(40960,1,128)$. Indexing retrieves only the rows required by the N tokens processed in the current forward pass:

$$
(L_{\max},1,128)\longrightarrow(N,1,128).
$$

During prefill, these rows correspond to the prompt tokens being processed; during decoding, typically one completion token per sequence. The original cache remains unchanged.

Token positions are zero-based relative to the beginning of the entire prompt and completion, not the beginning of the completion. For a prompt of length $L_{\mathrm{prompt}}$, the first completion token has position $L_{\mathrm{prompt}}$, and completion token index $c$ has position $L_{\mathrm{prompt}}+c$.

Let

$$
\mathrm{positions}=(p_0,p_1,\ldots,p_{N-1}),
$$

where $p_b$ is the absolute sequence position of the token at flattened input row b. The selected coefficient tensor A therefore satisfies

$$
A_{b,0,i}=\mathrm{cache}_{p_b,0,i},\qquad i=0,\ldots,127.
$$

For example, when processing the first completion tokens of two sequences with prompt lengths $L_A,L_B$, the position vector is $(L_A,L_B)$, although the current tensor row indices are 0 and 1. Each row retrieves the coefficients for its own sequence position. Thus row 0 uses angles $L_A\theta_j$ and row 1 uses angles $L_B\theta_j$, regardless of their flattened row indices. These angles determine the coefficients passed to the rotation function.

`cos, sin = cos_sin.chunk(2, dim=-1)` splits the last dimension into two equal halves. The packed cache was constructed with cosine entries first and sine entries second, so this operation reverses the earlier concatenation.

$$
\mathrm{cos}_{b,0,j}=A_{b,0,j}=\cos(p_b\theta_j).
$$

$$
\mathrm{sin}_{b,0,j}=A_{b,0,j+64}=\sin(p_b\theta_j).
$$

Here $j=0,\ldots,63$ indexes feature pairs within one head, and both resulting tensors have shape $(N,1,64)$. The index offset 64 separates the two coefficient tables; it is not a difference in token positions.

`query = apply_rotary_emb(query, cos, sin)` and `key = apply_rotary_emb(key, cos, sin)` call the same function with different input tensors. As established in Section 1.4, the angle $\phi_{p_b,j}=p_b\theta_j$ does not depend on head index or on whether the input is a query or key. Consequently, both calls can use the same coefficient tensors, despite their different head counts.

For each token, all 128 features of each of the 16 query heads participate in RoPE. Features are rotated in pairs, not individually: each head contains 64 planar vectors, giving

$$
\underbrace{16}_{\text{heads}}\times\underbrace{64}_{\text{feature pairs}}=1024
$$

planar rotations per token for queries. The eight key heads undergo another 512 planar rotations per token. Value heads are not rotated.

Only 64 cosine–sine coefficient pairs per token are needed for both queries and keys, since corresponding feature pairs across all heads use the same angle $\phi_{p_b,j}=p_b\theta_j$. No rotation mixes features belonging to different heads or tokens. This sharing is precisely why broadcasting is used below.

**Planar rotation — `apply_rotary_emb`**

```python
x1, x2 = torch.chunk(x.float(), 2, dim=-1)
y1 = x1 * cos - x2 * sin
y2 = x2 * cos + x1 * sin
```

The argument `x` contains all $N$ current token rows, with 16 query heads or 8 key heads per row. As shown in Section 1.3, `chunk` splits only the feature axis: for queries, `x1` and `x2` each have shape $(N,16,64)$. The variables `cos` and `sin` are the selected coefficient tensors, each of shape $(N,1,64)$. Their $N$ rows correspond exactly to the $N$ rows of both coordinate halves.

For queries, broadcasting logically expands the coefficient tensor from $(N,1,64)$ to $(N,16,64)$ before the elementwise (Hadamard) product:

$$
(N,16,64)\odot(N,16,64)\longrightarrow(N,16,64)
$$

For keys, the head dimension is 8 instead of 16. PyTorch aligns dimensions from the right. The meaning of each axis explains why this works:

- Token axis: each token row receives the coefficients selected for its own absolute sequence position.
- Head axis: the singleton coefficient axis broadcasts across all heads of that token.
- Feature-pair axis: each of the 64 pairs receives its corresponding coefficient.

Only the head axis is broadcast; the token and feature-pair axes already match.

| Axis | Coordinate half | Coefficients | Output |
| --- | --- | --- | --- |
| Token row | $N$ | $N$ | $N$ |
| Head | 16 or 8 | 1 | 16 or 8 |
| Feature pair | 64 | 64 | 64 |

For example, the actual output of `x1 * cos` is a tensor of scaled first coordinates:

$$
Z_{b,h,j}=X^{(1)}_{b,h,j}\cos(p_b\theta_j)
$$

The output tensor $Z$ has shape $(N,H_{\mathrm{heads}},64)$.

This multiplication is only one term of the rotation, not the complete rotated vector. For the two sequences above, row 0 uses $\cos(L_A\theta_j)$ and row 1 uses $\cos(L_B\theta_j)$ across their respective heads.

For example, the coefficient used for query head 0 and query head 15 of the same token row and pair is identical. Mathematically, both access $\mathrm{cos}_{b,0,j}$ and $\mathrm{sin}_{b,0,j}$. Broadcasting does not require explicitly replicating the coefficient tensor across heads. The complete vectorised rotation therefore performs $N\times16\times64$ query rotations and $N\times8\times64$ key rotations without explicit loops over tokens, heads or pairs.

#### 2.1 Rotate one planar vector — cosine and sine

`y1 = x1 * cos - x2 * sin` and `y2 = x2 * cos + x1 * sin` implement the planar rotation derived using the trigonometric addition identities.

$$
Y^{(1)}_{b,h,j}=X^{(1)}_{b,h,j}\cos(p_b\theta_j)-X^{(2)}_{b,h,j}\sin(p_b\theta_j).
$$

$$
Y^{(2)}_{b,h,j}=X^{(2)}_{b,h,j}\cos(p_b\theta_j)+X^{(1)}_{b,h,j}\sin(p_b\theta_j).
$$

Each expression consists of broadcast elementwise multiplications followed by addition or subtraction; no reduction over the token, head or pair axes occurs. Both outputs use the original coordinate halves, not an already updated half. No dense rotation matrix is constructed.

#### 2.2 Repeat for every pair and reassemble the head

`torch.cat((y1, y2), dim=-1)` places the first rotated coordinates in slots 0–63 and the second rotated coordinates in slots 64–127. In mathematical notation,

$$
\widetilde X_{b,h,j}=Y^{(1)}_{b,h,j}.
$$

$$
\widetilde X_{b,h,j+64}=Y^{(2)}_{b,h,j}.
$$

This restores the original head dimension of 128, preserving the split-half coordinate order rather than interleaving pairs. The resulting query and key tensors retain shapes $(N,16,128)$ and $(N,8,128)$.

#### Restore the original numerical precision

`x.float()` converts the input features to FP32 before rotation, whereas `.to(x.dtype)` converts the rotated features back to the original input dtype.

For a BF16 input, the progression is

$$
\underbrace{\mathrm{BF16}}_{\text{Input}}\longrightarrow\underbrace{\mathrm{FP32}}_{\text{Rotation}}\longrightarrow\underbrace{\mathrm{BF16}}_{\text{Output}}.
$$

The tensor dimensions are unaffected. FP32 reduces arithmetic rounding during rotation; converting back maintains the expected activation dtype and memory requirements. Rounding means exact norm preservation need not hold numerically.

The enclosing forward method returns these rotated queries and keys. The subsequent attention operation uses their dot products, whose relative-position property was derived in Section 2.3. The `@torch.compile` decorator makes the forward computation eligible for compiler optimisation; it does not alter the mathematical definition.

### Implementation-specific module reuse

#### Module reuse — `get_rope`

`get_rope(head_size, rotary_dim, max_position, base)` constructs a `RotaryEmbedding` using the supplied configuration. The assertion `rotary_dim == head_size` ensures that all 128 features participate in the split-half rotation, rather than only a subset.

Without `@lru_cache(1)`, constructing 28 decoder layers with identical rotary configurations would ordinarily construct 28 separate rotary modules and coefficient buffers.

With caching, consecutive calls using identical arguments reuse the same module and its $(40960,1,128)$ coefficient buffer:

$$
28\text{ identical configurations}\longrightarrow 1\text{ shared rotary module}.
$$

The learned query and key projections remain distinct across decoder layers. Only the fixed positional transformation is shared. This is possible because the coefficient cache depends on architectural parameters and positions, not on the learned features of a particular layer.

The cache retains one argument combination; a different combination can evict the previous entry. This is module reuse, not the attention KV cache.
