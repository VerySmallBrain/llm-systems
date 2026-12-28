# activation.py: gated activation

:::{admonition} Overview
:class: overview

- The gated MLP makes two projections of each token: a gate and the feature values it modulates.
- `SiluAndMul` applies SiLU to the gate and multiplies the two feature by feature.
- Each GPU can do this on its own share of the features, with no communication.
:::

Source file: [layers/activation.py](https://github.com/GeeeekExplorer/nano-vllm/blob/main/nanovllm/layers/activation.py).

## Mathematical operation

The module implements the nonlinear portion of the gated MLP, not the learned projections themselves.

**Dimensions**

| Symbol | Meaning |
| --- | --- |
| $N$ | Number of token representations processed together |
| $H$ | Hidden dimension: number of input features per token |
| $I$ | Intermediate dimension: number of output features in each full gate or up projection |
| $P$ | Number of tensor-parallel ranks (typically one rank per GPU) |
| $r$ | Index of a particular rank, from $0$ to $P-1$ |

**Without tensor parallelism ($P=1$)**

The input $X\in\mathbb R^{N\times H}$ contains one row per token. Each of the two learned weight matrices has shape $(I,H)$ in PyTorch's output-by-input convention.

$$
G=XW_g^\top,\qquad U=XW_u^\top
$$

Each projection maps $H$ input features to $I$ intermediate features per token. Thus both $G$ and $U$ have shape $(N,I)$, and their packed representation $[G\mid U]$ has shape $(N,2I)$.

**With tensor parallelism ($P>1$)**

Instead of computing all $I$ output features on one GPU, partition the output features of each projection equally among $P$ ranks. Assume $I$ is divisible by $P$. Each rank receives the full input $X$ but holds only $I/P$ rows of each weight matrix.

$$
\underbrace{G_r}_{N\times I/P}=\underbrace{X}_{N\times H}\underbrace{W_{g,r}^{\top}}_{H\times I/P},
\qquad
U_r=XW_{u,r}^{\top}.
$$

The same partition applies to the up projection. Rank $r$ therefore holds matching subsets of gate and up features, each of shape $(N,I/P)$.

Think of the intermediate feature dimension as a row of feature slots divided among GPUs. Each GPU owns one section of the gate slots and the corresponding section of the up slots. It does not own a subset of tokens: $N$ remains unchanged.

Define the local packed tensor:

$$
X_{\mathrm{packed},r}=[G_r\mid U_r]\in\mathbb R^{N\times 2I/P}.
$$

Splitting it in half recovers two tensors of shape $(N,I/P)$. No division of feature values takes place; $I/P$ describes the number of features stored on each rank.

The activation on rank $r$ is

$$
Z_r=\operatorname{SiLU}(G_r)\odot U_r,\qquad Z_r\in\mathbb R^{N\times I/P}.
$$

For a single token, let $g,u,z\in\mathbb R^{I/P}$ denote its gate, up and output feature vectors respectively. SiLU (Sigmoid Linear Unit) is applied independently to each scalar gate feature $g_j$:

$$
\sigma(g_j)=\frac{1}{1+e^{-g_j}},\qquad \operatorname{SiLU}(g_j)=g_j\sigma(g_j)=\frac{g_j}{1+e^{-g_j}}.
$$

The corresponding output feature is

$$
z_j=\operatorname{SiLU}(g_j)u_j=\frac{g_ju_j}{1+e^{-g_j}},\qquad j=1,\ldots,I/P.
$$

In vector notation, $z=\operatorname{SiLU}(g)\odot u$, where $\odot$ denotes elementwise multiplication. All operations preserve the feature dimension; no summation over features occurs. The vectors $g$ and $u$ are computed features, not learned parameters themselves.

## Conceptual intuition — Why a gated MLP?

**Q:** In a gated MLP, why are two different linear projections of the same token representation created before `SiluAndMul`, and how should we intuitively interpret those projections?

**A:** The incoming token representation is a vector in the model's hidden space. Each learned weight matrix projects that vector onto a new set of learned feature directions.

If the token representation is $h \in \mathbb{R}^{H}$, the two projections produce $g = hW_{\text{gate}}$ and $u = hW_{\text{up}}$ (using input-by-output weight orientation here). Both vectors can be interpreted as describing the token in terms of learned features, but the two weight matrices learn different feature representations.

The gate projection is passed through SiLU and then multiplied elementwise with the up projection: $\operatorname{SiLU}(g) \odot u$. Intuitively, the **up projection provides feature values**, while the **gate projection determines how strongly the corresponding features should pass through** for this particular token.

Therefore, the MLP is not simply scaling the token's original hidden representation. It first projects the token into learned feature representations and then uses one learned representation to selectively amplify, suppress, or modify the features in the other.

In `SiluAndMul`, these two vectors have already been packed into one tensor. The tensor is split in half, SiLU is applied to the first half, and the two halves are multiplied elementwise.

## Source code

```python
import torch
from torch import nn
import torch.nn.functional as F

class SiluAndMul(nn.Module):

    @torch.compile
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x, y = x.chunk(2, -1)
        return F.silu(x) * y
```

## Implementation and tensor trace

The input `x` represents the packed local gate and up tensor $X_{\mathrm{packed},r}$, not the original hidden representation.

| Expression | Operation | Output shape |
| --- | --- | --- |
| `x` | Packed gate and up features | $(N,2I/P)$ |
| `x.chunk(2, -1)` | Split along final dimension | Two $(N,I/P)$ tensors |
| `F.silu(x)` | Elementwise SiLU on gate features | $(N,I/P)$ |
| `F.silu(x) * y` | Multiply corresponding features | $(N,I/P)$ |

**Splitting the packed projections.** The assignment `x, y = x.chunk(2, -1)` rebinds `x` to the gate half and `y` to the up half. The split normally creates views rather than copying the underlying data.

**Applying the gate.** The expression `F.silu(x) * y` applies SiLU to each gate feature and multiplies it by the corresponding up feature. SiLU is not bounded between zero and one; its output can also be negative. No token mixing or distributed collective occurs.

**Compiler optimisation.** The decorator `@torch.compile` makes the forward computation eligible for compiler optimisation, including potential fusion of SiLU and multiplication. The source does not establish the exact generated kernel or guarantee fusion.
