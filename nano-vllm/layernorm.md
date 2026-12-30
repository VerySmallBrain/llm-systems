# layernorm.py: RMS normalisation

:::{admonition} Overview
:class: overview

- RMSNorm rescales each feature vector by its root mean square, then applies one learned weight per feature.
- Each token, or each attention head, is normalised on its own.
- The same module can add the residual first, and returns both the normalised and the unnormalised sum.
:::

Source file: [layers/layernorm.py](https://github.com/GeeeekExplorer/nano-vllm/blob/main/nanovllm/layers/layernorm.py).

## Mathematical operation

For an input vector $x\in\mathbb R^H$ and learned scaling vector $w\in\mathbb R^H$, where $H$ is the hidden dimension (number of features per token),

$$
\operatorname{RMSNorm}(x)=w\odot\frac{x}{\sqrt{\frac1H\sum_{j=1}^{H}x_j^2+\epsilon}}.
$$

The purpose is to regulate the magnitude of a feature vector while retaining its mean information. Unlike LayerNorm, RMSNorm does not subtract the mean.

Define the scalar normalisation factor

$$
a=\frac{1}{\sqrt{\frac1H\sum_{j=1}^{H}x_j^2+\epsilon}}.
$$

The output vector is $y=a(x\odot w)$, where $\odot$ denotes elementwise multiplication. For each feature $j$,

$$
y_j=ax_jw_j,\qquad j=1,\ldots,H.
$$

Every feature shares the same scalar factor $a$, but has its own learned scaling weight $w_j$. The epsilon $\epsilon$ prevents division by zero.

## Source code

```python
import torch
from torch import nn

class RMSNorm(nn.Module):

    def __init__(
        self,
        hidden_size: int,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(hidden_size))

    @torch.compile
    def rms_forward(
        self,
        x: torch.Tensor,
    ) -> torch.Tensor:
        orig_dtype = x.dtype
        x = x.float()
        var = x.pow(2).mean(dim=-1, keepdim=True)
        x.mul_(torch.rsqrt(var + self.eps))
        x = x.to(orig_dtype).mul_(self.weight)
        return x

    @torch.compile
    def add_rms_forward(
        self,
        x: torch.Tensor,
        residual: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        orig_dtype = x.dtype
        x = x.float().add_(residual.float())
        residual = x.to(orig_dtype)
        var = x.pow(2).mean(dim=-1, keepdim=True)
        x.mul_(torch.rsqrt(var + self.eps))
        x = x.to(orig_dtype).mul_(self.weight)
        return x, residual

    def forward(
        self,
        x: torch.Tensor,
        residual: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        if residual is None:
            return self.rms_forward(x)
        else:
            return self.add_rms_forward(x, residual)

```

## Implementation and tensor trace

### Initialisation — `RMSNorm.__init__`

`nn.Parameter(torch.ones(hidden_size))` creates the learned scaling vector, initially all ones. `self.eps` stores the numerical stabiliser.

### Standard normalisation — `rms_forward`

For an input of shape $(N,H)$, where $N$ is the number of token representations being processed and $H$ is the number of features per token:

| Expression | Operation | Shape |
| --- | --- | --- |
| `x.float()` | Convert to FP32 | $(N,H)$ |
| `x.pow(2).mean(dim=-1, keepdim=True)` | Mean square | $(N,1)$ |
| `torch.rsqrt(var + self.eps)` | Reciprocal RMS | $(N,1)$ |
| `x.mul_(...)` | Broadcast normalisation factor | $(N,H)$ |
| `x.to(orig_dtype).mul_(self.weight)` | Restore dtype and apply learned weights | $(N,H)$ |

`orig_dtype = x.dtype` records the original precision before `x.float()` converts to FP32. The variable `var` is a mean square, not a statistical variance. FP32 arithmetic improves numerical stability during squaring and reduction. `torch.rsqrt(var + self.eps)` computes the reciprocal RMS directly; `x.mul_(...)` broadcasts that factor across the final dimension. The underscore denotes an in-place operation. Finally, `x.to(orig_dtype).mul_(self.weight)` restores the input dtype and applies the learned feature weights.

The reduction always operates on the final dimension. For a tensor of shape $(N,h,d)$, $h$ is the number of attention heads per token and $d$ is the number of features per head. Each head vector is normalised independently, using a learned weight of length $d$ shared across heads.

| Tensor | Token-wise | Head-wise |
| --- | --- | --- |
| Input | $(N,H)$ | $(N,h,d)$ |
| Mean square / reciprocal RMS | $(N,1)$ | $(N,h,1)$ |
| Learned weights | $(H,)$ | $(d,)$ |
| Output | $(N,H)$ | $(N,h,d)$ |

**Toy interpretation:** Imagine a matrix with one row per token and one column per feature. RMSNorm calculates a separate scaling factor for each row and broadcasts it across that row. It does not combine different tokens. For head-shaped input, each token contains several such vectors, and each vector receives its own scaling factor.

### Residual addition — `add_rms_forward`

When a residual tensor $r$ is supplied, the function combines addition and normalisation:

$$
s=x+r,\qquad y=\operatorname{RMSNorm}(s).
$$

It returns the pair $(y,s)$: the normalised output and the unnormalised sum. Both have the same shape as the input.

**Toy interpretation:** Add two feature vectors componentwise. Keep the resulting vector as the residual, and produce a separately normalised version of that same sum.

`x.float().add_(residual.float())` forms the sum in FP32. `residual = x.to(orig_dtype)` preserves the sum in the original precision for reduced-precision inputs. The subsequent `pow`, `mean`, `rsqrt` and `mul_` operations normalise the FP32 sum, before the output is converted back and scaled by `self.weight`. `return x, residual` returns both representations. Both computational paths use `@torch.compile`, permitting compiler optimisation and potential fusion.

With FP32 inputs, `x.float()` and `x.to(orig_dtype)` return the same tensor rather than a copy. The in-place `mul_` would then overwrite the residual. Qwen3 is loaded in bfloat16, so this does not happen in normal use.

### Dispatch — `forward`

`if residual is None` selects `self.rms_forward(x)`; otherwise `self.add_rms_forward(x, residual)` is called. The return type accordingly changes from a single tensor to a pair.
