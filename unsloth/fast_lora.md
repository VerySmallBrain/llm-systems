# fast_lora.py: LoRA gradients by hand

:::{admonition} Overview
:class: overview

- LoRA leaves a large weight frozen and trains two thin matrices beside it.
- Unsloth writes out the gradients of the whole MLP, and of the three attention projections, as single operations.
- The hand-written MLP keeps half as many activations as PEFT's, never builds the gradient of the full weight, and writes over memory it no longer needs.
:::

Source file: [kernels/fast_lora.py](https://github.com/unslothai/unsloth/blob/808211931/unsloth/kernels/fast_lora.py).

The chapter follows the first decoder layer as it processes P, the five-token example from {doc}`loader.py <loader>`. The layer's MLP comes first, because it contains every step. Attention then repeats those steps with a different number of projections.

## Model parameters and notation

| Parameter | Symbol | Value |
| --- | --- | --- |
| Token rows in the batch | $N$ | $5$ |
| Hidden dimension | $H$ | $4096$ |
| MLP intermediate dimension | $I$ | $11008$ |
| LoRA rank | $r$ | $16$ |
| LoRA scale | $s$ | $1$ |

In the nano-vLLM chapters, $r$ was the rank of a GPU. Here there is one GPU, and $r$ is the rank of the LoRA update. Weights are written input by output, as in Unsloth's comments, so a projection reads $XW$.

**What does $dY$ mean?** Let $C$ denote the loss. For any tensor $Y$, $dY$ stands for $\partial C/\partial Y$. Each entry of $dY$ says how much the loss changes when the matching entry of $Y$ changes. Consequently, **a gradient always has the same shape as the tensor it belongs to**. That gives a quick check on every equation below.

## Add a small trainable path

:::{admonition} Question
:class: question

Given that each projection weight is frozen and stored in 4 bits, how can the layer still learn, and how can that be done without a second matrix of the same size?
:::

### 1.1 Add the low-rank update

Consider the gate projection of the MLP. Its frozen weight $G$ maps each token's 4096 hidden features to 11008 intermediate features. LoRA adds a second path from the same input to the same output, through two thin matrices $A$ and $B$.

$$
\underbrace{X}_{5\times4096}\ \underbrace{G}_{4096\times11008}
\;+\;s\,\underbrace{X}_{5\times4096}\ \underbrace{A}_{4096\times16}\ \underbrace{B}_{16\times11008}
$$

Both terms have shape $(5,11008)$, so they can be added. In general, for a frozen weight $W\in\mathbb R^{d_{\mathrm{in}}\times d_{\mathrm{out}}}$,

$$
Y=XW+s\,(XA)B,
$$

$$
A\in\mathbb R^{d_{\mathrm{in}}\times r},\qquad B\in\mathbb R^{r\times d_{\mathrm{out}}}.
$$

The layer behaves as though its weight had been replaced by an **effective weight**

$$
\widehat W=W+s\,AB.
$$

The frozen gate weight holds $4096\times11008=45088768$ values. Its two adapter matrices hold $4096\times16+16\times11008=241664$, about 187 times fewer. Only those 241664 values are trained.

**What does the rank limit?** The product $AB$ has the full shape of $W$, so the update can change every entry of the effective weight. It can't change them independently. Each token's 4096 features are first contracted to 16 numbers, and the whole update to the output is built from those 16.

### 1.2 Contract through the rank dimension first

Matrix multiplication is associative. $(XA)B$ and $X(AB)$ give the same result, but they pass through different intermediate matrices.

$$
\begin{aligned}
(XA)B:&\quad \underbrace{XA}_{5\times16}\longrightarrow\underbrace{(XA)B}_{5\times11008}\\
X(AB):&\quad \underbrace{AB}_{4096\times11008}\longrightarrow\underbrace{X(AB)}_{5\times11008}
\end{aligned}
$$

The first order creates 80 intermediate values. The second creates 45088768, a complete 16-bit matrix the size of the frozen weight, and uses it to multiply five rows.

**The useful order contracts to the rank dimension as early as possible.** The same choice returns in the backward pass, where it is easier to get wrong.

## Send the gradient back through the MLP

:::{admonition} Question
:class: question

Given only $dY$, the gradient of the loss with respect to the MLP's output, how are the gradients of six adapter matrices and of the MLP's input obtained, when the three large weights are frozen?
:::

Llama's MLP projects its input twice, multiplies the two results feature by feature, and projects back to the hidden dimension. {doc}`activation.py <../nano-vllm/activation>` explains why there are two projections. With $G$, $U$ and $W$ denoting the gate, up and down weights, the forward pass is

$$
\begin{aligned}
e&=X\widehat G&&\in\mathbb R^{5\times11008}\\
g&=X\widehat U&&\in\mathbb R^{5\times11008}\\
f&=e\,\sigma(e)&&\in\mathbb R^{5\times11008}\\
h&=f\odot g&&\in\mathbb R^{5\times11008}\\
Y&=h\widehat W&&\in\mathbb R^{5\times4096}
\end{aligned}
$$

These letters are the ones used in Unsloth's comments. The backward pass visits the five lines in reverse order.

### 2.1 Through the down projection

Begin with the last line, $Y=h\widehat W$. Let $i$ denote the token, $k\in\{0,\ldots,11007\}$ the intermediate feature and $j\in\{0,\ldots,4095\}$ the output feature. One entry of the output is

$$
Y_{ij}=\sum_{k=0}^{11007}h_{ik}\widehat W_{kj}.
$$

**The gradient of the input.** The entry $h_{ik}$ belongs to token $i$ and contributes to all 4096 output features of that token. Its effect on the loss is the sum over those outputs.

$$
dh_{ik}=\sum_{j=0}^{4095}dY_{ij}\,\widehat W_{kj}.
$$

**The gradient of the weight.** The entry $\widehat W_{kj}$ is used once for each token and always contributes to output feature $j$. Its effect is the sum over tokens.

$$
d\widehat W_{kj}=\sum_{i=0}^{4}h_{ik}\,dY_{ij}.
$$

**Matrix formulation across all entries.** Both sums are matrix products.

$$
\boxed{dh=dY\,\widehat W^\top}\qquad\boxed{d\widehat W=h^\top dY}
$$

The weight $W$ itself is frozen and needs no gradient. The adapters $A$ and $B$ do, and they are part of $\widehat W=W+s\,AB$. Treat $AB$ as another matrix product and apply the same two rules to it, with $d\widehat W$ as the gradient of its output.

Element by element, in the form of the {doc}`FlashAttention notes <papers>`. Let $q\in\{0,\ldots,15\}$ denote the rank index. One entry of the effective weight is

$$
\widehat W_{kj}=W_{kj}+s\sum_{q=0}^{15}A_{kq}B_{qj}.
$$

Fix one entry $A_{kq}$ and ask which entries of $\widehat W$ it reaches. Row $k$ only, but every column $j$ of that row. So the chain rule sums over $j$.

$$
\frac{\partial C}{\partial A_{kq}}
=\sum_j\frac{\partial C}{\partial\widehat W_{kj}}\frac{\partial\widehat W_{kj}}{\partial A_{kq}}
=s\sum_j(d\widehat W)_{kj}B_{qj}
=s\sum_j(d\widehat W)_{kj}(B^\top)_{jq}
=s\,(d\widehat W\,B^\top)_{kq}
$$

Fix one entry $B_{qj}$ instead. It reaches column $j$ only, in every row $k$, so the sum runs over $k$.

$$
\frac{\partial C}{\partial B_{qj}}
=\sum_k\frac{\partial C}{\partial\widehat W_{kj}}\frac{\partial\widehat W_{kj}}{\partial B_{qj}}
=s\sum_k(d\widehat W)_{kj}A_{kq}
=s\sum_k(A^\top)_{qk}(d\widehat W)_{kj}
=s\,(A^\top d\widehat W)_{qj}
$$

From the element-wise equalities,

$$
\boxed{dA=s\,d\widehat W\,B^\top}\qquad\boxed{dB=s\,A^\top d\widehat W}
$$

Substituting $d\widehat W=h^\top dY$ from above gives the two products below. The order in which they are evaluated is the subject of Section 1.2 again: $dY\,B^\top$ first, so that the large $h^\top dY$ is never formed.

$$
\begin{aligned}
\underbrace{dA}_{11008\times16}&=s\,\underbrace{h^\top}_{11008\times5}\ \underbrace{dY}_{5\times4096}\ \underbrace{B^\top}_{4096\times16}\\
\underbrace{dB}_{16\times4096}&=s\,\underbrace{A^\top}_{16\times11008}\ \underbrace{h^\top}_{11008\times5}\ \underbrace{dY}_{5\times4096}
\end{aligned}
$$

**This is the only rule the file needs.** Every projection has an input, an output gradient and two adapters, and takes the same steps.

**Check the rule on numbers small enough to follow.** Take one token with two input features, one output feature and rank 1.

$$
\begin{aligned}
h&=(1,\ 2),&\quad W&=\begin{bmatrix}0.5\\-1\end{bmatrix},\\
A&=\begin{bmatrix}1\\1\end{bmatrix},&\quad B&=(2),\quad s=1.
\end{aligned}
$$

The frozen path gives $1\times0.5+2\times(-1)=-1.5$. The adapter path gives $(1+2)\times2=6$. The output is therefore $4.5$. Suppose the target is 4 and the loss is $C=\tfrac12(Y-4)^2=0.125$. Differentiating gives $dY=Y-4=0.5$.

| Gradient | Calculation | Value |
| --- | --- | --- |
| $dA=h^\top dY\,B^\top$ | $(1,2)\times0.5\times2$ | $(1,\ 2)$ |
| $dB=A^\top h^\top dY$ | $(1+2)\times0.5$ | $1.5$ |
| $dh=dY\,\widehat W^\top$ | $0.5\times(0.5+2,\ -1+2)$ | $(1.25,\ 0.5)$ |

Now raise the first entry of $A$ from 1 to 1.01 and run the forward pass again. The output becomes $4.52$ and the loss $0.1352$. The loss has risen by $0.0102$, and the gradient predicted $0.01\times1=0.01$. The remaining $0.0002$ comes from the curve of the square and shrinks as the step gets smaller.

### 2.2 Through the gate

The next line in reverse order is $h=f\odot g$, where $f=e\,\sigma(e)$. The product is elementwise. Feature $k$ of token $i$ depends only on $e_{ik}$ and $g_{ik}$, so there is nothing to sum.

$$
dg=dh\odot f,\qquad de=dh\odot f'(e)\odot g,
$$

$$
f'(e)=\sigma(e)(1-f)+f.
$$

{doc}`swiglu.py <swiglu>` derives $f'(e)$ and computes both products in one kernel. All three tensors keep the shape $(5,11008)$.

### 2.3 To the up and gate adapters

The up projection computes $g=X\widehat U$, and $dg$ is the gradient of its output. The gate projection computes $e=X\widehat G$, and $de$ is the gradient of its output. Both take $X$ as their input. Substituting $X$ for $h$ in the rule from Section 2.1 gives

$$
\begin{aligned}
dA_U&=s\,X^\top dg\,B_U^\top,\\
dB_U&=s\,A_U^\top X^\top dg,\\
dA_G&=s\,X^\top de\,B_G^\top,\\
dB_G&=s\,A_G^\top X^\top de.
\end{aligned}
$$

### 2.4 Sum both paths into the input

The input $X$ is used twice, once by each projection. A change to one entry of $X$ reaches the loss along both paths, so its gradient is the sum of the two contributions.

$$
dX=\underbrace{dg}_{5\times11008}\ \underbrace{\widehat U^\top}_{11008\times4096}+\underbrace{de}_{5\times11008}\ \underbrace{\widehat G^\top}_{11008\times4096}.
$$

**$X$ isn't trained. Why compute its gradient?** $X$ is an activation, not a parameter, and the optimiser never updates it. The layers that produced it are trained. $dX$ becomes the output gradient of the normalisation before the MLP, and the calculation continues from there down to the first decoder layer.

### Dimensional progression — the MLP in both directions

| Forward | Shape | Backward | Shape |
| --- | --- | --- | --- |
| $X$ | $(5,4096)$ | $dY$ | $(5,4096)$ |
| $e$, $g$ | $(5,11008)$ | $dh$ | $(5,11008)$ |
| $f$, $h$ | $(5,11008)$ | $dg$, $de$ | $(5,11008)$ |
| $Y$ | $(5,4096)$ | $dX$ | $(5,4096)$ |

## Repeat for attention

:::{admonition} Question
:class: question

Given that attention has four projections and that three of them share one input, which steps of the MLP's backward pass change and which stay the same?
:::

### 3.1 Three projections of one input

The query, key and value projections all read the same normalised hidden states $X$. Attention's backward pass supplies one output gradient for each. The adapter gradients follow the rule from Section 2.1, and the input receives three contributions where the MLP had two.

$$
dX=dQ\,\widehat W_Q^\top+dK\,\widehat W_K^\top+dV\,\widehat W_V^\top.
$$

There is no activation between the input and the three outputs, so Section 2.2 has no counterpart here.

### 3.2 One projection on its own

The output projection reads the result of attention, which isn't available until the first three projections have been used. It can't be combined with them, and it needs only Section 2.1.

:::{admonition} tinygrad beside Unsloth: LoRA and QLoRA, built by the rules
:class: tg-side

This chapter derives fourteen adapter gradients by hand, six for the MLP, six for the queries, keys and values and two for attention's output, as well as the gradient of each $X$, and orders each product so that the rank, 16, is contracted first. tinygrad has no rule for a matrix product. It sees a multiplication and a sum, and {doc}`their two rules <../gpu-compilers/qwen3_training>` give every one of these gradients. Everything in this box ran on tinygrad v0.15.0 alone, with no PyTorch and no Triton loaded.

**Forward.** One LoRA projection, in PEFT's layout, $W$ of shape (out, in), $A$ of shape $(r,\text{in})$ and $B$ of shape $(\text{out},r)$:

```python
# tinygrad — one LoRA projection, as matmul_lora() computes it
def lora(x, W, A, B, s): return x @ W.T + (x @ A.T) @ (s * B.T)
# the MLP
y = lora(lora(X, Wg, Ag, Bg, s).silu() * lora(X, Wu, Au, Bu, s), Wd, Ad, Bd, s)
```

**In and out.** The check passed $X$ of shape $(1,5,64)$ in 32 bits, 5 tokens of 64 hidden features; $W_g$ and $W_u$ of $(128,64)$ and $W_d$ of $(64,128)$, expanded from 4 bits; $A$ of $(4,\text{in})$ and $B$ of $(\text{out},4)$ for rank 4; and $s=2$. In one projection, $XA^T$ narrows $(1,5,64)$ to $Z$, $(1,5,4)$, and $Z(sB^T)$ widens it to $(1,5,\text{out})$, which is added to $XW^T$. The gate and the up projection give $(1,5,128)$ each, and the down projection brings their product back to $Y$, $(1,5,64)$. The backward pass receives $\bar Y$, $(1,5,64)$, and returns $\bar X$, $(1,5,64)$, and six adapter gradients, each of the shape of its $A$ or $B$. This chapter's own example has $X$ at $(1,5,4096)$, rank 16 and an MLP of 11,008.

**Backward.** `x @ W.T` is a `RESHAPE` and an `EXPAND` of each input, a `MUL` and a sum over the shared features. Its two rules are {doc}`the ones that gradient.py follows <../gpu-compilers/gradient>`: the multiplication hands each input the other one, and the copy made by `EXPAND` becomes a sum. For $Y=XM^T$ that gives $\bar X=\bar YM$ and $\bar M=\bar Y^TX$. Applied to the three products of one projection, with $Z=XA^T$:

$$
\bar Z=s\,\bar YB,\qquad \bar A=\bar Z^TX=s\,(\bar YB)^TX,\qquad \bar B=s\,\bar Y^TZ,\qquad \bar X=\bar YW+\bar ZA,
$$

the formulas of Sections 2.1 and 2.3, in PEFT's layout instead of the transposed one that `fast_lora.py` works in. The chain through the gate is {doc}`the SwiGLU box <swiglu>`, and the two paths into $X$ are added by {doc}`the rule for a value used twice <../gpu-compilers/gradient>`, Section 2.4.

**Which product first?** The rules say nothing about order. For one projection of a $48\times64$ weight at rank 4 and 5 tokens, tinygrad's first kernel for $\bar A$ built $\bar YB$, a $(5,4)$ array, and its second multiplied that by $X$. That is the order in which the graph holds them: $B$ multiplies $Z$ in the forward pass, so $B$ meets $\bar Y$ first in the backward pass. Written as `x @ (A.T @ (2.0 * B.T))` instead, the same forward gave a first kernel that built $\bar Y^TX$, a $48\times64$ array. So the rank-first order of Section 1.2 comes from how the forward pass is written, not from a cost estimate.

**QLoRA: the frozen 4-bit weight.** Build the weight inside the graph, as the expansion of {doc}`utils.py <utils>` does:

```python
# tinygrad — a 4-bit weight: look up each index's level, multiply by its block's scale
W = (NF4[k.cast(dtypes.int32)].reshape(-1, 64) * m.reshape(-1, 1)).reshape(out_f, in_f)
```

- **The indices $k$ get no gradient.** They are integers, and the walk skips integers. Asking for one anyway stops with tinygrad's error `only float Tensors have gradient`.
- **The scales $m$ could get one.** They are floats, and asked for, tinygrad returns a gradient of shape (48,) for a $48\times64$ weight. They stay frozen only because nobody asks, as PEFT doesn't ask for them.
- **The gradient still flows through $W$.** $\bar X=\bar YW+\ldots$ needs the expanded $W$, whatever its storage. Unsloth calls `fast_dequantize()` a second time in the backward pass for this term, and frees the result. tinygrad expanded $W$ once, in a kernel that writes all $48\times64$ values, and used that array for both $Y$ and $\bar X$. So tinygrad kept the expanded weight for the whole step, which is the memory that QLoRA exists to save.

**Kernels.** The MLP's forward and backward pass together, with weights already expanded, were 20 kernels. One projection with its 4-bit weight expanded inside the graph was 8. Unsloth uses library calls for every product and one Triton kernel for SwiGLU.

**Checked** against PyTorch's autograd in 64 bits: hidden size 64, MLP size 128, rank 4, $s=2$, 5 tokens, and the expanded weights given to both sides. Each entry is the largest difference divided by the largest value of the reference, the worst over the listed gradients.

| | tinygrad | Unsloth's functions |
|---|---|---|
| `LoRA_MLP`: $y$ | $3.4\times10^{-7}$ | $2.8\times10^{-7}$ |
| `LoRA_MLP`: $\bar X$ and the six adapter gradients | $2.7\times10^{-7}$ | $2.4\times10^{-7}$ |
| `LoRA_QKV`: $\bar X$ and the six adapter gradients | $2.0\times10^{-7}$ | $1.9\times10^{-7}$ |
| `LoRA_W`: $\bar X$, $\bar A$ and $\bar B$ | $2.3\times10^{-7}$ | $2.3\times10^{-7}$ |

Unsloth's functions ran with `quant_state` set to `None`, so `fast_dequantize()` returned the weight unchanged: both sides multiplied by the same expanded numbers.

**And bitsandbytes' own 4-bit weights?** Those were checked separately. bitsandbytes' CUDA kernels, compiled for a CPU as {doc}`utils.py <utils>` describes, stored a $(128,384)$ weight in 4 bits with double quantisation. tinygrad was given the stored bytes and the two tables, undid the 8-bit step on the scales, $\hat m=M\,C_q+\mu$, and then ran the line above. Cast to `bfloat16`, its weight was the same as `fast_dequantize()`'s in all 49,152 values. The programs of the other checks are in [side_by_side](https://github.com/VerySmallBrain/llm-systems/tree/main/gpu-compilers/source/side_by_side).
:::

## Source code and implementation

```python
import torch
from .utils import fast_dequantize, QUANT_STATE
from .swiglu import swiglu_fg_kernel, swiglu_DWf_DW_dfg_kernel


def get_lora_parameters(proj):
    # For DPO or disabled adapters
    base_layer = (proj.base_layer if hasattr(proj, "base_layer") else proj)
    W = base_layer.weight

    if proj.disable_adapters or proj.merged:
        return W, QUANT_STATE(W), None, None, None
    pass

    active_adapter = proj.active_adapters[0] if \
        hasattr(proj, "active_adapters") else proj.active_adapter
    A = proj.lora_A [active_adapter].weight
    B = proj.lora_B [active_adapter].weight
    s = proj.scaling[active_adapter]
    return W, QUANT_STATE(W), A, B, s
pass


def matmul_lora(X, W, W_quant, A, B, s, out = None):
    dtype = X.dtype
    W = fast_dequantize(W.t(), W_quant)

    if X.dim() == 3:
        batch, seq_len, d = X.shape
        X = X.view(-1, X.shape[-1])
        reshape = True
    else:
        reshape = False
    pass

    out = torch.matmul(X, W, out = out)
    if W_quant is not None: del W

    if A is not None:
        # LoRA is enabled
        A, B = A.t(), B.t()
        out += (X @ A.to(dtype)) @ (s * B.to(dtype))
    pass
    
    return out.view(batch, seq_len, -1) if reshape else out
pass


class LoRA_MLP(torch.autograd.Function):
    """
    ### LoRA weights
    G = G + Ag @ Bg
    U = U + Au @ Bu
    W = W + Aw @ Bw

    ### SwiGLU(X)
    e = X @ G
    f = e * sigmoid(e)
    g = X @ U
    h = f * g
    i = h @ W

    ### Backpropagation chain rule
    df = sigmoid(e) * (1 - f) + f
    dC/dW = h.T @ dY
    dC/dU = X.T @ (D @ W.T * f)
    dC/dG = X.T @ (D @ W.T * df * g)
    dC/dX =       (D @ W.T * f)      @ U.T
          +       (D @ W.T * df * g) @ G.T

    ### Down projection LoRA weights
    dC/dAw = dC/dW @ B.T
    dC/dBw = A.T @ dC/dW
    dC/dAw =       h.T @ dY @ B.T
    dC/dBw = A.T @ h.T @ dY

    ### Up projection LoRA weights
    dC/dAu =       X.T @ (D @ W.T * f) @ B.T
    dC/dBu = A.T @ X.T @ (D @ W.T * f)

    ### Gate projection LoRA weights
    dC/dAg =       X.T @ (D @ W.T * df * g) @ B.T
    dC/dBg = A.T @ X.T @ (D @ W.T * df * g)
    """
    @staticmethod
    @torch.cuda.amp.custom_fwd
    def forward(ctx, X : torch.Tensor,
                gateW, gateW_quant, gateA, gateB, gateS,
                  upW,   upW_quant, upA,   upB,   upS,
                downW, downW_quant, downA, downB, downS):
        dtype = X.dtype

        e = matmul_lora(X, gateW, gateW_quant, gateA, gateB, gateS)
        g = matmul_lora(X,   upW,   upW_quant,   upA,   upB,   upS)
        h = swiglu_fg_kernel(e, g)
        i = matmul_lora(h, downW, downW_quant, downA, downB, downS)

        ctx.custom_saved_tensors = (
            gateW, gateW_quant, gateS,
            upW, upW_quant, upS,
            downW, downW_quant, downS,
        )
        ctx.save_for_backward(gateA, gateB, upA, upB, downA, downB,
                              X, e, g)
        return i
    pass

    @staticmethod
    @torch.cuda.amp.custom_bwd
    def backward(ctx, dY : torch.Tensor):
        gateW, gateW_quant, gateS, upW, upW_quant, upS, downW, downW_quant, downS, = \
            ctx.custom_saved_tensors
        gateA, gateB, upA, upB, downA, downB, \
            X, e, g = ctx.saved_tensors

        gateA, gateB, upA, upB, downA, downB = \
            gateA.t(), gateB.t(), upA.t(), upB.t(), downA.t(), downB.t()

        batch, seq_len, hd = X.shape
        dY = dY.view(-1, dY.shape[-1])
        X  = X .view(-1, X .shape[-1])
        e  = e .view(-1, e .shape[-1])
        g  = g .view(-1, g .shape[-1])
        dtype = X.dtype

        # DW_f   = (D @ W.T * f)
        # DW_dfg = (D @ W.T * df * g)
        DW = matmul_lora(dY, downW.t(), downW_quant, downB, downA, downS)
        DW, e, g = swiglu_DWf_DW_dfg_kernel(DW, e, g)
        h, DW_f, DW_dfg = DW, e, g # Inplace replacements
        # se = torch.nn.functional.sigmoid(e)
        # f = e * se
        # h = f * g
        # df = se * (1 - f) + f
        # DW_f   = DW * f
        # DW_dfg = DW * df * g

        # Down projection LoRA weights
        d_downA = h.t() @ (dY @ downB.t())
        d_downB = (downA.t() @ h.t()) @ dY
        d_downA *= downS
        d_downB *= downS

        # Up projection LoRA weights
        d_upA   = X.t() @ (DW_f @ upB.t())
        d_upB   = (upA.t() @ X.t()) @ DW_f
        d_upA  *= upS
        d_upB  *= upS

        # Gate projection LoRA weights
        d_gateA = X.t() @ (DW_dfg @ gateB.t())
        d_gateB = (gateA.t() @ X.t() @ DW_dfg)
        d_gateA *= gateS
        d_gateB *= gateS

        # dC/dX = (D @ W.T * f)      @ (U.T + B.T @ A.T)
        #       + (D @ W.T * df * g) @ (G.T + B.T @ A.T)
        # (D @ W.T * f) @ U.T
        upW = fast_dequantize(upW.t(), upW_quant)
        # (D @ W.T * f) @ (U.T + B.T @ A.T)
        dX = torch.matmul(DW_f, upW.t(), out = X)
        del upW
        dX += DW_f @ upB.to(dtype).t() @ (upS * upA.to(dtype).t())

        # (D @ W.T * f) @ (U.T + B.T @ A.T) + (D @ W.T * df * g) @ G.T
        gateW = fast_dequantize(gateW.t(), gateW_quant)
        # (D @ W.T * f) @ (U.T + B.T @ A.T) + (D @ W.T * df * g) @ (G.T + B.T @ A.T)
        dX += DW_dfg @ gateW.t()
        del gateW
        dX += DW_dfg @ gateB.to(dtype).t() @ (gateS * gateA.to(dtype).t())

        # gateW, gateW_quant, gateA, gateB, gateS,
        #  upW,    upW_quant,   upA,   upB,   upS,
        # downW, downW_quant, downA, downB, downS,
        return dX.view(batch, seq_len, hd), \
            None, None, d_gateA.t(), d_gateB.t(), None, \
            None, None,   d_upA.t(),   d_upB.t(), None, \
            None, None, d_downA.t(), d_downB.t(), None,
    pass
pass


def apply_lora_mlp(self, X):
    gateW, gateW_quant, gateA, gateB, gateS = get_lora_parameters(self.gate_proj)
    upW,     upW_quant,   upA,   upB,   upS = get_lora_parameters(self.  up_proj)
    downW, downW_quant, downA, downB, downS = get_lora_parameters(self.down_proj)
    out = LoRA_MLP.apply(X,
                         gateW, gateW_quant, gateA, gateB, gateS,
                         upW,     upW_quant, upA,   upB,   upS,
                         downW, downW_quant, downA, downB, downS)
    return out
pass


class LoRA_QKV(torch.autograd.Function):
    """
    ### LoRA weights
    Wq = Wq + Aq @ Bq
    Wk = Wk + Ak @ Bk
    Wv = Wv + Av @ Bv
    Q = X @ Wq = X @ Wq + X @ Aq @ Bq
    K = X @ Wk = X @ Wk + X @ Ak @ Bk
    V = X @ Wv = X @ Wv + X @ Av @ Bv

    ### Backpropagation chain rule
    dC/dWq = X.T @ D(Wq)
    dC/dWk = X.T @ D(Wk)
    dC/dWv = X.T @ D(Wv)
    dC/dX =   D(Wq) @ Wq.T
            + D(Wk) @ Wk.T
            + D(Wv) @ Wv.T

    ### Q projection LoRA weights
    dC/dAq =       X.T @ D(Wq) @ B.T
    dC/dBq = A.T @ X.T @ D(Wq)

    ### K projection LoRA weights
    dC/dAk =       X.T @ D(Wk) @ B.T
    dC/dBk = A.T @ X.T @ D(Wk)

    ### V projection LoRA weights
    dC/dAv =       X.T @ D(Wv) @ B.T
    dC/dBv = A.T @ X.T @ D(Wv)
    """
    @staticmethod
    @torch.cuda.amp.custom_fwd
    def forward(ctx, X : torch.Tensor,
                QW, QW_quant, QA, QB, QS,
                KW, KW_quant, KA, KB, KS,
                VW, VW_quant, VA, VB, VS,):
        dtype = X.dtype

        Q = matmul_lora(X, QW, QW_quant, QA, QB, QS)
        K = matmul_lora(X, KW, KW_quant, KA, KB, KS)
        V = matmul_lora(X, VW, VW_quant, VA, VB, VS)

        ctx.custom_saved_tensors = (
            QW, QW_quant, QS,
            KW, KW_quant, KS,
            VW, VW_quant, VS,
        )
        ctx.save_for_backward(X, QA, QB, KA, KB, VA, VB,)
        return Q, K, V
    pass

    @staticmethod
    @torch.cuda.amp.custom_bwd
    def backward(ctx, dQ, dK, dV):
        QW, QW_quant, QS, KW, KW_quant, KS, VW, VW_quant, VS = \
            ctx.custom_saved_tensors
        X, QA, QB, KA, KB, VA, VB, = ctx.saved_tensors

        QA, QB, KA, KB, VA, VB = \
            QA.t(), QB.t(), KA.t(), KB.t(), VA.t(), VB.t()

        batch, seq_len, hd = X.shape
        dQ = dQ.view(-1, dQ.shape[-1])
        dK = dK.reshape(-1, dK.shape[-1]) # view doesn't work on K.T
        dV = dV.view(-1, dV.shape[-1])
        X  = X .view(-1, X .shape[-1])
        dtype = X.dtype

        ### Weight projection LoRA weights
        # dC/dAq =       X.T @ D(Wq) @ B.T
        # dC/dBq = A.T @ X.T @ D(Wq)

        # Q Projection
        d_QA = X.t() @ (dQ @ QB.t())
        d_QB = (QA.t() @ X.t()) @ dQ
        d_QA *= QS
        d_QB *= QS

        # K Projection
        d_KA = X.t() @ (dK @ KB.t())
        d_KB = (KA.t() @ X.t()) @ dK
        d_KA *= KS
        d_KB *= KS

        # V Projection
        d_VA = X.t() @ (dV @ VB.t())
        d_VB = (VA.t() @ X.t()) @ dV
        d_VA *= VS
        d_VB *= VS

        # d/dX
        # dC/dX = D(Wq) @ Wq.T
        QW = fast_dequantize(QW.t(), QW_quant)
        # D(Wq) @ (Wq.T + B.T @ A.T)
        dX = torch.matmul(dQ, QW.t(), out = X)
        del QW
        dX += (dQ @ QB.to(dtype).t() @ (QS * QA.to(dtype).t()))

        # D(Wq) @ Wq.T + D(Wk) @ Wk.T
        KW = fast_dequantize(KW.t(), KW_quant)
        # D(Wq) @ Wq.T + D(Wk) @ (Wk.T + B.T @ A.T)
        dX += dK @ KW.t()
        del KW
        dX += dK @ KB.to(dtype).t() @ (KS * KA.to(dtype).t())

        # D(Wq) @ Wq.T + D(Wk) @ Wk.T + D(Wv) @ Wv.T
        VW = fast_dequantize(VW.t(), VW_quant)
        # D(Wq) @ Wq.T + D(Wk) @ Wk.T + D(Wv) @ (Wv.T + B.T @ A.T)
        dX += dV @ VW.t()
        del VW
        dX += dV @ VB.to(dtype).t() @ (VS * VA.to(dtype).t())

        # QW, QW_quant, QA, QB, QS,
        # KW, KW_quant, KA, KB, KS,
        # VW, VW_quant, VA, VB, VS,
        return dX.view(batch, seq_len, hd), \
            None, None, d_QA.t(), d_QB.t(), None, \
            None, None, d_KA.t(), d_KB.t(), None, \
            None, None, d_VA.t(), d_VB.t(), None
    pass
pass


def apply_lora_qkv(self, X):
    QW, QW_quant, QA, QB, QS = get_lora_parameters(self.q_proj)
    KW, KW_quant, KA, KB, KS = get_lora_parameters(self.k_proj)
    VW, VW_quant, VA, VB, VS = get_lora_parameters(self.v_proj)
    Q, K, V = LoRA_QKV.apply(X,
        QW, QW_quant, QA, QB, QS,
        KW, KW_quant, KA, KB, KS,
        VW, VW_quant, VA, VB, VS,
    )
    return Q, K, V
pass


class LoRA_W(torch.autograd.Function):
    """
    ### LoRA weights
    Wq = Wq + Aq @ Bq
    Wk = Wk + Ak @ Bk
    Wv = Wv + Av @ Bv
    Q = X @ Wq = X @ Wq + X @ Aq @ Bq
    K = X @ Wk = X @ Wk + X @ Ak @ Bk
    V = X @ Wv = X @ Wv + X @ Av @ Bv

    ### Backpropagation chain rule
    dC/dWq = X.T @ D(Wq)
    dC/dWk = X.T @ D(Wk)
    dC/dWv = X.T @ D(Wv)
    dC/dX =   D(Wq) @ Wq.T
            + D(Wk) @ Wk.T
            + D(Wv) @ Wv.T

    ### Q projection LoRA weights
    dC/dAq =       X.T @ D(Wq) @ B.T
    dC/dBq = A.T @ X.T @ D(Wq)

    ### K projection LoRA weights
    dC/dAk =       X.T @ D(Wk) @ B.T
    dC/dBk = A.T @ X.T @ D(Wk)

    ### V projection LoRA weights
    dC/dAv =       X.T @ D(Wv) @ B.T
    dC/dBv = A.T @ X.T @ D(Wv)
    """
    @staticmethod
    @torch.cuda.amp.custom_fwd
    def forward(ctx, X : torch.Tensor,
                W, W_quant, A, B, S):
        dtype = X.dtype
        XW = matmul_lora(X, W, W_quant, A, B, S)
        ctx.custom_saved_tensors = (W, W_quant, S,)
        ctx.save_for_backward(A, B, X)
        return XW
    pass

    @staticmethod
    @torch.cuda.amp.custom_bwd
    def backward(ctx, dY : torch.Tensor):
        W, W_quant, S = ctx.custom_saved_tensors
        A, B, X = ctx.saved_tensors

        A, B = A.t(), B.t()

        batch, seq_len, hd = X.shape
        dY = dY.reshape(-1, dY.shape[-1]) # .view doesn't work on non contiguous
        X  = X .reshape(-1, X .shape[-1]) # .view doesn't work on non contiguous
        dtype = X.dtype

        ### Weight projection LoRA weights
        # dC/dAq =       X.T @ D(Wq) @ B.T
        # dC/dBq = A.T @ X.T @ D(Wq)

        # Weight projection
        d_A = X.t() @ (dY @ B.t())
        d_B = (A.t() @ X.t()) @ dY
        d_A *= S
        d_B *= S

        # dC/dX = D(Wq) @ Wq.T
        W = fast_dequantize(W.t(), W_quant)
        dX = dY @ W.t()
        del W
        dX += dY @ B.to(dtype).t() @ (S * A.to(dtype).t())

        # W, W_quant, A, B, S
        return dX.view(batch, seq_len, hd), \
            None, None, d_A.t(), d_B.t(), None
    pass
pass


def apply_lora_o(self, X):
    OW, OW_quant, OA, OB, OS = get_lora_parameters(self.o_proj)
    O = LoRA_W.apply(X, OW, OW_quant, OA, OB, OS)
    return O
pass
```

### Add a small trainable path

:::{admonition} Question
:class: question

Given that each projection weight is frozen and stored in 4 bits, how can the layer still learn, and how can that be done without a second matrix of the same size?
:::

#### Read the weight, the adapters and the scale

Follow the gate projection of the first decoder layer. Before PEFT wrapped the model, `layer.mlp.gate_proj` was the 4-bit linear layer. It is now PEFT's LoRA layer, and the original has moved inside it as `base_layer`.

```python
# fast_lora.py — get_lora_parameters()
# proj is layer.mlp.gate_proj,
# PEFT's LoRA layer.
def get_lora_parameters(proj):
    # The attribute exists,
    # so this is the original 4-bit layer.
    base_layer = (proj.base_layer if hasattr(proj, "base_layer") else proj)
    # (22544384, 1) in uint8.
    # Each byte holds two weights.
    W = base_layer.weight

    # Both are False during training.
    # Continue below.
    if proj.disable_adapters or proj.merged:
        return W, QUANT_STATE(W), None, None, None
    pass

    # PEFT can hold several adapters.
    # This one is "default".
    active_adapter = proj.active_adapters[0] if \
        hasattr(proj, "active_adapters") else proj.active_adapter
    # (16, 4096) in float32.
    # This is A transposed.
    A = proj.lora_A [active_adapter].weight
    # (11008, 16) in float32.
    # This is B transposed.
    B = proj.lora_B [active_adapter].weight
    # lora_alpha / r = 16 / 16 = 1.0
    s = proj.scaling[active_adapter]
    return W, QUANT_STATE(W), A, B, s
```

**The adapters are stored the other way round.** PEFT stores each one as the weight of an ordinary `nn.Linear`, and PyTorch stores such a weight output by input. The first adapter maps 4096 features to 16, so its weight has shape $(16,4096)$. The variable `A` therefore holds $A^\top$ in the notation of Section 1.1, and `B` holds $B^\top$. Every function in this file transposes them before use.

`QUANT_STATE(W)` retrieves what is needed to expand the 4-bit weight. {doc}`utils.py <utils>` explains it.

**When does the function return without any adapters?** `disable_adapters` is true when the caller wants the output of the original model. {doc}`DPO <../post-training/rlhf/dpo>` compares the model being trained with a frozen reference, and switching the adapters off provides that reference without a second copy of the weights. `merged` is true after $s\,AB$ has been added into the stored weight. Applying the adapters again would then count the update twice.

**What if the model has several adapters switched on?** PEFT can add the output of more than one, and `active_adapters` lists them. This function takes `active_adapters[0]` and ignores the rest without a warning, in the forward pass and in the gradient. PEFT's own layer loops over all of them. With one adapter, as here, the two are the same.

#### 1.1–1.2 Compute both paths

```python
# fast_lora.py — matmul_lora()
# X: (1, 5, 4096) in bfloat16. W:
# the gate weight in 4 bits.
def matmul_lora(X, W, W_quant, A, B, s, out = None):
    # torch.bfloat16
    dtype = X.dtype
    # Expand to (4096, 11008) in bfloat16,
    # input by output.
    W = fast_dequantize(W.t(), W_quant)

    if X.dim() == 3:
        # 1, 5, 4096
        batch, seq_len, d = X.shape
        # Join the batch and the tokens:
        # (5, 4096).
        X = X.view(-1, X.shape[-1])
        reshape = True
    else:
        # The backward pass arrives here,
        # already flattened.
        reshape = False
    pass

    # Frozen path:
    # (5, 4096) @ (4096, 11008) = (5, 11008).
    out = torch.matmul(X, W, out = out)
    # The weight was quantised,
    # so release the 86 MiB copy.
    if W_quant is not None: del W

    if A is not None:
        # LoRA is enabled
        # Undo PEFT's order:
        # (4096, 16) and (16, 11008).
        A, B = A.t(), B.t()
        # Trainable path:
        # (5, 4096) @ (4096, 16) = (5, 16)
        # (5, 16) @ (16, 11008) = (5, 11008)
        out += (X @ A.to(dtype)) @ (s * B.to(dtype))
    pass

    # Return (1, 5, 11008).
    return out.view(batch, seq_len, -1) if reshape else out
```

The two paths appear in the order of the equation. The first `torch.matmul()` computes $XG$ using the expanded weight, and `out +=` adds the result of the adapters to the same tensor. The brackets around `X @ A.to(dtype)` implement Section 1.2. Python evaluates that product first and creates an intermediate of shape $(5,16)$. The scale is applied to $B$, but it is a single number and could go anywhere in the product.

The expanded weight is needed for one multiplication only. `del W` removes the last reference to it, so its memory can be reused before the adapters are applied. The 4-bit weight remains in the layer.

The adapters are stored in `float32`, and `X` is in `bfloat16`. PEFT leaves them in `float32` because the base weight is stored as bytes, as {doc}`llama.py <llama>` shows. It also means that small updates aren't lost to rounding. The calls to `.to(dtype)` convert copies of the adapters for this product. The stored adapters keep their precision.

### Send the gradient back through the MLP

:::{admonition} Question
:class: question

Given only $dY$, the gradient of the loss with respect to the MLP's output, how are the gradients of six adapter matrices and of the MLP's input obtained, when the three large weights are frozen?
:::

#### Enter the MLP from the decoder layer

`LlamaDecoderLayer_fast_forward()` executes `self.mlp(hidden_states)`. {doc}`llama.py <llama>` explains how that call reaches the function below. Inside it, `self` is `layer.mlp`, the MLP of one particular decoder layer.

```python
# fast_lora.py — apply_lora_mlp()
# self is layer.mlp. X:
# (1, 5, 4096), from the second norm.
def apply_lora_mlp(self, X):
    # Five values for each
    # of the three projections.
    gateW, gateW_quant, gateA, gateB, gateS = get_lora_parameters(self.gate_proj)
    upW,     upW_quant,   upA,   upB,   upS = get_lora_parameters(self.  up_proj)
    downW, downW_quant, downA, downB, downS = get_lora_parameters(self.down_proj)
    # X and 3 * 5 = 15 further arguments.
    out = LoRA_MLP.apply(X,
                         gateW, gateW_quant, gateA, gateB, gateS,
                         upW,     upW_quant, upA,   upB,   upS,
                         downW, downW_quant, downA, downB, downS)
    # (1, 5, 4096)
    return out
```

**The decoder layer passes only `X`. Why does this function pass 15 more arguments to `LoRA_MLP`?** `LoRA_MLP` could read the adapters from the layer itself, and its output would be the same. The adapters would never be trained. PyTorch sends gradients only to tensors that were given to `apply()`, so the six adapter matrices have to be among its arguments.

#### Replace six operations with one

During an ordinary forward pass, PyTorch records every operation and later derives the backward pass from that record. A class that inherits from `torch.autograd.Function` is recorded as one operation and supplies both directions itself. This one multiplies its input by a constant.

```python
# Illustration: a function with its own backward pass
class Scale(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, s):
        ctx.s = s      # Kept for the backward pass.
        return x * s
    @staticmethod
    def backward(ctx, dy):
        # One value for each argument after ctx:
        # x, then s.
        return dy * ctx.s, None

x = torch.tensor([1., 2.], requires_grad = True)
y = Scale.apply(x, 3.)   # tensor([3., 6.])
y.sum().backward()       # x.grad is tensor([3., 3.])
```

Neither method takes `self`. Both are static, and no instance of `Scale` is ever created. The call to `apply()` creates the object `ctx`, passes it to `forward()`, attaches the output to the graph, and passes the same `ctx` to `backward()` later. Calling `Scale.forward()` directly would compute the output without any of this.

`LoRA_MLP` has the same form, with 16 arguments where `Scale` has two.

#### Keep only what can't be recomputed

```python
# fast_lora.py — LoRA_MLP.forward()
# X: (1, 5, 4096).
# The adapters are in PEFT's order.
def forward(ctx, X : torch.Tensor,
            gateW, gateW_quant, gateA, gateB, gateS,
              upW,   upW_quant, upA,   upB,   upS,
            downW, downW_quant, downA, downB, downS):
    dtype = X.dtype

    # e = X G-hat: (1, 5, 11008)
    e = matmul_lora(X, gateW, gateW_quant, gateA, gateB, gateS)
    # g = X U-hat: (1, 5, 11008)
    g = matmul_lora(X,   upW,   upW_quant,   upA,   upB,   upS)
    # f = SiLU(e)
    # h = f * g: (1, 5, 11008).
    # f never leaves the kernel.
    h = swiglu_fg_kernel(e, g)
    # Y = h W-hat: (1, 5, 4096).
    # The code calls it i.
    i = matmul_lora(h, downW, downW_quant, downA, downB, downS)

    # Frozen weights, and values that
    # aren't tensors.
    ctx.custom_saved_tensors = (
        gateW, gateW_quant, gateS,
        upW, upW_quant, upS,
        downW, downW_quant, downS,
    )
    # The adapters already exist in the layer.
    # X, e and g are the only new memory.
    ctx.save_for_backward(gateA, gateB, upA, upB, downA, downB,
                          X, e, g)
    # h is not saved. It is released when
    # the function ends.
    return i
```

**Why save things in two different ways?** `save_for_backward()` accepts only tensors, and PyTorch uses it to detect whether a saved tensor has been changed before the backward pass. The quantisation states and scales aren't tensors, so they are stored as an ordinary attribute of `ctx`. The frozen weights are placed with them because they never change.

**The backward pass needs $f$ and $h$. Why are they not saved?** Both can be calculated from $e$ and $g$, which are saved. The kernel described in Section 2.2 recomputes them as part of its own work.

Running PEFT's version of the MLP and this one at full size, and recording what each keeps for the backward pass, gives these totals.

| Kept for the backward pass | PEFT's LoRA layers | `LoRA_MLP` |
| --- | --- | --- |
| $X$ | Two converted copies | One |
| $e$ and $g$ | Yes | Yes |
| $f$ and $h$ | Yes | No |
| Values for each token | $52224$ | $26112$ |
| 2,048 tokens in `bfloat16` | 204 MiB | 102 MiB |

`LoRA_MLP` keeps exactly half as many values. In [Unsloth's own benchmark](https://www.unsloth.ai/blog/mistral-benchmark), this step reduced the peak memory by 8.1% and the training time by 4.0%.

#### 2.1 Go back through the down projection

PyTorch calls `backward()` with the `ctx` from the forward pass and with $dY$, which has the shape of the MLP's output. The function is long, so the next five blocks take it in order.

```python
# fast_lora.py — LoRA_MLP.backward()
# dY: (1, 5, 4096),
# the gradient of the MLP's output.
def backward(ctx, dY : torch.Tensor):
    gateW, gateW_quant, gateS, upW, upW_quant, upS, downW, downW_quant, downS, = \
        ctx.custom_saved_tensors
    gateA, gateB, upA, upB, downA, downB, \
        X, e, g = ctx.saved_tensors

    # Undo PEFT's order.
    # gateA, upA: (4096, 16).  gateB, upB: (16, 11008).
    # downA:      (11008, 16). downB:      (16, 4096).
    gateA, gateB, upA, upB, downA, downB = \
        gateA.t(), gateB.t(), upA.t(), upB.t(), downA.t(), downB.t()

    # 1, 5, 4096
    batch, seq_len, hd = X.shape
    # Join the batch and the tokens:
    # five rows in each tensor.
    dY = dY.view(-1, dY.shape[-1])
    X  = X .view(-1, X .shape[-1])
    e  = e .view(-1, e .shape[-1])
    g  = g .view(-1, g .shape[-1])
    dtype = X.dtype

    # DW_f   = (D @ W.T * f)
    # DW_dfg = (D @ W.T * df * g)
    # dh = dY W-hat^T:
    # (5, 4096) @ (4096, 11008) = (5, 11008)
    DW = matmul_lora(dY, downW.t(), downW_quant, downB, downA, downS)
```

The last line computes $dh=dY\,\widehat W^\top$, and it uses the same `matmul_lora()` that computed the forward pass. **Why does the call pass `downB` before `downA`?** The function multiplies its input by $W+s\,AB$. The backward pass needs the transpose of that matrix.

$$
\widehat W^\top=W^\top+s\,B^\top A^\top.
$$

Transposing a product reverses the order of its factors, so $B^\top$ takes the place of $A$ and $A^\top$ takes the place of $B$. The weight is transposed as well. `downW.t()` goes in, and the expression `W.t()` inside `matmul_lora()` transposes it a second time. {doc}`fast_dequantize() <utils>` therefore returns the matrix as it was stored, output by input, which is already $W^\top$.

`dY` has two dimensions here, so `matmul_lora()` takes its `else` branch and returns $(5,11008)$ without restoring a batch dimension.

#### 2.2 Go back through the gate

```python
# fast_lora.py — LoRA_MLP.backward(), continued
# DW holds dh. The kernel writes over
# all three inputs.
DW, e, g = swiglu_DWf_DW_dfg_kernel(DW, e, g)
# New names for the same three tensors.
# Nothing is copied.
h, DW_f, DW_dfg = DW, e, g # Inplace replacements
```

Before the call, the three tensors hold $dh$, $e$ and $g$. After it, they hold $h$, $dg$ and $de$.

| Tensor | Before the kernel | After the kernel | New name |
| --- | --- | --- | --- |
| `DW` | $dh$ | $h$ | `h` |
| `e` | $e$ | $dg$ | `DW_f` |
| `g` | $g$ | $de$ | `DW_dfg` |

The new names follow the comments in the source. `DW_f` is $dh\odot f$, and `DW_dfg` is $dh\odot f'(e)\odot g$. The value of $h$ that the forward pass discarded is available again.

#### 2.1 and 2.3 Compute the six adapter gradients

```python
# fast_lora.py — LoRA_MLP.backward(), continued
# Down projection LoRA weights
# dA = h^T (dY B^T):
# (11008, 5) @ [(5, 4096) @ (4096,
# 16)] = (11008, 16)
d_downA = h.t() @ (dY @ downB.t())
# dB = (A^T h^T) dY:
# [(16, 11008) @ (11008, 5)] @ (5,
# 4096) = (16, 4096)
d_downB = (downA.t() @ h.t()) @ dY
# Multiply by s = 1.0.
d_downA *= downS
d_downB *= downS

# Up projection LoRA weights
# The input is now X,
# and the output gradient is dg.
# (4096, 5) @ [(5, 11008) @ (11008,
# 16)] = (4096, 16)
d_upA   = X.t() @ (DW_f @ upB.t())
d_upB   = (upA.t() @ X.t()) @ DW_f
d_upA  *= upS
d_upB  *= upS

# Gate projection LoRA weights
# The same input X,
# with de as the output gradient.
d_gateA = X.t() @ (DW_dfg @ gateB.t())
d_gateB = (gateA.t() @ X.t() @ DW_dfg)
d_gateA *= gateS
d_gateB *= gateS
```

Each pair of lines is the rule from Section 2.1 with a different input and a different output gradient.

**Why the brackets?** Both orders give the same gradient. Without them, Python works from left to right, so `X.t() @ DW_dfg` would be evaluated first and would create a matrix of shape $(4096,11008)$. That is the full gradient of the gate weight, with 45,088,768 values. With the brackets, `DW_dfg @ gateB.t()` is evaluated first and creates a matrix of shape $(5,16)$, with 80 values.

The line for `d_gateB` has no inner brackets and doesn't need them. Evaluated from left to right, it begins with `gateA.t() @ X.t()`, which already contracts to shape $(16,5)$.

**Would PyTorch have built the large matrix by itself?** Not with PEFT's layers. PEFT applies $A$ and $B$ as two separate linear layers, so each step of its backward pass is already small. Unsloth's post says that PyTorch's autograd multiplies $X^\top$ by the output gradient first. That happens when $AB$ is multiplied out before $X$ arrives. Listing every tensor made in the two backward passes, with a weight of $(64,172)$, showed a $(64,172)$ matrix for `X @ (A @ B)` and nothing larger than $(5,172)$ for PEFT's two layers. The order becomes a decision here only because Unsloth writes $X^\top de\,B^\top$ as a single expression.

**How much arithmetic do the brackets save?** Count the multiplications of both orders for $N$ tokens.

| Order | First product | Second product | Total |
| --- | --- | --- | --- |
| `(X.t() @ de) @ B.t()` | $N\,H\,I$ | $H\,I\,r$ | $H\,I\,(N+r)$ |
| `X.t() @ (de @ B.t())` | $N\,I\,r$ | $N\,H\,r$ | $N\,r\,(H+I)$ |

For P, with $N=5$, that is 946,864,128 against 1,208,320, about 784 times as much. In a long batch $N$ is far larger than $r$, the $r$ in $N+r$ stops mattering, and $N$ cancels. Unsloth's post gives that limit,

$$
\frac{H\,I\,(N+r)}{N\,r\,(H+I)}\;\longrightarrow\;\frac{I\,H}{r\,(I+H)}\approx187.
$$

#### 2.4 Sum both paths, in the memory of $X$

```python
# fast_lora.py — LoRA_MLP.backward(), continued
# dC/dX = (D @ W.T * f)      @ (U.T + B.T @ A.T)
#       + (D @ W.T * df * g) @ (G.T + B.T @ A.T)
# Expand the up weight to (4096, 11008).
upW = fast_dequantize(upW.t(), upW_quant)
# Term 1.
# (5, 11008) @ (11008, 4096) = (5, 4096),
# written over X.
dX = torch.matmul(DW_f, upW.t(), out = X)
# Release 86 MiB before the next
# weight is expanded.
del upW
# Term 2.
# [(5, 11008) @ (11008, 16)] @ (16, 4096)
dX += DW_f @ upB.to(dtype).t() @ (upS * upA.to(dtype).t())

gateW = fast_dequantize(gateW.t(), gateW_quant)
# Term 3, the frozen path of the gate.
dX += DW_dfg @ gateW.t()
del gateW
# Term 4, the adapters of the gate.
dX += DW_dfg @ gateB.to(dtype).t() @ (gateS * gateA.to(dtype).t())
```

Expanding the two effective weights in Section 2.4 gives four terms, and the four assignments to `dX` compute them in this order.

$$
\begin{aligned}
dX={}&dg\,U^\top+dg\,(s\,B_U^\top A_U^\top)\\
&+de\,G^\top+de\,(s\,B_G^\top A_G^\top).
\end{aligned}
$$

The argument `out = X` tells `torch.matmul()` to write the first term into the memory that holds $X$. $dX$ has the same shape as $X$, so it fits exactly. After this line, `dX` and `X` are two names for one tensor, and the hidden states it held are gone.

**Does anything still need $X$?** The four gradients that use it, `d_upA`, `d_upB`, `d_gateA` and `d_gateB`, were computed in the previous block. $X$ was the output of the normalisation before the MLP, and {doc}`its backward pass <rms_layernorm>` uses its own saved input, not its output.

**What if this block came before the adapter gradients?** They would multiply by $dX$ in place of $X$. The code would run without an error and train the adapters on the wrong numbers.

**What if `backward()` is called twice on the same graph?** PyTorch notices that a saved tensor has been written over and raises an error, because `out = X` is one of its own operations. {doc}`cross_entropy_loss.py <cross_entropy_loss>` shows a case that it can't notice.

**How much memory does the backward pass add at its peak?** `del upW` runs before the gate weight is expanded, so only one expanded weight exists at any moment. That is 86 MiB, however many layers the model has. For five tokens, each $(5,11008)$ tensor takes 108 KiB, and the kernel has placed its three results in tensors that already existed.

#### Return one gradient for each argument

```python
# fast_lora.py — LoRA_MLP.backward(), continued
# The order of forward()'s arguments
# after ctx and X:
# gateW, gateW_quant, gateA, gateB, gateS,
#  upW,    upW_quant,   upA,   upB,   upS,
# downW, downW_quant, downA, downB, downS,
# dX returns to (1, 5, 4096),
# the adapters to PEFT's order.
return dX.view(batch, seq_len, hd), \
    None, None, d_gateA.t(), d_gateB.t(), None, \
    None, None,   d_upA.t(),   d_upB.t(), None, \
    None, None, d_downA.t(), d_downB.t(), None,
```

PyTorch matches gradients to arguments by position, as in the `Scale` example. `forward()` received 16 arguments after `ctx`, so `backward()` returns 16 values. For each projection, the frozen weight needs no gradient, the quantisation state isn't a tensor and the scale is a constant. That accounts for three `None` values in each of the three projections. The remaining seven are $dX$ and the six adapter gradients.

The returned gradients are in `bfloat16`, and the adapters are in `float32`. PyTorch converts each gradient to the type of its parameter before adding it to `.grad`.

#### Mix 16-bit activations with 32-bit adapters

The expression `dY @ downB.t()` multiplies a `bfloat16` tensor by a `float32` tensor. PyTorch normally refuses to do that, and `backward()` has no call to `.to(dtype)` on this line. **Why does it work?**

```python
# fast_lora.py — LoRA_MLP
class LoRA_MLP(torch.autograd.Function):
    @staticmethod
    # Record whether mixed precision
    # is on in forward().
    @torch.cuda.amp.custom_fwd
    # ... forward() as above

    @staticmethod
    # If it was on, switch it on again
    # for backward().
    @torch.cuda.amp.custom_bwd
    # ... backward() as above
```

The trainer runs the forward pass under automatic mixed precision, which converts both sides of a matrix product to 16 bits. It does so only when it is asked, with `bf16 = True` or `fp16 = True` in its `TrainingArguments`. Both are off by default. It then leaves that context and calls `loss.backward()`, so mixed precision would normally be off by the time `backward()` runs. The two decorators carry the setting from one method to the other through `ctx`.

With mixed precision off throughout, `forward()` still works, because `matmul_lora()` converts the adapters explicitly. `backward()` then stops at `dY @ downB.t()` with a type error. Transformers' own `Trainer`, run on the small Llama without `bf16 = True`, printed no warning, finished the first forward pass and then stopped there: `expected m1 and m2 to have the same dtype, but got: c10::BFloat16 != float`. PEFT's layers don't need the setting, because they convert the input to the adapters' type themselves when mixed precision is off.

### Repeat for attention

:::{admonition} Question
:class: question

Given that attention has four projections and that three of them share one input, which steps of the MLP's backward pass change and which stay the same?
:::

#### 3.1 Three projections of one input

`LlamaAttention_fast_forward()` calls `apply_lora_qkv(self, X)`. It retrieves five values for each of `q_proj`, `k_proj` and `v_proj` and passes them to `LoRA_QKV.apply()`, exactly as `apply_lora_mlp()` does for the MLP.

```python
# fast_lora.py — LoRA_QKV.forward()
# X: (1, 5, 4096), from the first norm.
def forward(ctx, X : torch.Tensor,
            QW, QW_quant, QA, QB, QS,
            KW, KW_quant, KA, KB, KS,
            VW, VW_quant, VA, VB, VS,):
    dtype = X.dtype

    # 32 heads of 128 features:
    # (1, 5, 4096) for all three.
    Q = matmul_lora(X, QW, QW_quant, QA, QB, QS)
    K = matmul_lora(X, KW, KW_quant, KA, KB, KS)
    V = matmul_lora(X, VW, VW_quant, VA, VB, VS)

    ctx.custom_saved_tensors = (
        QW, QW_quant, QS,
        KW, KW_quant, KS,
        VW, VW_quant, VS,
    )
    # X is the only new memory.
    # Q, K and V are not saved.
    ctx.save_for_backward(X, QA, QB, KA, KB, VA, VB,)
    return Q, K, V
```

For Llama-2-7B, the input and the three outputs all have 4096 features. The widths coincide, but they mean different things. The input holds hidden features, and each output holds 32 heads of 128 features. Mistral 7B shows the difference, because its eight key heads give $K$ only 1024 features.

The function returns three tensors, so its `backward()` receives three gradients.

```python
# fast_lora.py — LoRA_QKV.backward(), shown for Q
# dQ, dK, dV: (1, 5, 4096)
def backward(ctx, dQ, dK, dV):
    # ... retrieve the saved values,
    # transpose the adapters
    batch, seq_len, hd = X.shape
    # Five rows in each tensor.
    dQ = dQ.view(-1, dQ.shape[-1])
    dK = dK.reshape(-1, dK.shape[-1]) # view doesn't work on K.T
    dV = dV.view(-1, dV.shape[-1])
    X  = X .view(-1, X .shape[-1])

    # Q Projection
    # (4096, 5) @ [(5, 4096) @ (4096,
    # 16)] = (4096, 16)
    d_QA = X.t() @ (dQ @ QB.t())
    # [(16, 4096) @ (4096, 5)] @ (5,
    # 4096) = (16, 4096)
    d_QB = (QA.t() @ X.t()) @ dQ
    d_QA *= QS
    d_QB *= QS
    # ... the same four lines for K and for V

    # d/dX
    # dC/dX = D(Wq) @ Wq.T
    QW = fast_dequantize(QW.t(), QW_quant)
    # D(Wq) @ (Wq.T + B.T @ A.T)
    # The adapters are finished with X,
    # so write over it.
    dX = torch.matmul(dQ, QW.t(), out = X)
    del QW
    dX += (dQ @ QB.to(dtype).t() @ (QS * QA.to(dtype).t()))
    # ... the same four lines for K and V,
    # each adding to dX
```

The order is that of the MLP. All six adapter gradients are computed while $X$ is intact, and $dX$ is then accumulated in its memory, one projection at a time. Each expanded weight takes 32 MiB and is released before the next one is created.

**Why is `dK` flattened with `reshape()` when the others use `view()`?** The keys were transposed on their way into attention, and their gradient can come back with its token and head dimensions still exchanged in memory. `view()` can only relabel memory that is already in order. `reshape()` copies it when necessary.

**What does combining the three projections save?** Less than in the MLP. There is no activation to recompute, and the gain is that one $X$ is kept for all three. Unsloth's benchmark reports 1.7% of the training time and no change in peak memory.

nano-vLLM packs the three weights into one and multiplies once, as {doc}`linear.py <../nano-vllm/linear>` explains. Unsloth keeps three, because each projection has its own adapters and its own quantisation state.

#### 3.2 One projection on its own

```python
# fast_lora.py — LoRA_W.backward()
# dY: (1, 5, 4096). X:
# (1, 5, 4096), the joined heads.
def backward(ctx, dY : torch.Tensor):
    W, W_quant, S = ctx.custom_saved_tensors
    A, B, X = ctx.saved_tensors

    # (4096, 16) and (16, 4096)
    A, B = A.t(), B.t()

    batch, seq_len, hd = X.shape
    dY = dY.reshape(-1, dY.shape[-1]) # .view doesn't work on non contiguous
    X  = X .reshape(-1, X .shape[-1]) # .view doesn't work on non contiguous
    dtype = X.dtype

    # (4096, 5) @ [(5, 4096) @ (4096,
    # 16)] = (4096, 16)
    d_A = X.t() @ (dY @ B.t())
    # [(16, 4096) @ (4096, 5)] @ (5,
    # 4096) = (16, 4096)
    d_B = (A.t() @ X.t()) @ dY
    d_A *= S
    d_B *= S

    # dC/dX = D(Wq) @ Wq.T
    W = fast_dequantize(W.t(), W_quant)
    # A new (5, 4096) tensor.
    # There is no out = X here.
    dX = dY @ W.t()
    del W
    dX += dY @ B.to(dtype).t() @ (S * A.to(dtype).t())

    # W, W_quant, A, B, S
    return dX.view(batch, seq_len, hd), \
        None, None, d_A.t(), d_B.t(), None
```

This is Section 2.1 with nothing around it, which makes it the shortest place to read the rule. Its docstring describes $Q$, $K$ and $V$ because it was copied from `LoRA_QKV`. The class handles one projection.

**Why does this version allocate new memory for $dX$?** The source gives no reason. Its comments say that these tensors may not be contiguous, and in that case `reshape()` returns a copy, so writing over `X` would no longer reuse the original memory.

`LoRA_W` returns $dX$ to attention. The attention library produces $dQ$, $dK$ and $dV$ from it, {doc}`rope_embedding.py <rope_embedding>` rotates the first two back, and `LoRA_QKV` receives all three. {doc}`The trace <trace_training_step>` follows that route with its values.

#### Check by running

`LoRA_MLP` at commit `808211931` ran unchanged on a CPU, with Triton's interpreter for the SwiGLU kernels, against the same MLP written as plain PyTorch operations and differentiated by autograd. Every adapter matrix was random, so that none of the six adapter gradients was zero by construction.

| Tokens | $H$ | $I$ | Rank | $s$ | Largest gradient difference, relative to the largest gradient |
| --- | --- | --- | --- | --- | --- |
| 5 | 4096 | 11008 | 16 | 1 | $5.3\times10^{-7}$ |
| 1 | 8 | 12 | 1 | 2 | $2.8\times10^{-7}$ |
| 3 | 64 | 172 | 16 | 0.5 | $3.8\times10^{-7}$ |

The comparison covers $dX$ and all six adapter gradients, in 32 bits. The frozen weights were ordinary tensors, because bitsandbytes needs an NVIDIA GPU, so `fast_dequantize()` returned them unchanged. `LoRA_QKV` and `LoRA_W` were checked inside a whole training step, described in {doc}`the attention chapter <attention>`, where all 28 adapter gradients of a two-layer model matched Hugging Face and PEFT to within $6\times10^{-8}$.
