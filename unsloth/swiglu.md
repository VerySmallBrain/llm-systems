# swiglu.py: the gated activation and its gradient

:::{admonition} Overview
:class: overview

- The MLP's gate is differentiated by hand into one short expression.
- The backward pass needs three results and has three inputs of the same size, so one kernel writes the results over the inputs.
- Each element is independent of the others, so the work can be cut into equal pieces that ignore the row boundaries.
:::

Source file: [kernels/swiglu.py](https://github.com/unslothai/unsloth/blob/808211931/unsloth/kernels/swiglu.py).

{doc}`fast_lora.py <fast_lora>` calls this file twice for each MLP. During the forward pass it supplies the gate values $e$ and the up values $g$, and receives $h$. During the backward pass it supplies $dh$, $e$ and $g$, and receives $h$, $dg$ and $de$. Every one of these tensors has five token rows and 11008 features.

$$
e,\ g,\ h,\ dh,\ dg,\ de\ \in\ \mathbb R^{5\times11008}.
$$

## Differentiate the gate

:::{admonition} Question
:class: question

The gate passes through an activation before it multiplies the up projection. If one gate value changes slightly, how much does the matching output change?
:::

### 1.1 Work on one feature at a time

Let $i\in\{0,\ldots,4\}$ denote the token and $k\in\{0,\ldots,11007\}$ the intermediate feature. {doc}`activation.py <../nano-vllm/activation>` introduces the operation. For one token and one feature,

$$
f_{ik}=e_{ik}\,\sigma(e_{ik}),\qquad h_{ik}=f_{ik}\,g_{ik},
$$

$$
\sigma(z)=\frac{1}{1+\exp(-z)}.
$$

No other feature or token appears on the right-hand side. The gradient can therefore be derived for a single pair of numbers and then applied to all $5\times11008=55040$ of them. The indices are dropped from here on.

### 1.2 Differentiate the activation

$f$ is a product of $e$ and $\sigma(e)$, so its derivative has two parts. The derivative of the sigmoid is $\sigma(1-\sigma)$.

$$
\begin{aligned}
f'(e)&=\sigma+e\,\sigma(1-\sigma)\\
&=\sigma+f(1-\sigma)\\
&=\sigma(1-f)+f.
\end{aligned}
$$

The second line replaces $e\,\sigma$ with $f$, and the third collects the terms that contain $\sigma$. The result needs only $\sigma$ and $f$, and both are already available once $f$ has been computed.

| Gate value $e$ | $\sigma$ | $f$ | $f'(e)$ |
| --- | --- | --- | --- |
| $-4$ | $0.018$ | $-0.072$ | $-0.053$ |
| $-2$ | $0.119$ | $-0.238$ | $-0.091$ |
| $0$ | $0.500$ | $0$ | $0.500$ |
| $1$ | $0.731$ | $0.731$ | $0.928$ |
| $4$ | $0.982$ | $3.928$ | $1.053$ |

**What do the negative values mean?** Below about $-1.28$, raising the gate value makes $f$ smaller, so the gradient reverses its sign there. For large positive values the slope is close to 1, and the activation passes the gate through almost unchanged.

### 1.3 Derive the three results

Let $D$ denote $dh$, the gradient arriving at the output. {doc}`fast_lora.py <fast_lora>` needs three results from this step. The first is $h$ itself, which the forward pass didn't keep. The other two are the gradients of $g$ and $e$.

$$
h=fg,\qquad dg=D\,f,\qquad de=D\,f'(e)\,g.
$$

Written element by element, in the form of the {doc}`FlashAttention notes <papers>`: fix one gate value $e_{ik}$ and ask which outputs it reaches. Only $h_{ik}$. So the chain rule has a single term, and no index is left to sum over.

$$
\frac{\partial\phi}{\partial e_{ik}}
=\frac{\partial\phi}{\partial h_{ik}}\frac{\partial h_{ik}}{\partial e_{ik}}
=D_{ik}\,f'(e_{ik})\,g_{ik},
\qquad
\frac{\partial\phi}{\partial g_{ik}}
=\frac{\partial\phi}{\partial h_{ik}}\frac{\partial h_{ik}}{\partial g_{ik}}
=D_{ik}\,f_{ik}.
$$

This is the opposite of {doc}`rms_layernorm.py <rms_layernorm>`, where one input reaches all 4096 outputs of its token, and of the softmax, where one score reaches every probability in its row. Here the Jacobian of the whole activation is diagonal, and the backward pass is as cheap as the forward pass.

Substituting $f'(e)$ into the last one lets $h$ do part of the work.

$$
\begin{aligned}
f'(e)\,g&=\sigma(1-f)\,g+f\,g\\
&=\sigma(g-h)+h.
\end{aligned}
$$

**Follow one feature through all three.** Take $e=1$, $g=2$ and $D=0.5$. Then $\sigma=0.731$, $f=1\times0.731=0.731$ and $h=0.731\times2=1.462$.

$$
\begin{aligned}
dg&=0.5\times0.731=0.366,\\
de&=0.5\,\big(0.731\,(2-1.462)+1.462\big)\\
&=0.928.
\end{aligned}
$$

## Reuse the memory

:::{admonition} Question
:class: question

The backward pass has three results to return, each as large as its inputs. How can it return them without allocating anything?
:::

### 2.1 Give each result the place of an input

The kernel receives $D$, $e$ and $g$. Once it has produced $h$, $dg$ and $de$, nothing needs the first three again. All six have shape $(5,11008)$, so each result can take the place of an input.

$$
D\longrightarrow h,\qquad e\longrightarrow dg,\qquad g\longrightarrow de.
$$

This is only safe if every input to an element is read before any result for that element is written.

:::{admonition} tinygrad beside Unsloth: the gate's derivative, built by the rules
:class: tg-side

Section 1.2 differentiates $f=e\,\sigma(e)$ by hand and simplifies the result to $\sigma(1-f)+f$, so that the kernel can reuse $h$. tinygrad only knows that SiLU is a product, an exponential, an addition and a reciprocal, and {doc}`the rule for each <../gpu-compilers/qwen3_training>`. Everything in this box ran on tinygrad v0.15.0 alone, with no PyTorch and no Triton loaded.

**Forward.**

```python
# qwen3_tinygrad.py — Qwen3MLP.__call__()
return self.down_proj(gate.silu() * up)
```

```python
# tinygrad, mixin/elementwise.py — sigmoid(), which silu() multiplies by x
return (1 + (self * (-1/math.log(2))).exp2()).reciprocal()
```

So $h=e\cdot\sigma(e)\cdot g$, with $\sigma(e)=1/u$ and $u=1+2^{-e/\ln2}=1+e^{-e}$.

**In and out.** The check passed $e$ and $g$ of shape $(5,40)$ in 32 bits: $e$ is twice a standard normal, so its values run from $-6.3$ to $4.7$, and $g$ is a standard normal. Every operation here is elementwise, so no shape changes: $h$ is $(5,40)$, the gradient $D$ that arrives at $h$ is $(5,40)$, and so are $de$ and $dg$. Each of the 200 features is computed on its own, as Section 1.1 says. This chapter's own example has $e$ and $g$ at $(1,5,11008)$ in `bfloat16`.

**Backward, one rule at a time**, with $D$ the gradient arriving at $h$.

1. `MUL`, $h=f\cdot g$: $g$ receives $D\,f$. This is Section 1.3's $dg$.
2. `MUL`, $f=e\cdot\sigma$: $e$ receives $D\,g\,\sigma$ directly, and $\sigma$ receives $D\,g\,e$.
3. `RECIP`, $\sigma=1/u$: $u$ receives $-D\,g\,e\,\sigma^2$.
4. `ADD`, then `EXP2` and `MUL` by $-1/\ln2$: $2^{-e/\ln2}$ is $u-1$, and its rule multiplies by itself and by $\ln2$, which the $-1/\ln2$ cancels. So $e$ receives $D\,g\,e\,\sigma^2(u-1)$. Since $u-1=(1-\sigma)/\sigma$, that is $D\,g\,e\,\sigma(1-\sigma)$.

Adding the two contributions to $e$:

$$
de=D\,g\,\big(\sigma+e\,\sigma(1-\sigma)\big)=D\,g\,\big(\sigma(1-f)+f\big),
$$

Section 1.3's $de$, in the form before Unsloth's last simplification. The kernel that tinygrad wrote keeps that form, with $u$ as `alu11`:

```c
*(((float*)(val0))+Lidx0) = ((alu12/alu11)+(((val4*alu12)/alu11)*(1.0f-(1.0f/alu11))));
```

`alu12` is $g\,D$ and `val4` is $e$. On a CPU, $e^{-e}$ is the polynomial of {doc}`the exp, sin and sqrt chapter <../gpu-compilers/transcendental>`.

**Kernels and memory.** Unsloth computes $h$, $dg$ and $de$ in one backward kernel and writes them over its three inputs, Section 2.1. tinygrad writes three kernels, for $h$, $de$ and $dg$, each into a new array. The kernel for $dg=D\cdot\text{SiLU}(e)$ has exactly the form of the forward kernel $h=\text{SiLU}(e)\cdot g$ with other arrays, so tinygrad compiles it once and runs it twice.

**Checked** against PyTorch's autograd in 64 bits, on 5 rows of 40 features with $e$ between about $-6.3$ and $4.7$. Each entry is the largest difference divided by the largest value of the reference.

| | tinygrad | Unsloth's kernels |
|---|---|---|
| $h$ | $8.0\times10^{-8}$ | $8.0\times10^{-8}$ |
| $de$ | $1.3\times10^{-7}$ | $1.9\times10^{-7}$ |
| $dg$ | $3.5\times10^{-8}$ | $4.3\times10^{-8}$ |

Both ran in 32 bits. In `bfloat16`, the forward line above rounds after every operation and gave other numbers than Unsloth's kernel in 830 of 1,720 values of $h$, with an average error of 0.27% against Unsloth's 0.14%. Written as `(e.float().silu() * g.float()).cast(dtypes.bfloat16)`, which rounds once, it gave the same bits as Unsloth for $h$, $dg$ and $de$. {doc}`The norm's box <rms_layernorm>` explains why. The programs are in [side_by_side](https://github.com/VerySmallBrain/llm-systems/tree/main/gpu-compilers/source/side_by_side).
:::

## Source code and implementation

```python
import triton
import triton.language as tl
import torch
from .utils import calculate_settings


@triton.jit
def _fg_kernel(e, g, h, n_elements, BLOCK_SIZE : tl.constexpr,):
    block_idx = tl.program_id(0)
    offsets = block_idx*BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements

    e_row = tl.load(e + offsets, mask = mask, other = 0).to(tl.float32)
    g_row = tl.load(g + offsets, mask = mask, other = 0).to(tl.float32)

    # f = e * sigmoid(e)
    # https://github.com/openai/triton/issues/241 exp MUST be done in f32
    # or else Triton crashes
    f_row = e_row / (1 + tl.exp(-e_row))
    # h = f * g
    h_row = f_row * g_row

    tl.store(h + offsets, h_row, mask = mask)
pass


def swiglu_fg_kernel(e, g):
    batch, seq_len, hd = e.shape
    n_elements = e.numel()
    h = torch.empty((batch, seq_len, hd), dtype = e.dtype, device = "cuda")
    grid = lambda meta: (triton.cdiv(n_elements, meta['BLOCK_SIZE']),)
    _fg_kernel[grid](e, g, h, n_elements, BLOCK_SIZE = 1024,)
    return h
pass


@triton.jit
def _DWf_DW_dfg_kernel(DW, e, g, n_elements, BLOCK_SIZE : tl.constexpr,):
    block_idx = tl.program_id(0)
    offsets = block_idx*BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements

    DW_row = tl.load(DW + offsets, mask = mask, other = 0).to(tl.float32)
    e_row  = tl.load(e  + offsets, mask = mask, other = 0).to(tl.float32)
    g_row  = tl.load(g  + offsets, mask = mask, other = 0).to(tl.float32)

    # f = e * sigmoid(e)
    # https://github.com/openai/triton/issues/241 exp MUST be done in f32
    # or else Triton crashes
    se_row = 1 / (1 + tl.exp(-e_row))
    f_row = e_row * se_row
    # h = f * g
    h_row = f_row * g_row
    # df = se * (1 - f) + f
    # DW_f = DW * f
    DWf_row = DW_row * f_row
    # DW_dfg = DW * df * g
    # DW_dfg = DW * (se * (1 - f) + f) * g
    # DW_dfg = DW * (se*(g - h) + h)
    DW_dfg_row = DW_row * (se_row*(g_row - h_row) + h_row)

    tl.store(DW + offsets, h_row,      mask = mask) # h
    tl.store(e  + offsets, DWf_row,    mask = mask) # DW * f
    tl.store(g  + offsets, DW_dfg_row, mask = mask) # DW * df * g
pass


def swiglu_DWf_DW_dfg_kernel(DW, e, g):
    batch_seq_len, hd = e.shape
    n_elements = e.numel()
    grid = lambda meta: (triton.cdiv(n_elements, meta['BLOCK_SIZE']),)
    _DWf_DW_dfg_kernel[grid](DW, e, g, n_elements, BLOCK_SIZE = 1024,)
    return DW, e, g # h, DW * f, DW * df * g
pass
```

### Differentiate the gate

:::{admonition} Question
:class: question

The gate passes through an activation before it multiplies the up projection. If one gate value changes slightly, how much does the matching output change?
:::

#### Cut the tensor into pieces of 1,024

`LoRA_MLP.forward()` calls `swiglu_fg_kernel(e, g)`. This is an ordinary Python function that prepares the output and launches the Triton kernel.

```python
# swiglu.py — swiglu_fg_kernel()
# e and g: (1, 5, 11008) in bfloat16.
def swiglu_fg_kernel(e, g):
    batch, seq_len, hd = e.shape
    # 1 * 5 * 11008 = 55040
    n_elements = e.numel()
    # e and g are still needed,
    # so h gets memory of its own.
    h = torch.empty((batch, seq_len, hd), dtype = e.dtype, device = "cuda")
    # 55040 / 1024 = 53.75,
    # rounded up to 54 programs.
    grid = lambda meta: (triton.cdiv(n_elements, meta['BLOCK_SIZE']),)
    _fg_kernel[grid](e, g, h, n_elements, BLOCK_SIZE = 1024,)
    return h
```

The grid is one number, 54, so the kernel runs as 54 programs that differ only in their program ID. The size of a program is fixed at 1024 elements. It has no connection with the width of a row.

**Token 0's features end at element 11007, in the middle of program 10. Is that a problem?** No. Program 10 handles the last features of token 0 and the first features of token 1, and Section 1.1 showed that no feature affects another. {doc}`rms_layernorm.py <rms_layernorm>` can't divide its work in this way. It has to add up a whole row, so each of its programs must hold one.

#### 1.1 Compute the output

Follow program 53, the last one. The values on the right use the feature from Section 1.3.

```python
# swiglu.py — _fg_kernel(), program 53
def _fg_kernel(e, g, h, n_elements, BLOCK_SIZE : tl.constexpr,):
    # 53
    block_idx = tl.program_id(0)
    # 53 * 1024 = 54272,
    # so elements 54272 to 55295.
    offsets = block_idx*BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    # The tensor ends at 55039.
    # True for the first 768 only.
    mask = offsets < n_elements

    # Read 1,024 values from each input,
    # as 32-bit numbers.
    e_row = tl.load(e + offsets, mask = mask, other = 0).to(tl.float32)
    g_row = tl.load(g + offsets, mask = mask, other = 0).to(tl.float32)

    # f = e * sigmoid(e)
    # https://github.com/openai/triton/issues/241 exp MUST be done in f32
    # or else Triton crashes
    # 1 / (1 + exp(-1)) = 0.731
    f_row = e_row / (1 + tl.exp(-e_row))
    # h = f * g
    # 0.731 * 2 = 1.462
    h_row = f_row * g_row

    # Write 768 results.
    # The other 256 have nowhere to go.
    tl.store(h + offsets, h_row, mask = mask)
```

The tensors in memory are in 16 bits. `.to(tl.float32)` converts the values as they are loaded, and `tl.store()` converts the results back to the format of `h`. The 32-bit values exist only while the program runs. The source comment gives the reason for converting. Triton crashed when it was asked for an exponential in 16 bits.

**Why does this kernel need `h` when the backward kernel allocates nothing?** The backward pass still needs $e$ and $g$, so neither of them can be overwritten yet.

### Reuse the memory

:::{admonition} Question
:class: question

The backward pass has three results to return, each as large as its inputs. How can it return them without allocating anything?
:::

#### 1.2–1.3 and 2.1 Compute all three results and write them over the inputs

`LoRA_MLP.backward()` has flattened its tensors to $(5,11008)$ and computed $dh$, which the code calls `DW`. It passes all three to the second function.

```python
# swiglu.py — swiglu_DWf_DW_dfg_kernel()
# DW holds dh. DW, e and g: (5, 11008).
def swiglu_DWf_DW_dfg_kernel(DW, e, g):
    batch_seq_len, hd = e.shape
    n_elements = e.numel()
    grid = lambda meta: (triton.cdiv(n_elements, meta['BLOCK_SIZE']),)
    # No torch.empty() here.
    # The kernel gets three tensors.
    _DWf_DW_dfg_kernel[grid](DW, e, g, n_elements, BLOCK_SIZE = 1024,)
    # The same three tensors, with new contents.
    return DW, e, g # h, DW * f, DW * df * g
```

```python
# swiglu.py — _DWf_DW_dfg_kernel()
# One feature with D = 0.5, e = 1 and g = 2.
def _DWf_DW_dfg_kernel(DW, e, g, n_elements, BLOCK_SIZE : tl.constexpr,):
    block_idx = tl.program_id(0)
    offsets = block_idx*BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements

    # Read all three inputs before
    # anything is written.
    DW_row = tl.load(DW + offsets, mask = mask, other = 0).to(tl.float32)
    e_row  = tl.load(e  + offsets, mask = mask, other = 0).to(tl.float32)
    g_row  = tl.load(g  + offsets, mask = mask, other = 0).to(tl.float32)

    # sigma = 0.731
    se_row = 1 / (1 + tl.exp(-e_row))
    # f = 1 * 0.731 = 0.731
    f_row = e_row * se_row
    # h = f * g
    # 0.731 * 2 = 1.462
    h_row = f_row * g_row
    # df = se * (1 - f) + f
    # DW_f = DW * f
    # 0.5 * 0.731 = 0.366
    DWf_row = DW_row * f_row
    # DW_dfg = DW * df * g
    # DW_dfg = DW * (se * (1 - f) + f) * g
    # DW_dfg = DW * (se*(g - h) + h)
    # 0.5 * (0.731 * (2 - 1.462) + 1.462) = 0.928
    DW_dfg_row = DW_row * (se_row*(g_row - h_row) + h_row)

    # DW: 0.5 -> 1.462
    tl.store(DW + offsets, h_row,      mask = mask) # h
    # e: 1 -> 0.366
    tl.store(e  + offsets, DWf_row,    mask = mask) # DW * f
    # g: 2 -> 0.928
    tl.store(g  + offsets, DW_dfg_row, mask = mask) # DW * df * g
```

The three comment lines that begin with `DW_dfg` belong to the source. They are Section 1.3 written one step to a line. The next commit removed several comments like these.

**Could one program overwrite a value that another program still has to read?** Each element belongs to exactly one program, and that program finishes its three loads before its first store. No other program ever reads those addresses.

**What would ordinary PyTorch operations do?** Each multiplication would create a new tensor of 55,040 values, and all three inputs would have to stay alive until the last one had finished.

Execution returns to `LoRA_MLP.backward()`, which gives the three tensors new names. {doc}`fast_lora.py <fast_lora>` continues from there.

**Do later versions differ?** The release of 19 January 2024 dropped the 32-bit conversion of `e` in the backward kernel. A [fix on 28 January](https://github.com/unslothai/unsloth/commit/e2bbd3819) put it back. The version in this course already has it.

#### Check by running

Both kernels at commit `808211931` ran unchanged on a CPU, with Triton's interpreter, against PyTorch's `silu(e) * g` differentiated by autograd.

| Shape | Elements | Largest difference in $h$, $dg$ and $de$ |
| --- | --- | --- |
| $(1,5,11008)$, P's shape | 55040, in 54 programs | $9.5\times10^{-7}$ |
| $(2,3,7)$ | 42, one program, mostly masked | $1.2\times10^{-7}$ |
| $(1,1,1)$ | 1 | $1.2\times10^{-10}$ |

The feature of Section 1.3, with $D=0.5$, $e=1$ and $g=2$, gave $h=1.4621$, $dg=0.3655$ and $de=0.9277$. The kernel returned them in the memory of $D$, $e$ and $g$, in that order, as Section 2.1 says.

These runs were in 32 bits, because Triton's interpreter doesn't round `bfloat16` as a GPU does (see {doc}`the norm chapter <rms_layernorm>`). **In `bfloat16`, does the kernel give Hugging Face's numbers?** Triton 2.1.0, the version of January 2024, compiled `_fg_kernel` for an A100 with `e` and `g` in `bfloat16` and `BLOCK_SIZE = 1024`. Each thread converts its 8 values of `e` and 8 of `g` to `float32` (16 `cvt.f32.bf16`), computes $e/(1+\exp(-e))$ and the product in `float32`, and rounds each of its 8 results once (8 `cvt.rn.bf16.f32`). The exponential compiles to `ex2.approx.f32`, an approximate power of two.

Hugging Face rounds twice, because its module applies SiLU as an operation of its own.

```python
# transformers/models/llama/modeling_llama.py, version 4.36.2 — LlamaMLP.forward()
# act_fn(...) returns bfloat16: the first rounding. The product is the second.
down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
```

Written out in PyTorch on $(1,5,11008)$ inputs, the kernel's order (one rounding) and Hugging Face's (two) differed in 15,250 of 55,040 values, each by one step of `bfloat16`. Against `float64`, the mean error was $4.5\times10^{-4}$ for one rounding and $6.3\times10^{-4}$ for two. The written-out order uses PyTorch's exact exponential, so this describes the kernel's rounding, not its output bit for bit.

Both kernels were then run from their own source in `bfloat16`, in the emulator that {doc}`the norm chapter <rms_layernorm>` describes, which rounds as a GPU does.

| On $(1,5,11008)$ in `bfloat16` | Differs from Hugging Face | Average error, Unsloth | Average error, Hugging Face |
| --- | --- | --- | --- |
| $h$ | 15,278 of 55,040 | 0.14% | 0.20% |
| $dg$ | 15,171 of 55,040 | 0.14% | 0.19% |
| $de$ | 14,118 of 55,040 | 0.14% | 0.19% |

The error is measured against 64-bit arithmetic, as a share of the average size of a value. The gradients follow the same pattern as the output: one rounding in place of two.
