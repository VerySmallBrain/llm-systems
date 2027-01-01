# transcendental.py: exp, sin and square root

:::{admonition} Overview
:class: overview

- Qwen3 needs four functions that are not additions or multiplications: $e^x$ in softmax and SiLU, $\sin$ and $\cos$ for the rotary table, and $\frac{1}{\sqrt x}$ in every RMSNorm.
- tinygrad keeps only three of them as operations, `EXP2`, `SIN` and `SQRT`, and writes the rest with these.
- CUDA's C has a function for each of the three, so tinygrad writes its name. A CPU's C has none for `EXP2` and `SIN`, so the compiler replaces each one with additions, multiplications and a few tricks with the bits of a float.
- The chapter ends with a full trace of four exponentials, among them the $-\infty$ of a masked score, and with a comparison against 64-bit results.
:::

Source file: [codegen/decomp/transcendental.py](https://github.com/tinygrad/tinygrad/blob/v0.15.0/tinygrad/codegen/decomp/transcendental.py), 294 lines.

The {doc}`Qwen3 chapter <qwen3>` runs nano-vLLM's model through the compiler, and the C it prints is mostly sums and products. That leaves a gap. A processor can add and multiply, but nothing in the earlier chapters says where $e^x$ comes from. On a CPU, tinygrad writes it itself. This chapter follows the three functions that Qwen3 needs, in the order a Qwen3 layer meets them: the square root in the first norm, the sine in the rotary table and the exponential in softmax.

A **transcendental function** is one that can't be written with a finite number of additions, multiplications and divisions. $e^x$, $\sin x$ and $\log x$ are examples. $\sqrt x$ isn't one, strictly speaking, but it is handled in the same file for the same reason: C has no plain operator for it.

## Write every function with three operations

:::{admonition} Question
:class: question

Qwen3 uses `exp()`, `sin()`, `cos()`, `rsqrt()`, `sigmoid()` and `silu()`. How many of these does the compiler have to know about?
:::

### 1.1 Change the base of the exponential

tinygrad has no operation for $e^x$. It has one for $2^x$, called `EXP2`, because the bits of a float already store a power of two. The two are related by

$$
e^x=2^{x\log_2e}=2^{x/\ln 2},\qquad \frac{1}{\ln2}=1.4426950\ldots
$$

So $e^x$ is a multiplication followed by `EXP2`. For $x=1$, the multiplication gives $1.4426950$, and $2^{1.4426950}=2.7182817$, which is $e$ in 32-bit arithmetic.

### 1.2 Turn a cosine into a sine

$$
\cos x=\sin\!\left(\frac\pi2-x\right)
$$

So `cos()` is a subtraction followed by `SIN`, and there is no `COS`.

### 1.3 Build the rest from these

| Tensor method | Written as | Operations |
|---|---|---|
| `exp(x)` | $2^{x/\ln2}$ | `MUL`, `EXP2` |
| `cos(x)` | $\sin(\frac\pi2-x)$ | `ADD`, `SIN` |
| `rsqrt(x)` | $1/\sqrt x$ | `SQRT`, `RECIP` |
| `sigmoid(x)` | $1/(1+2^{-x/\ln2})$ | `MUL`, `EXP2`, `ADD`, `RECIP` |
| `silu(x)` | $x\cdot\text{sigmoid}(x)$ | the above, and `MUL` |
| `log(x)` | $\log_2x\cdot\ln2$ | `LOG2`, `MUL` |

In Qwen3, every exponential, sine, cosine and reciprocal square root therefore reaches the compiler as one of three operations: `EXP2`, `SIN` or `SQRT`. `LOG2` appears only in the loss, which {doc}`Qwen3: one training step <qwen3_training>` adds.

For the five-token prefill of {doc}`the Qwen3 chapter <qwen3>`'s small model, these are the tensors that reach the three operations.

| Operation | Where | Input | Its values |
|---|---|---|---|
| `SIN` | `cos()` and `sin()` of the rotary table, once when the model is built | the angles $p\,\theta_i$, $(64,8)$ | 0 to 63 |
| `EXP2` | softmax, in each layer | the scores, $(4,5,5)$ | at most 0 once the row's largest score is subtracted, and $-\infty$ where the causal mask hides a key |
| `EXP2` | SiLU, in each layer | the gate, $(5,96)$ | either sign |
| `SQRT` | each norm | the mean square plus $\epsilon$: $(5,1)$ for the two norms of a layer, $(5,4,1)$ and $(5,2,1)$ for the query and key heads | above 0 |

Each output has the shape of its input. The sums that follow, over the keys in softmax and over the features in a norm, are ordinary additions.

## Replace an operation the device doesn't have

:::{admonition} Question
:class: question

CUDA has `exp2()`, `sin()` and `sqrt()`. C on a CPU has `__builtin_sqrtf()` but no plain instruction for the other two. What does the compiler write when the device has no instruction?
:::

### 2.1 Ask the renderer what it can write

Each renderer has a table from operation to text, `code_for_op`. If an operation is missing from the table, the compiler must replace it with operations that are in the table, before any text is written. This replacement is called a **decomposition**. It is one more {doc}`graph rewrite <rewrite>`, run after {doc}`the lowering passes <lowering>` and before {doc}`the renderer <cstyle>`.

| Operation | CUDA | C on a CPU |
|---|---|---|
| `EXP2` | `exp2(x)` | replaced |
| `SIN` | `sin(x)` | replaced |
| `LOG2` | `log2(x)` | replaced |
| `SQRT` | `sqrt(x)` | `__builtin_sqrtf(x)` |

So the same Qwen3 layer gives different kernels on the two devices. On a GPU, the exponential stays one call, `exp2(x)`. On a CPU, it becomes about 40 operations for each value: a dozen for the polynomial, and the rest for the split, the bits and the checks.

**One call is not always one instruction.** tinygrad stops at the name of the function, and NVIDIA's compiler goes on from there. Each function was compiled alone for an RTX 4090 (`sm_89`) with NVRTC, and the PTX instructions between the load of $x$ and the store of the result were counted.

| In the CUDA C | PTX instructions | What they are |
|---|---|---|
| `exp2(x)` | 1 | `ex2.approx.f32` |
| `sqrt(x)` | 1 | `sqrt.rn.f32` |
| `log2(x)` | 43 | the exponent taken from the bits, and a polynomial |
| `sin(x)` | 105 | the angle reduced, a slower reduction for large angles, and a polynomial |

So a sine is replaced by simpler operations on a GPU too. NVIDIA's compiler does it instead of tinygrad, and in the same way as Section 2.5: a quick reduction for ordinary angles and a slower one in integers for large ones. It counts quarter turns, $\frac{2}{\pi}x$, where tinygrad counts half turns.

### 2.2 Split $2^x$ into a whole power and a small power

$x$ can be anything, but a polynomial is only accurate on a short interval. So the exponent is split into a whole number $q$ and a remainder $s$:

$$
q=\operatorname{round}(x),\qquad s=x-q,\qquad -\tfrac12\le s\le\tfrac12,\qquad 2^x=2^q\cdot2^s.
$$

With $x=1.4426950$ from Section 1.1, $q=1$ and $s=0.4426950$.

### 2.3 Approximate the small power with a polynomial

On $[-\frac12,\frac12]$, $2^s$ is close to a polynomial of degree 6:

$$
2^s\approx1+0.6931472\,s+0.2402264\,s^2+0.0555035\,s^3+0.0096184\,s^4+0.0013393\,s^5+0.0001536\,s^6.
$$

The second coefficient is $\ln2$ and the third is close to $\frac{(\ln2)^2}{2}$, the start of the Taylor series. The others are adjusted so that the largest error over the whole interval is small, not the error near 0. For $s=0.4426950$ the polynomial gives $1.3591409$, and $2^{0.4426950}=1.3591409$.

### 2.4 Multiply by $2^q$ without multiplying

A 32-bit float is stored as a sign, 8 bits of exponent and 23 bits of fraction. Its value is $1.\text{fraction}\times2^{\text{exponent}-127}$. A float that is exactly $2^q$ therefore has a fraction of 0 and an exponent of $q+127$. Its bits are the integer

$$
(q+127)\ll23,
$$

and reading those bits as a float gives $2^q$ without any arithmetic. For $q=1$ that is $128\ll23$, the float $2.0$. So $e^1=1.3591409\times2=2.7182817$.

The code builds $2^q$ in two halves, $2^{\lfloor q/2\rfloor}\cdot2^{q-\lfloor q/2\rfloor}$. Each half stays in range when $q$ is near the edge of what 8 bits of exponent can hold.

### 2.5 Reduce the angle of a sine

A sine repeats, so the angle can be brought close to 0 first. tinygrad subtracts a whole number $q$ of half turns:

$$
q=\operatorname{round}\!\left(\frac x\pi\right),\qquad r=x-q\pi,\qquad \sin x=(-1)^q\sin r.
$$

For $x=2$: $q=1$, $r=2-\pi=-1.1415927$, and an odd polynomial on $[-\frac\pi2,\frac\pi2]$ gives $\sin r=-0.9092975$. $q$ is odd, so the sign flips, and $\sin2=0.9092975$.

$\pi$ has more digits than a float can hold, so $q\pi$ can't be subtracted in one step. It is subtracted in four pieces, each of them a float, from the largest to the smallest. Above $|x|=30$, even that loses too much, and a slower method with integer arithmetic takes over. Qwen3's rotary table reaches it: its angles are $p\,\theta_i$ for positions $p$ up to 40,959, and for Qwen3-0.6B, whose base is 1,000,000, 46% of the table's angles are above 30.

### 2.6 Rewrite a square root only when asked

No device here lacks a square root, so `SQRT` is normally left alone. It is replaced only when `TRANSCENDENTAL=2` forces every decomposition, and then it becomes

$$
\sqrt d=2^{\frac12\log_2d}.
$$

That is two of the functions above, and it is less accurate than the hardware's square root. In the check below it was wrong by up to 3 parts in $10^7$, where the hardware's was 0.6.

## Source code and implementation

### Write every function with three operations

:::{admonition} Question
:class: question

Qwen3 uses `exp()`, `sin()`, `cos()`, `rsqrt()`, `sigmoid()` and `silu()`. How many of these does the compiler have to know about?
:::

#### 1.1–1.3 Build the functions from `EXP2`, `SIN` and `SQRT`

The Tensor methods are defined once, for tensors and graphs alike, in `mixin/elementwise.py`. Each returns ordinary operations.

```python
# mixin/elementwise.py — exp()
# 1/math.log(2) = 1.4426950216293335 in 32 bits. Then 2 to that power.
return self.cast(least_upper_dtype(self.dtype, dtypes.float32)).mul(1/math.log(2)).exp2().cast(self.dtype)
```

```python
# mixin/elementwise.py — cos()
return ((math.pi/2)-self.cast(least_upper_dtype(self.dtype, dtypes.float32))).sin().cast(self.dtype)
```

```python
# mixin/elementwise.py — rsqrt(), which RMSNorm calls
return self.sqrt().reciprocal()
```

```python
# mixin/elementwise.py — sigmoid(), which silu() multiplies by x
return (1 + (self * (-1/math.log(2))).exp2()).reciprocal()
```

`exp()` and `cos()` first convert a 16-bit input to 32 bits. The function is computed in 32 bits and converted back. So the exponentials of softmax are evaluated in `float32` even in a `bfloat16` model.

**`sigmoid()` doesn't convert, so SiLU doesn't either.** There is no `cast()` in its line. With a 16-bit $x$, the constant $-\frac1{\ln2}$ is rounded to 16 bits first, to $-1.4453125$ where it should be $-1.4426950$. The product with $x$ is rounded again, and so are the sum, the reciprocal and the final product with $x$. An error in the exponent grows with $|x|$, as the table at the end of this chapter shows for 32 bits, and 16 bits leave much less room.

All 33,410 `bfloat16` values from $-12$ to 12 were put through SiLU on a CPU and compared with the exact result rounded once to `bfloat16`.

| | Different from the rounded exact value | Largest relative error |
|---|---|---|
| tinygrad, `x.silu()` in `bfloat16` | 1,160 | 6.0% at $x=-11.8125$ |
| PyTorch, `F.silu(x)` in `bfloat16` | 0 | 0 |
| tinygrad, `x.float().silu().cast(dtypes.bfloat16)` | 0 | 0 |

At $x=-4$ the exact value is $-0.0719448$. The nearest `bfloat16` is $-0.0717773$, which PyTorch gives, and tinygrad gives $-0.0712891$. nano-vLLM calls `F.silu()`, so a `bfloat16` Qwen3 in tinygrad needs the conversion in the last row to match it. {doc}`The Qwen3 chapter <qwen3>` runs the model that way.

:::{admonition} Bug
:class: bug

**Missing conversion to 32 bits.** In tinygrad v0.15.0, `sigmoid()` calculates its exponential in the type of its input. With a `bfloat16` or `float16` input, that means a rounded exponent. `silu()`, `tanh()` and `quick_gelu()` are built on `sigmoid()`, so they have it too. Nothing warns about it.

```python
# mixin/elementwise.py
# exp(): x is converted to 32 bits before EXP2.
return self.cast(least_upper_dtype(self.dtype, dtypes.float32)).mul(1/math.log(2)).exp2().cast(self.dtype)
# sigmoid(): no conversion before EXP2.
return (1 + (self * (-1/math.log(2))).exp2()).reciprocal()
```

**When it shows:** most for negative inputs. At $x=-11.8125$, SiLU in `bfloat16` returns $-0.0000825$ where $-0.0000877$ is right, an error of 6.0%. Values that far down are close to 0, so the model hardly notices. In the two-layer Qwen3 of {doc}`the next comparison <qwen3>`, the mean error of the logits is 0.0332 with the bug and 0.0323 without it, and the next token is the same at all five positions.

**Fix in your own code:** `x.float().silu().cast(x.dtype)`. All 33,410 values are then right. In tinygrad itself, the cast of `exp()` in `sigmoid()` brings the largest error down from 6.0% to 0.8%. The rest is the last product of SiLU, which is still rounded on its own.

**How sure is this?** The numbers are certain, because every value was tested. That it is a bug and not a choice is a judgement: `exp()` and `cos()` convert, `sigmoid()` doesn't, and no comment gives a reason. tinygrad's tests of single functions in 16 bits include `exp()` and `cos()`, but not `sigmoid()`. Versions after v0.15.0 were not checked.

Found by Claude.
:::

### Replace an operation the device doesn't have

:::{admonition} Question
:class: question

CUDA has `exp2()`, `sin()` and `sqrt()`. C on a CPU has `__builtin_sqrtf()` but no plain instruction for the other two. What does the compiler write when the device has no instruction?
:::

#### 2.1 Ask the renderer what it can write

The C renderer starts from the table that all C-like languages share and removes four entries.

```python
# renderer/cstyle.py — ClangRenderer
code_for_op = {**({k:v for k,v in CStyleLanguage.code_for_op.items() if k not in [Ops.EXP2, Ops.SIN, Ops.LOG2, Ops.RECIP]}),
               Ops.SQRT: lambda x,dtype: f"__builtin_sqrt({x})" if dtype == dtypes.float64 else f"__builtin_sqrtf({x})",
```

The lowering step passes the keys of that table to the decompositions. An operation that isn't a key gets a pattern that replaces it.

```python
# codegen/__init__.py — the late decompositions
supported_ops = tuple(ren.code_for_op.keys())
# ...
pm_decomp = pm_decomp+\
  get_late_rewrite_patterns(supported_ops, bool(DISABLE_FAST_IDIV))+\
  get_transcendental_patterns(supported_ops, TRANSCENDENTAL>=2)
```

```python
# codegen/decomp/transcendental.py — get_transcendental_patterns()
for op,f in ((Ops.EXP2, xexp2), (Ops.LOG2, xlog2), (Ops.SIN, xsin)):
  if op not in ops or force_transcendental:
    pat += [(UPat(op, dtype=TRANSCENDENTAL_DTYPES, src=(UPat.var("d"),)), f),
# ...
# rewrite SQRT to exp2(log2(d) * 0.5), log2 gives the nan for d < 0
if Ops.SQRT not in ops or force_transcendental: pat.append((UPat(Ops.SQRT, src=UPat.var("d")), lambda d: (d.log2()*0.5).exp2()))
```

`RECIP` is removed from the C table too, but it isn't in this file. A pattern in `get_late_rewrite_patterns()` turns it into a division, `1/x`.

**`xexp2()` doesn't calculate anything.** Like {doc}`the gradient rules <gradient>`, it receives a node `d` and returns a graph of new nodes built from `d`. That graph then goes through the same renderer as everything else.

#### 2.2–2.4 Compute $2^x$

```python
# codegen/decomp/transcendental.py — xexp2()
# q = round(d), rounding halves away from 0.
q = rintk(x)
# s = d - round(d)
s = x - q
# ...
else: u = polyN(s, [0.1535920892e-3, 0.1339262701e-2, 0.9618384764e-2, 0.5550347269e-1, 0.2402264476e+0, 0.6931471825e+0, 1.0])
u = ldexp2k(u, q) # u*2^q
upper, lower = {dtypes.float64: (1024, -2000), dtypes.float32: (128, -150), dtypes.float16: (23, -22)}[d.dtype]
# Replace x >= upper with +inf
u = (d >= upper).where(d.const_like(math.inf), u)
# Replace x < lower with zero.
u = (d<lower).where(d.const_like(0.0), u)
```

`polyN()` evaluates the polynomial from the highest coefficient down: $((0.0001536\,s+0.0013393)\,s+\ldots)\,s+1$. This is Horner's method, six multiplications and six additions.

The bit trick of Section 2.4 is two helpers.

```python
# codegen/decomp/transcendental.py — pow2if() and ldexp2k()
# (q + 127) << 23, read as a float. 127 is the exponent bias and 23 the fraction bits.
return shl(q + exponent_bias(float_dtype), mantissa_bits(float_dtype)).bitcast(float_dtype)
# ...
return (d * pow2if(shr(e, 1), d.dtype)) * pow2if(e - shr(e, 1), d.dtype)
```

This is the C that tinygrad writes for `Tensor([0.5, 1.0, 2.0, -3.0]).exp()` on a CPU, for the second value, where $x=1$. `alu6` is $x/\ln2$, `alu10` is it after the checks for infinity and "not a number", `cast1` is $q$ and `alu29` is $s$.

```c
float alu6 = (val2[1]*1.4426950216293335f);
// ...
float alu11 = ((alu10<0.0f)?-0.5f:0.5f);
int cast1 = ((int)((alu10+alu11)));
int alu25 = (cast1>>1);
float alu29 = (alu10-((float)(cast1)));
float alu34 = (((alu6<128.0f)==0)?((float)(__builtin_inff())):(((((((((((((0.00015359208919107914f*alu29)+0.0013392627006396651f)*alu29)+0.009618384763598442f)*alu29)+0.055503472685813904f)*alu29)+0.24022644758224487f)*alu29)+0.6931471824645996f)*alu29)+1.0f)*__builtin_bit_cast(float, (int)(((alu25+127)<<23)))*__builtin_bit_cast(float, (int)((((cast1-alu25)+127)<<23)))));
```

Every step of Sections 2.2 to 2.4 is there: the multiplication by $1/\ln2$, rounding by adding $\pm0.5$ and truncating, the remainder, the polynomial and the two halves of $2^q$ built from bits with `<<23`. The output was $2.7182817$.

#### 2.5 Reduce the angle of a sine

```python
# codegen/decomp/transcendental.py — cody_waite_reduction(), for 32 bits
# q counts half turns: round(d / pi).
m_1_pi = 0.318309886183790671537767526745028724
quadrant = rintk(d * m_1_pi -qdh) if d.dtype == dtypes.float64 else rintk(d * m_1_pi)
# pi in four pieces, from the largest. Each piece is exact as a float.
d = q * -3.1414794921875 + x
d = q * -0.00011315941810607910156 + d
d = q * -1.9841872589410058936e-09 + d
d = q * -1.2154201256553420762e-10 + d
```

The function's own comment says that it reduces "modulo pi/2". The code multiplies by $1/\pi$ and subtracts multiples of $\pi$, so $q$ counts half turns, as in Section 2.5. The sign is then taken from the lowest bit of $q$.

```python
# codegen/decomp/transcendental.py — sin_poly_small()
r = sin_poly(d)
# q odd: sin(x) = -sin(x - q pi)
return r * _ifand(q, 1).where(r.const_like(-1), r.const_like(1))
```

```python
# codegen/decomp/transcendental.py — xsin()
# Payne Hanek Reduction assumes abs(x) >= pi/4, so for smaller values, use cody_waite_reduction.
r_small, q_small = cody_waite_reduction(x_abs)
result = (x_abs<switch_over).where(sin_poly_small(r_small, q_small), sin_poly_large(r, q))
```

`switch_over` is 30. Both reductions are built and `where()` picks one, so a CPU kernel with a sine contains both. In Qwen3 that is only the kernel that fills the rotary table, and it runs once, when the model is built. The table is stored, as {doc}`the Qwen3 chapter <qwen3>` explains, so no layer computes a sine.

## Full trace: four exponentials

These are the values of every step of $e^x$ in 32 bits, for two ordinary inputs and two extreme ones. The steps were repeated one at a time in NumPy, and the last row is equal to what tinygrad returns.

| Step | $x=1$ | $x=-3$ | $x=-\infty$ | $x=100$ |
|---|---|---|---|---|
| $d=x/\ln2$ | 1.442695 | −4.328085 | $-\infty$ | 144.2695 |
| $d$, with $\pm\infty$ and NaN set to 0 | 1.442695 | −4.328085 | **0** | 144.2695 |
| $q=\operatorname{round}(d)$ | 1 | −4 | 0 | 144 |
| $s=d-q$ | 0.4426950 | −0.3280850 | 0 | 0.2695007 |
| polynomial $2^s$ | 1.3591409 | 0.7965932 | 1 | 1.2053906 |
| halves of $q$ | $0+1$ | $-2-2$ | $0+0$ | $72+72$ |
| $2^{72}$ and so on, from bits | $1$ and $2$ | $0.25$ and $0.25$ | $1$ and $1$ | $4.72\times10^{21}$, twice |
| product | 2.7182817 | 0.0497871 | 1 | $+\infty$ |
| $d\ge128$: use $+\infty$ | 2.7182817 | 0.0497871 | 1 | $+\infty$ |
| $d<-150$: use 0 | 2.7182817 | 0.0497871 | **0** | $+\infty$ |
| Result | 2.7182817 | 0.0497871 | 0 | $+\infty$ |

### Edge case: a masked score

The third column happens in every attention layer. The causal mask writes $-\infty$ for the tokens that come later, and softmax must turn that into exactly 0.

The polynomial can't do this. $-\infty$ has no nearest whole number, and $-\infty-(-\infty)$ is "not a number". So the input is replaced by 0 first, and the calculation in the middle runs on that 0 and gives 1. That is a wrong value on purpose. The last comparisons look at the original $d$, find that it is below −150, and put the 0 in its place.

All columns go through the same instructions. There is no jump for the special cases, so eight values of a vector, or the threads of a GPU, can stay in step even when one of them is $-\infty$.

### Edge case: a power that doesn't fit

For $x=100$ the true answer, $2.7\times10^{43}$, is above the largest float. Built in one step, $2^{144}$ would need the exponent $144+127=271$. Eight bits end at 255, so the extra bit would land in the sign, and the pattern would read as $-2^{-112}$, a tiny negative number. Each half, $2^{72}$, fits. Their product overflows in the multiplication, and a processor handles that correctly: it returns $+\infty$.

## Check by running

On a CPU, tinygrad's results were compared with 64-bit NumPy on evenly spaced inputs.

| Function | Inputs | Largest error | NumPy's own 32-bit error |
|---|---|---|---|
| $e^x$ | 200,001 values in $[-10,10]$ | $5.1\times10^{-7}$ of the value | |
| $e^x$ | 200,001 values in $[-80,80]$ | $3.7\times10^{-6}$ of the value | |
| $\sin x$ | 400,001 values in $[-29.9,29.9]$ | $7.0\times10^{-7}$ | $6.8\times10^{-8}$ |
| $\sin x$ | 400,001 values in $[30,40960]$ | $1.5\times10^{-7}$ | $6.8\times10^{-8}$ |
| $\sqrt x$ | 200,001 values in $[0.001,10^4]$ | $6.0\times10^{-8}$ of the value | |
| $\sqrt x$, forced with `TRANSCENDENTAL=2` | the same | $3.8\times10^{-7}$ of the value | |

A 32-bit float has a relative spacing of $1.2\times10^{-7}$. The exponential grows less accurate for large $|x|$ because $x/\ln2$ is rounded to 32 bits before the power is taken, and an error in the exponent becomes an error in the result that is $|x|$ times larger. The sine is about ten times less accurate than NumPy's. For the rotary table and softmax, this is below the rounding of the `bfloat16` weights.

## What this chapter leaves out

`xlog2()` works the same way as `xexp2()`, in reverse: it reads the exponent from the bits and approximates the logarithm of the fraction. `payne_hanek_reduction()`, the method for large angles, multiplies by $\frac1\pi$ written out to 192 bits in integer arithmetic. Neither is explained here.
