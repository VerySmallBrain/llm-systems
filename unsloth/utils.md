# utils.py: 4-bit weights and kernel sizes

:::{admonition} Overview
:class: overview

- Each frozen weight is stored as a 4-bit choice between 16 levels, with one scale for every 64 values.
- The scales are compressed as well, so a weight costs about 4.13 bits per value instead of 16.
- `fast_dequantize()` expands one matrix to 16 bits just before it is used, and the copy is then thrown away.
:::

Source file: [kernels/utils.py](https://github.com/unslothai/unsloth/blob/808211931/unsloth/kernels/utils.py).

Every decoder layer has seven projection weights, and all of them are frozen. The model reads them on every pass and never changes them. That makes them good candidates for a smaller format, because the rounding happens once, when they are first stored, and never builds up.

The chapter uses the query projection of one layer, whose weight has shape $(4096,4096)$ and therefore $16777216$ values.

## Store a frozen weight in 4 bits

:::{admonition} Question
:class: question

Four bits can represent only 16 different values. How can they stand in for the 16777216 values of a query projection?
:::

### 1.1 Choose the nearest of 16 levels

The format is called **NF4**. It has 16 fixed levels, $c_0$ to $c_{15}$, between $-1$ and $1$. These are the values of `get_4bit_type('nf4')` in bitsandbytes 0.41.3, rounded to three decimal places.

$$
\begin{array}{rrrr}
-1,&-0.696,&-0.525,&-0.395,\\
-0.284,&-0.185,&-0.091,&0,\\
0.080,&0.161,&0.246,&0.338,\\
0.441,&0.563,&0.723,&1.
\end{array}
$$

Each weight is replaced by the index of its nearest level, a number from 0 to 15 that fits in 4 bits.

**Why aren't the levels evenly spaced?** Most trained weights lie close to zero and few are large. The levels follow that pattern. Near zero they are about 0.09 apart, and at the ends the gap is about 0.3. The weights that occur most often are rounded the least.

### 1.2 Give every 64 values their own scale

Real weights don't run from $-1$ to $1$. The values are therefore taken 64 at a time. Let $m$ denote the largest absolute value in one block and $w$ one weight in that block. Dividing by $m$ brings every weight of the block into range, and the nearest level is then chosen.

$$
k=\underset{j\in\{0,\ldots,15\}}{\arg\min}\ \left|\frac{w}{m}-c_j\right|
$$

Only the index $k$ and the block's scale $m$ are stored. Expanding the weight looks up the level and multiplies by the scale again.

$$
\hat w=m\,c_k.
$$

To see it in full, shrink a block to four values. The largest absolute value is $m=0.052$.

| Weight $w$ | $w/m$ | Index $k$ | Level $c_k$ | Restored $\hat w$ |
| --- | --- | --- | --- | --- |
| $0.031$ | $0.596$ | $13$ | $0.563$ | $0.0293$ |
| $-0.052$ | $-1$ | $0$ | $-1$ | $-0.0520$ |
| $0.008$ | $0.154$ | $9$ | $0.161$ | $0.0084$ |
| $0.047$ | $0.904$ | $15$ | $1$ | $0.0520$ |

**Which 64 weights share a block?** Neighbours in memory. PyTorch stores the matrix output by input, one row after another, so a block is 64 consecutive inputs of one output. A row of `q_proj` has 4096 inputs and holds 64 blocks. A row of `down_proj` has 11008 and holds 172. Both divide evenly, so no block here crosses from one row into the next.

**Why not use one scale for the whole matrix?** A single unusually large weight would set $m$ for all 16777216 values. Everything else would be squeezed towards zero and share a few levels. With blocks of 64, an outlier affects only its 63 neighbours.

### 1.3 Compress the scales too

A 32-bit scale for every 64 weights adds half a bit to each weight, an eighth of the size of the weights themselves. **Double quantisation** stores the scales in 8 bits as well.

First, the average of all the scales, $\mu$, is subtracted. The differences are then taken 256 at a time. Each group gets its own 32-bit scale $M$, and each difference becomes an index $q$ into a table $C$ of 256 values.

$$
\hat m=M\,C_q+\mu.
$$

**What is in the table $C$?** bitsandbytes builds it once with `create_dynamic_map()`. It has 256 values, from $-0.993$ to $1$, and they are packed closely around 0. The steps next to 0 are $5.5\times10^{-7}$ and the steps near the ends are about $0.014$. Most scales are close to the average $\mu$, so most differences are small, and the table spends its precision on them. On the matrix measured at the end of this chapter, a scale comes back with an average error of 0.16%.

Expanding a weight therefore takes two steps, in this order.

$$
q\longrightarrow\hat m,\qquad (k,\hat m)\longrightarrow\hat w.
$$

### 1.4 Count the bytes

For the $(4096,4096)$ query projection, the stored parts are

| Part | Entries | Bytes |
| --- | --- | --- |
| 4-bit indices, two per byte | $16777216$ | $8388608$ |
| 8-bit scales, one per 64 weights | $262144$ | $262144$ |
| 32-bit scales of the scales, one per 256 blocks | $1024$ | $4096$ |

That is $8654848$ bytes, or $4.13$ bits for each weight. In 16 bits the same matrix takes $33554432$.

Two small parts are left out of the table: the table $C$ itself, 256 values in 32 bits, which is 1,024 bytes, and the average $\mu$, 4 bytes. They don't change the 4.13.

**Where do these sizes come from?** From `quantize_4bit()` in bitsandbytes 0.41.3, which the weights pass through when Transformers loads the model. Its `blocksize` defaults to 64. Transformers 4.36 creates each 4-bit layer with `compress_statistics = quantization_config.bnb_4bit_use_double_quant`, and {doc}`llama.py <llama>` sets that to `True`. The compression step then reads

```python
# bitsandbytes/functional.py, version 0.41.3, quantize_4bit()
if compress_statistics:
    # mu, the average of all the scales.
    offset = absmax.mean()
    absmax -= offset
    # The differences, 256 at a time, in 8 bits.
    qabsmax, state2 = quantize_blockwise(absmax, blocksize=256)
```

**Is there a gradient to derive?** Not for the 4-bit weights. They are frozen, so nothing is differentiated with respect to $k$, $m$ or $q$. The backward pass only multiplies by the expanded matrix again, as {doc}`fast_lora.py <fast_lora>` shows, so the rounding affects the gradients exactly as it affects the outputs: through $\hat w$ in place of $w$.

One layer's seven projections hold $4\times4096\times4096+3\times4096\times11008=202375168$ weights. Across 32 layers, the 4-bit indices take 3.02 GiB. The same weights in 16 bits take 12.06 GiB.

## Launch a kernel of the right size

:::{admonition} Question
:class: question

Unsloth's kernels work on rows of different lengths. How many elements should one Triton program handle?
:::

### 2.1 Round a row up to a power of two

{doc}`attention.py <../nano-vllm/attention>` introduces Triton programs. A kernel is launched as a grid of them, and each works on a fixed number of elements, `BLOCK_SIZE`, which must be a power of two. When one program handles a row of length $n$, the smallest block that fits is

$$
\texttt{BLOCK\_SIZE}=2^{\lceil\log_2 n\rceil}.
$$

For Llama's vocabulary, $n=32000$ and the block is $2^{15}=32768$. The last $32768-32000=768$ positions have no data, and the kernel covers them with a mask.

## Source code and implementation

```python
import triton
MAX_FUSED_SIZE = 65536 # 2**16 Solves https://github.com/unslothai/unsloth/issues/7
next_power_of_2 = triton.next_power_of_2

def calculate_settings(n):
    BLOCK_SIZE = next_power_of_2(n)
    # CUDA only supports 65536 - 2^16 threads per block
    if BLOCK_SIZE > MAX_FUSED_SIZE:
        raise RuntimeError(f"Cannot launch Triton kernel since n = {n} exceeds "\
                           f"the maximum CUDA blocksize = {MAX_FUSED_SIZE}.")
    num_warps = 4
    if   BLOCK_SIZE >= 32768: num_warps = 32
    elif BLOCK_SIZE >=  8192: num_warps = 16
    elif BLOCK_SIZE >=  2048: num_warps = 8
    return BLOCK_SIZE, num_warps
pass


import bitsandbytes as bnb
get_ptr = bnb.functional.get_ptr
import ctypes
import torch
cdequantize_blockwise_fp32     = bnb.functional.lib.cdequantize_blockwise_fp32
cdequantize_blockwise_fp16_nf4 = bnb.functional.lib.cdequantize_blockwise_fp16_nf4
cdequantize_blockwise_bf16_nf4 = bnb.functional.lib.cdequantize_blockwise_bf16_nf4

def QUANT_STATE(W):
    return getattr(W, "quant_state", None)
pass

def fast_dequantize(W, quant_state = None, out = None):
    if quant_state is None: return W
    if type(quant_state) is not list:
        # New quant_state as a class
        # https://github.com/TimDettmers/bitsandbytes/pull/763/files
        absmax     = quant_state.absmax
        shape      = quant_state.shape
        dtype      = quant_state.dtype
        blocksize  = quant_state.blocksize
        offset     = quant_state.offset
        state2     = quant_state.state2
        absmax2    = state2.absmax
        code2      = state2.code
        blocksize2 = state2.blocksize
    else:
        # Old quant_state as a list of lists
        absmax, shape, dtype, blocksize, compressed_stats, _, _ = quant_state
        offset, state2 = compressed_stats
        absmax2, code2, blocksize2, _, _, _, _ = state2
    pass

    # Create weight matrix
    if out is None:
        out = torch.empty(shape, dtype = dtype, device = "cuda")
    else:
        assert(out.shape == shape)
        assert(out.dtype == dtype)

    # NF4 dequantization of statistics
    n_elements_absmax = absmax.numel()
    out_absmax = torch.empty(n_elements_absmax, dtype = torch.float32, device = "cuda")

    # Do dequantization
    ptr_out_absmax = get_ptr(out_absmax)
    cdequantize_blockwise_fp32(
        get_ptr(code2), get_ptr(absmax), get_ptr(absmax2), ptr_out_absmax,
        ctypes.c_int(blocksize2), ctypes.c_int(n_elements_absmax)
    )
    out_absmax += offset

    fx = cdequantize_blockwise_fp16_nf4 if dtype == torch.float16 else \
         cdequantize_blockwise_bf16_nf4
    fx(get_ptr(None), get_ptr(W), ptr_out_absmax, get_ptr(out),
       ctypes.c_int(blocksize), ctypes.c_int(out.numel()))

    # Careful returning transposed data
    is_transposed = (True if W.shape[0] == 1 else False)
    return out.t() if is_transposed else out
pass
```

### Store a frozen weight in 4 bits

:::{admonition} Question
:class: question

Four bits can represent only 16 different values. How can they stand in for the 16777216 values of a query projection?
:::

#### Find the quantisation state

bitsandbytes keeps two things for each 4-bit weight. The parameter's own data is a tensor of bytes. Everything needed to expand it is attached to the same parameter as `quant_state`.

```python
# Illustration: q_proj in one layer
W = layer.self_attn.q_proj.base_layer.weight
# Two weights in each byte:
# 16777216 / 2 = 8388608.
W.shape                   # (8388608, 1), dtype uint8
W.quant_state.shape       # (4096, 4096)
W.quant_state.blocksize   # 64
# Set by post_patch() in llama.py.
W.quant_state.dtype       # torch.bfloat16
```

**Which half of a byte belongs to which weight?** The earlier weight is in the high four bits and the later one in the low four. bitsandbytes' rounding kernel writes `packed_4bit |= dQuantizeNF4(...) << 4` for the first and leaves the shift out for the second. The four weights of Section 1.2 have the indices 13, 0, 9 and 15, which are `d`, `0`, `9` and `f` in hexadecimal, so they are stored as the two bytes `0xd0` and `0x9f`.

**The stored tensor has lost its shape.** Nothing in `W.shape` says that this is a $(4096,4096)$ matrix. That is why Unsloth passes the weight and its state around together, as `W` and `W_quant`.

```python
# utils.py — QUANT_STATE()
def QUANT_STATE(W):
    # A 4-bit weight has this attribute.
    # An ordinary one doesn't.
    return getattr(W, "quant_state", None)
```

For an ordinary weight the result is `None`. `fast_dequantize()` tests for that on its first line and returns the weight unchanged, so the rest of the code can treat 4-bit and 16-bit models in the same way.

**Where does the rounding itself happen?** Not in this file. bitsandbytes does it once, when a 16-bit weight is first moved to the GPU. Checkpoints with `bnb-4bit` in their name have been through this already and are stored in 4 bits, which makes them quicker to download.

#### Read the parts of the state

`matmul_lora()` asks for the expanded query weight with `fast_dequantize(W.t(), W_quant)`. The function takes four steps. It reads the state, allocates the result, expands the scales and expands the weights.

```python
# utils.py — fast_dequantize()
# W: (1, 8388608) in uint8,
# because the caller transposed it.
def fast_dequantize(W, quant_state = None, out = None):
    # A 16-bit weight would return here.
    if quant_state is None: return W
    if type(quant_state) is not list:
        # The index q of each scale:
        # 262,144 bytes.
        absmax     = quant_state.absmax
        # (4096, 4096)
        shape      = quant_state.shape
        # torch.bfloat16
        dtype      = quant_state.dtype
        # 64 weights share a scale.
        blocksize  = quant_state.blocksize
        # mu, the average scale.
        offset     = quant_state.offset
        state2     = quant_state.state2
        # M, 1,024 scales of the scales,
        # in 32 bits.
        absmax2    = state2.absmax
        # C, the table of 256 values.
        code2      = state2.code
        # 256 scales share one M.
        blocksize2 = state2.blocksize
    else:
        # ... the same values from a list,
        # for older versions

    # Create weight matrix
    # The caller gave no out,
    # so allocate 32 MiB.
    if out is None:
        out = torch.empty(shape, dtype = dtype, device = "cuda")
```

Nothing has been expanded yet. The function now holds the quantities of Sections 1.1 to 1.3 under bitsandbytes' names.

#### 1.3 Expand the scales first

```python
# utils.py — fast_dequantize(), continued
# NF4 dequantization of statistics
# 16777216 / 64 = 262144
n_elements_absmax = absmax.numel()
# The restored scales, 1 MiB in 32 bits.
out_absmax = torch.empty(n_elements_absmax, dtype = torch.float32, device = "cuda")

# Do dequantization
ptr_out_absmax = get_ptr(out_absmax)
# M * C[q] for every scale.
cdequantize_blockwise_fp32(
    get_ptr(code2), get_ptr(absmax), get_ptr(absmax2), ptr_out_absmax,
    ctypes.c_int(blocksize2), ctypes.c_int(n_elements_absmax)
)
# Put the average back: M * C[q] + mu.
out_absmax += offset
```

`cdequantize_blockwise_fp32` is a compiled function inside bitsandbytes. It takes memory addresses and lengths, not PyTorch tensors. `get_ptr()` supplies the address of a tensor's data, and `ctypes.c_int()` converts a Python integer. The function returns nothing. It writes the scales into `out_absmax`.

bitsandbytes would normally make these calls itself. Calling them directly skips its Python layer and lets Unsloth choose the output format.

#### 1.1–1.2 Expand the weights

```python
# utils.py — fast_dequantize(), continued
# dtype is bfloat16,
# so take the second function.
fx = cdequantize_blockwise_fp16_nf4 if dtype == torch.float16 else \
     cdequantize_blockwise_bf16_nf4
# Level c[k] times its block's scale,
# written into out.
fx(get_ptr(None), get_ptr(W), ptr_out_absmax, get_ptr(out),
   ctypes.c_int(blocksize), ctypes.c_int(out.numel()))
```

`out` now holds the $(4096,4096)$ matrix in `bfloat16`. The restored scales were needed only for this call, and `out_absmax` is released when the function returns.

**What if `dtype` is `torch.float32`?** `from_pretrained()` accepts it, but there are only two functions to choose from here, and both write 16-bit values. The `else` branch writes 2-byte numbers into a tensor that expects 4 bytes each. They fill only the first half of its memory, and the second half keeps whatever was there before. So the weights are wrong, and nothing raises an error. Running Unsloth's code with bitsandbytes' kernels and `dtype = torch.float32` showed it: the loss of the same five tokens changed from one run to the next, and in some runs it was NaN. In 4 bits, use one of the two 16-bit formats.

:::{admonition} Bug
:class: bug

**Wrong weights, with no warning.** They appear when a 4-bit model is loaded in 32 bits.

**What goes wrong, and when.** It happens with `load_in_4bit = True` and `dtype = torch.float32`, which `from_pretrained()` accepts. `fast_dequantize()` allocates 4 bytes for each weight and then calls a bitsandbytes function that writes 2. Half of the matrix is misread, and the other half is whatever was in memory before. In four runs on the same five tokens, the loss was 4.93, 4.85, NaN and NaN. `bfloat16` and `float16` are not affected.

**The lines at fault.** They are [lines 85–86](https://github.com/unslothai/unsloth/blob/808211931/unsloth/kernels/utils.py#L85-L86) of `kernels/utils.py`, in `fast_dequantize()`. Everything that isn't `float16` is treated as `bfloat16`.

```python
fx = cdequantize_blockwise_fp16_nf4 if dtype == torch.float16 else \
     cdequantize_blockwise_bf16_nf4
```

**The fix.** bitsandbytes also has a function that writes 32-bit values. Load it at the top of the file, beside the other two, and choose it.

```python
cdequantize_blockwise_fp32_nf4 = bnb.functional.lib.cdequantize_blockwise_fp32_nf4

fx = cdequantize_blockwise_fp16_nf4 if dtype == torch.float16 else \
     cdequantize_blockwise_fp32_nf4 if dtype == torch.float32 else \
     cdequantize_blockwise_bf16_nf4
```

**How sure.** Sure. Unsloth's own code ran with bitsandbytes' own 4-bit kernels, compiled for a CPU. With the fix, the loss was 4.8717 every time, and every adapter's gradient agreed with 64-bit maths to about one part in a million. The current version of Unsloth chooses between the same three functions. It was not run on a GPU, where the leftover memory would hold different values and the loss would be wrong in a different way.

Found by Claude.
:::

#### Transpose without transposing

**The last line returns either `out` or `out.t()`. How does it decide?**

```python
# utils.py — fast_dequantize(), continued
# Careful returning transposed data
# W.shape[0] is 1, so the caller passed W.t().
is_transposed = (True if W.shape[0] == 1 else False)
# A view with its strides exchanged. No copy.
return out.t() if is_transposed else out
```

A 4-bit weight is a column of bytes with shape $(8388608,1)$. Transposing it gives $(1,8388608)$. That rearranges nothing useful, because the bytes aren't laid out as a matrix. Unsloth uses the shape as a message. If the first dimension is 1, the caller must have asked for the transpose.

| The caller passes | Shape | It gets back |
| --- | --- | --- |
| `W` | $(8388608,1)$ | The stored matrix, output by input |
| `W.t()` | $(1,8388608)$ | Its transpose, input by output |

For an ordinary weight, `W.t()` really does transpose the matrix, and the first line of the function returns it as it is. **The same call therefore works for both kinds of weight.** {doc}`fast_lora.py <fast_lora>` relies on this in both directions.

#### Throw the copy away

**If every weight is expanded to 16 bits, where is the saving?** Only one expanded matrix is alive at a time. The largest, for the gate, takes 86 MiB. The function that asked for it multiplies once and deletes it.

```python
# fast_lora.py — matmul_lora()
W = fast_dequantize(W.t(), W_quant)
# ... multiply
# The 4-bit weight stays in the layer.
if W_quant is not None: del W
```

The cost is that the work is repeated. In one training step, each of a layer's seven weights is expanded once in the first forward pass, once when {doc}`checkpointing <llama>` runs the layer again, and once in the backward pass. That makes $7\times3=21$ expansions per layer and $21\times32=672$ for the model.

### Launch a kernel of the right size

:::{admonition} Question
:class: question

Unsloth's kernels work on rows of different lengths. How many elements should one Triton program handle?
:::

#### 2.1 Round a row up to a power of two

Three of the four kernel files call this function before they launch anything. Follow the call from the loss, where a row is Llama's vocabulary.

```python
# utils.py — calculate_settings(), n = 32000
def calculate_settings(n):
    # 32768
    BLOCK_SIZE = next_power_of_2(n)
    # CUDA only supports 65536 - 2^16 threads per block
    # 32768 > 65536 is false. Keep going.
    if BLOCK_SIZE > MAX_FUSED_SIZE:
        raise RuntimeError(f"Cannot launch Triton kernel since n = {n} exceeds "\
                           f"the maximum CUDA blocksize = {MAX_FUSED_SIZE}.")
    num_warps = 4
    # 32768 >= 32768, so 32 warps.
    # The other tests are skipped.
    if   BLOCK_SIZE >= 32768: num_warps = 32
    elif BLOCK_SIZE >=  8192: num_warps = 16
    elif BLOCK_SIZE >=  2048: num_warps = 8
    return BLOCK_SIZE, num_warps
```

A **warp** is a group of 32 GPU threads that run together. Longer rows are given more warps, so that each thread's share stays reasonable.

| One row of | $n$ | Block | Warps |
| --- | --- | --- | --- |
| {doc}`One attention head <rope_embedding>` | $128$ | $128$ | $4$ |
| {doc}`Hidden features <rms_layernorm>` | $4096$ | $4096$ | $8$ |
| {doc}`Llama's vocabulary <cross_entropy_loss>` | $32000$ | $32768$ | $32$ |
| Qwen3's vocabulary | $151936$ | $262144$ | Error |

**Is 65536 the number of threads?** The comment in the source says so, and it isn't. `BLOCK_SIZE` counts the elements that one Triton program works on, and `num_warps` sets its threads: 32 warps are $32\times32=1024$ threads, which is the most that CUDA allows in one block. With 32768 elements each thread has 32 of them. 65536 isn't Triton's own limit either. Triton 2.1.0, the version of the time, accepts up to 131072 elements. It is the limit that Unsloth chose, and the same line links the issue it was chosen for. Qwen3's block of 262144 would be too large for Triton as well.

Qwen3's vocabulary is over the limit of 65536. {doc}`cross_entropy_loss.py <cross_entropy_loss>` tests for this before launching anything and falls back to PyTorch. The fourth kernel file, {doc}`swiglu.py <swiglu>`, never needs a whole row and always uses 1024.

#### Check by running

bitsandbytes' rounding and expansion are CUDA kernels, and there was no GPU. Their source, from version 0.41.3, was compiled for the CPU unchanged, with each GPU thread run as a small thread of its own. It was applied to a $(4096,4096)$ matrix of random weights with a standard deviation of 0.02, with the settings that Unsloth asks for. Unsloth's own `fast_dequantize()` then expanded the result.

| Quantity | Chapter | bitsandbytes' kernels |
| --- | --- | --- |
| Indices for the four-value block of Section 1.2 | $13,\ 0,\ 9,\ 15$ | $13,\ 0,\ 9,\ 15$ |
| Scales, one per 64 weights | $262144$ | $262144$ |
| Scales of the scales, one per 256 blocks | $1024$ | $1024$ |
| Bytes, without $C$ and $\mu$ | $8654848$ | $8654848$ |
| Bits per weight | $4.13$ | $4.127$ |
| Gaps between levels near zero, and at the two ends | about 0.09, about 0.3 | 0.08 to 0.091, 0.304 and 0.277 |

| Each index is the nearest of the 16 levels | Yes | In all but 1 of 1,048,576 other weights, one that lay halfway between two levels |
| The 16-bit result is the 32-bit result rounded once | – | Yes, for all $16777216$ weights |

On that matrix, the average size of the rounding error was 9.1% of the average size of a weight, in `bfloat16`, `float16` and `float32` alike. That includes the 8-bit rounding of the scales and the rounding of the result to 16 bits, both of which are small beside the 4-bit step. The figure depends on the weights: trained weights aren't exactly normal.

An earlier version of this check rebuilt the format in PyTorch from this chapter's own description, so it could confirm the chapter's arithmetic and not that bitsandbytes does the same. The kernels' own answers agree with it in every row above.
