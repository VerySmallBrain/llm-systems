# Qwen3: nano-vLLM's model through the compiler

:::{admonition} Overview
:class: overview

- Qwen3 is written again in tinygrad, class by class, with nano-vLLM's names. On the same weights, both give the same logits.
- nano-vLLM's authors decided where each kernel begins and ends. tinygrad works it out: 18 kernels for one layer.
- Most of its choices are good. One is not, and it makes a layer almost three times slower on a CPU.
:::

Source files: nano-vLLM's [models/qwen3.py](https://github.com/GeeeekExplorer/nano-vllm/blob/main/nanovllm/models/qwen3.py), which {doc}`the nano-vLLM course <../nano-vllm/qwen3>` explains, and [qwen3_tinygrad.py](https://github.com/VerySmallBrain/llm-systems/blob/main/gpu-compilers/source/qwen3_tinygrad.py), written for this chapter and printed at the end.

The other chapters follow one product. This one gives the compiler a whole decoder layer and looks at what comes out.

## The same model

:::{admonition} Question
:class: question

Can nano-vLLM's model be written for this compiler without changing what it calculates?
:::

Yes, and most lines stay the same. This is attention in tinygrad:

```python
# qwen3_tinygrad.py — Qwen3Attention.__call__(), with Qwen3-0.6B's shapes
def __call__(self, positions, hidden_states):
  # (N, 1024) to (N, 4096)
  qkv = self.qkv_proj(hidden_states)
  # (N, 2048), (N, 1024) and (N, 1024)
  q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
  # (N, 16, 128), (N, 8, 128) and (N, 8, 128)
  q = q.view(-1, self.num_heads, self.head_dim)
  k = k.view(-1, self.num_kv_heads, self.head_dim)
  v = v.view(-1, self.num_kv_heads, self.head_dim)
  q, k = self.q_norm(q), self.k_norm(k)
  q, k = self.rotary_emb(positions, q, k)
  # (N, 16, 128)
  o = self.attn(q, k, v)
  # (N, 1024)
  return self.o_proj(o.flatten(1, -1))
```

Three things had to change.

| nano-vLLM | Here | Why |
|---|---|---|
| `flash_attn_varlen_func()` | ordinary tensor operations | FlashAttention is a finished kernel for NVIDIA GPUs. A compiler needs to see the calculation. |
| Parallel linear layers | one `Linear` | One GPU, so nothing is split |
| `block_tables`, `context_lens` | a list of cache slots | One sequence, so each position's slot can be given directly |

### FlashAttention, written out

{doc}`attention.py <../nano-vllm/attention>` treats FlashAttention as a black box. Without it, the {doc}`formulas from the Qwen3 chapter <../nano-vllm/qwen3>` have to be written as code.

```python
# qwen3_tinygrad.py — flash_attn(), for a prefill of N tokens
def flash_attn(q, k, v, scale, causal):
  # 16 query heads and 8 key heads: each key head serves 2 query heads.
  repeat = q.shape[1] // k.shape[1]
  # (N, 8, 128) to (N, 16, 128), then heads first: (16, N, 128)
  k, v = [t.repeat_interleave(repeat, dim=1).transpose(0, 1) for t in (k, v)]
  # (16, N, 128) @ (16, 128, N) = (16, N, N), one score for each query and key
  scores = q.transpose(0, 1) @ k.transpose(1, 2) * scale
  # A query may only see keys at its own position or before it.
  if causal: scores = (Tensor.arange(k.shape[1]) <= Tensor.arange(q.shape[0]).unsqueeze(1)).where(scores, -float("inf"))
  # (16, N, N) @ (16, N, 128), then tokens first again: (N, 16, 128)
  return (scores.softmax(-1) @ v).transpose(0, 1)
```

### Do both give the same numbers?

nano-vLLM's own classes were run on a CPU next to this version, with the same random weights. The layers had Qwen3-0.6B's real shapes. To save time there were two layers, not 28, and a vocabulary of 2,048 tokens. `triton` and `flash_attn` need a GPU, so nano-vLLM got plain PyTorch replacements for those two.

| Test, with five tokens | Result |
|---|---|
| Largest logit | 610.9 |
| Largest difference between the two versions | 0.0005 |
| Same next token | at all five positions |
| Prefill of 3 tokens and 2 decode steps, against one pass | largest difference 0 in tinygrad |

0.0005 out of 611 is the rounding error of 32-bit numbers. The last row tests the KV cache: a decode step reads keys and values from their slots and gets the same logits as calculating everything again.

### The first comparison failed

In the first run, nano-vLLM used 32-bit weights, and its logits were wrong by up to 189. The cause is in {doc}`layernorm.py <../nano-vllm/layernorm>`:

```python
# nano-vLLM, layers/layernorm.py — RMSNorm.rms_forward()
x = x.float()
var = x.pow(2).mean(dim=-1, keepdim=True)
x.mul_(torch.rsqrt(var + self.eps))
```

`x.float()` makes a copy only if `x` has another type. With 32-bit weights it returns the same tensor, and `mul_()` then changes it in place. The caller still holds that tensor as `residual`, so the residual is normalised too.

| Type of `x` | `residual` before | `residual` after the norm |
|---|---|---|
| bfloat16 | 1, 2, 3 | 1, 2, 3 |
| float32 | 1, 2, 3 | 0.46, 0.93, 1.39 |

Qwen3 is published in bfloat16, so nano-vLLM doesn't meet this problem in normal use. The results in the table above come from 64-bit weights, where `x.float()` also makes a copy.

The tinygrad version can't make this mistake. `x * ...` {doc}`creates a new node <uop>`, and `residual` still names the old one.

## Where a layer is cut

:::{admonition} Question
:class: question

nano-vLLM calls a separate function for most steps, and each of them starts its own work on the GPU. Nobody told tinygrad where to cut. Where does it cut, and why there?
:::

These are the 18 kernels of one middle layer during prefill, in order.

| Kernel | Calculates | nano-vLLM |
|---|---|---|
| 1 | hidden + residual, then $\frac{1}{\text{RMS}}$ of each token | `add_rms_forward()` |
| 2 | (hidden + residual) × $\frac{1}{\text{RMS}}$ × weight | the same call |
| 3 | the packed projection | `qkv_proj` |
| 4 | the rows of the rotary table for these positions | `cos_sin_cache[positions]` |
| 5, 6 | $\frac{1}{\text{RMS}}$ of each query head, then of each key head | `q_norm`, `k_norm` |
| 7, 8 | queries, normalised and rotated, one half of each head's output features | `q_norm`, `rotary_emb` |
| 9, 10 | the same for keys | `k_norm`, `rotary_emb` |
| 11 | scores: dot product, scale and mask | FlashAttention |
| 12, 13 | the largest score of a row, then $\frac{1}{\text{sum}}$ of the exponentials | FlashAttention |
| 14 | weights × values, added up | FlashAttention |
| 15 | output projection + hidden + residual | `o_proj`, and the addition from the next norm |
| 16 | $\frac{1}{\text{RMS}}$ of each token | `post_attention_layernorm` |
| 17 | norm and the packed gate and up projection | the norm, `gate_up_proj` |
| 18 | SiLU, gate × up, down projection | `SiluAndMul`, `down_proj` |

Every cut follows from the two rules in {doc}`rangeify.py <rangeify>`. A result is stored if it is used more than once *and* calculating it again would repeat a sum or read more than three arrays.

- **Kernels 1, 5, 6 and 16 are sums used many times.** One $\frac{1}{\text{RMS}}$ belongs to a whole token or head. This is {doc}`Trace 2 <trace_staged>` again. Kernel 4 is a sum too, because tinygrad first writes a table lookup as one.
- **Softmax needs three passes over a row.** The maximum is known only at the end of the first, and the sum at the end of the second.
- **Kernels 7 to 10 read four arrays each:** the projection, $\frac{1}{\text{RMS}}$, the norm's weight and the rotary table. Each query meets many keys, so their results are stored.
- **The two norms are cut differently.** The normalised input of the first projection would read four arrays: hidden, residual, $\frac{1}{\text{RMS}}$ and the weight. That is more than three, so kernel 2 stores it. Before the second projection, kernel 15 has already added hidden and residual. Three arrays are left, so the norm goes *inside* kernel 17.

### Three things that are never stored

The C below comes from a smaller model, because its numbers are easier to read: 5 tokens, 4 query heads, 2 key heads and 6 output features for each head. These are lines from kernel 11.

```c
int alu2 = ((Lidx1*3)+Lidx0_1+(Lidx2*12));
int alu3 = (((Lidx1>>1)*3)+Lidx0_1+(Lidx3*6));
float alu9 = ((Lidx2<Lidx3)?((float)(-__builtin_inff())):((*(buf0+0))*0.40824830532073975f));
```

`Lidx1` is the query head, `Lidx2` the query's position and `Lidx3` the key's position.

- **The repeated key heads.** `repeat_interleave()` asks for a copy of each key head. It became `Lidx1>>1`: query head $h$ reads key head $h//2$. That is the formula $g(h)$ from the Qwen3 chapter. The compiler found it by {doc}`pushing the index through the repeat <indexing>`.
- **The causal mask.** The program compares two ranges of positions. It became one comparison, `Lidx2<Lidx3`, and no table of zeros and ones exists.
- **The scaled scores.** $\frac{1}{\sqrt6}\approx0.408$ is multiplied in the same line.

**The same behaviour can surprise you.** nano-vLLM calculates its table of cosines and sines once. In tinygrad, a tensor made only from `arange()` and constants doesn't belong to a device, and `realize()` doesn't store it. Without another step, kernel 11 would calculate every cosine and sine again for every pair of tokens. The result is correct, and very slow. `.clone()` puts the table into memory, and tinygrad's own language model code does the same.

## The boundary it misses

:::{admonition} Question
:class: question

Joining steps into one kernel saves memory. When does it cost time?
:::

Kernel 18 joins three steps: SiLU, the product with `up`, and the down projection. This is its inner loop, shortened:

```c
// Simplified from kernel 18
for (int out = 0; out < 24; out++) {
  float total = 0;
  for (int f = 0; f < 40; f++) {
    float gate = gate_up[f], up = gate_up[40 + f];
    total += gate / (1 + exp(-gate)) * up * W[out*40 + f];
  }
}
```

`gate / (1 + exp(-gate)) * up` doesn't depend on `out`. It is still calculated again for each output, because it is inside that loop.

The rule explains why. The product is used by many outputs, so it is a candidate for storing. But it contains no sum, and it reads only one array. The compiler concludes that it is cheap. It counts arrays and sums, and it doesn't count an exponential as expensive.

In Qwen3-0.6B the down projection has 3,072 input features and 1,024 output features. For each token, the exponential is calculated $3{,}072\times1{,}024=3{,}145{,}728$ times, where 3,072 would do.

One call stores the product and ends the kernel there:

```python
return self.down_proj((gate.silu() * up).contiguous())
```

| One layer, 64 tokens, Qwen3-0.6B's shapes | As written | With `.contiguous()` |
|---|---|---|
| SiLU, product and down projection | 296.5 ms | 1.1 + 18.7 ms |
| Whole layer | 428.9 ms | 151.4 ms |
| Result | | identical |

These times are from one CPU with tinygrad's default optimisations. A GPU will give other numbers.

The authors know about this. tinygrad's own language model code has the same `.contiguous()` in the same place, with a comment that the need for it should go away. Softmax has a smaller version of the problem: kernel 14 calculates each exponential again for every output feature of the values. Storing the attention weights brings it from 10.7 to 2.3 ms.

nano-vLLM doesn't have this problem. `F.linear` can only read numbers from memory, so `SiluAndMul` has to return a finished tensor. That is exactly the cut that is missing here. A boundary between two library calls looks like a limitation, and in this case it is the faster design.

## The version without classes

:::{admonition} Question
:class: question

George Hotz wrote Qwen3-0.6B directly in UOps for his course. What is left of the model when there are no modules, no layers and no library?
:::

[qwen3.uir](https://gist.github.com/geohot/8a91117a3c01d83893266affeee4e073) is one text file of about 130 lines. It is written in the same format as the graphs in this book. The docstring of tinygrad v0.15.0's `parse_uir()` says that it reads hand-written UIR like studentgrad's, the compiler that the course's students write, but it doesn't read qwen3.uir as published. The file names four operations that tinygrad v0.15.0 doesn't have, `reciprocal`, `floordiv`, `floormod` and `assert`, where tinygrad has `recip` and `mod`, and its `url=` argument doesn't parse. With those changed, the file parsed into 292 nodes, but compiling the graph stopped at a shape assertion in tinygrad's `prepare.py`. The file was written for studentgrad, not for tinygrad. It has no licence, so it isn't copied here. The comparison below was made by reading the file, at the gist's revision c3f3814, and not by running it.

| | nano-vLLM | This chapter | qwen3.uir |
|---|---|---|---|
| QKV weight | $(4096,1024)$ for each layer | the same | $(28,1024,32,2,64)$ for all layers |
| Layers | a list of modules | a loop in Python | one range of 28 in the graph |
| Residual | passed along with the hidden state | the same | one array, updated by each layer |
| Cosine and sine | from a table | from a table | calculated when needed |
| $\frac{1}{\sqrt x}$ | `torch.rsqrt()` | square root, then division | Heron's method, 24 steps |
| Scale $\frac{1}{\sqrt{128}}$ | an argument of FlashAttention | multiplies the scores | part of the query and key norm |
| Shared key heads | inside FlashAttention | `h >> 1` | $h//2$ |
| Mask | inside FlashAttention | compare positions, use $-\infty$ | compare positions, use $-87$ |
| Next token | sampled | not included | the largest logit |

Two differences are worth a closer look.

**Layers become a loop.** In both Python versions the graph contains every layer, one after another. In qwen3.uir, the weights of all layers are stacked, and the layer number is simply one more index. The graph contains one layer and a range of 28.

**The weight has the heads as an axis.** nano-vLLM's row $r$ belongs to head $h$, half $p$ and pair $i$:

$$
r=128h+64p+i
$$

The 32 heads are 16 for queries, 8 for keys and 8 for values. The two halves are the two parts that {doc}`rotary embedding <../nano-vllm/rotary_embedding>` combines, so $p$ and $i$ say which numbers rotate together. Choosing a query, key or value is now an index, not a split.

You have already seen this layout. The weight $W$ of this book has 3 input features and 4 heads (Q, Q, K, V) with 2 output features each. As $(3,4,2,1)$, its column is $j=2h+p$. The number that every chapter followed, $Y_{1,5}=8$, is token 1, head 2 and half 1: the second half of a key.

## What this chapter leaves out

The tinygrad version has no batches of several sequences, prefix caching, tensor parallelism or sampler. It was run with random weights. That is enough to compare two programs, but it doesn't produce text.

## Complete source code

```{literalinclude} source/qwen3_tinygrad.py
:language: python
```
