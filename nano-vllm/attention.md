# attention.py: causal attention and KV-cache storage

:::{admonition} Overview
:class: overview

- Earlier tokens never see later ones, so their keys and values can be stored and reused.
- Prefill, prefill with a cached prefix and decode differ in how many keys each query can see.
- A sequence position maps to a physical slot, and a Triton kernel copies each token's keys and values there.
:::

Source file: [layers/attention.py](https://github.com/GeeeekExplorer/nano-vllm/blob/main/nanovllm/layers/attention.py).

Adding a token to a causal transformer leaves earlier representations unchanged because earlier tokens cannot attend to it. Each decoder layer can therefore reuse the keys and values it computed for those positions.

**Why cache keys and values but discard queries?** Each query determines the output at its own position. Later queries need the earlier keys to compute attention weights and the earlier values to form weighted sums.

## Determine which keys and values each query needs

:::{admonition} Question
:class: question

How can a layer compute attention for new tokens without processing the preceding tokens again?
:::

### 1.1 Distinguish query length from key length

For a sequence with $c$ cached tokens and $n$ newly scheduled tokens, the layer computes queries, keys and values for the new tokens. Including the cached keys and values gives

$$
N_q=n,\qquad N_k=N_v=c+n.
$$

For one query head of dimension $d$ and its corresponding key and value head, the attention calculation has dimensions

$$
\underbrace{Q}_{n\times d}\underbrace{K^\top}_{d\times(c+n)}
\longrightarrow
\underbrace{S}_{n\times(c+n)},\qquad
\underbrace{A}_{n\times(c+n)}\underbrace{V}_{(c+n)\times d}
=\underbrace{O}_{n\times d}.
$$

$S$ contains the query–key scores and $A$ the weights after scaling, causal masking and softmax. The number of keys determines how many positions each query can compare. The number of queries determines how many output vectors the layer returns.

Sequence lengths count positions independently of head counts. On each GPU, groups of $h_q/h_{kv}$ query heads share one of the $h_{kv}/P$ key and value heads, where $h_q$ and $h_{kv}$ are the model’s head counts and $P$ is the number of GPUs. Each of the $h_q/P$ query heads computes its own weights.

### 1.2 Distinguish ordinary prefill, cached-prefix prefill and decode

During **ordinary prefill**, $c=0$. The score matrix is square. Query $i$ can attend to positions $0$ through $i$, including itself.

During **cached-prefix prefill**, $c>0$. The first new query is already at position $c$ within its sequence. Consequently the causal condition for new query $i$ and key position $j$ is

$$
0\leq j\leq c+i,\qquad 0\leq i<n.
$$

The first row can use the entire prefix and the first new key. Each subsequent row gains one more key.

During **decode**, the token sampled on the previous pass is now the input. Its query can attend to all $c+1$ positions, including itself. Each layer therefore writes this token’s key and value before reading the cache. The model uses the resulting representation to predict the next token.

## Store keys and values in the KV cache

:::{admonition} Question
:class: question

How does the layer find a token’s vectors in the current batch and write them to a location it can retrieve in a later pass?
:::

### 2.1 Map a sequence position to a physical cache slot

**The KV cache is GPU-local.** All GPUs use the same block IDs and slot numbers for a token. Each GPU writes the vectors for its own KV heads into its own memory. The GPUs compute attention independently. The row-parallel output projection then combines their partial results.

Dividing the cache into blocks lets the engine extend a sequence using any available physical block. Its block table $T$ lists physical blocks in sequence order.

For a block size of 256 tokens, dividing position $p$ by 256 identifies the logical block. The remainder gives the position within it. The physical slot is therefore

$$
s(p)=256\,T\!\left[\left\lfloor p/256\right\rfloor\right]+(p\bmod 256).
$$

The batch row $r$ identifies which token the layer is processing now. Its sequence position $p$ determines causal order. Its physical slot $s(p)$ identifies where its keys and values reside. Reordering the batch can change the first index while leaving the other two unchanged.

### 2.2 Locate the elements of a token within each tensor

Each token supplies $D=h_{kv}d/P$ key elements and an equal number of value elements on this GPU. Within either tensor, head $h$ and feature $f$ correspond to element $j=hd+f$ of the token.

For each input tensor $X$ (keys or values), $\sigma_X$ counts the elements from the start of one token’s row to the start of the next on the same GPU. Assuming the heads and features within a row are contiguous, the kernel copies element $j$ of batch row $r$ using offsets relative to the respective tensor pointers.

$$
\underbrace{r\sigma_X+j}_{\text{input offset}}
\quad\longrightarrow\quad
\underbrace{s(p)D+j}_{\text{cache offset}},
\qquad 0\leq j<D.
$$

A contiguous input has $\sigma_X=D=h_{kv}d/P$. A key or value view into a contiguous packed QKV projection has $\sigma_X=(h_q+2h_{kv})d/P$. In either case, consecutive physical slots in each cache are $D$ elements apart.

## Source code and implementation

```python
import torch
from torch import nn
import triton
import triton.language as tl

from flash_attn import flash_attn_varlen_func, flash_attn_with_kvcache
from nanovllm.utils.context import get_context

@triton.jit
def store_kvcache_kernel(
    key_ptr,
    key_stride,
    value_ptr,
    value_stride,
    k_cache_ptr,
    v_cache_ptr,
    slot_mapping_ptr,
    D: tl.constexpr,
):
    idx = tl.program_id(0)
    slot = tl.load(slot_mapping_ptr + idx)
    if slot == -1: return
    key_offsets = idx * key_stride + tl.arange(0, D)
    value_offsets = idx * value_stride + tl.arange(0, D)
    key = tl.load(key_ptr + key_offsets)
    value = tl.load(value_ptr + value_offsets)
    cache_offsets = slot * D + tl.arange(0, D)
    tl.store(k_cache_ptr + cache_offsets, key)
    tl.store(v_cache_ptr + cache_offsets, value)

def store_kvcache(key: torch.Tensor, value: torch.Tensor, k_cache: torch.Tensor, v_cache: torch.Tensor, slot_mapping: torch.Tensor):
    N, num_heads, head_dim = key.shape
    D = num_heads * head_dim
    assert key.stride(-1) == 1 and value.stride(-1) == 1
    assert key.stride(1) == head_dim and value.stride(1) == head_dim
    assert k_cache.stride(1) == D and v_cache.stride(1) == D
    assert slot_mapping.numel() == N
    store_kvcache_kernel[(N,)](key, key.stride(0), value, value.stride(0), k_cache, v_cache, slot_mapping, D)

class Attention(nn.Module):

    def __init__(
        self,
        num_heads,
        head_dim,
        scale,
        num_kv_heads,
    ):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.scale = scale
        self.num_kv_heads = num_kv_heads
        self.k_cache = self.v_cache = torch.tensor([])

    def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor):
        context = get_context()
        k_cache, v_cache = self.k_cache, self.v_cache
        if k_cache.numel() and v_cache.numel():
            store_kvcache(k, v, k_cache, v_cache, context.slot_mapping)
        if context.is_prefill:
            if context.block_tables is not None:    # prefix cache
                k, v = k_cache, v_cache
            o = flash_attn_varlen_func(q, k, v,
                                       max_seqlen_q=context.max_seqlen_q, cu_seqlens_q=context.cu_seqlens_q,
                                       max_seqlen_k=context.max_seqlen_k, cu_seqlens_k=context.cu_seqlens_k,
                                       softmax_scale=self.scale, causal=True, block_table=context.block_tables)
        else:    # decode
            o = flash_attn_with_kvcache(q.unsqueeze(1), k_cache, v_cache,
                                        cache_seqlens=context.context_lens, block_table=context.block_tables, 
                                        softmax_scale=self.scale, causal=True)
        return o

```

### Determine which keys and values each query needs

:::{admonition} Question
:class: question

How can a layer compute attention for new tokens without processing the preceding tokens again?
:::

#### 1.1 Distinguish query length from key length

**How does attention know where one prompt ends and the next begins?** `ModelRunner.prepare_prefill()` packs the scheduled token IDs into `input_ids`. For each sequence, `seqlen_q` counts scheduled tokens and `seqlen_k` includes the cached prefix. The runner adds these lengths to running totals, starting at zero.

```python
start = seq.num_cached_tokens
seqlen_q = seq.num_scheduled_tokens
end = start + seqlen_q
seqlen_k = end
input_ids.extend(seq[start:end])
positions.extend(range(start, end))
cu_seqlens_q.append(cu_seqlens_q[-1] + seqlen_q)
cu_seqlens_k.append(cu_seqlens_k[-1] + seqlen_k)
max_seqlen_q = max(seqlen_q, max_seqlen_q)
max_seqlen_k = max(seqlen_k, max_seqlen_k)
```

If A contributes two new tokens and B contributes three, `cu_seqlens_q` is $[0,2,5]$. Without a cached prefix, `cu_seqlens_k` is identical. With 256 earlier tokens cached for B, its key length becomes $256+3=259$, giving `cu_seqlens_k` of $[0,2,261]$. The longest individual lengths are `max_seqlen_q = 3` and `max_seqlen_k = 259`. The total 261 counts key positions across the batch.

#### 1.2 Distinguish ordinary prefill, cached-prefix prefill and decode

In `Qwen3Attention.forward()`, `q`, `k` and `v` are local tensors for the current pass. The call `self.attn(q, k, v)` passes them to `Attention.forward()`.

`Attention.forward()` first writes the new keys and values if the cache is allocated. `context.is_prefill` then selects the attention interface. Both prefill paths use `flash_attn_varlen_func`. During ordinary prefill, `block_tables` is `None`. Attention reads the current `k` and `v` directly.

If any sequence has a cached prefix, the total key count exceeds the total query count. The runner supplies block tables for the whole batch. After the write, `k, v = k_cache, v_cache` makes the local names `k` and `v` refer to the cache views. This assignment copies no data. The block tables locate the prefix and newly written suffix in sequence order.

During decode, `q.unsqueeze(1)` makes the single query position per sequence explicit. With two sequences and four query heads per GPU, this changes the shape of `q` from $(2,4,128)$ to $(2,1,4,128)$. The runner supplies each sequence’s current length, including the new token, in `context_lens`. `flash_attn_with_kvcache` receives these lengths as `cache_seqlens` and uses the block tables to read the valid entries. Both interfaces return one output per query head at each new position.

### Store keys and values in the KV cache

:::{admonition} Question
:class: question

How does the layer find a token’s vectors in the current batch and write them to a location it can retrieve in a later pass?
:::

#### Assign each layer its own cache storage

Each GPU stores only its assigned KV heads, but it needs to store those heads separately for every decoder layer. The same token has different key and value vectors in different layers because each layer projects its own input hidden representation using its own weights.

In Qwen3-0.6B with four GPUs, each GPU has two of the eight KV heads. Each head contains 128 features. For one token in one layer on one GPU, the key and value tensors therefore each have shape $(2,128)$.

A physical block reserves space for 256 token positions, irrespective of how many positions are currently occupied. One K block in one layer on one GPU has shape $(256,2,128)$. The corresponding V block has the same shape. With $M$ physical blocks, the K cache for that layer has shape $(M,256,2,128)$, allowing it to store up to $256M$ token positions across the sequences assigned those blocks.

The following allocation and assignment take place in `ModelRunner.allocate_kv_cache()`.

```python
num_kv_heads = hf_config.num_key_value_heads // self.world_size
self.kv_cache = torch.empty(
    2, hf_config.num_hidden_layers, config.num_kvcache_blocks,
    self.block_size, num_kv_heads, head_dim
)
layer_id = 0
for module in self.model.modules():
    if hasattr(module, "k_cache") and hasattr(module, "v_cache"):
        module.k_cache = self.kv_cache[0, layer_id]
        module.v_cache = self.kv_cache[1, layer_id]
        layer_id += 1
```

The entire cache on one GPU has shape

$$
\underbrace{2}_{K,V}\times
\underbrace{28}_{\text{layers}}\times
\underbrace{M}_{\text{physical blocks}}\times
\underbrace{256}_{\text{token slots per block}}\times
\underbrace{2}_{\text{local KV heads}}\times
\underbrace{128}_{\text{features per head}}.
$$

The first dimension distinguishes K from V. The second identifies the decoder layer. The third identifies the physical block and the fourth identifies the token position within that block. The remaining dimensions hold that token's local KV vectors.

#### Calculate the cache size per GPU

For example, with 100 physical blocks (an illustrative allocation), the tensor has shape $(2,28,100,256,2,128)$ and the block pool has capacity for 25,600 physical token slots, not 25,600 tokens per sequence. The actual block count is calculated from the available GPU memory.

The 25,600 slots count token positions, not scalar elements. Each slot holds $2\times128=256$ projected features in the K cache and another 256 in the V cache, for each layer on each GPU. The two occurrences of 256 have different meanings: 256 token slots per block is a cache configuration parameter, whereas 256 features per K or V vector follows from the model architecture and tensor parallelism.

For the K cache alone in one layer on one GPU, the number of scalar elements is

$$
25{,}600\times2\times128=6{,}553{,}600.
$$

Each feature is stored as one floating-point scalar. Common inference data types are BF16 and FP16, which both occupy 16 bits (2 bytes) per element; FP32 occupies 32 bits (4 bytes). Since the allocation above does not specify a dtype explicitly, it uses the floating-point default dtype set at allocation time. The actual element size can be obtained from `self.kv_cache.element_size()`.

For the entire KV cache on one GPU, assuming BF16 or FP16, the memory occupied by the tensor is

$$
\underbrace{2}_{K,V}
\times\underbrace{28}_{\text{layers}}
\times\underbrace{100\times256}_{\text{token slots}}
\times\underbrace{2\times128}_{\text{features per K or V}}
\times\underbrace{2}_{\text{bytes per feature}}
=734{,}003{,}200\text{ bytes}
=700\text{ MiB}.
$$

Equivalently, this is 367,001,600 scalar elements, or 28 KiB per physical token slot across all 28 layers on one GPU. One physical block therefore requires 7 MiB. Across four GPUs the cache occupies 2,800 MiB (approximately 2.73 GiB), but still accommodates only 25,600 physical token slots: the four GPUs store different heads for the same positions. These figures describe the cache tensor alone, not model weights or other allocations.

In `ModelRunner.allocate_kv_cache()`, `self` is the runner and `module` is the layer’s `Attention` instance. At layer index 12, `module.k_cache` and `module.v_cache` become views of `self.kv_cache[0, 12]` and `self.kv_cache[1, 12]`. Each view has shape $(M,256,2,128)$. Writing through either view updates the runner’s allocation.

#### Locate the same token on each GPU

**Why is there no GPU index in the cache tensor?** Each tensor-parallel process has its own `ModelRunner` and allocates its own six-dimensional `kv_cache` tensor in its GPU's local memory. There is no single seven-dimensional tensor with a GPU axis. The GPU is determined by which process's tensor is being accessed.

For example, suppose a token occupies physical block 7, offset 1. On every GPU, the expression

```python
self.kv_cache[1, 12, 7, 1, :, :]
```

in the runner selects its V vectors in decoder layer 12, for both local heads and all 128 features per head. The resulting shape is $(2,128)$ on every GPU. However, GPU 0 stores global V heads 0 and 1 at these indices, GPU 1 stores heads 2 and 3, GPU 2 stores heads 4 and 5, and GPU 3 stores heads 6 and 7. The local head indices 0 and 1 refer to different global heads because the projection weights are partitioned by tensor-parallel rank during checkpoint loading. Identical indices on different GPUs therefore address separate physical memory, not the same elements.

All 28 layers and all four GPUs use the same physical block IDs and slot offsets; only the vectors stored at those positions differ. The block manager therefore reserves a block for a sequence once, rather than separately for each layer and GPU. Conceptually, assigning block 7 reserves `kv_cache[:, :, 7, :, :, :]` on every GPU. Tensor parallelism partitions the head dimension, not the token-slot dimension. No all-reduce is needed for the KV cache: the row-parallel output projection combines the partial attention outputs after each GPU has computed attention using its own local cache.

During warmup, `self.k_cache` and `self.v_cache` in `Attention.forward()` still refer to the empty tensors created in `__init__()`. The `numel()` check skips the write.

#### 2.1 Map a sequence position to a physical cache slot

**Where do the slot numbers come from?** The tensors `q`, `k` and `v` contain no block IDs. The runner knows each row’s sequence position and the block table assigned by the block manager.

The runner computes `slot_mapping[r]` for each new batch row $r$, corresponding to one newly scheduled token, and stores the batch metadata through `set_context()`. Within each GPU process, `Attention.forward()` retrieves this context through `get_context()` and passes the mapping to `store_kvcache()`.

`slot_mapping` identifies where to write each new token’s key and value vectors. Recall that for Qwen3-0.6B with four GPUs, each token supplies two key heads and two value heads per GPU, each with 128 features. The same slot identifies a $(2,128)$ slice in the local key cache and a $(2,128)$ slice in the local value cache, storing 256 elements in each. `block_tables` identifies which blocks to read for each sequence, including those containing only earlier tokens.

**Where do the keys and values being written to the cache come from?**

During prefill, `ModelRunner.prepare_prefill()` concatenates the newly scheduled token IDs from each sequence into `input_ids`. During decode, `ModelRunner.prepare_decode()` instead retrieves the most recently sampled token ID from each scheduled sequence. The embedding layer converts these $N$ token IDs into a hidden-state matrix of shape $(N,1024)$ for Qwen3-0.6B.

At the start of attention in every decoder layer, the QKV projection converts the layer's input hidden vectors into queries, keys and values. Query/key normalisation and RoPE are then applied to $Q$ and $K$. Before attention is computed, `store_kvcache()` writes the newly computed `k` and `v` vectors into their assigned cache slots.

FlashAttention then computes attention using the new queries and all applicable keys and values, including those of the current tokens. Finally, the attention output projection combines the head outputs, with an all-reduce under tensor parallelism.

During decode, each sequence contributes only one new row to Q, K and V per layer. On each of four GPUs, the new key and value rows each have shape $(2,128)$. Earlier keys and values are retrieved from the cache rather than recomputed. The logical cached length increases by one, but the preallocated cache tensor does not change shape.

By the time the layer computes the attention output $O=AV$, it has already cached the keys and values for this pass.

#### Trace cache writes through prefill and decode

**Case 1 — Ordinary prefill with two uncached prompts.**

Return to the two prompts from the preceding chapters. Prompt A contains two input tokens $A_0,A_1$; prompt B contains three input tokens $B_0,B_1,B_2$. The subscripts identify positions within the individual prompts, not vocabulary IDs. Suppose the block manager has assigned A physical block 3 and B physical block 7. These block IDs are illustrative.

```python
# Token labels, representing the corresponding token IDs
input_ids      = [A0, A1, B0, B1, B2]
positions      = [0,  1,  0,  1,  2]
A.block_table  = [3]
B.block_table  = [7]
slot_mapping   = [768, 769, 1792, 1793, 1794]
```

The runner appends the physical slot numbers for prompt A to `slot_mapping` first, followed by those for prompt B. A's first token goes to block 3, offset 0: $3\times256+0=768$. B's first token goes to block 7, offset 0: $7\times256+0=1792$. In the packed batch, $B_1$ is row 3, but its position in sequence B is 1. Its physical slot is $7\times256+1=1793$.

Consider GPU 0 in decoder layer 12. The QKV projection produces key and value vectors for all five input tokens. The resulting tensors `k` and `v`, after applying key normalisation and RoPE to `k`, each have shape $(5,2,128)$ when passed to `Attention.forward()`.

Row 3 of the newly computed `k` and `v` tensors contains the two local key heads and two local value heads, respectively, for token $B_1$. These vectors are copied to the following indices in the runner's full KV cache on GPU 0:

```python
kv_cache[0, 12, 7, 1, :, :]  # Keys
kv_cache[1, 12, 7, 1, :, :]  # Values
```

Each destination is a $(2,128)$ slice at physical slot 1793. Relative to each layer-local cache pointer, the kernel writes element offsets 459008 through 459263, calculated as $1793\times256+j$ for $j=0,\ldots,255$.

Although each sequence has an assigned block table, during ordinary prefill `context.block_tables` is set to `None`. Since all required keys and values have just been computed, FlashAttention can read directly from `k` and `v` without retrieving them from the KV cache.

**Case 2 — prefill with a cached prefix.**

Keep prompt A unchanged. For this example, suppose prompt B contains 259 tokens, with a cached prefix of 256 tokens followed by three uncached tokens:

$$
B=[\underbrace{B_0,\ldots,B_{255}}_{\text{cached prefix}},\underbrace{B_{256},B_{257},B_{258}}_{\text{uncached suffix}}].
$$

A keeps block 3. B’s block table is `[7, 11]`. Block 7 already holds the keys and values for $B_0,\ldots,B_{255}$. Only B’s final three token IDs join A’s two in `input_ids`. Block 11 receives the three new sets of key and value vectors for B.

The scheduler and block manager ensure that the necessary physical blocks are assigned before `prepare_prefill()` or `prepare_decode()` constructs `slot_mapping`. The `store_kvcache()` function simply uses these destination slot numbers; it neither checks whether blocks are full nor allocates additional blocks.

```python
# B0, ..., B255 are already cached.
input_ids      = [A0, A1, B256, B257, B258]
positions      = [0,  1,  256,  257,  258]
cu_seqlens_q   = [0, 2, 5]
cu_seqlens_k   = [0, 2, 261]
max_seqlen_q   = 3
max_seqlen_k   = 259
slot_mapping   = [768, 769, 2816, 2817, 2818]
block_tables   = [[3, -1], [7, 11]]
```

Token $B_{255}$ occupies offset 255 of physical block 7, giving slot $7\times256+255=2047$. This token is absent from `input_ids` and its slot is absent from `slot_mapping` because its keys and values are already cached.

Token $B_{256}$ belongs to the second logical block and occupies offset 0 of physical block 11, giving slot $11\times256=2816$. Token $B_{257}$ occupies slot 2817.

As in Case 1, the QKV projection processes only five input tokens. On GPU 0 in decoder layer 12, the newly computed `k` and `v` tensors passed to `Attention.forward()` each have shape $(5,2,128)$. Row 3 of these tensors contains the two local key heads and two local value heads, respectively, for token $B_{257}$. These vectors are copied to the following indices in the runner's full KV cache on GPU 0:

```python
kv_cache[0, 12, 11, 1, :, :]  # Keys
kv_cache[1, 12, 11, 1, :, :]  # Values
```

Each destination is a $(2,128)$ slice at physical slot 2817. Relative to each layer-local cache pointer, the kernel writes element offsets 721152 through 721407, calculated as $2817\times256+j$ for $j=0,\ldots,255$.

`store_kvcache()` first writes the keys and values for all five scheduled tokens. FlashAttention then uses `context.block_tables` to read two positions for A and 259 for B from the cache. B’s three queries can attend to 257, 258 and 259 positions respectively.

**Why read the five new rows from the cache too?** Reading them directly from `k` and `v` would leave the prefix in a separate tensor. After the write, the same block table locates both parts of B in sequence order.

The block ID −1 in A’s block table pads the shorter row of the rectangular tensor. Attention reads only block 3 for A.

**Case 3 — decode following the cached-prefix prefill.**

After Case 2, the LM head computes vocabulary logits and the sampler selects $A_2$ and $B_{259}$. The scheduler appends these IDs to their sequences. `prepare_decode()` takes them as the next inputs. Their keys and values have yet to be computed.

```python
input_ids      = [A2, B259]
positions      = [2, 259]
context_lens   = [3, 260]
slot_mapping   = [770, 2819]
block_tables   = [[3, -1], [7, 11]]
```

Each GPU now has two input rows. The four query heads give `q` shape $(2,4,128)$. The two local KV heads give `k` and `v` shape $(2,2,128)$. Row 0 holds the projections for $A_2$ and row 1 holds those for $B_{259}$.

$A_2$ fits in block 3 at offset 2. For $B_{259}$, the offset is $259\bmod256=3$ in block 11, giving slot $11\times256+3=2819$. Once the kernel writes both rows, attention can read three positions for A and 260 for B.

```python
kv_cache[0, 12, 11, 3, :, :]  # Keys for B259
kv_cache[1, 12, 11, 3, :, :]  # Values for B259
```

**Case 4 — decode when the next token needs a fresh block.**

Suppose B ends at $B_{255}$ and fills block 7. In Case 2, $B_{256}$ was a prompt token. Here it is the first sampled token. Its arrival brings B’s length to 257. Before `prepare_decode()`, `BlockManager.may_append()` sees that $257\bmod256=1$ and appends a free block to B’s table.

If the new block is 11, the slot again jumps from 2047 to 2816. The table preserves sequence order across this jump. B’s entry in `context_lens` is 257.

```python
kv_cache[0, 12, 11, 0, :, :]  # Keys for B256
kv_cache[1, 12, 11, 0, :, :]  # Values for B256
```

#### Trace the key and value strides through the QKV split and RoPE

Return to Case 1 on GPU 0. Decoder layer 12 processes five tokens in the order $[A_0,A_1,B_0,B_1,B_2]$. The second token of prompt B, $B_1$, occupies **row 3** of this batch. Its destination is **offset 1 in physical block 7**.

Using PyTorch indexing, we can express the entire cache write for $B_1$ in two lines.

```python
k_cache[7, 1].copy_(k[3])
v_cache[7, 1].copy_(v[3])
```

The key tensor `k` and the value tensor `v` both have shape $(5,2,128)$. Each line copies two heads of 128 features. When we write `k[3]` or `v[3]`, PyTorch uses the tensor’s strides to find where row 3 begins in memory. The Triton kernel calculates these offsets explicitly.

**If both tensors have the same shape, why does the kernel need two different strides?**

In `Qwen3Attention.forward()`, the projection `self.qkv_proj(hidden_states)` produces a single tensor of shape $(5,1024)$ on GPU 0. Each row contains the queries, keys and values of one token.

```python
qkv = self.qkv_proj(hidden_states)
q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
```

On each of the four GPUs, `self.q_size` is $4\times128=512$ and `self.kv_size` is $2\times128=256$. Splitting the last dimension of `qkv` is equivalent to selecting the following columns.

```python
q = qkv[:,   0:512]
k = qkv[:, 512:768]
v = qkv[:, 768:1024]
```

**`split()` creates three views of the same tensor without copying any elements.** The values of each token still occupy the last 256 columns of its row in `qkv`. Numbering the elements from the beginning of `qkv`, starting at zero, shows what lies between the values of successive tokens.

| Row | Token | Q (512) | K (256) | V (256) |
| --- | --- | --- | --- | --- |
| 0 | $A_0$ | 0–511 | 512–767 | 768–1023 |
| 1 | $A_1$ | 1024–1535 | 1536–1791 | 1792–2047 |
| 2 | $B_0$ | 2048–2559 | 2560–2815 | 2816–3071 |
| 3 | $B_1$ | 3072–3583 | 3584–3839 | 3840–4095 |
| 4 | $B_2$ | 4096–4607 | 4608–4863 | 4864–5119 |

Consider the first two rows. The first value of $A_0$ is at element 768. Advancing 256 elements takes us to element 1024, the first **query** of $A_1$. The first **value** of $A_1$ is at element 1792.

In `v.stride(0)`, the `0` selects the token dimension. The stride counts how many elements separate the first value of one token from the first value of the next.

$$
\texttt{v.stride(0)}=1792-768=1024.
$$

The query and key columns repeat at the same interval. Immediately after `split()`, all three views have a token stride of 1024.

```python
q = q.view(-1, self.num_heads, self.head_dim)
k = k.view(-1, self.num_kv_heads, self.head_dim)
v = v.view(-1, self.num_kv_heads, self.head_dim)
```

The calls to `view()` group each token’s features into heads. The queries now have shape $(5,4,128)$, and the keys and values each have shape $(5,2,128)$. The elements stay in place, so all three token strides remain 1024.

**What happens to the three views when we apply normalisation and RoPE?**

```python
if not self.qkv_bias:
    q = self.q_norm(q)
    k = self.k_norm(k)
q, k = self.rotary_emb(positions, q, k)
o = self.attn(q, k, v)
```

For Qwen3-0.6B, `self.qkv_bias` is `False`, so the first two assignments give us the normalised queries and keys. The call `self.rotary_emb(positions, q, k)` passes both tensors to `RotaryEmbedding.forward()`. Its last three lines show what the caller receives.

```python
query = apply_rotary_emb(query, cos, sin)
key = apply_rotary_emb(key, cos, sin)
return query, key
```

For each head, `apply_rotary_emb()` computes the two halves of the rotated vector and joins them with `torch.cat((y1, y2), dim=-1)`. Recall that `split()` already extracted the queries and keys. In `q, k = self.rotary_emb(positions, q, k)`, the `q` and `k` on the right supply the normalised tensors. The `q` and `k` on the left now refer to the rotated tensors returned by RoPE.

Suppose the rotated keys are stored contiguously. In this separate tensor, the keys of $B_0$ occupy elements 512–767 and the keys of $B_1$ follow immediately at 768–1023.

**`v` still refers to the original value columns of `qkv`.** Neither normalisation nor RoPE acted on `v`, so the values of $B_1$ remain at elements 3840–4095 in the table.

```python
# Strides in elements along (token, head, feature)
k.stride()  # (256, 128, 1)
v.stride()  # (1024, 128, 1)
```

In both tensors, the next feature is one element away and the next head is 128 elements away. **Moving to the next token advances 256 elements in `k` and 1024 in `v`.**

#### Launch one Triton program per token

In `Qwen3Attention.forward()`, `self.attn(q, k, v)` calls `Attention.forward()` for layer 12. Before FlashAttention uses the queries, the layer stores the new keys and values in the cache.

```python
context = get_context()
k_cache, v_cache = self.k_cache, self.v_cache
if k_cache.numel() and v_cache.numel():
    store_kvcache(k, v, k_cache, v_cache, context.slot_mapping)
```

Here `self` is layer 12’s `Attention` instance. Its two cache tensors are the views `kv_cache[0, 12]` and `kv_cache[1, 12]` of the runner’s allocation on GPU 0.

Inside `store_kvcache()`, the parameters `key` and `value` receive `k` and `v`. The function passes each tensor’s actual stride to the kernel.

```python
N, num_heads, head_dim = key.shape  # 5, 2, 128
D = num_heads * head_dim            # 256

assert key.stride(-1) == 1 and value.stride(-1) == 1
assert key.stride(1) == head_dim and value.stride(1) == head_dim
assert k_cache.stride(1) == D and v_cache.stride(1) == D
assert slot_mapping.numel() == N

store_kvcache_kernel[(N,)](
    key, key.stride(0),      # key_stride = 256
    value, value.stride(0),  # value_stride = 1024
    k_cache, v_cache, slot_mapping, D
)
```

The first two assertions check that the kernel can read both heads of a token as one consecutive range of $D=256$ elements. The remaining assertions check that neighbouring slots in each cache begin $D$ elements apart and that each input row has an entry in `slot_mapping`.

With $N=5$, the launch grid `(N,)` assigns one Triton program to each of the five batch rows. The programs can run in parallel, and the threads within each program share the work of copying one token’s keys and values.

```python
# Batch row       0    1     2     3     4
# Token          A0   A1    B0    B1    B2
slot_mapping = [768, 769, 1792, 1793, 1794]
```

Each program uses its index to retrieve the physical slot assigned to its token.

```python
idx = tl.program_id(0)
slot = tl.load(slot_mapping_ptr + idx)
if slot == -1: return
```

For $B_1$, `tl.program_id(0)` returns 3. The expression `tl.load(slot_mapping_ptr + idx)` retrieves `slot_mapping[3]`, giving physical slot $7\times256+1=1793$. A program that reads the padding marker $-1$ exits without copying anything.

#### 2.2 Locate the elements of a token within each tensor

Program 3 uses the **batch row** `idx = 3` to locate the inputs and the **physical slot** `slot = 1793` to locate the destinations.

**How does the kernel read `k[3]` and `v[3]`?**

```python
key_offsets = idx * key_stride + tl.arange(0, D)
value_offsets = idx * value_stride + tl.arange(0, D)
key = tl.load(key_ptr + key_offsets)
value = tl.load(value_ptr + value_offsets)
```

`key_ptr` points to the first element of `k`, and `value_ptr` points to the first element of `v`. Multiplying the row index by each tensor’s stride gives the distance from that pointer to the first element of row 3.

The expression `tl.arange(0, D)` supplies the 256 indices within that token. Indices 0–127 select the first head and 128–255 select the second. Adding these indices to each starting offset gives the range of elements read by each `tl.load`.

$$
\begin{aligned}
\text{key offsets}   &= 3\times256 + [0,\ldots,255] = [768,\ldots,1023],\\
\text{value offsets} &= 3\times1024 + [0,\ldots,255] = [3072,\ldots,3327].
\end{aligned}
$$

The first `tl.load` retrieves elements 768–1023 of the rotated key tensor. These are the two key heads of $B_1$.

**Why does the second load start at offset 3072 when the table places the values of $B_1$ at 3840?**

The table counts from the beginning of `qkv`. The kernel counts from `value_ptr`, which points to `v[0, 0, 0]`. This is the first value of $A_0$, at element 768 of `qkv`. Adding 768 converts the offsets measured from `value_ptr` into the offsets shown in the table.

$$
768+[3072,\ldots,3327]=[3840,\ldots,4095].
$$

**Where does program 3 write these elements?**

```python
cache_offsets = slot * D + tl.arange(0, D)
tl.store(k_cache_ptr + cache_offsets, key)
tl.store(v_cache_ptr + cache_offsets, value)
```

In the input `v`, the queries and keys of the next token separate consecutive rows of values. In `v_cache`, the next slot begins immediately after the current slot’s 256 values. The same holds for the keys in `k_cache`. Both stores therefore multiply the slot number by $D=256$.

$$
1793\times256+[0,\ldots,255]=[459008,\ldots,459263].
$$

The first `tl.store` writes 256 key elements starting at `k_cache_ptr + 459008`. The second writes 256 value elements starting at `v_cache_ptr + 459008`. The pointers refer to separate regions of GPU 0’s memory. The two writes fill `k_cache[7, 1]` and `v_cache[7, 1]`, completing the copies we expressed in PyTorch at the start.

During this prefill, FlashAttention can read the five tokens’ keys and values directly from `k` and `v`. When the model processes prompt B’s first sampled token during decode, its queries can attend to $B_1$ using the keys and values now stored in slot 1793.
