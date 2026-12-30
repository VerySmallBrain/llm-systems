# block_manager.py: physical KV-cache management

:::{admonition} Overview
:class: overview

- The block manager hands out fixed-size cache blocks and takes them back when a request ends.
- A hash of the token history finds full blocks that another request has already computed.
- Reference counts let several requests share a block safely.
:::

Source file: [engine/block_manager.py](https://github.com/GeeeekExplorer/nano-vllm/blob/main/nanovllm/engine/block_manager.py).

## Block allocation and mapping

:::{admonition} Question
:class: question

How are sequence positions mapped to physical KV-cache blocks, and how are those blocks allocated and released?
:::

Suppose request P arrives with 256 prompt tokens, $P_0$ through $P_{255}$. Each cache block holds 256 positions. Request P has no reusable prefix, its block table is empty, and the next free block IDs are `[7, 9, 11, 3, …]`. Assume request P runs alone and generates two tokens.

Request P’s last prompt token and its first generated token are neighbours in the sequence. We’ll follow them into physical blocks 7 and 9, then see what remains in those blocks when request P finishes.

```python
# block_manager.py — BlockManager.__init__()
# Request P has 256 prompt IDs and will generate two tokens.
# Each physical block has room for 256 positions on every GPU.
def __init__(self, num_blocks: int, block_size: int):
    self.block_size = block_size
    # Build one CPU record per physical ID. self.blocks[7] is Block(7).
    self.blocks: list[Block] = [Block(i) for i in range(num_blocks)]
    # A full prefix can be looked up later by its hash.
    self.hash_to_block_id: dict[int, int] = dict()
    # At startup, all IDs are free in order [0, 1, 2, ...].
    self.free_block_ids: deque[int] = deque(range(num_blocks))
    self.used_block_ids: set[int] = set()

    # Earlier requests have run and finished by the time request P arrives.
    # self.free_block_ids = [7, 9, 11, 3, ...], seq.block_table = []
```

The scheduler on rank 0 creates one `BlockManager` with the block count calculated by its model runner. As requests come and go, the order of `free_block_ids` changes. The order of `self.blocks` stays fixed, so ID 7 always retrieves the same Python object.

```python
# block_manager.py — Block.__init__()
# Block(7) is the CPU record for physical block 7 on every GPU.
def __init__(self, block_id):
    # ID 7 selects module.k_cache[7] and module.v_cache[7] per layer.
    self.block_id = block_id
    # Initially no sequence owns 7 and no prefix has been recorded.
    self.ref_count = 0
    # A hash of -1 marks the absence of a complete prefix.
    self.hash = -1
    self.token_ids = []
```

`self.blocks[7]` is a Python object holding metadata. The same ID selects `module.k_cache[7]` and `module.v_cache[7]` in each attention layer on each GPU. These tensors already have storage. The block manager reserves block 7 for request P’s first 256 positions. Each GPU writes its keys and values there during prefill.

```python
# sequence.py — Sequence.num_blocks and Sequence.last_block_num_tokens
# Request P’s 256 prompt IDs fill one logical block. The first sampled ID
# will start a second block even before its K and V are computed.
@property
def num_blocks(self):
    # At 256 IDs, (256 + 255) // 256 = 1 block.
    # At 257 IDs, (257 + 255) // 256 = 2 blocks.
    return (self.num_tokens + self.block_size - 1) // self.block_size

@property
def last_block_num_tokens(self):
    # Subtract the 256 IDs in each preceding full block.
    # Before sampling, 256 - 0 * 256 = 256 IDs in the last block.
    # After sampling, 257 - 1 * 256 = 1 ID in the last block.
    return self.num_tokens - (self.num_blocks - 1) * self.block_size
```

The scheduler first calls `can_allocate()` to count reusable prefix blocks. Request P has just one logical block covering positions 0 through 255. Nano-vLLM always processes the final prompt block, so `can_allocate()` returns `0` here. With `num_cached_blocks = 0`, `allocate()` calls `_allocate_block()` once.

```python
# block_manager.py — BlockManager.allocate()
# Request P needs one block and has no matching prefix. range(0, 1) runs once.
# seq.block_table = [], self.free_block_ids = [7, 9, 11, 3, ...]
for i in range(num_cached_blocks, seq.num_blocks):
    # The helper returns the integer 7 for logical block 0.
    seq.block_table.append(self._allocate_block())
    # seq.block_table = [7], self.free_block_ids = [9, 11, 3, ...]

# Request P holds block 7, but prefill has yet to write its keys and values.
# num_cached_blocks = 0, so seq.num_cached_tokens = 0 * 256 = 0.
seq.num_cached_tokens = num_cached_blocks * self.block_size
```

Where does the 7 come from? `_allocate_block()` takes the first ID from the free queue and uses it to retrieve the existing `Block` instance. A request with a matching prefix can reuse the keys and values in free block 7 until the manager reassigns the block.

```python
# block_manager.py — BlockManager._allocate_block()
def _allocate_block(self) -> int:
    # Request P needs a fresh block. self.free_block_ids = [7, 9, 11, 3, ...]
    block_id = self.free_block_ids.popleft()
    # block_id = 7, self.free_block_ids = [9, 11, 3, ...]
    # Use 7 as a list index to fetch the existing Block(7) object.
    block = self.blocks[block_id]
    assert block.ref_count == 0

    # Suppose an earlier request left a prefix hash h pointing to 7.
    # A second request in the same prefill batch may have remapped h to block 9.
    # Only delete h if it still maps to 7. A newer mapping must survive.
    if block.hash != -1 and self.hash_to_block_id.get(block.hash) == block_id:
        del self.hash_to_block_id[block.hash]

    # Give request P the first reference and clear the old prefix metadata.
    block.reset()
    self.used_block_ids.add(block_id)
    # Return 7 to allocate(), which appends it to request P’s block table.
    return block_id
```

A prefix hash identifies the token history through the end of a full block. If that hash now points to a different block, the dictionary check preserves the newer entry. The manager then calls `reset()` on `self.blocks[7]`.

```python
# block_manager.py — Block.reset()
# Called on self.blocks[7] when request P takes over a free block.
def reset(self):
    # Request P becomes the only owner. The reference count goes from 0 to 1.
    self.ref_count = 1
    # Discard the old prefix record. Keep block_id = 7 and its storage.
    self.hash = -1
    self.token_ids = []
    # Request P’s prefill will write its own K and V to all 256 positions.
```

Once `_allocate_block()` returns 7, `allocate()` appends it to request P’s table. Inside the manager, `self.blocks[seq.block_table[0]]` now retrieves `self.blocks[7]`. During prefill, each attention layer fills offsets 0 through 255 in physical block 7. The manager records the completed prefix, and the sampler produces $P_{256}$.

```python
# sequence.py — Sequence.append_token()
# Request P’s prompt now occupies block 7. The sampler returns P_256.
def append_token(self, token_id: int):
    # P_256 is the first completion ID, at zero-based position 256.
    self.token_ids.append(token_id)
    self.last_token = token_id
    self.num_tokens += 1
    # Request P has 257 known IDs, but only 256 positions have K and V.
    # seq.block_table = [7], self.free_block_ids = [9, 11, 3, ...]
    # The scheduler must obtain space for P_256 before decode.
```

Position 256 is the first position of request P’s second logical block. At this instant `seq.num_blocks` is 2, yet `seq.block_table` still contains only `[7]`.

The scheduler can skip the prefix search because block 7 already holds the keys and values for request P’s first 256 positions. The newly sampled token is the only token in the second logical block, and Nano-vLLM reuses only full blocks across requests.

Before each decode pass, the scheduler checks whether the new token starts a block and, if so, whether a free block is available.

```python
# block_manager.py — BlockManager.can_append() and BlockManager.may_append()
# After prefill, request P has 257 IDs, 256 cached positions and one full block.
def can_append(self, seq: Sequence) -> bool:
    # 257 % 256 == 1, so the comparison requires one free block.
    # self.free_block_ids = [9, 11, 3, ...]. Return True without taking 9.
    return len(self.free_block_ids) >= (len(seq) % self.block_size == 1)

def may_append(self, seq: Sequence):
    # Request P’s table is still [7]. The new ID starts logical block 1.
    # Is the newly sampled token the first token of a new block?
    if len(seq) % self.block_size == 1:
        # _allocate_block() takes 9 from the front of the free queue.
        seq.block_table.append(self._allocate_block())
        # seq.block_table = [7, 9], self.free_block_ids = [11, 3, ...]
```

`can_append()` checks the free queue without modifying it. Since the new ID is the first in a block, `may_append()` calls `_allocate_block()` again. Request P now holds `[7, 9]`. The runner uses the last entry, 9, to locate the destination for $P_{256}$.

```python
# model_runner.py — ModelRunner.prepare_decode()
# Request P has blocks [7, 9]. Decode the first sample using its original position.
for seq in seqs:
    # Input ID P_256 is the token sampled after request P’s 256-token prompt.
    input_ids.append(seq.last_token)
    # Position = 257 - 1 = 256. The context includes P_256 itself.
    positions.append(len(seq) - 1)
    context_lens.append(len(seq))

    # seq.block_table[-1] = 9. The last block holds one ID at offset 0.
    # Store P_256 at slot 9 * 256 + (1 - 1) = 2304 on each GPU.
    slot_mapping.append(
        seq.block_table[-1] * self.block_size
        + seq.last_block_num_tokens - 1
    )
    # This pass predicts P_257. Request P stops, so P_257 is never processed.
```

For any position $p$, integer division by 256 selects the logical block in request P’s table $T=[7,9]$. The remainder gives the offset within the physical block. The last prompt token and the first generated token therefore occupy these slots.

$$
s(p)=256\,T[\lfloor p/256\rfloor]+(p\bmod 256).
$$

$$
\begin{aligned}
s(255)&=256\times7+255=2047,\\
s(256)&=256\times9+0=2304.
\end{aligned}
$$

All four GPUs use slot 2304. Each GPU writes its own two key heads and two value heads at offset 0 of block 9. This decode pass samples $P_{257}$, request P’s second and final completion token. Request P now has 258 known IDs and 257 processed positions. If request P continued, $258\bmod 256=2$ would put the next write in the same block.

```python
# block_manager.py — BlockManager.deallocate()
# Request P finishes with 258 IDs. Only 257 have K and V in the cache.
def deallocate(self, seq: Sequence):
    # seq.block_table = [7, 9], self.free_block_ids = [11, 3, ...]
    # Reverse order releases the partial block 9 before the full block 7.
    for block_id in reversed(seq.block_table):
        block = self.blocks[block_id]
        # Request P alone holds each block, so both counts fall from 1 to 0.
        block.ref_count -= 1
        if block.ref_count == 0:
            # A shared block would stay in use until its last owner released it.
            self._deallocate_block(block_id)
            # After releasing 9, self.free_block_ids = [11, 3, ..., 9]
            # Block 9 keeps its one KV row on each GPU. It never had a prefix hash.
            # After releasing 7, self.free_block_ids = [11, 3, ..., 9, 7]
            # Block 7 keeps its prefix hash. Each GPU retains all 256 KV rows.

    # Request P retains its IDs. It no longer owns the cached positions.
    seq.num_cached_tokens = 0
    seq.block_table.clear()
    # seq.block_table = [], seq.num_cached_tokens = 0
```

`deallocate()` removes request P’s references one by one. The test `block.ref_count == 0` is what allows the manager to give the ID to another request. For request P, the test succeeds first for 9 and then for 7.

```python
# block_manager.py — BlockManager._deallocate_block()
# Called once for 9 and then for 7, each with zero references.
def _deallocate_block(self, block_id: int):
    assert self.blocks[block_id].ref_count == 0
    self.used_block_ids.remove(block_id)
    # Append at the back. Do not reset the block or erase its K and V.
    self.free_block_ids.append(block_id)
    # After both calls, self.free_block_ids = [11, 3, ..., 9, 7].
    # Block 7 still has request P’s hash. Block 9 held one row and has no hash.
```

Request P’s block table is empty again. Releasing block 7 leaves its hash, token IDs and cached vectors available for a later prefix match until the block is reassigned. Block 9 contains only one processed position, so it never received a prefix hash. A later request beginning with all 257 processed IDs can reuse the first 256 from block 7 and must compute the last position again.

**Why release the blocks in reverse order?** A released block joins the back of the free queue, and `_allocate_block()` takes from the front. The block released first is therefore overwritten first. A prefix search starts at logical block 0 and stops at the first block that is missing, as [Prefix matching](#prefix-matching) explains, so the first block is the one worth keeping longest.

Suppose a finished prompt filled blocks 0, 1 and 2 in that order, and block 3 was already free. Another request then takes two blocks.

| Release order | Free queue | Overwritten | Prefix blocks that still match |
|---|---|---|---|
| Reverse | `[3, 2, 1, 0]` | 3 and 2 | 0 and 1 |
| Forward | `[3, 0, 1, 2]` | 3 and 0 | none |

With forward order, blocks 1 and 2 would still hold the right keys and values, but the search would stop at the missing block 0.

## Prefix matching

:::{admonition} Question
:class: question

How does Nano-vLLM determine whether a previously computed prefix can be reused?
:::

Request P fills block 7 with 256 prompt tokens, then writes one more position into block 9 during decode. After request P finishes, a new request B arrives with the same first 256 IDs and three additional prompt tokens. Assume both physical blocks still hold request P’s data. How does the manager recognise block 7 and decide to leave block 9 out?

```python
# block_manager.py — BlockManager.compute_hash()
# Request P filled block 7 with 256 IDs. Later, B starts with the same IDs.
# Both requests must compute the same hash h0 for that first block.
@classmethod
def compute_hash(cls, token_ids: list[int], prefix: int = -1):
    h = xxhash.xxh64()
    # For logical block 0, prefix = -1, so skip this update.
    # For a second full block, prefix = h0. Feed its eight bytes in first.
    if prefix != -1:
        h.update(prefix.to_bytes(8, "little"))
    # Hash this block’s 256 IDs in their original order.
    h.update(np.array(token_ids).tobytes())
    # The resulting integer identifies the prefix through this block.
    return h.intdigest()
```

`compute_hash()` converts a sequence of bytes into an integer. For the first block, those bytes come entirely from the token IDs. If a second block fills, the manager includes the first block’s hash before the second block’s IDs. Identical text following two different introductions can produce different hidden states, so the earlier text matters when deciding whether keys and values can be reused.

Let $X_i$ denote the token ID bytes of logical block $i$, and let $\Vert$ denote byte concatenation. The hash of the second block depends on both blocks.

$$
h_0=H(X_0),\qquad h_1=H(\operatorname{bytes}_8(h_0)\Vert X_1).
$$

For request P, `Scheduler.postprocess()` has to identify the exact pass in which block 7 filled. It calls `hash_blocks()` before changing either token count.

```python
# scheduler.py — Scheduler.postprocess()
# Request P starts with 0 cached positions and 256 scheduled for prefill.
# hash_blocks() needs both counts to identify newly completed blocks.
self.block_manager.hash_blocks(seq)
# After recording the full block, advance request P’s count from 0 to 256.
seq.num_cached_tokens += seq.num_scheduled_tokens
# No work remains assigned to this pass.
seq.num_scheduled_tokens = 0
```

Inside `hash_blocks()`, `start` counts the full blocks before the pass and `end` counts them afterwards. Their difference tells the manager how many new hashes to compute.

```python
# block_manager.py — BlockManager.hash_blocks()
# Request P’s prefill fills physical block 7. One decode position goes into 9.
def hash_blocks(self, seq: Sequence):
    # Prefill gives start = 0 // 256 = 0 and end = 256 // 256 = 1.
    start = seq.num_cached_tokens // self.block_size
    end = (seq.num_cached_tokens + seq.num_scheduled_tokens) // self.block_size
    # Decode gives start = 256 // 256 = end = 257 // 256 = 1.
    # Return here on decode. The partial block 9 has no hash.
    if start == end: return

    # Prefill reaches here. start = 0, so there is no earlier hash.
    h = self.blocks[seq.block_table[start - 1]].hash if start > 0 else -1
    for i in range(start, end):
        # range(0, 1) visits i = 0. The table maps logical 0 to physical 7.
        block = self.blocks[seq.block_table[i]]
        token_ids = seq.block(i)
        # Request P’s first 256 IDs produce h0. Store both the hash and the IDs.
        h = self.compute_hash(token_ids, h)
        block.update(h, token_ids)
        # Record hash_to_block_id[h0] = 7 for future requests.
        self.hash_to_block_id[h] = block.block_id

        # The manager can now look up the same prefix in two ways.
        # Block ID to hash: self.blocks[7].hash returns h0.
        # Hash to block ID: self.hash_to_block_id[h0] returns 7.
```

Prefill completes block 7, so the manager saves request P’s first 256 IDs and the mapping $h_0\mapsto 7$. Processing the next position leaves the number of full blocks unchanged. The manager can keep the existing hash and skip the partial block. If the cached count later reached 512, it would use $h_0$ to compute the second hash.

When B arrives, the manager first reads B’s token IDs. This works even with an empty block table because `Sequence.block()` slices `token_ids` directly.

```python
# sequence.py — Sequence.block()
# B has 259 known prompt IDs. Their values are available before allocation.
def block(self, i):
    assert 0 <= i < self.num_blocks
    # block(0) returns IDs 0 through 255. B’s last three IDs are excluded.
    return self.token_ids[i*self.block_size: (i+1)*self.block_size]
```

`can_allocate()` takes the same slice that produced request P’s hash. It can now check whether the corresponding block is still available and whether its saved token IDs agree with B’s.

```python
# block_manager.py — BlockManager.can_allocate()
# B and request P share the first 256 IDs. Block 7 still holds that full prefix.
h = -1
num_cached_blocks = 0
# 259 IDs need two logical blocks. Only block 0 can be reused.
num_new_blocks = seq.num_blocks
# range(2 - 1) visits i = 0. The final block must run through the model.
for i in range(seq.num_blocks - 1):
    token_ids = seq.block(i)
    # B computes the same h0 as request P. The dictionary returns block ID 7.
    h = self.compute_hash(token_ids, h)
    block_id = self.hash_to_block_id.get(h, -1)
    # The token ID comparison checks for a hash collision.
    if block_id == -1 or self.blocks[block_id].token_ids != token_ids:
        break
    num_cached_blocks += 1
    # B has 1 reusable block. If admitted, it computes 259 - 256 = 3 rows.
```

The lookup finds physical block 7. The manager compares B’s first 256 IDs with `self.blocks[7].token_ids`. A missing entry or a mismatch would end the search. Here the IDs agree, so B can reuse the prefix if there is room for the request. Its remaining positions 256, 257 and 258 still need new keys and values.

Suppose two requests in the same prefill batch cache the same 256-token prefix in blocks 7 and 9. Both produce the same hash `h0`. When `hash_blocks()` records block 9, it changes `hash_to_block_id[h0]` from 7 to 9 without comparing the token IDs.

The comparison happens later, when `can_allocate()` looks up `h0` for an incoming request. If the IDs match, the request can reuse block 9’s keys and values. If a different prefix produces `h0`, its IDs fail the comparison against block 9. Checking block 7 would give the same result because both blocks store identical IDs.

## The final prompt block

:::{admonition} Question
:class: question

Why can Nano-vLLM reuse the first 256 tokens of a 258-token prompt, yet recompute all 256 when the prompt ends exactly there?
:::

Suppose block 7 already holds the keys and values for the first 256 tokens at every layer. We’ll run two prompts separately. They share those 256 tokens, but one prompt supplies two more. Each fits in a single prefill pass.

To predict the first completion token, the LM head needs **the final hidden state of the last prompt token**. Watch which row supplies that hidden state in each case.

**Case 1 — The prompt contains 258 tokens**

Positions 256 and 257 are part of the prompt. The scheduler reuses block 7 and sends just those two tokens through the model to predict the token at position 258.

```python
# model_runner.py — ModelRunner.prepare_prefill()
# The first 256 positions are cached. Two prompt tokens remain.
start = seq.num_cached_tokens              # 256
seqlen_q = seq.num_scheduled_tokens         # 2
end = start + seqlen_q                     # 258
seqlen_k = end                             # 258
# seq[256:258] supplies the tokens at positions 256 and 257.
input_ids.extend(seq[start:end])
positions.extend(range(start, end))
# For this one request the cumulative query lengths become [0, 2].
cu_seqlens_q.append(cu_seqlens_q[-1] + seqlen_q)
cu_seqlens_k.append(cu_seqlens_k[-1] + seqlen_k)
```

Each layer computes $Q$, $K$ and $V$ for the two new positions. The query at position 256 attends to the first 257 positions. The query at position 257 attends to all 258.

$$
\mathrm{seqlen}_q=2,\qquad \mathrm{seqlen}_k=258.
$$

The model returns two rows after the final normalisation. Row 0 belongs to position 256 and row 1 to position 257. The LM head selects row 1 because position 257 ends the prompt.

```python
# embed_head.py — ParallelLMHead.forward()
context = get_context()
if context.is_prefill:
    # [0, 2] gives [2 - 1] = [1]. Row 1 belongs to position 257.
    last_indices = context.cu_seqlens_q[1:] - 1
    x = x[last_indices].contiguous()
# Each GPU computes its share of the vocabulary logits for position 258.
logits = F.linear(x, self.weight)
```

**Case 2 — The prompt ends at position 255**

Shorten the same prompt by two tokens. **Position 256 is now the one we want to predict.** The LM head therefore needs the hidden state at position 255.

What would happen if the scheduler counted all 256 positions as cached? It would schedule zero tokens. In `prepare_prefill()`, both `start` and `end` would equal 256, so `seq[256:256]` would add nothing to `input_ids`.

$$
\mathrm{seqlen}_q=0,\qquad \mathrm{seqlen}_k=256.
$$

The cached keys and values give a query 256 positions to attend to. The cache does not store the final hidden state at position 255. With no tokens to process, the model produces no queries and the LM head has no row to select.

Nano-vLLM ensures the last prompt token goes through the model by excluding the final logical block from the prefix search.

```python
# block_manager.py — BlockManager.can_allocate()
# 258 tokens span two blocks. range(1) checks logical block 0.
# 256 tokens fill one block. range(0) skips the search entirely.
for i in range(seq.num_blocks - 1):
    token_ids = seq.block(i)
    h = self.compute_hash(token_ids, h)
    block_id = self.hash_to_block_id.get(h, -1)
    if block_id == -1 or self.blocks[block_id].token_ids != token_ids:
        break
    num_cached_blocks += 1
```

For the 258-token prompt, the final block holds just two tokens. For the 256-token prompt, the final block is the entire prompt. In that case, `num_cached_blocks` stays at zero, the runner processes all 256 positions and the LM head selects row 255.

**Could we process just position 255?**

Yes. An implementation that reuses all 256 cached positions could feed the last token back through the model at its original position, 255. The token would still pass through **all 28 transformer layers**. Each layer would recompute one query vector per query head for position 255 and use its own cached keys and values for all 256 positions, including position 255 itself.

$$
\mathrm{seqlen}_q=1,\qquad \mathrm{seqlen}_k=256.
$$

Layer 1 recomputes its queries from the last token’s normalised embedding. Attention, the output projection, the residual connections and the MLP produce a new hidden state for that token. Layer 2 uses this hidden state to recompute its query vectors for position 255 and reads its cached keys and values. This continues through layer 28.

With an empty cache, layer 2 needs layer 1’s outputs for the first 255 tokens to build their keys and values. That dependency continues up to the final layer. Only there could we skip the first 255 queries if we needed just the next-token logits.

With keys and values already cached at every layer, we could skip the first 255 queries **in every layer**. Each layer would recompute only the final token’s queries because the original prefill pass did not cache them. This would reduce the number of positions processed from 256 to one while keeping all 28 layers.

## Block sharing and reference counting

:::{admonition} Question
:class: question

How can multiple sequences share a physical KV-cache block, and when does it become available for reuse?
:::

Suppose request P has processed a 256-token prompt in block 7. B arrives with the same 256 IDs followed by three more. B needs two logical blocks. If only one physical block is free, can the manager admit B? The answer depends on whether request P still holds block 7.

```python
# block_manager.py — BlockManager.can_allocate()
# Request P’s 256 IDs occupy block 7. B has the same prefix and three more IDs.
# Compare two cases with just one free ID. Request P either holds 7 or released it.
def can_allocate(self, seq: Sequence) -> int:
    h = -1
    num_cached_blocks = 0
    # Initially charge B two free IDs for its 259 positions.
    num_new_blocks = seq.num_blocks
    # Only the first of B’s two logical blocks is eligible for reuse.
    for i in range(seq.num_blocks - 1):
        token_ids = seq.block(i)
        h = self.compute_hash(token_ids, h)
        # B’s first 256 IDs give the same hash. The lookup finds block 7.
        block_id = self.hash_to_block_id.get(h, -1)
        # The token ID comparison checks for a hash collision.
        if block_id == -1 or self.blocks[block_id].token_ids != token_ids:
            break
        # The saved IDs agree. Both cases match 256 positions.
        num_cached_blocks += 1
        if block_id in self.used_block_ids:
            # If request P holds 7, B can share it. Only the suffix needs a free ID.
            # If request P released 7, skip this subtraction. B needs two free IDs.
            num_new_blocks -= 1

    # One free ID is enough only when the matching block is still in use.
    if len(self.free_block_ids) < num_new_blocks:
        # If free_block_ids = [7], then 1 < 2. B must wait.
        return -1
    # If request P holds 7 and free_block_ids = [11], return 1 reusable block.
    # Checking capacity leaves the free queue unchanged.
    return num_cached_blocks
```

`can_allocate()` starts with `num_new_blocks = seq.num_blocks`. For B this is 2. Every prefix match increases `num_cached_blocks`, but only a match in `used_block_ids` reduces `num_new_blocks`.

$$
N_{\text{free blocks required}}=N_{\text{logical blocks}}-N_{\text{matches in use}}.
$$

**Case 1 — Matched block is occupied.** If P still holds block 7, `free_block_ids = [11]` is sufficient. B can share block 7 and allocate block 11 to its suffix.

**Case 2 — Matched block is free; insufficient capacity.** If `free_block_ids = [7]`, B cannot proceed: reclaiming block 7 leaves no free block for its suffix. `can_allocate()` returns `-1`.

**Case 3 — Matched block is free; sufficient capacity.** If block 11 was already free when P released block 7, the free queue becomes `[11, 7]`. B can reclaim block 7 and allocate block 11 to its suffix.

`can_allocate()` considers three scenarios in this example, whereas `allocate()` has only two execution paths. Cases 1 and 3 both return `1`, indicating one reusable prefix block, and proceed to `allocate()`. Case 2 returns `-1` and does not proceed.

```python
# block_manager.py — BlockManager.allocate()
# B has a 256-token match and three new IDs.
h = -1

for i in range(num_cached_blocks):
    token_ids = seq.block(i)
    h = self.compute_hash(token_ids, h)
    block_id = self.hash_to_block_id[h]
    block = self.blocks[block_id]

    if block_id in self.used_block_ids:
        # CASE 1: Matched block is occupied.
        # P still holds block 7.
        # free_block_ids = [11].
        # P and B now share block 7.
        block.ref_count += 1  # 1 → 2

    else:
        # CASE 3: Matched block is free; sufficient capacity.
        # P has already released block 7.
        # free_block_ids = [11, 7].
        # B becomes the sole owner of block 7.
        block.ref_count = 1  # 0 → 1
        self.free_block_ids.remove(block_id)
        self.used_block_ids.add(block_id)

    # COMMON PATH: Both cases reuse block 7.
    # B's block_table = [7].
    # free_block_ids = [11].
    seq.block_table.append(block_id)

# Allocate a new block for token positions 256, 257 and 258.
for i in range(num_cached_blocks, seq.num_blocks):
    seq.block_table.append(self._allocate_block())

# B's block_table = [7, 11].
# free_block_ids = [].
seq.num_cached_tokens = num_cached_blocks * self.block_size
```

**Case 1 — The matched block is occupied.** Request P still holds block 7. Request B acquires a reference to the same block, increasing its reference count from 1 to 2. No free block is consumed by the prefix match.

**Case 3 — The matched block is free.** Request P has already released block 7, but its cached keys and values remain intact. Request B reclaims block 7, removing it by ID from the free queue and increasing its reference count from 0 to 1.

**Common path.** Both cases leave B with `block_table = [7]` and `free_block_ids = [11]`. Block 11 is then allocated to accommodate the three new tokens.

**A free match can be anywhere in the queue.** For each match, `allocate()` recomputes the prefix hash and looks up the physical block ID in `hash_to_block_id`. If the ID is 9 and the free queue is `[7, 9, 11, 3, …]`, `free_block_ids.remove(9)` leaves 7 at the front. `allocate()` adds 9 to the request’s block table with its cached keys and values intact.

Prefix-cache matching begins at logical block 0 and stops at the first cache miss. The reusable blocks therefore form a contiguous prefix, not an arbitrary collection of matching blocks. `num_cached_blocks` is both the number of reusable prefix blocks and the logical index of the first uncached block. This is why the second loop begins at `num_cached_blocks` and allocates blocks for the remaining suffix.

The final state is identical for B in both cases: `block_table = [7, 11]` and `num_cached_tokens = 256`. Its first new key and value vectors are written to physical slot $11\times256=2816$.

Case 1 shares occupied block 7, whereas Case 3 reclaims free block 7. In both cases, block 7’s existing KV representations are reused without copying or recomputation. Block 11, however, is allocated as new storage, and its KV representations for token positions 256–258 must be computed.

In Case 1, when request P releases its reference to the shared block, block 7’s reference count falls from 2 to 1. B can still read its prefix. Once B releases the last reference, block 7 returns to the free queue.
