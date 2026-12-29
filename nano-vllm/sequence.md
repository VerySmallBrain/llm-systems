# sequence.py: sequence representation and serialisation

:::{admonition} Overview
:class: overview

- A `Sequence` holds one request's token IDs, counts and block table.
- Logical blocks split the token history. The block table says which physical blocks hold them.
- During decode, workers are sent only the newest token ID, because the rest is already cached.
:::

Source file: [engine/sequence.py](https://github.com/GeeeekExplorer/nano-vllm/blob/main/nanovllm/engine/sequence.py).

## Sequence representation

A `Sequence` maintains the token IDs and execution state of an individual generation request. The scheduler, block manager and model runner use different fields of this object to determine what must be computed and where the resulting keys and values should be stored.

Consider a request B containing 259 prompt tokens.

```python
# sequence.py — Sequence.__init__()

self.seq_id = next(Sequence.counter)
self.status = SequenceStatus.WAITING

self.token_ids = copy(token_ids)  # [B0, ..., B258]
self.last_token = token_ids[-1]   # B258

self.num_tokens = len(self.token_ids)    # 259
self.num_prompt_tokens = len(token_ids)  # 259
self.num_cached_tokens = 0
self.num_scheduled_tokens = 0

self.is_prefill = True
self.block_table = []

self.temperature = sampling_params.temperature
self.max_tokens = sampling_params.max_tokens
self.ignore_eos = sampling_params.ignore_eos
```

The sequence initially knows all 259 prompt token IDs, but none of their keys and values have been computed or scheduled. Its block table is empty because no physical cache blocks have been assigned.

Each request also retains its own sampling temperature, maximum completion length and EOS termination preference.

### Updating the token history

Suppose the prefill pass completes and the sampler produces token $B_{259}$.

```python
# sequence.py — Sequence.append_token()

def append_token(self, token_id: int):
    self.token_ids.append(token_id)  # Append B259
    self.last_token = token_id       # B259
    self.num_tokens += 1             # 259 → 260

@property
def num_completion_tokens(self):
    return self.num_tokens - self.num_prompt_tokens
    # 260 - 259 = 1
```

The newly sampled token is now part of the sequence, although its keys and values have not yet been computed. At this point, `num_tokens = 260` and `num_cached_tokens = 259`.

The sequence's status and prefill flag serve different purposes. `status` describes its scheduling state, whereas `is_prefill` identifies whether its token history must be supplied for prefill or whether only its latest token is needed for decode. A sequence can already have `RUNNING` status during its final prefill pass.

`is_finished` reads the status on behalf of the engine.

```python
# sequence.py — Sequence.is_finished

@property
def is_finished(self):
    return self.status == SequenceStatus.FINISHED
```

`LLMEngine.step()` uses it to pick out the sequences that have just finished. `LLMEngine.is_finished()` has the same name but asks a different question, whether every request has finished.

### Logical block representation

The sequence also provides properties for determining its logical block requirements.

```python
# sequence.py — Sequence block properties
# B now contains 260 token IDs.

@property
def num_blocks(self):
    return (self.num_tokens + self.block_size - 1) // self.block_size
    # (260 + 256 - 1) // 256 = 2

@property
def last_block_num_tokens(self):
    return self.num_tokens - (self.num_blocks - 1) * self.block_size
    # 260 - (2 - 1) * 256 = 4

def block(self, i):
    assert 0 <= i < self.num_blocks
    return self.token_ids[i*self.block_size:(i+1)*self.block_size]
    # block(1) = token_ids[256:512]
    #          = [B256, B257, B258, B259]
```

These properties describe the logical partition of the token history. In contrast, `block_table = [7, 11]` identifies the physical cache blocks assigned to those logical blocks.

The allocation and release of physical blocks are handled separately by the block manager.

## Sequence serialisation

:::{admonition} Question
:class: question

Why must sequences be serialised, and why does a worker need only the latest token ID during decode?
:::

In multi-GPU execution, rank 0 sends a command such as `["run", [A, B], True]` to the other three ranks. The model weights and KV-cache tensors already reside on their respective GPUs and are not transferred. Apart from the method name and prefill flag, the command only needs to carry the selected sequences.

The workers run in separate Python processes and cannot directly access rank 0's `Sequence` objects. Serialisation converts those objects into bytes that can be written to shared memory; deserialisation reconstructs independent objects in the receiving processes.

Rank 0 retains the complete sequence state for scheduling and block management. A worker only needs the information required for the current forward pass, including the counts and block table that identify positions in its own local KV cache.

During prefill, the worker needs the IDs of the scheduled tokens. During decode, only the newest token ID is needed because the preceding positions' keys and values are already cached locally. Transmitting the entire, growing token history on every decode step would therefore be redundant.

Suppose B has a 259-token prompt, 256 cached positions and `block_table = [7, 11]`. Rank 0 sends B to all three workers for prefill and again for its first decode step; follow rank 2 as a representative worker.

Let $N$ count the known IDs, $N_{\text{prompt}}$ the original prompt IDs, $C$ the cached positions and $S$ the positions scheduled for this pass. Prefill computes the three remaining prompt positions, then rank 0 appends the sampled token $B_{259}$. The scheduler assigns that single token to the next decode pass.

$$
\begin{aligned}
(N,N_{\text{prompt}},C,S)_{\text{prefill}}&=(259,259,256,3),\\
(N,N_{\text{prompt}},C,S)_{\text{decode}}&=(260,259,259,1).
\end{aligned}
$$

`pickle.dumps()` invokes `Sequence.__getstate__()` on rank 0 to select which fields to serialise. On rank 2, `pickle.loads()` invokes `__setstate__()` to restore those fields without calling `Sequence.__init__()`.

```python
# sequence.py — Sequence.__getstate__, __setstate__, __getitem__, __len__

# Rank 0: select the fields included in the serialised sequence.
def __getstate__(self):
    # Prefill: is_prefill = True  -> [B0, ..., B258] (259 IDs).
    # Decode:  is_prefill = False -> B259 (one ID).
    last_state = self.last_token if not self.is_prefill else self.token_ids
    # Prefill tuple: (259, 259, 256, 3, [7, 11], [B0, ..., B258]).
    # Decode tuple:  (260, 259, 259, 1, [7, 11], B259).
    return (
        self.num_tokens,             # 259 -> 260 known IDs.
        self.num_prompt_tokens,      # 259 -> 259 prompt IDs.
        self.num_cached_tokens,      # 256 -> 259 cached positions.
        self.num_scheduled_tokens,   # 3   -> 1 scheduled positions.
        self.block_table,            # [7, 11] in both messages.
        last_state                   # 259 IDs -> one ID (B259).
    )

# Rank 2: restore the six fields into a new, local Sequence object.
def __setstate__(self, state):
    # Unpack the received tuple; __init__() is not called.
    (
        self.num_tokens,             # 259 (prefill) or 260 (decode).
        self.num_prompt_tokens,      # 259 in both cases.
        self.num_cached_tokens,      # 256 or 259.
        self.num_scheduled_tokens,   # 3 or 1.
        self.block_table,            # [7, 11].
        last_state                   # List of IDs or a single integer ID.
    ) = state
    if isinstance(last_state, list):
        # Prefill: restore all 259 prompt IDs for positional slicing.
        self.token_ids = last_state
        self.last_token = self.token_ids[-1]   # B258.
    else:
        # Decode: earlier IDs are not present in the received message.
        self.token_ids = []                   # Length 0, not 260.
        self.last_token = last_state          # B259.

# The runner uses these accessors on the reconstructed object.
def __getitem__(self, key):
    # Prefill: seq[256:259] returns [B256, B257, B258].
    return self.token_ids[key]

def __len__(self):
    # Prefill: len(seq) = 259. Decode: len(seq) = 260,
    # even though len(seq.token_ids) = 0 during decode.
    return self.num_tokens
```

The first five fields describe the sequence's lengths and physical block allocation. The sixth field is the token data: a full list during prefill and a single integer during decode. The branch in `__setstate__()` identifies which representation was received by checking its type.

Although only three prompt IDs require computation in this example, prefill receives the entire list so the runner can slice it using the original sequence positions. Decode restores an empty `token_ids` list but retains `num_tokens = 260`, which is why `len(seq)` still returns 260.

The following excerpts show how rank 2 consumes the reconstructed sequence in each pass.

```python
# model_runner.py — ModelRunner.prepare_prefill() and prepare_decode()

# PREFILL — B: 259 known IDs, 256 cached positions, 3 scheduled.
start = seq.num_cached_tokens          # 256.
seqlen_q = seq.num_scheduled_tokens    # 3 new queries.
end = start + seqlen_q                 # 256 + 3 = 259.
seqlen_k = end                         # 259 key positions, including prefix.
# seq[256:259] invokes __getitem__() on the restored list.
input_ids.extend(seq[start:end])       # [B256, B257, B258].
positions.extend(range(start, end))    # [256, 257, 258].

# DECODE — B: 260 known IDs, 259 cached positions, 1 scheduled.
# token_ids = []; last_token = B259; block_table = [7, 11].
input_ids.append(seq.last_token)       # Input ID = B259.
positions.append(len(seq) - 1)         # Position = 260 - 1 = 259.
context_lens.append(len(seq))          # 260 positions, including B259.
# Block 11 holds four known IDs (260 - 256 = 4).
# Write the newest K and V at offset 3 in block 11 on this GPU.
slot_mapping.append(
    seq.block_table[-1] * self.block_size  # 11 * 256 = 2816.
    + seq.last_block_num_tokens - 1       # + 4 - 1 = 2819.
)
```

In prefill, the three new tokens occupy positions 256–258 while their attention can use the cached prefix. In decode, the worker needs only $B_{259}$, its position 259, its context length 260 and the block information. The slot calculation uses the restored sequence length, not the discarded ID list.

Physical block IDs 7 and 11 refer to the corresponding locations on every GPU's local KV cache, each containing that rank's own KV heads. No earlier token IDs or KV-cache tensors need to be retransmitted for this decode pass.

The worker receives `is_prefill` separately as an argument to `ModelRunner.run()`, so it can select the correct preparation method even though `__setstate__()` does not restore `seq.is_prefill`. Rank 0 continues to retain the original, complete sequence.
