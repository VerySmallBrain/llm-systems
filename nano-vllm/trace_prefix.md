# Trace 2: prefix caching

:::{admonition} Overview
:class: overview

- One request whose first 256 tokens match a prompt that the engine has already run.
- Two steps: a prefill of only three positions, then one decode.
- The sections match those of {doc}`Trace 1 <trace_ordinary>`, so each function can be compared directly.
:::

Trace 1 ended with P finished and its cache blocks released, but not erased. This trace starts from that state and follows a request that can use what P left behind.

## The request

:::{admonition} Question
:class: question

What changes in each function when part of a prompt has already been computed?
:::

Request B has a 259-token prompt, $B_0$ through $B_{258}$, and may generate two tokens. Its first 256 token IDs are the same as P’s whole prompt. Only the last three are new.

```python
# Your own script, such as example.py
llm = LLM(path, ...)

# Trace 1: P runs first and fills block 7.
P = [...]  # The 256 token IDs P_0 to P_255.
llm.generate([P], SamplingParams(max_tokens=3))

# Trace 2: a second call on the same llm.
prompt = P + [...]  # Followed by three more.
sampling_params = SamplingParams(max_tokens=2)
outputs = llm.generate([prompt], sampling_params)
```

Both calls must use the same `llm` object, because the cache is lost when the script ends.

Trace 1 left three things that matter here.

- The free block IDs are `[11, 3, 9, 7]`.
- Block 7 has no owner, but it still holds 256 rows of keys and values in every layer on every GPU.
- `hash_to_block_id` still maps the hash of P’s prompt, which we call $h_0$, to block 7.

As in Trace 1, $N$ is `seq.num_tokens`, $C$ is `seq.num_cached_tokens` and $S$ is `seq.num_scheduled_tokens`. The engine calls `step()` twice. Each row shows B after `schedule()` returns and before the model runs.

| Step | $N,C,S$ | Block table | Writes | Count | Then |
|---|---|---|---|---|---|
| `[1]` Prefill | 259, 256, 3 | `[7, 11]` | positions 256–258, slots 2816–2818 | +3 | append $B_{259}$ |
| `[2]` Decode | 260, 259, 1 | `[7, 11]` | position 259, slot 2819 | -1 | append $B_{260}$ and finish |

## `add_request()`: the starting state

```python
# llm_engine.py — LLMEngine.add_request()
def add_request(self, prompt: str | list[int], sampling_params: SamplingParams):
    # B’s prompt is already a list of IDs, so skip the tokenizer.
    if isinstance(prompt, str):
        prompt = self.tokenizer.encode(prompt)
    seq = Sequence(prompt, sampling_params)
    # waiting = [B], running = [].
    self.scheduler.add(seq)
```

```python
# sequence.py — Sequence.__init__()
self.seq_id = next(Sequence.counter)
self.status = SequenceStatus.WAITING
self.token_ids = copy(token_ids)  # [B_0, ..., B_258]
self.last_token = token_ids[-1]   # B_258
# N = 259 known IDs, all supplied by the prompt.
self.num_tokens = len(self.token_ids)
# This stays at 259.
self.num_prompt_tokens = len(token_ids)
# C = 0, although block 7 already holds what B needs.
self.num_cached_tokens = 0
# S = 0 positions have been assigned to a step.
self.num_scheduled_tokens = 0
self.is_prefill = True
self.block_table = []
self.temperature = sampling_params.temperature  # 1.0
self.max_tokens = sampling_params.max_tokens    # 2
self.ignore_eos = sampling_params.ignore_eos    # False
```

B starts with $(N,C,S)=(259,0,0)$. At this point it looks like any prompt that the engine has never seen. The constructor does not search the cache, so $C$ is 0. The match is found later, when the scheduler considers B.

Its IDs span two logical blocks, because $(259+255)//256=2$. The first holds 256 IDs and the second holds three.

## `step()`: one pass through the engine

```python
# llm_engine.py — LLMEngine.step()
def step(self):
    # [1] Returns ([B], True).
    # [2] Returns ([B], False).
    seqs, is_prefill = self.scheduler.schedule()
    # [1] B has S = 3, so num_tokens = 3.
    # [2] The batch holds one sequence, so num_tokens = -1.
    num_tokens = sum(seq.num_scheduled_tokens for seq in seqs) if is_prefill else -len(seqs)
    # [1] Returns [B_259]. [2] Returns [B_260].
    token_ids = self.model_runner.call("run", seqs, is_prefill)
    # Update N, C and S on the B that schedule() returned.
    self.scheduler.postprocess(seqs, token_ids, is_prefill)
    # [1] B has not finished, so outputs = [].
    # [2] B has finished: [(B’s ID, [B_259, B_260])].
    outputs = [(seq.seq_id, seq.completion_token_ids) for seq in seqs if seq.is_finished]
    # [1] ([], 3). [2] ([(B’s ID, [...])], -1).
    return outputs, num_tokens
```

**`[1]` Prefill.** The prompt has 259 tokens, but the count is +3. It measures the positions that run in this step. P’s first step returned +256 for a shorter prompt.

**`[2]` Decode.** The count is -1, as it was for P. The cached prefix makes no difference to a decode step.

## `schedule()`: choosing the batch

```python
# scheduler.py — Scheduler.schedule()
def schedule(self) -> tuple[list[Sequence], bool]:
    scheduled_seqs = []
    num_batched_tokens = 0

    # prefill
    # [1] waiting = [B], so enter the loop.
    # [2] waiting = [], so go on to decode.
    while self.waiting and len(scheduled_seqs) < self.max_num_seqs:
        seq = self.waiting[0]
        # [1] 16,384 - 0 = 16,384 positions are available.
        remaining = self.max_num_batched_tokens - num_batched_tokens
        if remaining == 0:
            break
        # [1] seq.block_table == [], so enter this branch.
        if not seq.block_table:
            # [1] Block 7 matches B’s first 256 IDs. The result is 1.
            num_cached_blocks = self.block_manager.can_allocate(seq)
            # [1] 1 == -1 is false. Keep going.
            if num_cached_blocks == -1:
                break
            # [1] num_tokens = 259 - 1 * 256 = 3.
            num_tokens = seq.num_tokens - num_cached_blocks * self.block_size
        else:
            # B never reaches this line.
            num_tokens = seq.num_tokens - seq.num_cached_tokens
        # [1] 16384 < 3 is false. All three positions fit.
        if remaining < num_tokens and scheduled_seqs:
            break
        if not seq.block_table:
            # [1] block_table = [7, 11], free = [3, 9]. C: 0 -> 256.
            self.block_manager.allocate(seq, num_cached_blocks)
        # [1] S = min(3, 16384) = 3.
        seq.num_scheduled_tokens = min(num_tokens, remaining)
        num_batched_tokens += seq.num_scheduled_tokens
        # [1] 256 + 3 == 259. Move B to running.
        if seq.num_cached_tokens + seq.num_scheduled_tokens == seq.num_tokens:
            seq.status = SequenceStatus.RUNNING
            self.waiting.popleft()    # waiting = [].
            self.running.append(seq)  # running = [B].
        scheduled_seqs.append(seq)

    if scheduled_seqs:
        # [1] Return ([B], True).
        return scheduled_seqs, True

    # decode
    # [2] running = [B].
    while self.running and len(scheduled_seqs) < self.max_num_seqs:
        seq = self.running.popleft()
        # [2] 260 % 256 == 4, so B needs no new block.
        # can_append(B) is True, so skip the loop body.
        while not self.block_manager.can_append(seq):
            if self.running:
                self.preempt(self.running.pop())
            else:
                self.preempt(seq)
                break
        else:
            # [2] S: 0 -> 1.
            seq.num_scheduled_tokens = 1
            # [2] True -> False.
            seq.is_prefill = False
            # [2] block_table stays [7, 11].
            self.block_manager.may_append(seq)
            scheduled_seqs.append(seq)
    assert scheduled_seqs
    # [2] Put B back: running = [B].
    self.running.extendleft(reversed(scheduled_seqs))
    # [2] Return ([B], False).
    return scheduled_seqs, False
```

**`[1]` Only three positions need computation.** B takes the same branches as P did. The difference is a single value: `can_allocate()` returns `1` instead of `0`. One reusable block covers 256 positions, so `num_tokens` is $259-1\times256=3$.

`allocate()` then sets $C$ to 256, and `min(3, 16384)` sets $S$ to 3. Because $C+S=256+3=N$, B moves to the running queue. It leaves with $(259,256,3)$ and the block table `[7, 11]`.

**`[2]` B stays in the same block.** B arrives with $(260,259,0)$. The remainder $260\bmod256=4$ means that its newest token is the fourth in block 11, so no block is needed. It leaves with $(260,259,1)$.

### Inside `can_allocate()` and `allocate()`

The match is found and claimed in the block manager, during step `[1]`.

```python
# block_manager.py — BlockManager.can_allocate()
def can_allocate(self, seq: Sequence) -> int:
    h = -1
    num_cached_blocks = 0
    # B spans two logical blocks.
    num_new_blocks = seq.num_blocks
    # range(2 - 1) visits logical block 0 only.
    for i in range(seq.num_blocks - 1):
        # B_0 to B_255, the same 256 IDs as P’s prompt.
        token_ids = seq.block(i)
        # The same IDs give the same hash, h0.
        h = self.compute_hash(token_ids, h)
        # The dictionary still maps h0 to block 7.
        block_id = self.hash_to_block_id.get(h, -1)
        # Block 7’s saved IDs equal B’s, so do not break.
        if block_id == -1 or self.blocks[block_id].token_ids != token_ids:
            break
        num_cached_blocks += 1
        # Block 7 is free, not in use, so num_new_blocks stays at 2.
        if block_id in self.used_block_ids:
            num_new_blocks -= 1
    # 4 < 2 is false. B fits.
    if len(self.free_block_ids) < num_new_blocks:
        return -1
    # Return 1.
    return num_cached_blocks
```

```python
# block_manager.py — BlockManager.allocate()
def allocate(self, seq: Sequence, num_cached_blocks: int):
    assert not seq.block_table
    h = -1
    # range(1) claims logical block 0 from the cache.
    for i in range(num_cached_blocks):
        token_ids = seq.block(i)
        h = self.compute_hash(token_ids, h)
        block_id = self.hash_to_block_id[h]  # 7
        block = self.blocks[block_id]
        if block_id in self.used_block_ids:
            # Not taken. P has already released block 7.
            block.ref_count += 1
        else:
            block.ref_count = 1
            # [11, 3, 9, 7] -> [11, 3, 9]
            self.free_block_ids.remove(block_id)
            self.used_block_ids.add(block_id)
        seq.block_table.append(block_id)     # [7]
    # range(1, 2) takes a fresh block for logical block 1.
    for i in range(num_cached_blocks, seq.num_blocks):
        # Take 11 from the front: free = [3, 9], block_table = [7, 11].
        seq.block_table.append(self._allocate_block())
    # C = 1 * 256 = 256.
    seq.num_cached_tokens = num_cached_blocks * self.block_size
```

Block 7 is at the back of the free queue, but `remove()` finds it by its ID. Its keys and values are left alone. Block 11 is different: `_allocate_block()` takes it from the front and clears its old hash, because B will overwrite it.

**B’s $C$ rises before the model has run for it.** P’s $C$ reached 256 in `postprocess()`, after the model had computed 256 rows. B’s is set here, by a multiplication. [Prefix matching](block_manager.md#prefix-matching) explains why equal hashes are followed by a comparison of the IDs.

**What if B’s prompt ended at 256 tokens?** `range(seq.num_blocks - 1)` would be `range(0)`, the search would not run and all 256 positions would be computed again. [The final prompt block](block_manager.md#the-final-prompt-block) explains why.

## `call()`: sending B to the workers

```python
# model_runner.py — ModelRunner.call(), on rank 0
def call(self, method_name, *args):
    # method_name = "run" on both steps.
    # [1] args = ([B], True). [2] args = ([B], False).
    if self.world_size > 1 and self.rank == 0:
        self.write_shm(method_name, *args)
    method = getattr(self, method_name, None)
    # Equivalent to self.run([B], is_prefill).
    return method(*args)
```

```python
# sequence.py — Sequence.__getstate__()
def __getstate__(self):
    # [1] is_prefill is True, so send all 259 IDs.
    # [2] Send one ID, B_259.
    last_state = self.last_token if not self.is_prefill else self.token_ids
    # [1] (259, 259, 256, 3, [7, 11], [B_0, ..., B_258])
    # [2] (260, 259, 259, 1, [7, 11], B_259)
    return (self.num_tokens, self.num_prompt_tokens, self.num_cached_tokens, self.num_scheduled_tokens, self.block_table, last_state)
```

**`[1]` The step is smaller, but the message is not.** The workers receive all 259 IDs, although only three will enter the model. `__getstate__()` looks at `is_prefill`, not at $C$. The values $C=256$ and $S=3$ in the same message tell each worker which three to take.

**`[2]`** The workers receive one ID, as they did for P.

## `prepare_prefill()` and `prepare_decode()`: building the inputs

### Prefill, on step `[1]`

```python
# model_runner.py — ModelRunner.prepare_prefill()
for seq in seqs:
    # start = C = 256
    start = seq.num_cached_tokens
    # S = 3 queries
    seqlen_q = seq.num_scheduled_tokens
    # 256 + 3 = 259
    end = start + seqlen_q
    # 259 keys, from position 0 to the end.
    seqlen_k = end
    # seq[256:259] is B_256, B_257 and B_258.
    input_ids.extend(seq[start:end])
    # 256, 257, 258
    positions.extend(range(start, end))
    # [0, 3]
    cu_seqlens_q.append(cu_seqlens_q[-1] + seqlen_q)
    # [0, 259]
    cu_seqlens_k.append(cu_seqlens_k[-1] + seqlen_k)
    # 3 and 259
    max_seqlen_q = max(seqlen_q, max_seqlen_q)
    max_seqlen_k = max(seqlen_k, max_seqlen_k)
    if not seq.block_table:    # warmup
        continue
    # 256 // 256 = 1
    start_block = start // self.block_size
    # (259 + 255) // 256 = 2
    end_block = (end + self.block_size - 1) // self.block_size
    # range(1, 2) visits logical block 1 only.
    for i in range(start_block, end_block):
        # Logical block 1 is physical block 11. 11 * 256 = 2816.
        slot_start = seq.block_table[i] * self.block_size
        if i == start_block:
            # 2816 + 256 % 256 = 2816
            slot_start += start % self.block_size
        # 1 != 2 - 1 is false, so take the else branch.
        if i != end_block - 1:
            slot_end = seq.block_table[i] * self.block_size + self.block_size
        else:
            # 2816 + 259 - 1 * 256 = 2819
            slot_end = seq.block_table[i] * self.block_size + end - i * self.block_size
        # Slots 2816, 2817 and 2818.
        slot_mapping.extend(range(slot_start, slot_end))
# 259 > 3 is true: earlier keys are needed.
if cu_seqlens_k[-1] > cu_seqlens_q[-1]:    # prefix cache
    # block_tables = [[7, 11]]
    block_tables = self.prepare_block_tables(seqs)
# ... convert the lists to tensors
set_context(True, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k, slot_mapping, None, block_tables)
return input_ids, positions
```

For P, `start` was 0 and `seqlen_q` equalled `seqlen_k`. Here they separate: $N_q=S=3$ and $N_k=C+S=259$.

Two results follow. The loop over blocks begins at logical block 1, so no slot in block 7 is written. The last condition is now true, so the block table joins the context and tells attention where to find the 256 keys that are missing from this batch.

### Decode, on step `[2]`

```python
# model_runner.py — ModelRunner.prepare_decode()
for seq in seqs:
    # B_259
    input_ids.append(seq.last_token)
    # 260 - 1 = 259
    positions.append(len(seq) - 1)
    # 260, including B_259.
    context_lens.append(len(seq))
    # Block 11 holds 4 of B’s IDs. 11 * 256 + 4 - 1 = 2819.
    slot_mapping.append(seq.block_table[-1] * self.block_size + seq.last_block_num_tokens  - 1)
# ... convert the lists to tensors
# block_tables = [[7, 11]]
block_tables = self.prepare_block_tables(seqs)
set_context(False, slot_mapping=slot_mapping, context_lens=context_lens, block_tables=block_tables)
return input_ids, positions
```

$B_{259}$ goes to slot 2819, next to the three slots written in step `[1]`. The one query can use $N_k=259+1=260$ keys. The first 256 were computed for P, the next three in step `[1]`, and the last is its own.

## `run()`: running the model and sampling

```python
# model_runner.py — ModelRunner.run()
def run(self, seqs: list[Sequence], is_prefill: bool) -> list[int]:
    # [1] Three IDs and three positions. [2] One of each.
    input_ids, positions = self.prepare_prefill(seqs) if is_prefill else self.prepare_decode(seqs)
    # Rank 0 holds B’s temperature, 1.0. The workers hold None.
    temperatures = self.prepare_sample(seqs) if self.rank == 0 else None
    # [1] Run the model’s forward pass directly.
    # [2] Replay the CUDA graph for a batch of one (the default).
    logits = self.run_model(input_ids, positions, is_prefill)
    # Rank 0: [1] [B_259]. [2] [B_260]. Workers: None.
    token_ids = self.sampler(logits, temperatures).tolist() if self.rank == 0 else None
    reset_context()
    return token_ids
```

| | `[1]` | `[2]` |
|---|---|---|
| Input embeddings | $(3,1024)$ | $(1,1024)$ |
| Queries, $N_q$ | 3 | 1 |
| Keys available, $N_k$ | 259 | 260 |
| Rows of K and V written in each layer | 3 | 1 |
| Row that the LM head uses | 2 | 0 |
| Logits on rank 0 | $(1,151936)$ | $(1,151936)$ |

**`[1]`** The model processes three rows, but all three queries can attend to the whole prefix. $B_{256}$ can use 257 keys, $B_{257}$ can use 258 and $B_{258}$ can use 259. The LM head takes the last of the three hidden states and predicts position 259. The sample becomes $B_{259}$.

This prediction uses the same context as a full prefill of 259 tokens would. The cache changed how many rows were computed, not what the last token could see.

**`[2]`** $B_{259}$ enters the model, and the sample becomes $B_{260}$.

## `postprocess()`: updating B

```python
# scheduler.py — Scheduler.postprocess()
def postprocess(self, seqs: list[Sequence], token_ids: list[int], is_prefill: bool):
    for seq, token_id in zip(seqs, token_ids):
        # [1] Full blocks: 256 // 256 = 1 before, 259 // 256 = 1 after.
        # [2] 259 // 256 = 1 before, 260 // 256 = 1 after.
        # Neither step fills a block, so there is nothing to record.
        self.block_manager.hash_blocks(seq)
        # [1] C = 256 + 3 = 259.
        # [2] C = 259 + 1 = 260.
        seq.num_cached_tokens += seq.num_scheduled_tokens
        # S = 0 after both steps.
        seq.num_scheduled_tokens = 0
        # [1] 259 < 259 is false. Keep the sample.
        # [2] is_prefill is False. Keep the sample.
        if is_prefill and seq.num_cached_tokens < seq.num_tokens:
            continue
        # [1] N = 260. [2] N = 261.
        seq.append_token(token_id)
        # Neither sample is EOS.
        # [1] 260 - 259 = 1 completion token. 1 == 2 is false.
        # [2] 261 - 259 = 2 completion tokens. 2 == 2 is true.
        if (not seq.ignore_eos and token_id == self.eos) or seq.num_completion_tokens == seq.max_tokens:
            # Only [2] reaches these lines.
            seq.status = SequenceStatus.FINISHED
            # Release 11, then 7. free = [3, 9, 11, 7].
            # block_table = [] and C = 0.
            self.block_manager.deallocate(seq)
            self.running.remove(seq)  # running = [].
```

| After step | $N,C,S$ | Status | Block table | Free blocks |
|---|---|---|---|---|
| `[1]` | 260, 259, 0 | `RUNNING` | `[7, 11]` | `[3, 9]` |
| `[2]` | 261, 0, 0 | `FINISHED` | `[]` | `[3, 9, 11, 7]` |

**`[1]`** $C$ rises from 256 to 259, by the three rows computed in this step. No hash is recorded. Block 7 already has one from Trace 1, and block 11 holds only three rows.

**`[2]`** $B_{260}$ is the second completion token, so B finishes. As with P, the last sample is never processed.

Block 7 returns to the free queue for the second time with its hash and its rows unchanged. A third request with the same first 256 tokens could use it in the same way. Block 11 never filled, so its rows cannot be matched and will be overwritten.

## Back in `generate()`: the result

```python
# llm_engine.py — LLMEngine.generate()
outputs = {}
prefill_throughput = decode_throughput = 0.
# Before [1], waiting = [B]. Before [2], running = [B].
# After [2], both queues are empty and the loop ends.
while not self.is_finished():
    t = perf_counter()
    # [1] ([], 3). [2] ([(B’s ID, [...])], -1).
    output, num_tokens = self.step()
    if num_tokens > 0:
        # [1] Three positions divided by the time taken.
        prefill_throughput = num_tokens / (perf_counter() - t)
    else:
        # [2] One token divided by the time taken.
        decode_throughput = -num_tokens / (perf_counter() - t)
    # ... show both figures on the progress bar
    # [1] output = [], so this loop does not run.
    # [2] Store B’s result. The bar moves from 0 to 1 of 1.
    for seq_id, token_ids in output:
        outputs[seq_id] = token_ids
        pbar.update(1)
pbar.close()
outputs = [outputs[seq_id] for seq_id in sorted(outputs.keys())]
# [{"text": "...", "token_ids": [B_259, B_260]}]
outputs = [{"text": self.tokenizer.decode(token_ids), "token_ids": token_ids} for token_ids in outputs]
return outputs
```

Nothing in the result shows that part of the prompt came from the cache. The prefill figure can even look worse than P’s, because it divides three positions by the time of a whole step.

The saving is in the work. The model processed $3+1=4$ positions for B. Without the cached prefix, it would have processed $259+1=260$.
