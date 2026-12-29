# Trace 4: preemption and recovery

:::{admonition} Overview
:class: overview

- Two requests share a cache with room for only one of them to continue.
- Five steps: two prefills, a decode that preempts B, a second prefill for B, and B’s last decode.
- The sections match those of {doc}`Trace 1 <trace_ordinary>`, so each function can be compared directly.
:::

In the first three traces, every request kept its cache blocks until it finished. Here B loses its blocks halfway through and has to rebuild them. [Sequence preemption](scheduler.md#sequence-preemption) in {doc}`scheduler.py <scheduler>` explains the rules. This chapter follows the same two requests through every function.

## The requests

:::{admonition} Question
:class: question

What survives in each function when a running request loses its cache, and how does it resume?
:::

A has a 256-token prompt and may generate two tokens. B has a 259-token prompt and may generate three. B’s first 256 token IDs are the same as A’s whole prompt. They arrive in the same call.

```python
# Inference script
prompts = [[...], [...]]  # 256 token IDs for A and 259 for B.
sampling_params = [SamplingParams(max_tokens=2), SamplingParams(max_tokens=3)]
outputs = llm.generate(prompts, sampling_params)
```

For this example, the whole cache has only two blocks. We keep the IDs from the earlier chapters, so the free queue is `[7, 11]`. Neither block holds a prefix that A or B can use.

As in Trace 1, $N$ is `seq.num_tokens`, $C$ is `seq.num_cached_tokens` and $S$ is `seq.num_scheduled_tokens`. The engine calls `step()` five times. Each row shows the state after `schedule()` returns and before the model runs.

| Step | Batch | A’s $N,C,S$ | A’s blocks | B’s $N,C,S$ | B’s blocks | Count | Then |
|---|---|---|---|---|---|---|---|
| `[1]` Prefill | A | 256, 0, 256 | `[7]` | 259, 0, 0 | `[]` | +256 | append $A_{256}$ |
| `[2]` Prefill | B | 257, 256, 0 | `[7]` | 259, 256, 3 | `[7, 11]` | +3 | append $B_{259}$ |
| `[3]` Decode | A | 257, 256, 1 | `[7, 11]` | 260, 0, 0 | `[]` | -1 | append $A_{257}$, A finishes |
| `[4]` Prefill | B | finished | `[]` | 260, 256, 4 | `[7, 11]` | +4 | append $B_{260}$ |
| `[5]` Decode | B | finished | `[]` | 261, 260, 1 | `[7, 11]` | -1 | append $B_{261}$, B finishes |

B is preempted at the start of step `[3]`.

## `add_request()`: the starting state

```python
# llm_engine.py — LLMEngine.add_request()
def add_request(self, prompt: str | list[int], sampling_params: SamplingParams):
    if isinstance(prompt, str):
        prompt = self.tokenizer.encode(prompt)
    seq = Sequence(prompt, sampling_params)
    # After A: waiting = [A]. After B: waiting = [A, B].
    self.scheduler.add(seq)
```

```python
# sequence.py — Sequence.__init__()
# A receives the smaller ID.
self.seq_id = next(Sequence.counter)
self.status = SequenceStatus.WAITING
self.token_ids = copy(token_ids)
self.last_token = token_ids[-1]   # A_255 and B_258.
# N = 256 for A and 259 for B.
self.num_tokens = len(self.token_ids)
# These never change, even when B is preempted.
self.num_prompt_tokens = len(token_ids)
self.num_cached_tokens = 0
self.num_scheduled_tokens = 0
self.is_prefill = True
self.block_table = []
self.temperature = sampling_params.temperature  # 1.0
self.max_tokens = sampling_params.max_tokens    # 2 for A, 3 for B.
self.ignore_eos = sampling_params.ignore_eos    # False
```

A starts with $(256,0,0)$ and B with $(259,0,0)$. A’s prompt needs one block and B’s needs two. The cache has two blocks in total, so both can fit only if they share.

## `step()`: one pass through the engine

```python
# llm_engine.py — LLMEngine.step()
def step(self):
    # [1] ([A], True). [2] ([B], True). [3] ([A], False).
    # [4] ([B], True). [5] ([B], False).
    seqs, is_prefill = self.scheduler.schedule()
    # [1] 256. [2] 3. [3] -1. [4] 4. [5] -1.
    num_tokens = sum(seq.num_scheduled_tokens for seq in seqs) if is_prefill else -len(seqs)
    # [1] [A_256]. [2] [B_259]. [3] [A_257]. [4] [B_260]. [5] [B_261].
    token_ids = self.model_runner.call("run", seqs, is_prefill)
    self.scheduler.postprocess(seqs, token_ids, is_prefill)
    # [3] A has finished. [5] B has finished. Otherwise outputs = [].
    outputs = [(seq.seq_id, seq.completion_token_ids) for seq in seqs if seq.is_finished]
    # [1] ([], 256). [2] ([], 3). [3] ([A’s], -1). [4] ([], 4). [5] ([B’s], -1).
    return outputs, num_tokens
```

**`[1]` and `[2]`** Each request has its own prefill step.

**`[3]`** This is the step in which B is preempted, but nothing here shows it. `schedule()` returns `[A]`, so `step()` runs a batch of one and collects A’s result. B is not in `seqs`, and no value that `step()` returns refers to it.

**`[4]`** B appears in a prefill batch for the second time. The count is +4.

**`[5]`** B finishes with three completion tokens, the same number it would have had without the interruption.

## `schedule()`: choosing the batch

```python
# scheduler.py — Scheduler.schedule()
def schedule(self) -> tuple[list[Sequence], bool]:
    scheduled_seqs = []
    num_batched_tokens = 0

    # prefill
    # [1] waiting = [A, B]. [2] waiting = [B]. [4] waiting = [B].
    # [3, 5] waiting = [], so go on to decode.
    while self.waiting and len(scheduled_seqs) < self.max_num_seqs:
        # [1] A, then B. [2, 4] B.
        seq = self.waiting[0]
        # [1] A: 16,384. B: 16,384 - 256 = 16,128. [2, 4] B: 16,384.
        remaining = self.max_num_batched_tokens - num_batched_tokens
        if remaining == 0:
            break
        # The block table is empty every time, including on [4].
        if not seq.block_table:
            # [1] A: 0. B: -1, because it needs two blocks and one is free.
            # [2] B: 1. Block 7 now has a hash that matches.
            # [4] B: 1. Block 7 still matches.
            num_cached_blocks = self.block_manager.can_allocate(seq)
            if num_cached_blocks == -1:
                # [1] B stops here. It has not changed.
                break
            # [1] A: 256 - 0 * 256 = 256.
            # [2] B: 259 - 1 * 256 = 3.
            # [4] B: 260 - 1 * 256 = 4.
            num_tokens = seq.num_tokens - num_cached_blocks * self.block_size
        else:
            # Not reached in this trace.
            num_tokens = seq.num_tokens - seq.num_cached_tokens
        # Everything fits in the token limit on every step.
        if remaining < num_tokens and scheduled_seqs:
            break
        if not seq.block_table:
            # [1] A: block_table = [7], free = [11].
            # [2] B: block_table = [7, 11], free = []. C = 256.
            # [4] B: block_table = [7, 11], free = []. C = 256.
            self.block_manager.allocate(seq, num_cached_blocks)
        # [1] A: S = 256. [2] B: S = 3. [4] B: S = 4.
        seq.num_scheduled_tokens = min(num_tokens, remaining)
        num_batched_tokens += seq.num_scheduled_tokens
        # [1] A: 0 + 256 == 256. [2] B: 256 + 3 == 259.
        # [4] B: 256 + 4 == 260. True each time.
        if seq.num_cached_tokens + seq.num_scheduled_tokens == seq.num_tokens:
            seq.status = SequenceStatus.RUNNING
            self.waiting.popleft()
            # [1] running = [A]. [2] running = [A, B]. [4] running = [B].
            self.running.append(seq)
        scheduled_seqs.append(seq)

    if scheduled_seqs:
        # [1] ([A], True). [2, 4] ([B], True).
        return scheduled_seqs, True

    # decode
    # [3] running = [A, B]. [5] running = [B].
    while self.running and len(scheduled_seqs) < self.max_num_seqs:
        # [3] Take A. running = [B]. [5] Take B. running = [].
        seq = self.running.popleft()
        # [3] 257 % 256 == 1, so A needs a block. None is free: False.
        #     After B is preempted, block 11 is free: True.
        # [5] 261 % 256 == 5, so B needs no block: True.
        while not self.block_manager.can_append(seq):
            if self.running:
                # [3] Take B from the back and preempt it.
                self.preempt(self.running.pop())
            else:
                self.preempt(seq)
                break
        else:
            # [3] A and [5] B: S = 1.
            seq.num_scheduled_tokens = 1
            seq.is_prefill = False
            # [3] A takes block 11: block_table = [7, 11], free = [].
            # [5] B’s table stays [7, 11].
            self.block_manager.may_append(seq)
            scheduled_seqs.append(seq)
    assert scheduled_seqs
    # [3] running = [A]. [5] running = [B].
    self.running.extendleft(reversed(scheduled_seqs))
    # [3] ([A], False). [5] ([B], False).
    return scheduled_seqs, False
```

**`[1]` A is admitted and B is not.** A takes block 7. The loop then considers B, whose prefix is about to be computed in that same block. Block 7 has no hash until A’s step has run, so `can_allocate()` finds no match. B would need two blocks and only block 11 is free. The result is `-1`, and the loop breaks.

**`[2]` B shares A’s block.** A’s prefill has now run and block 7 has a hash. `can_allocate()` finds the match. Because A is still using block 7, that match needs no free block, so the one free block is enough. B leaves with $(259,256,3)$ and the table `[7, 11]`. The free queue is empty.

**`[3]` A needs a block, and B gives one up.** Both requests are running, and each has one completion token. The waiting queue is empty, so the decode loop takes A from the front. $257\bmod256=1$ means that A’s newest token starts a new block, and nothing is free. The inner loop runs: B is at the back of the running queue, so `pop()` takes it and `preempt()` releases its blocks.

The condition is tested again. Block 11 is now free, so the loop ends without a `break` and its `else` clause gives the block to A. A leaves with $(257,256,1)$. B is back in the waiting queue with $(260,0,0)$.

**`[4]` B is admitted like a new request.** A finished on the previous step, so both blocks are free. B’s table is empty, which sends it through the same branch as in step `[2]`. The match is found again, but $N$ is now 260, so four positions need computation instead of three. B leaves with $(260,256,4)$.

**`[5]`** An ordinary decode. B’s newest token is the fifth in block 11.

### Inside `preempt()` and `deallocate()`

These two methods run for B during step `[3]`, before the model does.

```python
# scheduler.py — Scheduler.preempt()
def preempt(self, seq: Sequence):
    # RUNNING -> WAITING.
    seq.status = SequenceStatus.WAITING
    # Already True for B, which has not decoded yet.
    seq.is_prefill = True
    self.block_manager.deallocate(seq)
    # waiting = [B].
    self.waiting.appendleft(seq)
```

```python
# block_manager.py — BlockManager.deallocate()
def deallocate(self, seq: Sequence):
    # block_table = [7, 11], so visit 11 first and then 7.
    for block_id in reversed(seq.block_table):
        block = self.blocks[block_id]
        # Block 11: 1 -> 0. Block 7: 2 -> 1.
        block.ref_count -= 1
        # True for 11 only. A still holds block 7.
        if block.ref_count == 0:
            # free = [11]
            self._deallocate_block(block_id)
    # C: 259 -> 0.
    seq.num_cached_tokens = 0
    # block_table = [].
    seq.block_table.clear()
```

| B’s field | Before | After |
|---|---|---|
| `status` | `RUNNING` | `WAITING` |
| `block_table` | `[7, 11]` | `[]` |
| `num_cached_tokens` | 259 | 0 |
| `token_ids` | 260 IDs, ending in $B_{259}$ | the same 260 IDs |
| `num_tokens` | 260 | 260 |
| `num_prompt_tokens` | 259 | 259 |

**B loses its place in the cache, and keeps everything it knows.** No line in either method touches `token_ids`. That includes $B_{259}$. The sampler drew it at random, so a second draw could have given a different token.

Nothing is erased from the cache at this point either. B’s rows for positions 256 to 258 are still in block 11. They are lost a moment later, when A writes over the first of them.

## `call()`: sending the batch to the workers

```python
# model_runner.py — ModelRunner.call(), on rank 0
def call(self, method_name, *args):
    # method_name = "run" on every step.
    # [1] ([A], True). [2, 4] ([B], True). [3] ([A], False). [5] ([B], False).
    if self.world_size > 1 and self.rank == 0:
        self.write_shm(method_name, *args)
    method = getattr(self, method_name, None)
    return method(*args)
```

```python
# sequence.py — Sequence.__getstate__()
def __getstate__(self):
    # [1] 256 IDs. [2] 259 IDs. [3] One ID. [4] 260 IDs. [5] One ID.
    last_state = self.last_token if not self.is_prefill else self.token_ids
    # [1] A: (256, 256, 0, 256, [7], [A_0, ..., A_255])
    # [2] B: (259, 259, 256, 3, [7, 11], [B_0, ..., B_258])
    # [3] A: (257, 256, 256, 1, [7, 11], A_256)
    # [4] B: (260, 259, 256, 4, [7, 11], [B_0, ..., B_259])
    # [5] B: (261, 259, 260, 1, [7, 11], B_260)
    return (self.num_tokens, self.num_prompt_tokens, self.num_cached_tokens, self.num_scheduled_tokens, self.block_table, last_state)
```

**`[3]` The workers are not told about the preemption.** They receive A’s state and nothing about B. They do not need to know, because they hold no record of which request owns a block. A’s table says `[7, 11]`, and that is where they read and write.

**`[4]` The list includes a completion token.** B’s message carries 260 IDs, one more than its prompt. This is why `is_prefill` must be `True` for a preempted request. With a single ID, the workers could not rebuild positions 256 to 258.

## `prepare_prefill()` and `prepare_decode()`: building the inputs

### Prefill, on steps `[1]`, `[2]` and `[4]`

```python
# model_runner.py — ModelRunner.prepare_prefill()
for seq in seqs:
    # [1] 0. [2] 256. [4] 256.
    start = seq.num_cached_tokens
    # [1] 256. [2] 3. [4] 4.
    seqlen_q = seq.num_scheduled_tokens
    # [1] 256. [2] 259. [4] 260.
    end = start + seqlen_q
    seqlen_k = end
    # [1] A_0 to A_255. [2] B_256 to B_258. [4] B_256 to B_259.
    input_ids.extend(seq[start:end])
    # [1] 0 to 255. [2] 256 to 258. [4] 256 to 259.
    positions.extend(range(start, end))
    # [1] [0, 256]. [2] [0, 3]. [4] [0, 4].
    cu_seqlens_q.append(cu_seqlens_q[-1] + seqlen_q)
    # [1] [0, 256]. [2] [0, 259]. [4] [0, 260].
    cu_seqlens_k.append(cu_seqlens_k[-1] + seqlen_k)
    max_seqlen_q = max(seqlen_q, max_seqlen_q)
    max_seqlen_k = max(seqlen_k, max_seqlen_k)
    if not seq.block_table:    # warmup
        continue
    # [1] 0. [2, 4] 256 // 256 = 1.
    start_block = start // self.block_size
    # [1] 511 // 256 = 1. [2] 514 // 256 = 2. [4] 515 // 256 = 2.
    end_block = (end + self.block_size - 1) // self.block_size
    # [1] Logical block 0. [2, 4] Logical block 1.
    for i in range(start_block, end_block):
        # [1] 7 * 256 = 1792. [2, 4] 11 * 256 = 2816.
        slot_start = seq.block_table[i] * self.block_size
        if i == start_block:
            # start % 256 = 0 on every step.
            slot_start += start % self.block_size
        if i != end_block - 1:
            slot_end = seq.block_table[i] * self.block_size + self.block_size
        else:
            # [1] 1792 + 256 = 2048.
            # [2] 2816 + 259 - 256 = 2819.
            # [4] 2816 + 260 - 256 = 2820.
            slot_end = seq.block_table[i] * self.block_size + end - i * self.block_size
        # [1] 1792 to 2047. [2] 2816 to 2818. [4] 2816 to 2819.
        slot_mapping.extend(range(slot_start, slot_end))
# [1] 256 > 256 is false. [2] 259 > 3 and [4] 260 > 4 are true.
if cu_seqlens_k[-1] > cu_seqlens_q[-1]:    # prefix cache
    # [2, 4] block_tables = [[7, 11]]
    block_tables = self.prepare_block_tables(seqs)
# ... convert the lists to tensors
set_context(True, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k, slot_mapping, None, block_tables)
return input_ids, positions
```

Compare steps `[2]` and `[4]`. Positions 256, 257 and 258 appear in both, and they go to the same three slots both times. **This is the cost of the preemption: three positions are computed twice.** Position 259 is new. It would have been B’s decode in step `[3]`, and now joins the prefill instead.

The four positions in step `[4]` are three prompt tokens and one completion token. `prepare_prefill()` treats them alike. It takes the slice from $C$ to $C+S$ and never looks at `num_prompt_tokens`.

For B, $N_q$ is 3 and then 4, while $N_k$ is 259 and then 260.

### Decode, on steps `[3]` and `[5]`

```python
# model_runner.py — ModelRunner.prepare_decode()
for seq in seqs:
    # [3] A_256. [5] B_260.
    input_ids.append(seq.last_token)
    # [3] 257 - 1 = 256. [5] 261 - 1 = 260.
    positions.append(len(seq) - 1)
    # [3] 257. [5] 261.
    context_lens.append(len(seq))
    # Block 11 is the last block on both steps, and 11 * 256 = 2816.
    # [3] It holds 1 of A’s IDs:  2816 + 1 - 1 = 2816.
    # [5] It holds 5 of B’s IDs: 2816 + 5 - 1 = 2820.
    slot_mapping.append(seq.block_table[-1] * self.block_size + seq.last_block_num_tokens  - 1)
# ... convert the lists to tensors
# [3, 5] block_tables = [[7, 11]]
block_tables = self.prepare_block_tables(seqs)
set_context(False, slot_mapping=slot_mapping, context_lens=context_lens, block_tables=block_tables)
return input_ids, positions
```

**`[3]`** A writes position 256 to slot 2816. In step `[2]`, B wrote its own position 256 to that slot. A’s row replaces it on every GPU, and from this moment B could not have continued from its old block even if it had been given back.

**`[5]`** B writes $B_{260}$ to slot 2820, after the four rows from step `[4]`. Its one query can use 261 keys.

## `run()`: running the model and sampling

```python
# model_runner.py — ModelRunner.run()
def run(self, seqs: list[Sequence], is_prefill: bool) -> list[int]:
    # IDs and positions: [1] 256. [2] 3. [3] 1. [4] 4. [5] 1.
    input_ids, positions = self.prepare_prefill(seqs) if is_prefill else self.prepare_decode(seqs)
    # Rank 0 holds one temperature. The workers hold None.
    temperatures = self.prepare_sample(seqs) if self.rank == 0 else None
    # [1, 2, 4] Run the model’s forward pass directly.
    # [3, 5] Replay the CUDA graph for a batch of one (the default).
    logits = self.run_model(input_ids, positions, is_prefill)
    # [1] [A_256]. [2] [B_259]. [3] [A_257]. [4] [B_260]. [5] [B_261].
    token_ids = self.sampler(logits, temperatures).tolist() if self.rank == 0 else None
    reset_context()
    return token_ids
```

| | `[1]` A | `[2]` B | `[3]` A | `[4]` B | `[5]` B |
|---|---|---|---|---|---|
| Input embeddings | $(256,1024)$ | $(3,1024)$ | $(1,1024)$ | $(4,1024)$ | $(1,1024)$ |
| Queries, $N_q$ | 256 | 3 | 1 | 4 | 1 |
| Keys available, $N_k$ | 256 | 259 | 257 | 260 | 261 |
| Rows of K and V written in each layer | 256 | 3 | 1 | 4 | 1 |
| Row that the LM head uses | 255 | 2 | 0 | 3 | 0 |
| Logits on rank 0 | $(1,151936)$ | $(1,151936)$ | $(1,151936)$ | $(1,151936)$ | $(1,151936)$ |

**`[2]`** The last row belongs to $B_{258}$, and the sample becomes $B_{259}$.

**`[4]`** The last row now belongs to $B_{259}$, so the prediction is for position 260. Row 2 of this batch is $B_{258}$ again, and its hidden state could predict position 259 a second time. The LM head never selects it. $B_{259}$ was already chosen in step `[2]`, and it stands.

**`[5]`** The sample becomes $B_{261}$.

## `postprocess()`: updating A and B

```python
# scheduler.py — Scheduler.postprocess()
def postprocess(self, seqs: list[Sequence], token_ids: list[int], is_prefill: bool):
    for seq, token_id in zip(seqs, token_ids):
        # [1] A: 0 full blocks before, 1 after. Record the hash of block 7.
        # [2, 3, 4, 5] 1 before and 1 after. Nothing to record.
        self.block_manager.hash_blocks(seq)
        # [1] A: 256. [2] B: 259. [3] A: 257. [4] B: 260. [5] B: 261.
        seq.num_cached_tokens += seq.num_scheduled_tokens
        seq.num_scheduled_tokens = 0
        # C has caught up with N on every prefill step. Keep every sample.
        if is_prefill and seq.num_cached_tokens < seq.num_tokens:
            continue
        # [1] A: N = 257. [2] B: N = 260. [3] A: N = 258.
        # [4] B: N = 261. [5] B: N = 262.
        seq.append_token(token_id)
        # No sample is EOS. Completion tokens against the limit:
        # [1] A: 1 of 2. [2] B: 1 of 3. [3] A: 2 of 2.
        # [4] B: 2 of 3. [5] B: 3 of 3.
        if (not seq.ignore_eos and token_id == self.eos) or seq.num_completion_tokens == seq.max_tokens:
            # [3] A and [5] B reach these lines.
            seq.status = SequenceStatus.FINISHED
            # Release 11, then 7. free = [11, 7] both times.
            self.block_manager.deallocate(seq)
            self.running.remove(seq)
```

| After step | A’s $N,C,S$ | B’s $N,C,S$ | Waiting | Running | Free blocks |
|---|---|---|---|---|---|
| `[1]` | 257, 256, 0 | 259, 0, 0 | B | A | `[11]` |
| `[2]` | 257, 256, 0 | 260, 259, 0 | none | A, B | `[]` |
| `[3]` | 258, 0, 0 | 260, 0, 0 | B | none | `[11, 7]` |
| `[4]` | finished | 261, 260, 0 | none | B | `[]` |
| `[5]` | finished | 262, 0, 0 | none | none | `[11, 7]` |

**`[2]`** After this step the two requests hold every block. A will need another on its next decode, which is what leads to the preemption.

**`[3]` Compare the two rows with $C=0$.** A and B have both been through `deallocate()` in this step. A is `FINISHED` and in neither queue. Its token IDs leave the engine as a result. B is `WAITING`, and its token IDs are what the next step starts from.

**`[4]`** The limit still works after the interruption. `num_completion_tokens` is $N$ minus the prompt length, $261-259=2$, so $B_{260}$ counts as the second completion token and not the first.

**`[5]`** B reaches three completion tokens and finishes.

## Back in `generate()`: the results

```python
# llm_engine.py — LLMEngine.generate()
outputs = {}
prefill_throughput = decode_throughput = 0.
# Before [4], running = [] but waiting = [B], so the loop continues.
# After [5], both queues are empty and the loop ends.
while not self.is_finished():
    t = perf_counter()
    # [1] ([], 256). [2] ([], 3). [3] ([A’s], -1). [4] ([], 4). [5] ([B’s], -1).
    output, num_tokens = self.step()
    if num_tokens > 0:
        # [1, 2, 4] Step [4] counts as prefill.
        prefill_throughput = num_tokens / (perf_counter() - t)
    else:
        # [3, 5]
        decode_throughput = -num_tokens / (perf_counter() - t)
    # ... show both figures on the progress bar
    # [3] Store A’s result: 1 of 2. [5] Store B’s result: 2 of 2.
    for seq_id, token_ids in output:
        outputs[seq_id] = token_ids
        pbar.update(1)
pbar.close()
# A has the smaller ID, so its result comes first.
outputs = [outputs[seq_id] for seq_id in sorted(outputs.keys())]
# token_ids: [A_256, A_257] and [B_259, B_260, B_261].
outputs = [{"text": self.tokenizer.decode(token_ids), "token_ids": token_ids} for token_ids in outputs]
return outputs
```

Before step `[4]`, the running queue is empty. The loop continues only because `is_finished()` checks the waiting queue as well.

The caller receives B’s three tokens in one list, with nothing to show that they came from two separate stays in the cache. The model processed $256+3+1+4+1=265$ positions. Without the preemption it would have processed 262, so losing the blocks cost three extra positions. Had block 7 been overwritten too, B would have had to compute all 260 again.
