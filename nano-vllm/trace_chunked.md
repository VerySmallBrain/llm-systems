# Trace 3: chunked prefill

:::{admonition} Overview
:class: overview

- Two requests, where the second prompt is too long for one prefill batch.
- Four steps: A’s prefill, B’s first chunk, B’s second chunk, and one decode that both share.
- The sections match those of {doc}`Trace 1 <trace_ordinary>`, so each function can be compared directly.
:::

In Trace 1, one prefill step covered the whole prompt. Here B’s prompt takes two, so its state has to survive from one step to the next before it has produced any tokens. [Chunked prefill](scheduler.md#chunked-prefill) in {doc}`scheduler.py <scheduler>` explains the rules. This chapter follows the same two prompts through every function.

## The requests

:::{admonition} Question
:class: question

How does one prompt pass through every function twice, and what stops its first sampled token from being kept?
:::

A has a 1,000-token prompt, $A_0$ through $A_{999}$. B has a 3,000-token prompt, $B_0$ through $B_{2999}$. Each may generate two tokens. They arrive in the same call and share no prefix.

```python
# Inference script
prompts = [[...], [...]]  # 1,000 token IDs for A and 3,000 for B.
sampling_params = SamplingParams(max_tokens=2)
outputs = llm.generate(prompts, sampling_params)
```

The engine was created with `max_num_batched_tokens=2048`, so no prefill batch can hold more than 2,048 positions. Nothing is cached. The free block IDs are still in their starting order, `[0, 1, 2, 3, ...]`, and there are plenty of them.

As in Trace 1, $N$ is `seq.num_tokens`, $C$ is `seq.num_cached_tokens` and $S$ is `seq.num_scheduled_tokens`. The engine calls `step()` four times. Each row shows the state after `schedule()` returns and before the model runs.

| Step | Batch | A’s $N,C,S$ | B’s $N,C,S$ | B’s status | Count | Then |
|---|---|---|---|---|---|---|
| `[1]` Prefill | A | 1000, 0, 1000 | 3000, 0, 0 | `WAITING` | +1000 | append $A_{1000}$ |
| `[2]` Prefill | B | 1001, 1000, 0 | 3000, 0, 2048 | `WAITING` | +2048 | discard the sample |
| `[3]` Prefill | B | 1001, 1000, 0 | 3000, 2048, 952 | `RUNNING` | +952 | append $B_{3000}$ |
| `[4]` Decode | A, B | 1001, 1000, 1 | 3001, 3000, 1 | `RUNNING` | -2 | append $A_{1001}$ and $B_{3001}$, both finish |

## `add_request()`: the starting state

`generate()` calls `add_request()` twice before the first step.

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
self.last_token = token_ids[-1]   # A_999 and B_2999.
# N = 1,000 for A and 3,000 for B.
self.num_tokens = len(self.token_ids)
self.num_prompt_tokens = len(token_ids)
# C = 0 and S = 0 for both.
self.num_cached_tokens = 0
self.num_scheduled_tokens = 0
self.is_prefill = True
self.block_table = []
self.temperature = sampling_params.temperature  # 1.0
self.max_tokens = sampling_params.max_tokens    # 2
self.ignore_eos = sampling_params.ignore_eos    # False
```

A starts with $(1000,0,0)$ and B with $(3000,0,0)$. A will need $(1000+255)//256=4$ blocks and B will need $(3000+255)//256=12$.

B already knows all 3,000 of its token IDs. Splitting the prompt never splits this list. It only limits how many of the IDs enter the model in one step.

## `step()`: one pass through the engine

```python
# llm_engine.py — LLMEngine.step()
def step(self):
    # [1] ([A], True). [2, 3] ([B], True). [4] ([A, B], False).
    seqs, is_prefill = self.scheduler.schedule()
    # [1] 1000. [2] 2048. [3] 952.
    # [4] Two sequences, so num_tokens = -2.
    num_tokens = sum(seq.num_scheduled_tokens for seq in seqs) if is_prefill else -len(seqs)
    # [1] [A_1000]. [2] One ID that will be discarded.
    # [3] [B_3000]. [4] [A_1001, B_3001].
    token_ids = self.model_runner.call("run", seqs, is_prefill)
    # [2] B’s sample is dropped inside this call.
    self.scheduler.postprocess(seqs, token_ids, is_prefill)
    # [1, 2, 3] Nothing has finished, so outputs = [].
    # [4] Both have finished, so outputs holds two results.
    outputs = [(seq.seq_id, seq.completion_token_ids) for seq in seqs if seq.is_finished]
    # [1] ([], 1000). [2] ([], 2048). [3] ([], 952). [4] ([A’s, B’s], -2).
    return outputs, num_tokens
```

**`[1]`** The batch holds only A. B is still in the waiting queue.

**`[2]`** The batch holds only B, with its first 2,048 positions. `run()` returns one token ID as it does on every step, so `token_ids` gives no sign that this one is useless.

**`[3]`** The batch holds B again, with the remaining 952. The counts of steps `[2]` and `[3]` add up to $2048+952=3000$, B’s whole prompt.

**`[4]`** Both requests decode together. The count is -2, one for each sequence.

The local lists `seqs` and `token_ids` are new on every step. What carries B’s progress from `[2]` to `[3]` is the `Sequence` object itself, which stays in `self.waiting`.

## `schedule()`: choosing the batch

The markers show what each line does on each step. On step `[1]` the prefill loop considers A first and then B, so some lines have two entries.

```python
# scheduler.py — Scheduler.schedule()
def schedule(self) -> tuple[list[Sequence], bool]:
    scheduled_seqs = []
    num_batched_tokens = 0

    # prefill
    # [1] waiting = [A, B]. [2, 3] waiting = [B].
    # [4] waiting = [], so go on to decode.
    while self.waiting and len(scheduled_seqs) < self.max_num_seqs:
        # [1] A, then B. [2, 3] B.
        seq = self.waiting[0]
        # [1] A: 2048 - 0 = 2048. B: 2048 - 1000 = 1048.
        # [2, 3] B: 2048 - 0 = 2048.
        remaining = self.max_num_batched_tokens - num_batched_tokens
        if remaining == 0:
            break
        # [1] Both block tables are empty. [2] B’s is still empty.
        if not seq.block_table:
            # [1] A: 0 reusable blocks. B: 0. [2] B: 0.
            num_cached_blocks = self.block_manager.can_allocate(seq)
            if num_cached_blocks == -1:
                break
            # [1] A: 1000 - 0 = 1000. B: 3000 - 0 = 3000.
            # [2] B: 3000 - 0 = 3000.
            num_tokens = seq.num_tokens - num_cached_blocks * self.block_size
        else:
            # [3] B holds 12 blocks. 3000 - 2048 = 952.
            num_tokens = seq.num_tokens - seq.num_cached_tokens
        # [1] A: 2048 < 1000 is false. Continue.
        #     B: 1048 < 3000 and [A] is not empty. Break.
        # [2] B: 2048 < 3000, but scheduled_seqs is empty. Continue.
        # [3] B: 2048 < 952 is false. Continue.
        if remaining < num_tokens and scheduled_seqs:
            break
        if not seq.block_table:
            # [1] A: block_table = [0, 1, 2, 3].
            # [2] B: block_table = [4, 5, ..., 15].
            self.block_manager.allocate(seq, num_cached_blocks)
        # [1] A: min(1000, 2048) = 1000.
        # [2] B: min(3000, 2048) = 2048.
        # [3] B: min(952, 2048) = 952.
        seq.num_scheduled_tokens = min(num_tokens, remaining)
        num_batched_tokens += seq.num_scheduled_tokens
        # [1] A: 0 + 1000 == 1000. Move A to running.
        # [2] B: 0 + 2048 == 3000 is false. B stays in waiting.
        # [3] B: 2048 + 952 == 3000. Move B to running.
        if seq.num_cached_tokens + seq.num_scheduled_tokens == seq.num_tokens:
            seq.status = SequenceStatus.RUNNING
            self.waiting.popleft()
            self.running.append(seq)
        scheduled_seqs.append(seq)
        # [2] The loop tries B again. remaining = 0, so it breaks.

    if scheduled_seqs:
        # [1] ([A], True). [2, 3] ([B], True).
        return scheduled_seqs, True

    # decode
    # [4] running = [A, B]. The loop takes A, then B.
    while self.running and len(scheduled_seqs) < self.max_num_seqs:
        seq = self.running.popleft()
        # [4] A: 1001 % 256 = 233. B: 3001 % 256 = 185.
        # Neither starts a new block, so can_append() is True.
        while not self.block_manager.can_append(seq):
            if self.running:
                self.preempt(self.running.pop())
            else:
                self.preempt(seq)
                break
        else:
            # [4] S: 0 -> 1 for each.
            seq.num_scheduled_tokens = 1
            # [4] True -> False for each.
            seq.is_prefill = False
            # [4] Both block tables stay the same.
            self.block_manager.may_append(seq)
            scheduled_seqs.append(seq)
    assert scheduled_seqs
    # [4] Put both back in order: running = [A, B].
    self.running.extendleft(reversed(scheduled_seqs))
    # [4] ([A, B], False).
    return scheduled_seqs, False
```

**`[1]` A fits, and B does not.** A takes 1,000 of the 2,048 positions and moves to the running queue. The loop then looks at B with 1,048 positions left. B would need 3,000, and the batch already contains A, so both halves of the condition are true and the loop breaks. It breaks before `allocate()`, so B leaves the step exactly as it entered, with $(3000,0,0)$ and an empty block table.

**`[2]` B takes the whole batch and still does not finish.** The same calculation gives 3,000 positions against 2,048. This time the batch is empty, so the second half of the condition is false and B is allowed to be split. `allocate()` reserves all 12 blocks at once, `[4, 5, ..., 15]`, although this step will fill only eight of them.

`min(3000, 2048)` sets $S$ to 2,048. Because $C+S=0+2048$ is less than $N=3000$, the three lines that move a sequence to the running queue are skipped. B is added to the batch without leaving the waiting queue. The loop then looks at B a second time, finds that `remaining` is 0, and breaks.

**`[3]` B’s second chunk finishes the prompt.** B arrives with $(3000,2048,0)$. Its block table is no longer empty, so the `else` branch calculates the work from $C$: $3000-2048=952$. No blocks are allocated. Now $C+S=2048+952=N$, and B moves to the running queue behind A.

**`[4]` Both decode.** The waiting queue is empty for the first time. A has been in the running queue since step `[1]`, but steps `[2]` and `[3]` returned from the prefill branch before the decode loop was reached. **A’s second token therefore waited for both of B’s chunks.** Chunking limits the size of each batch. It does not let A decode between chunks.

## `call()`: sending the batch to the workers

```python
# model_runner.py — ModelRunner.call(), on rank 0
def call(self, method_name, *args):
    # method_name = "run" on every step.
    # [1] ([A], True). [2, 3] ([B], True). [4] ([A, B], False).
    if self.world_size > 1 and self.rank == 0:
        self.write_shm(method_name, *args)
    method = getattr(self, method_name, None)
    return method(*args)
```

```python
# sequence.py — Sequence.__getstate__()
def __getstate__(self):
    # [1] A’s 1,000 IDs. [2, 3] All 3,000 of B’s IDs, both times.
    # [4] One ID each, A_1000 and B_3000.
    last_state = self.last_token if not self.is_prefill else self.token_ids
    # [1] A: (1000, 1000, 0, 1000, [0, 1, 2, 3], [A_0, ..., A_999])
    # [2] B: (3000, 3000, 0, 2048, [4, ..., 15], [B_0, ..., B_2999])
    # [3] B: (3000, 3000, 2048, 952, [4, ..., 15], [B_0, ..., B_2999])
    # [4] A: (1001, 1000, 1000, 1, [0, 1, 2, 3], A_1000)
    #     B: (3001, 3000, 3000, 1, [4, ..., 15], B_3000)
    return (self.num_tokens, self.num_prompt_tokens, self.num_cached_tokens, self.num_scheduled_tokens, self.block_table, last_state)
```

**`[2]` and `[3]` The two messages for B are almost identical.** Both carry the full prompt, because `is_prefill` is `True` on both steps. Only $C$ and $S$ differ, and those two numbers select a different slice on each step. The workers keep nothing from the first message except the keys and values on their GPUs.

**`[4]`** The message now carries two sequences with one ID each, instead of thousands of IDs.

## `prepare_prefill()` and `prepare_decode()`: building the inputs

### Prefill, on steps `[1]`, `[2]` and `[3]`

```python
# model_runner.py — ModelRunner.prepare_prefill()
for seq in seqs:
    # [1] 0. [2] 0. [3] 2048.
    start = seq.num_cached_tokens
    # [1] 1000. [2] 2048. [3] 952.
    seqlen_q = seq.num_scheduled_tokens
    # [1] 1000. [2] 2048. [3] 3000.
    end = start + seqlen_q
    seqlen_k = end
    # [1] A_0 to A_999. [2] B_0 to B_2047. [3] B_2048 to B_2999.
    input_ids.extend(seq[start:end])
    # [1] 0 to 999. [2] 0 to 2047. [3] 2048 to 2999.
    positions.extend(range(start, end))
    # [1] [0, 1000]. [2] [0, 2048]. [3] [0, 952].
    cu_seqlens_q.append(cu_seqlens_q[-1] + seqlen_q)
    # [1] [0, 1000]. [2] [0, 2048]. [3] [0, 3000].
    cu_seqlens_k.append(cu_seqlens_k[-1] + seqlen_k)
    # [1] 1000. [2] 2048. [3] 952.
    max_seqlen_q = max(seqlen_q, max_seqlen_q)
    # [1] 1000. [2] 2048. [3] 3000.
    max_seqlen_k = max(seqlen_k, max_seqlen_k)
    if not seq.block_table:    # warmup
        continue
    # [1] 0. [2] 0. [3] 2048 // 256 = 8.
    start_block = start // self.block_size
    # [1] 1255 // 256 = 4. [2] 2303 // 256 = 8. [3] 3255 // 256 = 12.
    end_block = (end + self.block_size - 1) // self.block_size
    # Logical blocks: [1] 0 to 3. [2] 0 to 7. [3] 8 to 11.
    # Physical blocks: [1] 0 to 3. [2] 4 to 11. [3] 12 to 15.
    for i in range(start_block, end_block):
        # First block: [1] 0. [2] 4 * 256 = 1024. [3] 12 * 256 = 3072.
        slot_start = seq.block_table[i] * self.block_size
        if i == start_block:
            # start % 256 = 0 on every step, so nothing is added.
            slot_start += start % self.block_size
        if i != end_block - 1:
            # Every block before the last is filled to its end.
            slot_end = seq.block_table[i] * self.block_size + self.block_size
        else:
            # [1]  3 * 256 + 1000 - 3 * 256  = 1000
            # [2] 11 * 256 + 2048 - 7 * 256  = 3072
            # [3] 15 * 256 + 3000 - 11 * 256 = 4024
            slot_end = seq.block_table[i] * self.block_size + end - i * self.block_size
        # [1] 0 to 999. [2] 1024 to 3071. [3] 3072 to 4023.
        slot_mapping.extend(range(slot_start, slot_end))
# [1, 2] The totals are equal, so block_tables stays None.
# [3] 3000 > 952 is true.
if cu_seqlens_k[-1] > cu_seqlens_q[-1]:    # prefix cache
    # [3] block_tables = [[4, 5, ..., 15]]
    block_tables = self.prepare_block_tables(seqs)
# ... convert the lists to tensors
set_context(True, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k, slot_mapping, None, block_tables)
return input_ids, positions
```

**`[1]` and `[2]`** Both look like Trace 1. Each starts at position 0, so $N_q=N_k$ and no earlier keys are needed. Nothing in this function shows that step `[2]` holds only part of a prompt.

**`[3]`** `start` is 2,048, so the slice, the positions and the slots all continue from where step `[2]` stopped. $N_q=952$ and $N_k=2048+952=3000$. The block table is supplied for the same reason as in {doc}`Trace 2 <trace_prefix>`: some of the keys were computed earlier. There they were computed for another request. Here B computed them itself, one step before.

### Decode, on step `[4]`

```python
# model_runner.py — ModelRunner.prepare_decode()
for seq in seqs:
    # [A_1000, B_3000]
    input_ids.append(seq.last_token)
    # [1000, 3000]
    positions.append(len(seq) - 1)
    # [1001, 3001]
    context_lens.append(len(seq))
    # A: block 3 holds 1001 - 3 * 256 = 233 IDs.  3 * 256 + 233 - 1 = 1000.
    # B: block 15 holds 3001 - 11 * 256 = 185 IDs. 15 * 256 + 185 - 1 = 4024.
    slot_mapping.append(seq.block_table[-1] * self.block_size + seq.last_block_num_tokens  - 1)
# ... convert the lists to tensors
# A’s row is padded to 12 entries: [[0, 1, 2, 3, -1, ..., -1], [4, 5, ..., 15]].
block_tables = self.prepare_block_tables(seqs)
set_context(False, slot_mapping=slot_mapping, context_lens=context_lens, block_tables=block_tables)
return input_ids, positions
```

A and B now contribute one row each. A’s query can use 1,001 keys and B’s can use 3,001. The two block tables have different lengths, so A’s is padded with `-1` to make a rectangular tensor. `context_lens` tells attention how many positions of each row are real.

## `run()`: running the model and sampling

```python
# model_runner.py — ModelRunner.run()
def run(self, seqs: list[Sequence], is_prefill: bool) -> list[int]:
    # IDs and positions: [1] 1000. [2] 2048. [3] 952. [4] 2.
    input_ids, positions = self.prepare_prefill(seqs) if is_prefill else self.prepare_decode(seqs)
    # Rank 0: one temperature for each sequence in the batch.
    temperatures = self.prepare_sample(seqs) if self.rank == 0 else None
    # [1, 2, 3] Run the model’s forward pass directly.
    # [4] Replay the CUDA graph for a batch of two (the default).
    logits = self.run_model(input_ids, positions, is_prefill)
    # [1] [A_1000]. [2] One discarded ID. [3] [B_3000]. [4] [A_1001, B_3001].
    token_ids = self.sampler(logits, temperatures).tolist() if self.rank == 0 else None
    reset_context()
    return token_ids
```

| | `[1]` A | `[2]` B | `[3]` B | `[4]` A and B |
|---|---|---|---|---|
| Input embeddings | $(1000,1024)$ | $(2048,1024)$ | $(952,1024)$ | $(2,1024)$ |
| Queries, $N_q$ | 1000 | 2048 | 952 | 1 each |
| Keys available, $N_k$ | 1000 | 2048 | 3000 | 1001 and 3001 |
| Rows of K and V written in each layer | 1000 | 2048 | 952 | 2 |
| Row that the LM head uses | 999 | 2047 | 951 | 0 and 1 |
| Logits on rank 0 | $(1,151936)$ | $(1,151936)$ | $(1,151936)$ | $(2,151936)$ |

**`[2]`** The LM head takes the last row of the batch, which belongs to $B_{2047}$. It predicts position 2,048. B’s prompt already has a token there, $B_{2048}$, so the prediction is of no use. The model and the sampler run in full anyway, because nothing in `run()` checks whether the prompt is complete.

What the step does produce is 2,048 rows of keys and values in every layer. Those are the reason for running it.

**`[3]`** The last row belongs to $B_{2999}$, the true end of the prompt. Its query can use all 3,000 keys, so its prediction for position 3,000 is the same kind of prediction that A made in step `[1]`.

**`[4]`** Two rows go in and two rows of logits come out. B’s prompt was three times as long as A’s, but each now costs one row.

## `postprocess()`: updating A and B

```python
# scheduler.py — Scheduler.postprocess()
def postprocess(self, seqs: list[Sequence], token_ids: list[int], is_prefill: bool):
    for seq, token_id in zip(seqs, token_ids):
        # Full blocks before and after:
        # [1] A: 0 and 3. Record three hashes.
        # [2] B: 0 and 8. Record eight hashes.
        # [3] B: 8 and 11. Record three more, continuing from the eighth.
        # [4] A: 3 and 3. B: 11 and 11. Nothing to record.
        self.block_manager.hash_blocks(seq)
        # [1] A: C = 1000. [2] B: C = 0 + 2048 = 2048.
        # [3] B: C = 2048 + 952 = 3000. [4] A: C = 1001. B: C = 3001.
        seq.num_cached_tokens += seq.num_scheduled_tokens
        seq.num_scheduled_tokens = 0
        # [1] 1000 < 1000 is false. Keep the sample.
        # [2] 2048 < 3000 is true. Discard the sample.
        # [3] 3000 < 3000 is false. Keep the sample.
        # [4] is_prefill is False. Keep both samples.
        if is_prefill and seq.num_cached_tokens < seq.num_tokens:
            # Only [2] reaches this line.
            continue
        # [1] A: N = 1001. [3] B: N = 3001. [4] A: N = 1002. B: N = 3002.
        seq.append_token(token_id)
        # No sample is EOS.
        # [1, 3] 1 == 2 is false. [4] 2 == 2 is true for A and for B.
        if (not seq.ignore_eos and token_id == self.eos) or seq.num_completion_tokens == seq.max_tokens:
            # Only [4] reaches these lines, first with A, then with B.
            seq.status = SequenceStatus.FINISHED
            self.block_manager.deallocate(seq)
            self.running.remove(seq)
```

| After step | A’s $N,C,S$ | B’s $N,C,S$ | Waiting | Running |
|---|---|---|---|---|
| `[1]` | 1001, 1000, 0 | 3000, 0, 0 | B | A |
| `[2]` | 1001, 1000, 0 | 3000, 2048, 0 | B | A |
| `[3]` | 1001, 1000, 0 | 3001, 3000, 0 | none | A, B |
| `[4]` | 1002, 0, 0 | 3002, 0, 0 | none | none |

**`[2]` This is where the token is discarded.** $C$ has risen to 2,048, but $N$ is still 3,000. The condition compares the two, finds that part of the prompt has not run, and `continue` skips everything below it. The sampled ID is never stored. B’s own prompt supplies position 2,048 in the next step.

The hashes were recorded before that line, so B’s first eight blocks can already be matched by another request, although B’s prompt is only partly processed.

**`[3]`** The same line runs with $C=3000$ and $N=3000$. The condition is false, so $B_{3000}$ is kept as B’s first completion token.

**`[4]`** The loop handles A and then B. Each reaches two completion tokens, releases its blocks and leaves the running queue.

## Back in `generate()`: the results

```python
# llm_engine.py — LLMEngine.generate()
outputs = {}
prefill_throughput = decode_throughput = 0.
# Before [1], waiting = [A, B]. Before [2] and [3], waiting = [B] and
# running = [A]. Before [4], running = [A, B]. After [4], both are empty.
while not self.is_finished():
    t = perf_counter()
    # [1] ([], 1000). [2] ([], 2048). [3] ([], 952). [4] ([A’s, B’s], -2).
    output, num_tokens = self.step()
    if num_tokens > 0:
        # [1, 2, 3] The figure is replaced on each of these steps.
        prefill_throughput = num_tokens / (perf_counter() - t)
    else:
        # [4] Two tokens divided by the time taken.
        decode_throughput = -num_tokens / (perf_counter() - t)
    # ... show both figures on the progress bar
    # [1, 2, 3] No results. The bar stays at 0 of 2.
    # [4] Two results. The bar moves from 0 to 2 of 2.
    for seq_id, token_ids in output:
        outputs[seq_id] = token_ids
        pbar.update(1)
pbar.close()
# A has the smaller ID, so its result comes first.
outputs = [outputs[seq_id] for seq_id in sorted(outputs.keys())]
# token_ids: [A_1000, A_1001] and [B_3000, B_3001].
outputs = [{"text": self.tokenizer.decode(token_ids), "token_ids": token_ids} for token_ids in outputs]
return outputs
```

The result contains no sign that B’s prompt was split or that a token was thrown away. Across the four steps, the model processed $1000+2048+952+2=4002$ positions. The sampler drew five tokens, and the engine kept four.
