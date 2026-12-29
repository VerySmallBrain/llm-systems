# Trace 1: ordinary inference

:::{admonition} Overview
:class: overview

- One request with a 256-token prompt, nothing cached and enough free blocks.
- Three steps: one prefill and two decodes. The first decode needs a second cache block.
- Each function appears once. Its comments give the values for every step.
:::

The preceding chapters explain how each function works. This one follows a single request through all of them and fills in the values. Where the reason for a step matters, the text links to the chapter that explains it.

## The request

:::{admonition} Question
:class: question

How do the values of one request change in each function, from its prompt to its finished text?
:::

Request P has a 256-token prompt, $P_0$ through $P_{255}$, and may generate three tokens. It runs alone on four GPUs. {doc}`block_manager.py <block_manager>` followed the blocks of the same prompt with a limit of two tokens. Here P generates one more.

```python
# Inference script
prompt = [...]  # The 256 token IDs P_0 to P_255.
sampling_params = SamplingParams(max_tokens=3)
outputs = llm.generate([prompt], sampling_params)
```

Two of the engine’s limits matter here. Both keep their default values.

```python
# config.py — Config
# New positions across all sequences in one prefill batch.
max_num_batched_tokens: int = 16384
# Token positions in one physical cache block.
kvcache_block_size: int = 256
```

Earlier requests have run and finished, so the free block IDs are no longer in numerical order. They are `[7, 9, 11, 3]`. None of those requests began with P’s prompt.

We can follow P using three counts, as in {doc}`scheduler.py <scheduler>`. Let $N$ denote `seq.num_tokens`, the token IDs P knows. Let $C$ denote `seq.num_cached_tokens`, the positions whose keys and values are in the cache. Let $S$ denote `seq.num_scheduled_tokens`, the positions assigned to the current step. In the layer chapters, $N$ counted the token rows in one pass. Here that number is $S$.

The engine calls `step()` three times. The markers `[1]`, `[2]` and `[3]` in the code refer to these steps. Each row shows P after `schedule()` returns and before the model runs.

| Step | $N,C,S$ | Block table | Writes | Count | Then |
|---|---|---|---|---|---|
| `[1]` Prefill | 256, 0, 256 | `[7]` | positions 0–255, slots 1792–2047 | +256 | append $P_{256}$ |
| `[2]` Decode | 257, 256, 1 | `[7, 9]` | position 256, slot 2304 | -1 | append $P_{257}$ |
| `[3]` Decode | 258, 257, 1 | `[7, 9]` | position 257, slot 2305 | -1 | append $P_{258}$ and finish |

## `add_request()`: the starting state

`generate()` submits P before the first step.

```python
# llm_engine.py — LLMEngine.add_request()
def add_request(self, prompt: str | list[int], sampling_params: SamplingParams):
    # P’s prompt is already a list of IDs, so skip the tokenizer.
    if isinstance(prompt, str):
        prompt = self.tokenizer.encode(prompt)
    seq = Sequence(prompt, sampling_params)
    # waiting = [P], running = [].
    self.scheduler.add(seq)
```

The constructor gives P its starting values.

```python
# sequence.py — Sequence.__init__()
self.seq_id = next(Sequence.counter)
# P is in no batch yet.
self.status = SequenceStatus.WAITING
self.token_ids = copy(token_ids)  # [P_0, ..., P_255]
self.last_token = token_ids[-1]   # P_255
# N = 256 known IDs, all supplied by the prompt.
self.num_tokens = len(self.token_ids)
# This stays at 256. Every later ID is a completion token.
self.num_prompt_tokens = len(token_ids)
# C = 0 positions have keys and values in the cache.
self.num_cached_tokens = 0
# S = 0 positions have been assigned to a step.
self.num_scheduled_tokens = 0
self.is_prefill = True
# No physical cache blocks have been assigned to P.
self.block_table = []
self.temperature = sampling_params.temperature  # 1.0
self.max_tokens = sampling_params.max_tokens    # 3
self.ignore_eos = sampling_params.ignore_eos    # False
```

P starts with $(N,C,S)=(256,0,0)$. Its 256 IDs fill exactly one logical block, because $(256+255)//256=1$. It has no physical block to go with it yet.

There is one P from here on. The queues and each step’s batch list hold references to this same object, so a value changed in one function is already changed when the next function reads it.

## `step()`: one pass through the engine

`step()` calls every other function in this chapter. Read it first for what goes in and comes out. The sections after it go inside each call.

```python
# llm_engine.py — LLMEngine.step()
def step(self):
    # [1] Returns ([P], True).
    # [2, 3] Returns ([P], False).
    seqs, is_prefill = self.scheduler.schedule()
    # [1] P has S = 256, so num_tokens = 256.
    # [2, 3] The batch holds one sequence, so num_tokens = -1.
    num_tokens = sum(seq.num_scheduled_tokens for seq in seqs) if is_prefill else -len(seqs)
    # [1] Returns [P_256]. [2] Returns [P_257]. [3] Returns [P_258].
    token_ids = self.model_runner.call("run", seqs, is_prefill)
    # Update N, C and S on the P that schedule() returned.
    self.scheduler.postprocess(seqs, token_ids, is_prefill)
    # [1, 2] P has not finished, so outputs = [].
    # [3] P has finished: [(P’s ID, [P_256, P_257, P_258])].
    outputs = [(seq.seq_id, seq.completion_token_ids) for seq in seqs if seq.is_finished]
    # [1] ([], 256). [2] ([], -1). [3] ([(P’s ID, [...])], -1).
    return outputs, num_tokens
```

**`[1]` Prefill.** The step processes 256 positions and samples one token. The count reports the positions, so it is +256. The token is stored on P, but P has two more to generate, so `outputs` is empty.

**`[2]` Decode.** The step processes one position and samples one token. The count is -1, where the minus sign marks a decode step. `outputs` is still empty.

**`[3]` The last decode.** By the time `outputs` is built, `postprocess()` has removed P from the running queue. The local list `seqs` still refers to P, so its three completion tokens can be read. [Retrieving the completed sequence](llm_engine.md#retrieving-the-completed-sequence) explains why.

## `schedule()`: choosing the batch

P takes the prefill branch once and the decode branch twice.

```python
# scheduler.py — Scheduler.schedule()
def schedule(self) -> tuple[list[Sequence], bool]:
    # Each step starts a new batch. The two queues survive.
    scheduled_seqs = []
    num_batched_tokens = 0

    # prefill
    # [1] waiting = [P], so enter the loop.
    # [2, 3] waiting = [], so go on to decode.
    while self.waiting and len(scheduled_seqs) < self.max_num_seqs:
        seq = self.waiting[0]
        # [1] 16,384 - 0 = 16,384 positions are available.
        remaining = self.max_num_batched_tokens - num_batched_tokens
        if remaining == 0:
            break
        # [1] seq.block_table == [], so enter this branch.
        if not seq.block_table:
            # [1] P needs one block, and four are free.
            # No earlier block can be reused. The result is 0.
            num_cached_blocks = self.block_manager.can_allocate(seq)
            # [1] 0 == -1 is false. Keep going.
            if num_cached_blocks == -1:
                break
            # [1] num_tokens = 256 - 0 * 256 = 256.
            num_tokens = seq.num_tokens - num_cached_blocks * self.block_size
        else:
            # P never reaches this line.
            num_tokens = seq.num_tokens - seq.num_cached_tokens
        # [1] 16384 < 256 is false. The whole prompt fits.
        if remaining < num_tokens and scheduled_seqs:
            break
        if not seq.block_table:
            # [1] block_table = [7], free = [9, 11, 3]. C stays at 0.
            self.block_manager.allocate(seq, num_cached_blocks)
        # [1] S = min(256, 16384) = 256.
        seq.num_scheduled_tokens = min(num_tokens, remaining)
        num_batched_tokens += seq.num_scheduled_tokens
        # [1] 0 + 256 == 256. Move P to running.
        if seq.num_cached_tokens + seq.num_scheduled_tokens == seq.num_tokens:
            seq.status = SequenceStatus.RUNNING
            self.waiting.popleft()    # waiting = [].
            self.running.append(seq)  # running = [P].
        scheduled_seqs.append(seq)

    if scheduled_seqs:
        # [1] Return ([P], True). The decode loop does not run.
        return scheduled_seqs, True

    # decode
    # [2, 3] running = [P].
    while self.running and len(scheduled_seqs) < self.max_num_seqs:
        seq = self.running.popleft()
        # [2] 257 % 256 == 1, so P needs a new block. Three are free.
        # [3] 258 % 256 == 2, so P needs no new block.
        # Both times can_append(P) is True, so skip the loop body.
        while not self.block_manager.can_append(seq):
            if self.running:
                self.preempt(self.running.pop())
            else:
                self.preempt(seq)
                break
        else:
            # [2, 3] S: 0 -> 1.
            seq.num_scheduled_tokens = 1
            # [2] True -> False. [3] It is already False.
            seq.is_prefill = False
            # [2] block_table = [7, 9], free = [11, 3].
            # [3] block_table stays [7, 9].
            self.block_manager.may_append(seq)
            scheduled_seqs.append(seq)
    assert scheduled_seqs
    # [2, 3] Put P back: running = [P].
    self.running.extendleft(reversed(scheduled_seqs))
    # [2, 3] Return ([P], False).
    return scheduled_seqs, False
```

**`[1]` The whole prompt is scheduled.** P is first in the waiting queue and the batch is empty, so 16,384 positions are available. P holds no blocks, so `can_allocate()` checks two things: whether P fits, and how many cached blocks it can reuse. A result of `-1` would mean that it does not fit. The result is `0`, which means that it fits and reuses nothing. P’s one block is also its final block, and [the final prompt block](block_manager.md#the-final-prompt-block) is never reused.

All $256-0\times256=256$ positions therefore need computation. `allocate()` takes block 7 from the front of the free queue, and `min(256, 16384)` sets $S$ to 256. Now $C+S=0+256=N$, so P moves to the running queue. Its status is `RUNNING`, although the model has not computed any of its keys. P leaves with $(N,C,S)=(256,0,256)$.

**`[2]` P needs a second block.** After step `[1]`, P returned to the scheduler with $(257,256,0)$. The waiting queue is empty, so the prefill loop does not run and `scheduled_seqs` is still empty. Execution continues to the decode loop.

The remainder $257\bmod256=1$ means that P’s newest token is the first in a new logical block. `can_append()` checks for one free block and finds three. The inner `while` loop ends without a `break`, so its `else` clause runs. $S$ becomes 1, `is_prefill` becomes `False`, and `may_append()` takes block 9. P leaves with $(257,256,1)$ and the block table `[7, 9]`.

**`[3]` P stays in the same block.** P arrives with $(258,257,0)$. The remainder is now 2, so the newest token goes into block 9 beside the previous one. The same lines run, but `may_append()` changes nothing. P leaves with $(258,257,1)$.

## `call()`: sending P to the workers

P exists only in the main process, but all four GPUs must run it. Rank 0 sends the command before it runs the method itself.

```python
# model_runner.py — ModelRunner.call(), on rank 0
def call(self, method_name, *args):
    # method_name = "run" on every step.
    # [1] args = ([P], True). [2, 3] args = ([P], False).
    if self.world_size > 1 and self.rank == 0:
        self.write_shm(method_name, *args)
    method = getattr(self, method_name, None)
    # Equivalent to self.run([P], is_prefill).
    return method(*args)
```

`write_shm()` serialises the command, and that calls `__getstate__()` on P.

```python
# sequence.py — Sequence.__getstate__()
def __getstate__(self):
    # [1] is_prefill is True, so send all 256 IDs.
    # [2] Send one ID, P_256. [3] Send one ID, P_257.
    last_state = self.last_token if not self.is_prefill else self.token_ids
    # [1] (256, 256, 0, 256, [7], [P_0, ..., P_255])
    # [2] (257, 256, 256, 1, [7, 9], P_256)
    # [3] (258, 256, 257, 1, [7, 9], P_257)
    return (self.num_tokens, self.num_prompt_tokens, self.num_cached_tokens, self.num_scheduled_tokens, self.block_table, last_state)
```

The first four values are $N$, the prompt length, $C$ and $S$. The prompt length stays at 256 throughout.

**`[1]` The workers receive the whole prompt.** Every worker needs all 256 IDs, because all of them enter the model in this step.

**`[2]` and `[3]` The workers receive one ID.** Each GPU already holds the keys and values of the earlier positions, so the workers need only the newest token and the numbers that locate it. {doc}`sequence.py <sequence>` explains how a worker rebuilds P from this tuple.

## `prepare_prefill()` and `prepare_decode()`: building the inputs

All four ranks now run the same method on their own copy of P. `run()` calls one of two functions, depending on `is_prefill`.

### Prefill, on step `[1]`

```python
# model_runner.py — ModelRunner.prepare_prefill()
for seq in seqs:
    # start = C = 0
    start = seq.num_cached_tokens
    # S = 256 queries
    seqlen_q = seq.num_scheduled_tokens
    # 0 + 256 = 256
    end = start + seqlen_q
    # 256 keys, from position 0 to the end.
    seqlen_k = end
    # seq[0:256] is P_0 to P_255.
    input_ids.extend(seq[start:end])
    # 0 to 255
    positions.extend(range(start, end))
    # Both running totals become [0, 256].
    cu_seqlens_q.append(cu_seqlens_q[-1] + seqlen_q)
    cu_seqlens_k.append(cu_seqlens_k[-1] + seqlen_k)
    # Both maximums are 256.
    max_seqlen_q = max(seqlen_q, max_seqlen_q)
    max_seqlen_k = max(seqlen_k, max_seqlen_k)
    # P holds block 7, so this is not the warmup pass.
    if not seq.block_table:    # warmup
        continue
    # 0 // 256 = 0
    start_block = start // self.block_size
    # (256 + 255) // 256 = 1
    end_block = (end + self.block_size - 1) // self.block_size
    # range(0, 1) visits logical block 0 only.
    for i in range(start_block, end_block):
        # Logical block 0 is physical block 7. 7 * 256 = 1792.
        slot_start = seq.block_table[i] * self.block_size
        if i == start_block:
            # 1792 + 0 % 256 = 1792
            slot_start += start % self.block_size
        # 0 != 1 - 1 is false, so take the else branch.
        if i != end_block - 1:
            slot_end = seq.block_table[i] * self.block_size + self.block_size
        else:
            # 1792 + 256 - 0 * 256 = 2048
            slot_end = seq.block_table[i] * self.block_size + end - i * self.block_size
        # Slots 1792 to 2047.
        slot_mapping.extend(range(slot_start, slot_end))
# 256 > 256 is false, so block_tables stays None.
if cu_seqlens_k[-1] > cu_seqlens_q[-1]:    # prefix cache
    block_tables = self.prepare_block_tables(seqs)
# ... convert the lists to tensors
set_context(True, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k, slot_mapping, None, block_tables)
return input_ids, positions
```

P supplies the slice `seq[0:256]`, which is its whole prompt. Position 0 goes to slot 1792 and position 255 to slot 2047, filling block 7 completely.

P has 256 queries and 256 keys, so $N_q=S=256$ and $N_k=C+S=256$. No query needs a key from an earlier step. The block table is therefore left out of the context, and attention reads the keys and values it has just computed.

### Decode, on steps `[2]` and `[3]`

```python
# model_runner.py — ModelRunner.prepare_decode()
for seq in seqs:
    # [2] P_256. [3] P_257.
    input_ids.append(seq.last_token)
    # [2] 257 - 1 = 256. [3] 258 - 1 = 257.
    positions.append(len(seq) - 1)
    # [2] 257. [3] 258. The newest token is included.
    context_lens.append(len(seq))
    # block_table[-1] = 9 on both steps, and 9 * 256 = 2304.
    # [2] The last block holds 1 ID:  2304 + 1 - 1 = 2304.
    # [3] The last block holds 2 IDs: 2304 + 2 - 1 = 2305.
    slot_mapping.append(seq.block_table[-1] * self.block_size + seq.last_block_num_tokens  - 1)
# ... convert the lists to tensors
# [2, 3] block_tables = [[7, 9]].
block_tables = self.prepare_block_tables(seqs)
set_context(False, slot_mapping=slot_mapping, context_lens=context_lens, block_tables=block_tables)
return input_ids, positions
```

**`[2]`** The input is $P_{256}$, the token sampled at the end of step `[1]`. Its position is one more than position 255, but its slot jumps from 2047 to 2304, because block 9 follows block 7 in P’s table and not in memory. With $S=1$ and $C=256$, there is $N_q=1$ query and $N_k=257$ keys. This time the block table is needed, because 256 of those keys were computed in the previous step.

**`[3]`** The input is $P_{257}$. Position 257 is next to position 256 inside block 9, so the slot moves by one. The one query can use $N_k=257+1=258$ keys.

## `run()`: running the model and sampling

```python
# model_runner.py — ModelRunner.run()
def run(self, seqs: list[Sequence], is_prefill: bool) -> list[int]:
    # [1] 256 IDs and 256 positions. [2, 3] One of each.
    input_ids, positions = self.prepare_prefill(seqs) if is_prefill else self.prepare_decode(seqs)
    # Rank 0 holds P’s temperature, 1.0. The workers hold None.
    temperatures = self.prepare_sample(seqs) if self.rank == 0 else None
    # [1] Run the model’s forward pass directly.
    # [2, 3] Replay the CUDA graph for a batch of one (the default).
    logits = self.run_model(input_ids, positions, is_prefill)
    # Rank 0: [1] [P_256]. [2] [P_257]. [3] [P_258]. Workers: None.
    token_ids = self.sampler(logits, temperatures).tolist() if self.rank == 0 else None
    reset_context()
    return token_ids
```

The model itself is the subject of {doc}`qwen3.py <qwen3>`. These are the sizes that P gives it on each step.

| | `[1]` | `[2]` | `[3]` |
|---|---|---|---|
| Input embeddings | $(256,1024)$ | $(1,1024)$ | $(1,1024)$ |
| Queries, $N_q$ | 256 | 1 | 1 |
| Keys available, $N_k$ | 256 | 257 | 258 |
| Rows of K and V written in each layer | 256 | 1 | 1 |
| Row that the LM head uses | 255 | 0 | 0 |
| Logits on rank 0 | $(1,151936)$ | $(1,151936)$ | $(1,151936)$ |

**`[1]`** The model returns 256 hidden states. Only the last one is needed, for $P_{255}$ at position 255. Its logits predict the token at position 256. The prompt ends at position 255, so this prediction is new, and the sample becomes $P_{256}$.

**`[2]`** $P_{256}$ was sampled in step `[1]` but has not been an input until now. Each layer writes its key and value to slot 2304 before attention reads the cache, so the query can use its own key along with the 256 earlier ones. The one hidden state predicts position 257, and the sample becomes $P_{257}$.

**`[3]`** The same happens with $P_{257}$ at slot 2305. The sample is $P_{258}$.

The number of logit rows never changes, because each step predicts one next token for one sequence. Only the number of input rows does.

## `postprocess()`: updating P

`schedule()` set $S$ and may have changed the block table. `postprocess()` now changes $C$ and $N$.

```python
# scheduler.py — Scheduler.postprocess()
def postprocess(self, seqs: list[Sequence], token_ids: list[int], is_prefill: bool):
    for seq, token_id in zip(seqs, token_ids):
        # [1] Full blocks: 0 // 256 = 0 before, 256 // 256 = 1 after.
        #     Record the hash of block 7.
        # [2, 3] 1 before and 1 after. There is nothing to record.
        self.block_manager.hash_blocks(seq)
        # [1] C = 0 + 256 = 256.
        # [2] C = 256 + 1 = 257.
        # [3] C = 257 + 1 = 258.
        seq.num_cached_tokens += seq.num_scheduled_tokens
        # S = 0 after every step.
        seq.num_scheduled_tokens = 0
        # [1] 256 < 256 is false. Keep the sample.
        # [2, 3] is_prefill is False. Keep the sample.
        if is_prefill and seq.num_cached_tokens < seq.num_tokens:
            continue
        # [1] N = 257. [2] N = 258. [3] N = 259.
        seq.append_token(token_id)
        # None of these three samples is EOS.
        # [1] 257 - 256 = 1 completion token. 1 == 3 is false.
        # [2] 258 - 256 = 2 completion tokens. 2 == 3 is false.
        # [3] 259 - 256 = 3 completion tokens. 3 == 3 is true.
        if (not seq.ignore_eos and token_id == self.eos) or seq.num_completion_tokens == seq.max_tokens:
            # Only [3] reaches these lines.
            seq.status = SequenceStatus.FINISHED
            # Release 9, then 7. free = [11, 3, 9, 7].
            # block_table = [] and C = 0.
            self.block_manager.deallocate(seq)
            self.running.remove(seq)  # running = [].
```

This is the state that the next step starts from.

| After step | $N,C,S$ | Status | Block table | Free blocks |
|---|---|---|---|---|
| `[1]` | 257, 256, 0 | `RUNNING` | `[7]` | `[9, 11, 3]` |
| `[2]` | 258, 257, 0 | `RUNNING` | `[7, 9]` | `[11, 3]` |
| `[3]` | 259, 0, 0 | `FINISHED` | `[]` | `[11, 3, 9, 7]` |

**`[1]`** Every position in the prompt now has a key and value, so $C$ rises to 256. $P_{256}$ then raises $N$ to 257. P knows 257 token IDs, which need two blocks, but it holds only block 7. That is why step `[2]` begins by taking another.

**`[2]`** $C$ and $N$ each rise by one. Between decode steps, $N-C$ is always 1: the token that was just sampled and has yet to go through the model.

**`[3]`** $P_{258}$ is the third completion token, so P reaches its limit. It is never used as an input, so it has no key or value. P then gives up its blocks and $C$ falls from 258 to 0. The cache itself is not erased. Block 7 still holds 256 rows and its hash, so [a later request with the same prefix](block_manager.md#prefix-matching) can use them.

**What if the first sample had been EOS?** On step `[1]`, `token_id == self.eos` would be true. P would finish with one completion token, release block 7 and never reach steps `[2]` and `[3]`. [Detecting completion](scheduler.md#detecting-completion) explains both conditions.

## Back in `generate()`: the result

```python
# llm_engine.py — LLMEngine.generate()
outputs = {}
prefill_throughput = decode_throughput = 0.
# Before [1], waiting = [P]. Before [2] and [3], running = [P].
# After [3], both queues are empty and the loop ends.
while not self.is_finished():
    t = perf_counter()
    # [1] ([], 256). [2] ([], -1). [3] ([(P’s ID, [...])], -1).
    output, num_tokens = self.step()
    if num_tokens > 0:
        # [1] 256 positions divided by the time taken.
        prefill_throughput = num_tokens / (perf_counter() - t)
    else:
        # [2, 3] One token divided by the time taken.
        decode_throughput = -num_tokens / (perf_counter() - t)
    # ... show both figures on the progress bar
    # [1, 2] output = [], so this loop does not run.
    # [3] Store P’s result. The bar moves from 0 to 1 of 1.
    for seq_id, token_ids in output:
        outputs[seq_id] = token_ids
        pbar.update(1)
pbar.close()
# There is one result, so sorting changes nothing.
outputs = [outputs[seq_id] for seq_id in sorted(outputs.keys())]
# [{"text": "...", "token_ids": [P_256, P_257, P_258]}]
outputs = [{"text": self.tokenizer.decode(token_ids), "token_ids": token_ids} for token_ids in outputs]
return outputs
```

**`[1]` and `[2]`** These steps change only the throughput figures. The progress bar stays at 0 of 1, although P has already generated two tokens by the end of step `[2]`.

**`[3]`** The third step returns P’s result, and the bar reaches 1 of 1. Both queues are now empty, so `is_finished()` returns `True` and the loop ends. The tokenizer turns the three IDs into text. The prompt is not part of the result.

Across the three steps, the model processed $256+1+1=258$ positions and the sampler drew three tokens. P ends with 259 token IDs because the last sample was never processed.

{doc}`Trace 2 <trace_prefix>` starts from the blocks that P leaves behind.
