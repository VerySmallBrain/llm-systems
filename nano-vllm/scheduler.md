# scheduler.py: scheduling and sequence transitions

:::{admonition} Overview
:class: overview

- Waiting prompts are scheduled before running sequences, in separate prefill and decode batches.
- A prompt too long for one batch is processed in chunks.
- When the cache runs out, the most recent sequence is paused and resumed later from its token IDs.
:::

Source file: [engine/scheduler.py](https://github.com/GeeeekExplorer/nano-vllm/blob/main/nanovllm/engine/scheduler.py).

## Batch selection and scheduling priority

:::{admonition} Question
:class: question

How does the scheduler decide which sequences to include in the next forward pass?
:::

Suppose A and B are undergoing decode when a new request C arrives with a 128-token prompt. Set `max_num_seqs = 2` for this example.

```python
self.running = deque([A, B])
self.waiting = deque([C])
```

### Prefill priority

The scheduler considers waiting sequences before running sequences. If it successfully schedules any prefill tokens, it returns the prefill batch without entering the decode branch.

```python
# scheduler.py — Scheduler.schedule() (first call, prefill excerpt)

scheduled_seqs = []
num_batched_tokens = 0

# C is waiting, so consider C before A and B.
while self.waiting and len(scheduled_seqs) < self.max_num_seqs:
    seq = self.waiting[0]  # C
    remaining = self.max_num_batched_tokens - num_batched_tokens
    # 16,384 - 0 = 16,384 available new positions.

    # ... check cache capacity and allocate blocks

    # C has 128 uncached tokens.
    seq.num_scheduled_tokens = min(num_tokens, remaining)
    # min(128, 16384) = 128
    num_batched_tokens += seq.num_scheduled_tokens

    # C's entire remaining prompt is scheduled: 0 + 128 == 128.
    if seq.num_cached_tokens + seq.num_scheduled_tokens == seq.num_tokens:
        seq.status = SequenceStatus.RUNNING
        self.waiting.popleft()    # Remove C from waiting.
        self.running.append(seq)  # running = [A, B, C]

    scheduled_seqs.append(seq)  # [C]

if scheduled_seqs:
    return scheduled_seqs, True  # ([C], True)

# Decode scheduling follows here.
```

If C can be admitted, the runner processes its 128 prompt tokens while A and B wait for their next decode pass. C moves into the running queue when all its remaining prompt tokens have been scheduled, even before the forward pass actually executes. The runner then completes C's prefill, and postprocessing retains its first sampled completion token.

If C cannot be admitted because of insufficient KV-cache capacity and no other prefill sequence has been selected, the scheduler proceeds to decode instead, provided the running sequences' cache requirements can be met. Nano-vLLM therefore constructs separate prefill and decode batches.

### Scheduling limits

The two configuration parameters constrain different quantities.

```python
# config.py — Default configuration

max_num_seqs = 512
max_num_batched_tokens = 16384
```

`max_num_seqs` limits the number of sequences selected for a single forward pass, not the number of sequences in the running queue. `max_num_batched_tokens` limits the number of new token positions scheduled during prefill.

During decode, each selected sequence contributes exactly one token, regardless of its current context length.

The waiting queue holds sequences that still need to be scheduled for initial, incomplete or resumed prefill. The running queue holds sequences whose remaining prefill positions have all been scheduled and which are available for subsequent decode. Being in the running queue does not mean that a sequence is included in the current batch: it may still be waiting for its turn to decode.

### Preserving decode priority

After C completes prefill, assume C has not finished generating and no new requests have arrived. The next call to `schedule()` finds an empty waiting queue and a running queue containing A, B and C. With `max_num_seqs = 2`, only A and B are selected for the next decode pass.

```python
# scheduler.py — Scheduler.schedule() (second call, decode excerpt)

# waiting = deque([])
# running = deque([A, B, C])

while self.running and len(scheduled_seqs) < self.max_num_seqs:
    seq = self.running.popleft()
    # First iteration: A
    # Second iteration: B

    # ... check cache capacity (both A and B can append)

    # Each selected sequence contributes one new token.
    # These lines belong to the successful can_append branch.
    seq.num_scheduled_tokens = 1
    seq.is_prefill = False
    self.block_manager.may_append(seq)
    scheduled_seqs.append(seq)

# running = deque([C])
# scheduled_seqs = [A, B]

self.running.extendleft(reversed(scheduled_seqs))

# reversed([A, B]) produces B, then A.
# Prepend B: [B, C]
# Prepend A: [A, B, C]

return scheduled_seqs, False
```

The reversal is necessary because `extendleft()` inserts each successive element at the beginning of the deque. Without reversing the selected sequences, the resulting queue would be `[B, A, C]`.

The original ordering is therefore preserved across decode passes rather than rotated in round-robin fashion. C stays in the running queue, despite not being included in this particular forward pass.

## Chunked prefill

:::{admonition} Question
:class: question

How does Nano-vLLM implement chunked prefill, and when does a prompt require more than one forward pass?
:::

B has a 3,000-token prompt. The scheduler considers B three times, but the model processes B only twice. The first time, another prompt A has already taken 1,000 positions in the batch. We’ll follow the same `Sequence` object for B through all three calls.

```python
# config.py — Config
# New positions across all sequences in one prefill batch.
max_num_batched_tokens: int = 16384
# Number of sequences the scheduler may select at once.
max_num_seqs: int = 512
# Configured length of one sequence, including its completion.
max_model_len: int = 4096
```

With Nano-vLLM’s defaults, a 4,096-token prompt fits in an empty batch. For this example only, keep `max_model_len = 4096` and reduce `max_num_batched_tokens` to 2,048. Neither prompt has a cached prefix, and there is enough KV-cache space for both.

`LLMEngine.add_request()` creates a `Sequence` for each prompt. B already has all 3,000 token IDs when it enters the waiting queue. Its keys and values have yet to be computed.

```python
# sequence.py — Sequence.__init__()
self.token_ids = copy(token_ids)
self.last_token = token_ids[-1]
# N = 3,000 known IDs, all supplied by B’s prompt.
self.num_tokens = len(self.token_ids)
self.num_prompt_tokens = len(token_ids)
# C = 0 positions have keys and values in the cache.
self.num_cached_tokens = 0
# S = 0 positions have been assigned to a forward pass.
self.num_scheduled_tokens = 0
self.is_prefill = True
# No physical cache blocks have been assigned to B.
self.block_table = []
```

We can follow B using three counts. Let $N$ denote `seq.num_tokens`, $C$ denote `seq.num_cached_tokens` and $S$ denote `seq.num_scheduled_tokens`. At the start of prefill, $(N,C,S)=(3{,}000,0,0)$. During prefill, B supplies the slice $[C,C+S)$ of the original prompt.

```python
# scheduler.py — Scheduler.__init__()
self.max_num_seqs = config.max_num_seqs
self.max_num_batched_tokens = config.max_num_batched_tokens
# ...
# Measured in token positions per physical block.
self.block_size = config.kvcache_block_size
self.block_manager = BlockManager(
    config.num_kvcache_blocks, config.kvcache_block_size
)
# These queues belong to the scheduler and survive each call to step().
self.waiting: deque[Sequence] = deque()
self.running: deque[Sequence] = deque()
```

`Scheduler.add()` puts A and then B in `self.waiting`. The scheduler keeps `self.waiting` and `self.running` across calls. Inside `schedule()`, each call creates a new list, `scheduled_seqs`, for the current batch. The comments marked `[1]`, `[2]` and `[3]` show which branches B takes on successive calls.

```python
# scheduler.py — Scheduler.schedule() — prefill
def schedule(self) -> tuple[list[Sequence], bool]:
    # Each call starts a new batch. The two queues survive.
    scheduled_seqs = []
    num_batched_tokens = 0

    # prefill
    while self.waiting and len(scheduled_seqs) < self.max_num_seqs:
        # Call 1 selects A, then considers B. Calls 2 and 3 start with B.
        seq = self.waiting[0]
        # For B, remaining = 1,048 on call 1 and 2,048 on calls 2 and 3.
        remaining = self.max_num_batched_tokens - num_batched_tokens
        if remaining == 0:
            break

        # [1, 2] seq.block_table == [], so enter this branch.
        if not seq.block_table:
            # B fits with no reusable prefix. The result is 0.
            num_cached_blocks = self.block_manager.can_allocate(seq)
            # For B, 0 == -1 is false. Keep going.
            if num_cached_blocks == -1:
                break
            # Both times num_tokens = 3,000 - 0 * 256 = 3,000.
            num_tokens = (
                seq.num_tokens - num_cached_blocks * self.block_size
            )
        else:
            # [3] B already has 12 blocks. 3,000 - 2,048 = 952.
            num_tokens = seq.num_tokens - seq.num_cached_tokens

        # [1] 1048 < 3000 and [A]  -> break. B has no blocks.
        # [2] 2048 < 3000 and []   -> no break. Reserve B’s blocks.
        # [3] 2048 < 952 is false  -> no break. Reuse B’s blocks.
        if remaining < num_tokens and scheduled_seqs:
            break
        if not seq.block_table:
            # Call 2 reserves 12 blocks. Call 3 skips this allocation.
            self.block_manager.allocate(seq, num_cached_blocks)

        # For B, call 2 assigns 2,048 positions and call 3 assigns 952.
        seq.num_scheduled_tokens = min(num_tokens, remaining)
        num_batched_tokens += seq.num_scheduled_tokens

        # [2] 0 + 2,048 != 3,000. B stays in waiting.
        # [3] 2,048 + 952 == 3,000. Move B to running.
        if seq.num_cached_tokens + seq.num_scheduled_tokens == seq.num_tokens:
            seq.status = SequenceStatus.RUNNING
            self.waiting.popleft()
            self.running.append(seq)

        # Both [2] and [3] reach this line. Include B in this batch.
        scheduled_seqs.append(seq)

    if scheduled_seqs:
        # The three calls return [A], [B] and [B], each with True.
        return scheduled_seqs, True
```

**First call. B waits.** A takes 1,000 positions, leaving $R=2{,}048-1{,}000=1{,}048$. The loop now selects B as its candidate. B’s block table is empty, so `if not seq.block_table` is true. `BlockManager.can_allocate(seq)` checks cache capacity and counts reusable prefix blocks without reserving anything. It returns `-1` if the request cannot fit. Otherwise it returns the number of blocks that can be reused.

For B the result is `0`. The check against `-1` fails, so execution reaches `num_tokens = 3000 - 0 * 256`. This tells the scheduler how many positions need computation. B still has `seq.num_scheduled_tokens = 0`.

At the next test, `remaining < num_tokens` is true and `scheduled_seqs` contains A. Python treats the nonempty list as true, so `break` ends the loop before B reaches `allocate()`. The engine runs A alone. At the return from `schedule()`, `scheduled_seqs = [A]`, `self.running` holds A, and `self.waiting` holds B. B still has an empty block table and $(N,C,S)=(3{,}000,0,0)$.

**Second call. B gets its first 2,048 positions.** The scheduler repeats the same calculation for B. This time `scheduled_seqs` is empty. Even though $2{,}048<3{,}000$, the second half of the condition is false. Only the first sequence in a batch can be split this way.

`allocate()` now assigns $\lceil 3{,}000/256\rceil=12$ physical blocks for the whole prompt. The blocks are reserved, but no keys or values have been written yet. Of the 3,000 positions still to compute, the scheduler assigns

$$
S=\min(N-C,R)=\min(3{,}000-0,2{,}048)=2{,}048.
$$

The two calls to `append()` have different indentation. Because $C+S<N$, the scheduler skips `self.running.append(seq)`. It still executes `scheduled_seqs.append(seq)`. B remains first in `self.waiting` and is also the only sequence in the current batch.

```python
# llm_engine.py — LLMEngine.step()
# On call 2, seqs receives the list [B] returned by schedule().
seqs, is_prefill = self.scheduler.schedule()
# ...
# Run B’s first chunk on the model.
token_ids = self.model_runner.call("run", seqs, is_prefill)
# Write the new counts back to the same Sequence object.
self.scheduler.postprocess(seqs, token_ids, is_prefill)
```

When `schedule()` returns, the local name `scheduled_seqs` goes out of scope. The list lives on as `seqs` inside `LLMEngine.step()`. On rank 0, `seqs[0]` and `self.scheduler.waiting[0]` refer to the same object. This is why the scheduler will see the new cached count on its next call.

```python
# model_runner.py — ModelRunner.prepare_prefill()
# First chunk starts at 0. Second chunk starts at 2,048.
start = seq.num_cached_tokens
# B supplies 2,048 queries on call 2 and 952 on call 3.
seqlen_q = seq.num_scheduled_tokens
end = start + seqlen_q
# Keys cover the prefix as well, giving 2,048 then 3,000.
seqlen_k = end
# B supplies seq[0:2048] and later seq[2048:3000].
input_ids.extend(seq[start:end])
positions.extend(range(start, end))
```

For the first chunk, the final query is at position 2,047. The sampler predicts an ID for position 2,048, but B’s original prompt already supplies that ID.

```python
# scheduler.py — Scheduler.postprocess()
for seq, token_id in zip(seqs, token_ids):
    # Identify blocks completed by this chunk before changing C.
    self.block_manager.hash_blocks(seq)
    # Call 2 advances C from 0 to 2,048. Call 3 advances it to 3,000.
    seq.num_cached_tokens += seq.num_scheduled_tokens
    # The next call assigns a new S.
    seq.num_scheduled_tokens = 0
    if is_prefill and seq.num_cached_tokens < seq.num_tokens:
        # On call 2, 2,048 < 3,000. Discard the prediction.
        continue
    # On call 3, 3,000 < 3,000 is false. Keep the sample.
    seq.append_token(token_id)
```

After `continue`, B has $(N,C,S)=(3{,}000,2{,}048,0)$. When `step()` returns, the batch list can be garbage-collected if no other references remain. B survives in `self.waiting`, along with its 12 block IDs and updated counts.

**Third call. B resumes at position 2,048.** B’s block table is now populated, so the scheduler takes the `else` branch. The local `num_tokens` is $3{,}000-2{,}048=952$, while `seq.num_tokens` is still 3,000. Those 952 positions fit, and the scheduler skips the allocation because B already holds its blocks.

This time $C+S=2{,}048+952=3{,}000=N$. The scheduler moves B to `self.running` before the forward pass and adds it to the new `scheduled_seqs` list. Across the two passes, `prepare_prefill()` has selected these slices of B.

$$
\begin{aligned}
\left[0,2048\right) &\quad 2{,}048\ \text{new queries},\\
\left[2048,3000\right) &\quad 952\ \text{new queries}.
\end{aligned}
$$

B’s final query can attend to all 3,000 positions. `postprocess()` advances the cached count to 3,000, so the condition for `continue` is now false. The prediction for position 3,000 becomes B’s first completion token.

```python
# sequence.py — Sequence.append_token()
def append_token(self, token_id: int):
    self.token_ids.append(token_id)
    self.last_token = token_id
    # Only the known ID count grows. The new token has yet to run.
    self.num_tokens += 1
```

B now has $(N,C,S)=(3{,}001,3{,}000,0)$. Its first decode pass will process the one known token whose keys and values have yet to be computed.

## Sequence preemption

:::{admonition} Question
:class: question

What happens to a sequence and its cached representations when it is preempted?
:::

Suppose A and B are waiting for their next decode pass. The running queue contains `[A, B]` and the free queue is empty. A’s 256-token prompt fills block 7. B shares that prefix and stores three further prompt positions in block 11. Each sequence has already sampled its first completion token.

A needs space for position 256. Follow the decode branch on the first call to `schedule()`, then the prefill branch on the next call. Assume A finishes after this decode step, releasing enough space for B.

```python
# scheduler.py — Scheduler.schedule()
# Call 1 starts with running = [A, B], waiting = [], free_block_ids = [].
# A holds [7]. B holds [7, 11]. They share the first 256 positions.
def schedule(self) -> tuple[list[Sequence], bool]:
    scheduled_seqs = []
    num_batched_tokens = 0

    # PREFILL. Call 1 skips this loop. Call 2 finds the preempted B here.
    while self.waiting and len(scheduled_seqs) < self.max_num_seqs:
        # Inspect B at the front of the waiting queue without removing it.
        seq = self.waiting[0]
        # Remaining token budget for this batch, not remaining KV-cache space.
        # B is the first candidate, so num_batched_tokens = 0.
        remaining = self.max_num_batched_tokens - num_batched_tokens
        # Stop scheduling if the batch's token budget is exhausted.
        if remaining == 0:
            break

        # Preempted B retains 260 IDs but has an empty block table.
        if not seq.block_table:
            # A finished: free_block_ids = [11, 7].
            # Case 3: block 7 matches, and both required blocks are free.
            num_cached_blocks = self.block_manager.can_allocate(seq)  # 1
            # -1 means insufficient free blocks; B proceeds here.
            if num_cached_blocks == -1:
                break
            # Reuse positions 0–255; process 256–259 (3 prompt + 1 completion).
            # num_tokens = 260 - 256 = 4.
            num_tokens = (
                seq.num_tokens - num_cached_blocks * self.block_size
            )
        else:
            num_tokens = seq.num_tokens - seq.num_cached_tokens
        if remaining < num_tokens and scheduled_seqs:
            break

        # Reclaim 7 for the prefix and take 11 for the four remaining IDs.
        if not seq.block_table:
            self.block_manager.allocate(seq, num_cached_blocks)
        # B schedules min(4, remaining) = 4 tokens, assuming sufficient budget.
        seq.num_scheduled_tokens = min(num_tokens, remaining)
        # Total tokens scheduled across the batch: 0 + 4 = 4.
        num_batched_tokens += seq.num_scheduled_tokens
        # B has 256 cached + 4 scheduled = 260 known IDs. Prefill will finish.
        if seq.num_cached_tokens + seq.num_scheduled_tokens == seq.num_tokens:
            seq.status = SequenceStatus.RUNNING
            self.waiting.popleft()
            self.running.append(seq)
        scheduled_seqs.append(seq)

    if scheduled_seqs:
        # Call 2 returns [B] for prefill, including the previously generated completion token B_259.
        return scheduled_seqs, True

    # DECODE. Call 1 reaches this loop with running = [A, B].
    while self.running and len(scheduled_seqs) < self.max_num_seqs:
        # Select A from the front. B remains at the back.
        seq = self.running.popleft()
        # A has 257 IDs. Position 256 needs a new block, but none is free.
        while not self.block_manager.can_append(seq):
            if self.running:
                # Pause B. Block 7 stays shared until B releases its reference.
                # Block 11 becomes free, so the next can_append(A) succeeds.
                self.preempt(self.running.pop())
            else:
                # If A were the only candidate and still blocked, pause A itself.
                self.preempt(seq)
                break
        else:
            # The while loop ended without break. Its else clause runs.
            seq.num_scheduled_tokens = 1
            seq.is_prefill = False
            # A claims block 11. Its table becomes [7, 11].
            self.block_manager.may_append(seq)
            scheduled_seqs.append(seq)
    assert scheduled_seqs
    # Restore A to running. B stays first in waiting.
    self.running.extendleft(reversed(scheduled_seqs))
    # Call 1 returns [A] for decode. A finishes after this pass.
    return scheduled_seqs, False
```

`popleft()` selects A from the front. With 257 known IDs and no free blocks, `can_append(A)` is false. The scheduler takes B from the back of `self.running` and calls `preempt(B)`.

```python
# scheduler.py — Scheduler.preempt()
# Preempt B while A needs another physical block for decode.
def preempt(self, seq: Sequence):
    seq.status = SequenceStatus.WAITING
    # The next pass must rebuild B’s context from its known IDs.
    seq.is_prefill = True
    # Release 11 first (1 to 0) and 7 second (2 to 1). Only 11 is free.
    # B’s block table becomes [] and its cached count falls to 0.
    self.block_manager.deallocate(seq)
    # B keeps its 259 prompt IDs and first sample. waiting becomes [B].
    self.waiting.appendleft(seq)
```

Releasing B changes block 11’s reference count from 1 to 0 and block 7’s from 2 to 1. The scheduler tests `can_append(A)` again. Block 11 is now free, so the `while` loop ends without a `break` and its `else` clause assigns that block to A. A now holds both blocks. When it finishes, it releases 11 and then 7, leaving `free_block_ids = [11, 7]`.

B now has an empty block table and `num_cached_tokens = 0`. Its 259 original prompt IDs and its sampled token $B_{259}$ are still in `token_ids`.

```python
# sequence.py — Sequence properties
# Preemption released B’s cache blocks. The 260 known IDs survive.
@property
def num_completion_tokens(self):
    # 260 - 259 = 1 completion token, even with zero cached positions.
    return self.num_tokens - self.num_prompt_tokens

@property
def prompt_token_ids(self):
    # B’s original prompt ends at index 258.
    return self.token_ids[:self.num_prompt_tokens]

@property
def completion_token_ids(self):
    # token_ids[259:] still holds B_259. Reprocess it to predict B_260.
    return self.token_ids[self.num_prompt_tokens:]
```

On the second call, `can_allocate(B)` still finds the hash for block 7. The manager reclaims 7 from the back of the queue and takes 11 from the front. B can resume by processing positions 256 through 259. If the prefix had been overwritten and no match remained, B would need to process all 260 positions.

To summarise the chronology, B’s original prefill computes KV for positions 0–258. The sampler generates $B_{259}$, which is appended to `seq.token_ids`. Preemption occurs before B’s next decode pass. During resumed prefill, B reuses the KV for positions 0–255, recomputes positions 256–258 and computes KV for position 259 for the first time. The next prediction is for $B_{260}$.

## Sequence termination

:::{admonition} Question
:class: question

How does the scheduler determine when a sequence has finished generating?
:::

The caller can specify the maximum number of generated tokens for each request through `SamplingParams`. By default, the completion limit is 64 tokens.

```python
# User-facing inference call

sampling_params = SamplingParams(max_tokens=3)

outputs = llm.generate(prompts, sampling_params)
```

The sequence stores this limit during construction. It applies to newly generated tokens, excluding the original prompt. The caller can provide a separate `SamplingParams` object for each request.

### Detecting completion

Suppose request A contains five prompt tokens and has already generated two completion tokens. Before its next decode pass, it has seven known token IDs, six cached positions and one scheduled token.

```python
# scheduler.py — Scheduler.postprocess()

for seq, token_id in zip(seqs, token_ids):
    self.block_manager.hash_blocks(seq)

    # The seventh known token has now been processed.
    seq.num_cached_tokens += seq.num_scheduled_tokens
    # 6 + 1 = 7

    seq.num_scheduled_tokens = 0

    if is_prefill and seq.num_cached_tokens < seq.num_tokens:
        continue  # Not applicable during decode.

    seq.append_token(token_id)
    # num_tokens = 7 + 1 = 8
    # num_completion_tokens = 8 - 5 = 3

    if (not seq.ignore_eos and token_id == self.eos) or (
        seq.num_completion_tokens == seq.max_tokens
    ):
        # 3 == 3: generation is complete.
        seq.status = SequenceStatus.FINISHED
        self.block_manager.deallocate(seq)
        self.running.remove(seq)
```

Generation stops when the completion limit is reached or an EOS token is sampled, whichever occurs first. Setting `ignore_eos=True` disables the latter termination condition.

The final sampled token remains in the sequence's token history, but its keys and values never need to be computed because no further prediction is required. Deallocation releases the sequence's references to the physical cache blocks and clears its block table and cached-token count; it does not clear the token IDs.

### Retrieving the completed sequence

Although the scheduler removes the finished sequence from the running queue, the current batch still holds a reference to the same `Sequence` object. To see why, follow A through the return from `schedule()` into `LLMEngine.step()`. Assume A is the only sequence in this batch.

```python
# scheduler.py — Scheduler.schedule() (decode excerpt)

seq = self.running.popleft()  # Retrieve A, not a copy.

# ... successful decode scheduling

scheduled_seqs.append(seq)    # [A]

# Restore A to the running queue.
self.running.extendleft(reversed(scheduled_seqs))
# running = deque([A])

return scheduled_seqs, False
```

The running deque and the scheduled list both reference the same sequence A. The list is returned to the engine, where it is assigned to the local variable `seqs`.

```python
# llm_engine.py — LLMEngine.step()

seqs, is_prefill = self.scheduler.schedule()
# seqs = [A]; is_prefill = False

# ... calculate num_tokens for throughput reporting

token_ids = self.model_runner.call("run", seqs, is_prefill)
self.scheduler.postprocess(seqs, token_ids, is_prefill)

# After postprocess(), A has FINISHED status.
# running = deque([]), but seqs = [A].

outputs = [
    (seq.seq_id, seq.completion_token_ids)
    for seq in seqs
    if seq.is_finished
]

return outputs, num_tokens
```

The names `scheduled_seqs` and `seqs` refer to the same list, not two separate copies. When `schedule()` returns, its local variable `scheduled_seqs` goes out of scope, but the list survives through the reference held by `seqs` in `LLMEngine.step()`.

During postprocessing, removing A from the running deque removes one reference to A. It does not destroy the sequence object, because the batch list still contains a reference to it. The engine can consequently read A's completion token IDs through `seqs`, even after releasing A's KV-cache blocks.

The completion property returns a slice of A's token history (the three IDs at positions 5, 6 and 7). The output contains the sequence ID and this list of completion token IDs, not the sequence object itself.

When `step()` returns, its local variable `seqs` also goes out of scope. If no other references to A remain, A can be garbage-collected while its returned completion IDs remain available to the caller.
