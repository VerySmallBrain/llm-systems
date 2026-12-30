# llm_engine.py: the generation loop

:::{admonition} Overview
:class: overview

- The engine connects the tokenizer, the scheduler and the model runners. It chooses no batch and computes no attention itself.
- One call to `step()` schedules a batch, runs it on every GPU and records the sampled tokens. `generate()` repeats that until no request is left.
- Startup and shutdown have a fixed order, because four separate processes must begin and end together.
:::

Source file: [engine/llm_engine.py](https://github.com/GeeeekExplorer/nano-vllm/blob/main/nanovllm/engine/llm_engine.py).

Each of the preceding engine chapters explains the decisions of one file. {doc}`scheduler.py <scheduler>` chooses the batch, {doc}`block_manager.py <block_manager>` assigns its cache blocks and {doc}`model_runner.py <model_runner>` runs it on the GPUs. This chapter explains the code that joins them. The four traces, starting with {doc}`Trace 1 <trace_ordinary>`, then follow requests through every file, with their real values.

## Source code and implementation

```python
import atexit
from dataclasses import fields
from time import perf_counter
from tqdm.auto import tqdm
from transformers import AutoTokenizer
import torch.multiprocessing as mp

from nanovllm.config import Config
from nanovllm.sampling_params import SamplingParams
from nanovllm.engine.sequence import Sequence
from nanovllm.engine.scheduler import Scheduler
from nanovllm.engine.model_runner import ModelRunner


class LLMEngine:

    def __init__(self, model, **kwargs):
        config_fields = {field.name for field in fields(Config)}
        config_kwargs = {k: v for k, v in kwargs.items() if k in config_fields}
        config = Config(model, **config_kwargs)
        Sequence.block_size = config.kvcache_block_size
        self.ps = []
        self.events = []
        ctx = mp.get_context("spawn")
        for i in range(1, config.tensor_parallel_size):
            event = ctx.Event()
            process = ctx.Process(target=ModelRunner, args=(config, i, event))
            process.start()
            self.ps.append(process)
            self.events.append(event)
        self.model_runner = ModelRunner(config, 0, self.events)
        self.tokenizer = AutoTokenizer.from_pretrained(config.model, use_fast=True)
        config.eos = self.tokenizer.eos_token_id
        self.scheduler = Scheduler(config)
        atexit.register(self.exit)

    def exit(self):
        self.model_runner.call("exit")
        del self.model_runner
        for p in self.ps:
            p.join()

    def add_request(self, prompt: str | list[int], sampling_params: SamplingParams):
        if isinstance(prompt, str):
            prompt = self.tokenizer.encode(prompt)
        seq = Sequence(prompt, sampling_params)
        self.scheduler.add(seq)

    def step(self):
        seqs, is_prefill = self.scheduler.schedule()
        num_tokens = sum(seq.num_scheduled_tokens for seq in seqs) if is_prefill else -len(seqs)
        token_ids = self.model_runner.call("run", seqs, is_prefill)
        self.scheduler.postprocess(seqs, token_ids, is_prefill)
        outputs = [(seq.seq_id, seq.completion_token_ids) for seq in seqs if seq.is_finished]
        return outputs, num_tokens

    def is_finished(self):
        return self.scheduler.is_finished()

    def generate(
        self,
        prompts: list[str] | list[list[int]],
        sampling_params: SamplingParams | list[SamplingParams],
        use_tqdm: bool = True,
    ) -> list[str]:
        pbar = tqdm(total=len(prompts), desc="Generating", dynamic_ncols=True, disable=not use_tqdm)
        if not isinstance(sampling_params, list):
            sampling_params = [sampling_params] * len(prompts)
        for prompt, sp in zip(prompts, sampling_params):
            self.add_request(prompt, sp)
        outputs = {}
        prefill_throughput = decode_throughput = 0.
        while not self.is_finished():
            t = perf_counter()
            output, num_tokens = self.step()
            if num_tokens > 0:
                prefill_throughput = num_tokens / (perf_counter() - t)
            else:
                decode_throughput = -num_tokens / (perf_counter() - t)
            pbar.set_postfix({
                "Prefill": f"{int(prefill_throughput)}tok/s",
                "Decode": f"{int(decode_throughput)}tok/s",
            })
            for seq_id, token_ids in output:
                outputs[seq_id] = token_ids
                pbar.update(1)
        pbar.close()
        outputs = [outputs[seq_id] for seq_id in sorted(outputs.keys())]
        outputs = [{"text": self.tokenizer.decode(token_ids), "token_ids": token_ids} for token_ids in outputs]
        return outputs
```

## Initialisation

:::{admonition} Question
:class: question

What must exist before the engine can accept a request, and why is it built in that order?
:::

[qwen3.py](qwen3.md#trace-model-construction-from-the-llm-entry-point) traces `LLM(model_path, tensor_parallel_size=4)` down to a loaded model. Here we stay inside `LLMEngine.__init__()` and follow the order in which it builds everything around that model.

### Filter the configuration

The constructor accepts any keyword argument, whereas `Config` accepts only the fields it declares. **How does the engine separate the two?** Suppose the caller misremembers the name of one argument.

```python
# Inference script
llm = LLM(model_path, tensor_parallel_size=4, max_seqs=64)
```

```python
# LLMEngine.__init__()

config_fields = {field.name for field in fields(Config)}
config_kwargs = {k: v for k, v in kwargs.items() if k in config_fields}
config = Config(model, **config_kwargs)
```

`fields(Config)` returns one `Field` object for each field the dataclass declares, so `field.name` gives strings such as `"max_num_seqs"` and `"tensor_parallel_size"`.

In this call, `kwargs` is `{"tensor_parallel_size": 4, "max_seqs": 64}`. The comprehension keeps only the keys found in `config_fields`, leaving `{"tensor_parallel_size": 4}`. `Config(model, **config_kwargs)` unpacks that dictionary, giving the equivalent call `Config(model, tensor_parallel_size=4)`.

**What happens to `max_seqs=64`?** The field is called `max_num_seqs`, so the engine drops the argument without a warning and the limit stays at its default of 512. Passing `kwargs` straight to `Config` would have raised a `TypeError`. The filter treats a misspelt option in the same way as one that nano-vLLM does not support.

### Check the configuration

The filter looks only at names. **What if a value is wrong?** `Config` is a dataclass, so creating it runs `__post_init__()` as soon as its fields are set.

```python
# Config.__post_init__()

assert os.path.isdir(self.model)
assert self.kvcache_block_size % 256 == 0
assert 1 <= self.tensor_parallel_size <= 8
self.hf_config = AutoConfig.from_pretrained(self.model)
self.max_model_len = min(self.max_model_len, self.hf_config.max_position_embeddings)
```

The three assertions stop the engine before any process has started.

1. `model` must be a folder on this machine. A name from Hugging Face, such as `Qwen/Qwen3-0.6B`, fails unless a folder exists at that path.
2. The block size must be a multiple of 256. A value of 512 passes, which is what makes the bug at the end of this part possible.
3. The engine uses between one and eight GPUs.

The last two lines read the model’s own configuration. The runner uses `hf_config` to construct the model. `max_model_len` is lowered if the model supports fewer positions than the caller asked for. Qwen3-0.6B supports 40,960, so the default of 4,096 stays as it is.

### Start the worker processes

```python
# LLMEngine.__init__()

Sequence.block_size = config.kvcache_block_size
```

This assignment changes the class, not an instance. Every sequence created in this process now divides its token history into logical blocks of that size, 256 by default.

The engine then starts one process for each of the other three GPUs.

```python
# llm_engine.py — LLMEngine.__init__()
# Use four GPUs.
self.ps = []      # multiprocessing.Process handles for workers 1–3.
self.events = []  # Three shared multiprocessing.Event objects.
# Use fresh Python processes, rather than sharing the parent’s Python state.
ctx = mp.get_context("spawn")
# Start workers for ranks 1, 2 and 3. Follow the iteration i = 2.
for i in range(1, config.tensor_parallel_size):
    # Initially clear; rank 0 sets this event when a command is ready.
    event = ctx.Event()
    # The worker starts at ModelRunner(config, 2, event).
    # It never enters the rest of LLMEngine.__init__().
    process = ctx.Process(target=ModelRunner, args=(config, i, event))
    # Launch the new process; it invokes ModelRunner with these arguments.
    process.start()
    # Keep rank 2's process handle so the engine can join it at shutdown.
    self.ps.append(process)
    # Keep rank 2's event so rank 0 can signal it after writing a command.
    # For i = 2, this event is stored at self.events[1].
    self.events.append(event)

# Rank 0's runner gets the entire list of three worker events.
# Rank 2's runner received only its own event above.
self.model_runner = ModelRunner(config, 0, self.events)
# Only this process continues to construct the scheduler.
```

**Worker processes and their handles.** A `multiprocessing.Process` object is a handle to a separate operating-system process, not the `ModelRunner` that executes inside that process. `ctx.Process(...)` configures the entry point and arguments; `process.start()` launches the child process using the spawn method, which starts a fresh Python interpreter. For `i = 2`, the child invokes `ModelRunner(config, 2, event)`. Rank 0 retains its process handle in `self.ps[1]`, so it can wait for that worker to terminate during shutdown using `join()`. With four GPUs, `self.ps` contains three such handles, not three model runners.

**Events and their ownership.** `ctx.Event()` creates a multiprocessing synchronisation object with a flag that is initially clear. This flag is shared between processes; it does not contain the command or its arguments. The event created for rank 2 is both passed to the worker as an argument and stored in rank 0's `self.events[1]`. These two references give the processes access to the same notification state. Rank 0 retains the three events in `self.events` and passes the entire list to its own `ModelRunner`. The runner stores its event argument as `self.event`: a list of three events on rank 0, but a single event on each worker.

This is why only rank 0 constructs the scheduler. The workers begin at `ModelRunner` and enter their command loops, whereas the main process constructs its own runner and continues through `LLMEngine.__init__()`.

### Build the rank 0 runner

There are now four separate Python processes: the main process, which is rank 0, and three workers. Each one constructs its own `ModelRunner`.

**Why start the workers before constructing the runner on rank 0?** Early in its constructor, each runner joins a process group and waits until all four ranks have arrived. If the main process constructed its own runner first, it would wait there and never reach the loop that starts the workers.

Once all four have joined, each runner completes the same stages in the same order.

| Stage | Result | Explained in |
|---|---|---|
| 1. Construct the model and load its weights | This GPU’s share of the parameters, with pretrained values | {doc}`qwen3.py <qwen3>`, {doc}`loader.py <loader>` |
| 2. Run the profiling warmup | The peak memory of a large prefill batch | [KV-cache capacity](model_runner.md#kv-cache-capacity) |
| 3. Allocate the KV cache | `config.num_kvcache_blocks` and the cache tensor | [KV-cache capacity](model_runner.md#kv-cache-capacity) |
| 4. Capture the CUDA graphs, unless `enforce_eager=True` | One recorded decode pass for each selected batch size | [CUDA graph capture](model_runner.md#cuda-graph-capture-and-replay) |

**Why are there two warmups?** The profiling warmup runs one large batch of dummy prompts to measure how much memory a pass needs. The cache is sized from what remains, so this warmup must come before stage 3. The other warmup belongs to stage 4. It is a practice decode, run just before each batch size is recorded.

**The dummy prompts are real `Sequence` objects.** With the default limits there are four of them, and on rank 0 they take IDs 0 to 3 from `Sequence.counter`. The first sequence created for a caller therefore receives ID 4.

### Load the tokenizer, then the scheduler

`config` was created with two values that could not be known yet, `num_kvcache_blocks = -1` and `eos = -1`. The scheduler needs both.

```python
# LLMEngine.__init__()

self.model_runner = ModelRunner(config, 0, self.events)
self.tokenizer = AutoTokenizer.from_pretrained(config.model, use_fast=True)
config.eos = self.tokenizer.eos_token_id
self.scheduler = Scheduler(config)
```

1. The runner measures the GPU’s memory and replaces the first `-1`, giving 100 blocks in the example from {doc}`model_runner.py <model_runner>`.
2. The tokenizer supplies the EOS ID, which replaces the second `-1`. For Qwen3-0.6B it is 151645.
3. The scheduler copies both values.

```python
# Scheduler.__init__()

self.eos = config.eos
self.block_manager = BlockManager(config.num_kvcache_blocks, config.kvcache_block_size)
```

**What would go wrong if the scheduler were built earlier?** It would copy a `-1`, and a later change to `config` would not reach it. Built before step 1, its block manager would have no blocks, because `range(-1)` is empty. Built before step 2, it would never recognise EOS, because no sampled token has the ID `-1`. Every request would then run to its length limit.

The workers received their copies of `config` when they started, before step 2, so `config.eos` stays at `-1` there. This does no harm, because only rank 0 builds a scheduler.

### The block size that workers never receive

A missing EOS ID does no harm on the workers. A missing block size does. **This is a bug in nano-vLLM at the version explained here.** It appears with more than one GPU and a `kvcache_block_size` above 256.

**Two different variables are called `block_size`.** `self.block_size` belongs to a runner. `Sequence.block_size` belongs to a class, and `sequence.py` gives it the value 256. Set `kvcache_block_size=512` on four GPUs and follow both through the constructor.

```python
# LLMEngine.__init__()

config = Config(model, **config_kwargs)
Sequence.block_size = config.kvcache_block_size
# ...
process.start()
# ...
self.model_runner = ModelRunner(config, 0, self.events)
```

1. `config` holds 512.
2. The main process changes its own `Sequence` class from 256 to 512.
3. The three workers start.
4. The main process constructs its own runner, which reads 512 from `config` into `self.block_size`.

Steps 2 and 4 are independent. Each reads `config` and stores the value in a different place, so neither changes the other. The main process ends with 512 in both.

**What does a worker have when it starts?** It does not share the main process’s memory, so it obtains its two values separately.

1. It imports `sequence.py` from the file, which says `block_size = 256`. Step 2 changed the class in the main process’s memory, not the file.
2. It receives `config` as an argument, and its runner stores 512 in `self.block_size`.

| | Rank 0 | Ranks 1 to 3 |
|---|---|---|
| `self.block_size` on the runner | 512 | 512 |
| `Sequence.block_size` on the class | 512 | 256 |

**Would it help to change the class earlier?** No. Step 2 already comes before the workers start. The order would matter with `fork`, which starts each process as a copy of the main process’s memory. nano-vLLM uses `spawn`, which starts a fresh interpreter. Sending a sequence to the worker does not help either, because `__getstate__()` serialises six instance fields and `block_size` is not one of them.

**Where does the wrong value matter?** Prefill is correct, because `prepare_prefill()` calculates its slots using the runner’s value alone. Decode uses both. Follow a sequence with 300 known tokens in physical block 7 as it decodes its newest token, at position 299. Its slot is the sum of two numbers.

1. **Where block 7 starts** uses the runner’s value. Every rank calculates $7\times512=3584$.
2. **How far into the block the token lies** uses the class value. Rank 0 fits all 300 tokens into one block of 512, so the offset is 299. A worker divides them into one full block of 256 and 44 more, so its offset is 43.

```python
# model_runner.py — ModelRunner.prepare_decode()
slot_mapping.append(
    seq.block_table[-1] * self.block_size  # The runner's value: 3584 on every rank.
    + seq.last_block_num_tokens - 1        # The class value: +299 on rank 0, +43 on a worker.
)

# sequence.py — Sequence, with num_tokens = 300
@property
def last_block_num_tokens(self):
    # Here self is a sequence, so self.block_size is the class value.
    # Rank 0:  300 - (1 - 1) * 512 = 300
    # Workers: 300 - (2 - 1) * 256 = 44
    return self.num_tokens - (self.num_blocks - 1) * self.block_size
```

Rank 0 writes to slot $3584+299=3883$. Each worker writes to slot $3584+43=3627$.

**What does the wrong slot contain?** Slot 3627 belongs to position 43. Each worker replaces the key and value of position 43 with those of position 299, and never writes slot 3883. Attention cannot detect this. `context_lens` is 300 on every rank, so each worker reads all 300 positions, including the overwritten row and whatever slot 3883 held before.

The heads on rank 0 are correct and the heads on ranks 1 to 3 are not. The output projection sums their contributions, so the error reaches the hidden state of every token decoded from then on. No assertion fails and the model continues to generate text.

**Which positions are affected?** Both sizes give the same offset for the first 256 positions of a 512-token block. Each position decoded in the second half is written 256 slots too early, so a short test does not reveal the problem. The damage can also outlive the request. When decode fills the block, rank 0 records its hash, and a later request with the same prefix reuses the damaged rows on the workers.

**The fix is one line.** Every worker runs `ModelRunner.__init__()` in its own process and receives `config` there, so each can correct its own class.

```python
# ModelRunner.__init__()

Sequence.block_size = config.kvcache_block_size
```

This line is a suggested correction and is not part of nano-vLLM. Without it, keep `kvcache_block_size` at 256 whenever `tensor_parallel_size` is greater than 1.

## `generate()`: from prompts to results

:::{admonition} Question
:class: question

How does one call to `generate()` turn prompts into finished text, one step at a time?
:::

`generate()` is the method a caller uses. It submits the prompts, repeats `step()` until every request has finished, and puts the results in order. The numbered comments mark its four parts.

```python
# LLMEngine.generate
def generate(
    self,
    prompts: list[str] | list[list[int]],
    sampling_params: SamplingParams | list[SamplingParams],
    use_tqdm: bool = True,
) -> list[str]:
    # The progress bar counts prompts.
    pbar = tqdm(total=len(prompts), desc="Generating", dynamic_ncols=True, disable=not use_tqdm)
    # 1. Submit every prompt before the loop starts.
    #    A single SamplingParams is repeated, once for each prompt.
    if not isinstance(sampling_params, list):
        sampling_params = [sampling_params] * len(prompts)
    for prompt, sp in zip(prompts, sampling_params):
        self.add_request(prompt, sp)
    # Finished results, stored under their sequence IDs.
    outputs = {}
    prefill_throughput = decode_throughput = 0.
    # 2. Repeat until no request is waiting or running.
    while not self.is_finished():
        t = perf_counter()
        # output lists only the requests that finished in this step.
        output, num_tokens = self.step()
        # 3. A positive count means prefill. A negative count means decode.
        if num_tokens > 0:
            prefill_throughput = num_tokens / (perf_counter() - t)
        else:
            decode_throughput = -num_tokens / (perf_counter() - t)
        pbar.set_postfix({
            "Prefill": f"{int(prefill_throughput)}tok/s",
            "Decode": f"{int(decode_throughput)}tok/s",
        })
        # Most steps finish no request, so this loop often has nothing to do.
        for seq_id, token_ids in output:
            outputs[seq_id] = token_ids
            pbar.update(1)
    pbar.close()
    # 4. Restore the submission order, then turn token IDs into text.
    outputs = [outputs[seq_id] for seq_id in sorted(outputs.keys())]
    outputs = [{"text": self.tokenizer.decode(token_ids), "token_ids": token_ids} for token_ids in outputs]
    return outputs
```

The sections below take the four parts in turn.

### Construct a sequence for each prompt

Continue with the four-GPU engine and the two prompts from {doc}`embed_head.py <embed_head>`. A contains two tokens and B contains three.

All four GPUs process the same scheduled prompts using different partitions of the model weights. Follow the `ModelRunner` instance on GPU 0, accessible through `llm.model_runner`.

```python
# Inference script, after constructing llm
prompts = [[37983, 37984], [37986, 75970, 113957]]
sampling_params = SamplingParams()
outputs = llm.generate(prompts, sampling_params)
```

**The `LLM` instance is itself the engine.** It inherits `generate()` and `step()` from `LLMEngine`. In both methods, `self` is `llm`.

Here we supply one `SamplingParams()` for both prompts. Its temperature applies to each next-token draw, and its default limit of 64 generated tokens applies to each completion independently. A caller can also pass a list with one configuration per prompt.

The expression `[sampling_params] * len(prompts)` creates two references to the same `SamplingParams` instance. `zip()` pairs each prompt with this shared configuration without copying it.

For each pair, `add_request()` constructs a separate `Sequence` instance using the configuration values extracted from `SamplingParams` and adds it to the scheduler. Each sequence maintains its own token history, KV-cache blocks and completion status.

```python
# LLMEngine.add_request
def add_request(self, prompt: str | list[int], sampling_params: SamplingParams):
    # Text is tokenised first. A and B are already lists of
    # token IDs, so they are used exactly as given.
    if isinstance(prompt, str):
        prompt = self.tokenizer.encode(prompt)
    # Copy the token IDs and this request's settings.
    seq = Sequence(prompt, sampling_params)
    # Append it to the waiting queue. No GPU work starts here.
    self.scheduler.add(seq)
```

**Both requests are queued before either runs.** `add_request()` returns as soon as the sequence is in the queue. When the `for` loop ends, `self.waiting` holds A and B, and no GPU has started work on them. This is why the two can share the first batch.

### The prompt that is never submitted

A caller can give each prompt its own settings by passing a list. **What if the list is too short?** This is a second bug in nano-vLLM, because the engine never checks. `zip()` takes one item from each list at a time and stops as soon as either list runs out.

```python
# Inference script
prompts = [[37983, 37984], [37986, 75970, 113957]]  # A and B
sampling_params = [SamplingParams(max_tokens=3)]    # One entry for two prompts.
outputs = llm.generate(prompts, sampling_params)

# LLMEngine.generate
for prompt, sp in zip(prompts, sampling_params):
    self.add_request(prompt, sp)
# First pair:  A with max_tokens=3. A is submitted.
# Second pair: B has no partner, so the loop ends.
```

B is never submitted. `generate()` returns one result for two prompts and raises no error. The result for A is correct, so nothing in the output shows that B is missing. The progress bar stops at 1 of 2.

A single `SamplingParams()` avoids this, because the engine first repeats it once for each prompt. Comparing the two lengths before the loop would catch the mistake.

```python
# LLMEngine.generate
assert len(prompts) == len(sampling_params)
```

This line is a suggested correction and is not part of nano-vLLM.

### Repeat until both queues are empty

```python
# LLMEngine.is_finished
def is_finished(self):
    return self.scheduler.is_finished()

# scheduler.py — Scheduler.is_finished()
def is_finished(self):
    return not self.waiting and not self.running
```

The engine keeps no list of unfinished requests. It asks the scheduler, which owns both queues. An empty waiting queue is not enough to stop, because A and B can still be running and need more decode steps.

### Update the throughput and the progress bar

`step()` returns one number for both kinds of step. Prefilling A and B together gives +5, and decoding them together gives -2. The sign tells `generate()` which of the two throughput figures to update.

If the prefill step takes 0.02 seconds, the prefill figure becomes $5/0.02=250$ tokens per second. Each figure describes the latest step of its kind, not an average over the whole call.

**The progress bar counts requests, not tokens.** `pbar.update(1)` runs once for each finished request, so the bar can stand still for many steps while tokens are being generated.

### Return results in submission order

Give A a limit of three tokens and B a limit of two. **B finishes first. Why does `generate()` still return A first?**

```python
# Inference script
sampling_params = [SamplingParams(max_tokens=3), SamplingParams(max_tokens=2)]
outputs = llm.generate(prompts, sampling_params)
```

Suppose A and B are the first real requests on this engine. They then have the IDs 4 and 5.

| Step | Batch | Count | Finished results returned by `step()` |
|---|---|---|---|
| Prefill | A, B | +5 | none |
| Decode | A, B | -2 | $(5,[B_3,B_4])$ |
| Decode | A | -1 | $(4,[A_2,A_3,A_4])$ |

```python
# LLMEngine.generate, after the loop
# outputs = {5: [B3, B4], 4: [A2, A3, A4]}, in finishing order.
outputs = [outputs[seq_id] for seq_id in sorted(outputs.keys())]
# [[A2, A3, A4], [B3, B4]], in submission order.
```

`generate()` submitted A before B, and `Sequence.counter` only increases, so A has the smaller ID. Sorting the IDs restores the order of the prompts.

**The IDs are not list indices.** The warmup used 0 to 3, and the counter never restarts. A second call to `generate()` on this engine would begin at ID 6. Only their order matters.

Although the method is annotated as returning `list[str]`, each element is a dictionary with the decoded `"text"` and the original `"token_ids"`.

## `step()`: one turn of the loop

:::{admonition} Question
:class: question

How does one step turn waiting and running requests into new tokens and finished results?
:::

`generate()` treats `step()` as a single action. Inside, it makes three calls and does two small jobs of its own. The numbered comments mark the five lines.

```python
# LLMEngine.step
def step(self):
    # 1. Choose the batch. seqs holds the scheduler's own
    #    Sequence objects, not copies of them.
    seqs, is_prefill = self.scheduler.schedule()
    # 2. Count now, because line 4 resets the counts.
    num_tokens = sum(seq.num_scheduled_tokens for seq in seqs) if is_prefill else -len(seqs)
    # 3. Run the batch on every GPU. Returns one sampled ID
    #    for each sequence, in the same order as seqs.
    token_ids = self.model_runner.call("run", seqs, is_prefill)
    # 4. Give each ID to its sequence. This may finish the
    #    sequence and release its cache blocks.
    self.scheduler.postprocess(seqs, token_ids, is_prefill)
    # 5. Collect only the sequences that have just finished.
    outputs = [(seq.seq_id, seq.completion_token_ids) for seq in seqs if seq.is_finished]
    return outputs, num_tokens
```

{doc}`scheduler.py <scheduler>` explains how line 1 chooses the batch. The next paragraphs cover lines 3, 4 and 5.

Each iteration of the `while` loop in `generate()` calls `step()`. Within `step()`, `self.model_runner.call("run", seqs, is_prefill)` returns the newly sampled token IDs. The first completion token is sampled when prefill finishes, and each subsequent decode step samples another token.

The scheduler's `postprocess()` method appends each newly sampled token to its corresponding sequence's token history and checks whether that sequence has finished generating. For an incomplete prefill, the sampled token is discarded rather than appended.

`postprocess()` also updates each sequence’s counts and, when a sequence finishes, releases its blocks. [Detecting completion](scheduler.md#detecting-completion) goes through its code.

`step()` returns a list of results for sequences that finished during this step, together with the token count. Each result contains the sequence ID and its complete list of generated token IDs. If neither sequence has finished, `output` in `generate()` is an empty list.

### Count the batch before it runs

A prefill step counts scheduled positions. A and B contribute two and three, giving +5. A decode step counts sequences, because each contributes one position, giving -2.

**Why is line 2 not at the end, beside the other result?** `postprocess()` resets `num_scheduled_tokens` to 0. A sum taken after line 4 would be 0 for every prefill step, and `generate()` would record it as a decode.

### Dispatch the scheduled batch across GPU processes

Follow the first step, when the scheduler selects both prompts for prefill. The engine explicitly calls `self.model_runner.call("run", seqs, is_prefill)`. Inside that method, `self` is the rank 0 runner, `llm.model_runner`.

The scheduler runs in the main process. **How do the other three GPU processes know which sequences to run?** The rank 0 runner calls `self.write_shm(method_name, *args)` to write the method name and arguments to shared memory.

[Multi-GPU coordination](model_runner.md#multi-gpu-coordination) follows the command through shared memory to each worker’s own `run()`.

**What does a worker receive for each sequence?** Its counts, its block table and its token data. During prefill that is every token ID, two for A and three for B. During decode it is only the last one. {doc}`sequence.py <sequence>` explains why that is enough.

### Sample the next token for each sequence and prepare for decode

Only the `ModelRunner` on GPU 0 calls `self.sampler(logits, temperatures)`. This invokes `Sampler.forward()`, which samples one next-token ID from each row of the logit matrix.

```python
# ModelRunner.run — after run_model returns
token_ids = self.sampler(logits, temperatures).tolist() if self.rank == 0 else None
reset_context()
return token_ids
```

Each GPU process calls `reset_context()` to clear its current batch metadata. On GPU 0, `ModelRunner.run()` returns the two sampled token IDs through `ModelRunner.call()` to `LLMEngine.step()`.

Since both prompts have completed prefill, `Scheduler.postprocess()` appends each sampled token ID to its corresponding `Sequence` instance. These are the first tokens of their respective completions.

Assuming neither sequence has finished generating, `ModelRunner.run()` calls `prepare_decode()` on the next step.

```python
# ModelRunner.prepare_decode
input_ids = []
positions = []
for seq in seqs:
    input_ids.append(seq.last_token)
    positions.append(len(seq) - 1)
    # ... other batch metadata
```

Prompt A originally contained two tokens, while prompt B contained three. Their first sampled completion tokens therefore occupy positions 2 and 3, respectively, within their own sequences.

`prepare_decode()` retrieves these two newly generated token IDs through `seq.last_token` and calculates their sequence-relative positions through `len(seq) - 1`.

Since the keys and values of the preceding prompt tokens are already stored in the KV cache, only these two newly generated tokens need to enter the next model forward pass.

The embedding layer consequently produces a $(2,1024)$ input embedding matrix, and the decoder returns a contextualised hidden-state matrix of the same shape. As established in Section 2.1 of {doc}`embed_head.py <embed_head>`, `ParallelLMHead.forward()` can now project both hidden vectors directly into vocabulary space without performing hidden-state selection.

### Retrieving the completed sequence

Use the same limits as before, three tokens for A and two for B. B finishes first, so A runs its last step alone.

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

The completion property returns a slice of A's token history (the three IDs at positions 2, 3 and 4). The output contains the sequence ID and this list of completion token IDs, not the sequence object itself.

When `step()` returns, its local variable `seqs` also goes out of scope. If no other references to A remain, A can be garbage-collected while its returned completion IDs remain available to the caller.

`generate()` stores A's completion in its `outputs` dictionary and continues calling `step()` until the scheduler has no remaining requests.

### When no request can run

Line 1 can fail. `schedule()` ends with `assert scheduled_seqs`, so it must never return an empty batch. **How could the batch be empty while requests remain?** There are two ways.

- A single running request needs a new block and none is free. The scheduler [preempts it](scheduler.md#sequence-preemption), which leaves nothing to run.
- A prompt needs more blocks than the whole cache contains, so it can never be admitted. The engine does not check for this when the request is submitted.

In both cases the `AssertionError` passes through `step()` and out of `generate()`. The caller loses every result from that call, including those of requests that had already finished, because they were held in the local `outputs` dictionary.

{doc}`Trace 1 <trace_ordinary>` follows one request through both methods, with its values at every line. The other three do the same for {doc}`a cached prefix <trace_prefix>`, {doc}`a prompt split into chunks <trace_chunked>` and {doc}`a preempted request <trace_preemption>`.

## Calling the engine, and its limits

:::{admonition} Question
:class: question

`generate()` takes every prompt at the start. How can a later prompt still use what an earlier one computed, and what does nano-vLLM leave to the caller?
:::

### One script, one list of prompts

The repository’s `example.py` shows the usual way to call nano-vLLM.

```python
# example.py (shortened)
llm = LLM(path, ...)
prompts = [
    "introduce yourself",
    "list all prime numbers within 100",
]
outputs = llm.generate(prompts, sampling_params)
# The script ends. The KV cache is lost.
```

The prompts are fixed before the first step. `generate()` never looks for new ones, and it returns only when the last request has finished. nano-vLLM is a library that a script calls, not a server that waits for users.

### Reuse the cache from an earlier prompt

Take the two prompts of {doc}`Trace 2 <trace_prefix>`. P has 256 tokens. B has the same 256, followed by three more. **Does B reuse P’s block?** That depends on how they are submitted.

```python
# Inference script
# One call: P and B share a prefill step.
llm.generate([P, B], sampling_params)

# Two calls: P finishes before B starts.
llm.generate([P], sampling_params)
llm.generate([B], sampling_params)
```

| Submitted in | P computes | B computes | B reuses |
|---|---|---|---|
| One call | 256 | 259 | 0 |
| Two calls | 256 | 3 | 256 |

`schedule()` looks for cached blocks when it admits a prompt. `postprocess()` records P’s block for reuse only after the step has run. In one call, B is admitted before that happens.

**B is not a continuation of P.** It is a new `Sequence`, and its prompt must contain all 259 tokens. The engine finds P’s block by the hash of its tokens, as {doc}`block_manager.py <block_manager>` explains. It doesn’t know which request they came from.

**Can one call reuse a prefix?** Yes, when the prompts don’t all fit into one prefill step. Submit 100 prompts that share their first 256 tokens and have 44 of their own.

| Step | Prompts | Computed for each | Reused for each |
|---|---|---|---|
| Prefill | 54 | 300 | 0 |
| Prefill | 46 | 44 | 256 |

The first step stops at 54 prompts, because a 55th would exceed `max_num_batched_tokens`. The other 46 are admitted after the shared block has been recorded. This is the common case in practice, for example many questions behind one long system prompt.

Both forms need the same running process. Starting the script again begins with an empty cache.

### Submit a request while others are running

The fixed prompt list belongs to `generate()`, not to the engine. `add_request()` only appends to the waiting queue, so a caller can write the loop and use it between two steps.

```python
# The caller's own loop, not in nano-vLLM
params = SamplingParams(max_tokens=4)
llm.add_request(P, params)
while not llm.is_finished():
    finished, _ = llm.step()
    # The caller has to write this check.
    if new_prompt_arrived():
        llm.add_request(new_prompt, params)
```

Suppose P may generate four tokens, and B arrives after the first step with a limit of two.

| Step | Batch | What happens |
|---|---|---|
| Prefill | P | computes 256 positions |
| Prefill | B | computes 3 and reuses 256, while P waits |
| Decode | P, B | B finishes |
| Decode | P | continues alone |
| Decode | P | P finishes |

P and B hold the same block at the same time, so its reference count is 2. The scheduler builds a new batch for every step, which is why B can join halfway through. This is called **continuous batching**. The cost is the second row: prefill comes first, so a running request pauses while a new one is prefilled.

**Which result belongs to which prompt?** `step()` returns sequence IDs, but `add_request()` doesn’t tell the caller which ID it assigned. One more line would.

```python
# LLMEngine.add_request
self.scheduler.add(seq)
return seq.seq_id
```

This line is a suggested addition and is not part of nano-vLLM.

### How many requests fit

| Limit | Default | Requests beyond it |
|---|---|---|
| Waiting queue | none | never happens |
| Sequences in one step, `max_num_seqs` | 512 | wait for a later step |
| New positions in one prefill step, `max_num_batched_tokens` | 16,384 | wait, or are [split into chunks](scheduler.md#chunked-prefill) |
| Cache blocks | set by free GPU memory | wait, or are [preempted](scheduler.md#sequence-preemption) |

**Memory usually runs out first.** Take the engine with 100 blocks from {doc}`model_runner.py <model_runner>` and submit 40 prompts of 1,000 tokens. Each needs four blocks, so 25 prompts fill the cache and 15 stay in the queue. The limit of 512 is never reached.

### Limits that stop the call

The limits above make a request wait. **Three others raise an error instead.** nano-vLLM does not check for them when a request is submitted, and the caller loses every result from that call.

1. **[No recorded graph is large enough](model_runner.md#when-a-batch-does-not-fit-the-recordings).** For example, 97 requests decode together with `max_num_seqs=100`. Set it to a multiple of 16, or to 8 or less.
2. **[The block table is too wide](model_runner.md#when-a-batch-does-not-fit-the-recordings).** One request grows past `max_model_len`, which is 4,096 tokens by default. Keep each prompt plus its `max_tokens` within it.
3. **[The command is too large for the shared memory](model_runner.md#multi-gpu-coordination).** For example, 300 prompts share 2,048 cached tokens on more than one GPU. Share shorter prefixes, or lower `max_num_seqs`.

**Why does `enforce_eager=True` avoid only the first two?** Follow one step through the engine.

1. Rank 0 writes the command to shared memory. The third error happens here, during prefill, because the command carries every token ID of every prompt. The model has not started, so eager mode makes no difference.
2. Each runner builds its tensors and calls `run_model()`.
3. With `enforce_eager=True`, `run_model()` runs the model on those tensors and returns.
4. Without it, a decode step continues. `run_model()` looks for a recorded graph, where the first error happens. It then copies the block table into a buffer of fixed width, where the second one happens.

Eager mode returns at step 3, so it never reaches the two lines that fail in step 4. Decoding is slower, because nothing is replayed.

### What the caller has to add

To serve several users, a program around nano-vLLM would need:

- a server that receives prompts and passes them to `add_request()` between steps,
- a record of which user is waiting for which sequence ID,
- streaming, because `step()` returns a request’s tokens only when it has finished, and
- a way to cancel a request when its user leaves.

The full vLLM provides these. The scheduler and the block manager explained in this course would not have to change for the first two.

## Shutdown

:::{admonition} Question
:class: question

How do four separate processes stop cleanly?
:::

### Register the exit

```python
# LLMEngine.__init__()

atexit.register(self.exit)
```

The last line of the constructor asks Python to call `self.exit()` when the main process ends, including after an uncaught exception such as the failed assertion above. Without it, the main process would wait at exit for three workers that never leave `loop()`.

`self.exit` is a bound method, so the registration keeps a reference to the engine. `del llm` removes the caller’s name for the engine, but the engine and its GPU memory remain until the process ends or `llm.exit()` is called.

### Send `exit` to every rank

```python
# LLMEngine.exit
self.model_runner.call("exit")  # Ranks 1 to 3 receive ["exit"]. Rank 0 then runs exit() too.
del self.model_runner           # Drop the engine’s reference to its own runner.
for p in self.ps:               # The handles for ranks 1, 2 and 3.
    p.join()
```

The command travels by the same route as `"run"`, with no arguments. Rank 0 writes the message before it calls its own `exit()`, so all four ranks can meet at the barrier inside that method.

```python
# ModelRunner.loop
self.call(method_name, *args)  # exit() on this worker’s runner.
if method_name == "exit":
    break
```

After `break`, `loop()` returns to the `ModelRunner` constructor that called it during initialisation. Only now does that constructor return, and the worker process ends.

**`join()` does not stop a worker.** It only waits for the process to end. Without the `"exit"` command, it would wait forever.

`exit()` is meant to run once. If you call `llm.exit()` yourself, the registered call later finds no `self.model_runner` and reports an `AttributeError`, although the workers have already stopped.

### Release resources in order

```python
# ModelRunner.exit
def exit(self):
    if self.world_size > 1:
        self.shm.close()         # Every rank closes its own view.
        dist.barrier()           # Wait until all four have done so.
        if self.rank == 0:
            self.shm.unlink()    # Remove the segment itself.
    if not self.enforce_eager:
        del self.graphs, self.graph_pool
    torch.cuda.synchronize()     # Wait for this GPU’s remaining work.
    dist.destroy_process_group()
```

**`close()` and `unlink()` act on different things.** `close()` releases one process’s access to the shared memory, and the segment still exists for the others. `unlink()` removes the segment itself, so only the rank that created it makes that call, after the barrier.

The CUDA graphs are deleted only if they were captured.

**`barrier()` and `synchronize()` wait for different things.** `dist.barrier()` waits for the other processes. `torch.cuda.synchronize()` waits for work already queued on this process’s own GPU. The process group is destroyed last, because the barrier needed it.

### Stopping the engine and finishing a request

When a request finishes, `Scheduler.postprocess()` returns its block IDs to the free queue. The cached keys and values stay in memory, where a later request can still match them, and the workers wait for the next command. When the engine stops, `LLMEngine.exit()` releases the runners themselves, and the cache goes with them.

**Returning from `generate()` stops nothing.** The weights and the cache stay on the GPUs, so a second call can reuse a prefix that the first one computed.
