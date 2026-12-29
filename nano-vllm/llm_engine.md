# llm_engine.py: the life of a request

:::{admonition} Not written yet
:class: overview

This chapter will follow one request through its whole life, from `llm.generate()` to the returned text, and explain each `LLMEngine` method at the point where it runs.
:::

Source file: [engine/llm_engine.py](https://github.com/GeeeekExplorer/nano-vllm/blob/main/nanovllm/engine/llm_engine.py).

Until then, most of the steps are explained in other chapters:

| Step | Method | Where to read about it now |
|---|---|---|
| Start the GPU processes, runner and scheduler | `__init__()` | [Multi-GPU coordination](model_runner.md#multi-gpu-coordination) |

| Turn each prompt into a sequence | `generate()`, `add_request()` | [Construct a sequence for each prompt](#construct-a-sequence-for-each-prompt) |
| Loop until every request is finished | `generate()`, `is_finished()` | [Schedule generation steps](#schedule-generation-steps-and-collect-completed-sequences) |
| Choose the next batch | `step()` | [Batch selection and scheduling priority](scheduler.md#batch-selection-and-scheduling-priority) |
| Run the batch on every GPU | `step()` | [Dispatch the scheduled batch](#dispatch-the-scheduled-batch-across-gpu-processes) |

| Append the new tokens and check for completion | `step()` | [Detecting completion](scheduler.md#detecting-completion) |
| Collect the finished output | `step()` | [Retrieving the completed sequence](scheduler.md#retrieving-the-completed-sequence) |
| Decode the token IDs into text | `generate()` | To be written |
| Shut down the workers | `exit()` | To be written |

## Sections moved from embed_head.py

These sections continue the example of prompts A and B from {doc}`embed_head.py <embed_head>`. They will become part of this chapter when it is written.

### Construct a sequence for each prompt

**How does calling `llm.generate()` eventually invoke `VocabParallelEmbedding.forward()`?** Continue with the four-GPU model constructed earlier and the two prompts containing a total of five tokens.

All four GPUs process the same scheduled prompts using different partitions of the model weights. Follow the `ModelRunner` instance on GPU 0, accessible through `llm.model_runner`.

```python
# Inference script, after constructing llm
prompts = [[37983, 37984], [37986, 75970, 113957]]
sampling_params = SamplingParams()
outputs = llm.generate(prompts, sampling_params)
```

**The `LLM` instance is itself the engine.** It inherits `generate()` and `step()` from `LLMEngine`. In both methods, `self` is `llm`.

Here we supply one `SamplingParams()` for both prompts. Its temperature applies to each next-token draw, and its default limit of 64 generated tokens applies to each completion independently. A caller can also pass a list with one configuration per prompt.

```python
# llm_engine.py — LLMEngine.generate
if not isinstance(sampling_params, list):
    sampling_params = [sampling_params] * len(prompts)
for prompt, sp in zip(prompts, sampling_params):
    self.add_request(prompt, sp)

# LLMEngine.add_request — prompts already contain token IDs
def add_request(self, prompt, sampling_params):
    seq = Sequence(prompt, sampling_params)
    self.scheduler.add(seq)
```

The expression `[sampling_params] * len(prompts)` creates two references to the same `SamplingParams` instance. `zip()` pairs each prompt with this shared configuration without copying it.

For each pair, `add_request()` constructs a separate `Sequence` instance using the configuration values extracted from `SamplingParams` and adds it to the scheduler. Each sequence maintains its own token history, KV-cache blocks and completion status.

### Schedule generation steps and collect completed sequences

```python
# LLMEngine.generate (continued)
outputs = {}
while not self.is_finished():
    output, num_tokens = self.step()
    # ... throughput accounting omitted
    for seq_id, token_ids in output:
        outputs[seq_id] = token_ids

# LLMEngine.step
seqs, is_prefill = self.scheduler.schedule()
# ... token count omitted
token_ids = self.model_runner.call("run", seqs, is_prefill)
self.scheduler.postprocess(seqs, token_ids, is_prefill)
outputs = [
    (seq.seq_id, seq.completion_token_ids)
    for seq in seqs if seq.is_finished
]
return outputs, num_tokens
```

Each iteration of the `while` loop in `generate()` calls `step()`. Within `step()`, `self.model_runner.call("run", seqs, is_prefill)` returns the newly sampled token IDs. The first completion token is sampled when prefill finishes, and each subsequent decode step samples another token.

The scheduler's `postprocess()` method appends each newly sampled token to its corresponding sequence's token history and checks whether that sequence has finished generating. For an incomplete prefill, the sampled token is discarded rather than appended.

`step()` returns a list of results for sequences that finished during this step, together with the token count. Each result contains the sequence ID and its complete list of generated token IDs. If neither sequence has finished, `output` in `generate()` is an empty list.

Suppose sequence A finishes before sequence B. Although `postprocess()` releases A's KV-cache blocks and removes A from the running queue, the local list `seqs` still contains a reference to A's `Sequence` instance. This allows `step()` to retrieve its sequence ID and complete list of generated tokens.

`generate()` stores A's completion in its `outputs` dictionary and continues calling `step()` until the scheduler has no remaining requests.

### Dispatch the scheduled batch across GPU processes

Follow the first step, when the scheduler selects both prompts for prefill. The engine explicitly calls `self.model_runner.call("run", seqs, is_prefill)`. Inside that method, `self` is the rank 0 runner, `llm.model_runner`.

```python
# model_runner.py — ModelRunner
def call(self, method_name, *args):
    if self.world_size > 1 and self.rank == 0:
        self.write_shm(method_name, *args)
    method = getattr(self, method_name, None)
    return method(*args)
```

The first explicit argument, `"run"`, becomes `method_name`, while `*args` collects the remaining arguments into the tuple `(seqs, is_prefill)`.

The scheduler runs in the main process. **How do the other three GPU processes know which sequences to run?** The rank 0 runner calls `self.write_shm(method_name, *args)` to write the method name and arguments to shared memory.

Each worker process retrieves this information through its `loop()` method and invokes `call()` on its own `ModelRunner` instance. Since the worker's rank is not 0, it skips the `write_shm()` operation.

On every GPU, `getattr(self, method_name, None)` retrieves the bound `run()` method belonging to that GPU's `ModelRunner` instance. The expression `method(*args)` unpacks the tuple, producing the equivalent call `self.run(seqs, is_prefill)`.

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
