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
| Turn each prompt into a sequence | `generate()`, `add_request()` | [Construct a sequence for each prompt](embed_head.md#construct-a-sequence-for-each-prompt) |
| Loop until every request is finished | `generate()`, `is_finished()` | [Schedule generation steps](embed_head.md#schedule-generation-steps-and-collect-completed-sequences) |
| Choose the next batch | `step()` | [Batch selection and scheduling priority](scheduler.md#batch-selection-and-scheduling-priority) |
| Run the batch on every GPU | `step()` | [Dispatch the scheduled batch](embed_head.md#dispatch-the-scheduled-batch-across-gpu-processes) |
| Append the new tokens and check for completion | `step()` | [Detecting completion](scheduler.md#detecting-completion) |
| Collect the finished output | `step()` | [Retrieving the completed sequence](scheduler.md#retrieving-the-completed-sequence) |
| Decode the token IDs into text | `generate()` | To be written |
| Shut down the workers | `exit()` | To be written |
