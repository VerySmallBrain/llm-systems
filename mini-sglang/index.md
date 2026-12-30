# Mini-SGLang

How a small version of SGLang serves a language model, explained through what it does differently from {doc}`nano-vLLM <../nano-vllm/index>`.

:::{note}
This is the plan. None of the seven chapters is written yet.
:::

## The codebase

[Mini-SGLang](https://github.com/sgl-project/mini-sglang) is a compact version of [SGLang](https://github.com/sgl-project/sglang), made by the same project for people who want to read and understand it.

| Detail | Mini-SGLang |
|---|---|
| Version | Commit [`9a91cfa`](https://github.com/sgl-project/mini-sglang/tree/9a91cfafe754aa85daee49998176275667eb58f2), 17 May 2026 |
| Language | Python, 8,090 lines, plus a few small C++ and CUDA files |
| Models | Llama, Mistral, Qwen2, Qwen3 and Qwen3 MoE |
| Licence | MIT |

## What is different

| | nano-vLLM | Mini-SGLang |
|---|---|---|
| Finding a shared prefix | Looks up {doc}`a hash of each full block <../nano-vllm/block_manager>` | Walks a radix tree, which by default can match to the exact token |
| Running out of cache | {doc}`Preempts <../nano-vllm/trace_preemption>` a running request | Starts a request only when its prompt and its longest allowed completion both fit, so nothing is preempted |
| Moving between steps | {doc}`Finishes one step <../nano-vllm/llm_engine>` before preparing the next | Starts the next step on the GPU, then deals with the last step's tokens while it runs |
| Receiving requests | `generate()` takes a list of prompts | A server takes requests at any time and streams each completion back |

## The seven chapters

| | Chapter | Question it answers | Code |
|---|---|---|---|
| 1 | The radix tree | How is a new prompt matched against everything in the cache, and what is evicted first? | [`radix_cache.py`](https://github.com/sgl-project/mini-sglang/blob/9a91cfafe754aa85daee49998176275667eb58f2/python/minisgl/kvcache/radix_cache.py) |
| 2 | The cache manager | Which pages belong to a running request, and when are they shared or freed? | [`scheduler/cache.py`](https://github.com/sgl-project/mini-sglang/blob/9a91cfafe754aa85daee49998176275667eb58f2/python/minisgl/scheduler/cache.py) |
| 3 | Admitting requests | When is there enough room to start a request? | [`prefill.py`](https://github.com/sgl-project/mini-sglang/blob/9a91cfafe754aa85daee49998176275667eb58f2/python/minisgl/scheduler/prefill.py), [`decode.py`](https://github.com/sgl-project/mini-sglang/blob/9a91cfafe754aa85daee49998176275667eb58f2/python/minisgl/scheduler/decode.py) |
| 4 | The overlapped loop | How can a step start before the last step's tokens have been read? | [`scheduler.py`](https://github.com/sgl-project/mini-sglang/blob/9a91cfafe754aa85daee49998176275667eb58f2/python/minisgl/scheduler/scheduler.py) |
| 5 | The engine | How is a batch run, and when can recorded GPU work be replayed? | [`engine.py`](https://github.com/sgl-project/mini-sglang/blob/9a91cfafe754aa85daee49998176275667eb58f2/python/minisgl/engine/engine.py), [`graph.py`](https://github.com/sgl-project/mini-sglang/blob/9a91cfafe754aa85daee49998176275667eb58f2/python/minisgl/engine/graph.py) |
| 6 | From an HTTP request to the scheduler | How does a prompt get in, and how does its completion stream back out? | [`api_server.py`](https://github.com/sgl-project/mini-sglang/blob/9a91cfafe754aa85daee49998176275667eb58f2/python/minisgl/server/api_server.py), [`tokenizer/`](https://github.com/sgl-project/mini-sglang/tree/9a91cfafe754aa85daee49998176275667eb58f2/python/minisgl/tokenizer) |
| 7 | Trace | What happens in every function when two requests share a prefix? | All of the above |

**What is left out:** the parts nano-vLLM already explains, which are {doc}`the Qwen3 model <../nano-vllm/qwen3>`, {doc}`RoPE <../nano-vllm/rotary_embedding>` and {doc}`splitting layers across GPUs <../nano-vllm/linear>`. The mixture-of-experts models, attention libraries and benchmarks are left out too.

```{toctree}
:hidden:

Course plan <self>
```
