# nano-vLLM

How a small inference engine serves a language model, file by file. The examples use Qwen3-0.6B, usually split across four GPUs.

| Part | Question it answers |
|---|---|
| {doc}`Prompt methodology <methodology>` | How were the chapters written, and how are changes to them checked? |
| {doc}`Layers <layernorm>` | What does each basic calculation do, and how is it split across GPUs? |
| {doc}`Model <qwen3>` | How do the layers combine into Qwen3, and how do pretrained weights reach them? |
| {doc}`Engine <sequence>` | How are requests tracked, given cache space, scheduled and run? |
| {doc}`Traces <trace_ordinary>` | What happens to the values of one request in every function? |

```{toctree}
:hidden:
:caption: Prompt methodology

Original draft, with all source files <draft>
One-shot prompt <methodology>
Redlining <redline>
```

```{toctree}
:hidden:
:caption: Part I, Layers

layernorm.py: RMSNorm <layernorm>
activation.py: gated MLP <activation>
rotary_embedding.py: RoPE <rotary_embedding>
linear.py: tensor parallelism <linear>
embed_head.py: embedding, LM head <embed_head>
sampler.py: sampling <sampler>
attention.py: attention, KV cache <attention>
```

```{toctree}
:hidden:
:caption: Part II, Model

qwen3.py: forward pass <qwen3>
loader.py: loading weights <loader>
```

```{toctree}
:hidden:
:caption: Part III, Engine

sequence.py: requests <sequence>
block_manager.py: cache blocks <block_manager>
scheduler.py: scheduling <scheduler>
model_runner.py: GPU execution <model_runner>
llm_engine.py: generation loop <llm_engine>
```

```{toctree}
:hidden:
:caption: Part IV, Traces

Trace 1: ordinary inference <trace_ordinary>
Trace 2: prefix caching <trace_prefix>
Trace 3: chunked prefill <trace_chunked>
Trace 4: preemption <trace_preemption>
```

These notes quote the source of [nano-vLLM](https://github.com/GeeeekExplorer/nano-vllm), copyright (c) 2025 Xingkai Yu, used under its [MIT licence](https://github.com/VerySmallBrain/llm-systems/blob/main/LICENSE-nano-vllm).
