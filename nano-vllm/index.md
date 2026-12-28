# nano-vLLM

How a small inference engine serves a language model, file by file. The examples use Qwen3-0.6B, usually split across four GPUs.

| Part | Question it answers |
|---|---|
| {doc}`Transformer layers <layernorm>` | What does the model compute for each token? |
| {doc}`Weights across GPUs <linear>` | How are the weights split, and how do pretrained values reach them? |
| {doc}`Vocabulary and sampling <embed_head>` | How do token IDs enter the model, and how is the next one chosen? |
| {doc}`Attention and the KV cache <attention>` | How are keys and values stored, found again and shared? |
| {doc}`Running the engine <scheduler>` | Which requests run next, and how do the GPUs run them together? |

```{toctree}
:hidden:
:caption: Part I, Transformer layers

layernorm.py: RMSNorm <layernorm>
activation.py: gated MLP <activation>
rotary_embedding.py: RoPE <rotary_embedding>
qwen3.py: forward pass <qwen3>
```

```{toctree}
:hidden:
:caption: Part II, Weights across GPUs

linear.py: tensor parallelism <linear>
loader.py: loading weights <loader>
```

```{toctree}
:hidden:
:caption: Part III, Vocabulary and sampling

embed_head.py: embedding, LM head <embed_head>
sampler.py: sampling <sampler>
```

```{toctree}
:hidden:
:caption: Part IV, Attention and the KV cache

attention.py: KV cache <attention>
sequence.py: requests <sequence>
block_manager.py: cache blocks <block_manager>
```

```{toctree}
:hidden:
:caption: Part V, Running the engine

scheduler.py: scheduling <scheduler>
model_runner.py: GPU execution <model_runner>
llm_engine.py: life of a request <llm_engine>
```

These notes quote the source of [nano-vLLM](https://github.com/GeeeekExplorer/nano-vllm), copyright (c) 2025 Xingkai Yu, used under its [MIT licence](https://github.com/VerySmallBrain/llm-systems/blob/main/LICENSE-nano-vllm).
