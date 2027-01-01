# loader.py: choosing the model

:::{admonition} Overview
:class: overview

- A training script imports `FastLanguageModel` from this file. Its `from_pretrained()` reads only the checkpoint's configuration, then hands every argument to `FastLlamaModel` or `FastMistralModel`.
- `FastLanguageModel` inherits everything else from `FastLlamaModel`, so the script's later calls run `llama.py`'s code.
:::

Source file: [models/loader.py](https://github.com/unslothai/unsloth/blob/808211931/unsloth/models/loader.py), printed in full on {ref}`the source page <unsloth-models-loader-py>`.

## The running example

Every chapter in this course follows one training example, P. It has five token IDs, $T_0$ to $T_4$. The first two are the prompt and the last three are the completion the model should learn to give.

The model is Llama-2-7B, the default in {doc}`llama.py <llama>`, with its weights stored in 4 bits.

| Parameter | Symbol | Value |
| --- | --- | --- |
| Hidden dimension | $H$ | $4096$ |
| MLP intermediate dimension | $I$ | $11008$ |
| Query heads, and key and value heads | $h_q$, $h_{kv}$ | $32$ each |
| Head dimension | $d$ | $128$ |
| Decoder layers | $L$ | $32$ |
| Vocabulary dimension | $V$ | $32000$ |
| LoRA rank | $r$ | $16$ |
| LoRA scale, `lora_alpha / r` | $s$ | $1$ |
| Rows in P's batch | $N$ | $5$ |

**Which way round are the weights?** The nano-vLLM chapters write a weight output by input, as PyTorch stores it. Unsloth's comments write it input by output, so that a layer reads $XW$. This course follows Unsloth. The gate weight $G$ has shape $(4096,11008)$ in the equations, and `gate_proj.weight` stores its transpose.

A training script looks like this. The trainer comes from Hugging Face and knows nothing about Unsloth.

```python
# Training script
model, tokenizer = FastLanguageModel.from_pretrained(
    model_name = "unsloth/llama-2-7b-bnb-4bit",
    max_seq_length = 2048,
    load_in_4bit = True,
)
model = FastLanguageModel.get_peft_model(model, r = 16, lora_alpha = 16)
trainer = SFTTrainer(model = model, ...)
trainer.train()
```

The first two calls run once. The third calls the model's forward pass on every step.

**What has to be in the `...`?** One setting decides whether training runs at all: `args = TrainingArguments(..., bf16 = True)`, or `fp16 = True` on a GPU older than Ampere. Both are off by default, and Unsloth's backward pass needs one of them. {doc}`fast_lora.py <fast_lora>` shows the line that fails without it. The trainer also cuts each example to its own `max_seq_length`, which isn't the 2048 above unless it is passed again. {doc}`llama.py <llama>` explains which limit applies where.

| Call | What it leaves behind |
| --- | --- |
| `from_pretrained()` | A model with 4-bit weights and new `forward` methods |
| `get_peft_model()` | Frozen weights, trainable adapters, and LoRA functions on every layer |
| `trainer.train()` | On each step, a loss and then its gradients |

## Source code

```{literalinclude} 808211931/unsloth/models/loader.py
:language: python
```

## Choose the model class

:::{admonition} Question
:class: question

Given that Unsloth has one fast path for Llama and one for Mistral, how does a single call pick between them before any weight is loaded?
:::

### Read the configuration, not the weights

`FastLanguageModel.from_pretrained()` reads the checkpoint's configuration before it loads any weights.

```python
# loader.py — FastLanguageModel.from_pretrained()
# model_name = "unsloth/llama-2-7b-bnb-4bit"
# Transformers before 4.37 can't read
# 4-bit checkpoints.
# If so, load the 16-bit one and round
# it on arrival.
if not SUPPORTS_FOURBIT and model_name in FOURBIT_MAPPER:
    model_name = FOURBIT_MAPPER[model_name]
    # ... a warning

model_config = AutoConfig.from_pretrained(model_name)
# "llama"
model_type = model_config.model_type

# dispatch_model holds a class, not an instance.
if   model_type == "llama":   dispatch_model = FastLlamaModel
elif model_type == "mistral": dispatch_model = FastMistralModel
else:
    # Qwen3 would stop here.
    raise NotImplementedError(
    # ...

# FastLlamaModel.from_pretrained(),
# the same arguments.
return dispatch_model.from_pretrained(
    model_name = model_name,
    max_seq_length = max_seq_length,
    # ...
```

`FastMistralModel` inherits from `FastLlamaModel`. It replaces the attention and causal-LM functions to add Mistral's sliding window, and reuses the rest.

**What does reading the configuration cost?** `AutoConfig.from_pretrained()` downloads only `config.json`, a file of about a kilobyte, not the weights. `FastLlamaModel.from_pretrained()` reads the same file a second time to find `max_position_embeddings`. Transformers' `AutoModelForCausalLM.from_pretrained()` reads it a third time to choose the model class. A run that recorded each read found these three, and no others.

### Swap a 4-bit checkpoint on older Transformers

The test at the top of `from_pretrained()` uses two values that the file computes once, when it is imported.

```python
# loader.py — module level
FOURBIT_MAPPER = \
{
    "unsloth/mistral-7b-bnb-4bit"    : "unsloth/mistral-7b",
    "unsloth/llama-2-7b-bnb-4bit"    : "unsloth/llama-2-7b",
    "unsloth/llama-2-13b-bnb-4bit"   : "unsloth/llama-13-7b",
    "unsloth/codellama-34b-bnb-4bit" : "codellama/CodeLlama-34b-hf",
    "unsloth/zephyr-sft-bnb-4bit"    : "unsloth/zephyr-sft",
}

# https://github.com/huggingface/transformers/pull/26037 allows 4 bit loading!
# "4.36.2" -> ["4", "36"] -> 4, 36
major, minor = transformers_version.split(".")[:2]
major, minor = int(major), int(minor)
# (4 > 4) or (4 == 4 and 36 >= 37) = False
SUPPORTS_FOURBIT = (major > 4) or (major == 4 and minor >= 37)
del major, minor
```

A checkpoint whose name ends in `-bnb-4bit` was saved after quantisation. Transformers before 4.37 can only quantise weights as it loads them, not read weights that were saved quantised. So with Transformers 4.36, the name P's script uses is replaced by the 16-bit checkpoint, and `BitsAndBytesConfig` in {doc}`llama.py <llama>` rounds each weight to 4 bits as it arrives. The format in memory is the same. {doc}`llama.py <llama>` follows one weight through that rounding. The download is about three and a half times larger, 13.5 GB against 3.9 GB. It isn't four times, because the embedding and the LM head stay in 16 bits in both files, and the 4-bit weights bring their scales.

| Transformers | `model_name` after the test | Download | Weights in memory |
| --- | --- | --- | --- |
| 4.36 | `unsloth/llama-2-7b` | 16 bits | 4 bits |
| 4.37 or later | `unsloth/llama-2-7b-bnb-4bit` | 4 bits | 4 bits |

**Is every entry of the table consistent?** Three of the five name the same size on both sides, and the Zephyr names give no size. The 13B entry maps to `unsloth/llama-13-7b`, which names two sizes. It looks like a typo for a 13B name, but this course didn't check whether a checkpoint of that name exists. With Transformers 4.37 or later the table is never used.

**What if the version has a suffix?** `"4.37.0.dev0"` splits into `"4"` and `"37"` before the suffix, so it counts as 4.37.

### Inherit everything else

`FastLanguageModel` replaces only `from_pretrained()`. The script's second call, `FastLanguageModel.get_peft_model()`, is inherited, so it runs `FastLlamaModel.get_peft_model()` for both Llama and Mistral. `FastMistralModel` doesn't replace it either.

The two `from_pretrained()` functions share their defaults except one. Without a `model_name`, `FastLanguageModel` loads `"unsloth/mistral-7b-bnb-4bit"` and `FastLlamaModel` loads `"unsloth/llama-2-7b-bnb-4bit"`. Both default to `max_seq_length = 4096`. P's script asks for 2048.

**What about a private checkpoint?** `FastLanguageModel.from_pretrained()` reads the configuration with `AutoConfig.from_pretrained(model_name)` and doesn't pass `token`. `FastLlamaModel.from_pretrained()` passes `token = token` on its own reads. So a checkpoint that needs the token fails at the first read, in this file, unless the machine is already signed in to Hugging Face.

Execution continues in {doc}`llama.py <llama>`, inside `FastLlamaModel.from_pretrained()`.
