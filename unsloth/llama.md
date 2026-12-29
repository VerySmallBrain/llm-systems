# llama.py: taking over the model

:::{admonition} Overview
:class: overview

- Unsloth lets Hugging Face build the model, then replaces its `forward` methods. The training loop stays the same.
- The replacement happens twice. New methods go on the classes, and each layer then receives its own LoRA functions.
- Each layer's forward pass runs a second time during the backward pass, so its intermediate results needn't be kept.
:::

Source files: [models/llama.py](https://github.com/unslothai/unsloth/blob/808211931/unsloth/models/llama.py), [models/_utils.py](https://github.com/unslothai/unsloth/blob/808211931/unsloth/models/_utils.py) and [models/loader.py](https://github.com/unslothai/unsloth/blob/808211931/unsloth/models/loader.py). At 897 lines, `llama.py` is too long to print in full, so this chapter shows its functions one at a time, in the order they run.

## The running example

Every chapter in this course follows one training example, P. It has five token IDs, $T_0$ to $T_4$. The first two are the prompt and the last three are the answer the model should learn to give.

The model is Llama-2-7B, the default in this file, with its weights stored in 4 bits.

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

| Call | What it leaves behind |
| --- | --- |
| `from_pretrained()` | A model with 4-bit weights and new `forward` methods |
| `get_peft_model()` | Frozen weights, trainable adapters, and LoRA functions on every layer |
| `trainer.train()` | On each step, a loss and then its gradients |

## Replace the forward pass

:::{admonition} Question
:class: question

The model comes from Transformers, the adapters from PEFT and the training loop from a trainer. Given that Unsloth edits none of them, how does it change what all three compute?
:::

### Choose the model class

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

### Replace methods on the classes

Execution enters `FastLlamaModel.from_pretrained()`. Before it loads anything, it calls `pre_patch()`.

```python
# llama.py — FastLlamaModel.pre_patch()
def pre_patch():
    # One function for all three
    # attention classes.
    LlamaAttention      .forward = LlamaAttention_fast_forward
    LlamaSdpaAttention  .forward = LlamaAttention_fast_forward
    LlamaFlashAttention2.forward = LlamaAttention_fast_forward
    # The other four levels of the model.
    LlamaDecoderLayer   .forward = LlamaDecoderLayer_fast_forward
    LlamaModel          .forward = LlamaModel_fast_forward
    LlamaForCausalLM    .forward = LlamaForCausalLM_fast_forward
    PeftModelForCausalLM.forward = PeftModelForCausalLM_fast_forward
    return
```

These lines assign to the classes, so they affect every instance, including the ones that Transformers is about to create. When PyTorch runs `layer(x)`, the inherited `__call__()` looks up `self.forward`. The layer has no `forward` of its own, so Python takes the one on its class, which is now Unsloth's. {doc}`qwen3.py <../nano-vllm/qwen3>` follows that lookup in detail.

**Why replace three attention classes with the same function?** Transformers has a separate class for each attention backend and chooses one when it builds the model. Unsloth makes its own choice inside `LlamaAttention_fast_forward()`. Replacing all three means the outcome doesn't depend on which class Transformers picked.

The names and arguments of the methods stay the same. The trainer still calls `model(input_ids=..., labels=...)` and still receives an object with a `loss`.

### Load the frozen weights in 4 bits

```python
# llama.py — FastLlamaModel.from_pretrained()
# max_seq_length = 2048, load_in_4bit = True
# A recent GPU supports it,
# so dtype = torch.bfloat16.
if dtype is None:
    dtype = torch.float16 if not SUPPORTS_BFLOAT16 else torch.bfloat16

# Llama-2-7B was trained on up
# to 4096 positions.
model_max_seq_length = \
    AutoConfig.from_pretrained(model_name, token = token).max_position_embeddings

# 2048 > 4096 is false,
# so rope_scaling stays None.
if (rope_scaling is None) and (max_seq_length > model_max_seq_length):
    rope_scaling = max_seq_length / model_max_seq_length
    # ... a warning
    rope_scaling = {"type": "linear", "factor": rope_scaling,}

bnb_config = None
if load_in_4bit:
    bnb_config = BitsAndBytesConfig(
        load_in_4bit              = True,
        bnb_4bit_use_double_quant = True,
        bnb_4bit_quant_type       = "nf4",
        bnb_4bit_compute_dtype    = dtype,
    )

# max(2048, 4096) = 4096
max_position_embeddings = max(max_seq_length, model_max_seq_length)
# Hugging Face builds the model
# and loads its weights.
model = AutoModelForCausalLM.from_pretrained(
    model_name,
    # ...
    torch_dtype = dtype,
    quantization_config = bnb_config,
    # ...
)
# ... load the tokenizer,
# with padding on the right

model, tokenizer = patch_tokenizer(model, tokenizer)
model = FastLlamaModel.post_patch(model)

# Ordinary functions for now,
# one call per projection.
for idx, layer in enumerate(model.model.layers):
    layer.self_attn.apply_qkv = original_apply_qkv
    layer.self_attn.apply_o   = original_apply_o

# ... store the length limit on each
# level of the model
check_tokenizer(model, tokenizer)
return model, tokenizer
```

Transformers builds the model and bitsandbytes stores each linear weight in 4 bits. {doc}`utils.py <utils>` explains the format and how a weight is expanded for use.

**What does the test on the length do?** Suppose the user asks for 8192 positions. The limit is exceeded, `rope_scaling` becomes $8192/4096=2$, and Transformers divides every position by 2 before it calculates RoPE's angles. The model then sees position 8190 as 4095, which is inside the range it was trained on.

**What are `apply_qkv` and `apply_o`?** They are two functions stored on each attention module. The replaced attention function calls them wherever Hugging Face would call the projections directly. At this point they do no more than that.

```python
# llama.py — original_apply_qkv()
# self is one layer's attention module.
def original_apply_qkv(self, X):
    Q = self.q_proj(X)
    K = self.k_proj(X)
    V = self.v_proj(X)
    return Q, K, V
```

They exist so that `get_peft_model()` can later exchange them for the LoRA versions, one layer at a time.

`patch_tokenizer()` gives the tokenizer a padding token if it has none, using the unknown token when there is one. `check_tokenizer()` looks up every special token and raises an error if its ID lies beyond the end of the embedding table. Without that check, such a token would read memory that doesn't belong to the table.

### Correct the format of the expanded weights

```python
# llama.py — FastLlamaModel.post_patch()
def post_patch(model):
    # A new module around the same
    # embedding weight.
    model.model.embed_tokens = torch.nn.Embedding.from_pretrained(model.model.embed_tokens.weight)
    model.config.update({"unsloth_version" : __version__})

    # We also do this for the lm_head
    # An empty layer that takes over
    # the existing weight.
    lm_head = torch.nn.Linear(1, 1, bias = None)
    del lm_head.weight
    lm_head.weight = model.lm_head.weight
    # 4096
    lm_head.in_features  = lm_head.weight.shape[1]
    # 32000
    lm_head.out_features = lm_head.weight.shape[0]
    model.lm_head = lm_head

    # The LM head isn't quantised.
    # torch.bfloat16
    correct_dtype = lm_head.weight.dtype

    for name, module in model.named_modules():
        # The seven projections of each layer.
        if isinstance(module, (bnb.nn.Linear4bit, peft.tuners.lora.Linear4bit)):
            weight = module.weight
            quant_state = weight.quant_state

            if type(quant_state) is list:
                # BnB seems to have float16 as default!
                module.weight.quant_state[2] = correct_dtype # Cast to correct dtype
            else:
                # torch.float16 -> torch.bfloat16
                quant_state.dtype = correct_dtype
    # ...
    return model
```

The first half builds a new embedding and a new LM head around the existing weights. No values change. The source comment gives a problem with `torch.compile` as the reason.

**What does the loop change?** `quant_state.dtype` is the format a weight is expanded into. The source comment says bitsandbytes seems to default to `float16`. The activations are in `bfloat16`, so each weight would arrive in a different 16-bit format from the data it multiplies and need another conversion. In [Unsloth's own benchmark](https://www.unsloth.ai/blog/mistral-benchmark), using `bfloat16` here cut the training time by 8.9%.

### Freeze the model and attach the adapters

The training script now calls `get_peft_model()`. After checking its arguments, it freezes the model and asks PEFT to add the adapters.

```python
# llama.py — FastLlamaModel.get_peft_model()
# Two settings that the hand-written
# gradients don't cover.
if lora_dropout != 0:
    raise TypeError("Unsloth: Fast model patching only works with dropout = 0.")
if bias != "none":
    raise TypeError("Unsloth: Fast model patching only works with bias = 'none'.")
# ...
lora_config = LoraConfig(
    # 16
    r              = r,
    # 16, so the scale is 16 / 16 = 1.
    lora_alpha     = lora_alpha,
    # All seven projections by default.
    target_modules = target_modules,
    # ...
)

model = prepare_model_for_kbit_training(
    model,
    use_gradient_checkpointing = use_gradient_checkpointing,
    use_reentrant = True,
)
# PEFT's own function,
# imported under another name.
model = _get_peft_model(model, lora_config)
```

**Why must dropout be zero?** {doc}`fast_lora.py <fast_lora>` writes the gradient out by hand, and its equations have no term for randomly removed features.

```python
# _utils.py — prepare_model_for_kbit_training()
# Every parameter,
# including the norms and the LM head.
for param in model.parameters():
    param.requires_grad_(False)

if use_gradient_checkpointing:
    model.gradient_checkpointing_enable()

# If use_reentrant = True which is the Pytorch default, we just make the input requires_grad.
if use_reentrant:
    if hasattr(model, "enable_input_require_grads"):
        # Explained under "Make sure
        # the gradient has a path".
        model.enable_input_require_grads()
    # ...

return model
```

PEFT has a function with the same name. Its version also converts every remaining 16-bit parameter, such as the norms and the LM head, to 32 bits. Unsloth's version leaves them in 16 bits. This looks like the first step in Unsloth's benchmark, "reduce data upcasting". It cut the training time by 21.7%, the largest saving of any step.

PEFT then replaces each of the seven projections in every layer with a LoRA layer. The original becomes `base_layer`, beside two new trainable weights.

| Projection | Stored `lora_A` | Stored `lora_B` | Trainable values |
| --- | --- | --- | --- |
| `q_proj`, `k_proj`, `v_proj`, `o_proj` | $(16,4096)$ | $(4096,16)$ | $131072$ each |
| `gate_proj`, `up_proj` | $(16,4096)$ | $(11008,16)$ | $241664$ each |
| `down_proj` | $(16,11008)$ | $(4096,16)$ | $241664$ |

One layer has 1,249,280 trainable values and 32 layers have 39,976,960. The whole model has 6,738,415,616, so about 0.6% as many values are being trained.

### Find the layer behind three `model`s

The next part of `get_peft_model()` loops over `model.model.model.layers`. **Why does `model` appear three times?** PEFT has wrapped the model, and each name goes one level further in.

| Expression | Object |
| --- | --- |
| `model` | `PeftModelForCausalLM`, PEFT's wrapper |
| `model.model` | `LlamaForCausalLM`, the model with its LM head |
| `model.model.model` | `LlamaModel`, the embedding, the 32 layers and the final norm |

The first `.model` isn't an attribute of the wrapper at all. The wrapper holds a `LoraModel` called `base_model`, and passes on any name it doesn't recognise. So the full path is `model.base_model.model.model`, and that is the path in the name of every parameter.

```text
base_model.model.model.layers.0.mlp.gate_proj.base_layer.weight
base_model.model.model.layers.0.mlp.gate_proj.lora_A.default.weight
base_model.model.model.layers.0.mlp.gate_proj.lora_B.default.weight
```

These three belong to one projection. `gate_proj` used to be the 4-bit linear layer. It is now PEFT's LoRA layer, and the 4-bit layer has moved inside it as `base_layer`. `default` is the name of the adapter. PEFT can hold several, so `lora_A` is a dictionary, and {doc}`fast_lora.py <fast_lora>` has to look up the active one.

### Give each layer its LoRA functions

At this point the model would already train correctly, using PEFT's own LoRA layers. The last part of `get_peft_model()` replaces those too, one decoder layer at a time.

```python
# llama.py — FastLlamaModel.get_peft_model(), continued
for idx, layer in enumerate(model.model.model.layers):
    # MLP patching
    gate_proj = layer.mlp.gate_proj
    up_proj   = layer.mlp.  up_proj
    down_proj = layer.mlp.down_proj

    # All three projections must have adapters.
    if  hasattr(gate_proj, "lora_A") and \
        hasattr(  up_proj, "lora_A") and \
        hasattr(down_proj, "lora_A") and \
        # ... and none of the three
        # may have a bias

        # A bound method on this one MLP.
        layer.mlp.forward = types.MethodType(apply_lora_mlp, layer.mlp)
        n_mlp += 1
    else:
        # ... warn, and leave PEFT's
        # version in place

    # ... the same test for q_proj,
    # k_proj and v_proj
        # An ordinary function on this one
        # attention module.
        layer.self_attn.apply_qkv = apply_lora_qkv
        n_qkv += 1

    # ... and for o_proj
        layer.self_attn.apply_o = apply_lora_o
        n_o += 1
```

**Why not replace the classes again?** A class change would reach every layer. The user may have put adapters on only some layers or some projections, so each layer has to be tested. A layer that fails the test keeps its earlier functions and gives the same answer with more memory.

**Why does the MLP need `types.MethodType` when attention doesn't?** Python supplies `self` automatically only when it finds a function on the class. This function is stored on a single instance.

```python
# Illustration: a function stored on an instance
def apply_mlp(self, X):
    return X

layer = Layer()
layer.forward = apply_mlp
layer.forward("X")
# TypeError: apply_mlp() missing 1 required
# positional argument: 'X'.
# "X" was taken as self.

layer.forward = types.MethodType(apply_mlp, layer)
layer.forward("X")   # Returns "X". self is layer.
```

`types.MethodType` joins the function to `layer.mlp` in advance. The result is a bound method, the same kind of object that {doc}`loader.py <../nano-vllm/loader>` stores on each parameter. The MLP needs one because PyTorch makes the call. `self.mlp(hidden_states)` runs `__call__()`, which runs `self.forward(hidden_states)` with a single argument.

Attention's two functions are called by Unsloth itself, which passes the module by hand.

```python
# llama.py — LlamaAttention_fast_forward()
Q, K, V = self.apply_qkv(self, hidden_states)
```

`self` appears twice. The first finds the function stored on this layer. The second is an ordinary argument.

## Run the new forward pass

:::{admonition} Question
:class: question

What does the replaced forward pass do with P's five tokens, and what does it hand to the loss?
:::

### Follow P from the trainer to the first layer

The trainer calls the PEFT wrapper with P's IDs and labels, both of shape $(1,5)$. Each call goes one level further in, and `self` changes with it.

```python
# llama.py — four of the five functions, shortened
# PeftModelForCausalLM_fast_forward:
# self is model.
return self.base_model(
# LlamaForCausalLM_fast_forward:
# self is model.model.
outputs = self.model(
# LlamaModel_fast_forward:
# self is model.model.model.
    # (1, 5) -> (1, 5, 4096)
    inputs_embeds = self.embed_tokens(input_ids)
    # ...
    hidden_states = inputs_embeds
    # 32 layers, one after another.
    for idx, decoder_layer in enumerate(self.layers):
# LlamaDecoderLayer_fast_forward:
# self is one layer.
```

The first dimension is the batch, which nano-vLLM doesn't have. nano-vLLM packs prompts of different lengths into one row of tokens. A training batch pads them to the same length and keeps a separate row for each.

### Pass through one decoder layer

```python
# llama.py — LlamaDecoderLayer_fast_forward()
# hidden_states: (1, 5, 4096)
residual = hidden_states

# A new tensor. The residual is left as it was.
hidden_states = fast_rms_layernorm(self.input_layernorm, hidden_states)

# Self Attention
# Enters LlamaAttention_fast_forward().
hidden_states, self_attn_weights, present_key_value = self.self_attn(
    hidden_states=hidden_states,
    causal_mask=causal_mask,
    attention_mask=attention_mask,
    position_ids=position_ids,
    # ...
)
# Add what attention retrieved.
hidden_states = residual + hidden_states

# Fully Connected
residual = hidden_states
hidden_states = fast_rms_layernorm(self.post_attention_layernorm, hidden_states)
# Enters apply_lora_mlp().
hidden_states = self.mlp(hidden_states)
# (1, 5, 4096), the input of the next layer.
hidden_states = residual + hidden_states
```

The structure is Hugging Face's. Only the functions it calls have changed.

| Step | Hugging Face and PEFT | Unsloth |
| --- | --- | --- |
| Normalise | Separate PyTorch operations | {doc}`One Triton kernel <rms_layernorm>` |
| Project to Q, K and V | Three LoRA layers | {doc}`One function <fast_lora>`, `LoRA_QKV` |
| Rotate Q and K | Separate PyTorch operations | {doc}`One kernel <rope_embedding>` that overwrites both |
| Attention | Depends on the settings | FlashAttention or xFormers |
| Project the output | One LoRA layer | {doc}`One function <fast_lora>`, `LoRA_W` |
| MLP | Three LoRA layers and SiLU | {doc}`One function <fast_lora>`, `LoRA_MLP`, with {doc}`its own kernels <swiglu>` |

### Compute attention

Follow P through the attention function, on a GPU with FlashAttention installed.

```python
# llama.py — LlamaAttention_fast_forward()
# self is layer.self_attn.
# hidden_states: (1, 5, 4096)
# 1, 5
bsz, q_len, _ = hidden_states.size()
# apply_lora_qkv(). (1, 5, 4096) each.
Q, K, V = self.apply_qkv(self, hidden_states)

# Check for inference
# use_cache is False during training.
# Continue below.
if use_cache and past_key_value is not None and q_len == 1:
    # ... one token at a time,
    # explained at the end

# 32, 1, 32, 128
n_heads    = self.num_heads
n_groups   = self.num_key_value_groups
n_kv_heads = self.num_key_value_heads
head_dim   = self.head_dim
# 32 * 1 == 32
assert(n_kv_heads * n_groups == n_heads)

# Split into heads,
# then exchange tokens and heads.
# (1, 5, 4096) -> (1, 5, 32,
# 128) -> (1, 32, 5, 128)
Q = Q.view(bsz, q_len, n_heads,    head_dim).transpose(1, 2)
K = K.view(bsz, q_len, n_kv_heads, head_dim).transpose(1, 2)
V = V.view(bsz, q_len, n_kv_heads, head_dim).transpose(1, 2)

# 5
kv_seq_len = K.shape[-2]
# ...

# The trainer passes no positions,
# so use the kernel.
if position_ids is None:
    cos = self.rotary_emb.cos_cached
    sin = self.rotary_emb.sin_cached
    # Q and K are rotated in place.
    Q, K = fast_rope_embedding(Q, K, cos, sin)
else:
    # For generation, where the token isn't
    # at position 0.
    cos, sin = self.rotary_emb(V, seq_len = kv_seq_len)
    Q, K = inplace_rope_embedding(Q, K, cos, sin, position_ids)

# No cache during training.
past_key_value = (K, V) if use_cache else None

# Attention module
if (not HAS_FLASH_ATTENTION):
    # ... xFormers

elif HAS_FLASH_ATTENTION:
    # Back to (1, 5, 32, 128).
    Q = Q.transpose(1, 2)
    K = K.transpose(1, 2)
    V = V.transpose(1, 2)

    # Flash Attention v2 auto supports grouped query attention
    # (1, 5, 32, 128)
    A = flash_attn_func(Q, K, V, causal = True)
else:
    # ... PyTorch's own attention

# Join the heads: (1, 5, 4096).
attn_output = A.reshape(bsz, q_len, self.hidden_size)
# apply_lora_o(), the output projection.
attn_output = self.apply_o(self, attn_output)
attn_weights = None
return attn_output, attn_weights, past_key_value
```

**Which attention library runs?** `HAS_FLASH_ATTENTION` is set once, when Unsloth is imported. It is true if the GPU is recent enough and the `flash_attn` package is installed. Otherwise xFormers runs. The third branch can never run, because `HAS_FLASH_ATTENTION` is either true or false and the first two branches cover both.

**What if there are fewer key and value heads than query heads?** Llama-2-7B has 32 of each. Mistral 7B has 32 query heads and eight key and value heads, so four query heads share each pair, as in {doc}`qwen3.py <../nano-vllm/qwen3>`. FlashAttention handles this itself. xFormers can only do it in the forward direction. During training, Unsloth therefore repeats each key and value head four times before calling it.

### Leave the padding in

Suppose a second example with three tokens joins P's batch. It is padded to five, and the tokenizer adds the padding on the right.

`LlamaModel_fast_forward()` turns `attention_mask` into a four-dimensional mask and passes it to every layer. Neither attention library uses it. FlashAttention is told only that attention is causal, and xFormers receives a causal mask with no knowledge of padding.

**Is it safe to ignore the padding?** Yes, when it is on the right. A real token only attends to positions before it, and the padding comes after. The padded positions do compute outputs, but their labels are $-100$, so they add nothing to the loss.

**What would go wrong with padding on the left?** The real tokens would come after the padding and attend to it. Their positions would also be wrong, because the kernel numbers the rows from zero. This is why `from_pretrained()` loads the tokenizer with `padding_side = "right"`.

### Keep every example within the length limit

`from_pretrained()` stores the limit as `max_seq_length` on the model. **What happens to an example that is longer?** `LlamaModel_fast_forward()` prints a warning and cuts the input. Take a limit of 8 and an example of 12 tokens.

```python
# llama.py — LlamaModel_fast_forward()
if hasattr(self, "max_seq_length"):
    # 12 > 8
    if seq_length > self.max_seq_length:
        # ... a warning, shown once
    if input_ids is not None:
        # (1, 12) -> (1, 8)
        input_ids = input_ids[:,:self.max_seq_length]
```

That is enough for generating text. In training it isn't, because nothing cuts the labels. The logits have 8 rows and the labels have 12. The loss function checks that the two agree and stops with an `AssertionError` that has no message. The trainer is expected to truncate the examples first, and `SFTTrainer` has its own `max_seq_length` setting for this.

### Shift the labels and leave the logits alone

After 32 layers and a final normalisation, the LM head gives P's logits the shape $(1,5,32000)$. Row $i$ scores the token at position $i+1$, so logits and labels are one step out of line. Hugging Face lines them up by dropping the last row of logits. Unsloth moves the labels.

```python
# llama.py — LlamaForCausalLM_fast_forward()
# (1, 5, 4096), after the final norm.
hidden_states = outputs[0]
# (1, 5, 32000)
logits = self.lm_head(hidden_states)

loss = None
if labels is not None:
    # The same tensor. No row is dropped.
    shift_logits = logits
    # ...
    # labels[..., 1:]      = [[-100, T2, T3, T4]]
    # extra_ignored_labels = one -100
    # for each example
    # shift_labels         = [[-100, T2, T3, T4, -100]]
    shift_labels = torch.hstack((labels[..., 1:], self.extra_ignored_labels[:labels.shape[0]]))
    loss = fast_cross_entropy_loss(
        logits = shift_logits,
        labels = shift_labels,
    )
```

| Row | Input token | Label after the shift | In the loss? |
| --- | --- | --- | --- |
| 0 | $T_0$ | $-100$, because $T_1$ is still prompt | No |
| 1 | $T_1$ | $T_2$ | Yes |
| 2 | $T_2$ | $T_3$ | Yes |
| 3 | $T_3$ | $T_4$ | Yes |
| 4 | $T_4$ | $-100$, because nothing follows | No |

**Why does it matter which one moves?** Hugging Face 4.36 first converts all the logits to 32 bits, then calls `.contiguous()` on the shortened tensor, which copies it. Both are twice the size of the 16-bit logits. The labels are five integers. Moving them leaves the logits as one unbroken 16-bit tensor, which {doc}`cross_entropy_loss.py <cross_entropy_loss>` can then overwrite with its own gradient.

`extra_ignored_labels` is a column of $-100$ created once in `get_peft_model()`. Each step only slices off as many rows as the batch has.

## Run each layer twice to keep less

:::{admonition} Question
:class: question

The backward pass needs values that the forward pass computed. How can 32 layers be trained without keeping those values for all of them?
:::

### Keep only the input of each layer

Return to the loop over the decoder layers in `LlamaModel_fast_forward()`.

```python
# llama.py — LlamaModel_fast_forward()
for idx, decoder_layer in enumerate(self.layers):
    # ...
    # Both are True during training.
    if self.gradient_checkpointing and self.training:

        # Adds the arguments that
        # checkpoint() isn't given.
        def create_custom_forward(module):
            def custom_forward(*inputs):
                # None for past_key_value
                return module(*inputs, past_key_value, output_attentions, padding_mask=padding_mask)

            return custom_forward

        layer_outputs = torch.utils.checkpoint.checkpoint(
            create_custom_forward(decoder_layer),
            # The layer's input,
            # the one result it keeps.
            hidden_states,
            causal_mask,
            attention_mask,
            position_ids,
            use_reentrant=True,
            preserve_rng_state=False,
        )
    else:
        # ... call the layer directly

    # The input of the next layer.
    hidden_states = layer_outputs[0]
```

`checkpoint()` runs the layer without recording anything for the backward pass, and stores only its input. When the backward pass reaches that layer, it runs the forward pass again from the stored input, this time recording, and immediately goes backwards through it.

Take a batch of 2,048 tokens. A layer's input takes $2048\times4096\times2$ bytes, which is 16 MiB. What `LoRA_MLP` alone saves takes 102 MiB, as {doc}`fast_lora.py <fast_lora>` works out.

| Kept at the end of the forward pass | Without checkpointing | With checkpointing |
| --- | --- | --- |
| Layer inputs | 32 × 16 MiB | 32 × 16 MiB |
| Values saved by `LoRA_MLP` | 32 × 102 MiB | None |
| Rebuilt during the backward pass | – | 102 MiB, for one layer at a time |

The price is time. Every layer's forward pass runs twice, once for the loss and once for the gradient.

### Make sure the gradient has a path

**The embeddings are frozen. Why does Unsloth make their output require a gradient?** `prepare_model_for_kbit_training()` called `model.enable_input_require_grads()`. It registers a hook that sets `requires_grad` on the output of the embedding layer, although no gradient is ever needed there.

The reason lies in `checkpoint()`. With `use_reentrant=True`, it looks only at its inputs to decide whether the layer's output needs a gradient, and it can't see the adapters inside the layer. With a frozen embedding, the first layer's input wouldn't require one. Its output wouldn't either, and the adapters in that layer would never be trained.

**Why can it skip saving the random state?** `preserve_rng_state=False` means the second run might draw different random numbers. With dropout fixed at zero, the layer draws none.

## Generate one token at a time

:::{admonition} Question
:class: question

What changes in this file when the trained model generates text with a KV cache?
:::

Suppose P has been processed with `use_cache=True`, and the model now receives one new token at position 5. Each layer holds the keys and values of the first five positions. The attention function sees a cache and a single token, so it hands the call to `LlamaAttention_fast_forward_inference()`.

```python
# llama.py — LlamaAttention_fast_forward_inference()
# hidden_states: (1, 1, 4096).
# position_ids = [[5]].
Xn = hidden_states
bsz, _, _ = hidden_states.size()
# The cached rows: (1, 32, 5, 128) each.
K1, V1 = past_key_value
# ...

# (1, 1, 4096) each, then (1, 32, 1, 128).
Qn, Kn, Vn = original_apply_qkv(self, Xn)
Qn = Qn.view(bsz, 1, n_heads,    head_dim).transpose(1, 2)
Kn = Kn.view(bsz, 1, n_kv_heads, head_dim).transpose(1, 2)
Vn = Vn.view(bsz, 1, n_kv_heads, head_dim).transpose(1, 2)

# 5 + 1 = 6
kv_seq_len = K1.shape[-2] + 1
cos, sin = self.rotary_emb(Vn, seq_len = kv_seq_len)
# Rotate by the angles of position 5.
Qn, Kn = inplace_rope_embedding(Qn, Kn, cos, sin, position_ids)

# New KV cache
# Two new tensors: (1, 32, 6, 128).
Kn = torch.cat([K1, Kn], dim = 2)
Vn = torch.cat([V1, Vn], dim = 2)
# ... n_groups is 1, so Knn, Vnn = Kn, Vn

# Attention
# (1, 32, 1, 128) @ (1, 32, 128,
# 6) = (1, 32, 1, 6)
A = torch.matmul(Qn, Knn.transpose(2, 3))
# Divide by sqrt(128).
A *= 1.0 / (self.head_dim**0.5)
A = torch.nn.functional.softmax(A, dim = -1, dtype = torch.float32).to(A.dtype)
# (1, 32, 1, 6) @ (1, 32, 6,
# 128) = (1, 32, 1, 128)
A = torch.matmul(A, Vnn)
A = A.transpose(1, 2)
# (1, 1, 4096)
A = A.reshape(bsz, 1, self.hidden_size)
A = original_apply_o(self, A)
return A, (Kn, Vn)
```

One query is compared with six keys. The docstring above this function gives the same argument as {doc}`attention.py <../nano-vllm/attention>`. Earlier rows of the attention result can't change, so one new query and the stored keys and values are enough. No causal mask is needed, because all six keys are at or before position 5.

**How does the storage differ from nano-vLLM's?** `torch.cat()` allocates a longer tensor and copies the whole cache on every step. nano-vLLM reserves blocks in advance and writes each new row into place. That is a reason to train with one and serve with the other.

**Are the projections computed twice?** Yes, in this version. Look at the first lines of the attention function again.

```python
# llama.py — LlamaAttention_fast_forward()
# The new token is projected here ...
Q, K, V = self.apply_qkv(self, hidden_states)

# Check for inference
if use_cache and past_key_value is not None and q_len == 1:
    A, past_key_value = LlamaAttention_fast_forward_inference(
        self,
        # ... and again inside,
        # from hidden_states.
        hidden_states,
        past_key_value,
        position_ids,
    )
    return A, None, past_key_value
```

The inference function doesn't receive `Q`, `K` and `V`. It receives `hidden_states` and projects them again. The output is correct, and the first projection is wasted. Moving the test above the projection would avoid it. That is a suggestion and not part of Unsloth.

With the model in place, {doc}`utils.py <utils>` explains what happens each time one of its 4-bit weights is used.
