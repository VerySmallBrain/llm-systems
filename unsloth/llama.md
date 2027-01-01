# llama.py: taking over the model

:::{admonition} Overview
:class: overview

- Unsloth lets Hugging Face build the model, then replaces its `forward` methods. The training loop stays the same.
- The replacement happens twice. New methods go on the classes, and each layer then receives its own LoRA functions.
- Each layer's forward pass runs a second time during the backward pass, so its intermediate results needn't be kept.
:::

Source file: [models/llama.py](https://github.com/unslothai/unsloth/blob/808211931/unsloth/models/llama.py). At 897 lines, `llama.py` is too long to print in full here, so this chapter shows its functions one at a time, in the order they run. The whole file is on {ref}`the source page <unsloth-models-llama-py>`.

This chapter continues from {doc}`loader.py <loader>`, which introduces the running example, P, and hands the training script's first call to `FastLlamaModel.from_pretrained()`.

## Replace the forward pass

:::{admonition} Question
:class: question

The model comes from Transformers, the adapters from PEFT and the training loop from a trainer. Given that Unsloth edits none of them, how does it change what all three compute?
:::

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

These lines assign to the classes, so they affect every instance, including the ones that Transformers is about to create. When PyTorch runs `layer(x)`, the inherited `__call__()` looks up `self.forward`. A layer that Transformers has just created has no `forward` of its own, so Python takes the one on its class, which is now Unsloth's. {doc}`qwen3.py <../nano-vllm/qwen3>` follows that lookup in detail.

**Why must this happen before the model is loaded?** Because loading gives every layer a `forward` of its own. For a 4-bit model, Transformers ends the load by calling Accelerate's `dispatch_model()`, and Accelerate wraps every module that holds weights, from the whole model down to a single projection.

```python
# accelerate/hooks.py, version 0.25.0 — add_hook_to_module()
# module is one decoder layer. This lookup finds
# the method on its class, and keeps it.
old_forward = module.forward
module._old_forward = old_forward
# ...
def new_forward(module, *args, **kwargs):
    # Move the inputs to the layer's GPU.
    args, kwargs = module._hf_hook.pre_forward(module, *args, **kwargs)
    # ...
        output = module._old_forward(*args, **kwargs)
    return module._hf_hook.post_forward(module, output)

# From here on, the layer has its own forward.
module.forward = functools.update_wrapper(functools.partial(new_forward, module), old_forward)
```

So once the model is loaded, `layer(x)` finds the wrapper on the layer itself, and the wrapper calls whatever the class held when it was made. A later change to the class would no longer reach the layer. On the small Llama that this course runs, calling `pre_patch()` before the load left `LlamaDecoderLayer_fast_forward` in every `_old_forward`. Calling it after the load left Transformers' own `LlamaDecoderLayer.forward` there, so Unsloth's function would never be called.

:::{admonition} Mix-up
:class: mixup

**First version:** The layer has no `forward` of its own, so Python takes the one on its class.

**Corrected:** That holds when the layer is created. After a 4-bit load, the layer's own `forward` is Accelerate's wrapper. It reaches Unsloth's function only because the class was changed first.

**The trap:** Both explanations end at the same function, so the output can't tell them apart. Looking at `layer.__dict__` after the load does.
:::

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

# Save max_seq_length
# 4096, the larger of the two limits
model.max_seq_length = max_position_embeddings
# ... and the same on each level inside it
check_tokenizer(model, tokenizer)
return model, tokenizer
```

Transformers builds the model and bitsandbytes stores each linear weight in 4 bits. {doc}`utils.py <utils>` explains the format and how a weight is expanded for use. [Follow one weight into 4 bits](#follow-one-weight-into-4-bits), below, traces how a weight gets there.

**What does the test on the length do?** Suppose the user asks for 8192 positions. The limit is exceeded, `rope_scaling` becomes $8192/4096=2$, and Transformers divides every position by 2 before it calculates RoPE's angles. The model then sees position 8190 as 4095, which is inside the range it was trained on.

**Which limit does the model keep?** The larger of the two, and for P that isn't the 2048 in the script. `max_position_embeddings` is $\max(2048,4096)=4096$. It sets the number of rows in the RoPE tables, and it is also what gets stored as `model.max_seq_length`. The script's own number goes only to the tokenizer. Loading the small Llama, whose own limit is 4096, with three different requests gave

| The script asks for | `model.max_seq_length` | Rows in the RoPE tables | `tokenizer.model_max_length` |
| --- | --- | --- | --- |
| 1024 | 4096 | 4096 | 1024 |
| 2048, as P does | 4096 | 4096 | 2048 |
| 8192 | 8192, with `rope_scaling` at 2 | 8192 | 8192 |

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

`patch_tokenizer()` and `check_tokenizer()` come from {doc}`_utils.py <_utils>`, which explains both.

### Follow one weight into 4 bits

`FastLlamaModel.from_pretrained()` hands the whole load to Transformers in one call, and the section above sums it up in one sentence: Transformers builds the model and bitsandbytes stores each linear weight in 4 bits. That is the step the {doc}`original nano-vLLM draft <../nano-vllm/draft>` left out for nano-vLLM, and the one its {doc}`loader.py <../nano-vllm/loader>` chapter had to trace. This section traces it here, for one weight, `model.layers.0.mlp.gate_proj.weight`, from the checkpoint to the parameter that {doc}`fast_lora.py <fast_lora>` expands.

The code is Transformers 4.36.2 and bitsandbytes 0.41.3, the versions this course runs. With Transformers 4.36, {doc}`loader.py <loader>` has already replaced P's name with the 16-bit checkpoint `unsloth/llama-2-7b`. So the weight arrives in 16 bits and is rounded as it loads.

**Which layers become 4-bit?** Before it reads a weight, Transformers creates the model without memory behind its parameters and replaces its linear layers.

```python
# transformers/integrations/bitsandbytes.py, version 4.36.2 — _replace_with_bnb_linear()
# Called for every child module, recursively.
if (isinstance(module, nn.Linear) or isinstance(module, Conv1D)) and name not in modules_to_not_convert:
    # Check if the current key is not in the `modules_to_not_convert`
    if not any(key in ".".join(current_key_name) for key in modules_to_not_convert):
        with init_empty_weights():
            # ...
                    model._modules[name] = bnb.nn.Linear4bit(
                        in_features,
                        out_features,
                        module.bias is not None,
                        quantization_config.bnb_4bit_compute_dtype,
                        compress_statistics=quantization_config.bnb_4bit_use_double_quant,
                        quant_type=quantization_config.bnb_4bit_quant_type,
                    )
```

`modules_to_not_convert` comes from `get_keys_to_not_convert()`. Llama-2 doesn't share one matrix between its embedding and its LM head, so the function returns the name of the output embedding, `["lm_head"]`. The embedding is an `nn.Embedding`, not an `nn.Linear`, and the norms contain no linear layer. So the layers replaced are the seven projections in each of the 32 layers, 224 in all.

| Module | Class after loading | Weight stored as |
| --- | --- | --- |
| `embed_tokens` | `nn.Embedding` | `bfloat16` |
| The seven projections, in each layer | `bnb.nn.Linear4bit` | `uint8`, two 4-bit values to a byte |
| The two norms in each layer, and the final norm | `LlamaRMSNorm` | `bfloat16` |
| `lm_head` | `nn.Linear` | `bfloat16` |

The new layer wraps its empty weight in a parameter of bitsandbytes' own class, which carries the settings.

```python
# bitsandbytes/nn/modules.py, version 0.41.3 — Linear4bit.__init__()
super().__init__(input_features, output_features, bias, device)
# compress_statistics = True, quant_type = "nf4",
# and blocksize keeps its default, 64.
self.weight = Params4bit(self.weight.data, requires_grad=False, compress_statistics=compress_statistics, quant_type=quant_type)
```

**What value does the parameter receive?** Transformers then reads the checkpoint one tensor at a time.

```python
# transformers/modeling_utils.py, version 4.36.2 — _load_state_dict_into_meta_model()
for param_name, param in state_dict.items():
    # ...
    # dtype is Unsloth's torch_dtype, torch.bfloat16.
    if dtype is not None and torch.is_floating_point(param):
        # ...
            param = param.to(dtype)
    # ...
    set_module_kwargs["value"] = param
    # ...
            if "SCB" not in param_name:
                set_module_quantized_tensor_to_device(
                    model, param_name, param_device, value=param, fp16_statistics=fp16_statistics
                )
```

For `model.layers.0.mlp.gate_proj.weight`, `param` is the checkpoint's $(11008,4096)$ matrix in `bfloat16`, and `param_device` is the GPU that `device_map` assigns it.

```python
# transformers/integrations/bitsandbytes.py, version 4.36.2 — set_module_quantized_tensor_to_device()
# The empty Params4bit that Linear4bit created.
old_value = getattr(module, tensor_name)
# ...
            elif isinstance(value, torch.Tensor):
                new_value = value.to("cpu")
            # ...
            # blocksize, compress_statistics, quant_type, ...
            kwargs = old_value.__dict__
            # ...
            elif is_4bit:
                new_value = bnb.nn.Params4bit(new_value, requires_grad=False, **kwargs).to(device)

            module._parameters[tensor_name] = new_value
```

`old_value.__dict__` holds the attributes that `Params4bit` set on the empty parameter, so the new one keeps `blocksize = 64`, `compress_statistics = True` and `quant_type = "nf4"`.

**Where is it rounded?** The new parameter is on the CPU and its target is a GPU, so `.to(device)` calls `cuda()`.

```python
# bitsandbytes/nn/modules.py, version 0.41.3 — Params4bit
def cuda(self, device):
    # bfloat16 -> float16, then onto the GPU.
    w = self.data.contiguous().half().cuda(device)
    w_4bit, quant_state = bnb.functional.quantize_4bit(w, blocksize=self.blocksize, compress_statistics=self.compress_statistics, quant_type=self.quant_type)
    self.data = w_4bit
    self.quant_state = quant_state

    return self

def to(self, *args, **kwargs):
    device, dtype, non_blocking, convert_to_format = torch._C._nn._parse_to(*args, **kwargs)

    if (device is not None and device.type == "cuda" and self.data.device.type == "cpu"):
        return self.cuda(device)
    # ...
```

`quantize_4bit()` is quoted in {doc}`utils.py <utils>`, which explains the rounding. Its last step records the type of the tensor it was given, `dtype=A.dtype`. Every weight reaches it through `.half()`, so every one records `torch.float16`. That is the value `post_patch()` changes in the next section.

| `gate_proj.weight` of layer 0 | Before `cuda()` | After `cuda()` |
| --- | --- | --- |
| Data | $(11008,4096)$ in `bfloat16`, 90,177,536 bytes | $(22544384,1)$ in `uint8`, 22,544,384 bytes |
| Largest magnitude of each block of 64 | None | 704,512 values, stored in 8 bits |
| Second level, one value for each 256 blocks | None | 2,752 values in `float32`, 11,008 bytes |
| Average removed before the second level | None | One `float32` |
| `quant_state.dtype` | None | `torch.float16` |

Each count is the one before divided: $11008\times4096=45088768$ weights, half as many bytes, $45088768/64=704512$ blocks and $704512/256=2752$ groups.

**Is the conversion to `float16` exact?** A `bfloat16` number has 8 significant bits and the exponent range of `float32`. A `float16` number has 11 significant bits, and its normal range runs from $2^{-14}$ to 65504. So every `bfloat16` value whose magnitude lies in that range has an exact `float16` equal. Below $2^{-14}\approx6.1\times10^{-5}$, `float16` has fewer significant bits, and the rounding error is at most half its smallest step, $2^{-25}\approx3\times10^{-8}$. Values below $2^{-25}$ become 0. Above 65504 a value would become infinity.

The 4-bit step then rounds each weight to one of 16 levels. The two levels nearest zero, in the table in {doc}`utils.py <utils>`, are $0.0796\,m$ and $-0.0911\,m$, where $m$ is the largest magnitude in the block. A weight that the conversion changes is smaller than $2^{-14}$ and moves by at most $2^{-25}$. It can only round to a different level if it lies within $2^{-25}$ of a point halfway between two levels. The first such points are at $0.0398\,m$ and $-0.0455\,m$, so this needs

$$
0.0398\,m<2^{-14}
\quad\Longrightarrow\quad
m<\frac{6.1\times10^{-5}}{0.0398}\approx1.5\times10^{-3}.
$$

In a block with a larger maximum, every weight that the conversion changes rounds to zero either way.

**Check by running.** Transformers 4.36.2's own `from_pretrained()` ran with the configuration above, and bitsandbytes 0.41.3's own Python classes, on the small Llama used throughout this course (2 layers, hidden size 64). There is no GPU, so the checks that a GPU exists were answered by hand, and the tensors stayed on the CPU. The rounding itself was done by bitsandbytes' own CUDA kernel, `kQuantizeBlockwise`. Its source was compiled for the CPU unchanged, with each GPU thread run as a small thread of its own. Unsloth's `FastLlamaModel.from_pretrained()` and `get_peft_model()` then ran on top.

- **Replaced layers:** 14, the seven projections of each of the 2 layers. `lm_head` stayed an `nn.Linear` and `embed_tokens` an `nn.Embedding`, both in `bfloat16`.
- **Each weight:** arrived at `cuda()` in `bfloat16` (the file stores `float32`, and `param.to(dtype)` converted it) and was quantised from `float16`, with a block size of 64, the second level on, and NF4.
- **Sizes:** the $(64,172)$ `down_proj` weight became 5,504 bytes, with 172 block maxima and one second-level value, which is $11008/2$, $11008/64$ and $\lceil172/256\rceil$.
- **The recorded type:** `torch.float16` in every `quant_state` before `post_patch()`, and `torch.bfloat16` after it.
- **All of `bfloat16`:** every one of its 65,536 bit patterns was converted to `float16` and back. All values between $2^{-14}$ and 65504 came back unchanged, every value below $2^{-25}$ became 0, and every value above 65504 became infinity.

`device_map = "sequential"`, Unsloth's default, was passed as it is. With one 40 GB GPU reported, Accelerate placed everything on it, `{"": 0}`. {doc}`utils.py <utils>` tests the rounding kernel itself, on a matrix of the real size.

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

**What does the loop change?** `quant_state.dtype` is the format a weight is expanded into. The source comment says bitsandbytes seems to default to `float16`. It isn't a setting. [`Params4bit.cuda()`](#follow-one-weight-into-4-bits) converts every weight to `float16` before it rounds it, and `quantize_4bit()` records the type it was given. The activations are in `bfloat16`, so each weight would arrive in a different 16-bit format from the data it multiplies and need another conversion. In [Unsloth's own benchmark](https://www.unsloth.ai/blog/mistral-benchmark), using `bfloat16` here cut the training time by 8.9%.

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

**What does `get_peft_model()` check before that?** Its first line is an assertion on an argument whose comment says it is no longer used.

```python
# llama.py — FastLlamaModel.get_peft_model()
def get_peft_model(
    model,
    # ...
    max_seq_length = 2048, # not used anymore
    **kwargs,
):
    # 2048 <= 4096 for P's script.
    assert(max_seq_length <= model.max_seq_length)
```

The value is compared and then never read again. On the right is the limit that the model kept, the larger of the script's and the model's own. So P's script passes, and so would one that loaded Llama-2-7B with `max_seq_length = 1024`, because the model still keeps 4096. The assertion stops a script only when both limits are below 2048, which needs a model built for short sequences. It then raises an `AssertionError` that has no message, until the smaller limit is passed to `get_peft_model()` as well.

:::{admonition} Mix-up
:class: mixup

**First version:** P's script compares 2048 with 2048. A script that loads with a shorter limit, say 1024, stops at this assertion.

**Corrected:** P's script compares 2048 with 4096. A load with 1024 passes too. Both were run.

**The trap:** The first version came from a run that did fail. The small model in that run had been built with a limit of 64 positions, loaded with 32, and the failure was put down to the 32. It needed the 64 as well: a model with Llama-2-7B's 4096 passes. A check on a small model has to copy every number that the claim depends on.
:::

`prepare_model_for_kbit_training()` freezes every parameter, switches on checkpointing by default, and makes the output of the embeddings require a gradient. {doc}`_utils.py <_utils>` shows it, and how it differs from PEFT's function of the same name.

PEFT then replaces each of the seven projections in every layer with a LoRA layer. The original becomes `base_layer`, beside two new trainable weights.

| Projection | Stored `lora_A` | Stored `lora_B` | Trainable values |
| --- | --- | --- | --- |
| `q_proj`, `k_proj`, `v_proj`, `o_proj` | $(16,4096)$ | $(4096,16)$ | $131072$ each |
| `gate_proj`, `up_proj` | $(16,4096)$ | $(11008,16)$ | $241664$ each |
| `down_proj` | $(16,11008)$ | $(4096,16)$ | $241664$ |

One layer has 1,249,280 trainable values and 32 layers have 39,976,960. The whole model has 6,738,415,616, so about 0.6% as many values are being trained.

**What values do the adapters start with, and in which type?** PEFT creates both matrices as ordinary linear layers, fills them, and then moves them to the base layer's device.

```python
# peft/tuners/lora/layer.py, version 0.7.1 — LoraLayer.update_layer()
# in_features = 4096, r = 16, out_features = 11008 for gate_proj.
self.lora_A[adapter_name] = nn.Linear(self.in_features, r, bias=False)
self.lora_B[adapter_name] = nn.Linear(r, self.out_features, bias=False)
self.scaling[adapter_name] = lora_alpha / r
# ...
    self.reset_lora_parameters(adapter_name, init_lora_weights)

# The 4-bit weight of the base layer.
weight = getattr(self.get_base_layer(), "weight", None)
if weight is not None:
    # the layer is already completely initialized, this is an update
    # torch.uint8 is neither, so only the device changes.
    if weight.dtype.is_floating_point or weight.dtype.is_complex:
        self.to(weight.device, dtype=weight.dtype)
    else:
        self.to(weight.device)
```

`nn.Linear` creates its weight in PyTorch's default type, `float32`. The base weight is stored as bytes, `torch.uint8`, so the test fails and the adapters keep that type. That is why {doc}`fast_lora.py <fast_lora>` finds them in `float32`.

```python
# peft/tuners/lora/layer.py, version 0.7.1 — LoraLayer.reset_lora_parameters()
# init_lora_weights = True, the default.
if init_lora_weights is True:
    # initialize A the same way as the default for nn.Linear and B to zero
    # https://github.com/microsoft/LoRA/blob/a0a92e0f26c067cf94747bdbf1ce73793fa44d19/loralib/layers.py#L124
    nn.init.kaiming_uniform_(self.lora_A[adapter_name].weight, a=math.sqrt(5))
# ...
nn.init.zeros_(self.lora_B[adapter_name].weight)
```

`kaiming_uniform_()` draws each value uniformly from $(-b,b)$. PyTorch defines $b$ from a gain and the number of inputs, $n$, which for a weight of shape $(16,4096)$ is its second dimension, 4096.

$$
\text{gain}=\sqrt{\frac{2}{1+a^2}},
\qquad
\text{std}=\frac{\text{gain}}{\sqrt{n}},
\qquad
b=\sqrt{3}\,\text{std}.
$$

Substitute $a=\sqrt5$.

$$
\text{gain}=\sqrt{\frac{2}{1+5}}=\frac{1}{\sqrt3}
\quad\Longrightarrow\quad
b=\sqrt3\cdot\frac{1}{\sqrt3}\cdot\frac{1}{\sqrt n}
$$

$$
\boxed{b=\frac{1}{\sqrt n}}
$$

So every $A$ with 4096 inputs starts between $-1/64$ and $1/64$, and the $A$ of `down_proj`, with 11008 inputs, between $\pm1/\sqrt{11008}\approx\pm0.0095$. The $\sqrt3$ is there because a uniform distribution on $(-b,b)$ has standard deviation $b/\sqrt3$.

**What does $B=0$ do to the first step?** The adapter adds $s\,XAB$ to the output, which is zero while $B$ is zero. So the model's first forward pass gives exactly the base model's loss. In the backward pass, {doc}`fast_lora.py <fast_lora>` derives

$$
dA=s\,d\widehat W\,B^\top,
\qquad
dB=s\,A^\top d\widehat W .
$$

With $B=0$, $dA=0$ on the first step, and $dB$ is not zero because $A$ is random. This is the table at the end of the {doc}`trace <trace_training_step>`. If $A$ were zero too, both gradients would be zero and the adapters would never move.

**Check by running.** After Unsloth's `get_peft_model()` on the small Llama, `gate_proj` was PEFT's `peft.tuners.lora.bnb.Linear4bit` around bitsandbytes' `Linear4bit`, whose weight was `torch.uint8`. Its $A$, of shape $(16,64)$, was `float32`, trainable, and its largest magnitude was 0.12491, inside $1/\sqrt{64}=0.125$. The $A$ of `down_proj`, with 172 inputs, reached 0.07623, inside $1/\sqrt{172}=0.07625$. Every $B$ was exactly zero, and `layer.mlp.forward` was `apply_lora_mlp`.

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

`types.MethodType` joins the function to `layer.mlp` in advance. The result is a bound method, the same kind of object that {doc}`loader.py <../nano-vllm/loader>` stores on each parameter. The MLP needs one because PyTorch makes the call. `self.mlp(hidden_states)` runs `__call__()`, which runs `self.forward(hidden_states)` with a single argument. This also replaces the wrapper that Accelerate put on the MLP, so from now on a call to `self.mlp` enters Unsloth's function directly.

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

**Which attention library runs?** `HAS_FLASH_ATTENTION` is set once, when Unsloth is imported, in {doc}`_utils.py <_utils>`. It is true if the GPU is recent enough and the `flash_attn` package is installed. Otherwise Unsloth calls xFormers. That doesn't always mean a different algorithm: on a recent GPU, xFormers itself runs the copy of FlashAttention that it carries, as {doc}`the attention chapter <attention>` shows. The third branch can never run, because `HAS_FLASH_ATTENTION` is either true or false and the first two branches cover both.

**What if there are fewer key and value heads than query heads?** Llama-2-7B has 32 of each. Mistral 7B has 32 query heads and eight key and value heads, so four query heads share each pair, as in {doc}`qwen3.py <../nano-vllm/qwen3>`. FlashAttention handles this itself. xFormers can only do it in the forward direction. During training, Unsloth therefore repeats each key and value head four times before calling it in the run that is differentiated. In the earlier run, whose intermediate results are dropped, it passes the heads grouped. {doc}`The attention chapter <attention>` follows both.

### Leave the padding in

Suppose a second example with three tokens joins P's batch. It is padded to five, and the tokenizer adds the padding on the right.

`LlamaModel_fast_forward()` turns `attention_mask` into a four-dimensional mask, $(B,N)\longrightarrow(B,1,N,N)$, and passes it to every layer. Neither attention library uses it. For one example of 2,048 tokens it takes $2048\times2048\times2$ bytes, 8 MiB, and it is built on every step for nothing. FlashAttention is told only that attention is causal, and xFormers receives a causal mask with no knowledge of padding.

**Is it safe to ignore the padding?** Yes, when it is on the right. A real token only attends to positions before it, and the padding comes after. The padded positions do compute outputs, but their labels are $-100$, so they add nothing to the loss.

**What would go wrong with padding on the left?** The real tokens would come after the padding and attend to it. Their positions would also be wrong, because the kernel numbers the rows from zero. This is why `from_pretrained()` loads the tokenizer with `padding_side = "right"`.

**Can this version generate completions for two prompts of different lengths at once?** Not correctly. A batch of prompts has to end together, so that the first new token follows the last real one, and that means padding on the left. `generate()` sends an attention mask and the right positions for that, but this file drops the mask, and from the second new token on it replaces the positions with a plain count that includes the padding. On the small Llama, in 32 bits, a prompt of three tokens got the completion 83, 106, 79, 59 when it was run alone. Padded to five and run beside a longer prompt, it got 98, 51, 76, 64. The longer prompt, which had no padding, got the same completion both times. Nothing warned about it. With this version, generate one prompt at a time, or group prompts of equal length.

:::{admonition} Bug
:class: bug

**Wrong completions, with no warning.** They appear when prompts of different lengths run together.

**What goes wrong, and when.** To run as one batch, the shorter prompts are padded on the left, and `generate()` sends an attention mask that marks the padding. Unsloth accepts the mask and never uses it. The tokens of a shorter prompt then attend to the padding in front of them, and from the second new token on their positions count the padding too. On a small Llama, a three-token prompt got the completion 83, 106, 79, 59 alone and 98, 51, 76, 64 beside a five-token prompt. A prompt run alone isn't affected, nor is the longest prompt in a batch. Training with padding on the right isn't either.

**The lines at fault.** They are [lines 219–264](https://github.com/unslothai/unsloth/blob/808211931/unsloth/models/llama.py#L219-L264) and [lines 394–395](https://github.com/unslothai/unsloth/blob/808211931/unsloth/models/llama.py#L394-L395) of `models/llama.py`. `models/mistral.py` has the same two branches, on [lines 93–146](https://github.com/unslothai/unsloth/blob/808211931/unsloth/models/mistral.py#L93-L146).

```python
# LlamaAttention_fast_forward()
# One of these two branches always runs,
# and neither is given attention_mask.
if (not HAS_FLASH_ATTENTION):
    # ...
    A = xformers_attention(Q, K, V, attn_bias = causal_mask)
elif HAS_FLASH_ATTENTION:
    # ...
    A = flash_attn_func(Q, K, V, causal = True)
else:
    # ... the only call that takes the mask
    A = scaled_dot_product_attention(Q, K, V, attn_mask = attention_mask, is_causal = False)

# LlamaModel_fast_forward()
# With a cache, the caller's positions are
# replaced by a plain count.
if (past_key_values_length != 0):
    position_ids = torch.arange(
```

`LlamaAttention_fast_forward_inference()`, which handles each later token, has no argument for the mask at all ([lines 75–80](https://github.com/unslothai/unsloth/blob/808211931/unsloth/models/llama.py#L75-L80)).

**The fix.** Use the third branch when there is padding, give the mask to the one-token function, and keep the caller's positions.

```python
# LlamaAttention_fast_forward()
use_mask = attention_mask is not None and \
           (padding_mask is not None or kv_seq_len != q_len)
if (not use_mask) and (not HAS_FLASH_ATTENTION):
    # ...
elif (not use_mask) and HAS_FLASH_ATTENTION:
    # ...

# LlamaAttention_fast_forward_inference(),
# with attention_mask as a new argument.
# Just before the softmax:
if attention_mask is not None: A = A + attention_mask

# LlamaModel_fast_forward()
if (past_key_values_length != 0) and position_ids is None:
```

**How sure.** Sure that the completions are wrong. Unsloth's own code gave them on two small Llamas, where Transformers alone gave each prompt the same completion in a batch as by itself. With the fix, Unsloth's completions matched those of Transformers. This ran on a CPU, in 32 bits, with PyTorch's attention and the same causal mask in place of the two libraries, and not on a GPU. For Mistral the lines were read and not run. Calling it a bug is a judgement. Ignoring the mask is a deliberate shortcut for training, and the README of this version only shows training. But the model still accepts the mask, and nothing says that it is ignored. Unsloth started to change this on 29 January 2024, in a commit named "Fix inference attention mask".

Found by Claude.
:::

### Keep every example within the length limit

`from_pretrained()` stores the limit as `max_seq_length` on the model. For P that is the model's own 4096, not the 2048 of the script, as the table under [Load the frozen weights in 4 bits](#load-the-frozen-weights-in-4-bits) shows. **What happens to an example that is longer?** `LlamaModel_fast_forward()` prints a warning and cuts the input. Take a limit of 8 and an example of 12 tokens.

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

That is enough for one forward pass without labels, which returns 8 rows of logits. It isn't enough for `generate()`, which also passes a position for each of the 12 tokens. Nothing cuts those. The RoPE tables are read for 8 rows and then asked for row 8 to row 11, and the lookup fails with `index 8 is out of bounds for dimension 0 with size 8`.

In training it isn't enough either, because nothing cuts the labels. The logits have 8 rows and the labels have 12. The loss function checks that the two agree and stops with an `AssertionError` that has no message. All three cases were run on the small Llama.

The trainer is expected to truncate the examples first, and `SFTTrainer` has its own `max_seq_length` setting for this. In TRL 0.7.4, if it isn't given, it is the smaller of 1024 and the tokenizer's limit. So with P's script as it stands, examples are cut at 1,024 tokens, not at 2,048 and not at the model's 4,096. A trainer that doesn't cut would train on an example of 3,000 tokens without a warning, because the model only looks at its own 4096.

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

**Why does it matter which one moves?** Hugging Face 4.36 first converts all the logits to 32 bits, then calls `.contiguous()` on the shortened tensor. With two or more examples in the batch that copies it, because dropping the last row of each example leaves a gap after it. With one example, like P, the remaining rows are still side by side in memory, and nothing is copied. Each of these tensors is twice the size of the 16-bit logits. The labels are five integers. Moving them leaves the logits as one unbroken 16-bit tensor, which {doc}`cross_entropy_loss.py <cross_entropy_loss>` can then overwrite with its own gradient.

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

**The embeddings are frozen. Why does Unsloth make their output require a gradient?** `prepare_model_for_kbit_training()`, in {doc}`_utils.py <_utils>`, called `model.enable_input_require_grads()`. It registers a hook that sets `requires_grad` on the output of the embedding layer, although no gradient is ever needed there.

The reason lies in `checkpoint()`. With `use_reentrant=True`, it looks only at its inputs to decide whether the layer's output needs a gradient, and it can't see the adapters inside the layer. With a frozen embedding, the first layer's input wouldn't require one. Its output wouldn't either, and that output is the input of the next layer. So the same would happen in all 32 layers, and the loss at the end wouldn't require a gradient. With the hook removed, the small Llama's loss had no gradient to offer, and `loss.backward()` stopped with `element 0 of tensors does not require grad and does not have a grad_fn`. Nothing trains, not just the first layer.

:::{admonition} Mix-up
:class: mixup

**First version:** Without the hook, the first layer's output wouldn't require a gradient, and the adapters in that layer would never be trained.

**Corrected:** No adapter in any layer would be trained, and the backward pass would stop with an error.

**The trap:** The first half is true, so the sentence looks finished. It stopped at the first layer's output without asking what consumes it next.
:::

With checkpointing switched off, PyTorch records the operations inside the layers and finds the adapters by itself. The same run without the hook then gave every adapter a gradient.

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

:::{admonition} Bug
:class: bug

**Wrong logits, with no warning.** They appear when several new tokens join a cache at once.

**What goes wrong, and when.** Suppose three tokens are in the cache and two more arrive together, as they do when the next message of a chat is added to a cache that was kept. xFormers now gets two queries and five keys, and its causal mask counts from the first key. The token at position 3 sees only key 0, and the token at position 4 sees only keys 0 and 1. They should see four keys and five. On a small Llama, the logits were off by up to 0.374, when the largest was 0.511. If the model has fewer key heads than query heads, it stops with a shape error instead. A `generate()` call that starts with an empty cache isn't affected, because it processes the whole prompt first and then one token at a time.

**The lines at fault.** They are [line 179](https://github.com/unslothai/unsloth/blob/808211931/unsloth/models/llama.py#L179), [line 229](https://github.com/unslothai/unsloth/blob/808211931/unsloth/models/llama.py#L229) and [line 242](https://github.com/unslothai/unsloth/blob/808211931/unsloth/models/llama.py#L242) of `models/llama.py`, all in `LlamaAttention_fast_forward()`.

```python
# Only a single new token goes to the function
# written for the cache.
if use_cache and past_key_value is not None and q_len == 1:
# ...

# K holds the cache as well by now, so its
# length is kv_seq_len and not q_len.
K = K  .view(bsz, q_len, n_kv_heads,        1, head_dim)
# ...

# A lower triangle that starts at the first key.
A = xformers_attention(Q, K, V, attn_bias = causal_mask)
```

**The fix.** When there are more keys than queries, use the third branch of the function, which takes the full mask. There, the shared heads have to be repeated with the length that includes the cache.

```python
use_mask = attention_mask is not None and \
           (padding_mask is not None or kv_seq_len != q_len)
if (not use_mask) and (not HAS_FLASH_ATTENTION):
    # ...
elif (not use_mask) and HAS_FLASH_ATTENTION:
    # ...
else:
    if n_groups != 1:
        K = K[:, :, None, :, :].expand(bsz, n_kv_heads, n_groups, kv_seq_len, head_dim)
        V = V[:, :, None, :, :].expand(bsz, n_kv_heads, n_groups, kv_seq_len, head_dim)
        K = K.reshape(bsz, n_heads, kv_seq_len, head_dim)
        V = V.reshape(bsz, n_heads, kv_seq_len, head_dim)
```

**How sure.** Sure for xFormers. The wrong logits and the shape error both came from Unsloth's own code. With the fix, the two steps agreed with one pass over all five tokens to within $2\times10^{-7}$, on both models. This ran on a CPU, in 32 bits, with PyTorch's attention and xFormers' own mask in place of its kernel, and not on a GPU. If the `flash_attn` package is installed, its version decides. From 2.1 on, its causal mask counts from the last key, which is right here as long as there is no padding. That was read in its source and not run.

Found by Claude.
:::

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

With the model in place, {doc}`_utils.py <_utils>` shows the helpers this file imports, and {doc}`utils.py <utils>` explains what happens each time one of its 4-bit weights is used.
