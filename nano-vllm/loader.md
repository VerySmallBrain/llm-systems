# loader.py: checkpoint parameter loading

:::{admonition} Overview
:class: overview

- The model allocates each GPU's share of the weights first. Loading then copies pretrained values into that storage.
- Each parameter carries the loading method of the layer that owns it.
- A name mapping sends separate checkpoint projections to the right part of a packed weight.
:::

Source file: [utils/loader.py](https://github.com/GeeeekExplorer/nano-vllm/blob/main/nanovllm/utils/loader.py).

The model constructors allocate parameters in their internal, potentially tensor-parallel representation. The checkpoint instead stores pretrained tensors under their original names. This file reconciles the two representations and populates the allocated parameters before inference.

## Trace model construction from the LLM entry point

:::{admonition} Question
:class: question

How does `llm = LLM(model_path, tensor_parallel_size=4)` reach `load_model` when the call never mentions `ModelRunner`?
:::

Starting from the inference script, follow these excerpts from `llm.py`, `llm_engine.py` and `model_runner.py`. Each comes from a separate file, with unrelated setup omitted.

```python
# Inference script
llm = LLM(model_path, tensor_parallel_size=4)

# llm.py
class LLM(LLMEngine):
    pass

# llm_engine.py — LLMEngine.__init__
# self is the new LLM instance, model is model_path
config = Config(model, **config_kwargs)
self.model_runner = ModelRunner(config, 0, self.events)

# model_runner.py — ModelRunner.__init__
# self is the new ModelRunner instance
hf_config = config.hf_config
self.model = Qwen3ForCausalLM(hf_config)
load_model(self.model, config.model)
```

**Inheritance.** `LLM` is a class defined when Python executes `llm.py`, normally during import. Calling `LLM(model_path, tensor_parallel_size=4)` creates an instance and runs the inherited `LLMEngine.__init__()`. The instance already exists as `self` inside the constructor, while the external assignment to `llm` awaits its completion.

**Nested construction.** The engine's argument `model` holds the path supplied by the caller. The engine passes the path to `Config` as its first argument and `tensor_parallel_size=4` through `**config_kwargs`. It starts worker processes for ranks 1 to 3. The excerpt follows the runner on rank 0. Python evaluates the right-hand side of `self.model_runner = ModelRunner(...)` first. The new runner receives its own `self` and constructs the entire Qwen model using `config.hf_config`. Once the Qwen constructor returns, the runner attaches the completed model as `self.model` and calls `load_model` with that model and the checkpoint path `config.model`.

**By the time `load_model` runs, the Qwen model and all of its parameters have been constructed.** The enclosing `ModelRunner` and `LLM` constructors are still executing. After both complete, the very same Qwen instance can be reached as `llm.model_runner.model`. Within `load_model(model, path)`, the local argument `model` already refers directly to that instance.

## Source code and implementation

```python
import os
from glob import glob
import torch
from torch import nn
from safetensors import safe_open

def default_weight_loader(param: nn.Parameter, loaded_weight: torch.Tensor):
    param.data.copy_(loaded_weight)

def load_model(model: nn.Module, path: str):
    packed_modules_mapping = getattr(model, "packed_modules_mapping", {})
    for file in glob(os.path.join(path, "*.safetensors")):
        with safe_open(file, "pt", "cpu") as f:
            for weight_name in f.keys():
                for k in packed_modules_mapping:
                    if k in weight_name:
                        v, shard_id = packed_modules_mapping[k]
                        param_name = weight_name.replace(k, v)
                        param = model.get_parameter(param_name)
                        weight_loader = getattr(param, "weight_loader")
                        weight_loader(param, f.get_tensor(weight_name), shard_id)
                        break
                else:
                    param = model.get_parameter(weight_name)
                    weight_loader = getattr(param, "weight_loader", default_weight_loader)
                    weight_loader(param, f.get_tensor(weight_name))
```

### Construct parameters and associate loading methods

:::{admonition} Question
:class: question

How does model construction allocate the appropriate local weights and associate each nn.Parameter with the correct linear-layer loading method, even though the parameter itself has no inheritance relationship with the linear layer?
:::

#### Trace the construction of a named parameter

Starting from the `Qwen3ForCausalLM` instance received as `model`, we can follow its child attributes down to a particular parameter.

How does a name like `model.layers.0.mlp.gate_up_proj.weight` arise? Follow the assignments in {doc}`qwen3.py <qwen3>` down to the weight allocated in `linear.py`. Each excerpt comes from a separate constructor. The comments show how to reach each object from the completed model.

```python
# Qwen3ForCausalLM.__init__
self.model = Qwen3Model(config)
# model.model

# Qwen3Model.__init__
self.layers = nn.ModuleList([
    Qwen3DecoderLayer(config) for _ in range(config.num_hidden_layers)
])
# model.model.layers[0]

# Qwen3DecoderLayer.__init__
self.mlp = Qwen3MLP(
    hidden_size=config.hidden_size,
    intermediate_size=config.intermediate_size,
    hidden_act=config.hidden_act,
)
# model.model.layers[0].mlp

# Qwen3MLP.__init__
self.gate_up_proj = MergedColumnParallelLinear(
    hidden_size,
    [intermediate_size] * 2,
    bias=False,
)
# model.model.layers[0].mlp.gate_up_proj

# LinearBase.__init__ on the MergedColumnParallelLinear instance
self.weight = nn.Parameter(torch.empty(output_size, input_size))
# model.model.layers[0].mlp.gate_up_proj.weight
```

In `model.model`, the first `model` is the loader’s local variable. The second is the child module registered by `self.model = Qwen3Model(config)`. PyTorch registers each child module and parameter under its attribute name. `ModuleList` registers the first decoder layer under the string `"0"`, which explains why `layers[0]` appears as `layers.0` in the path.

Joining those registered names below the root gives the name that `model.get_parameter` accepts.

```text
model.layers.0.mlp.gate_up_proj.weight
```

Each child constructor receives its own instance as `self`. Once `Qwen3MLP` constructs `gate_up_proj`, the inherited constructors all work on that one layer. This is why `ColumnParallelLinear` and `LinearBase` contribute no extra components to the path.

The attention module constructs its packed projection in the same way.

```python
# Qwen3Attention.__init__
self.qkv_proj = QKVParallelLinear(
    hidden_size,
    self.head_dim,
    self.total_num_heads,
    self.total_num_kv_heads,
    bias=qkv_bias,
)
# model.model.layers[0].self_attn.qkv_proj
```

#### Trace the inherited constructors

Both packed projection classes inherit directly from `ColumnParallelLinear`, which inherits from `LinearBase`. `LinearBase` inherits directly from `nn.Module`.

```text
nn.Module
└── LinearBase
    └── ColumnParallelLinear
        ├── MergedColumnParallelLinear
        └── QKVParallelLinear
```

Consider Qwen3-0.6B with four tensor-parallel ranks. The gate/up constructor receives input_size = 1024 and output_sizes = [3072, 3072].

```python
# MergedColumnParallelLinear.__init__ (excerpt)
self.output_sizes = output_sizes
super().__init__(input_size, sum(output_sizes), bias)
```

The constructor retains the list as an instance attribute and passes input_size = 1024 and output_size = 6144 to ColumnParallelLinear.

```python
# ColumnParallelLinear.__init__ (excerpt)
tp_size = dist.get_world_size()
super().__init__(input_size, divide(output_size, tp_size), bias, 0)
```

The intermediate constructor divides the output size by four, passing input_size = 1024, output_size = 1536, bias = False and tp_dim = 0 to LinearBase. Here tp_size is a temporary local variable, not an instance attribute.

```python
# LinearBase.__init__ (excerpt)
super().__init__()
self.tp_dim = tp_dim
self.tp_rank = dist.get_rank()
self.tp_size = dist.get_world_size()
self.weight = nn.Parameter(torch.empty(output_size, input_size))
self.weight.weight_loader = self.weight_loader
if bias:
    self.bias = nn.Parameter(torch.empty(output_size))
    self.bias.weight_loader = self.weight_loader
else:
    self.register_parameter("bias", None)
```

LinearBase records the tensor-parallel configuration, then creates an `nn.Parameter` containing an uninitialised tensor of shape (1536, 1024) using `torch.empty()` and attaches the loading method bound to the concrete subclass instance. The tensor is not necessarily zero-filled; the pretrained values are copied into this existing parameter later by `loader.py`. Bias is a parameter when enabled; otherwise it is registered as None.

For QKVParallelLinear, the first constructor instead records the attention-specific dimensions:

```python
# QKVParallelLinear.__init__ (excerpt)
tp_size = dist.get_world_size()
total_num_kv_heads = total_num_kv_heads or total_num_heads
self.head_size = head_size
self.num_heads = divide(total_num_heads, tp_size)
self.num_kv_heads = divide(total_num_kv_heads, tp_size)
output_size = (total_num_heads + 2 * total_num_kv_heads) * self.head_size
super().__init__(hidden_size, output_size, bias)
```

With Qwen3-0.6B's 16 query heads, eight KV heads and head size 128, this passes global output_size = 4096 and input_size = 1024 to ColumnParallelLinear. The latter passes local output_size = 1024 to LinearBase, which allocates a weight of shape (1024, 1024).

**All constructors operate on the same concrete linear-layer instance.** Each call to `super().__init__()` continues initialising that original instance. There are no separate parent-class instances between which fields need to be propagated. The temporary `input_size` and `output_size` arguments are local to the constructors, and their final values remain represented by `self.weight.shape`. For the gate/up projection, `self.output_sizes` is retained as `[3072, 3072]`, while the local weight has shape `(1536, 1024)`.

The temporary `tp_size` in the intermediate constructors and the persistent `self.tp_size` in `LinearBase` have the same value under normal execution. The former is needed to calculate local dimensions before the base constructor runs. **LinearBase centralises the persistent attribute so every subclass receives it, even when a subclass does not need the world size during its own constructor.** For example, `ReplicatedLinear` passes its dimensions directly to `LinearBase` without first retrieving the world size.

#### Attach the overridden loading method to the parameter

**Why attach `weight_loader` to `self.weight` when the method is already accessible through `self`?**

During model construction, `self` refers to the linear-layer instance, and `self.weight` is its `nn.Parameter`. The layer's loading method is already accessible through `self.weight_loader`.

However, during checkpoint loading, `model.get_parameter(name)` retrieves only the `nn.Parameter`, not its enclosing linear layer. The loader could retrieve the enclosing module separately, but Nano-vLLM instead attaches the bound loading method to the parameter during construction.

This allows the generic loader to retrieve both the destination tensor and its specialised loading procedure through the same object. The method remains bound to the original linear-layer instance and can therefore access its tensor-parallel configuration.

```python
self.weight = nn.Parameter(torch.empty(output_size, input_size))
self.weight.weight_loader = self.weight_loader
```

Both occurrences of `self` in the second statement refer to the same concrete linear-layer instance, even though the assignment takes place inside `LinearBase.__init__()`. The distinction between the parameter and the layer becomes clearer if we expand the assignment into three equivalent statements.

```python
param = self.weight
method = self.weight_loader
param.weight_loader = method
```

Here `param` refers to the `nn.Parameter` created by `LinearBase.__init__()`. It is a tensor subclass registered on the module under the name `weight`.

**Inheritance and method overriding.** When Python evaluates `self.weight_loader`, it looks up the method on the concrete class of `self`. For the gate/up projection, this is `MergedColumnParallelLinear.weight_loader`; for the QKV projection, it is `QKVParallelLinear.weight_loader`. Both override the implementation in `ColumnParallelLinear`. The method is already defined on the class and requires no separate initialisation in the constructor.

**Bound methods as first-class objects.** Evaluating `self.weight_loader` retrieves a method already bound to the concrete layer. For example, when constructing `QKVParallelLinear`, `self` inside `LinearBase.__init__()` is still the original `QKVParallelLinear` instance. The selected method retains a reference to that instance, which Python will automatically supply as `self` when the method is eventually called. There are no parentheses in the assignment, so the method is stored for later invocation.

**Dynamic attribute assignment.** The final statement attaches that bound method to the `nn.Parameter` as a new custom attribute. The inherited constructor performs the assignment, while the parameter itself inherits from `torch.Tensor`. Storing the method on the parameter preserves its original binding to the linear layer. For example, the two attribute names could differ. `self.weight.loading_function = self.weight_loader` would work if the loader subsequently retrieved `param.loading_function`.

For the gate/up projection, the three objects can now be traced from the constructed model.

```python
gate_up_proj = model.model.layers[0].mlp.gate_up_proj
param = gate_up_proj.weight
method = param.weight_loader
```

Here `gate_up_proj` is the `MergedColumnParallelLinear` instance and `param` is its `nn.Parameter`. The bound method retains that layer as `method.__self__`.

**Through that reference, the method can access all instance attributes established throughout the constructor chain, including `self.tp_dim`, `self.tp_rank`, `self.tp_size`, `self.weight`, `self.bias`, and the subclass-specific attributes `self.output_sizes` (MergedColumnParallelLinear) or `self.head_size`, `self.num_heads` and `self.num_kv_heads` (QKVParallelLinear). The local output and input sizes are available through `self.weight.shape`.** These attributes remain on the linear-layer instance. The parameter carries the bound method, giving it access to the layer's configuration without duplicating that configuration on the parameter.

A minimal Python example shows the same behaviour without PyTorch.

```python
class Parameter:
    pass

class Linear:
    def __init__(self):
        self.weight = Parameter()
        self.weight.loading_function = self.weight_loader

    def weight_loader(self):
        print(type(self).__name__)

class MergedLinear(Linear):
    def weight_loader(self):
        print("Merged loader:", type(self).__name__)

layer = MergedLinear()
param = layer.weight
param.loading_function()  # Merged loader: MergedLinear
```

The inherited constructor attaches the overridden method to an otherwise empty Parameter instance. Calling it through the parameter still supplies the original MergedLinear instance as self.

### Populate parameters from checkpoint weights

:::{admonition} Question
:class: question

Given a constructed model containing allocated parameters and their associated loading methods, how does the generic checkpoint loader identify the destination parameter and invoke the appropriate loading method without explicitly knowing its linear-layer class?
:::

#### Retrieve individual checkpoint weights

```python
for file in glob(os.path.join(path, "*.safetensors")):
    with safe_open(file, "pt", "cpu") as f:
        for weight_name in f.keys():
```

The `path` argument received from `ModelRunner` is the model’s checkpoint directory, whose representative contents for Qwen3-0.6B are shown below.

```text
Qwen3-0.6B/
    model.safetensors
    config.json
    tokenizer.json
    tokenizer_config.json
    ...
```

The outer loop uses `glob` to select the safetensors files. For each file, `safe_open(file, "pt", "cpu")` opens its contents through the PyTorch interface on CPU. The inner loop visits the individual tensor names returned by `f.keys()`. **A safetensors file contains a collection of named tensors.** For example, the Qwen3-0.6B checkpoint contains the following names and global shapes.

| weight_name | Tensor shape |
| --- | --- |
| model.embed_tokens.weight | (151936, 1024) |
| model.layers.0.self_attn.q_proj.weight | (2048, 1024) |
| model.layers.0.self_attn.k_proj.weight | (1024, 1024) |
| model.layers.0.self_attn.v_proj.weight | (1024, 1024) |
| model.layers.0.self_attn.o_proj.weight | (1024, 2048) |
| model.layers.0.mlp.gate_proj.weight | (3072, 1024) |
| model.layers.0.mlp.up_proj.weight | (3072, 1024) |
| model.layers.0.mlp.down_proj.weight | (1024, 3072) |
| model.layers.0.input_layernorm.weight | (1024,) |

Follow the gate projection from the first decoder layer.

```python
weight_name = "model.layers.0.mlp.gate_proj.weight"
loaded_weight = f.get_tensor(weight_name)
```

The call returns the pretrained gate tensor of shape (3072, 1024) on CPU. The bound loading method receives this global tensor and selects the portion required by the current rank. Checkpoint file organisation is independent of tensor parallelism. The next step is to identify the destination parameter.

#### Resolve checkpoint names to internal parameters

```python
packed_modules_mapping = getattr(model, "packed_modules_mapping", {})
```

The mapping is defined by the model, rather than hard-coded into the generic checkpoint loader. If the model has no mapping, getattr returns an empty dictionary.

The relevant declaration in {doc}`qwen3.py <qwen3>` is:

```python
packed_modules_mapping = {
    "q_proj": ("qkv_proj", "q"),
    "k_proj": ("qkv_proj", "k"),
    "v_proj": ("qkv_proj", "v"),
    "gate_proj": ("gate_up_proj", 0),
    "up_proj": ("gate_up_proj", 1),
}
```

Each entry identifies an external projection name, the corresponding internal packed projection name and the projection's identifier within that packed parameter.

```python
for k in packed_modules_mapping:
    if k in weight_name:
        v, shard_id = packed_modules_mapping[k]
        param_name = weight_name.replace(k, v)
        param = model.get_parameter(param_name)
```

Continue with the gate tensor from decoder layer zero. The loop iterates over the dictionary keys, and `k in weight_name` checks whether a key occurs as a substring anywhere in the checkpoint name. The matching key here is `"gate_proj"`.

```python
weight_name = "model.layers.0.mlp.gate_proj.weight"
k = "gate_proj"
v, shard_id = packed_modules_mapping[k]  # ("gate_up_proj", 0)
param_name = weight_name.replace(k, v)
# "model.layers.0.mlp.gate_up_proj.weight"

param = model.get_parameter(param_name)
gate_up_proj = model.model.layers[0].mlp.gate_up_proj
assert param is gate_up_proj.weight
```

The dictionary value is a pair, which Python unpacks into `v = "gate_up_proj"` and `shard_id = 0`. Replacing the matching substring produces a new string without changing `weight_name`. The original name is still needed to retrieve the checkpoint tensor, and the mapped name identifies its destination. **Both names already end in `.weight`.**

`model.get_parameter(param_name)` follows the registered path through its final `weight` component. Consequently, `param` is the very `nn.Parameter` allocated in `LinearBase.__init__()` and stored as `gate_up_proj.weight`. Its attached loading method can be retrieved directly as `param.weight_loader`.

#### Retrieve and invoke the bound loading method

```python
weight_loader = getattr(param, "weight_loader")
weight_loader(param, f.get_tensor(weight_name), shard_id)
break
```

`getattr(param, "weight_loader")` retrieves the bound method stored on `param` during construction. It is equivalent to reading `param.weight_loader`. The second line invokes the method, passing `param`, the checkpoint tensor and `shard_id`. The equivalent call below makes the implicit `self` argument explicit.

```python
MergedColumnParallelLinear.weight_loader(
    gate_up_proj,               # self
    param,                      # param
    f.get_tensor(weight_name),  # loaded_weight
    0,                          # loaded_shard_id
)
```

Python supplies `gate_up_proj` automatically in the original call. The other arguments match by position, which is why `shard_id` in `loader.py` becomes `loaded_shard_id` in `linear.py`.

**Why pass `param` when the method already knows the layer?** The binding identifies the layer whose partitioning rules apply. The explicit argument selects the destination. Here `param is self.weight`. A layer with a bias can attach the same method to `self.bias` and pass that parameter instead.

#### Copy the checkpoint values into the original parameter

The gate call enters `MergedColumnParallelLinear.weight_loader` in `linear.py`. Follow the two local names `param_data` and `loaded_weight` to the final line.

```python
def weight_loader(self, param: nn.Parameter, loaded_weight: torch.Tensor, loaded_shard_id: int):
    param_data = param.data
    shard_offset = sum(self.output_sizes[:loaded_shard_id]) // self.tp_size
    shard_size = self.output_sizes[loaded_shard_id] // self.tp_size
    param_data = param_data.narrow(self.tp_dim, shard_offset, shard_size)
    loaded_weight = loaded_weight.chunk(self.tp_size, self.tp_dim)[self.tp_rank]
    param_data.copy_(loaded_weight)
```

Recall how the destination parameter was constructed. `MergedColumnParallelLinear` passed the combined output size of 6144 to `ColumnParallelLinear`, which evaluated `divide(output_size, tp_size)` to obtain 1536 with four ranks. `LinearBase` therefore allocated `self.weight = nn.Parameter(torch.empty(1536, 1024))` on each rank. **Each rank constructs its own local-sized weight from the outset. The pretrained values have yet to be selected from the checkpoint and copied into that allocation.**

The earlier call to `model.get_parameter(param_name)` returned this very parameter. Consequently, `param_data = param.data` retrieves a tensor sharing its local `(1536, 1024)` storage without copying any values. The local variable `param_data` refers to this tensor, whose metadata describes the region of memory it accesses. For contiguous memory, a useful C++ analogy is `std::span` (introduced in C++20), a non-owning view represented conceptually by a pointer and an element count. PyTorch tensor views additionally describe multidimensional shape, strides and storage offset.

For the gate projection, `narrow()` returns a view of the first 768 rows of that same storage. Reassigning `param_data` to this smaller tensor view is analogous to `span = span.subspan(0, 768 * 1024)` in C++. **The local variable now refers to a smaller view, while `param` still refers to the original `(1536, 1024)` parameter and its values have yet to be changed.**

On the source side, `loaded_weight` initially refers to the checkpoint tensor of shape `(3072, 1024)`. After `chunk(...)[self.tp_rank]` it refers to this rank’s `(768, 1024)` portion.

**`param_data.copy_(loaded_weight)` is where the pretrained values enter the model.** This performs an in-place elementwise copy, analogous to `std::copy` into the destination span. Because that destination view shares storage with `gate_up_proj.weight`, writing into it updates the corresponding rows of the original parameter without replacing the parameter object. `QKVParallelLinear.weight_loader` likewise selects a destination view and ends with `param_data.copy_(loaded_weight)`.

#### Load successive projections into the same parameter

:::{admonition} Question
:class: question

Where is the second projection loaded when the packed weight loader has no loop over projections?
:::

The `break` in the packed branch exits the inner search through `packed_modules_mapping` as soon as the match has been handled. The outer `weight_name` loop continues over the checkpoint tensors. When it subsequently encounters `up_proj.weight`, the mapping resolves to the same allocated `gate_up_proj.weight`, this time with `shard_id = 1`.

```python
# Effective calls from separate iterations of the checkpoint loop
# Single-file example, shown together for clarity.
weight_loader(param, f.get_tensor("model.layers.0.mlp.gate_proj.weight"), 0)
weight_loader(param, f.get_tensor("model.layers.0.mlp.up_proj.weight"), 1)
```

Both invocations use the bound method of the same layer and explicitly pass the same destination parameter. The gate call writes rows `[0, 768)`, and the up call writes rows `[768, 1536)`. Either can run first because the destination intervals are independent. The `shard_id` selects the projection within the packed weight, while `self.tp_rank` selects the current rank’s portion of each source tensor.

The QKV mapping follows the same mechanism through three checkpoint entries with identifiers `"q"`, `"k"` and `"v"`. The detailed tensor-parallel index calculations are explained in {doc}`linear.py <linear>`. The specialised method above completes the trace from allocation to in-place copying.

#### Load parameters without packed mappings

```python
# Inside the weight_name loop (packed branch abbreviated)
for k in packed_modules_mapping:
    if k in weight_name:
        ...
        break
else:
    param = model.get_parameter(weight_name)
    weight_loader = getattr(param, "weight_loader", default_weight_loader)
    weight_loader(param, f.get_tensor(weight_name))
```

**This branch handles weights that require no semantic separation within a packed parameter. Their checkpoint names already identify their destination parameters, although the weights may still require tensor-parallel partitioning.**

The `else` belongs to the `for k` loop. Python executes it when the mapping search finishes without encountering `break`, including when the mapping dictionary is empty.

Consider `model.layers.0.mlp.down_proj.weight`. Recall that Qwen3MLP constructs the down projection using `RowParallelLinear(intermediate_size, hidden_size, bias=False)`. Its constructor calls `super().__init__(divide(input_size, tp_size), output_size, bias, 1)`, dividing the input size of 3072 by four to obtain 768 while retaining the output size of 1024. `LinearBase` therefore allocates `self.weight = nn.Parameter(torch.empty(1024, 768))` on each rank and attaches the bound `RowParallelLinear.weight_loader`. As with the packed gate/up projection, the local-sized allocation already exists when loading begins.

The original checkpoint name identifies this single projection, so `model.get_parameter(weight_name)` returns its existing `nn.Parameter` directly. The call to `getattr(param, "weight_loader", default_weight_loader)` uses Python's optional third argument. Given `getattr(object, attribute_name, default)`, Python returns the named attribute if it exists and the supplied default otherwise. Without the default argument, a missing attribute raises `AttributeError`. Both the bound method and the default function can be retrieved without invoking them.

For `down_proj.weight`, the retrieved method is the bound `RowParallelLinear.weight_loader`. Its `param.data` already shares the local `(1024, 768)` allocation. The method selects this rank’s portion of the global `(1024, 3072)` checkpoint tensor using `narrow()` along `self.tp_dim = 1`, then copies those values into the existing parameter. **The destination is a single projection, so no projection identifier (`shard_id`) is needed.**

An unpartitioned parameter such as `model.layers.0.input_layernorm.weight` also requires no packed mapping. If the retrieved parameter has no custom `weight_loader` attribute, `getattr` returns the function `default_weight_loader` supplied as its third argument. The subsequent `weight_loader(param, f.get_tensor(weight_name))` statement then calls this function.

```python
def default_weight_loader(param: nn.Parameter, loaded_weight: torch.Tensor):
    param.data.copy_(loaded_weight)
```

The default function assumes the checkpoint tensor is compatible with the destination and copies its values directly into the allocated storage. Thus both paths use the original checkpoint name, and the chosen loading method determines whether tensor-parallel partitioning is necessary.

**The checkpoint loader resolves parameter names and dispatches loading functions.** Each function determines how the checkpoint tensor is represented in the local parameter. Construction, checkpoint loading and forward computation remain separate stages.
