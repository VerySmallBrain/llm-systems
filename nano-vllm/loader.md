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
llm = LLM(model_path, tensor_parallel_size=4)
```

```python
class LLM(LLMEngine):
    pass
```

Inside the inherited engine constructor, `self` is the new `LLM` instance and `model` is the path supplied by the caller.

```python
# LLMEngine.__init__()

config = Config(model, **config_kwargs)
self.model_runner = ModelRunner(config, 0, self.events)
```

Inside the runner’s constructor, `self` now refers to the new `ModelRunner` instance.

```python
# ModelRunner.__init__()

hf_config = config.hf_config
self.model = Qwen3ForCausalLM(hf_config)
load_model(self.model, config.model)
```

**Inheritance.** `LLM` is a class defined when Python executes `llm.py`, normally during import. Calling `LLM(model_path, tensor_parallel_size=4)` creates an instance and runs the inherited `LLMEngine.__init__()`. The instance already exists as `self` inside the constructor, while the external assignment to `llm` awaits its completion.

**Nested construction.** The engine passes the path to `Config` as its first argument and `tensor_parallel_size=4` through `**config_kwargs`. It starts worker processes for ranks 1 to 3. The excerpt follows the runner on rank 0. Python evaluates the right-hand side of `self.model_runner = ModelRunner(...)` first. The new runner receives its own `self` and constructs the entire Qwen model using `config.hf_config`. Once the Qwen constructor returns, the runner attaches the completed model as `self.model` and calls `load_model` with that model and the checkpoint path `config.model`.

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

## Construct parameters and associate loading methods

:::{admonition} Question
:class: question

How does model construction allocate the appropriate local weights and associate each nn.Parameter with the correct linear-layer loading method, even though the parameter itself has no inheritance relationship with the linear layer?
:::

### Trace the construction of a named parameter

Starting from the `Qwen3ForCausalLM` instance received as `model`, we can follow its child attributes down to a particular parameter.

How does a name like `model.layers.0.mlp.gate_up_proj.weight` arise? Follow the assignments in {doc}`qwen3.py <qwen3>` down to the weight allocated in `linear.py`. Each excerpt comes from a separate constructor. After each assignment, follow the path from the completed model to the newly constructed object.

```python
# Qwen3ForCausalLM.__init__()

self.model = Qwen3Model(config)
```

The inner `Qwen3Model` is accessible as `model.model`.

```python
# Qwen3Model.__init__()

self.layers = nn.ModuleList([
    Qwen3DecoderLayer(config) for _ in range(config.num_hidden_layers)
])
```

The first of the 28 decoder layers is `model.model.layers[0]`.

```python
# Qwen3DecoderLayer.__init__()

self.mlp = Qwen3MLP(
    hidden_size=config.hidden_size,
    intermediate_size=config.intermediate_size,
    hidden_act=config.hidden_act,
)
```

Its MLP is `model.model.layers[0].mlp`.

```python
# Qwen3MLP.__init__()

self.gate_up_proj = MergedColumnParallelLinear(
    hidden_size,
    [intermediate_size] * 2,
    bias=False,
)
```

The resulting projection is `model.model.layers[0].mlp.gate_up_proj`. The inherited constructor now initialises this same `MergedColumnParallelLinear` instance.

```python
# LinearBase.__init__()

self.weight = nn.Parameter(torch.empty(output_size, input_size))
```

The parameter is accessible as `model.model.layers[0].mlp.gate_up_proj.weight`.

In `model.model`, the first `model` is the loader’s local variable. The second is the child module registered by `self.model = Qwen3Model(config)`. PyTorch registers each child module and parameter under its attribute name. `ModuleList` registers the first decoder layer under the string `"0"`, which explains why `layers[0]` appears as `layers.0` in the path.

Joining those registered names below the root gives the name that `model.get_parameter` accepts.

```text
model.layers.0.mlp.gate_up_proj.weight
```

Each child constructor receives its own instance as `self`. Once `Qwen3MLP` constructs `gate_up_proj`, the inherited constructors all work on that one layer. This is why `ColumnParallelLinear` and `LinearBase` contribute no extra components to the path.

The attention module constructs its packed projection in the same way.

```python
# Qwen3Attention.__init__()

self.qkv_proj = QKVParallelLinear(
    hidden_size,
    self.head_dim,
    self.total_num_heads,
    self.total_num_kv_heads,
    bias=qkv_bias,
)
```

The corresponding attention projection is `model.model.layers[0].self_attn.qkv_proj`.

### Trace the inherited constructors

Both packed projection classes inherit directly from `ColumnParallelLinear`, which inherits from `LinearBase`. `LinearBase` inherits directly from `nn.Module`.

```text
nn.Module
└── LinearBase
    └── ColumnParallelLinear
        ├── MergedColumnParallelLinear
        └── QKVParallelLinear
```

Consider Qwen3-0.6B with four tensor-parallel ranks. The gate/up constructor receives input_size = 1024 and output_sizes = \[3072, 3072\].

```python
# MergedColumnParallelLinear.__init__()

self.output_sizes = output_sizes
super().__init__(input_size, sum(output_sizes), bias)
```

The constructor retains the list as an instance attribute and passes input_size = 1024 and output_size = 6144 to ColumnParallelLinear.

```python
# ColumnParallelLinear.__init__()

tp_size = dist.get_world_size()
super().__init__(input_size, divide(output_size, tp_size), bias, 0)
```

The intermediate constructor divides the output size by four, passing input_size = 1024, output_size = 1536, bias = False and tp_dim = 0 to LinearBase. Here tp_size is a temporary local variable, not an instance attribute.

```python
# LinearBase.__init__()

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
# QKVParallelLinear.__init__()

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

### Attach the overridden loading method to the parameter

**Why attach `weight_loader` to `self.weight` when the method is already accessible through `self`?**

Return to the `MergedColumnParallelLinear` instance in the first decoder layer. The generic checkpoint loader will receive the registered name of a parameter. A call to `model.get_parameter()` gives it the parameter itself. How can the loader also recover the method defined on the enclosing layer?

#### Where does `param` originate?

```python
# LinearBase.__init__()

self.weight = nn.Parameter(
    torch.empty(output_size, input_size)
)

self.weight.weight_loader = self.weight_loader
```

The first statement creates an `nn.Parameter` containing an uninitialised tensor of shape `(1536, 1024)`. Assigning this parameter to `self.weight` registers it on the linear layer under the name `weight`.

At this point, the parameter that the checkpoint loader will subsequently refer to as `param` already exists.

To see this, follow the corresponding attribute of the constructed model.

```python
layer = model.model.layers[0].mlp.gate_up_proj
param = layer.weight
```

Here, `layer` refers to the `MergedColumnParallelLinear` instance, while `param` refers to the `nn.Parameter` created inside its inherited constructor.

During checkpoint loading, the same parameter is retrieved through its registered name.

```python
param = model.get_parameter(
    "model.layers.0.mlp.gate_up_proj.weight"
)
```

This is equivalent to accessing the parameter directly.

```python
param = model.model.layers[0].mlp.gate_up_proj.weight
```

Both expressions retrieve the original Python object created during construction. No additional parameter or weight matrix is allocated.

#### Where does `weight_loader` come from?

Return to the second statement in the constructor.

```python
self.weight.weight_loader = self.weight_loader
```

Substituting `layer` for `self` gives the equivalent assignment.

```python
layer.weight.weight_loader = layer.weight_loader
```

Since `param` refers to `layer.weight`, we can write the same assignment as follows.

```python
param.weight_loader = layer.weight_loader
```

We can further separate the retrieval of the method from its assignment to the parameter.

```python
param = layer.weight
method = layer.weight_loader
param.weight_loader = method
```

These are equivalent ways of reading the original constructor statement. The constructor performs the attachment once.

**Inheritance and method overriding.** When Python evaluates `layer.weight_loader`, it looks up the method using the concrete class of `layer`. Although the original assignment occurs inside `LinearBase.__init__()`, `self` continues to refer to the `MergedColumnParallelLinear` instance being constructed. Python therefore selects the overridden implementation of `weight_loader()` defined by `MergedColumnParallelLinear`.

For the attention projection, the same statement inside `LinearBase.__init__()` selects `QKVParallelLinear.weight_loader()`. Both classes override the implementation defined by `ColumnParallelLinear`.

**Bound methods as first-class objects.** Evaluating `layer.weight_loader` without parentheses retrieves a bound method. A bound method combines the underlying function with a reference to the particular instance through which it was accessed.

Like other Python objects, a bound method can be assigned to a variable, stored as an attribute of another object and invoked later. When it is eventually invoked, Python automatically supplies the retained layer instance as `self`.

**Dynamic attribute assignment.** The final statement creates a custom attribute named `weight_loader` on the existing `nn.Parameter` and assigns the bound method to it. The parameter remains an instance of `nn.Parameter`, which inherits from `torch.Tensor`. Storing the method on the parameter preserves its original binding to the layer.

The identical attribute names on either side of the original assignment are a naming convention. The constructor could equally well use a different name for the new attribute.

```python
self.weight.loading_function = self.weight_loader
```

The checkpoint loader would then retrieve `param.loading_function`. We can isolate these three Python mechanisms using ordinary classes.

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

assert param.loading_function.__self__ is layer

param.loading_function()
```

The example prints the following line.

```text
Merged loader: MergedLinear
```

Although `MergedLinear` inherits its constructor from `Linear`, the expression `self.weight_loader` retrieves the overridden method defined by `MergedLinear`. Observe that `Parameter` is an entirely empty class. The inherited constructor dynamically attaches the bound method to its instance through `loading_function`.

The first part of the output, `Merged loader`, identifies the overridden implementation that Python selected. The second, `MergedLinear`, identifies the class of the instance supplied as `self`.

The assertion establishes something stronger. The retained instance is the very same object originally assigned to `layer`.

**Consequently, retrieving the method through the parameter also gives us indirect access to the original linear-layer instance and all of its instance attributes.**

In Nano-vLLM this is how the loading method can access `self.tp_rank`, `self.tp_size`, `self.tp_dim` and `self.output_sizes`. We can now follow the checkpoint loader as it retrieves the parameter by name and invokes the attached method.

## Populate parameters from checkpoint weights

:::{admonition} Question
:class: question

Given a constructed model containing allocated parameters and their associated loading methods, how does the generic checkpoint loader identify the destination parameter and invoke the appropriate loading method without explicitly knowing its linear-layer class?
:::

### Retrieve individual checkpoint weights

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

| weight_name                            | Tensor shape   |
|----------------------------------------|----------------|
| model.embed_tokens.weight              | (151936, 1024) |
| model.layers.0.self_attn.q_proj.weight | (2048, 1024)   |
| model.layers.0.self_attn.k_proj.weight | (1024, 1024)   |
| model.layers.0.self_attn.v_proj.weight | (1024, 1024)   |
| model.layers.0.self_attn.o_proj.weight | (1024, 2048)   |
| model.layers.0.mlp.gate_proj.weight    | (3072, 1024)   |
| model.layers.0.mlp.up_proj.weight      | (3072, 1024)   |
| model.layers.0.mlp.down_proj.weight    | (1024, 3072)   |
| model.layers.0.input_layernorm.weight  | (1024,)        |

Follow the gate projection from the first decoder layer.

```python
weight_name = "model.layers.0.mlp.gate_proj.weight"
loaded_weight = f.get_tensor(weight_name)
```

The call returns the pretrained gate tensor of shape (3072, 1024) on CPU. The bound loading method receives this global tensor and selects the portion required by the current rank. Checkpoint file organisation is independent of tensor parallelism. The next step is to identify the destination parameter.

### Resolve checkpoint names to internal parameters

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

### Retrieve and invoke the bound loading method

The gate projection mapped to `gate_up_proj.weight` with `shard_id = 0`. Now follow the other entry, `up_proj.weight`, through the call. It resolves to the same parameter with `shard_id = 1`. We will follow rank 2 of the four tensor-parallel ranks so that we can distinguish the projection identifier from the rank.

```python
weight_name = "model.layers.0.mlp.up_proj.weight"
param_name = "model.layers.0.mlp.gate_up_proj.weight"
shard_id = 1
```

Returning to Qwen, let `layer` again denote `model.model.layers[0].mlp.gate_up_proj`. The original name identifies the pretrained up projection in the checkpoint. The mapped name identifies the packed parameter in the model. The checkpoint loader can now retrieve the parameter and invoke its associated method.

```python
param = model.get_parameter(param_name)
weight_loader = getattr(param, "weight_loader")
weight_loader(param, f.get_tensor(weight_name), shard_id)
```

The call to `getattr()` is equivalent to reading `param.weight_loader` directly. Recall that the constructor performed the equivalent of `param.weight_loader = layer.weight_loader`. Consequently, retrieving the attribute through `param` returns the method originally bound to `layer`.

The selected method in `MergedColumnParallelLinear` has the following signature.

```python
def weight_loader(
    self,
    param: nn.Parameter,
    loaded_weight: torch.Tensor,
    loaded_shard_id: int,
):
    ...
```

The definition names four arguments, although the checkpoint loader supplies only three explicitly. The third explicit argument, `shard_id`, becomes `loaded_shard_id` inside the method. Python supplies the original linear-layer instance as `self`. We can make this implicit argument visible by calling the function through its class.

```python
MergedColumnParallelLinear.weight_loader(
    layer,
    layer.weight,
    f.get_tensor("model.layers.0.mlp.up_proj.weight"),
    1,
)
```

The first argument identifies the linear layer. The second identifies its destination parameter. The third supplies the pretrained checkpoint tensor of shape `(3072, 1024)`, and the fourth identifies the up projection within the packed parameter.

#### Why must `param` be supplied explicitly?

Since the loading method already has access to the original linear-layer instance through `self`, could it simply retrieve `self.weight.data` directly?

For the gate/up projection considered here, this would indeed be possible. However, recall the more general constructor defined by `LinearBase`.

```python
# LinearBase.__init__()

self.weight = nn.Parameter(
    torch.empty(output_size, input_size)
)

self.weight.weight_loader = self.weight_loader

if bias:
    self.bias = nn.Parameter(torch.empty(output_size))
    self.bias.weight_loader = self.weight_loader
else:
    self.register_parameter("bias", None)
```

When bias is enabled, the constructor creates two distinct parameters. Both carry a loading method bound to the same linear-layer instance.

```python
layer.weight.weight_loader = layer.weight_loader
layer.bias.weight_loader = layer.weight_loader
```

The layer has access to both `self.weight` and `self.bias`. The remaining question is which of these two parameters the checkpoint loader currently intends to populate.

Suppose we removed `param` from the method signature. One possible alternative implementation would use a flag to identify the destination.

```python
def weight_loader(self, loaded_weight, shard_id, is_bias):
    if is_bias:
        param_data = self.bias.data
    else:
        param_data = self.weight.data

    ...
```

The caller would need to communicate which destination to select, and the loading method would need to distinguish between the two.

However, the checkpoint loader has already resolved that destination through the registered parameter name.

```python
param = model.get_parameter(param_name)
```

For a registered name ending in `.weight`, this retrieves the layer’s weight.

```python
param = layer.weight
```

For the corresponding name ending in `.bias` on a layer with bias enabled, it retrieves the bias.

```python
param = layer.bias
```

Passing the retrieved parameter directly allows the same loading method to begin with the same statement for either destination.

```python
def weight_loader(self, param, loaded_weight, loaded_shard_id):
    param_data = param.data
    ...
```

**The destination has already been selected by the checkpoint loader. There is no need to select it again inside the loading method.**

The linear-layer instance supplies the tensor-parallel configuration required to determine how the checkpoint tensor should be partitioned. The parameter supplies the destination into which those values should be copied.

Qwen3’s gate/up projection uses `bias=False`. The bias example illustrates the general interface provided by `LinearBase`. A specialised loader may still need to handle a one-dimensional bias differently when partitioning its values.

#### How does the loading method retain access to the original linear layer?

The plain Python example showed how a bound method can retain its original instance. Where does that reference enter the calculation for the up projection? Consider again the three operations performed by the checkpoint loader.

```python
param = model.get_parameter(param_name)
weight_loader = getattr(param, "weight_loader")
weight_loader(param, loaded_weight, shard_id)
```

Here `loaded_weight` denotes the tensor returned by `f.get_tensor(weight_name)`. The loader never explicitly retrieves the `MergedColumnParallelLinear` instance. Recall the original assignment.

```python
self.weight.weight_loader = self.weight_loader
```

The bound method’s `__self__` attribute identifies the exact layer on which the method was originally retrieved.

```python
layer = model.model.layers[0].mlp.gate_up_proj
param = layer.weight
method = param.weight_loader

assert method.__self__ is layer
```

Consequently, the following expressions retrieve the attributes established throughout the constructor chain.

```python
method.__self__.tp_rank
method.__self__.tp_size
method.__self__.tp_dim
method.__self__.output_sizes
method.__self__.weight
method.__self__.bias
```

On rank 2, `LinearBase` recorded `tp_rank = 2`, `tp_size = 4` and `tp_dim = 0`. The original `MergedColumnParallelLinear` constructor recorded `output_sizes = [3072, 3072]`. When the method is invoked, Python supplies this same instance as `self`, so the implementation can access these attributes directly.

```python
shard_offset = sum(self.output_sizes[:loaded_shard_id]) // self.tp_size
shard_size = self.output_sizes[loaded_shard_id] // self.tp_size
```

The parameter itself has never been assigned `tp_rank`, `tp_size`, `tp_dim` or `output_sizes`. These attributes remain on the original linear layer.

**Retrieving a single parameter therefore gives the checkpoint loader access to both the destination tensor and, through its bound method, the original module containing all the information required to populate it.**

### Copy the checkpoint values into the original parameter

**How does the loading method determine which rows to copy?**

Return to the up projection on rank 2. Follow the local variables `param_data` and `loaded_weight` through `MergedColumnParallelLinear.weight_loader()`.

```python
def weight_loader(
    self,
    param: nn.Parameter,
    loaded_weight: torch.Tensor,
    loaded_shard_id: int,
):
    param_data = param.data
    shard_offset = sum(self.output_sizes[:loaded_shard_id]) // self.tp_size
    shard_size = self.output_sizes[loaded_shard_id] // self.tp_size
    param_data = param_data.narrow(self.tp_dim, shard_offset, shard_size)
    loaded_weight = loaded_weight.chunk(self.tp_size, self.tp_dim)[self.tp_rank]
    param_data.copy_(loaded_weight)
```

Recall that `MergedColumnParallelLinear` passed the combined output size of 6,144 to `ColumnParallelLinear`. Dividing by four produced a local output size of 1,536. `LinearBase` therefore allocated `self.weight = nn.Parameter(torch.empty(1536, 1024))` on each rank.

**Each rank constructs its own local-sized weight from the outset.** The call to `model.get_parameter(param_name)` returned this very parameter. The first statement, `param_data = param.data`, retrieves a tensor sharing the parameter’s storage without copying any values.

For contiguous memory, a useful C++ analogy is `std::span`, a non-owning view represented conceptually by a pointer and an element count. PyTorch tensor views additionally describe multidimensional shape, strides and storage offset.

The local packed parameter contains 1,536 rows. The gate projection occupies the first 768. For the up projection, `loaded_shard_id = 1`, so `self.output_sizes[:1]` contains the single preceding width, `[3072]`.

```python
shard_offset = sum([3072]) // 4
shard_size = 3072 // 4
```

Both expressions evaluate to 768. The first gives the starting row and the second the number of rows to write.

On the destination side, `narrow(0, 768, 768)` selects local rows `[768, 1536)`. In a flat contiguous view of the same matrix, the corresponding operation would be `span = span.subspan(768 * 1024, 768 * 1024)`. The first argument skips the gate rows. The second selects the 768 rows belonging to the up projection.

**The local variable now refers to a smaller view, while `param` still refers to the original `(1536, 1024)` parameter. Selecting the view has written no values.**

On the source side, `loaded_weight` initially refers to the CPU checkpoint tensor of shape `(3072, 1024)`. The expression `chunk(4, 0)[2]` selects rows `[1536, 2304)`. The selected source and destination views both have shape `(768, 1024)`.

**`param_data.copy_(loaded_weight)` is where the pretrained values enter the model.** It transfers the selected CPU values into the existing GPU allocation, analogous to `std::copy` into the destination span. Because the destination view shares storage with `gate_up_proj.weight`, the copy updates the corresponding rows of the original parameter in place. `QKVParallelLinear.weight_loader` likewise selects a destination view and ends with `param_data.copy_(loaded_weight)`.

### Load successive projections into the same parameter

:::{admonition} Question
:class: question

Where is the second projection loaded when the packed weight loader has no loop over projections?
:::

The `break` in the packed branch exits the inner search through `packed_modules_mapping` as soon as the match has been handled. The outer `weight_name` loop continues over the checkpoint tensors. The gate and up calls we have followed occur in separate iterations of that outer loop. Each resolves to the same allocated `gate_up_proj.weight` with its own projection identifier.

```python
# Effective calls from separate iterations of the checkpoint loop
# Single-file example, shown together for clarity.
weight_loader(param, f.get_tensor("model.layers.0.mlp.gate_proj.weight"), 0)
weight_loader(param, f.get_tensor("model.layers.0.mlp.up_proj.weight"), 1)
```

Both invocations use the bound method of the same layer and explicitly pass the same destination parameter. The gate call writes rows `[0, 768)`, and the up call writes rows `[768, 1536)`. Either can run first because the destination intervals are independent. The `shard_id` selects the projection within the packed weight, while `self.tp_rank` selects the current rank’s portion of each source tensor.

The QKV mapping follows the same mechanism through three checkpoint entries with identifiers `"q"`, `"k"` and `"v"`. The detailed tensor-parallel index calculations are explained in {doc}`linear.py <linear>`. The specialised method above completes the trace from allocation to in-place copying.

### Load parameters without packed mappings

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
