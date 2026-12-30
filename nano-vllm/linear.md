# linear.py: tensor-parallel linear transformations

:::{admonition} Overview
:class: overview

- Column parallelism gives each GPU some of the output features. Row parallelism gives each GPU part of every output, then sums.
- Pairing the two avoids gathering features in between, so only one all-reduce is needed.
- Query, key and value projections are packed into one multiplication, as are gate and up.
:::

Source file: [layers/linear.py](https://github.com/GeeeekExplorer/nano-vllm/blob/main/nanovllm/layers/linear.py).

## Model parameters and mathematical objective

For Qwen3-0.6B, the hidden dimension is 1024, the MLP intermediate dimension is 3072, and there are 16 query heads and eight key and value heads of dimension 128.

## Distribute a linear transformation

:::{admonition} Question
:class: question

How can a linear transformation be distributed across multiple GPUs without changing its mathematical result?
:::

Consider Qwen3-0.6B processing 100 tokens across four GPUs. The query projection maps 1024 hidden features to 2048 query features:

$$
\underbrace{X}_{100\times1024}\underbrace{W_Q^\top}_{1024\times2048}=\underbrace{Q}_{100\times2048}
$$

**Naming convention:** column and row parallelism refer to the columns and rows of the effective weight matrix $W^\top$ in $XW^\top$, not the stored PyTorch weight $W$. Column parallelism therefore splits stored weights along dimension 0; row parallelism splits them along dimension 1.

### 1.1 Column parallelism — partition the output feature space

Split the columns of the transposed query weight into four blocks:

$$
W_Q^\top=[W_{Q,0}^\top\mid W_{Q,1}^\top\mid W_{Q,2}^\top\mid W_{Q,3}^\top]
$$

Each GPU receives all 1024 hidden features of every token, but stores only a quarter of the query projection weights.

$$
\underbrace{X}_{100\times1024}\underbrace{W_{Q,r}^\top}_{1024\times512}=\underbrace{Q_r}_{100\times512}
$$

GPU 0 produces query features 0–511 (heads 0–3); GPU 1 produces features 512–1023 (heads 4–7); GPU 2 produces features 1024–1535 (heads 8–11); GPU 3 produces features 1536–2047 (heads 12–15).

$$
Q=[Q_0\mid Q_1\mid Q_2\mid Q_3]
$$

Each local output contains complete feature values. Concatenation would reconstruct the full query, but is unnecessary because attention can operate on local heads. The key and value projections similarly produce 256 features (two heads) each per GPU. QKVParallelLinear packs these local projections into one multiplication.

### 1.2 Row parallelism — partition the input feature space

The column-parallel QKV projection and local attention produce four separate attention outputs $A_r$, each of shape $(100,512)$. The full attention output would have shape $(100,2048)$. Each GPU flattens its four local attention heads:

$$
(100,4,128)\longrightarrow(100,512)
$$

The output projection maps these 2048 features back into the 1024-dimensional residual space. Its effective weight has shape $(2048,1024)$, partitioned along its rows to match the existing attention feature partitions:

$$
O=
\underbrace{[A_0\mid A_1\mid A_2\mid A_3]}_{100\times2048}
\underbrace{\begin{bmatrix}W_{O,0}^\top\\W_{O,1}^\top\\W_{O,2}^\top\\W_{O,3}^\top\end{bmatrix}}_{2048\times1024}
$$

Each GPU computes:

$$
\underbrace{A_r}_{100\times512}\underbrace{W_{O,r}^\top}_{512\times1024}=\underbrace{O_r}_{100\times1024}
$$

$$
O=O_0+O_1+O_2+O_3
$$

No intermediate concatenation is necessary. The row-parallel projection consumes the already partitioned output of attention, and the final all-reduce reconstructs the residual representation on every GPU.

The two operations partition different learned weight matrices, in complementary directions.

**Distinguish feature partitioning from partial feature construction.**

Column parallelism produces complete values for a subset of output features; row parallelism produces partial values for every output feature. Reconstruction requires concatenation in the former case and summation in the latter.

### 1.3 General mathematical formulation

Let $N$ denote the number of tokens, $P$ the tensor-parallel world size and $r$ the GPU rank.

A linear transformation maps an input feature space into an output feature space:

$$
X\in\mathbb R^{N\times d_{\mathrm{in}}},\quad W\in\mathbb R^{d_{\mathrm{out}}\times d_{\mathrm{in}}}
$$

$$
Y=XW^\top+b
$$

Tensor parallelism distributes the weight matrix and computation across GPUs while preserving the mathematical result.

**Column parallelism**

Partition the weight matrix along its output feature dimension:

$$
W=\begin{bmatrix}W^{(0)}\\\vdots\\W^{(P-1)}\end{bmatrix},\qquad W^{(r)}\in\mathbb R^{(d_{\mathrm{out}}/P)\times d_{\mathrm{in}}}
$$

Each GPU receives the complete input but constructs only its assigned output features:

$$
Y^{(r)}=X(W^{(r)})^\top+b^{(r)}
$$

$$
(N,d_{\mathrm{in}})\longrightarrow(N,d_{\mathrm{out}}/P)
$$

The complete result is the concatenation of local outputs:

$$
Y=\operatorname{Concat}(Y^{(0)},\ldots,Y^{(P-1)})
$$

**Abstraction:** Each GPU constructs a different subset of the output feature space from the complete input feature space. Column parallelism refers to columns of the effective transformation matrix $W^\top$, corresponding to rows of PyTorch's stored weight $W$.

**Row parallelism**

Partition the input feature dimension of both the weight and activation:

$$
W=[W^{(0)}\mid\cdots\mid W^{(P-1)}],\quad X=[X^{(0)}\mid\cdots\mid X^{(P-1)}]
$$

$$
W^{(r)}\in\mathbb R^{d_{\mathrm{out}}\times(d_{\mathrm{in}}/P)}
$$

Each GPU computes a partial contribution:

$$
Y_{\mathrm{part}}^{(r)}=X^{(r)}(W^{(r)})^\top
$$

$$
(N,d_{\mathrm{in}}/P)\longrightarrow(N,d_{\mathrm{out}})
$$

Expanding the original matrix multiplication:

$$
Y=XW^\top+b=\sum_{r=0}^{P-1}X^{(r)}(W^{(r)})^\top+b
$$

**Abstraction:** Each GPU constructs a partial contribution to every output feature from a subset of the input feature space.

For Qwen attention, when $P$ divides both head counts, the local flattening and output projection are:

$$
(N,16/P,128)\longrightarrow(N,2048/P)\longrightarrow(N,1024)
$$

The final all-reduce sums partial contributions.

### 1.4 Preserve feature partitioning across consecutive operations

The gated MLP uses the same complementary projections as attention. Qwen3-0.6B specifies an intermediate dimension of 3072; the gate and up weights each expand the 1024-dimensional hidden space:

$$
\underbrace{X}_{N\times1024}\underbrace{W_g^\top}_{1024\times3072}=G,\qquad
\underbrace{X}_{N\times1024}\underbrace{W_u^\top}_{1024\times3072}=U
$$

Column parallelism gives each rank corresponding gate and up features:

$$
G^{(r)}=X(W_g^{(r)})^\top,\qquad U^{(r)}=X(W_u^{(r)})^\top
$$

Both local outputs have shape $(N,3072/P)$, or $(N,768)$ for four GPUs. Unlike attention, which preserves partitions through independent local head computations, the MLP preserves them because its activation is elementwise:

$$
Z^{(r)}=\operatorname{SiLU}(G^{(r)})\odot U^{(r)}
$$

The local intermediate representation retains shape $(N,3072/P)$. The down projection has effective global weight shape $(3072,1024)$ and consumes these partitions directly:

$$
\underbrace{Z^{(r)}}_{N\times3072/P}\underbrace{(W_d^{(r)})^\top}_{3072/P\times1024}=\underbrace{Y_{\mathrm{part}}^{(r)}}_{N\times1024}
$$

$$
Y=\sum_{r=0}^{P-1}Y_{\mathrm{part}}^{(r)}
$$

No intermediate all-gather is necessary; only the final all-reduce reconstructs the complete residual-space features.

## Pack independent feature projections

:::{admonition} Question
:class: question

How can multiple independent feature projections be packed into a single distributed matrix multiplication while preserving their semantic boundaries?
:::

### 2.1 Merge independent projections

Gate and up projections share the same input. Stack their weights:

$$
W_{gu}=\begin{bmatrix}W_g\\W_u\end{bmatrix}
$$

$$
XW_{gu}^\top=[G\mid U]
$$

$$
(N,1024)\longrightarrow(N,6144)
$$

Packing combines independent projections into one matrix multiplication without introducing mathematical interaction between them.

### 2.2 Preserve projection boundaries under partitioning

Partitioning the entire packed matrix into contiguous shards can separate corresponding gate and up features. Instead, partition each projection independently before packing.

**Partition each weight matrix independently**

$$
W_g=\begin{bmatrix}W_g^{(0)}\\\vdots\\W_g^{(P-1)}\end{bmatrix},\qquad
W_u=\begin{bmatrix}W_u^{(0)}\\\vdots\\W_u^{(P-1)}\end{bmatrix}
$$

$$
W_g^{(r)},W_u^{(r)}\in\mathbb R^{(3072/P)\times1024}
$$

**Pack corresponding partitions on each GPU**

$$
W_{gu}^{(r)}=\underbrace{\begin{bmatrix}W_g^{(r)}\\W_u^{(r)}\end{bmatrix}}_{(6144/P)\times1024}
$$

**Perform the local projection and split the output**

$$
\underbrace{X}_{N\times1024}\underbrace{(W_{gu}^{(r)})^\top}_{1024\times(6144/P)}=[G^{(r)}\mid U^{(r)}]
$$

Splitting the local output recovers two corresponding feature partitions, each of shape $(N,3072/P)$, for the elementwise gated activation.

### 2.3 Pack query, key and value projections

The global projection weights have shapes:

$$
W_Q\in\mathbb R^{2048\times1024},\qquad W_K,W_V\in\mathbb R^{1024\times1024}
$$

Their conceptual global packed matrix is:

$$
W_{QKV}=\begin{bmatrix}W_Q\\W_K\\W_V\end{bmatrix}\in\mathbb R^{4096\times1024}
$$

**Partition each projection independently**

For $P$ dividing both head counts, partition the rows of each stored weight matrix independently:

$$
W_Q^{(r)}\in\mathbb R^{(2048/P)\times1024}
$$

$$
W_K^{(r)},W_V^{(r)}\in\mathbb R^{(1024/P)\times1024}
$$

**Pack corresponding partitions on each GPU**

$$
W_{QKV}^{(r)}=\underbrace{\begin{bmatrix}W_Q^{(r)}\\W_K^{(r)}\\W_V^{(r)}\end{bmatrix}}_{(4096/P)\times1024}
$$

**Perform the local projection and split the output**

$$
\underbrace{X}_{N\times1024}\underbrace{(W_{QKV}^{(r)})^\top}_{1024\times(4096/P)}=[Q^{(r)}\mid K^{(r)}\mid V^{(r)}]
$$

The local output is split into query, key and value features of respective dimensions $2048/P$, $1024/P$ and $1024/P$. Unlike gate–up packing, the projection boundaries are unequal.

Both constructions follow the same sequence: partition weights independently, pack by rank, multiply, then split the output.

## Source code and implementation

```python
import torch
from torch import nn
import torch.nn.functional as F
import torch.distributed as dist

def divide(numerator, denominator):
    assert numerator % denominator == 0
    return numerator // denominator

class LinearBase(nn.Module):
    def __init__(
        self,
        input_size: int,
        output_size: int,
        bias: bool = False,
        tp_dim: int | None = None,
    ):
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
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

class ReplicatedLinear(LinearBase):

    def __init__(
        self,
        input_size: int,
        output_size: int,
        bias: bool = False,
    ):
        super().__init__(input_size, output_size, bias)

    def weight_loader(self, param: nn.Parameter, loaded_weight: torch.Tensor):
        param.data.copy_(loaded_weight)
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x, self.weight, self.bias)

class ColumnParallelLinear(LinearBase):

    def __init__(
        self,
        input_size: int,
        output_size: int,
        bias: bool = False,
    ):
        tp_size = dist.get_world_size()
        super().__init__(input_size, divide(output_size, tp_size), bias, 0)
    def weight_loader(self, param: nn.Parameter, loaded_weight: torch.Tensor):
        param_data = param.data
        shard_size = param_data.size(self.tp_dim)
        start_idx = self.tp_rank * shard_size
        loaded_weight = loaded_weight.narrow(self.tp_dim, start_idx, shard_size)
        param_data.copy_(loaded_weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x, self.weight, self.bias)

class MergedColumnParallelLinear(ColumnParallelLinear):
    def __init__(
        self,
        input_size: int,
        output_sizes: list[int],
        bias: bool = False,
    ):
        self.output_sizes = output_sizes
        super().__init__(input_size, sum(output_sizes), bias)
    def weight_loader(self, param: nn.Parameter, loaded_weight: torch.Tensor, loaded_shard_id: int):
        param_data = param.data
        shard_offset = sum(self.output_sizes[:loaded_shard_id]) // self.tp_size
        shard_size = self.output_sizes[loaded_shard_id] // self.tp_size
        param_data = param_data.narrow(self.tp_dim, shard_offset, shard_size)
        loaded_weight = loaded_weight.chunk(self.tp_size, self.tp_dim)[self.tp_rank]
        param_data.copy_(loaded_weight)

class QKVParallelLinear(ColumnParallelLinear):
    def __init__(
        self,
        hidden_size: int,
        head_size: int,
        total_num_heads: int,
        total_num_kv_heads: int | None = None,
        bias: bool = False,
    ):
        tp_size = dist.get_world_size()
        total_num_kv_heads = total_num_kv_heads or total_num_heads
        self.head_size = head_size
        self.num_heads = divide(total_num_heads, tp_size)
        self.num_kv_heads = divide(total_num_kv_heads, tp_size)
        output_size = (total_num_heads + 2 * total_num_kv_heads) * self.head_size
        super().__init__(hidden_size, output_size, bias)
    def weight_loader(self, param: nn.Parameter, loaded_weight: torch.Tensor, loaded_shard_id: str):
        param_data = param.data
        assert loaded_shard_id in ["q", "k", "v"]
        if loaded_shard_id == "q":
            shard_size = self.num_heads * self.head_size
            shard_offset = 0
        elif loaded_shard_id == "k":
            shard_size = self.num_kv_heads * self.head_size
            shard_offset = self.num_heads * self.head_size
        else:
            shard_size = self.num_kv_heads * self.head_size
            shard_offset = self.num_heads * self.head_size + self.num_kv_heads * self.head_size
        param_data = param_data.narrow(self.tp_dim, shard_offset, shard_size)
        loaded_weight = loaded_weight.chunk(self.tp_size, self.tp_dim)[self.tp_rank]
        param_data.copy_(loaded_weight)

class RowParallelLinear(LinearBase):

    def __init__(
        self,
        input_size: int,
        output_size: int,
        bias: bool = False,
    ):
        tp_size = dist.get_world_size()
        super().__init__(divide(input_size, tp_size), output_size, bias, 1)
    def weight_loader(self, param: nn.Parameter, loaded_weight: torch.Tensor):
        param_data = param.data
        if param_data.ndim == 1:
            param_data.copy_(loaded_weight)
            return
        shard_size = param_data.size(self.tp_dim)
        start_idx = self.tp_rank * shard_size
        loaded_weight = loaded_weight.narrow(self.tp_dim, start_idx, shard_size)
        param_data.copy_(loaded_weight)
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = F.linear(x, self.weight, self.bias if self.tp_rank == 0 else None)
        if self.tp_size > 1:
            dist.all_reduce(y)
        return y
```

[Complete upstream source — linear.py](https://raw.githubusercontent.com/GeeeekExplorer/nano-vllm/main/nanovllm/layers/linear.py)

### Distribute a linear transformation

:::{admonition} Question
:class: question

How can a linear transformation be distributed across multiple GPUs without changing its mathematical result?
:::

#### Class inheritance and parameter-specific loading

**Inheritance hierarchy**

```text
nn.Module
└── LinearBase
    ├── ReplicatedLinear
    ├── ColumnParallelLinear
    │   ├── MergedColumnParallelLinear
    │   └── QKVParallelLinear
    └── RowParallelLinear
```

The subclasses determine the local parameter dimensions; LinearBase centralises their allocation and associates each parameter with its checkpoint-loading function.

```python
class LinearBase(nn.Module):
    def __init__(
        self,
        input_size: int,
        output_size: int,
        bias: bool = False,
        tp_dim: int | None = None,
    ):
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

The subclass passes the local input and output dimensions to the parent constructor. LinearBase allocates storage using torch.empty, registers it through nn.Parameter and records the partition axis, rank and world size. If bias is enabled, it allocates and attaches a loading method to the bias parameter as well; otherwise it registers bias as None.

The assignment to `self.weight.weight_loader` runs inside the parent constructor, but `self` is still the subclass instance. A `QKVParallelLinear` weight therefore receives the QKV loading method, and a `MergedColumnParallelLinear` weight receives the merged one. The same line serves the replicated, ordinary column-parallel and row-parallel layers. {doc}`loader.py <loader>` explains how Python chooses the method.

**Each parameter therefore carries its own checkpoint-loading function.** The assignment stores the bound method without invoking it. Later, `loader.py` retrieves and invokes it without needing to know which subclass owns the parameter.

#### 1.1 Column parallelism — partition the output feature space

```python
# ColumnParallelLinear.__init__
tp_size = dist.get_world_size()
super().__init__(input_size, divide(output_size, tp_size), bias, 0)

# ColumnParallelLinear.forward
return F.linear(x, self.weight, self.bias)
```

The conceptual global PyTorch weight has shape $(d_{\mathrm{out}},d_{\mathrm{in}})$. LinearBase allocates only the local weight using the dimensions passed by the subclass. Axis 0 corresponds to output features; axis 1 corresponds to input features. Column parallelism partitions axis 0 of the stored weight, corresponding to columns of the effective matrix $W^\top$.

LinearBase obtains the current process rank r using `dist.get_rank()` and the number of processes P using `dist.get_world_size()`, both in the default process group. The helper `divide()` asserts exact divisibility before returning the integer quotient.

The constructor passes the reduced output size and partition axis 0 to LinearBase. The allocated weight is local, with shape $(d_{\mathrm{out}}/P,d_{\mathrm{in}})$. The forward pass calls `F.linear` with the complete input and local weight and bias; no communication occurs.

The ordinary column and row weight loaders use the allocated local parameter to determine the shard size:

```python
param_data = param.data
shard_size = param_data.size(self.tp_dim)
start_idx = self.tp_rank * shard_size
loaded_weight = loaded_weight.narrow(self.tp_dim, start_idx, shard_size)
param_data.copy_(loaded_weight)
```

For local shard size $s$ and rank $r$, narrow selects the global checkpoint interval $[rs,(r+1)s)$ along the partition axis; copy_ populates the local parameter. Column parallelism selects rows; row parallelism selects columns. Row-parallel bias is copied without partitioning.

#### 1.2 Row parallelism — partition the input feature space

```python
# RowParallelLinear.__init__
tp_size = dist.get_world_size()
super().__init__(divide(input_size, tp_size), output_size, bias, 1)

# RowParallelLinear.forward
y = F.linear(x, self.weight, self.bias if self.tp_rank == 0 else None)
if self.tp_size > 1:
    dist.all_reduce(y)
return y
```

The constructor passes the reduced input size and partition axis 1 to LinearBase. Axis 1 partitions input features of the stored weight, corresponding to rows of $W^\top$. The local weight has shape $(d_{\mathrm{out}},d_{\mathrm{in}}/P)$.

For Qwen's attention output projection across four GPUs, the conceptual global input and effective weight are:

$$
X\in\mathbb R^{N\times2048},\qquad W^\top\in\mathbb R^{2048\times1024}
$$

`F.linear` consumes the already partitioned input on each rank:

$$
\underbrace{X^{(r)}}_{N\times512}\underbrace{(W^{(r)})^\top}_{512\times1024}=\underbrace{Y_{\mathrm{part}}^{(r)}}_{N\times1024}
$$

Every process executes the same forward code independently. Each passes its own local tensor to `dist.all_reduce(y)`; the distributed backend matches collective calls across the process group in execution order, sums their contributions elementwise and overwrites each local tensor with the complete result. Before and after the reduction the shape is $(N,d_{\mathrm{out}})$; the meaning changes from partial contributions to complete output features.

If bias is enabled, the desired transformation is:

$$
Y=\sum_{r=0}^{P-1}X^{(r)}(W^{(r)})^\top+b
$$

Adding the bias on every rank before reduction would instead produce:

$$
\sum_{r=0}^{P-1}\left(X^{(r)}(W^{(r)})^\top+b\right)=\sum_{r=0}^{P-1}X^{(r)}(W^{(r)})^\top+Pb
$$

The condition `self.tp_rank == 0` therefore includes the bias only once:

$$
Y=\left(X^{(0)}(W^{(0)})^\top+b\right)+\sum_{r=1}^{P-1}X^{(r)}(W^{(r)})^\top
$$

Any single rank could add the bias; rank zero is simply the chosen convention. Qwen's output projection disables bias, but the implementation supports it for generality.

The composition of these projections in Qwen attention is explained in implementation Section 2.3, after QKV checkpoint packing.

#### Replicated linear transformations

```python
# ReplicatedLinear.weight_loader
param.data.copy_(loaded_weight)

# ReplicatedLinear.forward
return F.linear(x, self.weight, self.bias)
```

**Replication means storing the entire weight matrix on every GPU instead of partitioning it.** For a global stored weight of shape $(d_{\mathrm{out}},d_{\mathrm{in}})$, the weight stored on each GPU is:

- Replicated: $(d_{\mathrm{out}},d_{\mathrm{in}})$.
- Column-parallel: $(d_{\mathrm{out}}/P,d_{\mathrm{in}})$.
- Row-parallel: $(d_{\mathrm{out}},d_{\mathrm{in}}/P)$.

Every GPU stores identical complete weights in the replicated case. This is why the loader simply calls `copy_()`, without `chunk()`, `narrow()` or rank-dependent selection.

Each GPU independently computes the complete transformation:

$$
\underbrace{X}_{N\times d_{\mathrm{in}}}\underbrace{W^\top}_{d_{\mathrm{in}}\times d_{\mathrm{out}}}+b
$$

Given identical inputs, every GPU produces identical outputs. For sufficiently small projections, duplicating weights and computation can be preferable to partitioning and introducing communication. Tensor parallelism does not require every layer to be partitioned. ReplicatedLinear is a general-purpose class, not necessarily a projection used by Qwen3.

### Pack independent feature projections

:::{admonition} Question
:class: question

How can multiple independent feature projections be packed into a single distributed matrix multiplication while preserving their semantic boundaries?
:::

The rest of the chapter makes two complete passes through the code. The first follows gate and up, whose widths are equal. The second follows query, key and value, whose widths are not. Each pass allocates the packed weight, loads the separate projections into it, multiplies once, splits the result and ends with the row-parallel projection that consumes it.

#### 2.1–2.2 Merge independent projections and preserve their boundaries

```python
# MergedColumnParallelLinear.__init__
self.output_sizes = output_sizes
super().__init__(input_size, sum(output_sizes), bias)

# MergedColumnParallelLinear.weight_loader
param_data = param.data
shard_offset = sum(self.output_sizes[:loaded_shard_id]) // self.tp_size
shard_size = self.output_sizes[loaded_shard_id] // self.tp_size
param_data = param_data.narrow(self.tp_dim, shard_offset, shard_size)
loaded_weight = loaded_weight.chunk(self.tp_size, self.tp_dim)[self.tp_rank]
param_data.copy_(loaded_weight)
```

**Why subclass ColumnParallelLinear?**

Ordinary column parallelism and merged column parallelism prepare their weights differently, but perform the same forward computation.

An ordinary ColumnParallelLinear weight loader receives one global weight matrix, partitions it across GPUs and stores the partition belonging to the current rank. MergedColumnParallelLinear instead receives multiple independent global weights through separate loader invocations. It partitions each independently and packs the corresponding local partitions into a single weight matrix, preserving the boundaries between projections.

The ordinary weight loader does not know about these boundaries. The subclass therefore overrides the weight loader to introduce independent partitioning and local packing, while inheriting the parent's forward method:

```python
def forward(self, x):
    return F.linear(x, self.weight, self.bias)
```

Once the packed weight is prepared, the matrix multiplication is unchanged. The inherited method operates on the current subclass instance's weight, without needing to know that it contains multiple projections.

The constructor allocates the packed weight; the overridden weight_loader partitions and packs the individual checkpoint weights; the inherited forward method multiplies by the prepared weight. Partitioning and packing occur during model loading, not during every forward pass.

The following six steps explain this preparation using Qwen3's gate and up projections distributed across four GPUs.

**Step 1 — Allocate storage for both projections**

```python
self.output_sizes = output_sizes
super().__init__(input_size, sum(output_sizes), bias)
```

Each global projection has 3072 output features and 1024 input features. Thus `output_sizes = [3072, 3072]`. The parent receives a total output size of 6144 and divides it by four, allocating a stored weight of shape $(1536,1024)$ on each GPU. The first 768 rows are reserved for the local gate weight; the next 768 for the local up weight. Allocation does not yet populate these regions with checkpoint weights.

**Step 2 — Identify the projection being loaded**

```python
param_data = param.data
```

The destination `param_data` is the entire local packed weight, of shape $(1536,1024)$. The source `loaded_weight` is one individual global checkpoint weight, of shape $(3072,1024)$.

`loaded_shard_id` identifies the projection (0 for gate, 1 for up); `tp_rank` identifies the GPU. These are independent indices.

**Step 3 — Calculate where the projection belongs**

```python
shard_offset = sum(self.output_sizes[:loaded_shard_id]) // self.tp_size
shard_size = self.output_sizes[loaded_shard_id] // self.tp_size
```

The colon is the distinction between slicing and indexing. `output_sizes[:j]` returns a list of all sizes preceding index j, excluding j itself. `output_sizes[j]` returns the single size at index j.

For the gate projection (j = 0), the slice `output_sizes[:0]` is empty; its sum is zero. The offset is therefore 0, while the size is 3072 divided by four, or 768.

For the up projection (j = 1), `output_sizes[:1]` returns `[3072]`, whereas `output_sizes[1]` returns the integer 3072. The offset is 768 and the size is 768.

In general, for projection j of global output size $D_j$:

$$
o_j=\frac{\sum_{i<j}D_i}{P},\qquad s_j=\frac{D_j}{P}
$$

The offset counts the local rows occupied by preceding projections; the size counts the local rows required by the current projection. Integer division converts global output widths into local widths. Each projection must be evenly divisible by the world size. These offsets are identical across GPU ranks because every GPU uses the same internal packing arrangement.

**Step 4 — Select the destination region**

```python
param_data = param_data.narrow(self.tp_dim, shard_offset, shard_size)
```

Here `tp_dim = 0`, the row axis of the stored weight. For gate, `narrow(0, 0, 768)` selects rows 0–767; for up, `narrow(0, 768, 768)` selects rows 768–1535. In either case, the result is a view of shape $(768,1024)$ into the original local packed parameter. No weights have been copied yet.

**Step 5 — Select the source partition**

```python
loaded_weight = loaded_weight.chunk(self.tp_size, self.tp_dim)[self.tp_rank]
```

Unlike narrow, which selects a destination within local storage, chunk partitions the individual global checkpoint weight. It divides the 3072 rows into four chunks of 768 rows each. Indexing the resulting tuple with `tp_rank` selects the chunk belonging to the current GPU. For rank r, the selected rows begin at $768r$ and end immediately before $768(r+1)$. The selected source has shape $(768,1024)$.

**Step 6 — Populate the destination**

```python
param_data.copy_(loaded_weight)
```

Both source and destination now have shape $(768,1024)$. Because the destination is a view into the packed parameter, copying into it updates the corresponding rows of the original parameter. The loader is invoked separately for gate and up; after both calls, GPU r contains:

$$
W_{\mathrm{local}}^{(r)}=\begin{bmatrix}W_g^{(r)}\\W_u^{(r)}\end{bmatrix}\in\mathbb R^{1536\times1024}
$$

The complete global packed matrix is never constructed. Instead, each global projection is independently partitioned and its local shard copied into the appropriate destination region.

**From packed weights to packed computation**

With four GPUs, each GPU computes two 768-feature projections: one for gate and one for up. Rather than performing two separate matrix multiplications, the inherited ColumnParallelLinear forward pass performs one packed multiplication:

$$
\underbrace{X}_{N\times1024}\underbrace{[(W_g^{(r)})^\top\mid(W_u^{(r)})^\top]}_{1024\times1536}=\underbrace{[G^{(r)}\mid U^{(r)}]}_{N\times1536}
$$

The caller's gated activation splits the result into two tensors of shape $(N,768)$ and combines corresponding features:

$$
\underbrace{\operatorname{SiLU}(G^{(r)})}_{N\times768}\odot\underbrace{U^{(r)}}_{N\times768}=\underbrace{Z^{(r)}}_{N\times768}
$$

Each GPU computes a different quarter of the gate projection and the corresponding quarter of the up projection. No inter-GPU communication is required at this stage. Section 1.4 explains how this local activation is subsequently consumed by the row-parallel down projection.

#### 1.4 Preserve feature partitioning across consecutive operations

```python
self.gate_up_proj = MergedColumnParallelLinear(
    hidden_size,
    [intermediate_size] * 2,
    bias=False,
)
# ...
self.act_fn = SiluAndMul()

# Qwen3MLP.forward (first two operations)
gate_up = self.gate_up_proj(x)
x = self.act_fn(gate_up)
```

For four GPUs, the packed output has width 1536 and the activated output has width 768. Neither operation requires communication.

```python
self.down_proj = RowParallelLinear(
    intermediate_size,
    hidden_size,
    bias=False,
)

# Qwen3MLP.forward (final projection)
x = self.down_proj(x)
return x
```

The constructor receives the global intermediate size, but RowParallelLinear divides it internally. The global down-projection weight has shape $(1024,3072)$; each rank stores a partition of shape $(1024,3072/P)$. The local activation already has the required input width:

$$
\underbrace{Z^{(r)}}_{N\times(3072/P)}\underbrace{(W_d^{(r)})^\top}_{(3072/P)\times1024}=\underbrace{Y_{\mathrm{part}}^{(r)}}_{N\times1024}
$$

For four GPUs, the local multiplication is $(N,768)$ by $(768,1024)$. The internal all-reduce reconstructs the complete residual-space representation on every rank:

$$
Y=\sum_{r=0}^{P-1}Y_{\mathrm{part}}^{(r)}
$$

#### 2.3 Pack query, key and value projections

QKVParallelLinear uses the same independent partitioning and local packing mechanism as MergedColumnParallelLinear. The difference is that it packs three projections and calculates their boundaries from attention head counts rather than a list of output sizes. It overrides weight loading but inherits the same forward computation.

Consider Qwen3-0.6B with four GPUs and $N$ tokens.

**Step 1 — Allocate the packed weight**

```python
# QKVParallelLinear.__init__ (excerpt)
self.num_heads = divide(total_num_heads, tp_size)
self.num_kv_heads = divide(total_num_kv_heads, tp_size)
output_size = (total_num_heads + 2 * total_num_kv_heads) * self.head_size
super().__init__(hidden_size, output_size, bias)
```

Qwen3 has 16 query heads, eight key heads and eight value heads, each of dimension 128. The combined global output width is:

$$
(16+8+8)\times128=4096
$$

The parent constructor divides this width by four, allocating a stored weight of shape $(1024,1024)$ on each GPU. Each GPU is responsible for four query heads, two key heads and two value heads.

**Step 2 — Partition and pack the weights**

```python
# QKVParallelLinear.weight_loader (excerpt)
if loaded_shard_id == "q":
    shard_size = self.num_heads * self.head_size
    shard_offset = 0
elif loaded_shard_id == "k":
    shard_size = self.num_kv_heads * self.head_size
    shard_offset = self.num_heads * self.head_size
else:
    shard_size = self.num_kv_heads * self.head_size
    shard_offset = self.num_heads * self.head_size + self.num_kv_heads * self.head_size
```

The conditional branches identify the destination region for the current projection. The global query width is 2048; the global key and value widths are 1024 each. For four GPUs, the local query region occupies 512 rows starting at offset 0; the key region occupies 256 rows starting at offset 512; the value region occupies 256 rows starting at offset 768.

For general world size $P$, the destination offsets are:

$$
o_Q=0,\qquad o_K=2048/P,\qquad o_V=3072/P
$$

```python
param_data = param_data.narrow(self.tp_dim, shard_offset, shard_size)
loaded_weight = loaded_weight.chunk(self.tp_size, self.tp_dim)[self.tp_rank]
param_data.copy_(loaded_weight)
```

As in Section 2.1–2.2, narrow selects the destination, chunk and rank indexing select the source partition, and copy_ populates the destination. After three separate loader invocations, each GPU contains:

$$
W_{QKV}^{(r)}=\underbrace{\begin{bmatrix}W_Q^{(r)}\\W_K^{(r)}\\W_V^{(r)}\end{bmatrix}}_{1024\times1024}\quad\begin{matrix}512\times1024\\256\times1024\\256\times1024\end{matrix}
$$

The complete global packed matrix is never constructed.

Loading a projection uses two row ranges. The rank decides which rows of the global weight are read. The head counts decide where they are written. On rank 2 of four:

| Checkpoint weight | Global rows read | Local rows written |
| --- | --- | --- |
| `q_proj` | $[1024,1536)$ | $[0,512)$ |
| `k_proj` | $[512,768)$ | $[512,768)$ |
| `v_proj` | $[512,768)$ | $[768,1024)$ |

The two ranges for `k_proj` match only by coincidence. On rank 1 it is read from $[256,512)$ and still written to $[512,768)$.

**Step 3 — Compute the three projections simultaneously**

The following excerpts are from `qwen3.py`:

```python
self.qkv_proj = QKVParallelLinear(
    hidden_size,
    self.head_dim,
    self.total_num_heads,
    self.total_num_kv_heads,
    bias=qkv_bias,
)
self.o_proj = RowParallelLinear(
    self.total_num_heads * self.head_dim,
    hidden_size,
    bias=False,
)
```

The QKV constructor allocates the local packed parameter; the output projection constructor allocates a row-parallel parameter of shape $(1024,512)$. Both are populated before inference begins.

```python
qkv = self.qkv_proj(hidden_states)
```

The subclass inherits ColumnParallelLinear.forward, which calls `F.linear(x, self.weight, self.bias)`. Each GPU receives the complete hidden representation and computes all three local projections in one matrix multiplication:

$$
\underbrace{X}_{N\times1024}\underbrace{(W_{QKV}^{(r)})^\top}_{1024\times1024}=\underbrace{[Q^{(r)}\mid K^{(r)}\mid V^{(r)}]}_{N\times1024}
$$

The input and output widths coincide for four GPUs but represent different feature spaces. The output contains 512 query, 256 key and 256 value features. No weight partitioning, packing or communication occurs during this multiplication.

**Why does this output contain no cached keys or values?** $N$ counts only the tokens processed in the current pass. Keys and values from earlier passes are already in the KV cache, so their tokens never reach this projection. {doc}`attention.py <attention>` reads the cached rows together with the new ones in Step 5. Each query still produces one output row, so the output projection in Step 6 also receives $N$ rows.

**Step 4 — Recover the individual head representations**

```python
q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
q = q.view(-1, self.num_heads, self.head_dim)
k = k.view(-1, self.num_kv_heads, self.head_dim)
v = v.view(-1, self.num_kv_heads, self.head_dim)
```

Splitting reverses the packing in the output feature space, separating Q, K and V. Reshaping exposes the individual local heads:

$$
Q^{(r)}:(N,512)\longrightarrow(N,4,128)
$$

$$
K^{(r)},V^{(r)}:(N,256)\longrightarrow(N,2,128)
$$

Each GPU now has the query, key and value heads required for its assigned attention computation.

**Step 5 — Compute local attention**

```python
# ... Q/K normalization and rotary embedding ...
o = self.attn(q, k, v)
```

Each GPU independently computes attention for its four query heads, producing:

$$
A^{(r)}\in\mathbb R^{N\times4\times128}
$$

No inter-GPU communication is required.

**Step 6 — Reconstruct the complete hidden representation**

```python
output = self.o_proj(o.flatten(1, -1))
```

Flattening concatenates the four local output heads:

$$
(N,4,128)\longrightarrow(N,512)
$$

The row-parallel output projection transforms these local attention features into a partial contribution to the hidden representation:

$$
\underbrace{A^{(r)}}_{N\times512}\underbrace{(W_O^{(r)})^\top}_{512\times1024}=\underbrace{Y_{\mathrm{part}}^{(r)}}_{N\times1024}
$$

Its internal `dist.all_reduce()` sums the four partial contributions:

$$
Y=\sum_{r=0}^{3}Y_{\mathrm{part}}^{(r)}
$$

Every GPU now has the complete output projection.

**Common distributed computational structure**

Column-parallel projection → independent local computation → row-parallel projection → all-reduce.

The underlying pattern is identical to the gated MLP in Section 1.4. For the MLP, the independent local computation is the gated activation; for attention, it is attention over the assigned heads. Both preserve feature partitioning across consecutive operations to minimise inter-GPU communication. Only the final all-reduce requires communication within these forward computations.

**General-purpose versus specialised packing**

MergedColumnParallelLinear accepts a list of projection widths, not necessarily two; QKVParallelLinear accepts attention-specific dimensions and derives the three widths internally.

```python
QKVParallelLinear(1024, 128, 16, 8)
MergedColumnParallelLinear(1024, [2048, 1024, 1024])
```

For Qwen3-0.6B, these configurations describe equivalent packed weight dimensions: 16 query heads of width 128 give 2048 query features; eight key and value heads each give 1024 features per projection. With compatible tensor-parallel partitions and checkpoint mappings, the underlying packed matrix multiplication is equivalent.

**MergedColumnParallelLinear operates in terms of feature dimensions; QKVParallelLinear operates in terms of attention head structure.** The latter retains head-specific metadata, checks head-count divisibility and uses Q/K/V shard identifiers rather than integer projection indices. Both inherit the same forward method from ColumnParallelLinear, while overriding the checkpoint-loading method.

The division of responsibilities is deliberate: subclass constructors determine local dimensions; LinearBase allocates parameters and attaches loading methods; the resolved weight_loader partitions and populates the parameters; `loader.py` invokes that method; forward consumes the prepared weights.
