# embed_head.py: vocabulary-parallel embeddings and LM head

:::{admonition} Overview
:class: overview

- Each GPU stores the embedding vectors of a quarter of the vocabulary.
- The embedding layer sums the GPUs' results. The LM head joins them side by side instead.
- During prefill, the LM head computes logits only for each sequence's last scheduled token.
:::

Source file: [layers/embed_head.py](https://github.com/GeeeekExplorer/nano-vllm/blob/main/nanovllm/layers/embed_head.py).

{doc}`qwen3.py <qwen3>` establishes the dense embedding lookup and vocabulary projection that surround the decoder layers. This chapter explains how the input embedding and LM head distribute their weight matrices across multiple GPUs. The input embedding reconstructs the complete hidden representation of each token, while the LM head assembles the vocabulary logits required for next-token prediction. The construction and loading mechanisms build directly on {doc}`linear.py <linear>` and {doc}`loader.py <loader>`.

## Model parameters — Qwen3-0.6B

The vocabulary size is $V=151936$ and the hidden dimension is $d=1024$. In our example, the four tensor-parallel ranks ($P=4$) run on separate GPUs. Each GPU stores the learned embedding vectors of $V/P=37984$ vocabulary entries. Each vector retains all 1024 hidden features.

Throughout the chapter, $N$ denotes the number of tokens processed in the current forward pass and $B$ denotes the number of scheduled sequences. During prefill, the scheduled tokens from each sequence are concatenated into a single input vector of length $N$. During decode, each scheduled sequence contributes one token, so the number of input tokens equals the number of scheduled sequences, $N=B$.

## Map token identities into hidden representations

:::{admonition} Question
:class: question

Given a vocabulary of 151,936 entries and a hidden dimension of 1024, how can each tensor-parallel rank store only part of the embedding matrix while producing the complete hidden representation of every input token?
:::

### 1.1 Partition the vocabulary embedding matrix

The learned embedding matrix has one row per vocabulary entry.

$$
E\in\mathbb R^{V\times d}
=\mathbb R^{151936\times1024}.
$$

An input token with vocabulary ID $t$ selects the row $E_{t,:}$, producing a complete $d$-dimensional representation.

Partition the matrix by vocabulary rows across $P$ ranks. For rank $r\in\{0,\ldots,P-1\}$, let

$$
V_p=\frac{V}{P}=37984,\qquad
s_r=rV_p,\qquad e_r=(r+1)V_p.
$$

The embedding matrix stored on rank $r$ consists of the vocabulary rows from $s_r$ to $e_r-1$:

$$
E_r=E_{s_r:e_r,:}\in\mathbb R^{37984\times1024}.
$$

Rank $r$ owns global token IDs $s_r\le t<e_r$. The global vocabulary ID maps to local row $t-s_r$ on that rank. For example, rank 1 owns IDs in $[37984,75968)$, so token ID 37986 selects local row 2.

**Vocabulary parallelism partitions the embedding matrix along the vocabulary dimension, not the hidden dimension.** Each of the four GPUs stores complete 1024-dimensional embedding vectors for its assigned 37984 vocabulary entries.

### 1.2 Recover the complete embedding on every rank

All four GPUs receive the same vector of input token IDs $t_0,\ldots,t_{N-1}$. However, the learned embedding vector corresponding to each token ID is stored on only one GPU.

For each input token $t_i$, rank $r$ must determine whether it stores the corresponding embedding vector and, if so, which row of its local embedding matrix contains that vector. Define the ownership mask $m_{ri}$ and local lookup index $j_{ri}$:

$$
m_{ri}=\mathbf 1\{s_r\le t_i<e_r\},
\qquad
j_{ri}=m_{ri}(t_i-s_r).
$$

If rank $r$ does not store the embedding of token $t_i$, the mask sets its local lookup index to 0. This allows every GPU to perform a valid embedding lookup for every input token.

However, row 0 itself contains a learned embedding vector. The mask must therefore be applied again after the lookup to replace embeddings of tokens outside the rank's vocabulary partition with zero vectors.

$$
Y_r[i,:]=m_{ri}E_r[j_{ri},:],
\qquad
Y_r\in\mathbb R^{N\times1024}.
$$

For each input token, one GPU contributes its learned 1024-dimensional embedding vector, while the other three GPUs contribute zero vectors. Summing the four matrices elementwise therefore reconstructs the complete embedding matrix for the current input batch.

$$
\boxed{
Y[i,:]=\sum_{r=0}^{P-1}Y_r[i,:]=E_{t_i,:}
}
$$

The all-reduce operation performs this elementwise summation and makes the resulting matrix $Y\in\mathbb R^{N\times1024}$ available on all four GPUs. Each GPU can now pass the complete embedding vectors of all $N$ input tokens into its decoder layers.

For a concrete prefill example, take $t=(37983,37984,37986,75970,113957)$. The first two tokens belong to prompt A and the final three to prompt B. Rank 1 has mask $(0,1,1,0,0)$ and safe local indices $(0,0,2,0,0)$. Its contribution contains the embeddings of tokens 37984 and 37986 in their original batch positions and zero vectors elsewhere. The sum reconstructs all five embeddings without changing their token order.

## Construct next-token vocabulary logits

:::{admonition} Question
:class: question

Given the final hidden representations of the current batch, how are the rows required for next-token prediction selected, and how do vocabulary shards on separate ranks produce a complete vocabulary-logit vector for each sequence?
:::

### 2.1 Select the final scheduled token of each sequence

After processing the $N$ input tokens through the decoder layers, each GPU holds a contextualised hidden vector of dimension 1024 for every input token.

$$
H\in\mathbb R^{N\times d}.
$$

During prefill, the $N$ rows of $H$ represent tokens from multiple sequences concatenated in sequence order. Since these sequences can contribute different numbers of tokens, the shape of $H$ alone does not reveal where each sequence ends.

Let $q_i$ denote the number of newly scheduled tokens from sequence $i$, where $i=0,\ldots,B-1$. The cumulative query offsets record the boundaries between sequences:

$$
c_0=0,\qquad
c_{i+1}=c_i+q_i,\qquad
c_B=N.
$$

Sequence $i$ occupies rows $c_i,\ldots,c_{i+1}-1$ of $H$. To predict the next token after a completed prompt, the LM head needs only the contextualised hidden vector corresponding to its final token. The other hidden vectors do not require vocabulary projection.

The final scheduled row of each sequence is therefore selected as follows:

$$
\ell_i=c_{i+1}-1,\qquad
H_*[i,:]=H[\ell_i,:].
$$

For prompts A and B, the scheduled query lengths are 2 and 3, respectively. The offsets and final row indices are

$$
(c_0,c_1,c_2)=(0,2,5),
\qquad
(\ell_0,\ell_1)=(1,4).
$$

Selecting rows 1 and 4 retains one 1024-dimensional contextualised vector for each of the two sequences, reducing the hidden-state matrix from five rows to two:

$$
(5,1024)\ \longrightarrow\ (2,1024).
$$

The indices refer to rows in the current flattened query batch. Previously cached tokens are excluded from this batch.

In decode, every input sequence contributes exactly one token and $H$ already contains one row per sequence. No additional selection is required.

### 2.2 Project the selected hidden states into vocabulary shards

The global language-model head has a weight matrix

$$
W_{\mathrm{LM}}\in\mathbb R^{V\times d}.
$$

The conceptual dense projection is

$$
L=H_*W_{\mathrm{LM}}^{T}
\in\mathbb R^{B\times V}.
$$

With weight tying, the same learned matrix serves two different purposes: the input embedding retrieves vectors corresponding to token IDs, while the LM head uses those vectors to compute vocabulary logits.

$$
W_{\mathrm{LM}}=E.
$$

Because both matrices use the same vocabulary-row decomposition as in 1.1, each rank holds a local LM-head weight

$$
W_{\mathrm{LM},r}\in\mathbb R^{37984\times1024}.
$$

Each of the four GPUs holds the complete matrix $H_*\in\mathbb R^{B\times1024}$, containing one contextualised hidden vector per sequence. Each GPU uses its local weights to compute 37984 vocabulary logits for every sequence.

$$
L_r=H_*W_{\mathrm{LM},r}^{T}
\in\mathbb R^{B\times37984}.
$$

During embedding lookup, one GPU contributes a learned vector for each token and the other three contribute zero vectors. The all-reduce sums these contributions and makes the complete embedding available on every GPU.

In the LM head, each GPU produces logits for a different interval of the vocabulary. The four resulting matrices are gathered onto GPU 0 and concatenated along the vocabulary dimension in rank order.

$$
\boxed{
L=\operatorname{concat}_{\mathrm{vocab}}
(L_0,L_1,L_2,L_3)
\in\mathbb R^{B\times151936}
}
$$

For prompts A and B, each rank computes a $(2,37984)$ matrix. Only GPU 0 holds the complete $(2,151936)$ logit matrix and samples one next token for each prompt.

## Source code and implementation

```python
import torch
from torch import nn
import torch.nn.functional as F
import torch.distributed as dist

from nanovllm.utils.context import get_context

class VocabParallelEmbedding(nn.Module):

    def __init__(
        self,
        num_embeddings: int,
        embedding_dim: int,
    ):
        super().__init__()
        self.tp_rank = dist.get_rank()
        self.tp_size = dist.get_world_size()
        assert num_embeddings % self.tp_size == 0
        self.num_embeddings = num_embeddings
        self.num_embeddings_per_partition = self.num_embeddings // self.tp_size
        self.vocab_start_idx = self.num_embeddings_per_partition * self.tp_rank
        self.vocab_end_idx = self.vocab_start_idx + self.num_embeddings_per_partition
        self.weight = nn.Parameter(torch.empty(self.num_embeddings_per_partition, embedding_dim))
        self.weight.weight_loader = self.weight_loader

    def weight_loader(self, param: nn.Parameter, loaded_weight: torch.Tensor):
        param_data = param.data
        shard_size = param_data.size(0)
        start_idx = self.tp_rank * shard_size
        loaded_weight = loaded_weight.narrow(0, start_idx, shard_size)
        param_data.copy_(loaded_weight)

    def forward(self, x: torch.Tensor):
        if self.tp_size > 1:
            mask = (x >= self.vocab_start_idx) & (x < self.vocab_end_idx)
            x = mask * (x - self.vocab_start_idx)
        y = F.embedding(x, self.weight)
        if self.tp_size > 1:
            y = mask.unsqueeze(1) * y
            dist.all_reduce(y)
        return y

class ParallelLMHead(VocabParallelEmbedding):

    def __init__(
        self,
        num_embeddings: int,
        embedding_dim: int,
        bias: bool = False,
    ):
        assert not bias
        super().__init__(num_embeddings, embedding_dim)

    def forward(self, x: torch.Tensor):
        context = get_context()
        if context.is_prefill:
            last_indices = context.cu_seqlens_q[1:] - 1
            x = x[last_indices].contiguous()
        logits = F.linear(x, self.weight)
        if self.tp_size > 1:
            all_logits = [torch.empty_like(logits) for _ in range(self.tp_size)] if self.tp_rank == 0 else None
            dist.gather(logits, all_logits, 0)
            logits = torch.cat(all_logits, -1) if self.tp_rank == 0 else None
        return logits
```

### Map token identities into hidden representations

:::{admonition} Question
:class: question

Given a vocabulary of 151,936 entries and a hidden dimension of 1024, how can each tensor-parallel rank store only part of the embedding matrix while producing the complete hidden representation of every input token?
:::

#### 1.1 Partition the vocabulary embedding matrix

The linear projections in {doc}`loader.py <loader>` inherit from `LinearBase`. `VocabParallelEmbedding` inherits directly from `nn.Module` and implements the vocabulary partitioning mechanism. `ParallelLMHead` inherits this mechanism from `VocabParallelEmbedding`, allowing the input embedding and LM head to partition their weight matrices in the same way.

```text
nn.Module
└── VocabParallelEmbedding
    └── ParallelLMHead
```

To understand how the embedding layer is constructed, trace the initialisation of the `LLM` instance through to the creation of `VocabParallelEmbedding` on GPU 0. Each constructor creates a child object and stores it as an attribute of the parent object. The comments identify the resulting attribute path from `llm` to each child object.

```python
# Inference script
from nanovllm import LLM, SamplingParams

llm = LLM(model_path, tensor_parallel_size=4, enforce_eager=True)

# llm.py
class LLM(LLMEngine):
    pass

# llm_engine.py — LLMEngine.__init__
# self is the new LLM instance, model is model_path
config = Config(model, **config_kwargs)
# ... start runners on ranks 1 to 3
self.model_runner = ModelRunner(config, 0, self.events)
# llm.model_runner

# model_runner.py — ModelRunner.__init__
hf_config = config.hf_config
self.model = Qwen3ForCausalLM(hf_config)
# llm.model_runner.model

# Qwen3ForCausalLM.__init__
self.model = Qwen3Model(config)
# llm.model_runner.model.model

# Qwen3Model.__init__
self.embed_tokens = VocabParallelEmbedding(config.vocab_size, config.hidden_size)
# llm.model_runner.model.model.embed_tokens
```

Inside `VocabParallelEmbedding.__init__()`, `self` refers to the `VocabParallelEmbedding` instance being constructed for `Qwen3Model.embed_tokens`.

The arguments `config.vocab_size` and `config.hidden_size` supply the vocabulary size (`num_embeddings = 151936`) and hidden dimension (`embedding_dim = 1024`), respectively.

```python
class VocabParallelEmbedding(nn.Module):
    def __init__(
        self,
        num_embeddings: int,
        embedding_dim: int,
    ):
        super().__init__()
        self.tp_rank = dist.get_rank()
        self.tp_size = dist.get_world_size()
        assert num_embeddings % self.tp_size == 0
        self.num_embeddings = num_embeddings
        self.num_embeddings_per_partition = self.num_embeddings // self.tp_size
        self.vocab_start_idx = self.num_embeddings_per_partition * self.tp_rank
        self.vocab_end_idx = self.vocab_start_idx + self.num_embeddings_per_partition
        self.weight = nn.Parameter(torch.empty(self.num_embeddings_per_partition, embedding_dim))
        self.weight.weight_loader = self.weight_loader
```

`super().__init__()` initialises the `nn.Module` machinery that registers parameters.

Before constructing the model, `ModelRunner` initialises a distributed process group, enabling the four GPU processes to communicate with one another. Each process can then obtain its own rank through `dist.get_rank()` and the total number of participating processes through `dist.get_world_size()`.

After checking divisibility, the constructor divides the vocabulary into four equal partitions of $151936/4=37984$ entries. Rank 1 owns IDs from `vocab_start_idx = 37984` up to, but excluding, `vocab_end_idx = 75968`.

**The embedding layer and its weight are separate objects.** `torch.empty()` creates an uninitialised tensor of shape $(37984,1024)$ to store the embedding vectors assigned to this GPU.

Wrapping the tensor in `nn.Parameter` and assigning it to `self.weight` registers it as a parameter of the embedding layer.

Once the model has been constructed, this parameter can be accessed through `llm.model_runner.model.model.embed_tokens.weight`.

#### Attach the weight loader to the embedding parameter

The following assignment attaches the embedding layer's `weight_loader` method to its weight parameter:

```python
self.weight.weight_loader = self.weight_loader
```

On the left-hand side, `self.weight` refers to the weight parameter. On the right-hand side, `self.weight_loader` refers to the method belonging to the embedding layer.

The distinction becomes clearer when we expand the assignment:

```python
param = self.weight
method = self.weight_loader
param.weight_loader = method
```

Accessing `self.weight_loader` without parentheses retrieves a **bound method** rather than executing the method. The bound method retains the `VocabParallelEmbedding` instance as its `self` argument.

Through **dynamic attribute assignment**, `param.weight_loader = method` stores this bound method as a new attribute on the weight parameter.

**The bound method can access all attributes established by the constructor, namely `self.tp_rank`, `self.tp_size`, `self.num_embeddings`, `self.num_embeddings_per_partition`, `self.vocab_start_idx`, `self.vocab_end_idx` and `self.weight`.** The constructor-local `embedding_dim` is available through `self.weight.shape[1]`.

#### Load the allocated vocabulary weights

Once `Qwen3ForCausalLM` has been constructed, its parameters have been allocated but have not yet been populated with the pretrained weights. `ModelRunner.__init__()` then calls `load_model()` to load the checkpoint weights into these parameters.

```python
# ModelRunner.__init__
load_model(self.model, config.model)

# loader.py
def load_model(model: nn.Module, path: str):
    ...
```

Inside `load_model()`, the embedding weight can be accessed through `model.model.embed_tokens.weight`. The first `model` is the local variable referring to the `Qwen3ForCausalLM` instance passed by `ModelRunner`. The second `model` is its attribute containing the `Qwen3Model` instance.

PyTorch's registered parameter names are relative to the module from which the parameter is retrieved. Since `load_model()` retrieves parameters from `Qwen3ForCausalLM`, the registered name of the embedding weight is `model.embed_tokens.weight`. This matches the parameter name stored in the checkpoint.

```python
weight_name = "model.embed_tokens.weight"
embedding = model.model.embed_tokens
param = model.get_parameter(weight_name)
assert param is embedding.weight

# loader.py — branch without packed mappings
weight_loader = getattr(param, "weight_loader", default_weight_loader)
weight_loader(param, f.get_tensor(weight_name))
```

`model.get_parameter(weight_name)` retrieves the same `nn.Parameter` object that was created as `self.weight` inside `VocabParallelEmbedding.__init__()`.

The constructor attached the embedding layer's bound method to this parameter through `self.weight.weight_loader = self.weight_loader`. The expression `getattr(param, "weight_loader", default_weight_loader)` therefore retrieves `param.weight_loader`. The third argument, `default_weight_loader`, is the fallback for parameters without this attribute.

When the bound method is called, Python automatically supplies the `VocabParallelEmbedding` instance as `self`. The call is therefore equivalent to:

```python
VocabParallelEmbedding.weight_loader(embedding, param, f.get_tensor(weight_name))
```

```python
def weight_loader(self, param: nn.Parameter, loaded_weight: torch.Tensor):
    param_data = param.data
    shard_size = param_data.size(0)
    start_idx = self.tp_rank * shard_size
    loaded_weight = loaded_weight.narrow(0, start_idx, shard_size)
    param_data.copy_(loaded_weight)
```

Each GPU has already allocated a weight parameter of shape $(37984,1024)$ during construction.

`param_data = param.data` retrieves a tensor sharing the storage of this parameter. The number of vocabulary rows allocated to the GPU is obtained through `param_data.size(0)`, giving `shard_size = 37984`.

In contrast, `loaded_weight` contains the complete embedding matrix from the checkpoint, with shape $(151936,1024)$. The loader must therefore extract the vocabulary rows assigned to the current GPU.

On GPU 1, `start_idx = self.tp_rank * shard_size = 37984`, identifying the first vocabulary row assigned to this GPU.

`loaded_weight.narrow(0, start_idx, shard_size)` extracts 37984 consecutive rows from the checkpoint tensor, beginning at row 37984. The first argument, `0`, specifies the vocabulary dimension, leaving all 1024 hidden features intact.

The resulting tensor is a view of the checkpoint weights with shape $(37984,1024)$, matching the shape of the allocated local parameter. `param_data.copy_(loaded_weight)` copies these pretrained weights into the parameter's existing storage.

#### Construct a sequence for each prompt

**How does calling `llm.generate()` eventually invoke `VocabParallelEmbedding.forward()`?** Continue with the four-GPU model constructed earlier and the two prompts containing a total of five tokens.

All four GPUs process the same scheduled prompts using different partitions of the model weights. Follow the `ModelRunner` instance on GPU 0, accessible through `llm.model_runner`.

```python
# Inference script, after constructing llm
prompts = [[37983, 37984], [37986, 75970, 113957]]
sampling_params = SamplingParams()
outputs = llm.generate(prompts, sampling_params)
```

**The `LLM` instance is itself the engine.** It inherits `generate()` and `step()` from `LLMEngine`. In both methods, `self` is `llm`.

Here we supply one `SamplingParams()` for both prompts. Its temperature applies to each next-token draw, and its default limit of 64 generated tokens applies to each completion independently. A caller can also pass a list with one configuration per prompt.

```python
# llm_engine.py — LLMEngine.generate
if not isinstance(sampling_params, list):
    sampling_params = [sampling_params] * len(prompts)
for prompt, sp in zip(prompts, sampling_params):
    self.add_request(prompt, sp)

# LLMEngine.add_request — prompts already contain token IDs
def add_request(self, prompt, sampling_params):
    seq = Sequence(prompt, sampling_params)
    self.scheduler.add(seq)
```

The expression `[sampling_params] * len(prompts)` creates two references to the same `SamplingParams` instance. `zip()` pairs each prompt with this shared configuration without copying it.

For each pair, `add_request()` constructs a separate `Sequence` instance using the configuration values extracted from `SamplingParams` and adds it to the scheduler. Each sequence maintains its own token history, KV-cache blocks and completion status.

#### Schedule generation steps and collect completed sequences

```python
# LLMEngine.generate (continued)
outputs = {}
while not self.is_finished():
    output, num_tokens = self.step()
    # ... throughput accounting omitted
    for seq_id, token_ids in output:
        outputs[seq_id] = token_ids

# LLMEngine.step
seqs, is_prefill = self.scheduler.schedule()
# ... token count omitted
token_ids = self.model_runner.call("run", seqs, is_prefill)
self.scheduler.postprocess(seqs, token_ids, is_prefill)
outputs = [
    (seq.seq_id, seq.completion_token_ids)
    for seq in seqs if seq.is_finished
]
return outputs, num_tokens
```

Each iteration of the `while` loop in `generate()` calls `step()`. Within `step()`, `self.model_runner.call("run", seqs, is_prefill)` returns the newly sampled token IDs. The first completion token is sampled when prefill finishes, and each subsequent decode step samples another token.

The scheduler's `postprocess()` method appends each newly sampled token to its corresponding sequence's token history and checks whether that sequence has finished generating. For an incomplete prefill, the sampled token is discarded rather than appended.

`step()` returns a list of results for sequences that finished during this step, together with the token count. Each result contains the sequence ID and its complete list of generated token IDs. If neither sequence has finished, `output` in `generate()` is an empty list.

Suppose sequence A finishes before sequence B. Although `postprocess()` releases A's KV-cache blocks and removes A from the running queue, the local list `seqs` still contains a reference to A's `Sequence` instance. This allows `step()` to retrieve its sequence ID and complete list of generated tokens.

`generate()` stores A's completion in its `outputs` dictionary and continues calling `step()` until the scheduler has no remaining requests.

#### Dispatch the scheduled batch across GPU processes

Follow the first step, when the scheduler selects both prompts for prefill. The engine explicitly calls `self.model_runner.call("run", seqs, is_prefill)`. Inside that method, `self` is the rank 0 runner, `llm.model_runner`.

```python
# model_runner.py — ModelRunner
def call(self, method_name, *args):
    if self.world_size > 1 and self.rank == 0:
        self.write_shm(method_name, *args)
    method = getattr(self, method_name, None)
    return method(*args)
```

The first explicit argument, `"run"`, becomes `method_name`, while `*args` collects the remaining arguments into the tuple `(seqs, is_prefill)`.

The scheduler runs in the main process. **How do the other three GPU processes know which sequences to run?** The rank 0 runner calls `self.write_shm(method_name, *args)` to write the method name and arguments to shared memory.

Each worker process retrieves this information through its `loop()` method and invokes `call()` on its own `ModelRunner` instance. Since the worker's rank is not 0, it skips the `write_shm()` operation.

On every GPU, `getattr(self, method_name, None)` retrieves the bound `run()` method belonging to that GPU's `ModelRunner` instance. The expression `method(*args)` unpacks the tuple, producing the equivalent call `self.run(seqs, is_prefill)`.

#### Trace the forward calls from the model runner to the embedding layer

```python
# ModelRunner.run
input_ids, positions = (
    self.prepare_prefill(seqs) if is_prefill else self.prepare_decode(seqs)
)
temperatures = self.prepare_sample(seqs) if self.rank == 0 else None
logits = self.run_model(input_ids, positions, is_prefill)
```

For the two uncached prompts, `prepare_prefill()` constructs a one-dimensional tensor `input_ids` by concatenating the two tokens of prompt A and the three tokens of prompt B.

It also constructs a corresponding `positions` tensor containing each token's position within its own sequence. Although the first token of prompt B occupies index 2 in `input_ids`, its position within prompt B is 0.

```python
# Values of the two tensors, each of shape (5,)
# input_ids     [37983, 37984, 37986, 75970, 113957]
# positions     [    0,     1,     0,     1,      2]
```

Although prefill and decode construct `input_ids` and `positions` differently, both pass these tensors to `run_model()`.

Since we constructed `llm` with `enforce_eager=True`, the model executes its PyTorch operations directly rather than replaying a captured CUDA graph.

`run_model()` first computes the contextualised hidden states and then passes them to the LM head to compute vocabulary logits.

```python
# ModelRunner.run_model — eager branch
return self.model.compute_logits(self.model(input_ids, positions))

# Equivalent expansion
hidden_states = self.model(input_ids, positions)
logits = self.model.compute_logits(hidden_states)
return logits
```

Both `self.model(input_ids, positions)` and `self.model.compute_logits(hidden_states)` operate on the same `Qwen3ForCausalLM` instance, accessible through `llm.model_runner.model`.

The first expression invokes the inherited `nn.Module.__call__()` method, which dispatches execution to `Qwen3ForCausalLM.forward()`.

Follow the inner call through `qwen3.py`. The comments identify which object supplies `self` on rank 0.

```python
class Qwen3ForCausalLM(nn.Module):
    # self is llm.model_runner.model
    def forward(self, input_ids, positions):
        return self.model(input_ids, positions)  # Qwen3Model.forward

class Qwen3Model(nn.Module):
    # self is llm.model_runner.model.model
    def forward(self, input_ids, positions):
        hidden_states = self.embed_tokens(input_ids)
        ...  # The decoder continues here after the lookup.
```

Inside `ModelRunner`, `self.model` refers to the `Qwen3ForCausalLM` instance. Inside `Qwen3ForCausalLM.forward()`, however, `self.model` refers to the `Qwen3Model` instance stored within it.

This is an example of **composition**: one object contains another object as an attribute. As execution enters the forward method of each successive module, `self` refers to the instance of that module.

Recall that `Qwen3Model.__init__()` creates a `VocabParallelEmbedding` instance and stores it as `self.embed_tokens`. The expression `self.embed_tokens(input_ids)` inside `Qwen3Model.forward()` therefore invokes `VocabParallelEmbedding.forward()`.

Inside this method, `self` refers to the `VocabParallelEmbedding` instance, accessible through `llm.model_runner.model.model.embed_tokens`, while `x` receives the input token IDs.

#### 1.2 Recover the complete embedding on every rank

**What happens to `positions`?** The embedding lookup needs only the token IDs to select rows from the weight matrix. The `positions` tensor remains available in `Qwen3Model.forward()` and is subsequently passed to the decoder layers for rotary positional encoding.

Follow the five input tokens on GPU 1, which stores the embedding vectors for vocabulary IDs in the interval `[37984, 75968)`.

```python
# VocabParallelEmbedding.forward — comments show rank 1
def forward(self, x: torch.Tensor):
    # x: [37983, 37984, 37986, 75970, 113957]
    if self.tp_size > 1:
        mask = (x >= self.vocab_start_idx) & (x < self.vocab_end_idx)
        # mask: [False, True, True, False, False]
        x = mask * (x - self.vocab_start_idx)
        # x: [0, 0, 2, 0, 0]
    y = F.embedding(x, self.weight)
    if self.tp_size > 1:
        y = mask.unsqueeze(1) * y
        dist.all_reduce(y)
    return y
```

The comparisons `x >= self.vocab_start_idx` and `x < self.vocab_end_idx` determine whether each input token ID falls within GPU 1's vocabulary partition. The elementwise `&` operation combines the two Boolean tensors to produce the ownership mask.

Subtracting `self.vocab_start_idx = 37984` converts global vocabulary IDs into indices relative to GPU 1's local embedding matrix. Multiplication by `mask` replaces indices belonging to other vocabulary partitions with zero, ensuring that every subsequent embedding lookup uses a valid local row index.

**Why use the mask twice?** Consider the first two input tokens, 37983 and 37984. Both now have a local lookup index of 0, but for different reasons.

Token 37983 belongs to GPU 0's vocabulary partition, so its index has been replaced with 0 as a placeholder. Token 37984 belongs to GPU 1 and genuinely corresponds to row 0 of its local embedding matrix.

`F.embedding(x, self.weight)` cannot distinguish between these two cases using the lookup indices alone. Like `self.weight[x]`, it retrieves one complete 1024-dimensional embedding vector for each of the five indices, producing a tensor of shape $(5,1024)$.

The original ownership mask still distinguishes tokens belonging to GPU 1 from those belonging to other GPUs. `mask.unsqueeze(1)` changes the mask shape from $(5,)$ to $(5,1)$, allowing each Boolean value to broadcast across the 1024 features of its corresponding embedding vector.

Multiplication by this mask preserves the learned embedding vectors for tokens 37984 and 37986 and replaces the remaining three vectors with zero vectors.

Each GPU now holds a $(5,1024)$ tensor containing learned embedding vectors for the tokens belonging to its vocabulary partition and zero vectors for the remaining tokens.

`dist.all_reduce(y)` sums the four tensors elementwise and stores the resulting complete embedding matrix in `y` on every GPU.

When tensor parallelism is disabled, the entire embedding matrix is stored on a single GPU. Every token ID can therefore be used directly as a row index, eliminating the need for both masking operations and the all-reduce.

**Where does `return y` take us?** Execution resumes in `Qwen3Model.forward()`, where `hidden_states = self.embed_tokens(input_ids)` assigns the returned embedding matrix to `hidden_states`.

Each GPU now holds the five 1024-dimensional embedding vectors in their original token order, ready to be processed by the decoder layers.

```python
# Qwen3Model.forward — continuing after the embedding lookup
residual = None
for layer in self.layers:
    hidden_states, residual = layer(positions, hidden_states, residual)
hidden_states, _ = self.norm(hidden_states, residual)
return hidden_states
```

Each call to `layer(positions, hidden_states, residual)` invokes `Qwen3DecoderLayer.forward()`, passing both the hidden-state tensor and the original `positions` tensor constructed by `prepare_prefill()`.

#### Trace the implicit forward calls inside one decoder layer

Follow the calls within `layer(positions, hidden_states, residual)`. The comments identify the `forward()` implementation PyTorch selects for each projection and attention operation. Tensor reshaping is abbreviated.

```python
# Qwen3DecoderLayer.forward
if residual is None:
    hidden_states, residual = self.input_layernorm(hidden_states), hidden_states
else:
    hidden_states, residual = self.input_layernorm(hidden_states, residual)
hidden_states = self.self_attn(positions, hidden_states)
hidden_states, residual = self.post_attention_layernorm(hidden_states, residual)
hidden_states = self.mlp(hidden_states)
return hidden_states, residual
```

Both normalisation calls enter `RMSNorm.forward()`. Between them, `self.self_attn(...)` enters `Qwen3Attention.forward()`. The decoder waits for this call to return before it continues to the second normalisation.

```python
# Qwen3Attention.forward
qkv = self.qkv_proj(hidden_states)  # ColumnParallelLinear.forward
q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
# ... reshape q, k and v into heads
if not self.qkv_bias:
    q = self.q_norm(q)             # RMSNorm.forward
    k = self.k_norm(k)             # RMSNorm.forward
q, k = self.rotary_emb(positions, q, k)  # RotaryEmbedding.forward
o = self.attn(q, k, v)                   # Attention.forward
output = self.o_proj(o.flatten(1, -1))   # RowParallelLinear.forward
return output
```

Within the attention module, `self.rotary_emb(positions, q, k)` uses the sequence-relative positions to select the RoPE coefficients applied to the query and key vectors.

Recall that prompt A contains two tokens and prompt B begins with token 37986. After concatenation, token 37986 occupies row 2 of the hidden-state matrix, but RoPE uses position 0 because it is the first token within prompt B.

The decoder then calls `self.mlp(hidden_states)`, entering `Qwen3MLP.forward()`.

```python
# Qwen3MLP.forward
gate_up = self.gate_up_proj(x)  # ColumnParallelLinear.forward
x = self.act_fn(gate_up)        # SiluAndMul.forward
x = self.down_proj(x)           # RowParallelLinear.forward
return x
```

The two packed projections illustrate the distinction from {doc}`loader.py <loader>`. `self.qkv_proj` is a `QKVParallelLinear` and `self.gate_up_proj` is a `MergedColumnParallelLinear`. Both override `weight_loader()` for their own packing rules and inherit `forward()` from `ColumnParallelLinear`. The decoder returns the MLP output and residual to the loop in `Qwen3Model.forward()`.

After processing the hidden states through all decoder layers, `self.norm(hidden_states, residual)` invokes `RMSNorm.forward()` to perform the final normalisation.

The resulting hidden-state matrix retains its original shape of $(5,1024)$. However, each row now contains a contextualised representation of its corresponding token rather than its initial embedding vector.

`Qwen3Model.forward()` returns this matrix through `Qwen3ForCausalLM.forward()` to `ModelRunner.run_model()`.

### Construct next-token vocabulary logits

:::{admonition} Question
:class: question

Given the final hidden representations of the current batch, how are the rows required for next-token prediction selected, and how do vocabulary shards on separate ranks produce a complete vocabulary-logit vector for each sequence?
:::

#### 2.1 Select the final scheduled token of each sequence

With the inner call `self.model(input_ids, positions)` complete, the runner passes the five contextualised vectors to `self.model.compute_logits(hidden_states)`. Inside `Qwen3ForCausalLM.compute_logits()`, the expression `self.lm_head(hidden_states)` invokes `ParallelLMHead.forward()`.

```python
# qwen3.py — Qwen3ForCausalLM
def compute_logits(self, hidden_states):
    return self.lm_head(hidden_states)  # ParallelLMHead.forward
```

Inside `ParallelLMHead.forward(self, x)`, `self` refers to the `ParallelLMHead` instance and `x` contains the five 1024-dimensional contextualised token vectors.

The LM head projects contextualised hidden vectors into vocabulary space to obtain next-token logits. During prefill, it first selects the vector corresponding to the final scheduled token of each sequence.

**How does the LM head identify the final token of each prompt?** The shape of the hidden-state matrix, $(5,1024)$, tells us there are five tokens. It cannot tell us whether prompt A contributed two tokens and prompt B three, or the other way round.

When `ModelRunner.prepare_prefill()` concatenated the token IDs, it also recorded the boundaries between the sequences in `cu_seqlens_q`.

```python
# ModelRunner.prepare_prefill — relevant excerpts
input_ids = []
cu_seqlens_q = [0]
for seq in seqs:
    start = seq.num_cached_tokens
    seqlen_q = seq.num_scheduled_tokens
    end = start + seqlen_q
    input_ids.extend(seq[start:end])
    cu_seqlens_q.append(cu_seqlens_q[-1] + seqlen_q)
    # ... other batch metadata

# After converting the lists to tensors
set_context(
    True, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k,
    slot_mapping, None, block_tables
)
```

For each sequence, `start = seq.num_cached_tokens` identifies the first token that has not already been processed and stored in the KV cache. The expression `seq[start:end]` selects the tokens scheduled for the current prefill step.

As `input_ids.extend(seq[start:end])` concatenates these token IDs, `cu_seqlens_q.append(cu_seqlens_q[-1] + seqlen_q)` records the cumulative number of scheduled tokens.

In our uncached two-prompt example, prompt A contributes two tokens and prompt B contributes three tokens, producing `cu_seqlens_q = [0, 2, 5]`.

These offsets indicate that prompt A occupies rows 0 and 1, while prompt B occupies rows 2, 3 and 4 of the resulting hidden-state matrix.

**How do these offsets reach the LM head when its only input is `hidden_states`?** The runner and the LM head share batch metadata through `nanovllm.utils.context`, which defines the module-level variable `_CONTEXT` outside any class.

Each GPU process has its own `_CONTEXT`. Within that process, the runner and the LM head access the same variable.

```python
# context.py — simplified to the two fields used here
_CONTEXT = Context()

def set_context(is_prefill, cu_seqlens_q=None):
    global _CONTEXT
    _CONTEXT = Context(is_prefill, cu_seqlens_q)

def get_context():
    return _CONTEXT
```

The `global _CONTEXT` declaration allows `set_context()` to replace the module-level `_CONTEXT` variable with a newly constructed `Context` instance containing the current batch's metadata.

When `ParallelLMHead.forward()` subsequently calls `get_context()`, it retrieves that same `Context` instance, including the `cu_seqlens_q` tensor constructed during `prepare_prefill()`.

```python
# ParallelLMHead.forward — x has shape (5, 1024)
context = get_context()
if context.is_prefill:
    last_indices = context.cu_seqlens_q[1:] - 1  # [2, 5] -> [1, 4]
    x = x[last_indices].contiguous()            # (2, 1024)
```

The slice `context.cu_seqlens_q[1:]` gives the exclusive end offsets `[2, 5]`. Subtracting one converts them into the row indices `[1, 4]` of the final scheduled tokens of prompts A and B.

`x[last_indices]` selects the corresponding contextualised vectors, reducing the hidden-state matrix from $(5,1024)$ to $(2,1024)$. `.contiguous()` ensures a contiguous memory layout without changing its shape or values.

The LM head therefore computes vocabulary logits for only two token vectors rather than all five.

During chunked prefill, the selected row corresponds to the last token of the current chunk. If a sequence's prefill remains incomplete, `Scheduler.postprocess()` discards its sampled token rather than appending it to the sequence.

During decode, `prepare_decode()` supplies only the last token ID of each scheduled sequence to the model's forward pass. Consequently, every row of the hidden-state matrix received by `ParallelLMHead.forward()` already corresponds to the last token of its respective sequence.

The selection operation `x[last_indices]` is therefore unnecessary, and all $B$ contextualised hidden vectors are projected directly into vocabulary space.

#### Construct the LM head and establish weight tying

**How is the vocabulary projection distributed across the four GPUs?** `ParallelLMHead` inherits the vocabulary partitioning and weight construction logic from `VocabParallelEmbedding`.

```python
# Qwen3ForCausalLM.__init__
self.lm_head = ParallelLMHead(config.vocab_size, config.hidden_size)

# embed_head.py
class ParallelLMHead(VocabParallelEmbedding):
    def __init__(self, num_embeddings, embedding_dim, bias=False):
        assert not bias
        super().__init__(num_embeddings, embedding_dim)
```

The expression `super().__init__(num_embeddings, embedding_dim)` invokes `VocabParallelEmbedding.__init__()` with the global vocabulary size of 151936 and hidden dimension of 1024. Throughout the parent constructor, `self` continues to refer to the `ParallelLMHead` instance being constructed.

Using the same partitioning mechanism described in Section 1.1, the parent constructor divides the vocabulary into four intervals and allocates a local weight matrix of shape $(37984,1024)$ on each GPU.

`ParallelLMHead` inherits `weight_loader()` unchanged from `VocabParallelEmbedding`. When the parent constructor executes `self.weight.weight_loader = self.weight_loader`, the inherited method is bound to the `ParallelLMHead` instance and attached to its weight parameter.

Recall that `MergedColumnParallelLinear` and `QKVParallelLinear` also invoke their parent constructors through `super()`, but override `weight_loader()` while inheriting `forward()`.

`ParallelLMHead` overrides `forward()` to compute vocabulary logits from the selected hidden vectors.

With **weight tying**, the LM head computes logits using the same weights the embedding layer uses for token lookup. `Qwen3ForCausalLM.__init__()` links the weights before checkpoint loading.

```python
if config.tie_word_embeddings:
    self.lm_head.weight.data = self.model.embed_tokens.weight.data
```

The `.data` assignment makes the two separate `nn.Parameter` objects share the same local weight storage. Each retains its own bound loader, but loading the embedding weights also populates the LM head's weights. Without weight tying, the two matrices are loaded separately.

#### 2.2 Project the selected hidden states into vocabulary shards

Back in `ParallelLMHead.forward()`, each of the four GPUs holds the two 1024-dimensional contextualised vectors corresponding to the final token of each prompt. Each GPU now projects these vectors onto its own vocabulary partition.

```python
logits = F.linear(x, self.weight)
if self.tp_size > 1:
    all_logits = [torch.empty_like(logits) for _ in range(self.tp_size)] if self.tp_rank == 0 else None
    dist.gather(logits, all_logits, 0)
    logits = torch.cat(all_logits, -1) if self.tp_rank == 0 else None
return logits
```

`F.linear(x, self.weight)` projects the two contextualised hidden vectors from the 1024-dimensional hidden feature space into the local vocabulary space by multiplying the $(2,1024)$ input matrix by the transposed local weight matrix of shape $(1024,37984)$.

On GPU 1, the resulting logit matrix of shape $(2,37984)$ contains one row per sequence and one column per vocabulary ID in the interval $[37984,75968)$.

**Why does the LM head use a gather rather than the all-reduce used by the embedding layer?** During embedding lookup, the four GPUs produce tensors whose corresponding rows and columns represent the same input token positions and hidden features. Summing these tensors reconstructs the complete embedding matrix.

During vocabulary projection, however, corresponding columns on different GPUs represent different vocabulary IDs. Column 0 on GPU 0 contains the logits for vocabulary ID 0, whereas column 0 on GPU 1 contains the logits for vocabulary ID 37984.

The four local logit matrices must therefore be concatenated along the vocabulary dimension rather than summed elementwise. When tensor parallelism is disabled, the entire vocabulary is already local, so gathering and concatenation are unnecessary.

In our four-GPU example, GPU 0 constructs the list `all_logits`, containing four empty tensors of shape $(2,37984)$, one for receiving the local logit matrix from each GPU.

All four GPUs participate in `dist.gather(logits, all_logits, 0)`, which transfers their local logit matrices into the corresponding tensors in GPU 0's `all_logits` list, ordered by rank.

On GPU 0, `torch.cat(all_logits, -1)` concatenates the four matrices along the vocabulary dimension, producing the complete logit matrix of shape $(2,151936)$. `ParallelLMHead.forward()` returns this matrix through `Qwen3ForCausalLM.compute_logits()` and `ModelRunner.run_model()` to `ModelRunner.run()`. On the other three GPUs, it returns `None`.

#### Sample the next token for each sequence and prepare for decode

Only the `ModelRunner` on GPU 0 calls `self.sampler(logits, temperatures)`. This invokes `Sampler.forward()`, which samples one next-token ID from each row of the logit matrix.

```python
# ModelRunner.run — after run_model returns
token_ids = self.sampler(logits, temperatures).tolist() if self.rank == 0 else None
reset_context()
return token_ids
```

Each GPU process calls `reset_context()` to clear its current batch metadata. On GPU 0, `ModelRunner.run()` returns the two sampled token IDs through `ModelRunner.call()` to `LLMEngine.step()`.

Since both prompts have completed prefill, `Scheduler.postprocess()` appends each sampled token ID to its corresponding `Sequence` instance. These are the first tokens of their respective completions.

Assuming neither sequence has finished generating, `ModelRunner.run()` calls `prepare_decode()` on the next step.

```python
# ModelRunner.prepare_decode
input_ids = []
positions = []
for seq in seqs:
    input_ids.append(seq.last_token)
    positions.append(len(seq) - 1)
    # ... other batch metadata
```

Prompt A originally contained two tokens, while prompt B contained three. Their first sampled completion tokens therefore occupy positions 2 and 3, respectively, within their own sequences.

`prepare_decode()` retrieves these two newly generated token IDs through `seq.last_token` and calculates their sequence-relative positions through `len(seq) - 1`.

Since the keys and values of the preceding prompt tokens are already stored in the KV cache, only these two newly generated tokens need to enter the next model forward pass.

The embedding layer consequently produces a $(2,1024)$ input embedding matrix, and the decoder returns a contextualised hidden-state matrix of the same shape. As established in Section 2.1, `ParallelLMHead.forward()` can now project both hidden vectors directly into vocabulary space without performing hidden-state selection.
