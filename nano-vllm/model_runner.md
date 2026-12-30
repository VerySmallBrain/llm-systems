# model_runner.py: GPU execution

:::{admonition} Overview
:class: overview

- Each GPU has its own process, holding its share of the weights and its own KV cache.
- GPU 0's process sends each batch to the others through shared memory.
- The runner turns sequences into tensors, and replays recorded CUDA graphs to speed up decode.
:::

Source file: [engine/model_runner.py](https://github.com/GeeeekExplorer/nano-vllm/blob/main/nanovllm/engine/model_runner.py).

## Device and dtype initialisation

:::{admonition} Question
:class: question

How are model weights allocated on the correct GPU with the correct dtype, even though the layer constructors do not specify either?
:::

Each GPU has its own `ModelRunner` instance executing in a separate Python process. Before constructing the model, the runner establishes the default device and floating-point dtype for that process.

Consider rank 2 in a four-GPU configuration, using `bfloat16` as the model dtype.

```python
# model_runner.py — ModelRunner.__init__()

torch.cuda.set_device(rank)  # Select GPU 2

default_dtype = torch.get_default_dtype()
# Save the previous dtype, e.g. float32.

torch.set_default_dtype(hf_config.dtype)
# New floating-point tensors default to bfloat16.

torch.set_default_device("cuda")
# New tensors default to the selected GPU: cuda:2.

self.model = Qwen3ForCausalLM(hf_config)
load_model(self.model, config.model)
```

`torch.cuda.set_device(rank)` selects the current CUDA device. It does not, by itself, make tensor constructors allocate on that device. `torch.set_default_device("cuda")` establishes CUDA as the default allocation device.

`torch.get_default_dtype()` retrieves the current default floating-point dtype without changing it. The runner saves this value in `default_dtype` so it can be restored later. `torch.set_default_dtype(hf_config.dtype)`, by contrast, changes the default to the model’s configured dtype. New floating-point tensors constructed without an explicit dtype therefore use `bfloat16` in this example. This change is temporary and applies to PyTorch’s global default floating-point dtype within the current process. Existing tensors retain their dtypes both when the default is changed and when it is restored.

### Constructing and loading the parameters

Consider the vocabulary-parallel embedding weights constructed on rank 2.

```python
# embed_head.py — VocabParallelEmbedding.__init__()

self.num_embeddings_per_partition = self.num_embeddings // self.tp_size
# 151936 // 4 = 37984

self.weight = nn.Parameter(
    torch.empty(self.num_embeddings_per_partition, embedding_dim)
)

# Shape: (37984, 1024)
# Device: cuda:2
# Dtype: torch.bfloat16
```

Neither the device nor the dtype needs to be supplied to `torch.empty()`, because the runner has already established both defaults.

The checkpoint reader, by contrast, explicitly loads its tensors onto the CPU.

```python
# loader.py — load_model()

with safe_open(file, "pt", "cpu") as f:
    # ...
    weight_loader(param, f.get_tensor(weight_name))
```

The appropriate checkpoint partition is then selected on the CPU and copied into the parameter's existing GPU storage.

```python
# embed_head.py — VocabParallelEmbedding.weight_loader()

param_data = param.data  # GPU 2, bfloat16

shard_size = param_data.size(0)  # 37984
start_idx = self.tp_rank * shard_size
# 2 × 37984 = 75968

loaded_weight = loaded_weight.narrow(0, start_idx, shard_size)
# CPU checkpoint rows [75968:113952]

param_data.copy_(loaded_weight)
# Copy the local shard into the existing GPU allocation.
```

The destination parameter retains its original device and dtype.

### Restoring the defaults

The runner maintains the CUDA device and model dtype defaults throughout model initialisation, including the allocation of the KV cache and persistent CUDA graph buffers.

```python
# model_runner.py — continuation of __init__()

self.sampler = Sampler()
self.warmup_model()
self.allocate_kv_cache()

if not self.enforce_eager:
    self.capture_cudagraph()

torch.set_default_device("cpu")
torch.set_default_dtype(default_dtype)
# Restore the saved floating-point dtype, e.g. float32.
```

Restoring these defaults does not move or recast tensors that have already been allocated. The model weights, KV cache and CUDA graph buffers remain on their assigned GPU with their original dtypes. The restored defaults affect subsequent allocations that rely on them.

## KV-cache capacity

:::{admonition} Question
:class: question

How many KV-cache blocks can be allocated on each GPU before inference begins, without running out of memory during a forward pass?
:::

Suppose Qwen3-0.6B runs across four GPUs. On each GPU, the runner loads its share of the weights, profiles a prefill pass and estimates how much space remains for cached keys and values. We’ll follow an illustrative 700 MiB allowance through to the cache used by attention layer 12.

```python
# model_runner.py — ModelRunner.__init__()
# Qwen3-0.6B uses four GPUs. This runner loads one rank’s weights.
load_model(self.model, config.model)
self.sampler = Sampler()
# Warm up with the weights already resident on this GPU.
# The temporary tensors peak during prefill. Measure that peak first.
self.warmup_model()
# Suppose 700 MiB remains for the cache. This gives 100 blocks.
self.allocate_kv_cache()
if not self.enforce_eager:
    # The graphs will use the newly assigned cache views.
    self.capture_cudagraph()
```

`warmup_model()` resets the peak allocation statistics and performs a genuine prefill forward pass using dummy token IDs. It computes Q, K and V, attention outputs, MLP activations and other intermediate tensors. The attention layers still have empty cache tensors, so K and V are used for attention but are not written to a persistent KV cache.

```python
# model_runner.py — ModelRunner.warmup_model()
# Profile one GPU with the same dummy batch as the other three ranks.
torch.cuda.empty_cache()
# Start counting from the memory already occupied by the model.
torch.cuda.reset_peak_memory_stats()
max_num_batched_tokens, max_model_len = (
    self.config.max_num_batched_tokens, self.config.max_model_len
)
# min(16,384 batch tokens, 4,096 per sequence) = 4,096.
seq_len = min(max_num_batched_tokens, max_model_len)
# min(16,384 // 4,096, 512) = 4 dummy sequences.
num_seqs = min(max_num_batched_tokens // seq_len, self.config.max_num_seqs)
# Each contains 4,096 copies of token ID 0. All 16,384 positions run.
seqs = [Sequence([0] * seq_len) for _ in range(num_seqs)]
for seq in seqs:
    seq.num_scheduled_tokens = seq_len
# True selects prefill. Q, K and V are computed in every layer.
# No persistent K or V is written because no cache has been allocated.
self.run(seqs, True)
# Release unused allocator memory. The recorded peak is still available.
torch.cuda.empty_cache()
```

Using Nano-vLLM's default limits (16,384 batch tokens, 4,096 tokens per sequence and 512 sequences), `seq_len = 4096` and `num_seqs = 4`. Each GPU's `ModelRunner` constructs four sequences of 4,096 zero-valued token IDs and processes all 16,384 token positions using its own partition of the model.

The four dummy sequences fill the batch token budget. Once their temporary tensors have been released, `allocate_kv_cache()` uses the recorded peak to leave room for another pass of that size.

```python
# model_runner.py — ModelRunner.allocate_kv_cache()
# Qwen3-0.6B, four GPUs. Calculate the capacity on this rank.
config = self.config
hf_config = config.hf_config

# total - free includes all memory already in use on this GPU.
free, total = torch.cuda.mem_get_info()
used = total - free
# peak - current estimates extra memory needed during a forward pass.
peak = torch.cuda.memory_stats()["allocated_bytes.all.peak"]
current = torch.cuda.memory_stats()["allocated_bytes.all.current"]

# 8 KV heads // 4 ranks = 2 local KV heads. Each has 128 features.
num_kv_heads = hf_config.num_key_value_heads // self.world_size
head_dim = getattr(
    hf_config, "head_dim", hf_config.hidden_size // hf_config.num_attention_heads
)
# One block ID spans K and V, 28 layers and 256 positions on this GPU.
# 2 × 28 × 256 × 2 × 128 × 2 bytes = 7 MiB.
block_bytes = (
    2 * hf_config.num_hidden_layers * self.block_size
    * num_kv_heads * head_dim * hf_config.dtype.itemsize
)
# Apply the 90% target, then subtract used memory and the extra peak.
# If 700 MiB remains, 700 // 7 = 100 complete blocks.
config.num_kvcache_blocks = int(
    total * config.gpu_memory_utilization - used - peak + current
) // block_bytes
assert config.num_kvcache_blocks > 0

# This GPU gets a (2, 28, 100, 256, 2, 128) tensor.
# All ranks cover the same 25,600 positions, each with different heads.
self.kv_cache = torch.empty(
    2, hf_config.num_hidden_layers, config.num_kvcache_blocks,
    self.block_size, num_kv_heads, head_dim
)
layer_id = 0
for module in self.model.modules():
    if hasattr(module, "k_cache") and hasattr(module, "v_cache"):
        # At layer 12, select [0, 12] for K and [1, 12] for V.
        # Both views share the original allocation.
        module.k_cache = self.kv_cache[0, layer_id]
        module.v_cache = self.kv_cache[1, layer_id]
        # Advance only once for each pair of K and V views.
        layer_id += 1
```

`used` measures occupied device memory after warmup. `peak` is the maximum memory allocated by PyTorch during warmup, while `current` is the allocation remaining afterwards. Their difference estimates the additional memory required by the forward pass. With a target utilisation $u$ (`config.gpu_memory_utilization`, 0.9 by default), the runner estimates a budget for the cache on this GPU.

$$
M_{\mathrm{cache}}=uM_{\mathrm{total}}-M_{\mathrm{used}}-(M_{\mathrm{peak}}-M_{\mathrm{current}}).
$$

With Qwen3-0.6B partitioned across four GPUs, each GPU computes four of the 16 query heads and stores two of the eight KV heads, each with 128 features. With 28 layers, 256 token positions per block and two bytes per feature, one block ID reserves the following space on each GPU.

$$
\underbrace{2}_{K,V}\times
\underbrace{28}_{\text{layers}}\times
\underbrace{256}_{\text{positions}}\times
\underbrace{2}_{\text{local KV heads}}\times
\underbrace{128}_{\text{features}}\times
\underbrace{2}_{\text{bytes}}
=7\,\mathrm{MiB}.
$$

Integer division by `block_bytes` rounds the capacity down to a whole number of blocks. For an illustrative cache budget of 700 MiB per GPU, this gives $700/7=100$ blocks. Each GPU's `ModelRunner` allocates a local KV-cache tensor of shape $(2,28,100,256,2,128)$. The four GPUs hold different heads for the same 25,600 token positions.

The loop assigns each attention layer its corresponding K and V cache views, without allocating new storage. For layer 12, `module.k_cache` is a view of `self.kv_cache[0, 12]` and `module.v_cache` is a view of `self.kv_cache[1, 12]`. A write into block 7 through either view updates the corresponding region of that GPU’s original allocation.

Each model runner independently calculates its KV-cache capacity using the memory statistics of its own GPU.

However, the scheduler on rank 0 constructs the block manager using rank 0's calculated capacity. The implementation does not explicitly calculate the minimum capacity across the participating GPUs.

For example, if rank 0 allocates 100 blocks and rank 2 allocates only 96, physical block ID 99 is valid on rank 0 but not on rank 2. Consequently, the implementation assumes that every GPU has sufficient local cache capacity to accommodate the block IDs assigned by rank 0.

## Multi-GPU coordination

:::{admonition} Question
:class: question

How does one scheduling decision result in coordinated execution across four GPUs?
:::

Suppose the scheduler selects A and B for prefill on a machine with four GPUs. Only rank 0 makes this scheduling decision. It needs to tell the other three ranks which method to execute and which arguments to pass to it.

Rank 0 communicates the method's name, not the function itself. For this batch, the method name is the string `"run"` and its arguments are the sequence list `[A, B]` and the Boolean `True`. These form the command `["run", [A, B], True]`. Rank 0 serialises the command into bytes with `pickle.dumps()`, writes those bytes into the common CPU memory through `self.shm.buf` (a view of the shared memory), and signals the workers.

Each worker reads the same bytes, reconstructs the command in its own Python process and invokes the named method on its own runner. All four ranks then execute the same batch on their respective GPUs. The shared memory communicates what to compute; NCCL coordinates the GPU tensor computations.

The following trace illustrates rank 2 as a representative worker. Ranks 1 and 3 follow exactly the same path.

`LLMEngine.__init__()` has already started one process for each of ranks 1, 2 and 3. Each has its own event, and rank 0 holds the list of all three. [llm_engine.py](llm_engine.md#start-the-worker-processes) shows how both are created. We join the four processes as they construct their runners.

```python
# model_runner.py — ModelRunner.__init__()
# dist is torch.distributed. The four ranks join one NCCL process group.
# NCCL handles collective GPU operations, such as all-reduce.
# localhost:2333 is the rendezvous address; world_size = 4.
# Each process identifies itself by rank (0, 1, 2 or 3).
dist.init_process_group(
    "nccl", "tcp://localhost:2333", world_size=self.world_size, rank=rank
)
# Each rank selects its own device. Rank 2 uses GPU 2.
torch.cuda.set_device(rank)

# ...
# After loading the model and allocating the cache, connect the workers.
if self.world_size > 1:
    if rank == 0:
        # Create one named 1 MiB CPU buffer accessible by all four processes.
        # It carries commands such as ["run", [A, B], True],
        # not model weights, activations or KV caches.
        self.shm = SharedMemory(name="nanovllm", create=True, size=2**20)
        # Wait until all four ranks reach this synchronisation point.
        # Rank 0 reaches it only AFTER creating the shared buffer.
        dist.barrier()
    else:
        # Rank 2 (like ranks 1 and 3) waits at the same collective barrier.
        # No rank can pass until all four arrive, so the buffer must exist.
        dist.barrier()
        # Open the SAME named CPU buffer; do not create a new buffer.
        self.shm = SharedMemory(name="nanovllm")
        # Wait for commands using this worker's own event.
        # Its model and KV cache remain on GPU 2.
        self.loop()
```

**GPU communication and initialisation.** `dist.init_process_group()` establishes a four-rank NCCL communication group. The rendezvous address lets the processes join the same group and identify their ranks. During model computation, NCCL performs collectives on GPU tensors, such as summing the four partial results of a row-parallel projection. The call to `dist.barrier()` is also a collective: every participating rank must reach it before any can continue. Because rank 0 calls the barrier only after creating the shared segment, the three workers cannot attempt to open it before it exists. This barrier synchronises initialisation; it does not carry the batch command.

**Shared memory and its buffer.** Ordinarily, separate Python processes have separate memory spaces. Rank 0 creates an operating-system shared-memory segment called `nanovllm` with a capacity of $2^{20}=1{,}048{,}576$ bytes (1 MiB). The other three processes open the existing segment by name. Each process has its own Python `SharedMemory` object, stored as `self.shm`, but those objects refer to the same underlying CPU memory region.

The `.buf` property of a `SharedMemory` object exposes a Python `memoryview` over that region. It is a byte-addressable view, not a separate byte array or a copy of the segment. Consequently, writing to `self.shm.buf[4:n+4]` on rank 0 changes the very same bytes that the workers read through their own `self.shm.buf` views. This is how the four Python processes communicate the batch command without sharing their model objects, GPU weights or KV caches.

Once the workers are waiting, `LLMEngine.step()` can send the selected batch through the rank 0 runner.

```python
# llm_engine.py — LLMEngine.step()
# The scheduler on rank 0 returned seqs = [A, B], is_prefill = True.
# Ask all ranks to process A and B in that order.
token_ids = self.model_runner.call("run", seqs, is_prefill)
```

Here `seqs` holds A followed by B, and `is_prefill` is `True`. Rank 0 invokes `call()` directly with `"run"` and these two arguments. Ranks 1, 2 and 3 invoke the same method after receiving the command from rank 0.

```python
# model_runner.py — ModelRunner.call()
# Each of the four ranks eventually calls call("run", [A, B], True).
def call(self, method_name, *args):
    # method_name = "run"; *args collects ([A, B], True) into a tuple.
    if self.world_size > 1 and self.rank == 0:
        # Rank 0 writes the command. All three workers skip this branch.
        # *args unpacks the tuple into the two arguments [A, B] and True.
        self.write_shm(method_name, *args)
    # Look up the runner's method by name; None is the default if absent.
    # Here, getattr(self, "run", None) returns this runner's bound self.run.
    method = getattr(self, method_name, None)
    # Unpack the two arguments: equivalent to self.run([A, B], True).
    return method(*args)
```

`call()` is a generic method dispatcher. Its first argument identifies which method to run by name; the remaining arguments are collected into the tuple `args = ([A, B], True)`. On rank 0, it first forwards that name and those arguments to `write_shm()` to notify the workers. Writing the command does not execute the method for them: each worker will resolve the name to a bound method on its own runner when it calls `call()`.

```python
# model_runner.py — ModelRunner.write_shm()
# One writer, rank 0, distributes a prefill batch to three workers.
def write_shm(self, method_name, *args):
    # Only rank 0 can write to the common command buffer.
    assert self.world_size > 1 and self.rank == 0
    # method_name = "run"; args = ([A, B], True).
    # Unpack args to form ["run", [A, B], True].
    # pickle.dumps converts this Python list and its elements into bytes.
    # Separate processes cannot share references to rank 0's Python objects.
    data = pickle.dumps([method_name, *args])
    n = len(data)  # Number of serialised bytes, not the number of sequences.

    # self.shm.buf is a memoryview over the 1 MiB shared CPU region.
    # Reserve bytes 0–3 for the message length (a four-byte integer).
    # "little" stores the least significant byte first.
    self.shm.buf[0:4] = n.to_bytes(4, "little")
    # Write the n-byte message immediately after that length prefix.
    self.shm.buf[4:n+4] = data
    # On rank 0, self.event is the list of all three worker events.
    # Only after writing the complete message, wake each worker.
    for event in self.event:
        event.set()
```

**Serialisation and the length prefix.** The command `["run", [A, B], True]` is a Python list containing a string, two sequence objects in a nested list, and a Boolean. A shared-memory buffer holds bytes rather than Python object references, so `pickle.dumps()` serialises that list and its contents into a `bytes` object. The sequence objects contribute their serialised fields, described in {doc}`sequence.py <sequence>`. `n = len(data)` gives the number of bytes in this particular command.

The segment always has a capacity of 1 MiB, but a serialised command can have a different length on each step. Rank 0 uses a simple message format: four bytes containing the message length, followed immediately by the message itself. For example, if the serialised command were 300 bytes, `n.to_bytes(4, "little")` would represent 300 as the four bytes `[44, 1, 0, 0]`. Bytes `[0:4]` hold that length and bytes `[4:304]` hold the payload. A worker can recover exactly the message for that step without reading the unused portion of the segment or any bytes left over from a longer previous message.

**What if the command does not fit in the segment?** Rank 0 does not check. If `data` is longer than the space left in `self.shm.buf`, the assignment raises a `ValueError`. With the default limits, prompts with nothing cached stay far below 1 MiB, because a prefill batch computes at most 16,384 positions. A shared prefix changes this. During prefill, `__getstate__()` sends every token ID of a sequence, including those whose keys and values are already cached. A batch of 300 prompts that share 2,048 cached tokens and add 50 each computes only 15,000 positions, but its command takes about 2.6 MB. Setting `enforce_eager=True` does not help, because rank 0 writes the command before any runner reaches `run_model()`.

**Notifying the workers.** Writing the bytes alone does not tell a worker that a new command is ready. After both writes, rank 0 calls `set()` on each of its three events, setting the notification flag for each worker. Each worker waiting on its own event is now free to read the complete command.

```python
# model_runner.py — ModelRunner.loop()
# Rank 2 created its runner once. It reuses it for every batch.
def loop(self):
    while True:
        # Wait for rank 0, then receive "run" and the arguments [[A, B], True].
        method_name, args = self.read_shm()
        # args is [[A, B], True]; *args unpacks it into two arguments.
        # This expands to self.call("run", [A, B], True) on rank 2.
        self.call(method_name, *args)
        # After running the batch, wait again unless told to exit.
        if method_name == "exit":
            break
```

All three workers entered `loop()` during construction and remain in it across calls to the model. Their call to `read_shm()` invokes `self.event.wait()`. If the flag is clear, the worker blocks; if rank 0 has already set the flag, the call can proceed immediately. The event identifies that a command is ready, while the shared-memory buffer contains the command itself.

```python
# model_runner.py — ModelRunner.read_shm()
# Rank 2 shares the command buffer but has its own event.
def read_shm(self):
    # Only worker ranks (1, 2, 3) read the shared command.
    assert self.world_size > 1 and self.rank > 0
    # Block until rank 0 sets this worker's event after writing the message.
    self.event.wait()
    # Decode the same four-byte length prefix that rank 0 wrote.
    n = int.from_bytes(self.shm.buf[0:4], "little")
    # Read exactly n payload bytes, ignoring any unused part of the buffer.
    # pickle.loads converts the bytes back into ["run", [A, B], True],
    # reconstructing A and B from their serialised states in this process.
    # Extended unpacking assigns "run" to method_name and the rest to args:
    # args = [[A, B], True].
    method_name, *args = pickle.loads(self.shm.buf[4:n+4])
    # Clear the event flag (not the buffer); wait again on the next read.
    self.event.clear()
    # Return "run" and [[A, B], True] to loop().
    return method_name, args
```

The worker reverses the writer's protocol. `int.from_bytes()` reads the same four-byte length prefix and converts it back to the integer `n`. `pickle.loads()` then interprets the following `n` bytes and reconstructs independent Python objects in the worker's process. Unpacking separates the method name `"run"` from the remaining argument list `[[A, B], True]`. Clearing the event resets the worker's notification flag for the next command; it does not erase the shared-memory bytes.

Each worker then enters `call()` through `loop()` and skips `write_shm()` because its rank is nonzero.

With `method_name = "run"`, `getattr(self, method_name, None)` returns the bound method `self.run`. The method already carries its local `ModelRunner` instance, so `method(*args)` supplies only `seqs` and `is_prefill`. All four runners process the same positions in the same order using their own model weights and KV caches.

The command in shared memory changes from one batch to the next. Each worker’s `self.model` and `self.kv_cache` remain on its GPU as `loop()` waits for the next command.

Although all four ranks execute the model, only rank 0 receives the complete vocabulary logits and performs sampling.

```python
# model_runner.py — ModelRunner.run()

temperatures = self.prepare_sample(seqs) if self.rank == 0 else None
# Only rank 0 constructs the float32 temperature tensor.

logits = self.run_model(input_ids, positions, is_prefill)
# All ranks participate; complete vocabulary logits reach rank 0.

token_ids = self.sampler(logits, temperatures).tolist() if self.rank == 0 else None
# Only rank 0 samples and returns the new token IDs.
```

This also explains why the sequence's sampling temperature is not included in its serialised state. The worker ranks do not perform sampling and therefore do not require this information.

## Input tensors and attention context construction

:::{admonition} Question
:class: question

How does the model runner convert scheduled sequences into the tensors and metadata required for the forward pass?
:::

The scheduler determines which tokens require computation. The model runner converts those decisions into input token IDs, sequence-relative positions and the metadata required to locate and attend to cached keys and values.

### Preparing a prefill batch

Consider the established two-sequence example with a block size of 256.

Sequence A contains two uncached prompt tokens and has been assigned physical block 3. Sequence B contains 259 prompt tokens, of which the first 256 are cached. Its block table is `[7, 11]`.

Only five new tokens require computation.

```python
# model_runner.py — ModelRunner.prepare_prefill()

input_ids = []
positions = []
cu_seqlens_q = [0]
cu_seqlens_k = [0]
max_seqlen_q = 0
max_seqlen_k = 0
slot_mapping = []
block_tables = None

for seq in seqs:
    start = seq.num_cached_tokens       # A: 0; B: 256
    seqlen_q = seq.num_scheduled_tokens # A: 2; B: 3
    end = start + seqlen_q              # A: 2; B: 259
    seqlen_k = end                     # A: 2; B: 259

    input_ids.extend(seq[start:end])
    # [A0, A1, B256, B257, B258]

    positions.extend(range(start, end))
    # [0, 1, 256, 257, 258]

    cu_seqlens_q.append(cu_seqlens_q[-1] + seqlen_q)
    # [0, 2, 5]

    cu_seqlens_k.append(cu_seqlens_k[-1] + seqlen_k)
    # [0, 2, 261]

    max_seqlen_q = max(seqlen_q, max_seqlen_q)  # Final: 3
    max_seqlen_k = max(seqlen_k, max_seqlen_k)  # Final: 259
```

The input tensors contain only the newly scheduled tokens. However, the attention metadata must account for all preceding positions that those tokens can attend to, including the 256 cached positions of B.

### Constructing the physical slot mapping

For each newly computed token, the runner must identify where its key and value will be written.

For A, its two tokens occupy offsets 0 and 1 of physical block 3, giving slots 768 and 769. For B, the three newly scheduled tokens occupy offsets 0, 1 and 2 of physical block 11, giving slots 2816, 2817 and 2818.

```python
slot_mapping = [768, 769, 2816, 2817, 2818]
```

#### Boundary case — a scheduled chunk crosses two blocks

Suppose B instead contains 270 tokens, with its first 250 positions already cached through chunked prefill. The next pass processes the remaining 20 tokens.

```python
# model_runner.py — continuation of prepare_prefill()
# Inside the loop over scheduled sequences.

# start = 250, end = 270
# seq.block_table = [7, 11]

if not seq.block_table:  # During warmup, no cache is allocated.
    continue

start_block = start // self.block_size
# 250 // 256 = 0

end_block = (end + self.block_size - 1) // self.block_size
# (270 + 255) // 256 = 2

for i in range(start_block, end_block):
    slot_start = seq.block_table[i] * self.block_size
    # i = 0: 7 × 256 = 1792
    # i = 1: 11 × 256 = 2816

    if i == start_block:
        slot_start += start % self.block_size
        # i = 0: 1792 + 250 = 2042

    if i != end_block - 1:
        slot_end = seq.block_table[i] * self.block_size + self.block_size
        # i = 0: 1792 + 256 = 2048
    else:
        slot_end = seq.block_table[i] * self.block_size + end - i * self.block_size
        # i = 1: 2816 + 270 - 256 = 2830

    slot_mapping.extend(range(slot_start, slot_end))
    # i = 0: range(2042, 2048)
    # i = 1: range(2816, 2830)
```

The first block receives six new tokens at slots 2042–2047. The second receives fourteen new tokens at slots 2816–2829.

This is why the runner must calculate the starting offset and final stopping position separately.

### Constructing the block tables

Returning to the original A and B example:

```python
# model_runner.py — prepare_prefill()

if cu_seqlens_k[-1] > cu_seqlens_q[-1]:
    # 261 > 5: some preceding positions are cached.
    block_tables = self.prepare_block_tables(seqs)
```

When all required keys and values are computed during the current prefill, the attention kernel can read them directly from the newly calculated tensors. Otherwise, it needs the physical block tables to locate the cached representations. This includes cached positions from an earlier chunk of the same prompt, not just prefix reuse between requests.

```python
# model_runner.py — prepare_block_tables()

max_len = max(len(seq.block_table) for seq in seqs)
# max(1, 2) = 2

block_tables = [
    seq.block_table + [-1] * (max_len - len(seq.block_table))
    for seq in seqs
]

# A: [3] + [-1] * (2 - 1) = [3, -1]
# B: [7, 11] + [-1] * (2 - 2) = [7, 11]

block_tables = torch.tensor(
    block_tables, dtype=torch.int32, pin_memory=True
    # Default device restored to CPU during initialisation.
    # pin_memory=True makes this CPU allocation page-locked.
).cuda(non_blocking=True)  # Transfer to the runner's current GPU.

return block_tables
```

The padding allows block tables of different lengths to be represented as one rectangular tensor.

### Transferring the inputs to the GPU

After initialisation, the default device has been restored to CPU. During ordinary inference, the constructed Python lists are converted into CPU tensors and subsequently transferred to the runner's selected GPU.

```python
# model_runner.py — prepare_prefill()

# torch.set_default_device("cpu") was called during initialisation.
# Each torch.tensor(...) below first allocates a CPU tensor.
# .cuda(...) then transfers it to this rank's current GPU.

input_ids = torch.tensor(
    input_ids, dtype=torch.int64, pin_memory=True
).cuda(non_blocking=True)  # Five token IDs.

positions = torch.tensor(
    positions, dtype=torch.int64, pin_memory=True
).cuda(non_blocking=True)  # [0, 1, 256, 257, 258]

# Attention lengths and cache indices use int32.
cu_seqlens_q = torch.tensor(
    cu_seqlens_q, dtype=torch.int32, pin_memory=True
).cuda(non_blocking=True)  # [0, 2, 5]

cu_seqlens_k = torch.tensor(
    cu_seqlens_k, dtype=torch.int32, pin_memory=True
).cuda(non_blocking=True)  # [0, 2, 261]

slot_mapping = torch.tensor(
    slot_mapping, dtype=torch.int32, pin_memory=True
).cuda(non_blocking=True)  # [768, 769, 2816, 2817, 2818]
```

`pin_memory=True` does not select the CPU. It allocates the CPU tensor in page-locked memory, permitting efficient asynchronous transfers to the GPU. `non_blocking=True` allows the CPU to initiate the transfer without explicitly waiting for its completion.

### Storing and consuming the context

Not all constructed tensors are passed as arguments to the model's forward method.

```python
# model_runner.py — prepare_prefill()

set_context(
    True,
    cu_seqlens_q, cu_seqlens_k,  # [0, 2, 5], [0, 2, 261]
    max_seqlen_q, max_seqlen_k,  # 3, 259
    slot_mapping, None, block_tables
    # Slots: [768, 769, 2816, 2817, 2818]
    # context_lens = None; block_tables = [[3, -1], [7, 11]]
)

return input_ids, positions
# Five token IDs and their five sequence-relative positions.
```

The model receives the input IDs and positions directly, while attention-related metadata is stored in the process-local context.

```python
# context.py

@dataclass(slots=True)
class Context:
    is_prefill: bool = False
    cu_seqlens_q: torch.Tensor | None = None
    cu_seqlens_k: torch.Tensor | None = None
    max_seqlen_q: int = 0
    max_seqlen_k: int = 0
    slot_mapping: torch.Tensor | None = None
    context_lens: torch.Tensor | None = None
    block_tables: torch.Tensor | None = None

_CONTEXT = Context()  # One module-level variable per Python process.

def get_context():
    return _CONTEXT

def set_context(is_prefill, cu_seqlens_q=None, cu_seqlens_k=None,
                max_seqlen_q=0, max_seqlen_k=0, slot_mapping=None,
                context_lens=None, block_tables=None):
    global _CONTEXT
    # Replace the previous context with this batch's metadata.
    _CONTEXT = Context(
        is_prefill, cu_seqlens_q, cu_seqlens_k, max_seqlen_q,
        max_seqlen_k, slot_mapping, context_lens, block_tables
    )

def reset_context():
    global _CONTEXT
    _CONTEXT = Context()  # Restore an empty context.
```

Each GPU process has its own context. The runner constructs it locally from the sequence information received from rank 0. Attention layers and the LM head subsequently retrieve it using `get_context()`.

For example, the LM head obtains the final scheduled hidden-state indices from `cu_seqlens_q = [0, 2, 5]`, giving rows 1 and 4.

```python
# model_runner.py — run() and run_model() (eager path excerpts)

input_ids, positions = self.prepare_prefill(seqs) if is_prefill else self.prepare_decode(seqs)
# ... prepare sampling temperatures
logits = self.run_model(input_ids, positions, is_prefill)

# run_model(): the primary inputs are explicit model arguments.
return self.model.compute_logits(self.model(input_ids, positions))
```

The token IDs are consumed by the embedding layer, and the positions by RoPE. The context provides execution metadata to the attention layers and LM head without requiring every intermediate forward method to receive all these fields as arguments.

This is a design choice: the input tensors could have been stored in `Context` too, but the developer chose to keep the model's primary inputs explicit.

**`@torch.inference_mode()`.** Both `run_model()` and `capture_cudagraph()` carry this decorator, which the excerpts leave out. It tells PyTorch that no gradients will be calculated. PyTorch then stops recording operations for a backward pass and does not keep the intermediate tensors that such a pass would need. The model’s weights are `nn.Parameter` objects, which ask for gradients by default, so without the decorator every forward pass would use that extra memory.

### Contrasting decode preparation

After the original prefill, suppose A and B have sampled tokens $A_2$ and $B_{259}$. The scheduler has appended these IDs, so A now has three known tokens and B has 260. The runner derives the new metadata from these updated sequence objects.

```python
# model_runner.py — ModelRunner.prepare_decode()

input_ids = []
positions = []
slot_mapping = []
context_lens = []

for seq in seqs:
    input_ids.append(seq.last_token)
    # After A: [A2]
    # After B: [A2, B259]

    positions.append(len(seq) - 1)
    # After A: [2]
    # After B: [2, 259]

    context_lens.append(len(seq))
    # After A: [3]
    # After B: [3, 260]
    # Includes the new token whose K/V will be written.

    slot_mapping.append(
        seq.block_table[-1] * self.block_size
        + seq.last_block_num_tokens - 1
    )
    # A: 3 × 256 + 3 - 1 = 770
    # B: 11 × 256 + 4 - 1 = 2819
    # After A: [770]
    # After B: [770, 2819]
```

These four lists are constructed afresh for each decode batch. They do not retain values from the previous forward pass.

Because each sequence contributes exactly one new query during decode, cumulative query lengths are no longer required. Instead, the context supplies the individual context lengths and physical block tables.

```python
# model_runner.py — prepare_decode() (after tensor conversion)

block_tables = self.prepare_block_tables(seqs)
# [[3, -1], [7, 11]] — unchanged in this particular example.

set_context(
    False,                     # Decode mode.
    slot_mapping=slot_mapping, # [770, 2819]
    context_lens=context_lens, # [3, 260]
    block_tables=block_tables  # [[3, -1], [7, 11]]
)
# New Context: cu_seqlens_q and cu_seqlens_k are None;
# max_seqlen_q and max_seqlen_k default to 0.

return input_ids, positions    # [A2, B259], [2, 259]
```

After execution and sampling, `reset_context()` clears the batch-specific metadata. The persistent model weights and KV cache remain on the GPU.

## CUDA graph capture and replay

:::{admonition} Question
:class: question

How can the same CUDA graph execute different decode batches without recapturing the model's forward pass?
:::

Ordinarily, each model forward pass involves Python dispatching numerous GPU operations. A CUDA graph records these operations so they can be launched again with substantially less CPU dispatch overhead. The recorded operations use fixed tensor shapes and memory addresses, rather than fixed tensor values. Different input data can therefore be copied into the same memory locations before each replay.

### Establishing the captured batch shapes

Return to the preceding decode example. Sequence A has three known tokens and sequence B has 260. Although their context lengths differ substantially, each contributes exactly one new input token to the forward pass. The input hidden states have shape $(2,1024)$, not $(263,1024)$.

If both sequences continue generating, their context lengths become four and 261, but the input hidden-state shape remains $(2,1024)$. This makes decode particularly suitable for CUDA graphs: the number of newly processed tokens depends on the batch size, rather than the individual sequence lengths. The attention kernel receives the context lengths and block tables as tensors whose values can change between replays.

```python
# model_runner.py — ModelRunner.capture_cudagraph()

config = self.config
hf_config = config.hf_config

max_bs = min(self.config.max_num_seqs, 512)
# min(512, 512) = 512

max_num_blocks = (
    config.max_model_len + self.block_size - 1
) // self.block_size
# (4096 + 255) // 256 = 16

input_ids = torch.zeros(max_bs, dtype=torch.int64)
# (512,)

positions = torch.zeros(max_bs, dtype=torch.int64)
# (512,)

slot_mapping = torch.zeros(max_bs, dtype=torch.int32)
# (512,)

context_lens = torch.zeros(max_bs, dtype=torch.int32)
# (512,)

block_tables = torch.zeros(
    max_bs, max_num_blocks, dtype=torch.int32
)
# (512, 16)

outputs = torch.zeros(max_bs, hf_config.hidden_size)
# (512, 1024)

self.graph_bs = [1, 2, 4, 8] + list(range(16, max_bs + 1, 16))
# [1, 2, 4, 8, 16, 32, 48, ..., 512]

self.graphs = {}
self.graph_pool = None
```

With the default configuration, each runner allocates persistent buffers large enough to accommodate 512 simultaneous decode sequences. Each sequence can address up to 16 physical blocks, corresponding to the configured maximum context length of 4,096 tokens. Each output row holds 1,024 hidden features.

During `capture_cudagraph()`, the default device is still CUDA, so all six tensors are allocated on the runner's selected GPU. However, the default floating-point dtype applies only to `outputs`, since the other tensors explicitly specify their dtypes. `input_ids` and `positions` use `int64` for indexing, while `slot_mapping`, `context_lens` and `block_tables` use `int32` to match the attention and cache-kernel interfaces. Only after graph capture does the runner restore the default device and floating-point dtype.

Rather than capture a graph for every possible batch size, the runner captures selected sizes. A batch can use the smallest available graph that accommodates it: three sequences use the four-row graph, five use the eight-row graph, and seventeen use the 32-row graph. This trades off the cost of capturing many graphs against the cost of executing unused rows. Beyond the initial powers of two, the fixed spacing of 16 limits the number of spare rows to at most 15 in the default configuration.

The batch sizes and the 16 columns of `block_tables` are fixed from this point on. [When a batch does not fit the recordings](#when-a-batch-does-not-fit-the-recordings) follows two batches that are too large for them.

### Capturing the model's forward pass

Consider the iteration that captures the four-row graph.

```python
# model_runner.py — continuation of capture_cudagraph()

for bs in reversed(self.graph_bs):
    # Capture order: 512, 496, ..., 16, 8, 4, 2, 1.
    # Follow bs = 4.

    graph = torch.cuda.CUDAGraph()

    set_context(
        False,
        slot_mapping=slot_mapping[:bs],
        context_lens=context_lens[:bs],
        block_tables=block_tables[:bs]
    )
    # Decode mode. Context holds views of the persistent buffers:
    # slot_mapping: (4,)
    # context_lens: (4,)
    # block_tables: (4, 16)

    outputs[:bs] = self.model(input_ids[:bs], positions[:bs])
    # Warmup: execute the four-row decode shape.

    with torch.cuda.graph(graph, self.graph_pool):
        outputs[:bs] = self.model(input_ids[:bs], positions[:bs])
        # Record the GPU operations and the output write.
        # outputs[:4]: (4, 1024)

    if self.graph_pool is None:
        self.graph_pool = graph.pool()
        # Retain the first graph's capture memory pool
        # so subsequent captures can share it.

    self.graphs[bs] = graph
    # Store the four-row graph under key 4.

    torch.cuda.synchronize()
    reset_context()

# Keep the original buffers alive after this function returns.
self.graph_vars = dict(
    input_ids=input_ids,
    positions=positions,
    slot_mapping=slot_mapping,
    context_lens=context_lens,
    block_tables=block_tables,
    outputs=outputs,
)
```

Capture takes place on each GPU after the model weights and KV cache have been allocated and before real requests are processed. At this point, the input IDs and metadata contain dummy values. Their purpose is to establish the shape of the model's forward pass, not to represent actual requests.

There are two distinct warmups. The earlier `warmup_model()` executes a large prefill batch to profile peak runtime memory before KV-cache allocation. The warmup inside `capture_cudagraph()` executes a particular decode shape before recording it. Neither is a graph replay.

The tensors supplied to `set_context()` are views of the persistent buffers. During capture, the attention modules retrieve these views through `get_context()`. Consequently, the recorded GPU operations reference the existing buffer storage.

The model's forward pass includes the QKV projections, RoPE, KV-cache writes, FlashAttention's decode operation, output projections and MLP computations. Their GPU operations are all included in the captured graph. In particular, `flash_attn_with_kvcache()` receives the recorded context-length and block-table tensor addresses. Its GPU kernels can read different values at those addresses and access different physical KV-cache blocks on each replay. The prefill attention function is not captured in this implementation. The graph captures GPU operations, not the Python forward methods themselves.

When `reset_context()` replaces the current Context object, it discards the context's references to the views. The local buffer variables still reference the original tensors during capture; after the function returns, `self.graph_vars` retains those references. Their storage is therefore not deallocated when the context is reset. This is the same reference-lifetime principle seen in `scheduler.py`: removing one reference does not destroy an object while another reference remains.

### Replaying the graph with actual sequence data

Retain sequences A and B from the preceding decode example. To illustrate a batch of three sequences using a four-row graph, suppose the scheduler also selects sequence D, which has 129 known tokens (128 cached positions and one newly scheduled token) in physical block 9. As in {doc}`scheduler.py <scheduler>`, the name skips C, which counts cached positions. This third sequence is only introduced to demonstrate the unused graph row; the states of A and B are unchanged.

During decode, `prepare_decode()` uses three stored Sequence attributes: `last_token`, `num_tokens` and `block_table`. From these, it constructs the input IDs, positions, context lengths, physical slot mappings and padded block tables. Unlike prefill, decode preparation does not consult `num_cached_tokens` or `num_scheduled_tokens`, although both remain part of the Sequence's state. Since each scheduled sequence contributes exactly one query, the cumulative query and key lengths and their maximum lengths are also omitted from the decode context.

```python
# Scheduled Sequence objects: seqs = [A, B, D]

# Illustrative values produced by prepare_decode() before tensor conversion.
input_ids = [seq.last_token for seq in seqs]
# On rank 0, these correspond to:
# [A.token_ids[2], B.token_ids[259], D.token_ids[128]]

positions = [2, 259, 128]
context_lens = [3, 260, 129]

slot_mapping = [770, 2819, 2432]
# A: 3 × 256 + 2 = 770
# B: 11 × 256 + 3 = 2819
# D: 9 × 256 + 128 = 2432

block_tables = [
    [3, -1],
    [7, 11],
    [9, -1]
]
# Shape: (3, 2)
```

The values in `input_ids` are the integer vocabulary token IDs stored in each Sequence's `last_token` attribute, not the position indices used to retrieve them.

Both eager execution and CUDA graph replay reconstruct these input tensors and attention metadata. Eager execution passes the newly constructed input tensors to the model and uses the newly constructed context, whereas graph replay copies their values into the previously allocated buffers. The graph must continue to operate on the memory addresses established during capture.

```python
# model_runner.py — ModelRunner.run_model()

if is_prefill or self.enforce_eager or input_ids.size(0) > 512:
    return self.model.compute_logits(
        self.model(input_ids, positions)
    )

else:
    bs = input_ids.size(0)
    # bs = 3

    context = get_context()
    # Retrieve the newly constructed metadata from prepare_decode().

    graph = self.graphs[
        next(x for x in self.graph_bs if x >= bs)
    ]
    # Select the four-row graph: first captured size >= 3.

    graph_vars = self.graph_vars
    # Same dictionary of persistent capture buffers.

    graph_vars["input_ids"][:bs] = input_ids
    # First three rows: the actual token IDs at
    # A.token_ids[2], B.token_ids[259], D.token_ids[128].

    graph_vars["positions"][:bs] = positions
    # [2, 259, 128, ...]

    graph_vars["slot_mapping"].fill_(-1)

    graph_vars["slot_mapping"][:bs] = context.slot_mapping
    # [770, 2819, 2432, -1, ...]

    graph_vars["context_lens"].zero_()

    graph_vars["context_lens"][:bs] = context.context_lens
    # [3, 260, 129, 0, ...]

    graph_vars["block_tables"][
        :bs, :context.block_tables.size(1)
    ] = context.block_tables
    # Copy the actual (3, 2) block table into the
    # persistent (512, 16) buffer.

    graph.replay()
    # Execute the captured GPU operations for four rows.

    return self.model.compute_logits(
        graph_vars["outputs"][:bs]
    )
    # Select the three actual hidden-state rows: (3, 1024).
```

The indexed assignments overwrite the contents of the persistent buffers without replacing the underlying tensor storage. During replay, the GPU operations read the new values from the recorded memory addresses; the Python model forward methods and their `get_context()` calls are not executed again.

This also explains why the slot-mapping and context-length buffers can be cleared before each replay. Their contents are derived from the current scheduled sequences, not the authoritative sequence state. Clearing these buffers neither deletes token IDs from the Sequence objects nor erases the K/V vectors already stored in the persistent KV cache.

If A, B and D all continue generating and appear in the same order in the next decode pass, the same four-row graph can be replayed again:

```python
# First decode pass:
graph_vars["context_lens"]  # [3, 260, 129, 0, ...]
graph_vars["slot_mapping"]  # [770, 2819, 2432, -1, ...]

# Second decode pass:
graph_vars["context_lens"]  # [4, 261, 130, 0, ...]
graph_vars["slot_mapping"]  # [771, 2820, 2433, -1, ...]
```

The contents change, but the buffers retain the same addresses. **It is the storage that persists, not the derived metadata values.** The newly constructed input and metadata tensors for an individual decode pass may be released once no longer needed; the persistent graph buffers remain available for subsequent passes.

### Handling the unused fourth row

The four-row graph processes one more row than the actual batch requires. The fourth row may contain a stale input ID and position. Its context length is zero, however, and its slot mapping is -1.

The cache-writing kernel explicitly checks the assigned slot before loading or writing the row's K and V data:

```python
# attention.py — store_kvcache_kernel()

idx = tl.program_id(0)
slot = tl.load(slot_mapping_ptr + idx)

# idx = 0: slot = 770
# idx = 1: slot = 2819
# idx = 2: slot = 2432
# idx = 3: slot = -1

if slot == -1: return
# The unused fourth row cannot write to the KV cache.
```

FlashAttention receives a context length of zero for the unused row. For actual rows, the context lengths determine which cache positions are valid, so unused block-table entries beyond those lengths need not be cleared.

Finally, `graph_vars["outputs"][:bs]` selects only the three actual hidden states. The vocabulary projection and sampling run outside the graph. If a subsequent batch contains two sequences, the runner selects the two-row graph instead. A sequence may move to a different batch row because its block table moves with it; the cached K and V vectors remain in their assigned physical blocks.

### When a batch does not fit the recordings

Everything recorded at startup has a fixed size, but the scheduler chooses a batch without checking those sizes. **What happens when a decode batch is too large?** There are two ways for this to happen, and both raise an error.

**Case 1 — Too many sequences.** Set `max_num_seqs=100` and let 97 sequences decode together.

1. At startup, `capture_cudagraph()` records the sizes 1, 2, 4, 8, 16, 32, 48, 64, 80 and 96. The next size would be 112, which is above 100, so the list ends at 96.
2. The scheduler may select up to 100 running sequences, so it selects all 97.
3. `prepare_decode()` builds inputs with 97 rows.
4. `run_model()` looks for a recorded size of at least 97. There is none, so `next()` raises `StopIteration`.

**Case 2 — Too many blocks.** Keep the default `max_model_len` of 4,096 and submit one prompt with 4,096 tokens.

1. At startup, the `block_tables` buffer receives 16 columns, one for each block of a 4,096-token sequence.
2. Prefill fills 16 blocks. It runs the model directly, so it uses neither the graphs nor the buffer.
3. The first sampled token is the sequence's 4,097th. The scheduler never reads `max_model_len`, so `may_append()` assigns a seventeenth block.
4. `prepare_decode()` builds a block table of shape $(1,17)$.
5. `run_model()` finds the one-row graph, then copies 17 entries into a row with room for 16. The assignment raises a `RuntimeError`.

Both cases fail in the same function. The comments follow them through it twice, with eager mode on and off.

```python
# model_runner.py — ModelRunner.run_model()
# Case 1: input_ids has 97 rows.
# Case 2: context.block_tables has 17 columns.

if is_prefill or self.enforce_eager or input_ids.size(0) > 512:
    # EAGER ON: both cases return here.
    # The model uses the new tensors, whatever their size.
    return self.model.compute_logits(self.model(input_ids, positions))

else:
    # EAGER OFF: both cases continue to the recordings.
    bs = input_ids.size(0)
    # Case 1: bs = 97. Case 2: bs = 1.
    context = get_context()

    # Case 1 FAILS HERE. The largest recorded size is 96.
    # Case 2 selects the one-row graph and continues.
    graph = self.graphs[next(x for x in self.graph_bs if x >= bs)]

    graph_vars = self.graph_vars
    # ... copy the IDs, positions, slots and context lengths

    # Case 2 FAILS HERE. [:1, :17] of a buffer with 16
    # columns gives 16 columns, but the table has 17.
    graph_vars["block_tables"][:bs, :context.block_tables.size(1)] = context.block_tables

    graph.replay()
    # ... compute the logits
```

**Where does eager mode avoid the errors?** At the first condition. With `enforce_eager=True`, `run_model()` returns before it looks for a graph or copies anything into a buffer, so neither failing line runs. The model instead reads the tensors that `prepare_decode()` has just built for this batch, and those always have the right size. The runner also skips `capture_cudagraph()` at startup, so there are no recordings to outgrow. The cost is speed, because Python launches every operation again on each decode step.

To keep the recordings and avoid both errors, set `max_num_seqs` to a multiple of 16, or to 8 or less, and keep each prompt plus its `max_tokens` within `max_model_len`.
