# Trace: one training step

:::{admonition} Overview
:class: overview

- One example of five tokens goes through the forward pass, the backward pass and the update.
- Each function appears once, in the order it runs, with the values it receives, returns and overwrites.
- On this first step, only half of the adapters receive a gradient. The other half have to wait for the second.
:::

The other chapters explain how each function works. This one follows a single step through all of them and fills in the values. Where the reason matters, the text links to the chapter that explains it.

## The example

:::{admonition} Question
:class: question

What does each function receive, return and overwrite as one training example goes through the model and back?
:::

P has five token IDs, $T_0$ to $T_4$. The first two are the prompt, so their labels are ignored. The model is Llama-2-7B in 4 bits, with adapters of rank 16 on all seven projections of every layer.

```python
# Training script: one step
input_ids      = [[T0, T1, T2, T3, T4]]        # (1, 5)
labels         = [[-100, -100, T2, T3, T4]]    # (1, 5)

loss = model(input_ids = input_ids, labels = labels).loss
loss.backward()
optimizer.step()
```

This is the first step of training. PEFT has just created the adapters. Every `lora_A` holds small random values, between $-1/64$ and $1/64$ for a projection with 4096 inputs, and **every `lora_B` holds zeros**. {doc}`llama.py <llama>` derives the range.

Gradient checkpointing is on, which is the default, so each layer runs forward twice. Three markers in the code show which pass a comment belongs to.

- `[F]` is the first forward pass. Nothing inside a layer is recorded.
- `[R]` is the second forward pass through a layer, just before its backward pass.
- `[B]` is the backward pass.

| Stage | Pass | What runs | Comes out |
| --- | --- | --- | --- |
| 1 | `[F]` | Embedding, then layers 0 to 31 | Hidden states, $(1,5,4096)$ |
| 2 | `[F]` | Final norm, LM head and loss | One number |
| 3 | `[B]` | Loss, LM head and final norm | Gradient of layer 31's output |
| 4 | `[R]`, `[B]` | Layer 31, then 30, down to layer 0 | 448 adapter gradients |
| 5 | | The optimiser | New adapters |

## `LlamaForCausalLM_fast_forward()`: the whole forward pass

The PEFT wrapper passes its arguments on without changing them. Execution enters the function that calls everything else in `[F]`. Read it first for what goes in and comes out. The sections after it go inside each call.

```python
# llama.py — LlamaForCausalLM_fast_forward()
# self is model.model.
# Stages 1 and 2: 32 layers and the final norm.
outputs = self.model(
    input_ids=input_ids,
    causal_mask=causal_mask,
    attention_mask=attention_mask,
    # None. The rotation will count from 0.
    position_ids=position_ids,
    # ...
)

# [F] (1, 5, 4096)
hidden_states = outputs[0]
# [F] (1, 5, 32000) in bfloat16.
# Frozen, no adapters.
logits = self.lm_head(hidden_states)

loss = None
# labels were given, so enter this branch.
if labels is not None:
    shift_logits = logits
    # ...
    # [F] [[-100, T2, T3, T4, -100]]
    shift_labels = torch.hstack((labels[..., 1:], self.extra_ignored_labels[:labels.shape[0]]))
    # [F] One number, the mean over
    # T2, T3 and T4.
    loss = fast_cross_entropy_loss(
        logits = shift_logits,
        labels = shift_labels,
    )
# ...
# The caller holds the same logits
# tensor as the loss.
return CausalLMOutputWithPast(
    loss=loss,
    logits=logits,
    # ...
)
```

`self.model` is the `LlamaModel` instance, so the first call enters `LlamaModel_fast_forward()`.

## `LlamaModel_fast_forward()`: through the 32 layers

```python
# llama.py — LlamaModel_fast_forward()
# self is model.model.model.
# 1, 5
batch_size, seq_length = input_ids.shape
# ...
# [F] (1, 5) -> (1, 5, 4096). Frozen.
# A hook marks the result as needing a gradient.
inputs_embeds = self.embed_tokens(input_ids)
# ...
hidden_states = inputs_embeds
# ...
for idx, decoder_layer in enumerate(self.layers):
    # ...
    # Both are True, so take
    # the checkpointed route.
    if self.gradient_checkpointing and self.training:
        # ...
        # [F] Keep hidden_states
        # and run the layer.
        layer_outputs = torch.utils.checkpoint.checkpoint(
            create_custom_forward(decoder_layer),
            hidden_states,
            # ...
        )
    # ...
    # [F] (1, 5, 4096),
    # the input of the next layer.
    hidden_states = layer_outputs[0]
# [F] The 65th norm of this pass.
hidden_states = fast_rms_layernorm(self.norm, hidden_states)
```

`checkpoint()` stores the input of each layer and nothing from inside it. When the loop ends, 32 tensors of shape $(1,5,4096)$ are waiting for the backward pass. [Make sure the gradient has a path](llama.md#make-sure-the-gradient-has-a-path) explains the hook on the embedding.

## `LlamaDecoderLayer_fast_forward()`: one layer

Every layer runs the same code with different weights. The two forward passes compute the same values, so most comments below are marked `[F, R]`.

```python
# llama.py — LlamaDecoderLayer_fast_forward()
# [F, R] (1, 5, 4096), the residual stream.
residual = hidden_states

# [F, R] A new tensor. Call it M1.
hidden_states = fast_rms_layernorm(self.input_layernorm, hidden_states)

# Self Attention
# [F, R] Expands four 4-bit weights,
# one at a time.
hidden_states, self_attn_weights, present_key_value = self.self_attn(
    hidden_states=hidden_states,
    # ...
)
hidden_states = residual + hidden_states

# Fully Connected
residual = hidden_states
# [F, R] Another new tensor. Call it M2.
hidden_states = fast_rms_layernorm(self.post_attention_layernorm, hidden_states)
# [F, R] Expands three more.
hidden_states = self.mlp(hidden_states)
hidden_states = residual + hidden_states
```

M1 and M2 are followed by name because their memory is used again on the way back.

### Normalise

```python
# rms_layernorm.py — Fast_RMS_Layernorm.forward()
# [F, R] (1, 5, 4096) -> (5, 4096)
X = X.view(-1, dim)
n_rows, n_cols = X.shape
# 4096, 8
BLOCK_SIZE, num_warps = calculate_settings(n_cols)
# [F, R] This memory is M1
# (or M2, the second time).
Y = torch.empty((n_rows, n_cols), dtype = X.dtype, device = "cuda")

# [F, R] One scale for each token.
r = torch.empty(n_rows, dtype = torch.float32, device = "cuda")
# [F, R] Five programs, one for each token.
_rms_layernorm_forward[(n_rows,)](
# ...
# [F] Discarded with the rest of the layer.
# [R] Kept until this layer's backward pass.
ctx.save_for_backward(X, W, r)
return Y.view(*shape)
```

The saved `X` is the residual stream, and the output goes to M1.

### Project to queries, keys and values

```python
# fast_lora.py — LoRA_QKV.forward()
# [F, R] X is M1.
# Each call expands one weight to 32
# MiB and frees it.
Q = matmul_lora(X, QW, QW_quant, QA, QB, QS)
K = matmul_lora(X, KW, KW_quant, KA, KB, KS)
V = matmul_lora(X, VW, VW_quant, VA, VB, VS)
# ...
# [R] A reference to M1.
ctx.save_for_backward(X, QA, QB, KA, KB, VA, VB,)
return Q, K, V
```

Each call to `matmul_lora()` computes both paths. On this step the second one adds nothing.

```python
# fast_lora.py — matmul_lora(), for the queries
# [F, R] (5, 4096) @ (4096, 4096) = (5, 4096)
out = torch.matmul(X, W, out = out)
if W_quant is not None: del W

if A is not None:
    A, B = A.t(), B.t()
    # [F, R] X @ A is random. B is all zeros.
    # (5, 16) @ zeros(16, 4096) = zeros(5, 4096)
    out += (X @ A.to(dtype)) @ (s * B.to(dtype))
```

**The first forward pass gives the same loss as the original model.** That is why PEFT starts $B$ at zero. Training begins from the pretrained model and not from a randomly disturbed one.

### Rotate and attend

```python
# llama.py — LlamaAttention_fast_forward()
# [F, R] (1, 5, 4096) -> (1, 32, 5, 128)
# for all three.
Q = Q.view(bsz, q_len, n_heads,    head_dim).transpose(1, 2)
K = K.view(bsz, q_len, n_kv_heads, head_dim).transpose(1, 2)
V = V.view(bsz, q_len, n_kv_heads, head_dim).transpose(1, 2)
# ...
if position_ids is None:
    cos = self.rotary_emb.cos_cached
    sin = self.rotary_emb.sin_cached
    # [F, R] 160 programs for Q, then 160 for K.
    # Rows 0 to 4 use positions 0 to 4.
    # No new memory.
    Q, K = fast_rope_embedding(Q, K, cos, sin)
# ...
    # [F, R] (1, 5, 32, 128)
    A = flash_attn_func(Q, K, V, causal = True)
# ...
# [F, R] Join the heads: (1, 5, 4096).
attn_output = A.reshape(bsz, q_len, self.hidden_size)
# [F, R] LoRA_W. Expands the fourth weight.
attn_output = self.apply_o(self, attn_output)
```

The tensors that `LoRA_QKV` returned now hold rotated queries and keys. The unrotated ones are gone, and nothing in the backward pass asks for them. The decoder layer adds the result to the residual, normalises it into M2 and calls the MLP.

The call to `flash_attn_func()` assumes that `flash-attn` is installed and the GPU is an Ampere or newer. Otherwise the same three tensors go to xFormers' `memory_efficient_attention()`, with the causal mask passed as an object. On an Ampere or newer GPU that function runs FlashAttention as well. {doc}`The attention chapter <attention>` follows both, and which install options bring each library.

### Run the MLP

```python
# fast_lora.py — LoRA_MLP.forward()
# [F, R] X is M2.
# (1, 5, 4096) -> (1, 5, 11008) twice.
e = matmul_lora(X, gateW, gateW_quant, gateA, gateB, gateS)
g = matmul_lora(X,   upW,   upW_quant,   upA,   upB,   upS)
# [F, R] 55040 elements in 54 programs.
# h is new memory.
h = swiglu_fg_kernel(e, g)
# [F, R] (1, 5, 11008) -> (1, 5, 4096)
i = matmul_lora(h, downW, downW_quant, downA, downB, downS)
# ...
# [R] References to M2, e and g. h is dropped.
ctx.save_for_backward(gateA, gateB, upA, upB, downA, downB,
                      X, e, g)
return i
```

That makes seven expanded weights for the layer.

**`[F]` leaves only the output.** `checkpoint()` ran the layer without recording, so M1, M2, `e` and `g` are released as soon as the layer returns.

**`[R]` leaves everything the backward pass needs.** The same tensors are computed again and this time stay alive.

| Kept after the pass | `[F]` | `[R]` |
| --- | --- | --- |
| The layer's input | Yes, by `checkpoint()` | Yes |
| Both norms' inputs and scales | No | Yes |
| M1 and M2 | No | Yes |
| `e` and `g` | No | Yes |

## `Fast_CrossEntropyLoss.forward()`: the loss

Layer 31 has returned, and the final norm and the LM head have produced the logits. `fast_cross_entropy_loss()` flattens them to $(5,32000)$ and launches the kernel.

```python
# cross_entropy_loss.py — Fast_CrossEntropyLoss.forward()
# 5, 32000
n_rows, n_cols = logits.shape
# 32768, 32
BLOCK_SIZE, num_warps = calculate_settings(n_cols)
losses    = torch.empty(n_rows, dtype = torch.float32, device = "cuda")
logsumexp = torch.empty(n_rows, dtype = torch.float32, device = "cuda")

# [F] labels = [-100, T2, T3, T4, -100]
_cross_entropy_forward[(n_rows,)](
# ...
# [F] The logits stay alive.
# No probabilities are stored.
ctx.save_for_backward(logits, logsumexp, labels)
# [F] [0, l1, l2, l3, 0]
return losses
```

The caller divides the sum by 3, the number of labels that aren't $-100$. The model returns this number to the trainer, which now calls `loss.backward()`.

## `Fast_CrossEntropyLoss.backward()`: from the loss to layer 31

```python
# cross_entropy_loss.py — Fast_CrossEntropyLoss.backward()
# [B] dlosses = [1/3, 1/3, 1/3, 1/3, 1/3]
logits, logsumexp, labels = ctx.saved_tensors
n_rows, n_cols = logits.shape

# [B] Five programs write over the logits.
_cross_entropy_backward[(n_rows,)](
# ...
# [B] Rows 1, 2 and 3: (p - correct token) / 3.
#     Rows 0 and 4: all zeros.
return logits, None, None,
```

The LM head multiplies this $(5,32000)$ gradient by its frozen weight and returns a new tensor of shape $(1,5,4096)$. The final norm's backward kernel writes over that tensor. The result is the gradient of layer 31's output.

**Rows 0 and 4 are zero. Do $T_0$ and $T_4$ matter for training?** $T_0$ does. Its own prediction isn't scored, but rows 1, 2 and 3 attend to it, so attention will send some of their gradient back to row 0. $T_4$ is the last token, and nothing attends to it except itself. Its row stays zero all the way down.

## Backward through one layer

`checkpoint()` takes the stored input of layer 31 and runs the layer again. This is `[R]`. Then the layer runs in reverse, beginning with its last line, `residual + hidden_states`. An addition passes the same gradient to both of its inputs, so the MLP and the residual path receive **the same tensor**.

### The MLP

```python
# fast_lora.py — LoRA_MLP.backward()
# ... retrieve M2, e and g,
# and flatten everything
# [B] dh: (5, 4096) @ (4096, 11008) = (5, 11008)
DW = matmul_lora(dY, downW.t(), downW_quant, downB, downA, downS)
# [B] 54 programs. DW -> h, e -> dg, g -> de.
DW, e, g = swiglu_DWf_DW_dfg_kernel(DW, e, g)
h, DW_f, DW_dfg = DW, e, g # Inplace replacements

# [B] B is zero, so dY @ B.t() is zeros(5, 16).
d_downA = h.t() @ (dY @ downB.t())
# [B] A is random, so this one isn't zero.
d_downB = (downA.t() @ h.t()) @ dY
d_downA *= downS
d_downB *= downS

# [B] The same pattern: zeros, then not zeros.
d_upA   = X.t() @ (DW_f @ upB.t())
d_upB   = (upA.t() @ X.t()) @ DW_f
d_upA  *= upS
d_upB  *= upS

d_gateA = X.t() @ (DW_dfg @ gateB.t())
d_gateB = (gateA.t() @ X.t() @ DW_dfg)
d_gateA *= gateS
d_gateB *= gateS

upW = fast_dequantize(upW.t(), upW_quant)
# [B] M2: hidden states -> first term of dX.
dX = torch.matmul(DW_f, upW.t(), out = X)
del upW
# [B] Adds zeros, because upB is zero.
dX += DW_f @ upB.to(dtype).t() @ (upS * upA.to(dtype).t())

gateW = fast_dequantize(gateW.t(), gateW_quant)
dX += DW_dfg @ gateW.t()
del gateW
# [B] Adds zeros again.
dX += DW_dfg @ gateB.to(dtype).t() @ (gateS * gateA.to(dtype).t())
# ... return dX and the six adapter gradients
```

**Why are three of the six gradients zero?** The gradient of $A$ is $dA=s\,X^\top dY\,B^\top$, and it contains $B$. While $B$ is zero, changing $A$ can't change the output, so there is no reason to move it. The gradient of $B$ is $dB=s\,A^\top X^\top dY$. It contains $A$, which holds random values.

**The function writes over `X`, `e` and `g`. Why does it leave `dY` alone?** The residual path is still using it. Writing over `dY` would change the gradient that skips the MLP.

### The second norm

```python
# rms_layernorm.py — Fast_RMS_Layernorm.backward()
# [B] dY arrives in M2.
dY = dY.view(-1, dim)
# [B] The norm's own input, not M2.
X, W, r = ctx.saved_tensors
# ...
# [B] M2: gradient
# of the output -> gradient of the input.
_rms_layernorm_backward[(n_rows,)](
# ...
dX = dY.view(*shape)
return dX, None, None
```

M2 has now held three different things: the normalised hidden states, the gradient of the MLP's input, and the gradient of the norm's input. PyTorch adds the last one to the gradient on the residual path. The sum is the gradient of the hidden states between attention and the MLP, and it is again passed to both the residual and the output projection.

### The output projection and attention

```python
# fast_lora.py — LoRA_W.backward()
# [B] dY: (5, 4096).
# Rows 1, 2 and 3 aren't zero.
# [B] B is zero: zeros again, then not zeros.
d_A = X.t() @ (dY @ B.t())
d_B = (A.t() @ X.t()) @ dY
# ...
W = fast_dequantize(W.t(), W_quant)
# [B] A new (5, 4096) tensor.
dX = dY @ W.t()
```

The attention library turns this into gradients for the rotated queries, the rotated keys and the values. **This is where row 0 comes in.** The queries of rows 1, 2 and 3 were compared with the key of row 0 and read its value, so `dK` and `dV` have a gradient in row 0. `dQ` doesn't, because the output of row 0 was never scored.

The rotation is then undone, first for `K` and then for `Q`.

```python
# rope_embedding.py — Fast_RoPE_Embedding.backward()
dY = dY.reshape(batch*seq_len, n_heads*head_dim)
# ...
# [B] 160 programs.
# Row 2 turns by -2 radians in pair 0.
_rope_embedding[(n_rows, n_heads,)](
    dY,  dY .stride(0),
    # ...
    BACKWARD_PASS = True,
    # ...
)
```

### The first three projections

```python
# fast_lora.py — LoRA_QKV.backward()
# [B] X is M1. dQ, dK, dV: (5, 4096)
# [B] Zeros, then not zeros.
d_QA = X.t() @ (dQ @ QB.t())
d_QB = (QA.t() @ X.t()) @ dQ
# ... the same for K and V

QW = fast_dequantize(QW.t(), QW_quant)
# [B] M1: hidden states -> first term of dX.
dX = torch.matmul(dQ, QW.t(), out = X)
del QW
# ... add the adapters of Q, then K and V
```

The first norm runs backwards in M1, as the second did in M2. Its result joins the gradient on the residual path, and the sum is the gradient of layer 31's input. That is also the output of layer 30, where `checkpoint()` begins the same sequence again.

### What the layer leaves behind

Each function received a gradient in only some of P's five rows.

| Gradient arriving at | Rows that aren't zero |
| --- | --- |
| The MLP, the second norm and `LoRA_W` | 1, 2, 3 |
| `dQ` | 1, 2, 3 |
| `dK` and `dV` | 0, 1, 2, 3 |
| The first norm | 0, 1, 2, 3 |

These are the rows for layer 31. Below it, row 0 has a gradient from the start, because layer 31 has sent one down.

Several tensors were used more than once.

| Memory | Forward | Backward |
| --- | --- | --- |
| Logits | Logits | Their gradient |
| M2 | Input of the MLP | Gradient of that input, then of the norm's input |
| `e` | Gate values | Gradient of the up values |
| `g` | Up values | Gradient of the gate values |
| `Q` and `K` | Unrotated, then rotated | – |
| M1 | Input of the QKV projections | Gradient of that input, then of the norm's input |

## `optimizer.step()`: the update

When layer 0 is finished, the gradient reaches the embedding output and stops there. The embedding is frozen. The optimiser changes only the 448 adapter matrices, two for each of $32\times7=224$ projections.

| | Gradient on step 1 | After step 1 |
| --- | --- | --- |
| 224 `lora_A` | Zero | Almost unchanged |
| 224 `lora_B` | Not zero | No longer zero |

"Almost" is there because of weight decay. If the optimiser uses it, it shrinks every trained value slightly on every step, even one whose gradient is zero.

**Does anything happen between `loss.backward()` and `optimizer.step()`?** Not in the script above. Hugging Face's trainer adds one step there. Its `max_grad_norm` is 1.0 by default, so if the norm of all 448 gradients taken together is above 1, it scales them all down by the same factor.

**What happens on step 2?** $B$ is no longer zero. The adapter path adds something to the output, and `dY @ B.t()` isn't zero any more, so $A$ receives a gradient as well. From here on, both halves train together.

## The whole step in numbers

| Launches in one step | `[F]` | `[R]` | `[B]` |
| --- | --- | --- | --- |
| Expanded 4-bit weights | 224 | 224 | 224 |
| Norm kernel | 65 | 64 | 65 |
| Rotation kernel | 64 | 64 | 64 |
| Gate kernel | 32 | 32 | 32 |
| Loss kernel | 1 | – | 1 |

The final norm and the loss sit outside the checkpointed layers, so they aren't run a second time.

The frozen weights are exactly as they were. Everything that this step learned is in 224 matrices that started at zero.

## Check the whole step

:::{admonition} Question
:class: question

The step above uses 4-bit weights, 16-bit activations and hand-written gradients. Does it still arrive at the gradients that ordinary arithmetic gives?
:::

A Llama model with 2 layers and a hidden size of 64 was saved to disk and loaded by Unsloth's own `from_pretrained()`, then given adapters by its own `get_peft_model()`. bitsandbytes' CUDA kernels, compiled for the CPU as {doc}`utils.py <utils>` describes, stored the weights in 4 bits. Checkpointing was on. Each adapter's second matrix was set to random values, so that no gradient was zero by construction. One step ran on five tokens. The same step was then written out in plain PyTorch in 64 bits, on the same expanded weights, and differentiated by autograd.

| | Worst of the 28 adapter gradients | Middle one |
| --- | --- | --- |
| Unsloth, activations in 32 bits | $8.5\times10^{-7}$ | $5.7\times10^{-7}$ |
| Unsloth, `bfloat16` and mixed precision | 2.1% | 1.2% |
| Hugging Face and PEFT, `bfloat16` and mixed precision | 1.7% | 1.2% |

Each entry is the size of the difference divided by the size of the gradient. In 32 bits the hand-written gradients are right to the last digits. In 16 bits they are about as far from the exact ones as Hugging Face's are. Rounding sets that distance, not the order of the calculation. With 2 key and value heads in place of 4, the worst were $1.1\times10^{-6}$, 1.5% for Unsloth and 2.1% for Hugging Face.

The 32-bit row needed one change, because Unsloth can't expand a 4-bit weight to 32 bits, as {doc}`utils.py <utils>` explains. bitsandbytes' own 32-bit expansion kernel was put in the place of the 16-bit one.

The counts in the table above were recorded in the same run. With 2 layers they were 42 expansions, $7\times3\times2$, and 9 launches of the norm's forward kernel, $2\times2+1$ in the forward pass and $2\times2$ when the layers ran again. With 32 layers the same rules give the numbers in the table.

What this leaves out is the GPU itself. The Triton kernels ran in an emulator, and attention used PyTorch's own function in place of xFormers' compiled kernels.
