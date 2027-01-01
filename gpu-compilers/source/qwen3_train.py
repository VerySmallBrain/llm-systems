# One training step of qwen3_tinygrad.py's Qwen3, on tinygrad alone: no PyTorch, no Triton, no NumPy.
# Run from this folder: DEV=CPU python3 qwen3_train.py
import sys
from tinygrad import Tensor, dtypes
from qwen3_tinygrad import Qwen3ForCausalLM

# A small Qwen3: 2 layers, 64 hidden features, 4 query heads and 2 key heads of 16 features, 128 tokens.
cfg = dict(hidden_size=64, num_attention_heads=4, num_key_value_heads=2, head_dim=16, intermediate_size=96,
           num_hidden_layers=2, vocab_size=128, max_position_embeddings=64, rope_theta=10000.0)
Tensor.manual_seed(3)
model = Qwen3ForCausalLM(**cfg)

# Every weight, by name. The classes start with zeros and ones, so give them random values.
params = {"embed_tokens": (model, "embed_tokens"), "norm": (model.norm, "weight")}
for i, L in enumerate(model.layers):
  params |= {f"{i}.qkv": (L.self_attn.qkv_proj, "weight"), f"{i}.o": (L.self_attn.o_proj, "weight"),
             f"{i}.q_norm": (L.self_attn.q_norm, "weight"), f"{i}.k_norm": (L.self_attn.k_norm, "weight"),
             f"{i}.gate_up": (L.mlp.gate_up_proj, "weight"), f"{i}.down": (L.mlp.down_proj, "weight"),
             f"{i}.in_norm": (L.input_layernorm, "weight"), f"{i}.post_norm": (L.post_attention_layernorm, "weight")}
for name, (obj, attr) in params.items():
  shape = getattr(obj, attr).shape
  setattr(obj, attr, ((1 + 0.1 * Tensor.randn(*shape)) if "norm" in name else 0.2 * Tensor.randn(*shape)).contiguous().realize())

# Six tokens. Each position predicts the next token, so five predictions.
ids = Tensor([5, 17, 99, 3, 64, 17], dtype=dtypes.int32)
def loss_fn():
  logits = model.compute_logits(model(ids, Tensor.arange(6)))   # (6, 128)
  return logits[:-1].sparse_categorical_crossentropy(ids[1:])   # the mean over 5 predictions

# Forward and backward as one graph: the gradients are new nodes built from the loss.
weights = [getattr(o, a) for o, a in params.values()]
loss = loss_fn()
grads = loss.gradient(*weights)
Tensor.realize(loss, *grads)
print(f"loss before the step: {loss.item():.4f}")

# One step of plain gradient descent, then the loss again with the new weights.
for (obj, attr), w, g in zip(params.values(), weights, grads): setattr(obj, attr, (w - 0.05 * g).realize())
print(f"loss after the step:  {loss_fn().item():.4f}")
print("imported:", {m: m in sys.modules for m in ("torch", "triton", "numpy")})
