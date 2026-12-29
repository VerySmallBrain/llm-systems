# Qwen3 in tinygrad, class by class in the order of nano-vLLM's qwen3.py, for one GPU.
from tinygrad import Tensor

class RMSNorm:                                                    # layers/layernorm.py
  def __init__(self, hidden_size, eps=1e-6): self.weight, self.eps = Tensor.ones(hidden_size), eps
  def __call__(self, x, residual=None):
    if residual is not None: x = residual = x + residual
    out = x * (x.square().mean(-1, keepdim=True) + self.eps).rsqrt() * self.weight
    return out if residual is None else (out, residual)

class Linear:                                                     # layers/linear.py
  def __init__(self, in_features, out_features): self.weight = Tensor.zeros(out_features, in_features)
  def __call__(self, x): return x @ self.weight.T

class RotaryEmbedding:                                            # layers/rotary_embedding.py
  def __init__(self, head_size, max_position, base):
    inv_freq = 1.0 / (base ** (Tensor.arange(0, head_size, 2).float() / head_size))
    freqs = Tensor.arange(max_position).float().unsqueeze(1) * inv_freq
    self.cos_sin_cache = freqs.cos().cat(freqs.sin(), dim=-1).unsqueeze(1).clone().realize()
  def apply(self, x, cos, sin):
    x1, x2 = x.chunk(2, dim=-1)
    return (x1 * cos - x2 * sin).cat(x2 * cos + x1 * sin, dim=-1)
  def __call__(self, positions, q, k):
    cos, sin = self.cos_sin_cache[positions].chunk(2, dim=-1)
    return self.apply(q, cos, sin), self.apply(k, cos, sin)

class Context:                                                    # utils/context.py
  is_prefill = True
  slot_mapping = None   # the cache slot of each new token
  cached_slots = None   # the slots of all positions so far, from block_tables and context_lens
context = Context()

def store_kvcache(k, v, k_cache, v_cache, slot_mapping):          # layers/attention.py
  k_cache[slot_mapping] = k
  v_cache[slot_mapping] = v

def flash_attn(q, k, v, scale, causal):                           # the FlashAttention package, written out
  repeat = q.shape[1] // k.shape[1]
  k, v = [t.repeat_interleave(repeat, dim=1).transpose(0, 1) for t in (k, v)]
  scores = q.transpose(0, 1) @ k.transpose(1, 2) * scale
  if causal: scores = (Tensor.arange(k.shape[1]) <= Tensor.arange(q.shape[0]).unsqueeze(1)).where(scores, -float("inf"))
  return (scores.softmax(-1) @ v).transpose(0, 1)

class Attention:                                                  # layers/attention.py
  def __init__(self, scale): self.scale, self.k_cache, self.v_cache = scale, None, None
  def __call__(self, q, k, v):
    if self.k_cache is not None: store_kvcache(k, v, self.k_cache, self.v_cache, context.slot_mapping)
    if context.is_prefill: return flash_attn(q, k, v, self.scale, causal=True)
    return flash_attn(q, self.k_cache[context.cached_slots], self.v_cache[context.cached_slots], self.scale, causal=False)

class Qwen3Attention:                                             # models/qwen3.py
  def __init__(self, c):
    self.num_heads, self.num_kv_heads, self.head_dim = c["num_attention_heads"], c["num_key_value_heads"], c["head_dim"]
    self.q_size, self.kv_size = self.num_heads * self.head_dim, self.num_kv_heads * self.head_dim
    self.qkv_proj = Linear(c["hidden_size"], self.q_size + 2 * self.kv_size)
    self.o_proj = Linear(self.q_size, c["hidden_size"])
    self.rotary_emb = c["rope"]
    self.attn = Attention(self.head_dim ** -0.5)
    self.q_norm, self.k_norm = RMSNorm(self.head_dim), RMSNorm(self.head_dim)
  def __call__(self, positions, hidden_states):
    qkv = self.qkv_proj(hidden_states)
    q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
    q = q.view(-1, self.num_heads, self.head_dim)
    k = k.view(-1, self.num_kv_heads, self.head_dim)
    v = v.view(-1, self.num_kv_heads, self.head_dim)
    q, k = self.q_norm(q), self.k_norm(k)
    q, k = self.rotary_emb(positions, q, k)
    o = self.attn(q, k, v)
    return self.o_proj(o.flatten(1, -1))

class Qwen3MLP:
  def __init__(self, c):
    self.gate_up_proj = Linear(c["hidden_size"], 2 * c["intermediate_size"])
    self.down_proj = Linear(c["intermediate_size"], c["hidden_size"])
  def __call__(self, x):
    gate, up = self.gate_up_proj(x).chunk(2, dim=-1)              # SiluAndMul
    return self.down_proj(gate.silu() * up)

class Qwen3DecoderLayer:
  def __init__(self, c):
    self.self_attn, self.mlp = Qwen3Attention(c), Qwen3MLP(c)
    self.input_layernorm, self.post_attention_layernorm = RMSNorm(c["hidden_size"]), RMSNorm(c["hidden_size"])
  def __call__(self, positions, hidden_states, residual):
    if residual is None: hidden_states, residual = self.input_layernorm(hidden_states), hidden_states
    else: hidden_states, residual = self.input_layernorm(hidden_states, residual)
    hidden_states = self.self_attn(positions, hidden_states)
    hidden_states, residual = self.post_attention_layernorm(hidden_states, residual)
    hidden_states = self.mlp(hidden_states)
    return hidden_states, residual

class Qwen3ForCausalLM:
  def __init__(self, **c):
    c["rope"] = RotaryEmbedding(c["head_dim"], c["max_position_embeddings"], c["rope_theta"])
    self.embed_tokens = Tensor.zeros(c["vocab_size"], c["hidden_size"])
    self.layers = [Qwen3DecoderLayer(c) for _ in range(c["num_hidden_layers"])]
    self.norm = RMSNorm(c["hidden_size"])
  def __call__(self, input_ids, positions):
    hidden_states, residual = self.embed_tokens[input_ids], None
    for layer in self.layers: hidden_states, residual = layer(positions, hidden_states, residual)
    hidden_states, _ = self.norm(hidden_states, residual)
    return hidden_states
  def compute_logits(self, hidden_states): return hidden_states @ self.embed_tokens.T   # tied weights
