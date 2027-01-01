# Decoding with qwen3_tinygrad.py's Qwen3, three ways. Run from this folder:
#   DEV=CPU python3 qwen3_decode.py fixed   # a new shape at every token, as in the Qwen3 chapter
#   DEV=CPU python3 qwen3_decode.py var     # the position is a Variable, so the shape stays the same
#   DEV=CPU python3 qwen3_decode.py jit     # the Variable, and TinyJit replays the kernels
# Add DEBUG=2 to see each kernel as it runs; kernels compiled for the first time are printed in green.
import sys, time
from tinygrad import Tensor, TinyJit, UOp, dtypes
import qwen3_tinygrad as q3
from qwen3_tinygrad import Qwen3ForCausalLM, context

MODE, MAX = sys.argv[1], 64
cfg = dict(hidden_size=64, num_attention_heads=4, num_key_value_heads=2, head_dim=16, intermediate_size=96,
           num_hidden_layers=2, vocab_size=128, max_position_embeddings=MAX, rope_theta=10000.0)
Tensor.manual_seed(3)
model = Qwen3ForCausalLM(**cfg)
model.embed_tokens = (0.2 * Tensor.randn(*model.embed_tokens.shape)).realize()
for L in model.layers:
  for lin in (L.self_attn.qkv_proj, L.self_attn.o_proj, L.mlp.gate_up_proj, L.mlp.down_proj):
    lin.weight = (0.2 * Tensor.randn(*lin.weight.shape)).realize()
  # One slot per position: (64, 2 key heads, 16 features).
  L.self_attn.attn.k_cache = Tensor.zeros(MAX, 2, 16).contiguous().realize()
  L.self_attn.attn.v_cache = Tensor.zeros(MAX, 2, 16).contiguous().realize()

# Prefill the prompt, exactly as in the Qwen3 chapter.
prompt = [5, 17, 99, 3, 64]
context.is_prefill, context.slot_mapping = True, Tensor(list(range(len(prompt))))
token = model.compute_logits(model(Tensor(prompt), Tensor.arange(len(prompt))))[-1].argmax().item()

# With a Variable, attention and the rotation read the position from context.pos, a bound Variable.
def attention_at_pos(self, q, k, v):
  p = context.pos
  self.k_cache[p:p+1].assign(k); self.v_cache[p:p+1].assign(v)        # write this position's slot
  return q3.flash_attn(q, self.k_cache[:p+1], self.v_cache[:p+1], self.scale, causal=False)
def rotate_at_pos(self, positions, q, k):
  cos, sin = self.cos_sin_cache[context.pos:context.pos+1].chunk(2, dim=-1)
  return self.apply(q, cos, sin), self.apply(k, cos, sin)
if MODE != "fixed": q3.Attention.__call__, q3.RotaryEmbedding.__call__ = attention_at_pos, rotate_at_pos

start_pos = UOp.variable("start_pos", 0, MAX - 1)
def step(tok, pos):
  context.is_prefill, context.pos = False, pos
  return model.compute_logits(model(tok, None))[-1].argmax().realize()
jit_step = TinyJit(step)

tokens, p = [], len(prompt)
for i in range(8):
  t0 = time.perf_counter()
  if MODE == "fixed":
    context.is_prefill, context.slot_mapping, context.cached_slots = False, Tensor([p]), Tensor(list(range(p + 1)))
    token = model.compute_logits(model(Tensor([token]), Tensor([p])))[-1].argmax().item()
  else:
    tok = Tensor([token], dtype=dtypes.int32).realize()
    # The position goes in as an argument: a JIT only sees the Variables it is given.
    token = (jit_step if MODE == "jit" else step)(tok, start_pos.bind(p)).item()
  print(f"position {p}: token {token:3d}, {1000 * (time.perf_counter() - t0):7.1f} ms")
  tokens.append(token); p += 1
print("tokens:", tokens)
