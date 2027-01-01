# qwen3_tinygrad.py's Qwen3 with weights in bfloat16, rounded at the same places as nano-vLLM.
# Import this after qwen3_tinygrad and before the model is built. Weights are cast to bfloat16 by the caller.
from tinygrad import dtypes
import qwen3_tinygrad as q3

def norm(self, x, residual=None):                                 # layers/layernorm.py: x.float() first, back at the end
  if residual is not None:
    x = x.float() + residual.float()
    residual = x.cast(dtypes.bfloat16)
  x = x.float()
  out = (x * (x.square().mean(-1, keepdim=True) + self.eps).rsqrt()).cast(dtypes.bfloat16) * self.weight
  return out if residual is None else (out, residual)

rotate = q3.RotaryEmbedding.apply
def rotate_in_32_bits(self, x, cos, sin): return rotate(self, x.float(), cos, sin).cast(dtypes.bfloat16)   # layers/rotary_embedding.py

def mlp(self, x):                                                 # F.silu() rounds once, tinygrad's silu() at every step
  gate, up = self.gate_up_proj(x).chunk(2, dim=-1)
  return self.down_proj(gate.float().silu().cast(dtypes.bfloat16) * up)

q3.RMSNorm.__call__, q3.RotaryEmbedding.apply, q3.Qwen3MLP.__call__ = norm, rotate_in_32_bits, mlp
