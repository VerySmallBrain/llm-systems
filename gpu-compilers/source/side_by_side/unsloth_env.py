# Load Unsloth 808211931's kernels on a CPU: Triton's interpreter, and stand-ins for the GPU-only imports.
import os, sys, types
os.environ["TRITON_INTERPRET"] = "1"
import torch
_empty = torch.empty
def empty(*a, **k):
  k.pop("device", None); return _empty(*a, **k)
torch.empty = empty
if not hasattr(torch.cuda, "amp") or not hasattr(torch.cuda.amp, "custom_fwd"):
  pass
try:
  torch.cuda.amp.custom_fwd
except Exception:
  amp = types.SimpleNamespace(custom_fwd=lambda f: f, custom_bwd=lambda f: f); torch.cuda.amp = amp
bnb = types.ModuleType("bitsandbytes"); bnbf = types.ModuleType("bitsandbytes.functional")
bnbf.get_ptr = lambda x: None; bnbf.lib = types.SimpleNamespace(cdequantize_blockwise_fp32=None, cdequantize_blockwise_fp16_nf4=None, cdequantize_blockwise_bf16_nf4=None)
bnb.functional = bnbf; sys.modules["bitsandbytes"] = bnb; sys.modules["bitsandbytes.functional"] = bnbf
tr = types.ModuleType("transformers"); trm = types.ModuleType("transformers.models"); trl = types.ModuleType("transformers.models.llama")
trll = types.ModuleType("transformers.models.llama.modeling_llama"); trll.logger = types.SimpleNamespace(warning_once=print)
for n,m in [("transformers",tr),("transformers.models",trm),("transformers.models.llama",trl),("transformers.models.llama.modeling_llama",trll)]: sys.modules[n]=m
pk = types.ModuleType("unsloth"); pk.__path__ = [os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "unsloth", "808211931", "unsloth")]; sys.modules["unsloth"] = pk
from unsloth.kernels import rms_layernorm, rope_embedding, swiglu, cross_entropy_loss, fast_lora
