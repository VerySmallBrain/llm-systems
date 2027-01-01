# Step 1 of 4. Writes the inputs of every comparison into data/. Run: python3 prep.py
# Inputs for every comparison, written as raw bytes. Only this script and compare.py use numpy.
import numpy as np, json, os
from io_raw import D
os.makedirs(D, exist_ok=True)
rng = np.random.default_rng(1)
man = {}
def put(name, a):
  a = np.ascontiguousarray(a); a.tofile(f"{D}/{name}.bin"); man[name] = [str(a.dtype), list(a.shape)]
f = lambda *s: rng.standard_normal(s).astype(np.float32)
# RMSNorm, a row length that isn't a power of two
put("rms_X", f(5, 96)); put("rms_W", 1 + 0.1*f(96)); put("rms_dY", f(5, 96))
# Qwen3's QK norm: per head, 4 heads of 16
put("qk_Q", f(5, 4, 16)); put("qk_W", 1 + 0.1*f(16)); put("qk_dY", f(5, 4, 16))
# RoPE, positions 0..4, head_dim 16, base 10000
hd = 16; inv = 1.0 / (10000 ** (np.arange(0, hd, 2, dtype=np.float32) / hd)); fr = np.arange(5, dtype=np.float32)[:, None] * inv
put("rope_cos", np.cos(fr).astype(np.float32)); put("rope_sin", np.sin(fr).astype(np.float32))
put("rope_Q", f(1, 5, 4, 16)); put("rope_dY", f(1, 5, 4, 16))
# SwiGLU
put("sw_e", 2*f(5, 40)); put("sw_g", f(5, 40)); put("sw_dh", f(5, 40))
# Cross-entropy: 5 rows, 50 classes, two ignored rows
put("ce_logits", 3*f(5, 50)); put("ce_labels", np.array([-100, 3, 17, 42, -100], dtype=np.int32))
# 4-bit weights, one absmax per 64 weights, indices 0..15 (one per byte here, unpacked)
NF4 = np.array([-1.0, -0.6961928009986877, -0.5250730514526367, -0.39491748809814453, -0.28444138169288635,
  -0.18477343022823334, -0.09105003625154495, 0.0, 0.07958029955625534, 0.16093020141124725,
  0.24611230194568634, 0.33791524171829224, 0.44070982933044434, 0.5626170039176941, 0.7229568362236023, 1.0], dtype=np.float32)
put("nf4", NF4)
def quant(out, inn, name):
  w = (0.05*f(out, inn)).reshape(-1, 64)
  m = np.abs(w).max(1, keepdims=True).astype(np.float32)
  k = np.abs((w/m)[..., None] - NF4).argmin(-1).astype(np.uint8)
  put(name+"_k", k.reshape(out, inn)); put(name+"_m", m.reshape(-1))
H, I, r = 64, 128, 4
for n, (o, i) in dict(gate=(I, H), up=(I, H), down=(H, I), q=(64, H), kk=(32, H), v=(32, H), o=(H, 64)).items():
  quant(o, i, n); put(n+"_A", 0.2*f(r, i)); put(n+"_B", 0.2*f(o, r))
put("mlp_X", f(1, 5, H)); put("mlp_dY", f(1, 5, H))
put("qkv_dQ", f(1, 5, 64)); put("qkv_dK", f(1, 5, 32)); put("qkv_dV", f(1, 5, 32))
put("o_X", f(1, 5, 64)); put("o_dY", f(1, 5, H))
man["lora_s"] = 2.0
# Attention, one head-first batch: 4 query heads, 2 key heads, 7 tokens, 16 features
put("at_q", f(7, 4, 16)); put("at_k", f(7, 2, 16)); put("at_v", f(7, 2, 16)); put("at_dO", f(7, 4, 16))
json.dump(man, open(f"{D}/manifest.json", "w"), indent=0)
print(len(man), "arrays")
