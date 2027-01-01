# Step 2 of 4. Run: DEV=CPU python3 tg_side.py
# The tinygrad side: compiler ops only. No PyTorch, no Triton, no numpy.
import sys, json
from tinygrad import Tensor, dtypes
from io_raw import D, manifest
man = manifest()
DT = {"float32": dtypes.float32, "int32": dtypes.int32, "uint8": dtypes.uint8}
def get(n):
  dt, shape = man[n]
  return Tensor(open(f"{D}/{n}.bin", "rb").read()).bitcast(DT[dt]).reshape(shape).realize()
OUT = {}
def save(n, t):
  t = t.float().realize(); open(f"{D}/tg_{n}.bin", "wb").write(bytes(t.data())); OUT[n] = list(t.shape)
LATER = []
def grads(name, y, dy, *targets):
  # y and its gradients are built as one graph and realized together, as a training step would.
  g = y.gradient(*targets, gradient=dy)
  print(f"=== start {name}", flush=True)   # markers for counting kernels with DEBUG=2
  Tensor.realize(y, *g); [t.data() for t in g]
  print(f"=== end {name}", flush=True)
  while LATER: save(*LATER.pop())
  return g

# RMSNorm, as in the Qwen3 chapter's RMSNorm
def rms(x, w, eps): return x * (x.square().mean(-1, keepdim=True) + eps).rsqrt() * w
X, W = get("rms_X"), get("rms_W")
y = rms(X, W, 1e-5); LATER.append(("rms_Y", y))
dX, dW = grads("rms", y, get("rms_dY"), X, W); save("rms_dX", dX); save("rms_dW", dW)
# Only dX, as Unsloth asks for
dXonly, = grads("rms_dX_only", rms(X, W, 1e-5), get("rms_dY"), X); save("rms_dX_only", dXonly)
# Qwen3's QK norm: the same function over the last axis of (tokens, heads, 16)
Q, Wq = get("qk_Q"), get("qk_W")
dQ, = grads("qknorm", rms(Q, Wq, 1e-6), get("qk_dY"), Q); save("qk_dQ", dQ)

# RoPE, as in the Qwen3 chapter's RotaryEmbedding.apply()
def rope(x, cos, sin):
  x1, x2 = x.chunk(2, dim=-1)
  return (x1 * cos - x2 * sin).cat(x2 * cos + x1 * sin, dim=-1)
cos, sin = get("rope_cos").reshape(1, 5, 1, 8), get("rope_sin").reshape(1, 5, 1, 8)
Qr = get("rope_Q")
y = rope(Qr, cos, sin); LATER.append(("rope_Y", y))
dQr, = grads("rope", y, get("rope_dY"), Qr); save("rope_dQ", dQr)

# SwiGLU
e, g = get("sw_e"), get("sw_g")
h = e.silu() * g; LATER.append(("sw_h", h))
de, dg = grads("swiglu", h, get("sw_dh"), e, g); save("sw_de", de); save("sw_dg", dg)

# Cross-entropy, averaged over the rows whose label isn't -100
logits, labels = get("ce_logits"), get("ce_labels")
loss = logits.sparse_categorical_crossentropy(labels, ignore_index=-100); LATER.append(("ce_loss", loss.reshape(1)))
dlogits, = grads("ce", loss, None, logits); save("ce_dlogits", dlogits)

# 4-bit weights: look up the level, multiply by the block's scale. Integers get no gradient.
nf4, s = get("nf4"), man["lora_s"]
def dequant(n):
  k, m = get(n+"_k"), get(n+"_m")
  o, i = k.shape
  return (nf4[k.cast(dtypes.int32)].reshape(-1, 64) * m.reshape(-1, 1)).reshape(o, i)
Wh = {n: dequant(n).realize() for n in ["gate", "up", "down", "q", "kk", "v", "o"]}
for n, w in Wh.items(): save("W_"+n, w)
AB = {n: (get(n+"_A"), get(n+"_B")) for n in Wh}
def lora(x, n):
  A, B = AB[n]
  return x @ Wh[n].T + (x @ A.T) @ (s * B.T)
Xm = get("mlp_X")
ym = lora(lora(Xm, "gate").silu() * lora(Xm, "up"), "down"); LATER.append(("mlp_Y", ym))
tg = [Xm] + [t for n in ["gate", "up", "down"] for t in AB[n]]
gm = grads("lora_mlp", ym, get("mlp_dY"), *tg)
for nm, t in zip(["dX", "gateA", "gateB", "upA", "upB", "downA", "downB"], gm): save("mlp_"+nm, t)
# What does the 4-bit index itself receive? Ask, and see what tinygrad says.
try:
  k = get("gate_k"); yk = Xm @ (nf4[k.cast(dtypes.int32)].reshape(-1, 64) * get("gate_m").reshape(-1, 1)).reshape(k.shape).T
  yk.gradient(k, gradient=Tensor.ones(*yk.shape))
  OUT["int_grad"] = "no error"
except Exception as ex: OUT["int_grad"] = type(ex).__name__ + ": " + str(ex)[:200]
# And the expanded weight, if it were asked for: the frozen path's own gradient X^T dY exists, it just isn't needed.
Wg = Wh["o"]
Xo = get("o_X")
yo = lora(Xo, "o"); LATER.append(("o_Y", yo))
go = grads("lora_o", yo, get("o_dY"), Xo, *AB["o"]); [save("o_"+nm, t) for nm, t in zip(["dX", "A", "B"], go)]
Xq = Xm
Qp, Kp, Vp = lora(Xq, "q"), lora(Xq, "kk"), lora(Xq, "v")
loss_qkv = (Qp * get("qkv_dQ")).sum() + (Kp * get("qkv_dK")).sum() + (Vp * get("qkv_dV")).sum()
gq = grads("lora_qkv", loss_qkv, None, Xq, *AB["q"], *AB["kk"], *AB["v"])
for nm, t in zip(["dX", "qA", "qB", "kA", "kB", "vA", "vB"], gq): save("qkv_"+nm, t)

# Attention, as in the Qwen3 chapter's flash_attn()
def flash_attn(q, k, v, scale, causal):
  repeat = q.shape[1] // k.shape[1]
  k, v = [t.repeat_interleave(repeat, dim=1).transpose(0, 1) for t in (k, v)]
  scores = q.transpose(0, 1) @ k.transpose(1, 2) * scale
  if causal: scores = (Tensor.arange(k.shape[1]) <= Tensor.arange(q.shape[0]).unsqueeze(1)).where(scores, -float("inf"))
  return (scores.softmax(-1) @ v).transpose(0, 1)
aq, ak, av = get("at_q"), get("at_k"), get("at_v")
O = flash_attn(aq, ak, av, 16 ** -0.5, True); LATER.append(("at_O", O))
ga = grads("attention", O, get("at_dO"), aq, ak, av)
for nm, t in zip(["dq", "dk", "dv"], ga): save("at_"+nm, t)

mods = sorted(m.split(".")[0] for m in sys.modules)
OUT["imported"] = {x: x in mods for x in ["torch", "triton", "numpy"]}
json.dump(OUT, open(f"{D}/tg_out.json", "w"), indent=0)
print(json.dumps({"imported": OUT["imported"], "gradient of the 4-bit indices": OUT["int_grad"]}, indent=1))
