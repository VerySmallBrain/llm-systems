# Step 4 of 4. Run: python3 compare.py
# Compare the tinygrad side, the Unsloth side, and a 64-bit reference (PyTorch autograd on the plain formulas).
import numpy as np, json, torch
from io_raw import D, manifest
man = manifest(); out = json.load(open(f"{D}/tg_out.json"))
def raw(n): dt, sh = man[n]; return np.fromfile(f"{D}/{n}.bin", dtype=dt).reshape(sh)
def T(p, n, shape=None):
  a = np.fromfile(f"{D}/{p}_{n}.bin", dtype=np.float32); return a.reshape(shape if shape else out[n])
def t64(n, g=True): x = torch.from_numpy(raw(n).astype(np.float64)); return x.requires_grad_(g)
rows = []
def row(piece, what, ref, tgv, usv=None):
  sc = max(np.abs(ref).max(), 1e-30)
  rows.append((piece, what, float(np.abs(tgv-ref).max()/sc), None if usv is None else float(np.abs(usv-ref).max()/sc),
               None if usv is None else float(np.abs(tgv-usv).max()/sc)))
def rms(x, w, eps): return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * w
X = t64("rms_X"); Y = rms(X, t64("rms_W", False), 1e-5); Y.backward(t64("rms_dY", False))
row("RMSNorm", "y", Y.detach().numpy(), T("tg", "rms_Y"), T("us", "rms_Y", Y.shape))
row("RMSNorm", "dx", X.grad.numpy(), T("tg", "rms_dX"), T("us", "rms_dX", X.shape))
W = t64("rms_W"); X2 = t64("rms_X"); rms(X2, W, 1e-5).backward(t64("rms_dY", False)); row("RMSNorm", "dw (tinygrad only)", W.grad.numpy(), T("tg", "rms_dW"))
Q = t64("qk_Q"); rms(Q, t64("qk_W", False), 1e-6).backward(t64("qk_dY", False))
row("QK norm", "dq", Q.grad.numpy(), T("tg", "qk_dQ"), T("us", "qk_dQ", Q.shape))
c, s = [torch.from_numpy(raw(n).astype(np.float64)).reshape(1, 5, 1, 8) for n in ("rope_cos", "rope_sin")]
Qr = t64("rope_Q"); a, b = Qr.chunk(2, -1); Y = torch.cat([a*c - b*s, b*c + a*s], -1); Y.backward(t64("rope_dY", False))
row("RoPE", "y", Y.detach().numpy(), T("tg", "rope_Y"), T("us", "rope_Y", Y.shape)); row("RoPE", "dq", Qr.grad.numpy(), T("tg", "rope_dQ"), T("us", "rope_dQ", Y.shape))
e, g = t64("sw_e"), t64("sw_g"); h = torch.nn.functional.silu(e) * g; h.backward(t64("sw_dh", False))
row("SwiGLU", "h", h.detach().numpy(), T("tg", "sw_h"), T("us", "sw_h", h.shape))
row("SwiGLU", "de", e.grad.numpy(), T("tg", "sw_de"), T("us", "sw_de", h.shape)); row("SwiGLU", "dg", g.grad.numpy(), T("tg", "sw_dg"), T("us", "sw_dg", h.shape))
L = t64("ce_logits"); lab = torch.from_numpy(raw("ce_labels").astype(np.int64))
loss = torch.nn.functional.cross_entropy(L, lab, ignore_index=-100); loss.backward()
row("Cross-entropy", "loss", loss.detach().numpy().reshape(1), T("tg", "ce_loss", (1,)), T("us", "ce_loss", (1,)))
row("Cross-entropy", "dlogits", L.grad.numpy(), T("tg", "ce_dlogits"), T("us", "ce_dlogits", L.shape))
s_ = man["lora_s"]
Wt = {n: torch.from_numpy(T("tg", "W_"+n).astype(np.float64)) for n in ["gate", "up", "down", "q", "kk", "v", "o"]}
# the expanded weight, checked on its own against the table and the scales
for n in Wt:
  k, m = raw(n+"_k"), raw(n+"_m"); ref = (raw("nf4")[k].reshape(-1, 64) * m[:, None]).reshape(k.shape)
  assert np.array_equal(ref.astype(np.float32), T("tg", "W_"+n)), n
AB = {n: (t64(n+"_A"), t64(n+"_B")) for n in Wt}
def lora(x, n): A, B = AB[n]; return x @ Wt[n].T + (x @ A.T) @ (s_ * B.T)
Xm = t64("mlp_X"); Ym = lora(torch.nn.functional.silu(lora(Xm, "gate")) * lora(Xm, "up"), "down"); Ym.backward(t64("mlp_dY", False))
row("LoRA MLP", "y", Ym.detach().numpy(), T("tg", "mlp_Y"), T("us", "mlp_Y", Ym.shape)); row("LoRA MLP", "dx", Xm.grad.numpy(), T("tg", "mlp_dX"), T("us", "mlp_dX", Xm.shape))
for n in ["gate", "up", "down"]:
  for j, L_ in enumerate("AB"): row("LoRA MLP", f"d{n}{L_}", AB[n][j].grad.numpy(), T("tg", f"mlp_{n}{L_}"), T("us", f"mlp_{n}{L_}", AB[n][j].shape))
Xo = t64("o_X"); Yo = lora(Xo, "o"); Yo.backward(t64("o_dY", False))
row("LoRA o_proj", "dx", Xo.grad.numpy(), T("tg", "o_dX"), T("us", "o_dX", Xo.shape))
for j, L_ in enumerate("AB"): row("LoRA o_proj", f"d{L_}", AB["o"][j].grad.numpy(), T("tg", f"o_{L_}"), T("us", f"o_{L_}", AB["o"][j].shape))
Xq = t64("mlp_X"); tot = (lora(Xq, "q")*t64("qkv_dQ", False)).sum() + (lora(Xq, "kk")*t64("qkv_dK", False)).sum() + (lora(Xq, "v")*t64("qkv_dV", False)).sum(); tot.backward()
row("LoRA QKV", "dx", Xq.grad.numpy(), T("tg", "qkv_dX"), T("us", "qkv_dX", Xq.shape))
for n, m in [("q", "q"), ("kk", "k"), ("v", "v")]:
  for j, L_ in enumerate("AB"): row("LoRA QKV", f"d{m}{L_}", AB[n][j].grad.numpy(), T("tg", f"qkv_{m}{L_}"), T("us", f"qkv_{m}{L_}", AB[n][j].shape))
# Attention: the FlashAttention page's boxed formulas, in 64 bits, for each head; a key head collects from its 2 query heads.
q, k, v, dO = [raw(n).astype(np.float64) for n in ("at_q", "at_k", "at_v", "at_dO")]
N, Hq, d = q.shape; tau = d ** -0.5; dq = np.zeros_like(q); dk = np.zeros_like(k); dv = np.zeros_like(v); O = np.zeros_like(q)
for hh in range(Hq):
  Q_, K_, V_, dO_ = q[:, hh], k[:, hh//2], v[:, hh//2], dO[:, hh]
  S = tau * Q_ @ K_.T; S[np.triu_indices(N, 1)] = -np.inf
  P = np.exp(S - S.max(1, keepdims=True)); P /= P.sum(1, keepdims=True); O_ = P @ V_; O[:, hh] = O_
  dV = P.T @ dO_; dP = dO_ @ V_.T; Dd = (dO_ * O_).sum(1, keepdims=True); dS = P * (dP - Dd)
  dq[:, hh] = tau * dS @ K_; dk[:, hh//2] += tau * dS.T @ Q_; dv[:, hh//2] += dV
row("Attention", "O", O, T("tg", "at_O")); row("Attention", "dq", dq, T("tg", "at_dq")); row("Attention", "dk", dk, T("tg", "at_dk")); row("Attention", "dv", dv, T("tg", "at_dv"))
print(f"{'piece':14s}{'what':20s}{'tinygrad':>11s}{'Unsloth':>11s}{'tg vs us':>11s}   (largest difference / largest value of the reference)")
for p, w, a, b, c_ in rows: print(f"{p:14s}{w:20s}{a:11.1e}" + ("" if b is None else f"{b:11.1e}{c_:11.1e}"))
worst = max(max(r[2], r[3] or 0) for r in rows); print("worst", worst); json.dump(rows, open(f"{D}/compare.json", "w"))
