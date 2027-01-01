# Step 3 of 4. Needs PyTorch and Triton, no GPU. Run: python3 us_side.py
# The Unsloth side: Unsloth 808211931's own autograd functions and Triton kernels, run by Triton's interpreter.
import unsloth_env as U, torch, numpy as np, json
from io_raw import D, manifest
man = manifest()
def get(n):
  dt, shape = man[n]; return torch.from_numpy(np.fromfile(f"{D}/{n}.bin", dtype=dt).reshape(shape).copy())
def save(n, t): t.detach().float().contiguous().numpy().tofile(f"{D}/us_{n}.bin")
def tg(n, shape):  # the tinygrad side's expanded 4-bit weights, so both sides multiply by the same numbers
  return torch.from_numpy(np.fromfile(f"{D}/tg_{n}.bin", dtype=np.float32).reshape(shape).copy())

# RMSNorm: Fast_RMS_Layernorm.apply(X, W, eps). Its backward writes dX over dY, so pass a copy.
X = get("rms_X").requires_grad_(); W = get("rms_W")
Y = U.rms_layernorm.Fast_RMS_Layernorm.apply(X, W, 1e-5); Y.backward(get("rms_dY").clone())
save("rms_Y", Y); save("rms_dX", X.grad)
# QK norm: the same kernel, with each head's 16 features as one row
Q = get("qk_Q").requires_grad_()
Y = U.rms_layernorm.Fast_RMS_Layernorm.apply(Q, get("qk_W"), 1e-6); Y.backward(get("qk_dY").clone()); save("qk_dQ", Q.grad)

# RoPE: (batch, seq, heads, head_dim); cos and sin hold each half twice, as Hugging Face builds them
c, s_ = get("rope_cos"), get("rope_sin"); cos, sin = torch.cat([c, c], -1), torch.cat([s_, s_], -1)
Qr = get("rope_Q").requires_grad_()
Y = U.rope_embedding.Fast_RoPE_Embedding.apply(Qr.clone(), cos, sin)   # forward writes over its input
Y.backward(get("rope_dY").clone()); save("rope_Y", Y); save("rope_dQ", Qr.grad)

# SwiGLU: forward kernel, then the backward kernel that writes its three results over its inputs
e, g = get("sw_e"), get("sw_g")
h = U.swiglu.swiglu_fg_kernel(e[None], g[None])[0]; save("sw_h", h)
DW, E, G = get("sw_dh").clone(), e.clone(), g.clone()
h2, DWf, DWdfg = U.swiglu.swiglu_DWf_DW_dfg_kernel(DW, E, G)
save("sw_dg", DWf); save("sw_de", DWdfg); save("sw_h2", h2)

# Cross-entropy: fast_cross_entropy_loss(logits, labels) = sum of row losses / number of labels that count
L = get("ce_logits").clone().requires_grad_()
loss = U.cross_entropy_loss.fast_cross_entropy_loss(L[None], get("ce_labels").long()[None]); loss.backward()
save("ce_loss", loss.reshape(1)); save("ce_dlogits", L.grad)

# LoRA. quant_state None makes fast_dequantize() return W unchanged, so W is the expanded 4-bit weight.
s = man["lora_s"]
Wt = {n: tg("W_"+n, get(n+"_k").shape) for n in ["gate", "up", "down", "q", "kk", "v", "o"]}
AB = {n: (get(n+"_A").requires_grad_(), get(n+"_B").requires_grad_()) for n in Wt}
def args(n): A, B = AB[n]; return (Wt[n], None, A, B, s)
Xm = get("mlp_X").requires_grad_()
Ym = U.fast_lora.LoRA_MLP.apply(Xm.clone(), *args("gate"), *args("up"), *args("down"))   # backward writes dX over X
Ym.backward(get("mlp_dY")); save("mlp_Y", Ym); save("mlp_dX", Xm.grad)
for n in ["gate", "up", "down"]: save(f"mlp_{n}A", AB[n][0].grad); save(f"mlp_{n}B", AB[n][1].grad)
Xo = get("o_X").requires_grad_()
Yo = U.fast_lora.LoRA_W.apply(Xo, *args("o")); Yo.backward(get("o_dY")); save("o_Y", Yo); save("o_dX", Xo.grad)
save("o_A", AB["o"][0].grad); save("o_B", AB["o"][1].grad)
Xq = get("mlp_X").requires_grad_()
Qp, Kp, Vp = U.fast_lora.LoRA_QKV.apply(Xq.clone(), *args("q"), *args("kk"), *args("v"))
torch.autograd.backward([Qp, Kp, Vp], [get("qkv_dQ"), get("qkv_dK"), get("qkv_dV")])
save("qkv_dX", Xq.grad)
for n, m in [("q", "q"), ("kk", "k"), ("v", "v")]: save(f"qkv_{m}A", AB[n][0].grad); save(f"qkv_{m}B", AB[n][1].grad)
print("done")
