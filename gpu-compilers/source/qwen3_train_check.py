# Checks qwen3_train.py against 64-bit PyTorch autograd on the same weights. Only this check uses PyTorch.
# Run from this folder: DEV=CPU python3 qwen3_train_check.py
import runpy, numpy as np, torch
g = runpy.run_path("qwen3_train.py")
W = {n: torch.tensor(w.numpy(), dtype=torch.float64, requires_grad=True) for n, w in zip(g["params"], g["weights"])}
G = {n: gr.numpy() for n, gr in zip(g["params"], g["grads"])}
nh, nkv, hd, T = 4, 2, 16, 6
ids = torch.tensor([5, 17, 99, 3, 64, 17])
def rms(x, w, eps=1e-6): return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * w
inv = 1.0 / (10000.0 ** (torch.arange(0, hd, 2, dtype=torch.float64) / hd))
ang = torch.arange(T, dtype=torch.float64)[:, None] * inv
cos, sin = ang.cos()[:, None], ang.sin()[:, None]
def rope(x): a, b = x.chunk(2, -1); return torch.cat([a*cos - b*sin, b*cos + a*sin], -1)
x, res = W["embed_tokens"][ids], None
for i in range(2):
  res = x if res is None else x + res
  q, k, v = (rms(res, W[f"{i}.in_norm"]) @ W[f"{i}.qkv"].T).split([nh*hd, nkv*hd, nkv*hd], -1)
  q, k, v = q.view(T, nh, hd), k.view(T, nkv, hd), v.view(T, nkv, hd)
  q, k = rope(rms(q, W[f"{i}.q_norm"])), rope(rms(k, W[f"{i}.k_norm"]))
  k, v = k.repeat_interleave(nh // nkv, 1), v.repeat_interleave(nh // nkv, 1)
  s = torch.einsum("qhd,khd->hqk", q, k) * hd ** -0.5
  s = s.masked_fill(torch.triu(torch.ones(T, T, dtype=torch.bool), 1), -float("inf"))
  res = torch.einsum("hqk,khd->qhd", s.softmax(-1), v).reshape(T, nh*hd) @ W[f"{i}.o"].T + res
  gate, up = (rms(res, W[f"{i}.post_norm"]) @ W[f"{i}.gate_up"].T).chunk(2, -1)
  x = (torch.nn.functional.silu(gate) * up) @ W[f"{i}.down"].T
logits = rms(x + res, W["norm"]) @ W["embed_tokens"].T
loss = torch.nn.functional.cross_entropy(logits[:-1], ids[1:]); loss.backward()
worst = max(np.abs(G[n] - W[n].grad.numpy()).max() / np.abs(W[n].grad.numpy()).max() for n in W)
print(f"PyTorch, 64 bits: loss {loss.item():.4f}")
print(f"largest difference in {len(W)} gradients, relative to each one's largest entry: {worst:.1e}")
rows = int((np.abs(W['embed_tokens'].grad.numpy()).sum(1) > 0).sum())
print(f"embedding rows with a gradient: {rows} of 128, for {len(set(ids.tolist()))} different input tokens")
