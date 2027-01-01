# tinygrad beside Unsloth

The numbers in the "tinygrad beside Unsloth" boxes of the Unsloth course come from these four steps.

1. `prep.py` writes random inputs into `data/`, as raw bytes.
2. `tg_side.py` computes every forward pass and gradient with tinygrad v0.15.0 only. It imports no PyTorch, Triton or NumPy, and prints the list to prove it.
3. `us_side.py` runs Unsloth's own autograd functions and Triton kernels, at commit 808211931, on a CPU through Triton's interpreter (`unsloth_env.py` sets that up).
4. `compare.py` compares both with a 64-bit reference computed by PyTorch autograd.

Run from this folder, in this order: python3 prep.py, python3 tg_side.py, python3 us_side.py, python3 compare.py.
Checked with tinygrad 0.15.0, NumPy, PyTorch 2.x and Triton 3.9.0 on a CPU, with no GPU.
