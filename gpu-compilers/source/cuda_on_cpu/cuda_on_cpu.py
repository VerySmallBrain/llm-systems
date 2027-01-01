# Runs a tinygrad program on the CUDA kernels that tinygrad v0.15.0 generates, without a GPU.
#   python3 cuda_on_cpu.py ../qwen3_train.py
#   python3 cuda_on_cpu.py ../qwen3_decode.py var
# It registers a device named CUDA. tinygrad chooses and renders the kernels exactly as for a real GPU of this
# architecture (sm_89, an RTX 4090). NVIDIA's own compiler, NVRTC, must accept each one (CHECK=0 skips this, CUDA_PATH
# and NVRTC_PATH say where it is). Then g++ 13 or newer builds the same text with cuda_on_cpu.h and runs it on the CPU.
import sys, os, types, re, ctypes, hashlib, runpy, subprocess, tempfile
os.environ["DEV"] = "CUDA"; os.environ.setdefault("PARALLEL", "0")
import tinygrad, tinygrad.device as device, tinygrad.codegen.hcq2
from tinygrad.dtype import AddrSpace
from tinygrad.renderer import Compiler
from tinygrad.renderer.cstyle import CUDARenderer
from tinygrad.runtime.support import compiler_cuda

HERE, BUILD = os.path.dirname(os.path.abspath(__file__)), os.path.join(tempfile.gettempdir(), "cuda_on_cpu")
os.makedirs(BUILD, exist_ok=True)
ARCH, CHECK = os.getenv("ARCH", "sm_89"), os.getenv("CHECK", "1") != "0"
RUNS = []   # (kernel, blocks, threads in a block, __syncthreads() calls, tensor core calls) for every launch

# CUDA is normally started through a command queue written for the GPU. This device runs kernels one by one instead.
for m in list(sys.modules.values()):
  if getattr(m, "__name__", "").startswith("tinygrad") and hasattr(m, "HCQ_DEVS"): m.HCQ_DEVS = m.HCQ_DEVS - {"CUDA"}

class KeepSource(Compiler):   # let NVRTC compile the kernel, then return its source instead of the PTX
  def __init__(self, arch, ptx=True):
    super().__init__(None); self.nvrtc = nvrtc_class(arch, ptx) if CHECK else None
  def compile(self, src):
    if self.nvrtc is not None: self.nvrtc.compile(src)
    return src.encode()
nvrtc_class, compiler_cuda.NVRTCCompiler = compiler_cuda.NVRTCCompiler, KeepSource

def build(name, src):
  params = [p.strip() for p in re.search(r'extern "C".*?\b' + re.escape(name) + r"\((.*?)\) \{", src, re.S).group(1).split(",")]
  # mma.sync is the only assembly in these kernels. Everything else is C++ that g++ understands.
  t = "nv_bfloat16" if "nv_bfloat168 a" in src else "half" if "half8 a" in src else "float"
  src = re.sub(r"int \*a_pk.*?return c;", f"mma_m16n8k16((const {t}*)&a, (const {t}*)&b, (float*)&c); return c;", src, flags=re.S)
  src = re.sub(r"#include <cuda_b?fp?16\.h>", "", src)
  args = ", ".join(f"({p.rsplit('*', 1)[0]}*)a[{i}]" if "*" in p else f"*(const {p.replace('const ', '').split()[0]}*)a[{i}]" for i, p in enumerate(params))
  full = f'#include "{HERE}/cuda_on_cpu.h"\n{src}\nextern "C" void entry(const unsigned* g, const unsigned* l, void** a, long* n) ' \
         f'{{ n_sync = n_mma = 0; launch(g, l, [&] {{ {name}({args}); }}); n[0] = n_sync; n[1] = n_mma; }}\n'
  path = os.path.join(BUILD, hashlib.sha256(full.encode()).hexdigest()[:24])
  if not os.path.exists(path + ".so"):
    with open(path + ".cpp", "w") as f: f.write(full)
    subprocess.run(["g++", "-std=c++20", "-O1", "-w", "-shared", "-fPIC", "-pthread", "-ffp-contract=off", "-fexcess-precision=16",
                    path + ".cpp", "-o", path + ".so"], check=True)
  return ctypes.CDLL(path + ".so").entry

class CPUProgram(device.Program):
  def __init__(self, dev, obj, links): self.name, self.sig, self.fn = obj.name, obj.signature, build(obj.name, obj.lib.decode())
  def __call__(self, *args, global_size=(1, 1, 1), local_size=(1, 1, 1), **kwargs):
    # A buffer is an address. A Variable is a number, so pass the address of a copy.
    vals = [ctypes.c_int64(int(b)) if space is AddrSpace.ALU else b for b, (_, space, _, _) in zip(args, self.sig)]
    a, n = (ctypes.c_void_p * len(vals))(*[v if isinstance(v, int) else ctypes.addressof(v) for v in vals]), (ctypes.c_long * 2)()
    self.fn((ctypes.c_uint * 3)(*global_size), (ctypes.c_uint * 3)(*local_size), a, n)
    RUNS.append((self.name, tuple(global_size), tuple(local_size), n[0], n[1]))

class CUDADevice(device.Compiled):
  renderers = [CUDARenderer]
  def __init__(self, name): super().__init__(name, device.HostAllocator(self), CPUProgram, arch=ARCH)
ops_cuda = types.ModuleType("tinygrad.runtime.ops_cuda"); ops_cuda.CUDADevice = CUDADevice
sys.modules["tinygrad.runtime.ops_cuda"] = ops_cuda

if __name__ == "__main__":
  sys.modules["cuda_on_cpu"], sys.argv = sys.modules["__main__"], sys.argv[1:]
  sys.path.insert(0, os.path.dirname(os.path.abspath(sys.argv[0])))
  runpy.run_path(sys.argv[0], run_name="__main__")
  kinds = {r[0] for r in RUNS}
  print(f"{len(RUNS)} kernel launches, {len(kinds)} different names, {len({r[0] for r in RUNS if r[3]})} of them with __syncthreads(), "
        f"{len({r[0] for r in RUNS if r[4]})} with tensor cores")
