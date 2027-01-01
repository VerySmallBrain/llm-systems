# Compilers for GPU kernels

How a compiler turns one line of tensor code into a kernel, file by file. The code explained here is **tinygrad v0.15.0**.

The {doc}`GPU kernel programming <../gpu-kernels/index>` course is about writing kernels by hand. This one is about the program that writes them.

## The codebase

[tinygrad](https://github.com/tinygrad/tinygrad) is a deep learning framework by George Hotz's company, tiny corp. Its tensors look like PyTorch's, and it can train and run the same kinds of model. The difference is underneath. PyTorch normally calls kernels that people wrote in advance. tinygrad contains its own compiler and generates each kernel when it is needed.

| Detail | tinygrad |
|---|---|
| Version | [v0.15.0](https://github.com/tinygrad/tinygrad/tree/v0.15.0), commit `c93099d08`, 25 December 2026 |
| Language | Python, 34,461 lines without generated files |
| Licence | MIT |
| Install | `pip install tinygrad==0.15.0` |

More than half of those lines are drivers, renderers for particular devices, layers and a server for language models. The path from a tensor to a kernel goes through far fewer files. The folders `late/` and `opt/` are inside `codegen/`.

| File | Lines | What it does | Chapter |
|---|---|---|---|
| `uop/ops.py` | 1,934 | The graph, and the engine that rewrites it | {doc}`The graph <uop>`, {doc}`Rewriting <rewrite>`, {doc}`The engine <engine>` |
| `uop/symbolic.py`, `uop/divandmod.py` | 597 | Simplifies arithmetic | {doc}`Simplifying <symbolic>` |
| `codegen/indexing.py` | 44 | Turns shapes into memory positions | {doc}`Movement operations <indexing>` |
| `codegen/rangeify.py` | 206 | Creates loops and splits the program into kernels | {doc}`Graph to kernels <rangeify>` |
| `codegen/__init__.py` | 745 | Runs the lowering passes on one kernel | {doc}`Sums and reads <lowering>` |
| `late/linearizer.py` | 89 | Puts the graph in order | {doc}`Graph to list <linearizer>` |
| `renderer/cstyle.py` | 633 | Writes C and CUDA | {doc}`List to C <cstyle>` |
| `codegen/decomp/transcendental.py` | 294 | Writes exp, sin and square root from simpler operations | {doc}`exp, sin and sqrt <transcendental>` |
| `opt/postrange.py`, `opt/heuristic.py` | 441 | Makes loops faster | {doc}`Speed <postrange>` |
| `codegen/gpudims.py` | 93 | Turns loops into threads | {doc}`GPU threads <gpudims>` |
| `mixin/gradient.py` | 134 | Builds the backward pass | {doc}`Gradients <gradient>` |

## The book

No knowledge of compilers is needed. The chapters share one small example: two tokens go through the packed query, key and value projection from {doc}`nano-vLLM's linear.py <../nano-vllm/linear>`. {doc}`Qwen3 <qwen3>` then runs nano-vLLM's whole model through the same compiler, and four later chapters follow that model further: {doc}`its exponentials and sines <transcendental>`, {doc}`its sums on a GPU <qwen3_gpu>`, {doc}`one training step <qwen3_training>` and {doc}`decoding one token at a time <qwen3_decode>`. The {doc}`first page <motivation>` asks why a compiler is worth having beside NVIDIA's hand-written kernels.

| Part | Question it answers |
|---|---|
| {doc}`The graph <start>` | How is a program stored, and how can parts of it be replaced safely? |
| {doc}`From tensors to loops <indexing>` | How do shapes become loops and memory positions? |
| {doc}`From loops to C <lowering>` | How does a graph without an order become a list of instructions? |
| {doc}`Speed and GPUs <postrange>` | How can the same arithmetic run faster, and on many threads? |
| {doc}`Training <gradient>` | How is the backward pass built from the forward graph? |
| {doc}`A whole model <qwen3>` | What does the compiler make of nano-vLLM's Qwen3, and are its choices good? Where do its exponentials come from, how are its sums shared on a GPU, and how does it train and decode? |
| {doc}`The full trace <trace_projection>` | What does the whole graph look like after each step? |

Most chapters about one file have the same order. They open with the idea in equations, go through the code with values in its comments, and close with a full trace of the normal case and of the cases where something different happens. The last part follows one product through every step.

**What is left out:** the parts of these files that the example never reaches, and everything about running a finished kernel. Tensor cores appear on {doc}`the first page <motivation>` and in {doc}`Qwen3 on a GPU <qwen3_gpu>`, as something that the compiler uses, but the code that chooses them isn't explained. Also left out are several GPUs, image textures, search over kernels and the device drivers.

## Try it

```python
# example.py
from tinygrad import Tensor
X = Tensor([[1., 2, 3], [4, 5, 6]]).realize()
W = Tensor([[1., 0, 2, -1, 0, 3, 1, 2],
            [0, 1, -1, 2, 1, -2, 3, -2],
            [2, 1, 0, 1, -1, 1, 2, 0]]).realize()
print((X @ W).tolist())
```

On a CPU, tinygrad needs [clang](https://clang.llvm.org/) to compile the C.

```bash
# Print the generated C
DEV=CPU NOOPT=1 DEBUG=4 python3 example.py
# Open the graph after every pass in a browser
DEV=CPU NOOPT=1 VIZ=1 python3 example.py
```

The CUDA kernels can be looked at without a GPU, and with one more step they can also be run. The section "Run the whole model without a GPU" in {doc}`Qwen3 on a GPU <qwen3_gpu>` shows how.

## How it was written

This book was written by Claude, an AI model, from the source code. It was written after studying how the {doc}`nano-vLLM <../nano-vllm/index>` course explains its code. A program compared every quoted line with the source, and the graphs, kernels and results were recorded from real runs. On 1 January 2027 every chapter was checked again from the beginning, by running the code behind its claims. {doc}`How this book was made <method>` describes the steps, the checks and what they can't catch.

```{toctree}
:hidden:
:caption: Part I, The graph

Why a compiler, beside hand-written kernels <motivation>
From a tensor product to C <start>
ops.py: the UOp graph <uop>
ops.py: rewriting the graph <rewrite>
ops.py: the engine, line by line <engine>
symbolic.py: simplifying <symbolic>
```

```{toctree}
:hidden:
:caption: Part II, Tensors to loops

indexing.py: movement operations <indexing>
rangeify.py: graph to kernels <rangeify>
```

```{toctree}
:hidden:
:caption: Part III, Loops to C

codegen: sums and reads <lowering>
linearizer.py: graph to list <linearizer>
cstyle.py: list to C <cstyle>
```

```{toctree}
:hidden:
:caption: Part IV, Speed and GPUs

postrange.py: faster loops <postrange>
gpudims.py: loops to threads <gpudims>
```

```{toctree}
:hidden:
:caption: Part V, Training

gradient.py: backward pass <gradient>
```

```{toctree}
:hidden:
:caption: Part VI, A whole model

Qwen3: nano-vLLM's model <qwen3>
transcendental.py: exp, sin and square root <transcendental>
Qwen3 on a GPU: one sum, many threads <qwen3_gpu>
Qwen3: one training step <qwen3_training>
Qwen3: decoding with a length that changes <qwen3_decode>
```

```{toctree}
:hidden:
:caption: Part VII, The full trace

One projection, from tensor to C <trace_projection>
```

```{toctree}
:hidden:
:caption: About this course

How this book was made <method>
10-411: overview and links <course_10411>
```

These notes quote the source of [tinygrad](https://github.com/tinygrad/tinygrad), copyright (c) 2024 the tiny corp, used under its [MIT licence](https://github.com/VerySmallBrain/llm-systems/blob/main/LICENSE-tinygrad). The Qwen3 chapter also quotes nano-vLLM, copyright (c) 2025 Xingkai Yu, used under its [MIT licence](https://github.com/VerySmallBrain/llm-systems/blob/main/LICENSE-nano-vllm).
