# 10-411: overview and links

[10-411: Compilers for Machine Learning](https://10-411.com/) is the course that George Hotz teaches at Carnegie Mellon University in Spring 2027. His students build a compiler from scratch. The chapters here explain a finished one, tinygrad, which uses the same kind of graph.

## Links

| Link | What it is |
|---|---|
| [Course homepage](https://10-411.com/) | Schedule, grading, rules and assignments |
| [Technical syllabus](https://gist.github.com/geohot/4768597d9dc536446ee2d5de1f29e89d) | George Hotz's own week-by-week outline, with the operations each week adds |
| [Week 1 assignment](https://10-411.com/assignments/week1.pdf) | A draft PDF: compile and check small programs |
| [tinygrad](https://github.com/tinygrad/tinygrad) | His deep learning framework, whose compiler uses the same kind of graph. MIT licence. |
| [tinygrad developer docs](https://docs.tinygrad.org/developer/developer/) | How a tensor operation becomes a kernel |
| [Qwen3 written in UOps](https://gist.github.com/geohot/8a91117a3c01d83893266affeee4e073) | All of Qwen3-0.6B as one short program for the course's compiler |

The homepage says the course will have its own GitHub repository, but there was no link to it when this page was last checked, on 28 December 2026. The homepage is still marked as a draft. The assignments will be public, but [the lectures won't be](https://x.com/__tinygrad__/status/2117829167400267856).

## What the course builds

Students write one compiler from scratch and add to it every week. It starts with simple arithmetic and ends with a language model that improves GPU kernels.

Every program is a graph of small operations called **UOps**. Compiling means rewriting that graph, step by step, until it can be printed as C or GPU code.

| Week | Starts (2027) | Topic | Chapters here |
|---|---|---|---|
| 1 | 20 Jan | UOps and rewrites | {doc}`ops.py <uop>`, {doc}`rewriting <rewrite>`, {doc}`symbolic.py <symbolic>` |
| 2 | 27 Jan | Loads, stores and memory | {doc}`lowering <lowering>` |
| 3 | 3 Feb | Loops, rendering and runtime | {doc}`linearizer.py <linearizer>`, {doc}`cstyle.py <cstyle>` |
| 4 | 10 Feb | Rangeify, reduce and materialisation | {doc}`rangeify.py <rangeify>`, {doc}`lowering <lowering>` |
| 5 | 17 Feb | Movement operations | {doc}`indexing.py <indexing>` |
| 6 | 24 Feb | Autodiff and speed | {doc}`gradient.py <gradient>`, {doc}`postrange.py <postrange>` |
| 7 | 3 Mar | Memory hierarchies, kernels and threading |  |
| 8 | 17 Mar | GPUs | {doc}`gpudims.py <gpudims>` |
| 9 | 24 Mar | Multiple GPUs and sharding |  |
| 10 | 31 Mar | Formal verification |  |
| 11 | 7 Apr | LLM-based optimisation |  |
| 12–14 | 14 Apr | Final project |  |

**What to know first.** The course requires [15-213](https://www.cs.cmu.edu/~213/), on computer systems, and [10-301](https://www.cs.cmu.edu/~10301/), on machine learning. The syllabus also expects you to be comfortable with C and some GPU programming.

**Rules worth copying when studying alone:**

- Write the tests first. Each week's tests are due two days before the compiler.
- Don't build on BLAS, cuBLAS, PyTorch, MLIR, Triton or tinygrad. Clang, LLVM and the CUDA APIs are allowed. So tinygrad is there to read, not to use.
- AI may help with everything, including writing the compiler, but not in quizzes. You have to understand everything you hand in, or you fail the class.

## From tensor to kernel in tinygrad

| Stage | What happens |
|---|---|
| Frontend | Tensor operations build a graph of UOps. Nothing runs yet. |
| Scheduler | The graph is split into pieces that each fit in one kernel. |
| Lowering | Each piece becomes a flat list of UOps, then source code, then a binary. |
| Execution | The kernels are launched on the device in order. |

## The same model, two ways

The {doc}`nano-vLLM <../nano-vllm/index>` course follows Qwen3-0.6B through PyTorch modules. The UOps version runs the same model without them, and it packs the same projections together:

| Weight, for one layer | nano-vLLM | UOps version |
|---|---|---|
| Query, key and value | $(4096,1024)$ | $(1024,32,2,64)$ |
| Gate and up | $(6144,1024)$ | $(1024,2,3072)$ |

Both layouts hold the same number of values. nano-vLLM puts the output features first. The UOps version puts the 1024 input features first and gives the heads their own axis: $32=16+8+8$ query, key and value heads, each with $2\times64=128$ output features. The two halves of 64 are the pairs that rotary embedding rotates.

To compare them, read {doc}`qwen3.py <../nano-vllm/qwen3>` and {doc}`linear.py <../nano-vllm/linear>` first. Then {doc}`the Qwen3 chapter <qwen3>` puts both versions next to a third one, in tinygrad.
