# cstyle.py: from a list to C

:::{admonition} Overview
:class: overview

- One rule for each kind of node returns a piece of text. The text of a node contains the text of its sources.
- A value that is used once is written in place. A value that is used more often gets a name and its own line.
- The languages for CPUs and GPUs are subclasses that replace a few words.
:::

Source file: [renderer/cstyle.py](https://github.com/tinygrad/tinygrad/blob/v0.15.0/tinygrad/renderer/cstyle.py).

## From a node to text

:::{admonition} Question
:class: question

Every decision has been made: the loops, the positions and the order. How does a node become a line of C?
:::

The renderer goes through the list from the {doc}`linearizer <linearizer>` once, from top to bottom. It keeps a dictionary `r` from each node to its text. Because sources come first, their text is always ready.

For the position $3i+k$:

| Node | Text | Built from |
|---|---|---|
| `range` $i$ | `Lidx1` | a name |
| `3` | `3` | the constant |
| `mul` | `(Lidx1*3)` | the two texts above, with `*` between them |
| `range` $k$ | `Lidx0` | a name |
| `add` | `((Lidx1*3)+Lidx0)` | the texts of `mul` and $k$ |

Every operation gets brackets, whether it needs them or not. That is ugly to read, and it means that the renderer never has to think about which operator goes first.

The text comes from a `PatternMatcher`, the same tool that {doc}`rewrites the graph <rewrite>`. Here a rule returns a string where other passes return a node.

```python
# renderer/cstyle.py — a few rules of base_rewrite
# "for (int Lidx1 = 0; Lidx1 < 2; Lidx1++) {"
(UPat(Ops.RANGE, name="x"),
 lambda ctx,x: f"for ({ctx.render_dtype(x.dtype)} {ctx[x]} = 0; {ctx[x]} < {ctx[x.src[0]]}; {ctx[x]}++) {{"),
# "}"
(UPat((Ops.ENDIF, Ops.END)), lambda ctx: "}"),
# "(*(((float*)(val1))+((Lidx1*3)+Lidx0)))": a star in front of the place reads it.
(UPat(Ops.LOAD, src=(UPat.var('bidx'),)), lambda ctx,bidx: f"({ctx.render_access(bidx)})"),
# "*(buf0+0) = 0.0f;"
(UPat(Ops.STORE, src=(UPat.var('bidx'), UPat.var("var"))), lambda ctx,bidx,var: f"{ctx.render_access(bidx)} = {ctx[var]};"),
```

`ctx` is the renderer, and `ctx[x]` looks up the text of `x` in `r`.

## When a value gets its own line

:::{admonition} Question
:class: question

The text of a node contains the text of its sources. What if two nodes use the same source?
:::

Then the text would appear twice, and the processor would do the work twice. The graph shares that node, and the C should too. So the renderer first counts how often every node is used, and decides:

- **used once:** keep the text in `r`, and let the user insert it.
- **used more often:** write a line `int alu0 = ...;` and keep only the name `alu0`.

In the kernel that divides each row by its sum, the position is used for the read and for the write.

```c
int alu0 = ((Lidx0*3)+Lidx1);
float val4 = (*(((float*)(val1))+alu0));
*(((float*)(val0))+alu0) = (val4*val3);
```

Some nodes ignore the count.

| Node | Own line? | Why |
|---|---|---|
| `range`, `end`, `store` | always | they are statements, not values |
| `load` from an array | always | the line fixes the moment of the read |
| `load` of the total, used once | no | written as `*(buf0+0)` in the addition |
| `index` | never | it is only an address, and `load` or `store` completes it |
| constant | never | `3` is shorter than a name |
| `after` | no text at all | it only stated an order, and the list has one |

```python
# renderer/cstyle.py — CStyleLanguage._render()
# u is one node of the list, and l is its text.
l: str|None = self.string_rewrite.rewrite(u, ctx=self)
# ...
if (u.op is not Ops.CAST or u.max_numel() == 1) and ((u.op is Ops.CAST and u.src[0].op is Ops.CONST) or \
  # An address is always written in place.
  u.op in {Ops.INDEX, Ops.SHRINK, Ops.REFPARAM} or \
  (u.op is Ops.CALL and u.body.op is Ops.NATIVE and u.body.arg.fmt and u.arg.inline) or \
  # The total, read once.
  (u.op is Ops.LOAD and u.src[0].addrspace == AddrSpace.REG and child_count[u] == 1) or \
  (u.op in {Ops.CAST, Ops.BITCAST} and u.addrspace in (AddrSpace.GLOBAL, AddrSpace.LOCAL)) or \
  # Arithmetic that is used once: (Lidx1*3), (val3*val4).
  (u.op in {Ops.STACK, *(GroupOp.ALU-{Ops.WHERE}), Ops.CAST, Ops.BITCAST} and child_count[u] == 1 and not getenv("EXPAND_SSA"))):
  # Written in place: remember the text.
  r[u] = l
else:
  if u.op not in {Ops.RANGE, Ops.BUFFER, Ops.BINARY} and u.dtype != dtypes.void:
    # A new line: "float val3 = (*(...));". r[u] stays "val3".
    l = f"{self.render_type(u)} {r[u]} = {l}" + (";" if u.op is not Ops.SPECIAL else "")
  # ...
  kernel.append("\n".join("  "*depth + line for line in l.split("\n")))
```

The names count upwards for each kind: `val0`, `val1` for loads, `alu0`, `alu1` for arithmetic, `buf0` for cells. A loop is called `Lidx` and its number.

### The finished kernel

```c
void r_2_8_3(unsigned char* restrict args_24) {
  float buf0[1];
  unsigned long val0 = (*(((unsigned long*)(args_24))+0));
  unsigned long val1 = (*(((unsigned long*)(args_24))+1));
  unsigned long val2 = (*(((unsigned long*)(args_24))+2));
  for (int Lidx1 = 0; Lidx1 < 2; Lidx1++) {
    for (int Lidx2 = 0; Lidx2 < 8; Lidx2++) {
      *(buf0+0) = 0.0f;
      for (int Lidx0 = 0; Lidx0 < 3; Lidx0++) {
        float val3 = (*(((float*)(val1))+((Lidx1*3)+Lidx0)));
        float val4 = (*(((float*)(val2))+((Lidx0<<3)+Lidx2)));
        *(buf0+0) = ((*(buf0+0))+(val3*val4));
      }
      *(((float*)(val0))+((Lidx1<<3)+Lidx2)) = (*(buf0+0));
    }
  }
}
```

- `r_2_8_3` stands for a reduce kernel with loops of 2, 8 and 3.
- `args_24` is one block of 24 bytes with three addresses of 8 bytes each. A late pass, `pack args`, creates it, so that every CPU kernel can be started in the same way.
- `val0`, `val1` and `val2` are the addresses of $Y$, $X$ and $W$.
- `buf0` is the running total, and `Lidx1`, `Lidx2` and `Lidx0` are $i$, $j$ and $k$.

It is the program from {doc}`the first chapter <start>`. The C compiler turns it into machine code, and `y.tolist()` starts it.

## One renderer for many languages

:::{admonition} Question
:class: question

A GPU doesn't run this C. How much of the renderer has to change?
:::

Very little, because CUDA, Metal and OpenCL are all close relatives of C. `CStyleLanguage` contains the walk through the list. A subclass changes the words.

| | CPU | CUDA |
|---|---|---|
| Start of a function | `void` | `extern "C" __global__ void __launch_bounds__(...)` |
| Memory shared by a group of threads | none | `__shared__` |
| The number of a thread | none | `threadIdx.x`, `blockIdx.x` |
| Wait for the other threads | none needed | `__syncthreads();` |

```python
# renderer/cstyle.py — CUDARenderer
kernel_typedef = "extern \"C\" __global__ void __launch_bounds__({launch_bounds})"
smem_prefix = "__shared__ __align__(16) "
# ...
code_for_workitem = {"g": lambda x: f"blockIdx.{chr(120+int(x))}", "l": lambda x: f"threadIdx.{chr(120+int(x))}"}
```

The graph passes change more than the renderer does. {doc}`gpudims.py <gpudims>` shows how loops become threads, before any text is written.
