# cstyle.py: from a list to C

:::{admonition} Overview
:class: overview

- One rule for each kind of node returns a piece of text. The text of a node contains the text of its sources.
- A value that is used once is written in place. A value that is used more often gets a name and its own line.
- The languages for CPUs and GPUs are subclasses that replace a few words.
- The chapter has a full trace of the multiplication's list, line by line, and an edge case with a value that is used twice.
:::

Source file: [renderer/cstyle.py](https://github.com/tinygrad/tinygrad/blob/v0.15.0/tinygrad/renderer/cstyle.py).

## The rule in short

Rendering is one function, $T$, from a node to text. It is defined by the operation and by the texts of the sources:

$$
\begin{aligned}
T(a+b)&=\texttt{(}\,T(a)\,\texttt{+}\,T(b)\,\texttt{)}\\
T(\text{load}(p))&=\texttt{(*}\,T(p)\,\texttt{)}\\
T(\text{range }n)&=\texttt{Lidx}\ldots,\ \text{and a line }\texttt{for (...) \{}
\end{aligned}
$$

Taken alone, this would repeat the text of a shared node at each place where it is used. So there is one exception: a value that is used more than once gets a line of its own, and $T$ of that node is then only its name.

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
| `where`, a choice | always | the code excludes it from the values that stay in place, and gives no reason |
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

**Why do the numbers have gaps?** In larger kernels, `alu0` can be followed by `alu19`. Every statement takes a number from the `alu` counter, and that includes stores and the ends of loops. They have no name in the C, so their numbers never show.

### Full trace: from the list to the lines

This is the list for $Y=XW$, in order, without constants. The second column says how many nodes use the value. The third is what the renderer keeps in `r` for later nodes, and the last is the line it writes, if any. The loops over $i$, $j$ and $k$ are `Lidx1`, `Lidx2` and `Lidx0`.

| Node | Used | Text kept in `r` | Line written |
|---|---|---|---|
| `param` | 1 | `args_24` | |
| `buffer` | 3 | `buf0` | `float buf0[1];` |
| `load` ×3 | 1 | `val0`, `val1`, `val2` | `unsigned long val0 = ...;` and two more |
| `range` $i$ | 5 | `Lidx1` | `for (int Lidx1 = 0; Lidx1 < 2; Lidx1++) {` |
| `mul` | 1 | `(Lidx1*3)` | |
| `shl` | 1 | `(Lidx1<<3)` | |
| `range` $j$ | 5 | `Lidx2` | `for (int Lidx2 = 0; Lidx2 < 8; Lidx2++) {` |
| `after` | 1 | `buf0` | |
| `index` | 1 | `(buf0+0)` | |
| `store` | | | `*(buf0+0) = 0.0f;` |
| `range` $k$ | 4 | `Lidx0` | `for (int Lidx0 = 0; Lidx0 < 3; Lidx0++) {` |
| `add` | 1 | `((Lidx1*3)+Lidx0)` | |
| `index` | 1 | `(((float*)(val1))+((Lidx1*3)+Lidx0))` | |
| `load` | 1 | `val3` | `float val3 = (*(((float*)(val1))+((Lidx1*3)+Lidx0)));` |
| `shl`, `add`, `index` | 1 each | `(((float*)(val2))+((Lidx0<<3)+Lidx2))` | |
| `load` | 1 | `val4` | `float val4 = (*(((float*)(val2))+((Lidx0<<3)+Lidx2)));` |
| `after`, `index` | 2 | `(buf0+0)` | |
| `load` of the total | 1 | `(*(buf0+0))` | |
| `mul` | 1 | `(val3*val4)` | |
| `add` | 1 | `((*(buf0+0))+(val3*val4))` | |
| `store` | | | `*(buf0+0) = ((*(buf0+0))+(val3*val4));` |
| `end` $k$ | | | `}` |
| `after`, `index`, `load` | 1 each | `(*(buf0+0))` | |
| `add`, `index` | 1 each | `(((float*)(val0))+((Lidx1<<3)+Lidx2))` | |
| `store` | | | `*(((float*)(val0))+((Lidx1<<3)+Lidx2)) = (*(buf0+0));` |
| `end` $j$, `end` $i$ | | | `}` and `}` |

**The text grows until a statement uses it.** `(Lidx1*3)` is kept after the loop over $i$ opens, goes into the `add`, then into the `index`, and appears on the page only in the line of `val3`. So the multiplication stands in the innermost loop, although {doc}`the linearizer <linearizer>` had placed it outside. Nothing is lost, because the C compiler moves it out again.

**The total is an exception that has to be safe.** A load is normally a line, because its value must be fixed before a later store changes the memory. The total is loaded and stored in the same line, `*(buf0+0) = ((*(buf0+0))+...)`. Nothing can come between, as long as the loaded value is used only once. If it is used twice, as {doc}`a maximum does <lowering>`, it gets a line.

### Edge case: a value used twice

The kernel that divides each row by its sum reads $X[3i+j]$ and writes to the same position. One node, two users:

| Node | Used | Text kept in `r` | Line written |
|---|---|---|---|
| `mul` | 1 | `(Lidx0*3)` | |
| `range` | 2 | `Lidx1` | `for (int Lidx1 = 0; Lidx1 < 3; Lidx1++) {` |
| `add` | **2** | `alu0` | `int alu0 = ((Lidx0*3)+Lidx1);` |
| `index` | 1 | `(((float*)(val1))+alu0)` | |
| `load` | 1 | `val4` | `float val4 = (*(((float*)(val1))+alu0));` |
| `index` | 1 | `(((float*)(val0))+alu0)` | |
| `mul` | 1 | `(val4*val3)` | |
| `store` | | | `*(((float*)(val0))+alu0) = (val4*val3);` |

Only the `add` differs from the trace above. Its text went into a line, and `r` holds the name, so both `index` nodes contain `alu0`. For row 1 and column 2 that line calculates $3+2=5$ once, and the position serves the read of 6 and the write of 0.4.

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
