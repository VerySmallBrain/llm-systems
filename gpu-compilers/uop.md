# ops.py: the UOp graph

:::{admonition} Overview
:class: overview

- A node holds an operation, the nodes it reads and one extra value. Nothing else is stored.
- Two nodes with the same three parts are the same Python object, so repeated work is shared without looking for it.
- Shape, type and loops are calculated from a node's sources the first time they are needed.
:::

Source file: [uop/ops.py](https://github.com/tinygrad/tinygrad/blob/v0.15.0/tinygrad/uop/ops.py). It is about 1,600 lines long. This chapter covers the node itself, and {doc}`the next one <rewrite>` covers how graphs are changed.

## One node

:::{admonition} Question
:class: question

A program is a list of steps, but tinygrad stores it as a graph. What does one node hold, and what does the graph leave out?
:::

Take the position in $X$ that the inner loop reads, $3i+k$. As a graph it has six nodes.

```text
2           a constant, the number of tokens
i           a range that counts to 2
3           a constant
i * 3       reads i and 3
k           a range that counts to 3
i * 3 + k   reads (i * 3) and k
```

Every node has the same three fields.

```python
# uop/ops.py — UOp
class UOp(Mixin, metaclass=UOpMetaClass):
  # Which operation: Ops.ADD
  op:Ops
  # The nodes it reads, in order: (i * 3, k)
  src:tuple[UOp, ...] = tuple()
  # Anything that is not a node. None for ADD, 3 for the constant 3.
  arg:Any = None
```

For the addition, `op` is `Ops.ADD`, `src` holds the multiplication and $k$, and `arg` is empty. For the constant, `src` is empty and `arg` is 3.

**Six nodes, but one of them is used twice.** The constant 3 is the row length of $X$, and it is also the number of steps of $k$. Both use the same node.

Compared with a list of steps, three things are missing.

- **No names.** Python variables point to nodes, but the node doesn't know them. `%7` in the printed form is only a line number.
- **No order.** The graph says that the addition needs the multiplication. It doesn't say whether to calculate $W$'s position before or after $X$'s, because the answer doesn't depend on it. {doc}`linearizer.py <linearizer>` chooses an order at the end.
- **No value.** The node for $3i+k$ is not a number. It describes how to get one when $i$ and $k$ are known.

## Equal nodes are the same object

:::{admonition} Question
:class: question

How can the compiler notice that two parts of a program are the same calculation, without comparing them?
:::

Suppose two different parts of the compiler both build $2+4$. An ordinary Python class would give two objects. Here the second one is never created.

```python
# Example script
x = UOp.const(2) + UOp.const(4)
y = UOp.const(2) + UOp.const(4)
x is y                              # True
x is UOp.const(4) + UOp.const(2)    # False: the sources are in another order
```

Creating a node goes through the class of the class, the metaclass, which looks in a dictionary first.

```python
# uop/ops.py — UOpMetaClass
class UOpMetaClass(type):
  # Every node that exists, stored under its own contents.
  ucache:dict[tuple, weakref.ReferenceType[UOp]] = {}
  def __call__(cls, op:Ops, src:tuple[UOp,...]=tuple(), arg:Any=None):
    # First 2 + 4: the key is not there, so go on.
    # Second 2 + 4: found. Return the node that already exists.
    if (wret:=UOpMetaClass.ucache.get(key:=(op, src, arg, type(arg)), None)) is not None and (ret:=wret()) is not None: return ret
    # Create the node and remember it.
    UOpMetaClass.ucache[key] = weakref.ref(created:=super().__call__(op, src, arg))
    # ...
    return created
```

This is called **hash consing**. It works from the bottom up. When $2+4$ is built for the second time, its two constants are already the same objects as before, so the key `(ADD, (2, 4), None)` is the same key. A large graph therefore never has to be compared with another large graph. If they are equal, they are one object, and `is` answers the question.

**Why is `type(arg)` in the key?** Python treats `True` and `1` as equal dictionary keys. Without the type, asking for the constant `1` could return the constant `True`, which is a boolean node.

**Why a weak reference?** The dictionary would otherwise keep every node alive for ever. A weak reference lets Python delete a node when nothing else uses it, and `UOp.__del__` then removes the key.

### What sharing saves

Add a number to itself, add the result to itself, and repeat 20 times. Do this to $3i+k$, and the expression written out in full has 8,388,607 nodes. The graph has 26: the original six, and one for each doubling. Each doubling reads the same node twice.

Sharing also reaches the generated code. The kernel below divides each row by its sum, and reads and writes the same position. Its index is one node, so the C calculates it once.

```c
int alu0 = ((Lidx0*3)+Lidx1);                 // one node, used twice
float val4 = (*(((float*)(val1))+alu0));      // read
*(((float*)(val0))+alu0) = (val4*val3);       // write
```

### A node is never changed

If a node were modified, every part of the program that shares it would change too, and its key in the dictionary would be wrong. So tinygrad never edits one. (A comment in the source says that the class should be frozen, but that this would be slower.) `replace()` builds a new node with one field different and leaves the old one alone.

```python
# uop/ops.py — UOp.replace()
def replace(self, **kwargs) -> UOp:
  # Take each field from the arguments, or keep the current one.
  new_args = (kwargs.pop("op", self.op), kwargs.pop("src", self.src), kwargs.pop("arg", self.arg))
  assert len(kwargs) == 0, f"unused kwargs in replace {list(kwargs)}"
  # This goes through the dictionary like any other node.
  return UOp(*new_args)
```

Changing a node deep inside a graph therefore means rebuilding everything above it. That is the job of the {doc}`rewrite engine <rewrite>`.

## Properties that are not stored

:::{admonition} Question
:class: question

A node stores no shape, no type and no loop. How does the compiler know them?
:::

They follow from the sources. The first reshape says that $X$ is $2\times1\times3$. The permute says that $W$ is $1\times8\times3$. The multiplication stores nothing about shape, but it can only be $2\times8\times3$.

| Node | Stored in the node | Shape, calculated |
|---|---|---|
| `buffer 6` | 6 | $(6,)$ |
| `reshape [2 1 3]` | $2,1,3$ | $(2,1,3)$ |
| `permute [0 2 1]` | $0,2,1$ | $(1,8,3)$ |
| `mul` | nothing | $(2,8,3)$ |
| `permute [2 0 1]` | $2,0,1$ | $(3,2,8)$ |
| `reduce op=add pop=1` | add, 1 axis | $(2,8)$ |

Storing the shape as well would make two copies of one fact, and a rewrite could change one and forget the other.

The same approach gives the data type, the smallest and largest possible value ({doc}`symbolic.py <symbolic>` relies on these), and the **ranges**: the loops a node is inside.

```python
# uop/ops.py — UOp._ranges
@recursive_property
def _ranges(self) -> dict[UOp, None]:
  # X[i*3 + k] uses i and k. W[k*8 + j] uses k and j.
  # Their product is inside all three: {i, k, j}.
  ret: dict[UOp, None] = {}
  for s in self.src: ret.update(s.ranges)
  # The sum over k finishes that loop. The result is inside {i, j} only.
  for er in self.ended_ranges:
    for r in ((er,) if er.op is Ops.RANGE else er.ranges): ret.pop(r, None)
  return ret
```

No node says "I am inside the loop over $j$". It is inside it because something it reads depends on $j$. Later, this one property decides which line goes inside which loop.

### Calculated once, without recursion

`recursive_property` calculates a value on first use and keeps it. This is safe because a node never changes.

```python
# uop/ops.py — recursive_property.__get__()
def __get__(self, x:UOp|None, owner=None):
  if x is None: return self
  # x is the node we want to know about.
  nm, stack = self.nm, [x]
  while stack:
    # Already known: remove it from the stack.
    if nm in (d:=(node:=stack[-1]).__dict__): stack.pop()
    # Some sources are unknown: work on them first.
    elif missing:=[s for s in node.src if nm not in s.__dict__]: stack.extend(reversed(missing))
    else:
      # Every source is known, so this node can be calculated.
      d[nm] = self.fxn(node)
      stack.pop()
  return x.__dict__[nm]
```

**Why not let the function call itself?** Python stops after about 1,000 nested calls. A graph can be much deeper: a chain of 5,000 additions works here, because the waiting nodes are kept in an ordinary list.

## Visiting every node

:::{admonition} Question
:class: question

If the graph has no order, how can the compiler go through it?
:::

`toposort()` returns every node once, with each node after everything it reads. For $3i+k$ the result is `2, i, 3, i*3, k, i*3+k`.

```python
# uop/ops.py — UOp.toposort()
def toposort(self, gate:Callable|None=None, enter_calls=False) -> dict[UOp, None]:
  # A dict keeps the order in which nodes are added.
  cache: dict[UOp, None] = {}
  stack: list[tuple[UOp, bool]] = [(self, False)] # each stack entry is (node, visited_flag)
  while stack:
    node, visited = stack.pop()
    # The 3 is reached twice, as a factor and as the size of k. Skip it the second time.
    if node in cache: continue
    if not visited:
      if gate is None or gate(node):
        # First visit: put the node back, so that it is finished after its sources.
        stack.append((node, True))
        for s in reversed(node.src if enter_calls else node.src_without_body):
          stack.append((s, False))
    # Second visit: every source is in cache, so the node can be added.
    else: cache[node] = None
  return cache
```

This is one valid order out of many. Swapping $k$ and $i\times3$ would be just as correct. For checking or changing a graph, any valid order will do. For the final C program the choice matters, and that is a separate step.
