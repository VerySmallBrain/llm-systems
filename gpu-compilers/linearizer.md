# linearizer.py: from a graph to a list

:::{admonition} Overview
:class: overview

- C is a list of lines. The linearizer turns the graph into a list in which everything comes after what it needs.
- Many orders satisfy the graph. Sorting by loop depth keeps each line in the outermost loop where it can be.
- Loops that don't depend on each other get their nesting from `add_control_flow()`.
- The chapter ends with full traces: the choices for the multiplication, one by one, and an edge case with two loops side by side.
:::

Source file: [codegen/late/linearizer.py](https://github.com/tinygrad/tinygrad/blob/v0.15.0/tinygrad/codegen/late/linearizer.py).

## The rule in short

A graph says what each node needs. A list also needs an order, so the linearizer has to answer one question for every two nodes that don't need each other: which comes first? It uses three rules.

1. **Sources first.** If $v$ is a source of $u$, then $v$ comes before $u$. Breaking this rule gives a program that uses a number before it exists.
2. **Outer before inner.** Let $n(u)$ be the number of loops that $u$ is inside. Of two nodes that are free to go in either order, the one with the smaller $n$ comes first, so it lands outside the other's loop.
3. **Ties by kind.** With equal $n$, open memory and loads come early, and stores and the openings of loops come late. If even the kind is equal, the contents of the two nodes are compared, so the same graph always gives the same list.

Together they give every node a key, $(n,\ \text{kind})$, and the list is the order closest to the sorted keys that still keeps rule 1. A node in the wrong place by rule 2 costs time if it only calculates, as it then runs in every step of a loop it doesn't need. If it writes to memory, it gives a wrong result, as the last section shows.

One case is missing. Two loops may both be allowed inside each other, as $i$ and $j$ are here. The next section settles that first.

## Which loop goes inside which

:::{admonition} Question
:class: question

The range $j$ doesn't use $i$, and $i$ doesn't use $j$. What makes one loop the outer one?
:::

For the result it doesn't matter. All 16 numbers of $Y$ are written either way. But the list needs one answer, and both loops must also be closed in the right order.

The closing order is fixed first. The `final rewrite` pass splits the shared `end` into one for each range, the highest number first.

```text
%37 = end %36 %5           # j ends first, so it is the inner loop
%38 = end %37 %2           # then i
```

`add_control_flow()` reads the nesting from these ends, and adds it to the openings. A loop inside another has to be opened after it. Two loops side by side need an order too: the second opens after the first has ended.

```python
# codegen/late/linearizer.py — add_control_flow()
edges: dict[UOp, UOp] = {}
siblings: dict[UOp, list[UOp]] = {}
# nesting maps the end of each loop to the end of the loop around it: k -> j -> i -> the end of the kernel.
for k,vv in nesting.items(): siblings.setdefault(vv, []).append(k)
for k,v in siblings.items():
  # ranges that have dependencies on other siblings need to be scheduled after them
  order = sorted(v, key=lambda x: len([u for u in v if u in deps[x]]))
  # For the loops inside i: the pairs start with (range i, end j).
  zipped = zip(order, order[1:]) if k.op is Ops.SINK else zip([k.src[1]] + order, order)
  for x,y in zipped:
    # TODO: this can happen! it causes infinite loop in shufflenet
    r = y.src[1]
    assert r not in deps[x]
    # the ordering dep goes on the bound wrapped in AFTER, so a RANGE always has exactly one src
    # The 8 of range j becomes 8.after(range i).
    edges[r] = r.replace(src=(r.src[0].after(x),))
return sink.substitute(edges, name="add control flow")
```

| | Before | After |
|---|---|---|
| $i$ | `range 2` | `range 2` |
| $j$ | `range 8` | `range (8 after i)` |
| $k$ | `range 3` | `range (3 after j)` |

The number 8 doesn't really have to wait for $i$. The `after` only makes the graph say that $j$ is opened inside $i$. From now on, everything that uses $j$ also counts as being inside $i$.

## Choose an order

:::{admonition} Question
:class: question

The graph allows many orders. Which ones are correct, and which one is good?
:::

An order must place each node after its sources. Several others are also possible, so there is room to choose. The addresses of the three arrays could be fetched inside the innermost loop, 48 times each. Fetching them once, at the top, gives the same result.

So the choice follows one principle: **a line belongs outside every loop that it doesn't use.** The number of loops a node uses is `len(u.ranges)`, the property from {doc}`ops.py <uop>`.

| Node | Ranges | Number |
|---|---|---|
| the address of $X$ | none | 0 |
| $3i$ | $i$ | 1 |
| reset the total | $i,j$ | 2 |
| read $X[3i+k]$ | $i,j,k$ | 3 |
| write $Y[8i+j]$ | $i,j$ | 2 |

The read of $X$ doesn't mention $j$. It counts 3 because $k$ is opened inside $j$, which `add_control_flow()` has just stated.

`linearize()` works in two phases. First it gives every node a position in an ideal order, by loop number and then by a small priority.

```python
# codegen/late/linearizer.py — linearize()
match u.op:
  # the order and placement of these defines is important
  case Ops.PARAM: priority, extra = -20, u.arg.slot
  case Ops.BUFFER: priority = -17 if u.addrspace == AddrSpace.LOCAL else -18
  case Ops.LOAD: priority = -1    # place loads early
  case Ops.STORE: priority = 1    # place stores late
  case Ops.RANGE: priority = 5    # placing RANGE is good
  case Ops.END | Ops.BACKEDGE: priority = -5     # placing loop exits is bad
  case _: priority = 0            # everything else has priority 0
# The product: (3, 0). The write to Y: (2, 1). The end of k: (2, -5).
priorities[u] = (len(u.ranges), priority, extra)
```

The ideal order ignores the sources, so it isn't correct by itself. The write to $Y$ has number 2 and would come before the products, which have 3. The second phase therefore builds the real list. It starts from the end, and only takes a node when every node that uses it has already been placed.

```python
# codegen/late/linearizer.py — linearize()
# then force them to be toposorted in as close to the ideal order as possible
# Begin with the end of the kernel.
heap = [(-nkey[sink], sink)]
newlst = []
while heap:
  # Of all nodes that are ready, take the one with the latest ideal position.
  newlst.append(u:=heapq.heappop(heap)[1])
  for v in u.src_without_body:
    out_degree[v] -= 1
    # Every user of v is placed, so v is ready.
    if out_degree[v] == 0: heapq.heappush(heap, (-nkey[v],v))
# The list was built backwards.
newlst = newlst[::-1]
```

This is the result for the example, without constants and plain index arithmetic.

| Order | Node | Loops used | In the C |
|---|---|---|---|
| 1 | `buffer` | 0 | `float buf0[1];` |
| 2 | `load` ×3 | 0 | the addresses of $Y$, $X$ and $W$ |
| 3 | `range` $i$ | 1 | `for (... Lidx1 < 2 ...) {` |
| 4 | `range` $j$ | 2 | `for (... Lidx2 < 8 ...) {` |
| 5 | `store` | 2 | `total = 0` |
| 6 | `range` $k$ | 3 | `for (... Lidx0 < 3 ...) {` |
| 7 | `load` ×2 | 3 | read $X$ and $W$ |
| 8 | `store` | 3 | `total = total + product` |
| 9 | `end` $k$ | 2 | `}` |
| 10 | `load` | 2 | read the total |
| 11 | `store` | 2 | `Y = total` |
| 12 | `end` $j$ | 1 | `}` |
| 13 | `end` $i$ | 0 | `}` |

**Moving work out of a loop needs no pass of its own.** In the kernel that divides each row by its sum, the stored $\frac{1}{\text{sum}}$ depends only on the row. It counts 1, so its read lands between the two loops and happens once for each row:

```c
for (int Lidx0 = 0; Lidx0 < 2; Lidx0++) {
  float val3 = (*(((float*)(val2))+Lidx0));       // read once per row
  for (int Lidx1 = 0; Lidx1 < 3; Lidx1++) {
```

## Why the loop number is also needed for a correct result

:::{admonition} Question
:class: question

If sources always come first, isn't every order correct?
:::

No. Look at the reset of the total. The graph says that it comes after $j$ is opened, and before the total is used in the loop over $k$. It doesn't say that the reset must be *outside* that loop.

Replace `len(u.ranges)` by 0, and keep everything else. The list still puts every node after its sources. The C still compiles and runs:

```c
for (int Lidx0 = 0; Lidx0 < 3; Lidx0++) {
  float val2 = (*(((float*)(val0))+((Lidx1*3)+Lidx0)));
  float val3 = (*(((float*)(val1))+((Lidx0<<3)+Lidx2)));
  *(buf0+0) = 0.0f;                               // reset in every step
  *(buf0+0) = ((*(buf0+0))+(val2*val3));
}
```

The total is set to 0 before each addition, so only the last product survives. $Y_{1,5}$ becomes $6\times1=6$ and not 8.

So the loop number does two jobs. It makes the program fast, by moving lines outwards. It also makes it correct, by keeping a line out of loops that it doesn't use.

## Full trace: the choices for $Y=XW$

The list is built from the end, so the trace starts with the last line of the kernel. Each row takes one node. "Also ready" are the nodes that could have been taken too, because every user of theirs is already in the list. Constants and index arithmetic that stays in place are left out, and so are rows without a choice to make between lines of the C.

| Taken | Key | Also ready | Where it ends up |
|---|---|---|---|
| `end` $i$ | (0, −5) | nothing | the last `}` |
| `end` $j$ | (1, −5) | nothing | `}` |
| store to $Y$ | (2, 1) | nothing | the last line inside $j$ |
| load of the total | (2, −1) | $8i$ (1, 0), address of $Y$ (0, 0) | above the store |
| `end` $k$ | (2, −5) | $8i$, address of $Y$ | `}` |
| store to the total | (3, 1) | $8i$, address of $Y$ | the last line inside $k$ |
| load of the total | (3, −1) | reads of $W$ and $X$ (3, −1), $8i$, address of $Y$ | inside $k$ |
| read of $W$ | (3, −1) | read of $X$ (3, −1), **reset** (2, 1), $8i$, address of $Y$ | inside $k$ |
| read of $X$ | (3, −1) | **reset** (2, 1), $8i$, addresses of $W$ and $Y$ | above the read of $W$ |
| `range` $k$ | (3, 5) | **reset** (2, 1), $8i$, $3i$ (1, 0), three addresses | the line that opens the loop |
| **reset** | (2, 1) | $8i$, $3i$, three addresses | above that loop |
| `range` $j$ | (2, 5) | $8i$, $3i$, three addresses | opens $j$ |
| $8i$, then $3i$ | (1, 0) | three addresses | between $i$ and $j$ |
| `range` $i$ | (1, 5) | three addresses | opens $i$ |
| three addresses | (0, −1) | `buffer` (0, −18) | above every loop |
| `buffer`, then `param` | (0, −18), (0, −20) | nothing | the first lines |

**Follow the reset.** It becomes ready as soon as the load of the total inside $k$ is placed, its last user. From then on it waits through three rows. At each of them a node with three loops is also ready, and three is more than the reset's two. When `range` $k$ is taken, the loop is open and nothing with three loops is left. Only then is the reset the latest node, so it lands directly above the loop.

With the loop number replaced by 0, its key would be (0, 1) and the keys of the two reads (0, −1). A store is later than a load, so the reset would be taken before the reads, while the loop is still being filled. That is the broken kernel of the section above.

$8i$ and $3i$ have a place between the loops over $i$ and $j$. In the C they have no line of their own, because {doc}`the renderer <cstyle>` writes a value that is used once inside the line that uses it.

## Edge case: two loops side by side

`X.sum(1) * W[:2].sum(1)` adds up a row of 3 numbers and a row of 8 numbers and multiplies the two sums. Both loops are inside $i$, and neither is inside the other. The graph doesn't say which comes first, and for the result it doesn't matter. But if the list mixed their lines, one loop could open inside the other.

Before `add_control_flow()`, the two inner ranges are `range 3` and `range 8`, and neither mentions the other. It finds that the ends of both belong to the same outer loop, puts them in a row, and links each one to the one before. In this listing the constants are written in place of the nodes that hold them:

```ini
# the outer loop, i = 0, 1
%2 = range 2
# 3, but only after i is open
%11 = after 3 %2
# first inner loop
%12 = range %11
...
# close the first inner loop
%23 = end %22 %12
...
# 8, but only after the first inner loop has been closed
%32 = after 8 %23
# second inner loop
%33 = range %32
...
%44 = end %43 %33
```

`%12` waits for the *opening* of $i$, because it is the first loop inside it. `%33` waits for the *end* of `%12`. That is the line `zip([k.src[1]] + order, order)` in the code: the pairs are (range $i$, first end) and (first end, second end).

From then on, everything in the second loop comes after the first loop in every correct order. The C has one after the other:

```c
for (int Lidx2 = 0; Lidx2 < 2; Lidx2++) {
  *(buf0+0) = 0.0f;
  for (int Lidx0 = 0; Lidx0 < 3; Lidx0++) {
    float val3 = (*(((float*)(val1))+((Lidx2*3)+Lidx0)));
    *(buf0+0) = ((*(buf0+0))+val3);
  }
  *(buf1+0) = 0.0f;
  for (int Lidx1 = 0; Lidx1 < 8; Lidx1++) {
    float val4 = (*(((float*)(val2))+((Lidx2<<3)+Lidx1)));
    *(buf1+0) = ((*(buf1+0))+val4);
  }
  *(((float*)(val0))+Lidx2) = ((*(buf0+0))*(*(buf1+0)));
}
```

| Row | `buf0` after the first loop | `buf1` after the second | Written |
|---|---|---|---|
| 0 | $1+2+3=6$ | $1+0+2-1+0+3+1+2=8$ | 48 |
| 1 | $4+5+6=15$ | $0+1-1+2+1-2+3-2=2$ | 30 |

`buf0` keeps its 6 while the second loop runs, because the second sum has a cell of its own. Each reset is inside one loop, the one over $i$, and the lines it has to stay away from are inside two. So each lands directly above its own inner loop, as in the first trace.

## Complete source code

```{literalinclude} source/linearizer.py
:language: python
```
