# ops.py: rewriting the graph

:::{admonition} Overview
:class: overview

- A rule is a pattern and a function. The pattern describes a small piece of graph, and the function returns its replacement.
- The engine finishes a node's sources before the node itself, and tries again on every replacement until no rule fits.
- Almost every step of the compiler is this one engine with a different list of rules.
:::

Source file: [uop/ops.py](https://github.com/tinygrad/tinygrad/blob/v0.15.0/tinygrad/uop/ops.py), from `UPat` to `graph_rewrite()`.

## Describe a piece of graph

:::{admonition} Question
:class: question

How can a rule recognise `x * 1`, when `x` could be any graph at all?
:::

The rule "anything times 1 is itself" is written like this.

```python
# uop/symbolic.py — one rule in sym_simple
(UPat.var("x") * 1, lambda x: x),
```

The left side is a pattern, a `UPat`. It is built with the same `*` as a real expression, but it holds requirements instead of values. `UPat.var("x")` accepts any node and calls it `x`. The right side receives whatever was called `x` and returns the replacement.

Matching a pattern against a node gives a dictionary of names, or nothing.

| Pattern | Node | Match |
|---|---|---|
| `x * 1` | $i\times1$ | `x` is $i$ |
| `x * 1` | $i\times3$ | none, the constant is 3 |
| `x * c` | $i\times3$ | `x` is $i$, `c` is 3 |
| `x * c` | $3\times i$ | the same, because the order of a multiplication doesn't matter |
| `x + x` | $i+i$ | `x` is $i$ |
| `x + x` | $i+k$ | none, `x` can't be two different nodes |

```python
# uop/ops.py — UPat.match()
# The pattern x * c against the node i * 3.
def match(self:UPat, uop:UOp, store:dict[str, UOp]) -> list[dict[str, UOp]]:
  # The operation must agree: MUL and MUL.
  if (self.op is not None and uop.op not in self.op) or \
     # A name seen before must be the very same node.
     (self.name is not None and store.setdefault(self.name, uop) is not uop) or \
     (self.match_dtype is not None and uop.dtype not in self.match_dtype) or \
     # For x * 1, this is where i * 3 fails: 1 is not 3.
     (self.arg is not None and self.arg != uop.arg) or \
     (len(uop.src) < self.required_len) or \
     (self.strict_length and len(uop.src) != self.required_len): return []
  if self.is_any: return flatten([x.match(uop, store.copy()) for x in self.src[0]])
  if self.src is None: return [store]
  res: list[dict[str, UOp]] = []
  # MUL can be swapped, so self.src holds two orders: (x, c) and (c, x).
  for vp in self.src:
    stores, new_stores = [store.copy()], []
    # Match each source of the node against its part of the pattern.
    for uu, vv in zip(uop.src, vp):
      for s in stores: new_stores.extend(vv.match(uu, s))
      stores, new_stores = new_stores, []
    res.extend(stores)
  # [{x: i, c: 3}]
  return res
```

**How does `x + x` compare two whole graphs?** It doesn't. `setdefault` stores the first node called `x`, and `is not` checks that the second is the same object. This works only because {doc}`equal nodes are the same object <uop>`. However large $x$ is, the check is one comparison.

### Many rules, one node

A `PatternMatcher` is a list of rules. They are tried in order, and the first one that fits and returns a different node wins, so their order matters. The simplification rules in {doc}`symbolic.py <symbolic>` alone number 125, and trying each of them on every node would be slow. Two shortcuts avoid most of the work.

```python
# uop/ops.py — PatternMatcher.rewrite()
def rewrite(self, uop:UOp, ctx=None):
  # 1. Rules are stored by operation. An ADD looks at 24 of the 125.
  if len(pats:=self.pdict.get(uop.op, [])):
    if (ler:=uop.__dict__.get('_src_ops')) is None: uop.__dict__['_src_ops'] = ler = {u.op for u in uop.src}
    for _,match,early_reject in pats:
      # 2. x * 1 needs a constant among its sources. i * k has none, so skip the rule.
      if not early_reject.issubset(ler): continue
      # None means that the rule fits but chose to do nothing.
      if (ret:=match(uop, ctx)) is not None and ret is not uop: return ret
  return None
```

`match` here is not the method above. The first time a rule is used, tinygrad writes a small Python function specially for that pattern and calls it from then on. The result is the same, only faster.

`ctx` is an optional object passed to every rule in one pass. A pass can use it to count, or to look something up.

## Replace it everywhere

:::{admonition} Question
:class: question

Nodes are never changed. So how does replacing one small part produce a new graph, and what if the replacement can be simplified again?
:::

Take $r\times(0+1)$, with two rules: "`x * 1` is `x`" and "add two constants". The answer should be $r$. No rule fits the multiplication as it stands, because its second source is $0+1$ and not 1. The first rule can only work after the second one has.

So the engine works from the bottom up. It finishes the sources of a node, builds the node again if a source changed, and only then tries the rules on it. Whatever a rule returns is treated as a new node, and goes through the same process.

It keeps a dictionary, `replace`, from every finished node to its result, and a stack of work. Each entry on the stack is a node in one of three stages.

| Stage | Meaning |
|---|---|
| 0 | Not started. Put the sources on the stack first. |
| 1 | The sources are finished. Rebuild the node, or try the rules. |
| 2 | The node was replaced. Wait for the replacement to finish, then copy its result. |

These are the steps for $r\times(0+1)$, without the plain entries for $r$, 0 and 1, which don't change.

| Node | Stage | What happens |
|---|---|---|
| $r\times(0+1)$ | 0 | its sources go first |
| $0+1$ | 0 | its sources go first |
| $0+1$ | 1 | a rule fits: replace it with 1 |
| $0+1$ | 2 | 1 is finished, so $0+1\rightarrow1$ |
| $r\times(0+1)$ | 1 | a source changed: build $r\times1$ |
| $r\times1$ | 0 | a new node, so start it |
| $r\times1$ | 1 | a rule fits: replace it with $r$ |
| $r\times1$ | 2 | $r\times1\rightarrow r$ |
| $r\times(0+1)$ | 2 | $r\times1$ gave $r$, so this gives $r$ |

```python
# uop/ops.py — RewriteContext.unified_rewrite(), the parts used by pm
while stack:
  if len(stack) > limit: raise RuntimeError("infinite loop in graph_rewrite (stack too big)")
  n, stage, new_n = stack.pop()
  if n in self.replace: continue  # skip any nodes we have seen
  if stage == 0:
    # ...
    # Come back to this node after its sources.
    stack.append((n, 1, new_n))
    for x in reversed(new_n.src[1:] if new_n.op is Ops.CALL and not self.enter_calls else new_n.src):
      # A shared node is put on the stack once.
      if x in on_stack: continue
      stack.append((x, 0, x))
      on_stack.add(x)
  elif stage == 1:
    skip = int(new_n.op is Ops.CALL and not self.enter_calls)
    tmp = list(new_n.src[:skip])
    for x in new_n.src[skip:]:
      if (rx:=self.replace.get(x, SENTINEL)) is SENTINEL:
        # A source isn't finished. Wait for it.
        waitlist.setdefault(x, []).append((n, 1, new_n))
        break
      # For r * (0 + 1): r stays r, and (0 + 1) has become 1.
      tmp.append(rx)
    else:
      if (new_src:=tuple(tmp)) == new_n.src:
        # No source changed: try the rules.
        if self.pm is None or (new_src_n:=self.pm.rewrite(new_n, self.ctx)) is None:
          # No rule fits. The node is finished.
          self.replace[n] = new_n
          if n in waitlist: stack.extend(waitlist.pop(n))
          continue
      else:
        # A source changed: build r * 1.
        new_src_n = UOp(new_n.op, new_src, new_n.arg)
      # Finish the new node first (stage 0), then link it to this one (stage 2).
      stack.append((n, 2, new_src_n))
      stack.append((new_src_n, 0, new_src_n))
  else:
    # ...
    self.replace[n] = replaced_new_n
```

**A node with two users is rewritten once.** In $(r\times1)+(r\times1)$, both sources are the same node. It goes on the stack once, one rule runs once, and both users look up the same result. The answer is $r+r$, and sharing survives the rewrite.

{doc}`The next chapter <engine>` follows one real rule through all of this code, with the values above the lines.

### Rules that never finish

The engine stops when no rule fits any more. That is a promise made by the rules, not by the engine. A rule that turns $a+b$ into $b+a$ always fits its own result. Running it raises

```text
RuntimeError: infinite loop in graph_rewrite (stack too big)
```

Every rule therefore has to make the graph simpler, or move it towards a fixed form. {doc}`symbolic.py <symbolic>` does swap the sources of an addition, but only when they are in the wrong order.

### Two variations

Some passes need a different behaviour, and `graph_rewrite()` has a setting for each.

- **`bottom_up=True`** tries the rules on a node *before* its sources, and repeats until none fits. Despite the name, this starts at the top. {doc}`Pushing ranges <rangeify>` needs it: an index moves from the result down towards memory, so the outer node has to go first.
- **`walk=True`** visits every node once and doesn't look at replacements again. Take the rule "replace a constant $c>0$ with $c-1$". The normal engine turns 3 into 0. With `walk=True` it becomes 2. Passes that number things use this, because numbering a node twice would be wrong.

```python
# uop/ops.py — graph_rewrite()
rewrite_ctx = RewriteContext(pm if not bottom_up else None, pm if bottom_up else bpm, ctx, enter_calls)
return rewrite_ctx.walk_rewrite(sink) if walk else rewrite_ctx.unified_rewrite(sink)
```

## Why build a compiler this way

:::{admonition} Question
:class: question

Why use one general engine instead of a function for each step?
:::

For our product, tinygrad runs 64 named passes, and 31 of them change something. Nearly all are one line: `graph_rewrite(sink, rules, name=...)`. The walking, rebuilding and sharing are written once, so a step is only its list of rules.

Rules also combine. `symbolic + pm_simplify_valid` is a new list with the rules of both. A pass that creates clumsy arithmetic adds the simplification rules to its own, and cleans up while it works.

The cost is that you can't follow the program by reading function calls. Running this one product makes tens of thousands of calls to tinygrad's own functions, and very few of them say anything about matrix multiplication. Counted with a profiler, it was 49,492 calls with `NOOPT=1` after another kernel had already been compiled, and 95,460 in a fresh process, where the matchers also have to be written. Read the graph before and after a pass instead. Setting `VIZ=1` shows exactly that in a browser.
