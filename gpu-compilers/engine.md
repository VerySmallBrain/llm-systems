# ops.py: the engine, line by line

:::{admonition} Overview
:class: overview

- One rule joins the two reshapes of $X$. This page follows it through the code of tinygrad's engine, in the order the lines run.
- It goes from the nodes, to the rule, to the loop that tries the rule, to the new node at the end. The values are written above the lines.
- The two chapters before this one explain the ideas. Here you see how they are written.
:::

Source file: [uop/ops.py](https://github.com/tinygrad/tinygrad/blob/v0.15.0/tinygrad/uop/ops.py). The rule itself is in [uop/movement.py](https://github.com/tinygrad/tinygrad/blob/v0.15.0/tinygrad/uop/movement.py).

## The idea

In step 2 of {doc}`the full trace <trace_projection>`, $X$ goes through two reshapes in a row, and they become one:

$$
\begin{aligned}
\text{before:}&\quad 6\ \to\ 2\times3\ \to\ 2\times1\times3\\
\text{after:}&\quad 6\ \to\ 2\times1\times3
\end{aligned}
$$

The rule for it has two halves, **find** and **replace**. The engine knows nothing about reshapes. This is all it does:

```text
take a node
while a rule fits: replace it
do the same for its sources
sources finished: node finished
```

Everything below is these four lines, written so that no node is handled twice and nothing is forgotten.

## The nodes

:::{admonition} Question
:class: question

What does the rule actually look at?
:::

Three nodes take part. Each has an operation and its sources.

| Name here | `op` | `src` |
|---|---|---|
| memory | `EXTERN` | `(6,)`, the size |
| `x2` | `RESHAPE` | `(memory, [2 3])` |
| `x` | `RESHAPE` | `(x2, [2 1 3])` |

The third field, `arg`, is `None` for both reshapes. For the memory it says which block it is and that it holds floats.

**The new shape is a source, not the argument.** `[2 1 3]` is a node too, a `STACK` of the three constants 2, 1 and 3. So `x.src[0]` is what gets reshaped and `x.src[1]` is the shape it gets. The rule uses exactly these two.

## The rule becomes an object

```python
# uop/movement.py — one rule in mop_cleanup
# merge adjacent RESHAPES
(UPat(Ops.RESHAPE, src=(UPat(Ops.RESHAPE, name="x2"), UPat()), name="x"), lambda x,x2: x.replace(src=(x2.src[0], x.src[1]))),
```

The first half is a pattern. In words: "a reshape, call it `x`, with two sources. The first is a reshape, call it `x2`. The second can be anything."

Python builds the patterns from the inside out, so `UPat.__init__()` runs three times: `[1]` for the inner reshape, `[2]` for `UPat()`, and `[3]` for the outer one.

```python
# uop/ops.py — UPat.__init__(), the parts this rule uses
# [1] (RESHAPE,)
# [2] None, any operation
# [3] (RESHAPE,)
self.op: tuple[Ops, ...]|None = (op,) if isinstance(op, Ops) else (tuple(op) if isinstance(op, set) else op)
# ...
# [1] name = "x2"
# [2] None
# [3] "x"
self.name, self._in_src, self.custom_early_reject = name, src, custom_early_reject
self.src: Any = None
# ...
# try all permutations if it's a list
if isinstance(src, list): self.src = list(itertools.permutations(src)) if not all_same(src) else [tuple(src)]
# only one if it's a tuple
# [3] src is a tuple: one order,
# [([1], [2])]
elif isinstance(src, tuple): self.src = [src]
# repeat if it's a UPat
elif isinstance(src, UPat): self.src = [itertools.repeat(src)]

# Must the number of sources be
# exact?
# [1, 2] False, no sources were
# given
# [3] True
self.strict_length = not (is_any or allow_any_len or isinstance(src, UPat) or src is None)
# [1, 2] 0
# [3] 2
self.required_len: int = 0 if is_any or isinstance(src, UPat) or src is None else len(src)
# The line of tinygrad this rule is
# written on
self.location = location or get_location()

if custom_early_reject is not None: self.early_reject = custom_early_reject
else:
  upat_match = [src] if isinstance(src, UPat) else ([] if src is None else self.src[0])
  # Operations that must be among
  # the sources.
  # [1, 2] empty
  # [3] {RESHAPE}
  self.early_reject = {pp.op[0] for pp in upat_match if pp.op is not None and len(pp.op) == 1}
```

The three ways to give sources are what `*` in a pattern uses. A list means "in any order", which is how `x * 1` also finds $1\times x$. A reshape gives a tuple, because its two sources can't be swapped.

`early_reject` is a quick test for later. Without a `RESHAPE` among the sources, this rule can't fit, and that is much cheaper to see than a full match.

## The rule is filed

A pass gets its rules as one `PatternMatcher`. For `earliest rewrites` it holds 30 rules.

```python
# uop/ops.py — PatternMatcher.__init__()
# 30 pairs of (pattern, function)
self.patterns:list[tuple[UPat, Callable]] = [(p,types.FunctionType(*fxn) if isinstance(fxn, tuple) else fxn) for p,fxn in patterns]
# NOTE: use of DefaultDict here is very dangerous! all keys will live for the lifetime of the PatternMatcher!
self.pdict: dict[Ops, list[list]] = {}
# uop is required, arg is optional
for p,fxn in self.patterns:
  assert p.op is not None
  # [the pattern, no matcher yet,
  # {RESHAPE}]
  entry: list = [p, None, p.early_reject]
  # The matcher is written the
  # first time it is needed.
  entry[1] = upat_deferred_compile(p, fxn, entry) if compiled else upat_interpret(p, fxn)
  # File it under each operation it
  # can start from.
  # p.op = (RESHAPE,), so:
  # pdict[RESHAPE].append(entry)
  for uop in p.op: self.pdict.setdefault(uop, []).append(entry)
```

Afterwards, a reshape only has to look at the rules filed under `RESHAPE`. There are 3 of the 30:

| | Rule | `early_reject` |
|---|---|---|
| 1 | join two reshapes | `{RESHAPE}` |
| 2 | remove a reshape that doesn't change the shape | empty |
| 3 | anything with a 0 in its shape is empty: use a constant | empty |

## The engine starts

```python
# uop/ops.py — graph_rewrite()
# sink = x, pm = the 30 rules,
# bottom_up = True, walk = False
if init_ctx is not None:
  assert ctx is None
  ctx = init_ctx()
# pm = None, bpm = the rules
rewrite_ctx = RewriteContext(pm if not bottom_up else None, pm if bottom_up else bpm, ctx, enter_calls)
return rewrite_ctx.walk_rewrite(sink) if walk else rewrite_ctx.unified_rewrite(sink)
```

`earliest rewrites` uses `bottom_up=True`, so the rules go into `bpm` and are tried on a node *before* its sources. With `False` they would go into `pm` and be tried after them. Everything else is the same loop.

To keep it short, we give the engine only the part for $X$, so `x` is the root. In the real pass, `x` is one node of the graph for the whole product.

## The loop, first half: try the rules

```python
# uop/ops.py — RewriteContext.unified_rewrite()
# Work to do: (node, stage, what it
# has become). Start with x.
stack: collections.deque[tuple[UOp, int, UOp]] = collections.deque([(root, 0, root)])
on_stack = {root}  # all UOps either on the stack or in self.replace, i.e. dont have to be placed again
waitlist: dict[UOp, list[tuple[UOp, int, UOp]]] = {}  # UOps waiting on a dependency to be in self.replace
# 250,000
limit = REWRITE_STACK_LIMIT.value
while stack:
  if len(stack) > limit: raise RuntimeError("infinite loop in graph_rewrite (stack too big)")
  # Round 1: n = x, stage = 0,
  # new_n = x
  n, stage, new_n = stack.pop()
  # self.replace holds the finished
  # nodes. It is empty.
  if n in self.replace: continue  # skip any nodes we have seen
  if stage == 0:
    # if bottom up, we rewrite this node early. in both cases, we add its srcs to the stack
    if self.bpm is not None:
      # apply rewrite rules until a fixed point is reached. may return `uop` itself if PatternMatcher doesn't match
      test_n: UOp|None = n
      seen = set()
      try:
        while test_n is not None:
          # [1] seen = {}
          # [2] seen = {x}
          if test_n in seen: raise RuntimeError("infinite loop in fixed_point_rewrite")
          seen.add(test_n)
          # [1] try x:
          # new_n = x
          # test_n = joined
          # [2] try joined:
          # new_n = joined
          # test_n = None
          new_n, test_n = test_n, self.cached_bpm_rewrite(test_n)
      # ...
    # Come back to x later, as
    # stage 1. It has become
    # joined.
    stack.append((n, 1, new_n))
    # NOTE: CALLs are handled as a special case: their bodies are not included in the graph_rewrite,
    # rewrites that need them pass enter_calls=True
    # The sources of joined, not of
    # x: [2 1 3], then memory
    for x in reversed(new_n.src[1:] if new_n.op is Ops.CALL and not self.enter_calls else new_n.src):
      if x in on_stack: continue
      stack.append((x, 0, x))
      on_stack.add(x)
```

After round 1, the stack holds three jobs. The last one is taken first.

```text
(x, 1, joined)         at the end
([2 1 3], 0, [2 1 3])  the shape
(memory, 0, memory)    next
```

**`x2` is never put on the stack.** The loop goes through the sources of `joined`, and `x2` isn't one of them. That is how a node disappears: nobody deletes it, it just isn't reached any more.

## Trying the rules on one node

`cached_bpm_rewrite()` asks the matcher and remembers the answer. It is called twice in round 1: `[1]` for `x` and `[2]` for `joined`.

```python
# uop/ops.py — RewriteContext.cached_bpm_rewrite()
def cached_bpm_rewrite(self, x:UOp) -> UOp|None:
  # [1, 2] not asked before
  if (ret:=self.bpm_cache.get(x,SENTINEL)) is not SENTINEL: return ret
  # [1] joined
  # [2] None
  ret = self.bpm_cache[x] = unwrap(self.bpm).rewrite(x, self.ctx)
  return ret
```

```python
# uop/ops.py — PatternMatcher.rewrite()
def rewrite(self, uop:UOp, ctx=None):
  # [1, 2] both are RESHAPE: the
  # three rules in the table
  if len(pats:=self.pdict.get(uop.op, [])):
    # The operations of its
    # sources.
    # [1] {RESHAPE, STACK}
    # [2] {EXTERN, STACK}
    if (ler:=uop.__dict__.get('_src_ops')) is None: uop.__dict__['_src_ops'] = ler = {u.op for u in uop.src}
    for _,match,early_reject in pats:
      # Rule 1 needs a RESHAPE
      # among the sources.
      # [1] there is one
      # [2] there is none: next
      # rule
      if not early_reject.issubset(ler): continue
      # [1] rule 1 returns joined,
      # and we are done
      # [2] rule 2: memory has
      # shape (6,), not (2, 1, 3):
      # None
      # [2] rule 3: there is no 0
      # in (2, 1, 3): None
      if (ret:=match(uop, ctx)) is not None and ret is not uop: return ret
  # [2] no rule fits
  return None
```

## Matching

:::{admonition} Question
:class: question

How does a pattern find out that a node fits, and which node is `x2`?
:::

`match()` compares the pattern with the node, then calls itself for each source. That makes three calls: `[1]` the outer pattern on `x`, `[2]` the inner one on `x2`, and `[3]` `UPat()` on `[2 1 3]`.

```python
# uop/ops.py — UPat.match()
def match(self:UPat, uop:UOp, store:dict[str, UOp]) -> list[dict[str, UOp]]:
  # [1] RESHAPE = RESHAPE
  # [2] the same
  # [3] anything goes
  if (self.op is not None and uop.op not in self.op) or \
     # Write down the name.
     # [1] {x: x}
     # [2] {x: x, x2: x2}
     # [3] it has no name
     (self.name is not None and store.setdefault(self.name, uop) is not uop) or \
     (self.match_dtype is not None and uop.dtype not in self.match_dtype) or \
     (self.arg is not None and self.arg != uop.arg) or \
     # [1] it has 2 sources and
     # needs 2
     (len(uop.src) < self.required_len) or \
     (self.strict_length and len(uop.src) != self.required_len): return []
  if self.is_any: return flatten([x.match(uop, store.copy()) for x in self.src[0]])
  # [2, 3] nothing is asked of
  # their sources: it fits
  if self.src is None: return [store]
  res: list[dict[str, UOp]] = []
  # [1] one order: (the pattern for
  # x2, UPat())
  for vp in self.src:
    stores, new_stores = [store.copy()], []
    # [1] (x2, its pattern), then
    # ([2 1 3], UPat())
    for uu, vv in zip(uop.src, vp):
      for s in stores: new_stores.extend(vv.match(uu, s))
      stores, new_stores = new_stores, []
    res.extend(stores)
  # [1] [{x: x, x2: x2}]
  return res
```

The result is a dictionary of names. An empty list would mean "doesn't fit". That is what `match()` gives for `joined`, whose first source is memory and not a reshape.

**This function is the slow version.** A pattern like this one is simple enough to be a single `if`. So the first time a rule is tried, `upat_compile()` writes a Python function for it, and that function is used from then on. This is the one it writes for our rule, with `a0` standing for `Ops.RESHAPE`:

```python
def compiled_match(uop, ctx):
  if uop.op is a0 and len(uop.src) == 2 and uop.src[0].op is a0 and True and (_ret:=_fxn(x=uop, x2=uop.src[0])) is not None: return _ret
  return None
```

It asks the same questions in one line: is it a reshape, does it have two sources, is the first one a reshape? Then it calls the second half of the rule, `_fxn`, with the two names filled in.

## Building the new node

The second half of the rule is the function

```python
lambda x,x2: x.replace(src=(x2.src[0], x.src[1]))
```

`x2.src[0]` is memory and `x.src[1]` is `[2 1 3]`. So the new node takes its input from below `x2` and its shape from `x`.

```python
# uop/ops.py — UOp.replace()
def replace(self, **kwargs) -> UOp:
  # kwargs = {src: (memory,
  # [2 1 3])}
  # new_args = (RESHAPE, (memory,
  # [2 1 3]), None)
  new_args = (kwargs.pop("op", self.op), kwargs.pop("src", self.src), kwargs.pop("arg", self.arg))
  assert len(kwargs) == 0, f"unused kwargs in replace {list(kwargs)}"
  return UOp(*new_args)
```

The name `replace` is misleading, because nothing is replaced here. It makes a *new* node with one field changed, and `x` stays as it was.

`UOp(...)` first looks for an equal node, as {doc}`the chapter on nodes <uop>` explains.

```python
# uop/ops.py — UOpMetaClass.__call__()
def __call__(cls, op:Ops, src:tuple[UOp,...]=tuple(), arg:Any=None):
  # NOTE: the key must separate nodes of different dtype: a CONST's dtype is the type of its arg, and True == 1 as dict keys
  # key = (RESHAPE, (memory,
  # [2 1 3]), None, NoneType)
  # No such node yet.
  if (wret:=UOpMetaClass.ucache.get(key:=(op, src, arg, type(arg)), None)) is not None and (ret:=wret()) is not None: return ret
  # Create it and remember it. This
  # is joined.
  UOpMetaClass.ucache[key] = weakref.ref(created:=super().__call__(op, src, arg))
  # ...
  return created
```

## The loop, second half: finish the nodes

When a node comes back as stage 1, its sources have had their turn.

```python
# uop/ops.py — RewriteContext.unified_rewrite(), continued
  elif stage == 1:
    # 0. Only a CALL skips its
    # first source.
    skip = int(new_n.op is Ops.CALL and not self.enter_calls)
    tmp = list(new_n.src[:skip])
    # Round 14: n = x, new_n =
    # joined, sources memory and
    # [2 1 3]
    for x in new_n.src[skip:]:
      # Both are finished, and
      # neither has changed.
      if (rx:=self.replace.get(x, SENTINEL)) is SENTINEL:
        # source not ready: register in waitlist instead of spinning
        waitlist.setdefault(x, []).append((n, 1, new_n))
        break
      # tmp = [memory], then
      # [memory, [2 1 3]]
      tmp.append(rx)
    else:
      # in stage 1, once all srcs are rewritten, rebuild (if changed) or run top-down rewrite
      # (memory, [2 1 3]) is what
      # joined has already
      if (new_src:=tuple(tmp)) == new_n.src:
        # if top down, do the rewrite. if no rewrite or bottom up, we are done rewriting this node so we add it to the dict
        # self.pm is None: there
        # are no rules for this
        # half
        if self.pm is None or (new_src_n:=self.pm.rewrite(new_n, self.ctx)) is None:
          # x is finished:
          # replace[x] = joined
          self.replace[n] = new_n
          if n in waitlist: stack.extend(waitlist.pop(n))
          continue
      else:
        # if srcs changed from rewrites, construct a new UOp with the new srcs
        new_src_n = UOp(new_n.op, new_src, new_n.arg)
      # trigger a rewrite of new_src_n, then after that rewrite is done, link it back to n
      stack.append((n, 2, new_src_n))
      stack.append((new_src_n, 0, new_src_n))
```

The stack is empty after round 14, so the loop ends:

```python
# uop/ops.py — the last line of unified_rewrite()
# replace[x] = joined
return self.replace[root]
```

Stage 2 isn't needed here. It is for a node whose *source* has changed, as in the first edge case below.

## Full trace: all 14 rounds

Each round takes one job off the stack.

| Round | Node | Stage | What happens | Finished |
|---|---|---|---|---|
| 1 | `x` | 0 | two rules tried in turn: `x` becomes `joined`, and `joined` stays. Its sources go on the stack |  |
| 2 | memory | 0 | no rule fits. Its source goes on the stack |  |
| 3 | 6 | 0 | no rule fits. No sources |  |
| 4 | 6 | 1 | nothing changed: finished | 6 |
| 5 | memory | 1 | its source is finished: finished | memory |
| 6 | `[2 1 3]` | 0 | no rule fits. Its three sources go on the stack |  |
| 7 | 2 | 0 | no rule fits. No sources |  |
| 8 | 2 | 1 | finished | 2 |
| 9 | 1 | 0 | no rule fits. No sources |  |
| 10 | 1 | 1 | finished | 1 |
| 11 | 3 | 0 | no rule fits. No sources |  |
| 12 | 3 | 1 | finished | 3 |
| 13 | `[2 1 3]` | 1 | all three sources are finished: finished | `[2 1 3]` |
| 14 | `x` | 1 | both sources of `joined` are finished, so `x` → `joined` | `x` |

Only round 1 changes anything. The other 13 check that nothing else has to be done, and that is typical: most of the engine's work is making sure.

## Edge case 1: the node above `x`

In the real graph, a multiplication reads `x` and the transposed $W$. No rule fits the multiplication, but it still has to change, because `x` has become `joined`.

A node can't be edited. So stage 1 builds a new multiplication that reads `joined`, and puts two jobs on the stack:

```python
# uop/ops.py — RewriteContext.unified_rewrite(), the end of stage 1
else:
  # if srcs changed from rewrites, construct a new UOp with the new srcs
  # n = mul, new_src = (joined,
  # new w)
  new_src_n = UOp(new_n.op, new_src, new_n.arg)
# trigger a rewrite of new_src_n, then after that rewrite is done, link it back to n
stack.append((n, 2, new_src_n))
stack.append((new_src_n, 0, new_src_n))
```

The new node starts again at stage 0, because a rule may fit it that didn't fit the old one. Stage 2 waits below it, and then links the two:

```python
# uop/ops.py — RewriteContext.unified_rewrite(), stage 2
else:
  # in stage 2, we link the result of new_n to the result of n
  # n = mul, new_n = new mul. Is
  # new mul finished? Yes.
  if (replaced_new_n:=self.replace.get(new_n, SENTINEL)) is SENTINEL:
    # not ready: register in waitlist instead of spinning
    waitlist.setdefault(new_n, []).append((n, 2, new_n))
  else:
    # otherwise we are done
    # replace[mul] = new mul
    self.replace[n] = replaced_new_n
    if n in waitlist: stack.extend(waitlist.pop(n))
```

This run takes 43 rounds. These are the ones for the multiplication and its two sources:

| Round | Node | Stage | What happens |
|---|---|---|---|
| 1 | `mul` | 0 | its sources go on the stack: `x`, and the transposed $W$, called `w` here |
| 2 | `x` | 0 | the rule joins it: `joined` |
| 15 | `x` | 1 | `x` → `joined` |
| 16 | `w` | 0 | no rule fits. Rounds 17 to 30 go through its sources, where the two reshapes of $W$ are joined too |
| 31 | `w` | 1 | its source changed, so `w` is built again as `new w` |
| 32 | `new w` | 0 | no rule fits `new w` |
| 35 | `new w` | 1 | its sources are finished: finished |
| 36 | `w` | 2 | `w` → `new w` |
| 37 | `mul` | 1 | both sources changed, so it is built again as `new mul` |
| 38 | `new mul` | 0 | no rule fits `new mul` |
| 42 | `new mul` | 1 | its sources are finished: finished |
| 43 | `mul` | 2 | `mul` → `new mul` |

**So a change moves upwards one node at a time.** `x` became `joined`, so the multiplication is rebuilt, so whatever reads the multiplication is rebuilt, up to the root. {doc}`The chapter on nodes <uop>` says that changing one node means rebuilding everything above it, and these are the lines that do it.

## Edge case 2: a source that isn't ready

In $i\times8+i$, the range $i$ is used twice. We run it with a rule that never fits, to see only the order of work.

| Round | Node | Stage | What happens |
|---|---|---|---|
| 1 | `i * 8 + i` | 0 | its sources go on the stack: `i` first, then `i * 8` on top of it |
| 2 | `i * 8` | 0 | its sources: `i` is **already on the stack**, so only 8 is added |
| 3 | 8 | 0 | no sources |
| 4 | 8 | 1 | finished |
| 5 | `i * 8` | 1 | its source `i` isn't finished, so it **waits for `i`** |
| 6 | `i` | 0 | its source goes on the stack |
| 7 | 2 | 0 | no sources |
| 8 | 2 | 1 | finished |
| 9 | `i` | 1 | finished, and `i * 8` **is put back on the stack** |
| 10 | `i * 8` | 1 | both sources are finished: finished |
| 11 | `i * 8 + i` | 1 | finished |

In round 2, $i$ is already waiting further down the stack, so it isn't added again. But `i * 8` then comes back in round 5, before $i$ has had its turn. It is parked in `waitlist` and doesn't ask again. When $i$ is finished in round 9, everything that waited for it goes back on the stack.

Without the waiting list, `i * 8` would have to keep asking. Without the `on_stack` check, a node used a thousand times would be put on the stack a thousand times.

## Edge case 3: a rule that never finishes

A rule that turns $a+b$ into $b+a$ always fits its own result. The two halves of the loop notice it in different ways.

| Setting | What stops it | Message |
|---|---|---|
| `bottom_up=True` | the same node turns up twice in `seen` | `infinite loop in fixed_point_rewrite` |
| `bottom_up=False` | the stack reaches its limit | `infinite loop in graph_rewrite (stack too big)` |

## What is left out

Three parts of the engine don't take part in this example.

- **`walk_rewrite()`** is a shorter loop that visits each node once and doesn't look at replacements again. {doc}`The rewriting chapter <rewrite>` shows what the difference is.
- **`BottomUpGate`** lets a rule say "stop here, don't go into the sources".
- **`upat_compile()`** writes the matcher functions. Only its result is shown above. It is in [uop/upat.py](https://github.com/tinygrad/tinygrad/blob/v0.15.0/tinygrad/uop/upat.py).

Rules 2 and 3 in the table also ask for a node's shape, which is none of its three fields. It is worked out from the sources the first time someone asks, and then kept with the node. {doc}`The chapter on nodes <uop>` has the idea.

## Complete source code

This is the matching and rewriting part of `uop/ops.py`, unchanged. The parts that only record statistics are left out.

```{literalinclude} source/engine.py
:language: python
```
