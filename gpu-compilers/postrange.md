# postrange.py: the same sums, faster

:::{admonition} Overview
:class: overview

- One loop can be split into an outer loop and a small inner loop without changing any result.
- The small loop is then written out, so that one instruction works on four numbers at once.
- tinygrad picks the splits with rules of thumb, or by compiling several versions and timing them.
:::

Source files: [codegen/opt/postrange.py](https://github.com/tinygrad/tinygrad/blob/v0.15.0/tinygrad/codegen/opt/postrange.py) and [codegen/opt/heuristic.py](https://github.com/tinygrad/tinygrad/blob/v0.15.0/tinygrad/codegen/opt/heuristic.py).

The kernels so far were compiled with `NOOPT=1`, which switches this step off. It runs early, before {doc}`the sum is lowered <lowering>`, while the kernel is still a small graph.

## Where the time goes

:::{admonition} Question
:class: question

The kernel already does the smallest number of multiplications. How can the same arithmetic run many times faster?
:::

Multiply two $256\times256$ matrices. That is $256^3=16{,}777{,}216$ multiplications in either version.

| Version | Best time |
|---|---|
| Three plain loops | 21.4 ms |
| tinygrad's default choice | 1.4 ms |

This was measured on the processor used to write this book, and yours will differ. The ratio of about 15 has two main sources.

**One instruction can work on several numbers.** A processor has wide registers that hold 4 numbers or more. It can read 4 neighbouring numbers, multiply them all and add them all, in about the time of one. The plain loop uses one number at a time.

**Numbers that were read can be used again.** Calculating four output columns together needs $X_{i,k}$ once, not four times.

Both need the same change: do several steps of a loop *together*, not one after another.

## Split one range into two

:::{admonition} Question
:class: question

How can a loop be changed without any risk of changing the result?
:::

The loop over $j$ has 8 steps. Replace it by a loop over $m$ with 2 steps, and a loop over $l$ with 4 steps inside it.

$$
j=4m+l
$$

| $m$ | $l$ | $j$ |
|---|---|---|
| 0 | 0, 1, 2, 3 | 0, 1, 2, 3 |
| 1 | 0, 1, 2, 3 | 4, 5, 6, 7 |

Every column appears exactly once. Output column 5 is $m=1$, $l=1$. The split works because 4 divides 8. With 3 there would be a rest, and tinygrad refuses.

In the graph this is a replacement of one node. Everything that used $j$ now uses $4m+l$, and no other rule has to know about it.

```python
# codegen/opt/postrange.py — Scheduler.shift_to()
# rng is j, amount is 4, new_type is UPCAST.
def shift_to(self, rng:UOp, amount:int, new_type:AxisType, top:bool=False, input_new_rng:UOp|None=None):
  check(rng.axis_type in split_targets[new_type], f"{new_type} is from {split_targets[new_type]}, not {rng.axis_type}")
  # 8 / 4 = 2. If it doesn't divide, stop.
  if (old_sz:=rng.src[0].divides(amount)) is None:
    raise KernelOptError(f"{amount} can't divide {rng.src[0]} in {self.colored_shape()}")
  # l, a range of 4.
  new_rng = UOp.range(amount, next(self.opt_range), new_type, dtype=rng.dtype) if input_new_rng is None else input_new_rng
  # m, a range of 2.
  replaced_rng = rng.replace(src=(old_sz,))
  # m * 4 + l
  sub_axis = (new_rng * old_sz + replaced_rng) if top else (replaced_rng * amount + new_rng)
  # Put it wherever j was.
  self.ast = self.ast.substitute({rng:sub_axis}, extra_pm=pm_flatten_range, name=f"shift {rng.axis_id} {amount} {new_type.name.lower()}")
  return replaced_rng, new_rng
```

| | Before | After |
|---|---|---|
| Position in $Y$ | $8i+j$ | $8i+4m+l$ |
| Position in $W$ | $8k+j$ | $8k+4m+l$ |
| Position in $X$ | $3i+k$ | $3i+k$ |

## Do the small loop all at once

:::{admonition} Question
:class: question

Two loops of 2 and 4 are not faster than one loop of 8. What makes the split useful?
:::

The type of the new range. $m$ stays an ordinary loop. $l$ has the type `UPCAST`, which means: never make this a loop, write out all four steps next to each other.

The `expander` pass replaces $l$ by the four values $(0,1,2,3)$. Everything that depends on $l$ now has four versions, and everything that doesn't still has one.

| Depends on $l$ | Doesn't |
|---|---|
| the read from $W$ | the read from $X$ |
| the product | the loops over $i$, $m$, $k$ |
| the running total | |

The four reads from $W$ are at $8k+4m$ plus 0, 1, 2 and 3. These are neighbours in memory, so `memory_coalescing` joins them into one read of four numbers. This is the kernel for the split of $j$ by 4:

```c
for (int Lidx2 = 0; Lidx2 < 2; Lidx2++) {         // m
  int alu0 = (Lidx2<<2);
  *(buf0+0) = 0.0f;                               // four totals
  *(buf0+1) = 0.0f;
  *(buf0+2) = 0.0f;
  *(buf0+3) = 0.0f;
  for (int Lidx0 = 0; Lidx0 < 3; Lidx0++) {       // k
    float val3 = (*(((float*)(val1))+((Lidx1*3)+Lidx0)));
    float4 val4 = (*((float4*)((((float*)(val2))+((Lidx0<<3)+alu0)))));
    *(buf0+0) = ((*(buf0+0))+(val3*val4[0]));
    *(buf0+1) = ((*(buf0+1))+(val3*val4[1]));
    *(buf0+2) = ((*(buf0+2))+(val3*val4[2]));
    *(buf0+3) = ((*(buf0+3))+(val3*val4[3]));
  }
```

`val3` is read once and used four times. `val4` holds four numbers from one read. The C compiler can turn the four additions into one instruction, because they are the same operation on four neighbours.

For $Y_{1,5}$, look at `buf0+1` with `Lidx1` = 1 and `Lidx2` = 1. Its total goes 0, 12, 2, 8, exactly as before.

**A sum can be written out as well.** Give $k$ the type `UPCAST`, and all three products are added in one line. No running total is left:

```c
*(((float*)(val0))+((Lidx1<<3)+Lidx2)) = ((val5*val8)+(val3*val7)+(val4*val6));
```

## Which splits to use

:::{admonition} Question
:class: question

Every range can be split in several ways, and in any combination. How does tinygrad choose?
:::

The best choice depends on the sizes, the number of registers and the caches. No formula covers all of that. tinygrad offers two ways.

**Rules of thumb.** `hand_coded_optimizations()` runs by default. For a simple product on a CPU, three of its rules matter:

1. While there are at least 1,024 outputs and fewer than 32 copies, split an output range by 3 or 4. It must be a range that one of the arrays doesn't use, as $X$ doesn't use $j$. Among those, prefer the one with the smallest steps through memory.
2. Write out the summed range completely if it has at most 32 steps. Otherwise split it by 4.
3. If nothing was written out so far, split the last output range by 4.

| | $2\times3$ times $3\times8$ | $256\times256$ times $256\times256$ |
|---|---|---|
| Outputs | 16, so rule 1 does nothing | 65,536: $j$ by 4, then $i$ by 4 |
| Summed range | 3 steps: written out | 256 steps: split by 4 |
| Running totals | none | 16 |

In the large kernel, one pass through the innermost loop reads 4 blocks of 4 numbers from each matrix and does $4\times4\times4=64$ multiplications.

**Search.** With `BEAM=2`, tinygrad compiles several versions of the kernel, runs each one and continues from the 2 fastest. This takes much longer to compile, and it finds choices that nobody has written a rule for.

```python
# codegen/opt/postrange.py — apply_opts()
k = Scheduler(ast, ren)
# On a GPU, the output ranges become threads.
k.convert_weak_to_global()
# 1. Splits given by hand.
if (ki:=k.ast.arg).opts_to_apply is not None:
  for opt in ki.opts_to_apply: k.apply_opt(opt)
# 2. Search.
elif beam >= 1:
  from tinygrad.codegen.opt.search import beam_search
  # beam search may open devices
  with Context(ALLOW_DEVICE_USAGE=1):
    k = beam_search(k, beam, bool(getenv("BEAM_ESTIMATE", 1)))
# 3. Rules of thumb, unless NOOPT=1.
elif not NOOPT and ki.applied_opts == ():
  from tinygrad.codegen.opt.heuristic import hand_coded_optimizations
  # NOTE: hand_coded_optimizations doesn't support multiblock opts yet
  if not any(u.op is Ops.STAGE for u in ast.backward_slice):
    k = hand_coded_optimizations(k)
```

A bad choice can make a kernel slow, but not wrong. The options in this chapter are all made of one safe step, the split of a range.

## What this chapter leaves out

`PADTO` makes a range longer so that it can be split, and skips the extra steps. `SWAP` exchanges two loops. `TC` uses tensor cores, special units on newer GPUs that multiply small matrices in one instruction. They need a GPU to try out, and this book was written without one.
