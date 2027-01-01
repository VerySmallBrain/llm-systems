# symbolic.py: simplifying index arithmetic

:::{admonition} Overview
:class: overview

- Identities such as $x+0=x$ clean up the arithmetic that other passes leave behind.
- Every node knows its smallest and largest possible value. That is enough to prove that many remainders, divisions and comparisons do nothing.
- Rules that are only true for whole numbers are never applied to floats.
- The chapter ends with two full traces: a position that is split into a row and a column, and the same position when the column can run past the end of its row.
:::

Source files: [uop/symbolic.py](https://github.com/tinygrad/tinygrad/blob/v0.15.0/tinygrad/uop/symbolic.py) and [uop/divandmod.py](https://github.com/tinygrad/tinygrad/blob/v0.15.0/tinygrad/uop/divandmod.py).

## The example

When tinygrad works out where to read $X$, it first builds this expression ({doc}`indexing.py <indexing>` explains why).

$$
\bigl(0+1\times k+3\times0+3\times i\bigr)\bmod6
$$

It is correct, and wasteful. The inner loop would do three multiplications, three additions and a division for each number it reads. The goal is $3i+k$. Here $i$ is 0 or 1, and $k$ is 0, 1 or 2.

## Shorten arithmetic without knowing the values

:::{admonition} Question
:class: question

The compiler doesn't know $i$ or $k$, because they change while the program runs. What can it still simplify?
:::

### 1.1 Use identities that hold for every value

Some results don't depend on the unknown value.

$$
1\times k=k,\qquad 0+k=k,\qquad 3\times0=0
$$

Using these, the inside of the brackets becomes $k+3\times i$.

### 1.2 Calculate what is already known

If every source of a node is a constant, the compiler can do the arithmetic itself. $3\times0$ is 0, and $2+3$ is 5. The same happens inside longer sums: $(x+2)+3$ becomes $x+5$.

### 1.3 Write equal expressions in one fixed order

$k+3i$ and $3i+k$ are equal, but they are different nodes. If one part of the program produces the first and another part the second, nothing is shared and rules such as $x-x=0$ don't fit.

The fix is to choose one order and always use it. tinygrad gives every node a sorting key and puts the smaller one first. Constants come last, so $3\times i$ becomes $i\times3$, and the sum becomes $i\times3+k$.

## Prove that an operation does nothing

:::{admonition} Question
:class: question

$x\bmod6=x$ is not true for every $x$. When may the compiler remove a remainder, a division or a comparison?
:::

### 2.1 Find the smallest and largest value of every node

A range that counts to 2 gives 0 or 1. From that, the limits of everything built on it follow.

| Node | Smallest | Largest | From |
|---|---|---|---|
| $i$ | 0 | 1 | a range of 2 |
| $3\times i$ | 0 | 3 | $3\times0$ and $3\times1$ |
| $k$ | 0 | 2 | a range of 3 |
| $3i+k$ | 0 | 5 | $0+0$ and $3+2$ |

These limits are called **bounds**. They may be wider than the true values, but never narrower. That is the direction that keeps a proof safe.

### 2.2 Remove a remainder or a division

$3i+k$ lies between 0 and 5. Dividing any such number by 6 gives 0 with the number itself left over.

$$
\begin{aligned}
(3i+k)\ //\ 6&=0\\
(3i+k)\bmod6&=3i+k
\end{aligned}
$$

In general, if the smallest and the largest value give the same quotient $q$, every value in between does too. Then $x\ //\ y=q$ and $x\bmod y=x-qy$.

With 5 in place of 6 the proof fails. The smallest value 0 gives quotient 0 and the largest value 5 gives quotient 1, so $(3i+k)\bmod5$ has to stay.

### 2.3 Divide a sum term by term

The positions of $W$ have the form $8k+j$, with $j$ from 0 to 7. Dividing by 8 should give back the row, and the remainder should give the column.

$$
(8k+j)\ //\ 8=k,\qquad(8k+j)\bmod8=j
$$

$8k$ is a multiple of 8, so it adds nothing to the remainder. What is left, $j$, is between 0 and 7, so section 2.2 applies to it. This is how a tensor that is flattened and then split again ends up with the indices it started with.

### 2.4 Decide a comparison

$3i+k<6$ is always true, because the largest value is 5. It becomes the constant `True`, and any check that depends on it disappears. $3i+k<5$ is sometimes true and sometimes false, so it stays.

## Source code and implementation

`symbolic` is a `PatternMatcher` with 125 rules, passed to {doc}`graph_rewrite() <rewrite>`. For the example, these are the rules that fire, in order.

| Rule | Before | After | Section |
|---|---|---|---|
| `x * 1` | $1\times k$ | $k$ | 1.1 |
| `x + 0` | $0+k$ | $k$ | 1.1 |
| constants | $3\times0$ | $0$ | 1.2 |
| `x + 0` | $k+0$ | $k$ | 1.1 |
| order | $3\times i$ | $i\times3$ | 1.3 |
| order | $k+i\times3$ | $i\times3+k$ | 1.3 |
| remainder | $(i\times3+k)\bmod6$ | $i\times3+k-0\times6$ | 2.2 |
| constants, `x + 0` | $i\times3+k-0\times6$ | $i\times3+k$ | 1.1, 1.2 |

### Shorten arithmetic without knowing the values

:::{admonition} Question
:class: question

The compiler doesn't know $i$ or $k$, because they change while the program runs. What can it still simplify?
:::

#### 1.1 Use identities that hold for every value

```python
# uop/symbolic.py — sym_simple
(UPat({Ops.ADD, Ops.XOR, Ops.OR}, src=[UPat.var("x"), UPat.const(0)]), lambda x: x),  # x+0 / x^0 / x|0 -> x
(UPat.var("x") * 1, lambda x: x),    # x*1 -> x
# ...
# x*0 -> 0, not for floats: inf*0 and nan*0 are nan
(UPat.var("x", dtypes.wints+(dtypes.bool,)) * 0, lambda x: x.const_like(0)),
```

The first pattern gives its sources as a list, in square brackets. That tells the matcher to try both orders, so $0+k$ and $k+0$ both fit.

**Why does `x * 0` list the types it accepts?** For whole numbers the result is always 0. A float can also be infinity or "not a number", and multiplying either by 0 gives "not a number". Replacing it with 0 would change the answer of a program that relied on seeing the error.

#### 1.2 Calculate what is already known

```python
# uop/symbolic.py — sym_simple, and the function it calls
(UPat(GroupOp.ALU-{Ops.THREEFRY}, src=bare_const, name="a"), fold_const_alu),

# 3 * 0: exec_alu multiplies the two Python numbers. The node becomes the constant 0.
def fold_const_alu(a:UOp) -> UOp: return a.const_like(exec_alu(a.op, a.dtype, [const_arg(s) for s in a.src]))
```

`exec_alu()` calculates the result as the processor would, including wrapping around when a whole number is too large for its type. The answer must be the same whether the compiler or the kernel does the sum.

#### 1.3 Write equal expressions in one fixed order

```python
# uop/symbolic.py — commutative
# 3 * i: the constant sorts after the range, so swap to i * 3.
# i * 3: already in order. Return None, so the rule doesn't fire again.
(UPat(GroupOp.Commutative, dtype=dtypes.weakint, name='x'), lambda x: x.replace(src=x.src[::-1]) if x.src[1].tuplize < x.src[0].tuplize else None),
```

`dtypes.weakint` is the type of index arithmetic before a real size has been chosen for it. The rule doesn't touch float additions. A comment in the source gives the reason: swapping only some of them would break up patterns that later become vector instructions.

### Prove that an operation does nothing

:::{admonition} Question
:class: question

$x\bmod6=x$ is not true for every $x$. When may the compiler remove a remainder, a division or a comparison?
:::

#### 2.1 Find the smallest and largest value of every node

```python
# uop/ops.py — UOp._min_max, the cases used here
# i is a range of 2: from 0 to 2 - 1 = 1.
if self.op in (Ops.RANGE, Ops.SPECIAL) and self.dtype is not dtypes.void: return 0, (self.src[0]-1).vmax
# i * 3 + k: add the two smallest values, 0 + 0, and the two largest, 3 + 2.
if self.op is Ops.ADD: return wrapped(self.dtype, s0_vmin+s1_vmin, s0_vmax+s1_vmax)
# i * 3: try all four corners, 0*3, 0*3, 1*3 and 1*3, and take the extremes.
if self.op is Ops.MUL: return wrapped(self.dtype, min(vals:=(s0_vmin*s1_vmin, s0_vmin*s1_vmax, s0_vmax*s1_vmin, s0_vmax*s1_vmax)), max(vals))
```

**Why four products for a multiplication?** With negative numbers, the largest result can come from the two smallest values. If both sources lie between $-5$ and 2, the largest product is $-5\times-5=25$. Trying every corner covers all cases.

`wrapped()` handles sums that are too large for the type. The value would wrap around and could be anything, so the limits become those of the whole type.

#### 2.2 Remove a remainder or a division

```python
# uop/divandmod.py — fold_divmod_general()
x, y = d.src
# ...
# (i * 3 + k) % 6: the quotient x // 6 runs from 0 to 0.
# Smallest and largest agree, so return x - 0 * 6.
# (i * 3 + k) % 5: the quotient runs from 0 to 1. Go on to the other rules.
if d.op is Ops.MOD and (xdiv:=x//y).vmin == xdiv.vmax: return x - xdiv.vmin*y
```

The function builds the node `x // y` only to ask for its bounds. If the test fails, nothing uses that node and Python deletes it.

A division needs no code of its own. When its bounds are equal, a general rule replaces the node with that constant:

```python
# uop/symbolic.py — sym_simple
# (i * 3 + k) // 6 lies between 0 and 0, so it becomes 0.
(UPat({Ops.CMPLT, Ops.CMPEQ, Ops.DIV, Ops.MOD, Ops.PARAM, Ops.EXTERN, Ops.SPECIAL}, name="x"),
 lambda x: x.const_like(x.vmin) if x.dtype is not dtypes.void and not x.is_template and x.vmin == x.vmax else None),
```

#### 2.3 Divide a sum term by term

```python
# uop/divandmod.py — fold_divmod_general()
# (k * 8 + j) % 8, so c = 8. The terms are k and j, with factors 8 and 1.
decomp = [(u.divides(f:=u.const_factor()),f) for u in uops_no_const]
terms, factors = zip(*decomp)
# ...
for rems in itertools.product(*rem_choices):
  # Remainders of the factors: 8 % 8 = 0 and 1 % 8 = 1. So look at 0 * k + 1 * j.
  ends = [sorted((r*v.vmin, r*v.vmax)) for r,v in zip(rems,terms)]
  # Its limits: lo = 0 and hi = 7.
  lo, hi = sum(e[0] for e in ends)+const%c, sum(e[1] for e in ends)+const%c
  # 0 // 8 == 7 // 8, so it never crosses a multiple of 8.
  if lo//c == hi//c:
    # MOD: 0 * k + 1 * j - 0 = j.
    if d.op is Ops.MOD: return sum(r*v for r,v in zip(rems,terms))+const%c - lo//c*c
    # DIV: (8 - 0) // 8 * k + (1 - 1) // 8 * j + 0 = k.
    return sum((f-r)//c * v for f,r,v in zip(factors,rems,terms)) + const//c + lo//c
```

The limits are calculated as plain numbers first. Only when the test succeeds is the new expression built.

#### 2.4 Decide a comparison

The rule at the end of 2.2 also covers `CMPLT`, the operation behind `<`. The bounds of a comparison are `False` and `True`.

```python
# uop/ops.py — UOp._min_max
# i * 3 + k < 6: the largest value 5 is below 6, so the smallest answer is already True.
# i * 3 + k < 5: 5 < 5 is False and 0 < 5 is True. Both answers are possible.
if self.op is Ops.CMPLT: return (s0_vmax<s1_vmin and not dtypes.is_float(dt), s0_vmin<s1_vmax)
```

**Why can a float comparison never be proved true?** A float can be "not a number", which compares as false with everything, even when its limits suggest otherwise.

## Full trace: split a position into row and column

Flatten a (2, 8) tensor into 16 numbers and split it again. The position is $p=8i+j$, with $i$ from 0 to 1 and $j$ from 0 to 7. The split asks for the row, $p\ //\ 8$, and for the column, $p\bmod8$. The last column puts in $i=1$ and $j=5$, which is position 13.

| Step | The row | The column | At position 13 |
|---|---|---|---|
| Start | $(8i+j)\ //\ 8$ | $(8i+j)\bmod8$ | $13\ //\ 8$ and $13\bmod8$ |
| Limits of $p$ | 0 to 15 | 0 to 15 | 13 |
| Limits of $p\ //\ 8$ | 0 to 1, so section 2.2 can't remove it | the same | 1 |
| Factors 8 and 1, divided by 8 | remainders 0 and 1 | the same | |
| Limits of $0\times i+1\times j$ | 0 to 7, which is always quotient 0 | the same | 5 |
| Rule of section 2.3 | $1\times i+0\times j+0+0$ | $0\times i+1\times j+0+0$ | $1$ and $5$ |
| `x * 1`, `x * 0`, `x + 0` | $i$ | $j$ | 1 and 5 |

The whole division and the whole remainder are gone. One rule did the proof, and the small rules of sections 1.1 and 1.2 only cleaned up after it. In the recorded run that was five of them for the row and seven for the column.

**Why is the proof done on $j$ and not on $p$?** The position crosses a multiple of 8 when $i$ changes, so the limits of $p$ prove nothing. But $8i$ is always a multiple of 8. Taken modulo 8 it disappears, and what remains can't cross.

### Edge case: a column that can reach 8

Now let $j$ run from 0 to 8, one step more. This happens when a window reads one number past its row. The same steps give a different end.

| Step | The row | The column | At $i=1$, $j=8$ |
|---|---|---|---|
| Start | $(8i+j)\ //\ 8$ | $(8i+j)\bmod8$ | $16\ //\ 8$ and $16\bmod8$ |
| Limits of $0\times i+1\times j$ | 0 to 8, which is quotient 0 or 1 | the same | 8 |
| Section 2.3 | not proved, go on | not proved, go on | |
| Take out the multiples of 8 | $j\ //\ 8+i$ | $j\bmod8$ | $1+1$ and $0$ |
| End | $j\ //\ 8+i$ | $j\bmod8$ | 2 and 0 |

The answer $i$ would have been wrong here: position 16 is in row 2. So a division and a remainder stay in the kernel, but they are smaller than before. The rule that did this is the last one in `fold_divmod_general()`:

```python
# uop/divandmod.py — fold_divmod_general()
# factor_remainder: (d*x+y)//d -> x+y//d
if y.vmin<0 or x.vmin<0: return None
quo, rem = [], []
for u in all_uops:
  # i * 8 is an exact multiple of 8: i goes to quo. j is not: it goes to rem.
  if (q:=u.divide_exact(y)) is not None: quo.append(q)
  # ...
  else: rem.append(u)

if not quo: return None
new_x = sum(rem)+x.const_like(0)
if new_x.vmin<0: return None
# MOD: (j + 0) % 8. DIV: (j + 0) // 8 + (0 + i).
return new_x%y if d.op is Ops.MOD else new_x//y+sum(quo)
```

It needs no limit on how far $j$ goes, because $(8i+j)\ //\ 8=i+j\ //\ 8$ holds wherever $j$ ends. The code only asks that nothing is negative.

The other side of the same coin is a comparison. With $j$ up to 7, $8i+j<16$ becomes `True`, and the check on the end of the tensor is gone. With $j$ up to 8, it stays.
