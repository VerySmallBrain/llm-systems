# How this book was made

:::{admonition} Overview
:class: overview

- The input was a codebase and a finished course to learn the style from. The output is this book, written in one pass.
- The questions were chosen before any text was written. The graphs, kernels and results were recorded from real runs.
- Programs checked the quotes, the sums and the printed output. Nobody has yet checked whether the explanations are clear.
:::

This page describes a method for turning a codebase into a textbook in one go. Claude, an AI model, carried it out on tinygrad v0.15.0. The method was worked out from the {doc}`nano-vLLM <../nano-vllm/index>` course on this site.

:::::::{container} sketch-chart
:::::{container} row
::::{container} box
**1. Fix the version**

tinygrad v0.15.0, `c93099d08`
::::
::::{container} box
**2. Read and run**

One example, 40 files, 719 functions
::::
:::::
:::::{container} row
::::{container} box
**3. Choose one example**

$(2,3)\times(3,8)$
::::
::::{container} box
**4. Plan the chapters**

Questions first, one owner for each topic
::::
:::::
:::::{container} row
::::{container} box
**5. Record the values**

The graph after each of 31 passes
::::
::::{container} box
**6. Break the code**

What happens without this line?
::::
:::::
:::::{container} row
::::{container} box
**7. Write**

Each section answers one question
::::
:::::
:::::{container} row
::::{container} box plain
**8. Check**

Quotes, sums, output, links
::::
:::::
:::::::

## What replaces the reader

:::{admonition} Question
:class: question

A chapter usually becomes good because a reader keeps asking questions about it. Where do the questions come from when there is only one pass?
:::

The first drafts of the nano-vLLM chapters came from reading one file at a time. Several of them then grew through many rounds of questions, and the answers became some of their longest and most useful sections.

A one-shot has no such rounds. The questions have to be found in the code, before writing, by looking for places where a careful reader would stop.

| A reader stops when | How to find it | Example |
|---|---|---|
| something appears without a visible cause | look for values that no line sets directly | {doc}`Where do the loops come from? <rangeify>` |
| a line looks unnecessary | delete it and run the program | {doc}`Why rename the ranges, only to change them back? <indexing>` |
| two versions look the same | swap them and run the program | {doc}`Why argsort(arg) and not arg? <indexing>` |
| a rule has an exception | look for conditions on a type or a size | {doc}`Why is x * 0 not 0 for floats? <symbolic>` |
| a choice looks expensive | count the operations both ways | {doc}`Why store 1/sum? <rangeify>` |

A question with an obvious answer is removed. "What does `linearize()` do?" only repeats the name of the function. "If sources always come first, isn't every order correct?" makes a claim that sounds right and is wrong, so the answer has something to explain.

## The steps

### 1. Fix the version

Every quoted line depends on one commit. tinygrad changes daily, so an explanation of "the current version" would be wrong within weeks. v0.15.0 was chosen because it was the newest release, and because it has the same main steps as the {doc}`10-411 course <course_10411>`.

### 2. Read and run

tinygrad has 34,461 lines. Explaining all of them would hide the part that matters. So the book explains **one path**: what happens between `x @ w` and the finished kernel.

A profiler lists the functions that run on this path. The example calls 719 functions in 40 files, about 74,000 times. Most of them are helpers. The files that make decisions became the chapters.

### 3. Choose one example

Every chapter uses the same numbers, so that a reader who knows $Y_{1,5}=8$ from the first chapter recognises it in the last. A good example has these properties:

- **It is small enough for paper.** Three products give one output.
- **Its sizes are all different.** With 2, 3 and 8, a mixed-up axis gives a visibly wrong position. A first attempt multiplied $2\times3$ by $3\times2$. There the rows of $X$ and the columns of $W$ had the same size, and it was hard to see which 2 was meant.
- **It connects to something known.** The weight is the packed projection of {doc}`linear.py <../nano-vllm/linear>`.
- **It has negative numbers.** The running total 0, 12, 2, 8 goes up and down, so a missing step is easy to notice.

### 4. Plan the chapters

Each chapter gets its questions first, found as described above. Then each topic gets one owner. The same idea is often needed in several files. If each chapter explains it again, the book gets long and the versions start to differ. So each idea is explained in one chapter, and the others link to it.

| Idea | Explained in | Used in |
|---|---|---|
| Equal nodes are one object | {doc}`uop` | rewrite, rangeify |
| The ranges of a node | {doc}`uop` | lowering, linearizer |
| Smallest and largest value | {doc}`symbolic` | indexing |
| Position from row and column | {doc}`indexing` | rangeify, gpudims |
| `after` | {doc}`rangeify` | lowering, linearizer, Trace 2 |
| Splitting a range | {doc}`postrange` | gpudims |

### 5. Record the values

The compiler was run with a small addition that records the graph after every pass, and the arguments and results of selected functions. The graphs, kernels, results and times in this book are copied from those runs. Only small steps between them, such as $1\times8+5=13$, were worked out by hand. A number that looks right but was never produced by the code is the worst mistake such a book can contain, because the reader has no reason to doubt it.

### 6. Break the code

Sentences with "because" are the easiest to get wrong. These were tested by changing the code or the input.

| Change | Result |
|---|---|
| Use `arg` in place of `argsort(arg)` | Runs without an error, and returns a wrong matrix |
| Don't rename ranges before a reshape | The cache is never used: 9 calculations, not 3 |
| Don't reset the total inside the loops | Outputs become running totals over the whole row |
| Ignore loop depth when ordering | The reset moves into the inner loop, and only the last product is kept |
| Add a rule that swaps $a+b$ without a condition | `infinite loop in graph_rewrite` |
| Move $W_{2,5}$ by 0.001 | $Y_{1,5}$ moves by 0.006, as the gradient says |
| Run nano-vLLM's own Qwen3 on the same weights | The same logits, once {doc}`an in-place update <qwen3>` is avoided |

A test shows more than whether a sentence is true. It also shows *how* the code fails. A wrong axis order gives no error message, only a wrong matrix, and that is worth telling a reader.

One trap came up here. The first test seemed to show that removing `argsort` made no difference. tinygrad had found the old kernel in a cache and never ran the changed code. Since then, every test ran in a new process with the caches switched off.

### 7. Write

Each chapter follows the same order: the question, the smallest case by hand, the general rule, then the code. Values go into the comments of the code, and reasons go into the text. Chapters with a lot of maths have two halves with the same section numbers, so that each step can be found in the code.

The traces were written last. They show values and link to the chapters for the reasons.

### 8. Check

:::{admonition} Question
:class: question

How much of the book can a program check?
:::

| Check | Result |
|---|---|
| Is each quoted line of tinygrad in the source at that commit? | 310 of 310 |
| Does each printed line of a graph or of C appear in a recording? | 464 of 464 |
| Is each written-out sum correct? | no errors found |
| Does each link lead to a page, and does the site build without warnings? | yes |

These checks find copying mistakes, and an AI model does make those. They can't tell whether an explanation is true, or whether it helps.

## What to be careful about

- **No reader has tested this book yet.** The questions are guesses about where a reader will stop. The real ones will be different, and the chapters should change when they arrive.
- **The GPU code was not run.** The CUDA kernel in {doc}`gpudims` was generated on a computer without a GPU, and checked by reading it.
- **The Qwen3 chapter uses random weights.** It compares two programs and doesn't produce text. `qwen3.uir`, the version by George Hotz, was compared by reading it. tinygrad v0.15.0 doesn't run it as published, and {doc}`the Qwen3 chapter <qwen3>` says why.
- **Reasons are partly inferred.** Where a comment in tinygrad gives a reason, the text says so. Otherwise it describes what a line achieves. The authors may have had other reasons too.
- **The path is narrow.** The twelve files in the {doc}`course overview <index>` have 4,916 lines, and the chapters quote about 310 of them. Four short files are printed completely. The parts for other devices, data types and special cases are not explained.
- **Times come from one processor.** Only the ratio in {doc}`postrange` is meant to be remembered.

## Use it on another codebase

| Step | Finished when |
|---|---|
| Fix the version | there is one commit, and the example runs on it |
| Read and run | you have a list of files that decide something, and a list of what is left out |
| Choose the example | it fits on paper, and all its sizes differ |
| Choose the questions | each one would make a careful reader stop, and each topic has one owner |
| Record | every number in the plan came from a run |
| Break | the "because" sentences that matter most were tested by changing the code |
| Write | each question gets a direct answer in its own section |
| Check | quotes, sums, output and links pass |
| Ask a reader | their questions have been answered *in the chapters* |

The last step is not part of one shot. It is what turns a draft into a book.
