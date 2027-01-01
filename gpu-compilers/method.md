# How this book was made

:::{admonition} Overview
:class: overview

- The input was a codebase and a finished course to learn the style from. The output is this book. The first version was written in one pass.
- The questions were chosen before any text was written. The graphs, kernels and results were recorded from real runs.
- Programs checked the quotes, the sums and the printed output. A second check then ran the code behind the explanations and found errors that the first had missed.
- Nobody has yet checked whether the explanations are clear.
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

One example, about 40 files and 650 functions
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
::::{container} box
**9. Check again**

Try to break each claim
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

A profiler lists the functions that run on this path. The example uses about 650 named functions in some 40 files. The number of calls depends on what is already in tinygrad's caches: 49,492 after another kernel has been compiled, and 95,460 in a fresh process, both with `NOOPT=1`. Most of the functions are helpers. The files that make decisions became the chapters.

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
| `after` | {doc}`rangeify` | lowering, linearizer |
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
| Switch off the rule against hazards | `y[1:3] = y[:2]` needs one kernel and not two, and {doc}`returns the wrong numbers <rangeify>` |
| Remove the barrier from a GPU kernel that splits its sum | The result is {doc}`wrong by a factor of up to 3 <qwen3_gpu>` |
| Run nano-vLLM's own Qwen3 on the same weights | The same logits, once {doc}`an in-place update <qwen3>` is avoided |

A test shows more than whether a sentence is true. It also shows *how* the code fails. A wrong axis order gives no error message, only a wrong matrix, and that is worth telling a reader.

One trap came up here. The first test seemed to show that removing `argsort` made no difference. tinygrad had found the old kernel in a cache and never ran the changed code. Since then, every test ran in a new process with the caches switched off.

### 7. Write

Each section follows the same order: the question, the smallest case by hand, the general rule, then the code. Values go into the comments of the code, and reasons go into the text. Chapters with a lot of maths have two halves with the same section numbers, so that each step can be found in the code.

A chapter about one file opens with its idea in equations and closes with full traces. The first trace shows the normal case. The others show an edge case: an input for which a rule must not be used, or for which a step that looked unnecessary turns out to matter. The traces were written last. They show values, and the reasons are in the sections before them.

### 8. Check

:::{admonition} Question
:class: question

How much of the book can a program check?
:::

| Check | Result |
|---|---|
| Is each quoted line of Python in the file that it names, at that commit? | 591 of 591 |
| Does each printed line of a graph or of C appear in a recording? | 819 of 819, without 27 lines of C that were written by hand as explanations |
| Is each written-out sum correct? | no errors found |
| Does each link lead to a page, and does the site build without warnings? | yes |

These checks find copying mistakes, and an AI model does make those. They can't tell whether an explanation is true, or whether it helps.

### 9. Check again, from the beginning

On 1 January 2027 every page was checked a second time. No earlier result was taken as given. For each sentence that says what the code does, the question was: which run would show that this is wrong? Most sentences survived. These did not:

| The text said | The run showed | Page |
|---|---|---|
| A `bfloat16` model evaluates its exponentials in 32 bits | True for softmax, not for SiLU. There 1,160 of 33,410 values are wrong, by up to 6.0% | {doc}`transcendental`, {doc}`qwen3` |
| A GPU has instructions for $2^x$, sine and square root | Not for the sine, in the precision that `sin()` promises. NVIDIA's compiler writes 105 PTX instructions for it | {doc}`transcendental` |
| The small Qwen3 has 23 different kernels on a GPU | 17, in 36 launches | {doc}`qwen3_gpu` |
| A chain of 5,000 additions is no problem, because waiting nodes are kept in a list | True for shape, type and ranges. The smallest and largest value are found by nested calls, which end at 4,991 additions | {doc}`uop` |
| The first rule that fits wins | It must also return a different node | {doc}`rewrite` |

All five had passed the checks of step 8. The quotes next to them were correct, and the sentence drew one conclusion too many from them. This is the kind of error to look for in such a book.

## What to be careful about

- **No reader has tested this book yet.** The questions are guesses about where a reader will stop. The real ones will be different, and the chapters should change when they arrive.
- **The GPU code has not run on a GPU.** Every CUDA kernel was accepted by NVIDIA's compiler for an RTX 4090, and {doc}`ran on a CPU that imitates the threads and the tensor cores <qwen3_gpu>`. This tests the results. It says nothing about speed.
- **The Qwen3 chapter uses random weights.** It compares two programs and doesn't produce text. `qwen3.uir`, the version by George Hotz, was compared by reading it. tinygrad v0.15.0 doesn't run it as published, and {doc}`the Qwen3 chapter <qwen3>` says why.
- **Reasons are partly inferred.** Where a comment in tinygrad gives a reason, the text says so. Otherwise it describes what a line achieves. The authors may have had other reasons too.
- **The path is narrow.** The thirteen files in the {doc}`course overview <index>` have 5,210 lines, and the chapters quote about 400 of them. Four short files are printed completely. The parts for other devices, data types and special cases are not explained.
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
| Check again | for each sentence about the code, you have tried the run that could show it wrong |
| Ask a reader | their questions have been answered *in the chapters* |

The last step is not part of one shot. It is what turns a draft into a book.
