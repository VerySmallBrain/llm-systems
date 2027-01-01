# Methodology for Redlining and Checking Explanations

A redline shows every proposed change to a page before any of it goes live: cuts in red, new text in green, moved text in blue. The {doc}`one-shot prompt <methodology>` creates a chapter. These rules cover what comes after: revising it without losing anything, and proving that what it says is true.

## Redline principles

1. **Keep the author's sentences.** Move a sentence, cut it with a reason, or correct a wrong fact or symbol. If a sentence could only read better, leave it alone and write the idea down as a suggestion.
2. **Preserve the chain of reasoning.** Keep the qualifications, the intermediate distinctions and the misconceptions that motivated an explanation, even where they look redundant once the conclusion is known.
3. **Let nothing disappear silently.** Every cut says where the explanation lives now, or admits that it is gone.
4. **Give each explanation one owner.** Decide which page explains an idea before moving any text. The other pages link to it.
5. **Apply exactly what was approved.** The review page and the finished files are built from the same numbered list of changes. Each change is approved by its number, and nothing goes live before that. If the page has changed in the meantime, rebuild the redline first.
6. **Record the misconception.** When a mistake could easily happen again, keep it on the page in a box: the first version, the corrected version, and what made it easy to get wrong.

## Prove the content

Rereading a page doesn't show that it is wrong, because whoever wrote it checks it with the same understanding. In one redline for this site, every number and every quoted line of code matched its source, and an independent audit still found 19 wrong or loose claims. They were in the sentences, outlines and tables around the code.

So each check has to get its facts from somewhere else, for the new text and for the old text beside it.

1. **Read the source itself.** Open the whole article, or the code at a fixed commit, with its callers and helpers. A summary, a search snippet, a comment or the name of a function doesn't count. Check a rewrite both ways: its claims against the article, and each section of the article against the rewrite.
2. **Get facts from code that runs or compiles.** Run every outline, and compare its order and totals with the real code. Take lists such as "every wait" from the compiled output, not from memory.
3. **Count it and add it up.** Compare each stated count with what follows it. Work out the first, an ordinary and the last case, then compare the sum with the whole.
4. **Try to break every strong claim.** For each "never", "only if" or "safe", name the line that enforces it, or look for one counterexample. "Unlikely" and "long enough" aren't guarantees.
5. **Make sure the check can fail.** Run it on a version that is known to be wrong. A check that passes there isn't testing anything.
6. **Say what was not checked, and why.**

## Check GPU code without a GPU

| What you want to know | How to find out |
|---|---|
| Which loads, waits and barriers a kernel has | Compile it with `nvcc -ptx` and count them in the output |
| What each thread loads and computes | Compile the kernel as ordinary C++, run one CPU thread for each GPU thread, and log every load |
| What one word of an instruction changes | Assemble two small PTX files that differ only in that word, and compare the results |
| How CuTe DSL lays out a tensor | Run the example's own layout functions, and print the shapes, strides and offsets |

None of this measures speed, and none of it proves that a kernel has no race.

## Examples from this site

| Rule | What it showed |
|---|---|
| Read the source itself | In {doc}`Pranjal's NVFP4 kernel <../gpu-kernels/pranjal-nvfp4/pipelines>`, a comment says "no .acquire" and a function is called `mbar_wait_relaxed`. The wait is an acquire all the same, because that is what PTX means when the word is left out. |
| Get facts from code that runs or compiles | {doc}`Lei Mao's kernels <../gpu-kernels/cuda-gemm/lead-up>` were run on a CPU with every load of A and B counted, for $128\times128$ matrices. The naive kernel made 4,194,304 and 2D block tiling 131,072, which is 32 times fewer, as the formula says. |
| Count it and add it up | The last case found a bug. With `N = 120` and `BN = 128`, the last vector of a row starts past the end of the matrix, and Lei Mao's vectorized loader writes outside its own buffer. It never shows when the sizes are multiples of the tile. |
| Try to break every strong claim | An answer said that the number of values a thread loads "has no relationship" to the number of outputs it computes. 1D thread tiling is the counterexample. Each thread computes 8 outputs, so the same tile needs 8 times fewer threads, and each one loads 8 times more. |
| Make sure the check can fail | The kernels gave 0 wrong outputs out of 16,384. With one line of the loader broken on purpose, 16,185 were wrong. |
