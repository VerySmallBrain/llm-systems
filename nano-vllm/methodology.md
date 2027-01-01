# Methodology for Learning and Exposition of Complex Codebases

This is the one-shot prompt that was used to generate some of the files in this course, with GPT Astra at its `max` effort setting. It was run on one file at a time.

## Methodological principles

### Conceptual–implementation alignment

The conceptual and mathematical structure determines the organisation of the source-code explanation, rather than the order of the source code determining the conceptual exposition.

1. **Establish the mathematical flow.** Identify the fundamental conceptual questions and develop their mathematical answers independently. Organise the answers into purpose-driven numbered subsections.
2. **Inherit the structure.** Retain the complete source code, then organise its explanation around the mathematical questions and subsection numbers, regardless of code definition or execution order. Combine number ranges where a single code expression implements several mathematical steps.
3. **Mirror structure, not exposition.** Explain how the code realises the mathematics, focusing on tensor operations, indexing, broadcasting, memory representation, numerical precision and implementation decisions. Repeat equations only where they illuminate a particular operation; do not reproduce the mathematical exposition with code inserted.
4. **Allow asymmetric alignment.** Retain mathematical concepts without corresponding code in the mathematical exposition only. The implementation may introduce its own sections and subsections without mathematical counterparts. Keep these additions unnumbered. Avoid artificial mathematical sections and empty implementation counterparts.
5. **Preserve the navigational hierarchy.** Use Heading 1 for major objectives and Heading 3 for substantive steps within each objective. The implementation can add headings at either level. Use a new Heading 1 when the code raises an independent conceptual question, or a new Heading 3 when it introduces a step needed to answer an existing question. Corresponding headings retain their size and numbering so the native table of contents reflects the actual explanatory structure.
6. **Preserve the motivating questions in implementation-only chapters.** When no separate mathematical exposition is required, identify the fundamental conceptual questions directly from the implementation. Use purpose-driven Heading 1 headings, each immediately followed by its motivating question in the same question-callout format as mathematical chapters. Organise the answers into unnumbered Heading 3 subsections. The complete source listing precedes the main implementation explanation. When essential to understanding the file’s arguments, a short, titled upstream trace may precede the listing. Avoid artificial mathematical headings and numbering.

### Mathematical and code exposition

1. **Limit implementation tracing to conceptual necessity.** Use consistent concrete examples, tensor dimensions and indices throughout the mathematical and implementation exposition. Include upstream code where necessary to understand the operation. If an extensive execution trace is required, indicate this in a separate message so that it can be investigated independently.
2. **Check the finished walkthrough for repetition.** Keep the complete source listing intact. Place each operation and its worked values in the same excerpt. After editing individual sections, read the walkthrough from start to finish, paying particular attention to adjacent passages. If both explain the same result, keep the clearer explanation and use the next sentence to show what happens to that result. For each repeated excerpt, ask whether removing it would force the reader to reconstruct a relationship the earlier explanation left implicit. If so, keep the lines that reveal that relationship. Otherwise, recall only the result, shape or object name needed for the next step.
3. **Reduce cognitive burden, not merely word count.** Construct sentences in a logical sequence, explicitly identifying the object, its conceptual meaning, relevant dimensions or execution context, and the operation being performed. Avoid abbreviated references that force the reader to reconstruct earlier explanations. For example, rather than saying “both selected vectors are available on every rank,” specify that each of the four GPUs holds the two 1024-dimensional contextualised vectors corresponding to the final token of each prompt. Preserve technical detail and avoid unnecessarily rewriting clear prose. When explaining an unfamiliar programming mechanism, introduce the concrete operation and its purpose before explaining the general mechanism that enables it.
4. **Use contrastive explanation.** Distinguish the representations before and after an operation: identify how their dimensions or indices change, explain what would happen if the operation were omitted or performed differently, give the equivalent mathematical computation where useful, and show why the resulting representation is needed by the next operation.

   **Example — RoPE coefficient selection**

   **Original (reconstructed)**

   > Unlike the initialisation vector t, which contains every supported position, positions contains only the positions of tokens processed in this forward pass.

   **Proposed**

   > The RoPE expression `self.cos_sin_cache[positions]` selects position-dependent coefficients from a precomputed cache. Two explicit contrasts clarify the operation:
   >
   > Before: coefficients for all supported positions. After: coefficients for only the N tokens in the current forward pass.
   >
   > $$(L_{\max},1,128)\longrightarrow(N,1,128).$$
   >
   > Completion-relative index c starts at zero, whereas the absolute position used to select the coefficient row continues from the prompt:
   >
   > $$c\longmapsto L_{\mathrm{prompt}}+c.$$

   **Rationale**

   Although correct, the original explanation did not foreground the change in row count or the distinction between completion-relative and absolute sequence indexing. The proposed explanation makes both contrasts explicit.

## Conceptual–implementation alignment examples

### Example 1 — Qwen3: conceptual–implementation alignment

The Qwen3 forward pass is a complex sequence of computational transformations. Rather than attempting to understand each operation in isolation, we asked **three fundamental questions that elucidated its underlying conceptual structure**. Each question established a main heading and provided the context for asking more specific questions, whose answers formed the numbered mathematical subsections. The resulting hierarchy of questions organised both the mathematical exposition and the source-code explanation.

**Structure of the Qwen3 chapter**

The chapter begins with model parameters, followed by the three mathematical questions. The complete source listing precedes the implementation discussion, which retains the three question callouts and inherits the relevant mathematical subsection numbers.

**Construct attention heads**

:::{admonition} Question
:class: question

Given that each token is initially represented by a 1024-dimensional hidden vector, how are the query, key and value representations constructed? How are their projected features assigned to individual attention heads, and how does this enable different heads to specialise in retrieving different information?
:::

**Compute attention**

:::{admonition} Question
:class: question

Given that Qwen3-0.6B has 16 query heads and eight key and value heads, each of dimension 128, how are the heads matched, how are query–key dot products computed, and how are the resulting attention weights used to retrieve information from the prompt and completion?
:::

**Convert attention to logits**

:::{admonition} Question
:class: question

Given that attention produces 16 output heads of dimension 128 for each token, how are these representations transformed back into the 1024-dimensional hidden representation? What subsequent transformations are performed, how is the vocabulary dimension introduced, and how are the final logits converted into a next-token probability distribution?
:::

| Conceptual and mathematical exposition | Source-code explanation |
| --- | --- |
| **Construct attention heads** | **Construct attention heads** |
| 1.1 Embed token identities as learned features | 1.1 Embed token identities as learned features |
| 1.2 Construct query, key and value representations | 1.2 Construct query, key and value representations |
| — | Module invocation — `nn.Module.__call__` |
| 1.3 Partition projected features into heads | 1.3 Partition projected features into heads |
| 1.4 Encode relative positions within heads | 1.4 Encode relative positions within heads |
| **Compute attention** | **Compute attention** |
| 2.1 Share key and value heads | 2.1 Share key and value heads |
| 2.2 Contract features into token relationships | 2.2–2.4 Contract features, normalise scores and retrieve contextualised features |
| 2.3 Normalise scores over accessible context | — (included in 2.2–2.4) |
| 2.4 Contract token positions into contextualised features | — (included in 2.2–2.4) |
| **Convert attention to logits** | **Convert attention to logits** |
| 3.1 Preserve head features through concatenation | 3.1 Preserve head features through concatenation |
| 3.2 Integrate heads into the residual space | 3.2 Integrate heads into the residual space |
| 3.3 Transform features in an expanded space | 3.3 Transform features in an expanded space |
| 3.4 Refine features across decoder layers | 3.4 Refine features across decoder layers |
| 3.5 Project hidden features into vocabulary scores | 3.5 Project hidden features into vocabulary scores |
| 3.6 Convert logits into next-token probabilities | — |
| 3.7 Distinguish the two softmax operations | — |
| — | Checkpoint parameter mapping |

The combined implementation step 2.2–2.4 corresponds to the single attention call. Vocabulary softmax and sampling occur outside this file, so 3.6–3.7 have no implementation headings. Module invocation and checkpoint mapping are implementation-only topics with independent headings.

The mathematical exposition establishes what is computed and why; the implementation exposition establishes how. The alignment provides a reusable framework for prompting, dissecting source code and learning technical material.

### Example 2 — RoPE: asymmetric alignment

The RoPE chapter is organised around two fundamental questions, from determining the rotation angles to applying them. The relative-position identity motivates the rotation without extending the chapter into broader training theory.

**Structure of the RoPE chapter**

**Construct position-dependent rotations**

:::{admonition} Question
:class: question

What is being rotated, and how do token position and feature-pair position determine the rotation angles?
:::

**Apply the rotary transformation**

:::{admonition} Question
:class: question

How are position-dependent coefficients applied to query and key features while preserving the head representation?
:::

**Table of contents**

A dash indicates that no corresponding heading exists; it is not a placeholder in the chapter.

| Mathematical exposition | Implementation exposition |
| --- | --- |
| **Model parameters and mathematical objective** | — |
| **Construct position-dependent rotations** | **Construct position-dependent rotations** |
| 1.1 From hidden representations to query heads | — |
| 1.2 Select one token and one head | — |
| 1.3 Nano-vLLM splitting — construct 64 planar vectors | 1.3 Nano-vLLM splitting — construct 64 planar vectors |
| 1.4 Determine the rotation angle — two independent notions of position | 1.4 Determine the rotation angle — two independent notions of position |
| Token position within the prompt and completion | — |
| Feature-pair position within the head | — |
| — | Register the coefficient cache |
| **Apply the rotary transformation** | **Apply the rotary transformation** |
| — | Select and broadcast rotation coefficients |
| 2.1 Rotate one planar vector — cosine and sine | 2.1 Rotate one planar vector — cosine and sine |
| Magnitude preservation | — |
| 2.2 Repeat for every pair and reassemble the head | 2.2 Repeat for every pair and reassemble the head |
| — | Restore the original numerical precision |
| 2.3 Why rotate queries and keys — relative token positioning | — |
| — | **Implementation-specific module reuse** |
| — | Module reuse — `get_rope` |

The complete source listing precedes the implementation headings under **Source code and implementation**.

The missing numbers in the implementation column are intentional: projection and head normalisation occur in the caller, and the relative-position derivation explains the downstream attention computation rather than an additional operation in this file. Coefficient selection and broadcasting, cache registration, precision conversion and module reuse warrant their own navigable implementation headings, without introducing artificial mathematical subsections.

### Example 3 — linear.py: conceptual alignment and parameter preparation

{doc}`linear.py — Tensor-parallel linear transformations <linear>` is organised around two fundamental questions: the distribution of a linear transformation and the packing of multiple projections.

**Structure of the Linear chapter**

**Distribute a linear transformation**

:::{admonition} Question
:class: question

How can a linear transformation be distributed across multiple GPUs without changing its mathematical result?
:::

**Pack independent feature projections**

:::{admonition} Question
:class: question

How can multiple independent feature projections be packed into a single distributed matrix multiplication while preserving their semantic boundaries?
:::

**Table of contents**

| Mathematical exposition | Implementation exposition |
| --- | --- |
| **Model parameters and mathematical objective** | — |
| **Distribute a linear transformation** | **Distribute a linear transformation** |
| 1.1 Column parallelism — partition the output feature space | 1.1 Column parallelism — partition the output feature space |
| 1.2 Row parallelism — partition the input feature space | 1.2 Row parallelism — partition the input feature space |
| 1.3 General mathematical formulation | — |
| 1.4 Preserve feature partitioning across consecutive operations | 1.4 Preserve feature partitioning across consecutive operations |
| — | Replicated linear transformations |
| **Pack independent feature projections** | **Pack independent feature projections** |
| 2.1 Merge independent projections | 2.1–2.2 Merge independent projections and preserve their boundaries |
| 2.2 Preserve projection boundaries under partitioning | — (included in 2.1–2.2) |
| 2.3 Pack query, key and value projections | 2.3 Pack query, key and value projections |
| — | Class inheritance and parameter-specific loading |

The complete source listing precedes the implementation headings under **Source code and implementation**.

Section 1.3 generalises the mathematics of row and column parallelism; it has no separate implementation counterpart because Sections 1.1 and 1.2 already explain the corresponding operations. Sections 2.1–2.2 are combined in the implementation because the merged projection and its weight loader implement both packing and partition-boundary preservation.

Replicated linear transformations and class inheritance receive unnumbered implementation headings because they explain code-specific concepts. Section 2.3 includes the Qwen attention composition after explaining how the QKV weights are partitioned and packed. Its placement follows the conceptual dependency rather than the order of the source code.
