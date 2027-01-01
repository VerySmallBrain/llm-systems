# Papers

Raw material for this course: reading notes, transcribed as they were written, with one correction to why **Br** is capped.

## FlashAttention

### Understanding the subscripts

FlashAttention partitions both **Q** and **K** into **horizontal row blocks** that span the full embedding dimension **d**. Specifically, **Q** is divided into **Tr = ⌈N / Br⌉** row blocks, each of size **Br × d**, while **K** (and similarly **V**) is divided into **Tc = ⌈N / Bc⌉** row blocks, each of size **Bc × d**. Although the paper refers to **Bc** as the “column block” size, this is not because **K** is partitioned into columns. Rather, during computation each key block is transposed from **Bc × d** to **d × Bc**. Multiplying a query block (**Br × d**) by a transposed key block (**d × Bc**) produces an attention tile of size **Br × Bc**. Thus, **Br** and **Bc** describe the row and column dimensions of the resulting attention tile, not the way the original matrices are stored.

The full attention matrix can therefore be viewed as a grid of **Tr × Tc** tiles, where each tile is computed independently by multiplying one query block with one key block. FlashAttention processes these tiles in a column-major fashion: for each of the **Tc** key/value blocks loaded into SRAM, every one of the **Tr** query blocks is streamed through it before the next key/value block is loaded. This loop order is the key to understanding why **Bc** is allowed to be as large as SRAM permits, whereas **Br** is capped. A larger **Bc** increases the amount of useful work performed each time a key/value block is loaded from slow HBM, maximizing data reuse. In contrast, increasing **Br** mainly enlarges the attention tile, which also has to fit in SRAM, with relatively little additional memory reuse. The tile has **Br × Bc** entries. With **Bc** set to about **M / 4d**, where **M** is the SRAM size, capping **Br** at **d** keeps the tile to about **M / 4**. Consequently, **Bc** is chosen to maximize bandwidth efficiency, while **Br** is limited so that the tile fits in SRAM.

A useful way to understand FlashAttention is to follow the dimensions of each matrix throughout the algorithm. Rather than memorising the notation, the purpose of each variable can often be reverse engineered from its dimensions and how those dimensions change after each operation.

The query, key, and value matrices all have dimensions **N × d**, where **N** is the sequence length and **d** is the embedding dimension. Multiplying the query matrix by the transpose of the key matrix removes the embedding dimension through the dot product, producing a score matrix of size **N × N**. Each entry is simply a relevance score between one query token and one key token. Applying the row-wise softmax converts these scores into attention weights, which remain **N × N**. Multiplying these attention weights by the value matrix restores the embedding dimension, producing an output matrix of size **N × d**. This demonstrates that attention does not change the number of tokens or the embedding dimension—it simply produces a new contextualised embedding for every input token.

The same reasoning applies to FlashAttention’s blocked implementation. A query block has dimensions **Br × d**, a key/value block has dimensions **Bc × d**, the score matrix has dimensions **Br × Bc**, and multiplying the attention weights by the value block produces a partial output of size **Br × d**. Consequently, each output block also has dimensions **Br × d**, and stacking all output blocks reconstructs the final output matrix of size **N × d**.

The update equations also become intuitive once the running statistics are understood. The vector **l** stores the running softmax denominator for each query row, while **m** stores the running row maximum used for numerical stability. Multiplying by **diag(l)** converts the previously normalised output back into its unnormalised weighted sum so that new contributions from the current key/value block can be added. The exponential adjustment rescales the previous contribution whenever the running maximum changes, ensuring that all exponentials remain relative to the current maximum. Finally, multiplying by **diag(l_new)^(-1)** simply divides each row by its updated denominator, restoring the normalised attention output. Although the notation initially appears complex, these operations are simply the bookkeeping required to maintain the correct softmax normalization while processing one key/value block at a time.

### A note on index for derivations

The summation index in these chain-rule derivations is the index that remains free after fixing the element with respect to which we are differentiating. For example, when computing $\frac{\partial \phi}{\partial P_{ik}}$, the indices $i$ and $k$ are fixed, so we ask which output elements still depend on that particular $P_{ik}$. Since $P_{ik}$ affects every feature $O_{ij}$ in output row $i$, the only index that varies is $j$, and the chain rule therefore sums over $j$. More generally, the indices in the denominator identify the specific input element being held fixed, while the summation runs over every remaining output index whose corresponding element depends on that input. This is why the summation index often appears to be the "missing" index: it represents all the possible paths through which that fixed input can influence the loss.

#### Derive dV

$$
O_{ij}=\sum_k P_{ik}V_{kj}
$$

Apply the chain rule

$$
\frac{\partial\phi}{\partial V_{kj}}
=
\sum_i
\frac{\partial\phi}{\partial O_{ij}}
\frac{\partial O_{ij}}{\partial V_{kj}}=\sum_i
\frac{\partial\phi}{\partial O_{ij}}
P_{ik}
$$

Rewrite

$$
(dV)_{kj}
=
\sum_i
(dO)_{ij}P_{ik}
=
\sum_i
P_{ik}(dO)_{ij}
=
\sum_i
(P^T)_{ki}(dO)_{ij}
=
(P^TdO)_{kj}
$$

The result has been shown elementwise, thus

$$
\boxed{dV=P^TdO}
$$

#### Derive dP

$$
O_{ij}=\sum_k P_{ik}V_{kj}
$$

Apply the chain rule

$$
\frac{\partial\phi}{\partial P_{ik}}
=
\sum_j
\frac{\partial\phi}{\partial O_{ij}}
\frac{\partial O_{ij}}{\partial P_{ik}}
=
\sum_j
\frac{\partial\phi}{\partial O_{ij}}
V_{kj}
$$

Rewrite

$$
(dP)_{ik}
=
\sum_j(dO)_{ij}V_{kj}
=
\sum_j(dO)_{ij}V_{kj}
=
\sum_j(dO)_{ij}(V^T)_{jk}
=
(dOV^T)_{ik}
$$

It follows from elementwise verification that

$$
\boxed{dP=dOV^T}
$$

#### Derive dQ

$$
S_{ij}
=
\sum_k Q_{ik}K_{jk}.
$$

Apply the chain rule

$$
\frac{\partial\phi}{\partial Q_{ik}}
=
\sum_j
\frac{\partial\phi}{\partial S_{ij}}
\frac{\partial S_{ij}}{\partial Q_{ik}}
=
\sum_j
\frac{\partial\phi}{\partial S_{ij}}
K_{jk}
$$

Rewrite

$$
(dQ)_{ik}
=
\sum_j
(dS)_{ij}K_{jk}
$$

Immediately it follows that

$$
\boxed{dQ=dSK}
$$

#### Derive dK

$$
S_{ij}
=
\sum_k Q_{ik}K_{jk}.
$$

Apply the chain rule

$$
\frac{\partial\phi}{\partial K_{jk}}
=
\sum_i
\frac{\partial\phi}{\partial S_{ij}}
\frac{\partial S_{ij}}{\partial K_{jk}}
=
\sum_i
\frac{\partial\phi}{\partial S_{ij}}
Q_{ik}
$$

Rewrite

$$
(dK)_{jk}
=
\sum_i
(dS)_{ij}Q_{ik}
=
\sum_i
(dS^T)_{ji}Q_{ik}
=
(dS^TQ)_{jk}
$$

From element-wise equality, it follows that

$$
\boxed{dK=dS^TQ}
$$

#### Differentiating the softmax

It was shown that

$$
dP=dOV^T
$$

which followed from element-wise equality

$$
(dP)_{ij}
=
\sum_k(dO)_{ik}(V^T)_{kj}
=
\sum_k(dO)_{ik}V_{jk}
$$

Then

$$
dP_{ij}
=do^T_iv_j
$$

where $o_i,v_j$ are column vectors.

Starting with

$$
P_{ij}
=
\frac{e^{S_{ij}}}
{\sum_k e^{S_{ik}}}.
$$

Compute the effect of changing the single score $S_{ij}$, add up its effect on every output probability $P_{ik}$

$$
\frac{\partial\phi}{\partial S_{ij}}
=
\sum_k
\frac{\partial\phi}{\partial P_{ik}}
\frac{\partial P_{ik}}{\partial S_{ij}}
$$

Using gradient notation

$$
(dS_i)_j
=
\sum_k
(dP_i)_k
\frac{\partial P_{ik}}{\partial S_{ij}}
$$

where

$$
dS_i
=
\begin{bmatrix}
\dfrac{\partial\phi}{\partial S_{i1}}\\[14pt]
\dfrac{\partial\phi}{\partial S_{i2}}\\[10pt]
\vdots\\[6pt]
\dfrac{\partial\phi}{\partial S_{iN}}
\end{bmatrix},
\qquad
dP_i
=
\begin{bmatrix}
\dfrac{\partial\phi}{\partial P_{i1}}\\[14pt]
\dfrac{\partial\phi}{\partial P_{i2}}\\[10pt]
\vdots\\[6pt]
\dfrac{\partial\phi}{\partial P_{iN}}
\end{bmatrix}
$$

Define the softmax Jacobian as

$$
J_i
=
\frac{\partial P_i}{\partial S_i}.
$$

Its $(k,j)$-entry is

$$
(J_i)_{kj}
=
\frac{\partial P_{ik}}{\partial S_{ij}}.
$$

where column $j$ = "which input score am I perturbing?" and row $k$ = "which output probability am I measuring the effect on?"

Hence, continuing from the gradient notation

$$
(dS_i)_j
=
\sum_k
(dP_i)_k
\frac{\partial P_{ik}}{\partial S_{ij}}
=
\sum_k
(dP_i)_k
(J_i)_{kj}
=
\sum_k
(J_i)_{kj}
(dP_i)_k
=
\sum_k
(J_i^T)_{jk}
(dP_i)_k
=
(J_i^TdP_i)_j
$$

Note this is a matrix-vector multiplication. From the element-wise equality, it follows that

$$
\boxed{dS_i
=
J_i^T dP_i}
$$

Now we find a form for the Jacobian

$$
P_{ik}
=
\frac{e^{S_{ik}}}
{\sum_m e^{S_{im}}}.
$$

Using the quotient rule, skipping intermediate steps

$$
\frac{\partial P_{ik}}{\partial S_{ij}}
=
P_{ik}(1_{\{k=j\}}-P_{ij})
$$
