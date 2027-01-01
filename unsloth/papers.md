# Papers

Raw material for this course: reading notes, transcribed as they were written, with one correction to why **Br** is capped.

**Where this fits in the course.** Unsloth doesn't write attention itself. At commit `808211931` it hands queries, keys and values to a library: xFormers' `memory_efficient_attention` by default, or `flash_attn_func` when the `flash-attn` package is installed and the GPU is an Ampere or newer. {doc}`The attention chapter <attention>` follows that call with P's shapes. On an Ampere or newer GPU, xFormers runs its own copy of FlashAttention, so the algorithm below is used either way. Both libraries compute attention tile by tile, as described below, and both bring their own backward pass. These notes follow the first paper's loop order and its divided output. The attention chapter shows what version 2 of the library does differently, with the same result. The derivations on this page are that backward pass, written out by hand.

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


### Differentiate attention backwards

Take one head and drop the batch. Let $N$ be the number of tokens and $d$ the features per head. The forward pass, element by element, is

$$
S_{ij}=\sum_k Q_{ik}K_{jk},\qquad
P_{ij}=\frac{e^{S_{ij}}}{\sum_k e^{S_{ik}}},\qquad
O_{ij}=\sum_k P_{ik}V_{kj}.
$$

$Q$, $K$, $V$ and $O$ are $N\times d$, while $S$ and $P$ are $N\times N$. The real kernels also multiply the scores by $\tau=1/\sqrt d$. It is left out here and put back at the end of the page.

$\phi$ is the loss, a single number. For any matrix $X$ in the forward pass, $dX$ denotes the matrix of $\partial\phi/\partial X_{ab}$, which has the same shape as $X$. The backward pass receives $dO$ and has to produce $dQ$, $dK$ and $dV$. It works back through the three equations above in reverse order: first the product with $V$, then the softmax, then the product of $Q$ and $K$.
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

**What this says.** Row $k$ of $dV$ belongs to key $k$. It is the sum of the output gradients of every query, each weighted by how much attention that query paid to key $k$. A key that no query attended to gets no gradient. The shapes agree: $P^T$ is $N\times N$ and $dO$ is $N\times d$, so $dV$ is $N\times d$, like $V$.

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

**What this says.** $(dP)_{ik}$ is the dot product of query $i$'s output gradient with value $k$. It measures how much the loss would change if query $i$ paid a little more attention to key $k$. The shapes are $(N\times d)(d\times N)=N\times N$, like $P$.

The next two derivations start from the scores $S$. They take $dS$ as known. It comes from $dP$ through the softmax, which is differentiated further down.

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

The shapes are $(N\times N)(N\times d)=N\times d$, like $Q$. Each query's gradient is a mix of the keys, weighted by how strongly the loss wants each of its scores to move.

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

The summation index here is $i$, the query, because one key $K_{jk}$ takes part in the score of every query. Fixing $j$ and $k$ leaves $i$ free, as the note on indices says.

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

where $do_i,v_j$ are column vectors.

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

The skipped steps come from writing the denominator as $Z_i=\sum_m e^{S_{im}}$, which depends on every score in row $i$, with $\partial Z_i/\partial S_{ij}=e^{S_{ij}}$. There are two cases.

If $k=j$, the score appears in both the numerator and the denominator:

$$
\frac{\partial P_{ij}}{\partial S_{ij}}
=\frac{e^{S_{ij}}Z_i-e^{S_{ij}}e^{S_{ij}}}{Z_i^2}
=P_{ij}-P_{ij}^2
=P_{ij}(1-P_{ij}).
$$

If $k\ne j$, it appears only in the denominator:

$$
\frac{\partial P_{ik}}{\partial S_{ij}}
=\frac{0\cdot Z_i-e^{S_{ik}}e^{S_{ij}}}{Z_i^2}
=-P_{ik}P_{ij}.
$$

Both cases are the one formula above. In matrix form, with $P_i$ the column vector of row $i$'s probabilities,

$$
J_i=\operatorname{diag}(P_i)-P_iP_i^T.
$$

**The Jacobian is symmetric**, so $J_i^T=J_i$. Substituting into $dS_i=J_i^TdP_i$ gives

$$
dS_i=\operatorname{diag}(P_i)\,dP_i-P_i\,(P_i^TdP_i),
$$

and element by element,

$$
(dS)_{ij}=P_{ij}\big((dP)_{ij}-D_i\big),\qquad D_i=\sum_k P_{ik}(dP)_{ik}.
$$

**This is where the $N\times N$ Jacobian disappears.** Each row needs only one number, $D_i$, and it is the same for every $j$. The same pattern comes back in {doc}`rms_layernorm.py <rms_layernorm>`, where one shared sum replaces a $4096\times4096$ matrix, and in {doc}`cross_entropy_loss.py <cross_entropy_loss>`, where the softmax is differentiated again.

$D_i$ can be found without $P$ at all. Substitute $(dP)_{ik}=do_i^Tv_k$, from the start of this section:

$$
D_i=\sum_k P_{ik}\,do_i^Tv_k=do_i^T\Big(\sum_k P_{ik}v_k\Big)=do_i^To_i.
$$

The last step is the forward pass itself: row $i$ of the output is the attention-weighted sum of the values. So $D_i$ is the dot product of two rows that the backward pass already has, the output and its gradient. Over the whole matrix,

$$
\boxed{dS=P\circ\big(dP-D\mathbf 1^T\big),\qquad D=\operatorname{rowsum}(dO\circ O)}
$$

where $\circ$ multiplies element by element.

### Put the scale back

The kernels compute $S=\tau QK^T$ with $\tau=1/\sqrt d$, which is $1/\sqrt{128}$ for Llama-2-7B. Only the last two derivations change. Each element of $S$ now carries a factor $\tau$, so the chain rule brings one out:

$$
dQ=\tau\,dS\,K,\qquad dK=\tau\,dS^TQ.
$$

$dV$, $dP$ and $dS$ are unchanged, because they don't pass through the product of $Q$ and $K$.

### What the backward pass must keep

Collect what each boxed formula reads.

| Gradient | Formula | Reads |
| --- | --- | --- |
| $dV$ | $P^TdO$ | $P$, $dO$ |
| $dP$ | $dOV^T$ | $dO$, $V$ |
| $dS$ | $P\circ(dP-D\mathbf 1^T)$ | $P$, $dP$, and $D$ from $dO$ and $O$ |
| $dQ$ | $\tau\,dS\,K$ | $dS$, $K$ |
| $dK$ | $\tau\,dS^TQ$ | $dS$, $Q$ |

Everything except $P$ is $N\times d$ or smaller. $P$ is $N\times N$. For P's five tokens that is 25 numbers per head, but for a batch of 2,048 tokens it is 4,194,304 per head, and Llama-2-7B has 32 heads in each of 32 layers.

FlashAttention therefore doesn't keep $P$. It keeps one number per query row,

$$
L_i=m_i+\log l_i=\log\sum_k e^{S_{ik}},
$$

the log of the softmax denominator, from the running statistics $m$ and $l$ described at the top of this page. The backward pass rebuilds any tile of $P$ from the scores, which it recomputes from $Q$ and $K$:

$$
P_{ij}=e^{S_{ij}-L_i}.
$$

This trades a second multiplication of $Q$ and $K^T$ for the memory of $P$. The FlashAttention-2 paper says the same: instead of saving both the maximum and the sum of exponentials, it saves only the logsumexp.

### Follow one query row through two key blocks

Take one query row with four scores, already multiplied by $\tau$, and split the keys into two blocks of two, so $B_c=2$. The values have $d=2$ features.

$$
S_i=(2,\ 1\ \mid\ 3,\ 0.5),\qquad
V=\begin{bmatrix}1&0\\0&1\\1&1\\2&0\end{bmatrix}.
$$

**First block.** The running maximum is $m=2$. The unnormalised weights are $e^{0}=1$ and $e^{-1}=0.368$, so $l=1.368$. The output is their weighted average of the first two value rows, $(1,0.368)/1.368=(0.731,\ 0.269)$.

**Second block.** Its own maximum is $\tilde m=3$, with weights $e^0=1$ and $e^{-2.5}=0.082$, so $\tilde l=1.082$. The new maximum is $m_{\text{new}}=3$. Everything computed so far was relative to 2, so it is multiplied by $e^{2-3}=0.368$:

$$
l_{\text{new}}=0.368\times1.368+1\times1.082=1.585.
$$

The output is turned back into a sum by multiplying by the old $l$, rescaled by the same factor, the new block's weighted values are added, and the total is divided by the new $l$:

$$
o_{\text{new}}=\frac{0.368\times1.368\times(0.731,\ 0.269)+\big(1\times(1,1)+0.082\times(2,0)\big)}{1.585}=(0.966,\ 0.716).
$$

A softmax over all four scores at once, followed by the product with $V$, gives the same $(0.966,\ 0.716)$. The stored statistic is $L=3+\log1.585=3.461$, which is the log-sum-exp of the four scores.

**What if the rescaling were left out?** The old contribution would stay measured against the old maximum while the new one is measured against the new maximum. In the check below, dropping the factor $e^{m-m_{\text{new}}}$ from the output update made the result wrong by up to 1.10.

### Check by running

The forward pass above, with its loops over key blocks and query blocks, and the backward pass, rebuilding each tile of $P$ from $L$, were written out in PyTorch in 64-bit arithmetic and compared with ordinary attention differentiated by autograd.

| Tokens $N$ | $d$ | $B_r$ | $B_c$ | What it tests |
| --- | --- | --- | --- | --- |
| 1 | 16 | 2 | 3 | A block larger than the sequence |
| 5 | 16 | 2 | 3 | Blocks that don't divide $N$ |
| 5 | 128 | 5 | 5 | P's head size, one tile |
| 7 | 8 | 3 | 2 | Both block sizes uneven |
| 64 | 32 | 16 | 8 | Many tiles |
| 33 | 16 | 4 | 16 | A last block with one row |

Each case ran with and without the causal mask. The output and all three gradients agreed to within $2.2\times10^{-15}$ in every case. With the rescaling left out, as above, they differed by 1.10, so the comparison can fail.

This checks the algorithm, not the libraries. xFormers and flash-attn were not run, because they need an NVIDIA GPU. It also says nothing about speed.
