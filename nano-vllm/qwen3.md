# qwen3.py: the transformer forward pass

:::{admonition} Overview
:class: overview

- Follows tokens from embedding to next-token probabilities, with Qwen3-0.6B's real dimensions.
- Attention mixes information across tokens. The MLP transforms each token on its own.
- The maths comes first, then the code that implements each step.
:::

Source file: [models/qwen3.py](https://github.com/GeeeekExplorer/nano-vllm/blob/main/nanovllm/models/qwen3.py).

This chapter synthesises the preceding computational primitives. FlashAttention is treated as a mathematical black box; {doc}`attention.py <attention>` covers the cache mechanics.

## Model parameters — Qwen3-0.6B

The following architectural parameters are used throughout the mathematical exposition. Weight matrices use the output-by-input convention.

| Parameter | Symbol | Value |
| --- | --- | --- |
| Hidden dimension | $H$ | $1024$ |
| Query heads | $h_q$ | $16$ |
| Key/value heads | $h_{kv}$ | $8$ each |
| Head dimension | $d$ | $128$ |
| MLP intermediate dimension | $I$ | $3072$ |
| Decoder layers | $L_{\mathrm{layers}}$ | $28$ |
| Vocabulary dimension | $\lvert\mathcal V\rvert$ | $151936$ |
| Tensor parallel size (assumed) | $P$ | $1$ |

Source: [Qwen3-0.6B model configuration](https://huggingface.co/Qwen/Qwen3-0.6B/blob/main/config.json).

## Construct attention heads

:::{admonition} Question
:class: question

Given that each token is initially represented by a 1024-dimensional hidden vector, how are the query, key and value representations constructed? How are their projected features assigned to individual attention heads, and how does this enable different heads to specialise in retrieving different information?
:::

### 1.1 Embed token identities as learned features

Assume one GPU and one sequence of N tokens (prompt and completion), processed together for mathematical exposition. Let $m\in\{0,\ldots,N-1\}$ denote a token position and $t_m\in\{0,\ldots,151935\}$ the token ID at that position.

The learned embedding matrix contains one 1024-dimensional feature vector for each vocabulary entry:

$$
E\in\mathbb R^{151936\times1024}.
$$

For one token, embedding selects the row indexed by its token ID:

$$
e_m=E_{t_m,:}^{T}\in\mathbb R^{1024}.
$$

Explicitly, for hidden feature index $j\in\{0,\ldots,1023\}$,

$$
e_{m,j}=E_{t_m,j}.
$$

The token ID determines which row is selected; the token position does not. Two occurrences of the same token ID initially receive the same embedding.

**Matrix formulation across all tokens**

$$
X^{(0)}=\begin{pmatrix}e_0^T\\e_1^T\\\vdots\\e_{N-1}^T\end{pmatrix}\in\mathbb R^{N\times1024}.
$$

Equivalently, if $X_{\mathrm{onehot}}\in\mathbb R^{N\times151936}$ is a conceptual one-hot token matrix with $(X_{\mathrm{onehot}})_{m,w}=1$ when $w=t_m$ and zero otherwise, then

$$
X^{(0)}=X_{\mathrm{onehot}}E.
$$

The one-hot matrix is not constructed in the implementation; row selection achieves the same result.

**Embedding converts discrete token identities into continuous learned feature representations.** Positions are supplied separately for RoPE.

### 1.2 Construct query, key and value representations

Let $X_{\mathrm{in}}\in\mathbb R^{N\times1024}$ be the residual representation entering a decoder layer. In the first layer, $X_{\mathrm{in}}=X^{(0)}$; in later layers it contains previously contextualised features.

The input to attention is

$$
X=\operatorname{RMSNorm}(X_{\mathrm{in}})\in\mathbb R^{N\times1024}.
$$

For one token, let $x_m=X_{m,:}^{T}\in\mathbb R^{1024}$ be its normalised representation.

Three learned linear transformations produce query, key and value features:

$$
W_q\in\mathbb R^{2048\times1024},\qquad W_k,W_v\in\mathbb R^{1024\times1024}.
$$

$$
q_m^{\mathrm{flat}}=W_qx_m\in\mathbb R^{2048},
$$

$$
k_m^{\mathrm{flat}}=W_kx_m,\qquad v_m^{\mathrm{flat}}=W_vx_m\in\mathbb R^{1024}.
$$

The dimensions are determined by the number of heads and features per head:

$$
h_qd=16\cdot128=2048,\qquad h_{kv}d=8\cdot128=1024.
$$

For query output coordinate $a\in\{0,\ldots,2047\}$,

$$
q_{m,a}^{\mathrm{flat}}=\sum_{j=0}^{1023}W_{q,a,j}x_{m,j}.
$$

The constructor uses the configured head dimension when supplied; otherwise it falls back to $d=H/h_q$. Qwen3-0.6B explicitly specifies $d=128$, rather than the fallback $1024/16=64$. **The attention feature space is not constrained to the width of the residual feature space.** The learned projections establish a separate representation for information retrieval.

Each projected feature is a learned linear combination of all 1024 input features. The same principle applies to key and value projections.

Why three projections from the same input? The token representation must serve different roles: queries describe what information to seek; keys provide features against which queries are compared; values provide the features to be retrieved. These roles are learned jointly, not assigned manually to individual coordinates.

**Matrix formulation across all tokens**

$$
Q^{\mathrm{flat}}=XW_q^T\in\mathbb R^{N\times2048},
$$

$$
K^{\mathrm{flat}}=XW_k^T,\qquad V^{\mathrm{flat}}=XW_v^T\in\mathbb R^{N\times1024}.
$$

The same projection matrices are applied to every token row. No summation over token positions occurs: the feature dimension is transformed while the token dimension is preserved.

The three projections can equivalently be expressed as one packed projection:

$$
W_{\mathrm{qkv}}=\begin{pmatrix}W_q\\W_k\\W_v\end{pmatrix}\in\mathbb R^{4096\times1024},
$$

$$
XW_{\mathrm{qkv}}^T=\begin{pmatrix}Q^{\mathrm{flat}}&K^{\mathrm{flat}}&V^{\mathrm{flat}}\end{pmatrix}\in\mathbb R^{N\times4096}.
$$

Packing does not mix Q, K and V outputs; it places their projected features in consecutive coordinate ranges.

**QKV projection creates distinct learned representations of the same token without yet performing any interaction between tokens.**

### 1.3 Partition projected features into heads

How are the 2048 query features assigned to 16 heads? Let $h\in\{0,\ldots,15\}$ denote a query head and $i\in\{0,\ldots,127\}$ a feature within that head.

For one token, partition the query projection matrix into consecutive groups of 128 rows:

$$
W_q=\begin{pmatrix}W_q^{(0)}\\W_q^{(1)}\\\vdots\\W_q^{(15)}\end{pmatrix},\qquad W_q^{(h)}\in\mathbb R^{128\times1024}.
$$

By block matrix multiplication,

$$
q_m^{\mathrm{flat}}=W_qx_m=\begin{pmatrix}W_q^{(0)}x_m\\W_q^{(1)}x_m\\\vdots\\W_q^{(15)}x_m\end{pmatrix}.
$$

Define the projected query vector of head h as

$$
q_{m,h}^{\mathrm{proj}}=W_q^{(h)}x_m\in\mathbb R^{128}.
$$

**Each head receives the entire 1024-dimensional input, not a separate slice of 64 hidden features.** The partition is applied to the output features, equivalently to the rows of the projection matrix.

The 2048 coordinates are assigned to heads in contiguous groups: head 0 receives coordinates 0–127, head 1 receives 128–255, and head 15 receives 1920–2047.

**Tensor formulation across all tokens**

$$
Q^{\mathrm{proj}}_{m,h,i}=Q^{\mathrm{flat}}_{m,128h+i}.
$$

Consequently,

$$
Q^{\mathrm{proj}}\in\mathbb R^{N\times16\times128}.
$$

For key and value head $k\in\{0,\ldots,7\}$, the equivalent assignments are

$$
K^{\mathrm{proj}}_{m,k,i}=K^{\mathrm{flat}}_{m,128k+i},\qquad V_{m,k,i}=V^{\mathrm{flat}}_{m,128k+i}.
$$

$$
K^{\mathrm{proj}},V\in\mathbb R^{N\times8\times128}.
$$

The corresponding key and value weight blocks each have dimensions $128\times1024$, just like the query weight blocks.

Reshaping introduces a head axis but does not perform arithmetic, discard features or dynamically select features. The distinction between heads is subsequently used to compute separate attention distributions.

Why are the projected features not sorted or dynamically assigned to heads?

The head-specific weight matrices are learned parameters. The association between output coordinates and heads is fixed throughout training, so gradients from the attention computation update the projection rows responsible for each head.

### 1.4 Encode relative positions within heads

Before RoPE, Qwen3 applies RMS normalisation independently to each projected query and key head. For a projected head vector $a\in\mathbb R^{128}$ with learned scale $w\in\mathbb R^{128}$,

$$
\operatorname{RMSNorm}(a)_i=\frac{a_iw_i}{\sqrt{\frac1{128}\sum_{j=0}^{127}a_j^2+\epsilon}}.
$$

Here j indexes features within the same head and $\epsilon$ is the numerical stabiliser. The normalisation factor is shared by the 128 features of that head, not across different heads or tokens.

Denote the normalised query and key tensors by Q and K. Their shapes remain $N\times16\times128$ and $N\times8\times128$ respectively. V is neither head-normalised nor rotated.

RoPE then applies a position-dependent rotation to each query and key head. Let $\mathcal R_m\in\mathbb R^{128\times128}$ denote the conceptual rotation matrix for absolute token position m. For one query head and one key head,

$$
\widetilde q_{m,h}=\mathcal R_mq_{m,h},\qquad \widetilde k_{m,k}=\mathcal R_mk_{m,k}.
$$

The vectors on the right are the normalised, unrotated head vectors. In Nano-vLLM's split-half convention, the 128 features form 64 planar pairs, with pair $j\in\{0,\ldots,63\}$ containing coordinates j and j+64. Each pair rotates by an angle determined by token position and pair frequency.

Why rotate within each head rather than across the entire 2048-dimensional query? The subsequent attention dot products operate on 128-dimensional head vectors. For query position m and key position n, the within-head rotation gives

$$
(\mathcal R_mq)^T(\mathcal R_nk)=q^T\mathcal R_m^T\mathcal R_nk=q^T\mathcal R_{n-m}k.
$$

The positional transformation inside the dot product depends on relative token position. Rotating the entire 2048-dimensional query with split-half pairing would mix coordinates across head boundaries, generally destroying this per-head relative-position identity.

The fixed assignment also determines which features participate in each rotary pair. Arbitrarily permuting trained projected features would generally change the computation unless the corresponding downstream operations were transformed consistently.

See {doc}`rotary_embedding.py <rotary_embedding>` for the frequency schedule and componentwise rotation derivation.

**The resulting representations are prepared for token–token interaction, but that interaction has not yet occurred within this attention operation.**

$$
\boxed{\widetilde Q\in\mathbb R^{N\times16\times128},\qquad \widetilde K,V\in\mathbb R^{N\times8\times128}}
$$

These are precisely the inputs to the next question: how do the attention heads interact to retrieve information?

### Dimensional progression — construction of attention heads

| Operation | Output dimensions |
| --- | --- |
| Token IDs and positions | $N$ each |
| Embedding | $N\times1024$ |
| Input RMSNorm | $N\times1024$ |
| Packed QKV projection | $N\times4096$ |
| Separate query projection | $N\times2048$ |
| Separate key and value projections | $N\times1024$ each |
| Reshape query heads | $N\times16\times128$ |
| Reshape key and value heads | $N\times8\times128$ each |
| Per-head Q/K RMSNorm and RoPE | Unchanged |

## Compute attention

:::{admonition} Question
:class: question

Given that Qwen3-0.6B has 16 query heads and eight key and value heads, each of dimension 128, how are the heads matched, how are query–key dot products computed, and how are the resulting attention weights used to retrieve information from the prompt and completion?
:::

In the following exposition, we first consider a sequence of $N$ tokens for which all queries, keys and values are computed together. Each query is compared against the keys of the same sequence, subject to causal masking. Consequently, the attention score matrix for each head has dimensions $N\times N$.

More generally, the number of queries being processed need not equal the number of available keys and values. This distinction becomes important when previously computed keys and values are retained in the KV cache. We return to the general case in the implementation.

### 2.1 Share key and value heads

Let $N$ denote the total number of tokens in the prompt and completion so far, assuming full-sequence processing on one GPU.

After projection, reshaping, normalisation and RoPE (the latter two apply only to Q and K),

$$
\widetilde Q\in\mathbb R^{N\times16\times128},\qquad
\widetilde K,V\in\mathbb R^{N\times8\times128}.
$$

Qwen3 uses Grouped-Query Attention (GQA). Each pair of consecutive query heads shares one key head and one value head. For query head $h\in\{0,\ldots,15\}$, the corresponding key and value head index is

$$
g(h)=\left\lfloor\frac h2\right\rfloor.
$$

Thus query heads 0 and 1 use key and value head 0; query heads 2 and 3 use key and value head 1; and so on. There are only 16 head combinations, not 16 × 8 = 128.

### 2.2 Contract features into token relationships

Let $m$ be the query token position, $n$ the key token position, $h$ the query head index and $i\in\{0,\ldots,127\}$ the feature index within a head. Token positions range from 0 to N−1.

For query token $m$ and query head $h$, select the corresponding query and key vectors, interpreted as column vectors:

$$
\widetilde q_{m,h}=\widetilde Q_{m,h,:}\in\mathbb R^{128},\qquad
\widetilde k_{n,g(h)}=\widetilde K_{n,g(h),:}\in\mathbb R^{128}.
$$

The scaled dot product is

$$
\begin{aligned}
S^{(h)}_{m,n}&=\frac{\widetilde q_{m,h}^{T}\widetilde k_{n,g(h)}}{\sqrt{128}}\\
&=\frac{\sum_{i=0}^{127}\widetilde Q_{m,h,i}\widetilde K_{n,g(h),i}}{\sqrt{128}}.
\end{aligned}
$$

Each dot product reduces two 128-dimensional feature vectors into one scalar describing the relationship between two tokens.

**Matrix formulation across all tokens**

Select query head $h$ and its corresponding key head across all N tokens:

$$
\widetilde Q_{:,h,:},\ \widetilde K_{:,g(h),:}\in\mathbb R^{N\times128}.
$$

The attention score matrix is

$$
S^{(h)}=\frac{\widetilde Q_{:,h,:}\widetilde K_{:,g(h),:}^{T}}{\sqrt{128}}.
$$

The dimensional transformation is

$$
\underbrace{(N\times128)}_{\text{Queries}}\underbrace{(128\times N)}_{\text{Keys transposed}}\longrightarrow N\times N.
$$

Repeating this computation for all 16 query heads gives

$$
\boxed{S\in\mathbb R^{16\times N\times N}}.
$$

**The feature dimension of 128 has been contracted. We now have scores describing relationships between tokens rather than feature representations of individual tokens.**

### 2.3 Normalise scores over accessible context

Each row of $S^{(h)}$ contains the scores between one query token and all key tokens.

Because the model is autoregressive, query token $m$ can only attend to positions $n\leq m$. Scores corresponding to future tokens are set to negative infinity before softmax.

Softmax is applied across the key-token dimension:

$$
A^{(h)}_{m,n}=\frac{\exp(S^{(h)}_{m,n})}{\sum_{r=0}^{m}\exp(S^{(h)}_{m,r})},\qquad n\leq m.
$$

For $n>m$, $A^{(h)}_{m,n}=0$. Consequently,

$$
\sum_{n=0}^{m}A^{(h)}_{m,n}=1.
$$

The dimensions remain unchanged:

$$
A\in\mathbb R^{16\times N\times N}.
$$

Each query token has 16 separate attention distributions over its accessible context. Although two query heads share the same key head, their query vectors can differ, allowing them to produce different attention distributions.

Independent projection weights alone do not explain the advantage of multiple heads: a single large projection also contains distinct learned rows. The important distinction is that each query head computes its own dot products and softmax distribution over context positions.

For a given query token and key token, 16 query heads produce 16 separate scalar scores, each using a dot product of dimension 128. A hypothetical single 2048-dimensional query and matching key would instead produce one scalar score. Both involve 2048 scalar multiplications per token pair, but the resulting attention distributions differ fundamentally.

**Multiple heads provide separate retrieval distributions, rather than merely more projected features.** This allows heads to learn different contextual relationships, although no particular semantic specialisation is guaranteed.

### 2.4 Contract token positions into contextualised features

The attention weights describe relationships between tokens, but do not themselves contain the feature information to be retrieved.

Recall that $V\in\mathbb R^{N\times8\times128}$. For query token $m$ and query head $h$, select the corresponding value vectors:

$$
v_{n,g(h)}=V_{n,g(h),:}\in\mathbb R^{128}.
$$

The output of the attention head is

$$
o_{m,h}=\sum_{n=0}^{m}A^{(h)}_{m,n}v_{n,g(h)}\in\mathbb R^{128}.
$$

Each scalar attention weight multiplies all 128 features of the corresponding value vector. Explicitly, for feature index $i$,

$$
o_{m,h,i}=\sum_{n=0}^{m}A^{(h)}_{m,n}V_{n,g(h),i}.
$$

**Matrix formulation across all tokens**

For query head $h$,

$$
O^{(h)}=A^{(h)}V_{:,g(h),:}.
$$

The dimensional transformation is

$$
\underbrace{(N\times N)}_{\text{Attention weights}}\underbrace{(N\times128)}_{\text{Values}}\longrightarrow N\times128.
$$

Repeating this for all 16 query heads gives

$$
\boxed{O\in\mathbb R^{N\times16\times128}}.
$$

Although there are only eight value heads, there are 16 output heads, because each query head applies its own attention distribution to its assigned value head.

The two matrix multiplications perform complementary transformations:

- $QK^T$ contracts the feature dimension, producing token–token relationships.
- $AV$ contracts the key-token dimension, translating those relationships into contextualised feature representations.

**Queries and keys determine how much information to retrieve from each token; values contain the information being retrieved.**

### Dimensional progression — GQA

| Operation | Output dimensions |
| --- | --- |
| Rotated query heads | $N\times 16\times 128$ |
| Rotated key heads | $N\times 8\times 128$ |
| Unrotated value heads | $N\times 8\times 128$ |
| Query–key scores per head | $N\times N$ |
| Scores across all query heads | $16\times N\times N$ |
| Causal masking and attention softmax | $16\times N\times N$ |
| Weighted value aggregation per head | $N\times 128$ |
| All attention head outputs | $N\times 16\times 128$ |

## Convert attention to logits

:::{admonition} Question
:class: question

Given that attention produces 16 output heads of dimension 128 for each token, how are these representations transformed back into the 1024-dimensional hidden representation? What subsequent transformations are performed, how is the vocabulary dimension introduced, and how are the final logits converted into a next-token probability distribution?
:::

### 3.1 Preserve head features through concatenation

For one token, suppress the token index $m$ and denote its 16 attention head outputs by

$$
o_0,o_1,\ldots,o_{15}\in\mathbb R^{128}.
$$

Concatenation places these vectors end to end:

$$
o_{\mathrm{flat}}=\begin{pmatrix}o_0\\o_1\\\vdots\\o_{15}\end{pmatrix}\in\mathbb R^{2048}.
$$

This is not elementwise addition, which would instead produce $o_0+o_1+\cdots+o_{15}\in\mathbb R^{128}$.

Concatenation preserves every feature from every head. Across all N tokens, $O\in\mathbb R^{N\times16\times128}$ is reshaped into $O^{\mathrm{flat}}\in\mathbb R^{N\times2048}$. No arithmetic has been performed at this stage.

### 3.2 Integrate heads into the residual space

The concatenated 2048-dimensional representation is transformed using a learned output projection:

$$
W_o\in\mathbb R^{1024\times2048}.
$$

For one token,

$$
y=W_oo_{\mathrm{flat}}\in\mathbb R^{1024}.
$$

**How are the independent heads actually combined?**

Partition $W_o$ into 16 consecutive groups of columns:

$$
W_o=\begin{pmatrix}W_o^{(0)}&W_o^{(1)}&\cdots&W_o^{(15)}\end{pmatrix},
$$

where $W_o^{(h)}\in\mathbb R^{1024\times128}$.

By block matrix multiplication,

$$
\begin{aligned}
y&=W_oo_{\mathrm{flat}}\\
&=\begin{pmatrix}W_o^{(0)}&\cdots&W_o^{(15)}\end{pmatrix}\begin{pmatrix}o_0\\\vdots\\o_{15}\end{pmatrix}\\
&=\sum_{h=0}^{15}W_o^{(h)}o_h.
\end{aligned}
$$

Therefore,

$$
\boxed{y=\sum_{h=0}^{15}W_o^{(h)}o_h}.
$$

The output projection is mathematically equivalent to independently transforming each 128-dimensional head into a 1024-dimensional representation and then summing the transformed representations.

**Concatenation preserves the independent head outputs; the output projection learns how to integrate them.**

Across all tokens,

$$
Y=O^{\mathrm{flat}}W_o^T\in\mathbb R^{N\times1024}.
$$

The dimensional progression is

$$
(N,16,128)\longrightarrow(N,2048)\longrightarrow(N,1024).
$$

**Why is concatenation across GPUs unnecessary?**

Consider four GPUs and three new tokens attending over seven key/value tokens, including four cached tokens. Each GPU computes four query heads and two key/value heads. Its query tensor has shape $(3,4,128)$ and its available key and value tensors each have shape $(7,2,128)$. Each query head independently produces a contextualised 128-dimensional vector for each of the three new tokens.

Flattening the four local output heads gives

$$
(3,4,128)\longrightarrow(3,512).
$$

Collectively, the four GPUs have contextualised the three new tokens across the entire 2048-dimensional attention output feature space. However, the four partitions need not be physically concatenated onto one GPU.

Let $O_r\in\mathbb R^{3\times512}$ denote the flattened attention output on rank $r$. The conceptual full output and its projection weight can be partitioned as

$$
O^{\mathrm{flat}}=\begin{pmatrix}O_0&O_1&O_2&O_3\end{pmatrix},\qquad W_o=\begin{pmatrix}W_0&W_1&W_2&W_3\end{pmatrix},
$$

where $W_r\in\mathbb R^{1024\times512}$ follows the output-by-input weight convention.

The correspondence is fixed by head ordering. Rank 0 computes heads 0–3, corresponding to input features 0–511 of the output projection; rank 1 computes heads 4–7, corresponding to features 512–1023, and so on. Each rank therefore loads the corresponding 512 columns of $W_o$.

Each GPU projects its own 512-dimensional portion into the 1024-dimensional hidden space, and all-reduce sums their contributions:

$$
\underbrace{O_0W_0^T+O_1W_1^T+O_2W_2^T+O_3W_3^T}_{(3,1024)}
=\underbrace{O^{\mathrm{flat}}W_o^T}_{(3,1024)}.
$$

This is mathematically equivalent to concatenating all 16 heads and performing the full output projection on one GPU.

**Attention is independently computable across heads; the output projection is where their contributions are combined.**

### 3.3 Transform features in an expanded space

The attention output is not immediately projected into vocabulary space. It first undergoes further transformations within the decoder layer.

Recall $X_{\mathrm{in}}\in\mathbb R^{N\times1024}$, the unnormalised residual representation entering the decoder layer in Section 1.2.

The attention output is computed from the normalised representation:

$$
Y=\operatorname{Attention}(\operatorname{RMSNorm}(X_{\mathrm{in}})).
$$

Since $X_{\mathrm{in}}$ and Y have the same dimensions, residual addition is possible:

$$
R=X_{\mathrm{in}}+Y\in\mathbb R^{N\times1024}.
$$

The residual representation is then normalised:

$$
\widehat R=\operatorname{RMSNorm}(R)\in\mathbb R^{N\times1024}.
$$

**Gated MLP**

The MLP contains three learned projection matrices:

$$
W_g,W_u\in\mathbb R^{3072\times1024},\qquad W_d\in\mathbb R^{1024\times3072}.
$$

The gate and up projections independently expand the hidden representation:

$$
\begin{aligned}
G&=\widehat RW_g^T\in\mathbb R^{N\times3072},\\
U&=\widehat RW_u^T\in\mathbb R^{N\times3072}.
\end{aligned}
$$

The up projection constructs an expanded feature representation; the gate projection constructs the corresponding feature-wise modulation values.

The gate modulates the up-projected features through SiLU and the Hadamard product:

$$
Z=\operatorname{SiLU}(G)\odot U\in\mathbb R^{N\times3072}.
$$

**Intuition:** the MLP temporarily expands the feature space from 1024 to 3072 dimensions, allowing a richer nonlinear transformation of each token's features.

The down projection integrates these transformed features back into the residual feature space:

$$
\underbrace{Z}_{N\times3072}\underbrace{W_d^\top}_{3072\times1024}=\underbrace{M}_{N\times1024}.
$$

It is called the down projection because it reduces the dimensionality of the intermediate representation back to the original hidden dimension.

Returning to 1024 dimensions enables the subsequent residual addition:

$$
X'=R+M\in\mathbb R^{N\times1024}.
$$

The entire decoder layer can therefore be expressed as

$$
R=X_{\mathrm{in}}+\operatorname{Attention}(\operatorname{RMSNorm}(X_{\mathrm{in}})),
$$

$$
\boxed{X'=R+\operatorname{MLP}(\operatorname{RMSNorm}(R))}.
$$

**Attention mixes information across tokens, whereas the MLP transforms features independently within each token.** Residual addition preserves a direct path for the existing representation rather than replacing it wholesale.

See {doc}`activation.py <activation>` and {doc}`layernorm.py <layernorm>`.

### 3.4 Refine features across decoder layers

Qwen3-0.6B contains 28 decoder layers, each with its own learned parameters.

Let $X^{(\ell)}$ denote the representation after $\ell$ decoder layers, with $X^{(0)}$ denoting the initial token embeddings.

$$
X^{(\ell+1)}=\operatorname{DecoderLayer}_{\ell}(X^{(\ell)}),\qquad \ell=0,\ldots,27.
$$

Throughout all 28 layers,

$$
X^{(\ell)}\in\mathbb R^{N\times1024}.
$$

The hidden dimension remains constant, but the information represented by its features is repeatedly contextualised and transformed.

After the final decoder layer,

$$
X_{\mathrm{final}}=\operatorname{RMSNorm}(X^{(28)})\in\mathbb R^{N\times1024}.
$$

### 3.5 Project hidden features into vocabulary scores

Qwen3-0.6B has a vocabulary dimension of $\lvert\mathcal V\rvert=151936$.

The language model head is a learned linear projection:

$$
W_{\mathrm{LM}}\in\mathbb R^{151936\times1024}.
$$

Each row of this matrix corresponds to a vocabulary entry.

For one token position $m$, let $x_m\in\mathbb R^{1024}$ be its final normalised hidden representation. Its vocabulary logits are

$$
z_m=W_{\mathrm{LM}}x_m\in\mathbb R^{151936}.
$$

Let $w\in\{0,\ldots,151935\}$ denote a vocabulary index and $u_w\in\mathbb R^{1024}$ denote the corresponding row of $W_{\mathrm{LM}}$, represented as a column vector.

The logit for vocabulary entry $w$ is

$$
\boxed{z_{m,w}=u_w^Tx_m}.
$$

Explicitly,

$$
z_{m,w}=\sum_{i=0}^{1023}W_{\mathrm{LM},w,i}x_{m,i}.
$$

The final 1024-dimensional representation is therefore dot-producted with 151,936 vocabulary-associated weight vectors, producing one scalar logit per vocabulary entry.

Across all tokens,

$$
L=X_{\mathrm{final}}W_{\mathrm{LM}}^T.
$$

The dimensional transformation is

$$
\underbrace{(N\times1024)}_{\text{Hidden representations}}\underbrace{(1024\times151936)}_{\text{LM head transposed}}\longrightarrow N\times151936.
$$

Thus,

$$
\boxed{L\in\mathbb R^{N\times151936}}.
$$

These are the **final vocabulary logits**. They are unnormalised scores, not probabilities.

**Weight tying — a shared vocabulary representation.** When weight tying is enabled, the LM head and input embedding share the same underlying weight storage, so $W_{\mathrm{LM}}=E$. Using the notation of Section 1.1, embedding retrieves the feature vector associated with token identity $t_m$:

$$
e_m=E_{t_m,:}^{T}.
$$

The output projection instead compares the final contextualised feature vector $x_m$ against every vocabulary row:

$$
z_m=Ex_m.
$$

**The same learned vocabulary vectors represent input tokens and score candidate output tokens.** Embedding maps token identity into feature space; the LM head maps contextualised features into vocabulary scores. These are complementary transformations, not mathematical inverses.

### 3.6 Convert logits into next-token probabilities

During autoregressive generation, only the logits corresponding to the last processed token are required to predict the next token:

$$
z=L_{N-1,:}\in\mathbb R^{151936}.
$$

Given a sampling temperature $T>0$, temperature scaling produces $z'_w=z_w/T$.

Softmax is then applied across the vocabulary dimension:

$$
\boxed{p_w=\frac{\exp(z_w/T)}{\sum_{r=0}^{151935}\exp(z_r/T)}}.
$$

The resulting probability vector is

$$
p\in\mathbb R^{151936},\qquad \sum_{w=0}^{151935}p_w=1.
$$

A token ID $t_N$ is then sampled from the categorical distribution:

$$
t_N\sim\operatorname{Categorical}(p).
$$

The sampled token is appended to the sequence, and autoregressive generation continues.

**Softmax is applied after the final logits have been produced.** It does not produce logits; it converts logits into probabilities.

### 3.7 Distinguish the two softmax operations

**Attention softmax**

$$
A^{(h)}_{m,n}=\frac{\exp(S^{(h)}_{m,n})}{\sum_{r=0}^{m}\exp(S^{(h)}_{m,r})},\qquad n\leq m.
$$

Normalises across accessible context positions. Determines how information from existing tokens is aggregated.

**Vocabulary softmax**

$$
p_w=\frac{\exp(z_w/T)}{\sum_{r=0}^{151935}\exp(z_r/T)}.
$$

Normalises across vocabulary entries. Determines the probability distribution from which the next token is sampled.

These are conceptual full-sequence dimensions. Nano-vLLM selects the required hidden-state rows before vocabulary projection to avoid computing unnecessary logits. FlashAttention avoids materialising the full attention score matrices; during cached decoding the query length is typically one, while keys span the available context.

**The complete transformation is from independent token features, to relationships between tokens, to contextualised features, and finally to a probability distribution over possible next tokens.**

### Dimensional progression — attention outputs to next token

| Operation | Output dimensions |
| --- | --- |
| Attention head outputs | $N\times 16\times 128$ |
| Concatenation | $N\times 2048$ |
| Output projection | $N\times 1024$ |
| Residual addition and RMSNorm | $N\times 1024$ |
| Gate and up projections | $N\times 3072$ each |
| SiLU and elementwise gating | $N\times 3072$ |
| MLP down projection | $N\times 1024$ |
| Residual addition | $N\times 1024$ |
| Remaining decoder layers and final RMSNorm | $N\times 1024$ |
| Vocabulary projection (conceptual, all tokens) | $N\times 151936$ |
| Last-token logits | $151936$ |
| Temperature scaling and vocabulary softmax | $151936$ |
| Sampling | One token ID |

## Source code and implementation

[Complete source file](https://github.com/GeeeekExplorer/nano-vllm/blob/main/nanovllm/models/qwen3.py). The first section constructs the model and loads its weights. The excerpts after it follow the three mathematical questions in computational order, rather than the order of class definitions. Dimensions assume one GPU unless four are mentioned. In this half, $N$ counts only the token rows processed in the current forward pass, added up across the sequences in the batch. Sections 2.2–2.4 use $N_q$ and $N_k$ for one sequence, where the new and cached tokens differ.

### Complete source code

```python
import torch
from torch import nn
import torch.distributed as dist
from transformers import Qwen3Config

from nanovllm.layers.activation import SiluAndMul
from nanovllm.layers.attention import Attention
from nanovllm.layers.layernorm import RMSNorm
from nanovllm.layers.linear import QKVParallelLinear, MergedColumnParallelLinear, RowParallelLinear
from nanovllm.layers.rotary_embedding import get_rope
from nanovllm.layers.embed_head import VocabParallelEmbedding, ParallelLMHead

class Qwen3Attention(nn.Module):

    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        num_kv_heads: int,
        max_position: int = 4096 * 32,
        head_dim: int | None = None,
        rms_norm_eps: float = 1e-06,
        qkv_bias: bool = False,
        rope_theta: float = 10000,
        rope_scaling: dict | None = None,
    ) -> None:
        super().__init__()
        tp_size = dist.get_world_size()
        self.total_num_heads = num_heads
        assert self.total_num_heads % tp_size == 0
        self.num_heads = self.total_num_heads // tp_size
        self.total_num_kv_heads = num_kv_heads
        assert self.total_num_kv_heads % tp_size == 0
        self.num_kv_heads = self.total_num_kv_heads // tp_size
        self.head_dim = head_dim or hidden_size // self.total_num_heads
        self.q_size = self.num_heads * self.head_dim
        self.kv_size = self.num_kv_heads * self.head_dim
        self.scaling = self.head_dim ** -0.5
        self.qkv_bias = qkv_bias

        self.qkv_proj = QKVParallelLinear(
            hidden_size,
            self.head_dim,
            self.total_num_heads,
            self.total_num_kv_heads,
            bias=qkv_bias,
        )
        self.o_proj = RowParallelLinear(
            self.total_num_heads * self.head_dim,
            hidden_size,
            bias=False,
        )
        if isinstance(rope_scaling, dict):
            rope_theta = rope_scaling.get("rope_theta", rope_theta)
        self.rotary_emb = get_rope(
            self.head_dim,
            rotary_dim=self.head_dim,
            max_position=max_position,
            base=rope_theta,
        )
        self.attn = Attention(
            self.num_heads,
            self.head_dim,
            self.scaling,
            self.num_kv_heads,
        )
        if not self.qkv_bias:
            self.q_norm = RMSNorm(self.head_dim, eps=rms_norm_eps)
            self.k_norm = RMSNorm(self.head_dim, eps=rms_norm_eps)

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
    ) -> torch.Tensor:
        qkv = self.qkv_proj(hidden_states)
        q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
        q = q.view(-1, self.num_heads, self.head_dim)
        k = k.view(-1, self.num_kv_heads, self.head_dim)
        v = v.view(-1, self.num_kv_heads, self.head_dim)
        if not self.qkv_bias:
            q = self.q_norm(q)
            k = self.k_norm(k)
        q, k = self.rotary_emb(positions, q, k)
        o = self.attn(q, k, v)
        output = self.o_proj(o.flatten(1, -1))
        return output

class Qwen3MLP(nn.Module):

    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        hidden_act: str,
    ) -> None:
        super().__init__()
        self.gate_up_proj = MergedColumnParallelLinear(
            hidden_size,
            [intermediate_size] * 2,
            bias=False,
        )
        self.down_proj = RowParallelLinear(
            intermediate_size,
            hidden_size,
            bias=False,
        )
        assert hidden_act == "silu"
        self.act_fn = SiluAndMul()

    def forward(self, x):
        gate_up = self.gate_up_proj(x)
        x = self.act_fn(gate_up)
        x = self.down_proj(x)
        return x

class Qwen3DecoderLayer(nn.Module):

    def __init__(
        self,
        config: Qwen3Config,
    ) -> None:
        super().__init__()
        self.self_attn = Qwen3Attention(
            hidden_size=config.hidden_size,
            num_heads=config.num_attention_heads,
            num_kv_heads=config.num_key_value_heads,
            max_position=config.max_position_embeddings,
            rms_norm_eps=config.rms_norm_eps,
            qkv_bias=getattr(config, 'attention_bias', True),
            head_dim=getattr(config, 'head_dim', None),
            rope_theta=getattr(config, "rope_theta", 1000000),
            rope_scaling=getattr(config, "rope_scaling", None),
        )
        self.mlp = Qwen3MLP(
            hidden_size=config.hidden_size,
            intermediate_size=config.intermediate_size,
            hidden_act=config.hidden_act,
        )
        self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        residual: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if residual is None:
            hidden_states, residual = self.input_layernorm(hidden_states), hidden_states
        else:
            hidden_states, residual = self.input_layernorm(hidden_states, residual)
        hidden_states = self.self_attn(positions, hidden_states)
        hidden_states, residual = self.post_attention_layernorm(hidden_states, residual)
        hidden_states = self.mlp(hidden_states)
        return hidden_states, residual

class Qwen3Model(nn.Module):

    def __init__(
        self,
        config: Qwen3Config,
    ) -> None:
        super().__init__()
        self.embed_tokens = VocabParallelEmbedding(config.vocab_size, config.hidden_size)
        self.layers = nn.ModuleList([Qwen3DecoderLayer(config) for _ in range(config.num_hidden_layers)])
        self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
    ) -> torch.Tensor:
        hidden_states = self.embed_tokens(input_ids)
        residual = None
        for layer in self.layers:
            hidden_states, residual = layer(positions, hidden_states, residual)
        hidden_states, _ = self.norm(hidden_states, residual)
        return hidden_states

class Qwen3ForCausalLM(nn.Module):
    packed_modules_mapping = {
        "q_proj": ("qkv_proj", "q"),
        "k_proj": ("qkv_proj", "k"),
        "v_proj": ("qkv_proj", "v"),
        "gate_proj": ("gate_up_proj", 0),
        "up_proj": ("gate_up_proj", 1),
    }

    def __init__(
        self,
        config: Qwen3Config
    ) -> None:
        super().__init__()
        self.model = Qwen3Model(config)
        self.lm_head = ParallelLMHead(config.vocab_size, config.hidden_size)
        if config.tie_word_embeddings:
            self.lm_head.weight.data = self.model.embed_tokens.weight.data

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
    ) -> torch.Tensor:
        return self.model(input_ids, positions)

    def compute_logits(
        self,
        hidden_states: torch.Tensor,
    ) -> torch.Tensor:
        return self.lm_head(hidden_states)

```

### Trace model construction from the LLM entry point

:::{admonition} Question
:class: question

How does `llm = LLM(model_path, tensor_parallel_size=4)` reach `load_model` when the call never mentions `ModelRunner`?
:::

Starting from the inference script, follow these excerpts from `llm.py`, `llm_engine.py` and `model_runner.py`. Each comes from a separate file, with unrelated setup omitted.

```python
llm = LLM(model_path, tensor_parallel_size=4)
```

```python
class LLM(LLMEngine):
    pass
```

Inside the inherited engine constructor, `self` is the new `LLM` instance and `model` is the path supplied by the caller.

```python
# LLMEngine.__init__()

config = Config(model, **config_kwargs)
self.model_runner = ModelRunner(config, 0, self.events)
```

Inside the runner’s constructor, `self` now refers to the new `ModelRunner` instance.

```python
# ModelRunner.__init__()

hf_config = config.hf_config
self.model = Qwen3ForCausalLM(hf_config)
load_model(self.model, config.model)
```

**Inheritance.** `LLM` is a class defined when Python executes `llm.py`, normally during import. Calling `LLM(model_path, tensor_parallel_size=4)` creates an instance and runs the inherited `LLMEngine.__init__()`. The instance already exists as `self` inside the constructor, while the external assignment to `llm` awaits its completion.

**Nested construction.** The engine passes the path to `Config` as its first argument and `tensor_parallel_size=4` through `**config_kwargs`. It starts worker processes for ranks 1 to 3. The excerpt follows the runner on rank 0. Python evaluates the right-hand side of `self.model_runner = ModelRunner(...)` first. The new runner receives its own `self` and constructs the entire Qwen model using `config.hf_config`. Once the Qwen constructor returns, the runner attaches the completed model as `self.model` and calls `load_model` with that model and the checkpoint path `config.model`.

**By the time `load_model` runs, the Qwen model and all of its parameters have been constructed.** The enclosing `ModelRunner` and `LLM` constructors are still executing. After both complete, the very same Qwen instance can be reached as `llm.model_runner.model`. Within `load_model(model, path)`, the local argument `model` already refers directly to that instance.

#### Trace the construction of a named parameter

Starting from the `Qwen3ForCausalLM` instance received as `model`, we can follow its child attributes down to a particular parameter.

How does a name like `model.layers.0.mlp.gate_up_proj.weight` arise? Follow the assignments down to the weight allocated in `linear.py`. Each excerpt comes from a separate constructor. After each assignment, follow the path from the completed model to the newly constructed object.

```python
# Qwen3ForCausalLM.__init__()

self.model = Qwen3Model(config)
```

The inner `Qwen3Model` is accessible as `model.model`.

```python
# Qwen3Model.__init__()

self.layers = nn.ModuleList([
    Qwen3DecoderLayer(config) for _ in range(config.num_hidden_layers)
])
```

The first of the 28 decoder layers is `model.model.layers[0]`.

```python
# Qwen3DecoderLayer.__init__()

self.mlp = Qwen3MLP(
    hidden_size=config.hidden_size,
    intermediate_size=config.intermediate_size,
    hidden_act=config.hidden_act,
)
```

Its MLP is `model.model.layers[0].mlp`.

```python
# Qwen3MLP.__init__()

self.gate_up_proj = MergedColumnParallelLinear(
    hidden_size,
    [intermediate_size] * 2,
    bias=False,
)
```

The resulting projection is `model.model.layers[0].mlp.gate_up_proj`. The inherited constructor now initialises this same `MergedColumnParallelLinear` instance.

```python
# LinearBase.__init__()

self.weight = nn.Parameter(torch.empty(output_size, input_size))
```

The parameter is accessible as `model.model.layers[0].mlp.gate_up_proj.weight`.

In `model.model`, the first `model` is the loader’s local variable. The second is the child module registered by `self.model = Qwen3Model(config)`. PyTorch registers each child module and parameter under its attribute name. `ModuleList` registers the first decoder layer under the string `"0"`, which explains why `layers[0]` appears as `layers.0` in the path.

Joining those registered names below the root gives the name that `model.get_parameter` accepts.

```text
model.layers.0.mlp.gate_up_proj.weight
```

Each child constructor receives its own instance as `self`. Once `Qwen3MLP` constructs `gate_up_proj`, the inherited constructors all work on that one layer. This is why `ColumnParallelLinear` and `LinearBase` contribute no extra components to the path.

The attention module constructs its packed projection in the same way.

The corresponding attention projection is `model.model.layers[0].self_attn.qkv_proj`.

Every other module is placed in the same way. Each GPU builds this complete tree:

```text
model                                  Qwen3ForCausalLM
├── model                              Qwen3Model
│   ├── embed_tokens                   VocabParallelEmbedding
│   ├── layers.0 to layers.27          Qwen3DecoderLayer
│   │   ├── self_attn                  Qwen3Attention
│   │   │   ├── qkv_proj               QKVParallelLinear
│   │   │   ├── o_proj                 RowParallelLinear
│   │   │   ├── rotary_emb             RotaryEmbedding
│   │   │   ├── attn                   Attention
│   │   │   └── q_norm, k_norm         RMSNorm
│   │   ├── mlp                        Qwen3MLP
│   │   │   ├── gate_up_proj           MergedColumnParallelLinear
│   │   │   ├── down_proj              RowParallelLinear
│   │   │   └── act_fn                 SiluAndMul
│   │   ├── input_layernorm            RMSNorm
│   │   └── post_attention_layernorm   RMSNorm
│   └── norm                           RMSNorm
└── lm_head                            ParallelLMHead
```

The tree is the same on every GPU, but the partitioned weights hold only that GPU's share:

| Weight | One GPU | Each of four GPUs |
| --- | --- | --- |
| `embed_tokens`, `lm_head` | $(151936,1024)$ | $(37984,1024)$ |
| `qkv_proj` | $(4096,1024)$ | $(1024,1024)$ |
| `o_proj` | $(1024,2048)$ | $(1024,512)$ |
| `gate_up_proj` | $(6144,1024)$ | $(1536,1024)$ |
| `down_proj` | $(1024,3072)$ | $(1024,768)$ |
| `q_norm`, `k_norm` | $(128,)$ | $(128,)$ |
| Other norms | $(1024,)$ | $(1024,)$ |

The norm weights are not divided, because each GPU keeps complete heads of 128 features and the complete 1024-dimensional hidden representation.

#### Checkpoint parameter mapping

```python
packed_modules_mapping = {
    "q_proj": ("qkv_proj", "q"),
    "k_proj": ("qkv_proj", "k"),
    "v_proj": ("qkv_proj", "v"),
    "gate_proj": ("gate_up_proj", 0),
    "up_proj": ("gate_up_proj", 1),
}
```

This mapping identifies the destination packed parameter and shard identifier for each separate checkpoint projection. It is used during weight loading, not during the forward computation.

**Why does Qwen3 need a mapping at all?** The checkpoint stores the query, key and value projections as three weights. This model packs them into one, so that a single multiplication computes all three. It has no parameter called `q_proj.weight` for the checkpoint values to go to. The gate and up projections have the same problem. In every layer, five saved weights therefore become two packed ones.

Follow `q_proj` in the first decoder layer on rank 2 of four.

```python
# load_model() — one iteration, with the names filled in
weight_name = "model.layers.0.self_attn.q_proj.weight"
v, shard_id = packed_modules_mapping["q_proj"]  # ("qkv_proj", "q")
param_name = weight_name.replace("q_proj", v)
# "model.layers.0.self_attn.qkv_proj.weight"

param = model.get_parameter(param_name)  # local weight, (1024, 1024)
weight_loader = getattr(param, "weight_loader")
weight_loader(param, f.get_tensor(weight_name), shard_id)
# reads rows [1024, 1536) of the (2048, 1024) checkpoint weight
# writes rows [0, 512) of the local weight
```

The mapped name leads to the packed parameter. The identifier `"q"` then tells its loading method which rows to fill. The key and value names lead to the same parameter with different identifiers:

| Checkpoint name | Identifier | Local rows on each of four GPUs | Used as |
| --- | --- | --- | --- |
| `q_proj` | `"q"` | $[0,512)$ | Four query heads |
| `k_proj` | `"k"` | $[512,768)$ | Two key heads |
| `v_proj` | `"v"` | $[768,1024)$ | Two value heads |

`gate_proj` and `up_proj` share `gate_up_proj` in the same way, with identifiers 0 and 1. {doc}`linear.py <linear>` derives the row ranges. {doc}`loader.py <loader>` explains how the call reaches the right method.

**Loading happens once.** After `load_model` returns, every forward pass reuses these weights. Only the KV cache is written during inference.

### Construct attention heads

:::{admonition} Question
:class: question

Given that each token is initially represented by a 1024-dimensional hidden vector, how are the query, key and value representations constructed? How are their projected features assigned to individual attention heads, and how does this enable different heads to specialise in retrieving different information?
:::

#### Enter the model from the runner

Follow the first prefill pass over the two prompts from {doc}`embed_head.py <embed_head>`. Prompt A supplies two tokens and prompt B supplies three, with nothing cached yet. The runner joins them into two tensors of shape $(5,)$:

```python
# input_ids     [37983, 37984, 37986, 75970, 113957]
# positions     [    0,     1,     0,     1,      2]
```

Although prefill and decode construct `input_ids` and `positions` differently, both pass these tensors to `run_model()`.

During prefill, and during decode when `enforce_eager=True`, the model executes its PyTorch operations directly rather than replaying a captured CUDA graph.

`run_model()` first computes the contextualised hidden states and then passes them to the LM head to compute vocabulary logits.

```python
# ModelRunner.run_model — eager branch
return self.model.compute_logits(self.model(input_ids, positions))

# Equivalent expansion
hidden_states = self.model(input_ids, positions)
logits = self.model.compute_logits(hidden_states)
return logits
```

Both `self.model(input_ids, positions)` and `self.model.compute_logits(hidden_states)` operate on the same `Qwen3ForCausalLM` instance, accessible through `llm.model_runner.model`.

The first expression invokes the inherited `nn.Module.__call__()` method, which dispatches execution to `Qwen3ForCausalLM.forward()`.

Follow the inner call through `qwen3.py`. The comments identify which object supplies `self` on rank 0.

```python
class Qwen3ForCausalLM(nn.Module):
    # self is llm.model_runner.model
    def forward(self, input_ids, positions):
        return self.model(input_ids, positions)  # Qwen3Model.forward

class Qwen3Model(nn.Module):
    # self is llm.model_runner.model.model
    def forward(self, input_ids, positions):
        hidden_states = self.embed_tokens(input_ids)
        ...  # The decoder continues here after the lookup.
```

Inside `ModelRunner`, `self.model` refers to the `Qwen3ForCausalLM` instance. Inside `Qwen3ForCausalLM.forward()`, however, `self.model` refers to the `Qwen3Model` instance stored within it.

This is an example of **composition**: one object contains another object as an attribute. As execution enters the forward method of each successive module, `self` refers to the instance of that module.

#### 1.1 Embed token identities as learned features

```python
self.embed_tokens = VocabParallelEmbedding(config.vocab_size, config.hidden_size)
```

In `Qwen3Model.__init__`, the embedding module establishes the vocabulary and hidden dimensions: 151936 and 1024. In `Qwen3Model.forward`:

```python
hidden_states = self.embed_tokens(input_ids)
residual = None
```

Although `self.embed_tokens(input_ids)` resembles a constructor call, `self.embed_tokens` already refers to an instance of `VocabParallelEmbedding`, constructed in `Qwen3Model.__init__()`. Since this class inherits from `nn.Module`, Python invokes the inherited `nn.Module.__call__()` method, which internally invokes the `forward()` method defined in `VocabParallelEmbedding`.

Conceptually, the execution chain is:

```text
self.embed_tokens(input_ids)
    ↓
nn.Module.__call__(self.embed_tokens, input_ids)
    ↓
VocabParallelEmbedding.forward(self.embed_tokens, input_ids)
```

The resulting embedding tensor is assigned to `hidden_states`. No new embedding instance is constructed.

**How does `__call__()` know which `forward()` method to invoke?**

The inherited `__call__()` method, in simplified form, behaves as follows:

```python
class Module:
    def __call__(self, *args, **kwargs):
        return self.forward(*args, **kwargs)
```

The crucial detail is what `self` refers to inside `__call__()`.

It refers to the `VocabParallelEmbedding` instance, not the enclosing `Qwen3Model` instance. Consequently, Python resolves `self.forward` to the `forward()` method defined in `VocabParallelEmbedding`.

The arguments are simply passed through.

```python
self.embed_tokens(input_ids, ...)
```

Effectively becomes:

```python
self.embed_tokens.forward(input_ids, ...)
```

Here, `...` represents hypothetical additional arguments, provided the corresponding `forward()` method accepts them. The actual PyTorch call machinery also handles hooks and other bookkeeping.

Python does not associate the attribute name `embed_tokens` with any particular class or `forward()` method. It is the object stored in the attribute at runtime that determines what gets executed.

This mechanism applies to all subsequent `nn.Module` instance calls throughout the model.

`input_ids` has shape $(N,)$. The embedding lookup returns `hidden_states` of shape $(N,1024)$. The separate `positions` tensor contains the absolute token positions used by RoPE. Setting `residual = None` identifies the first decoder layer, where the residual stream is initialised from the embeddings.

```python
# Qwen3Model.forward — continuing after the embedding lookup
residual = None
for layer in self.layers:
    hidden_states, residual = layer(positions, hidden_states, residual)
hidden_states, _ = self.norm(hidden_states, residual)
return hidden_states
```

Each call to `layer(positions, hidden_states, residual)` invokes `Qwen3DecoderLayer.forward()`, passing both the hidden-state tensor and the original `positions` tensor constructed by `prepare_prefill()`.

#### Trace the implicit forward calls inside one decoder layer

Follow the calls within `layer(positions, hidden_states, residual)`. The comments identify the `forward()` implementation PyTorch selects for each projection and attention operation. Tensor reshaping is abbreviated.

```python
# Qwen3DecoderLayer.forward
if residual is None:
    hidden_states, residual = self.input_layernorm(hidden_states), hidden_states
else:
    hidden_states, residual = self.input_layernorm(hidden_states, residual)
hidden_states = self.self_attn(positions, hidden_states)
hidden_states, residual = self.post_attention_layernorm(hidden_states, residual)
hidden_states = self.mlp(hidden_states)
return hidden_states, residual
```

Both normalisation calls enter `RMSNorm.forward()`. Between them, `self.self_attn(...)` enters `Qwen3Attention.forward()`. The decoder waits for this call to return before it continues to the second normalisation.

```python
# Qwen3Attention.forward
qkv = self.qkv_proj(hidden_states)  # ColumnParallelLinear.forward
q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
# ... reshape q, k and v into heads
if not self.qkv_bias:
    q = self.q_norm(q)             # RMSNorm.forward
    k = self.k_norm(k)             # RMSNorm.forward
q, k = self.rotary_emb(positions, q, k)  # RotaryEmbedding.forward
o = self.attn(q, k, v)                   # Attention.forward
output = self.o_proj(o.flatten(1, -1))   # RowParallelLinear.forward
return output
```

Within the attention module, `self.rotary_emb(positions, q, k)` uses the sequence-relative positions to select the RoPE coefficients applied to the query and key vectors.

Recall that prompt A contains two tokens and prompt B begins with token 37986. After concatenation, token 37986 occupies row 2 of the hidden-state matrix, but RoPE uses position 0 because it is the first token within prompt B.

The decoder then calls `self.mlp(hidden_states)`, entering `Qwen3MLP.forward()`.

```python
# Qwen3MLP.forward
gate_up = self.gate_up_proj(x)  # ColumnParallelLinear.forward
x = self.act_fn(gate_up)        # SiluAndMul.forward
x = self.down_proj(x)           # RowParallelLinear.forward
return x
```

The two packed projections illustrate the distinction from {doc}`linear.py <linear>`. `self.qkv_proj` is a `QKVParallelLinear` and `self.gate_up_proj` is a `MergedColumnParallelLinear`. Both override `weight_loader()` for their own packing rules and inherit `forward()` from `ColumnParallelLinear`. The decoder returns the MLP output and residual to the loop in `Qwen3Model.forward()`.

#### 1.2 Construct query, key and value representations

`Qwen3DecoderLayer.__init__` passes the architectural parameters from `config` to `Qwen3Attention`. In its constructor:

```python
tp_size = dist.get_world_size()
self.total_num_heads = num_heads
assert self.total_num_heads % tp_size == 0
self.num_heads = self.total_num_heads // tp_size
self.total_num_kv_heads = num_kv_heads
assert self.total_num_kv_heads % tp_size == 0
self.num_kv_heads = self.total_num_kv_heads // tp_size
self.head_dim = head_dim or hidden_size // self.total_num_heads
self.q_size = self.num_heads * self.head_dim
self.kv_size = self.num_kv_heads * self.head_dim
self.scaling = self.head_dim ** -0.5
self.qkv_bias = qkv_bias
```

`tp_size` is the tensor-parallel world size P. The assertions require the global query and KV head counts to be divisible by P. At P=1, `num_heads=16`, `num_kv_heads=8` and `head_dim=128`. The explicit configured head dimension takes precedence over the fallback `hidden_size // total_num_heads`, which would otherwise give 64. Thus `q_size=2048`, `kv_size=1024` and `scaling` is $1/\sqrt{128}$.

```python
self.qkv_proj = QKVParallelLinear(
    hidden_size,
    self.head_dim,
    self.total_num_heads,
    self.total_num_kv_heads,
    bias=qkv_bias,
)
```

This creates the packed projection $W_{\mathrm{qkv}}$ from Section 1.2. At P=1 its weight shape is $(4096,1024)$. The decoder applies input RMSNorm before invoking attention (the residual handling is explained in step 3.3). Inside `Qwen3Attention.forward`:

```python
qkv = self.qkv_proj(hidden_states)
q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
```

The first line maps $(N,1024)$ to $(N,4096)$. The second splits the final axis into consecutive ranges of lengths 2048, 1024 and 1024. All three projections receive the same normalised hidden representation.

On four GPUs, `num_heads=4` and `num_kv_heads=2`. The packed weight has shape $(1024,1024)$ and the split lengths are 512, 256 and 256. These are the same row ranges that `q_proj`, `k_proj` and `v_proj` filled when the checkpoint was loaded. For the five-token batch, each GPU turns $(5,1024)$ into queries of shape $(5,512)$ and keys and values of shape $(5,256)$ each.

#### 1.3 Partition projected features into heads

```python
q = q.view(-1, self.num_heads, self.head_dim)
k = k.view(-1, self.num_kv_heads, self.head_dim)
v = v.view(-1, self.num_kv_heads, self.head_dim)
```

`view` introduces the head axis; `-1` infers N from the number of elements. The shapes become $(N,16,128)$, $(N,8,128)$ and $(N,8,128)$. The coordinate assignment is exactly $Q_{m,h,i}^{\mathrm{proj}}=Q_{m,128h+i}^{\mathrm{flat}}$. No features are sorted, summed or discarded. At P ranks the local head counts are $16/P$ and $8/P$.

#### 1.4 Encode relative positions within heads

The constructor creates the rotary module and, in the bias-free path, two head-normalisation modules:

```python
if isinstance(rope_scaling, dict):
    rope_theta = rope_scaling.get("rope_theta", rope_theta)
self.rotary_emb = get_rope(
    self.head_dim,
    rotary_dim=self.head_dim,
    max_position=max_position,
    base=rope_theta,
)
```

`rotary_dim=self.head_dim` specifies full-head rotation. The configured maximum position and rotary base determine the coefficient cache. The dictionary override, if present, supplies a different base.

```python
if not self.qkv_bias:
    self.q_norm = RMSNorm(self.head_dim, eps=rms_norm_eps)
    self.k_norm = RMSNorm(self.head_dim, eps=rms_norm_eps)
```

In the forward pass:

```python
if not self.qkv_bias:
    q = self.q_norm(q)
    k = self.k_norm(k)
q, k = self.rotary_emb(positions, q, k)
```

For Qwen3-0.6B the bias-free branch normalises each 128-feature query and key vector. RoPE then selects coefficients using `positions` and rotates the split-half pairs within each head. Neither operation changes the shapes. V bypasses both operations. The resulting `q`, `k`, `v` are the inputs to the next step.

### Compute attention

:::{admonition} Question
:class: question

Given that Qwen3-0.6B has 16 query heads and eight key and value heads, each of dimension 128, how are the heads matched, how are query–key dot products computed, and how are the resulting attention weights used to retrieve information from the prompt and completion?
:::

#### 2.1 Share key and value heads

```python
self.attn = Attention(
    self.num_heads,
    self.head_dim,
    self.scaling,
    self.num_kv_heads,
)
```

The constructor supplies the local query head count, head dimension, scaling factor and local KV head count. At P=1 these are 16, 128, $1/\sqrt{128}$ and 8. The attention backend uses the head-count ratio to associate each pair of query heads with one KV head.

On four GPUs they are 4, 128, $1/\sqrt{128}$ and 2. Each GPU holds complete pairs of query heads together with the KV head that each pair shares, so attention needs nothing from the other GPUs.

#### 2.2–2.4 Contract features, normalise scores and retrieve contextualised features

```python
o = self.attn(q, k, v)
```

This single call encapsulates all three mathematical operations: scaled query–key dot products, causal softmax and weighted value aggregation. Conceptually, the score and weight tensors have shape $(16,N,N)$ for a single full sequence, and the result `o` has shape $(N,16,128)$.

**What if some of the keys are already cached?** The shape $(16,N,N)$ assumes that every token of the sequence is processed together, as in the mathematical half. The code processes only the tokens scheduled for this pass. For one sequence, let $N_q$ be the number of new tokens and $N_k$ the number of keys and values available to them, including the cached ones.

For one query head and its corresponding KV head,

$$
Q\in\mathbb R^{N_q\times128},\qquad K,V\in\mathbb R^{N_k\times128}.
$$

The two matrix multiplications become

$$
\underbrace{(N_q\times128)}_{Q}\underbrace{(128\times N_k)}_{K^\top}\longrightarrow N_q\times N_k
$$

$$
\underbrace{(N_q\times N_k)}_{A}\underbrace{(N_k\times128)}_{V}\longrightarrow N_q\times128.
$$

Each new query supplies one row of scores and each available key supplies one column. When nothing is cached, $N_q=N_k=N$ and the matrix is square again.

Take a sequence of five tokens with two already cached. The three new queries occupy positions 2, 3 and 4. An asterisk marks a score that the causal mask keeps:

$$
\begin{pmatrix}
*&*&*&-\infty&-\infty\\
*&*&*&*&-\infty\\
*&*&*&*&*
\end{pmatrix}
$$

The first new query can already use three keys, because both cached tokens come before it.

nano-vLLM reuses a cached prefix in whole blocks of 256 tokens, so a real case is larger. In {doc}`attention.py <attention>`, prompt B grows to 259 tokens, with its first 256 cached:

| Pass over prompt B | $N_q$ | $N_k$ | Scores per head |
| --- | --- | --- | --- |
| Full prefill, nothing cached | 259 | 259 | $259\times259$ |
| Prefill with 256 tokens cached | 3 | 259 | $3\times259$ |
| First decode | 1 | 260 | $1\times260$ |
| Second decode | 1 | 261 | $1\times261$ |

**The cache reduces the number of queries, not the context they can see.**

**Where do the cached rows come back in?** Not in `qwen3.py`. With 256 tokens cached, `self.qkv_proj` receives only three hidden-state rows for B, so `k` and `v` also reach `self.attn` with three rows each. `Attention.forward()` first writes those three rows to the cache. The kernel then reads all 259 rows from the cache. Attention returns one row per query, so the rest of the layer still processes three rows for B.

The operations are not separately implemented in `qwen3.py`. The imported `Attention` module handles KV-cache storage and dispatches to the appropriate FlashAttention prefill or decode path. FlashAttention does not materialise the conceptual full score matrix. During cached decoding, each sequence typically contributes one query token while its keys and values span its cached context. See {doc}`attention.py <attention>` for the actual kernel interfaces and cache layout.

### Convert attention to logits

:::{admonition} Question
:class: question

Given that attention produces 16 output heads of dimension 128 for each token, how are these representations transformed back into the 1024-dimensional hidden representation? What subsequent transformations are performed, how is the vocabulary dimension introduced, and how are the final logits converted into a next-token probability distribution?
:::

#### 3.1 Preserve head features through concatenation

```python
output = self.o_proj(o.flatten(1, -1))
```

`o.flatten(1, -1)` merges the head and head-feature axes while retaining the token axis: $(N,16,128)\rightarrow(N,2048)$. It performs no summation.

During decode, attention adds an axis of length one for the single query, so `o` has shape $(N,1,16,128)$. The same `flatten(1, -1)` merges that axis too and returns $(N,2048)$.

#### 3.2 Integrate heads into the residual space

The projection used by the preceding line is constructed as follows:

```python
self.o_proj = RowParallelLinear(
    self.total_num_heads * self.head_dim,
    hidden_size,
    bias=False,
)
```

At P=1 the weight has shape $(1024,2048)$ and `self.o_proj` returns $(N,1024)$, implementing the head integration derived in Section 3.2. At P=4, `o.flatten(1, -1)` concatenates only the four local heads, giving $(N,512)$. The local stored weight has shape $(1024,512)$ and contains the columns corresponding to those heads. The row-parallel forward method projects the local features to $(N,1024)$ and sums the four partial outputs using `all_reduce`. Every rank receives the complete attention contribution without gathering the 2048-dimensional attention features first. `return output` passes the result back to the decoder layer.

#### 3.3 Transform features in an expanded space

The decoder constructor creates two hidden-width RMSNorm modules and a gated MLP:

```python
self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
self.post_attention_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
```

The decoder forward pass maintains two tensors, each of shape $(N,1024)$ once initialised:

```python
if residual is None:
    hidden_states, residual = self.input_layernorm(hidden_states), hidden_states
else:
    hidden_states, residual = self.input_layernorm(hidden_states, residual)
hidden_states = self.self_attn(positions, hidden_states)
hidden_states, residual = self.post_attention_layernorm(hidden_states, residual)
hidden_states = self.mlp(hidden_states)
return hidden_states, residual
```

In the first branch, the original embeddings become `residual` and their normalised version becomes `hidden_states`. In later layers the two-argument RMSNorm first adds the previous MLP output to the residual, then returns the normalised sum and the unnormalised sum.

`self.self_attn` replaces `hidden_states` with the attention output Y. `post_attention_layernorm` adds Y to the residual and returns both the normalised result $\widehat R$ and the accumulated residual R from Section 3.3.

The MLP constructor establishes the packed gate/up and down projections:

```python
self.gate_up_proj = MergedColumnParallelLinear(
    hidden_size,
    [intermediate_size] * 2,
    bias=False,
)
self.down_proj = RowParallelLinear(
    intermediate_size,
    hidden_size,
    bias=False,
)
assert hidden_act == "silu"
self.act_fn = SiluAndMul()
```

The two intermediate projections each have width 3072; the packed output has width 6144. The assertion ensures that the configured activation matches the implemented SiLU gate.

```python
gate_up = self.gate_up_proj(x)
x = self.act_fn(gate_up)
x = self.down_proj(x)
return x
```

At $P=1$, the first line maps $(N,1024)$ to $(N,6144)$. `act_fn` splits the packed features into gate and up tensors, computes $\operatorname{SiLU}(G)\odot U$ and returns $(N,3072)$. `down_proj` maps back to $(N,1024)$.

Down projection describes the mathematical purpose of the transformation, whereas row-parallel describes how its computation is distributed across GPUs. For $P$ ranks, the packed and activated feature widths are $6144/P$ and $3072/P$ respectively; the down projection reconstructs the complete hidden representation through all-reduce. See {doc}`linear.py <linear>`.

The decoder returns the MLP output M separately from R. It does not explicitly compute $R+M$ at the end of the layer: the next layer's input RMSNorm performs that deferred addition.

#### 3.4 Refine features across decoder layers

```python
self.layers = nn.ModuleList([Qwen3DecoderLayer(config) for _ in range(config.num_hidden_layers)])
self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
```

`ModuleList` registers 28 distinct decoder modules, each with its own parameters. The model forward pass iterates over them:

```python
for layer in self.layers:
    hidden_states, residual = layer(positions, hidden_states, residual)
hidden_states, _ = self.norm(hidden_states, residual)
return hidden_states
```

Each iteration passes the MLP output and accumulated residual into the next layer. The final two-argument `self.norm` completes the last deferred residual addition and normalises the result. The returned tensor is $X_{\mathrm{final}}$, of shape $(N,1024)$.

`Qwen3Model.forward()` returns this matrix through `Qwen3ForCausalLM.forward()` to `ModelRunner.run_model()`.

#### 3.5 Project hidden features into vocabulary scores

```python
self.model = Qwen3Model(config)
self.lm_head = ParallelLMHead(config.vocab_size, config.hidden_size)
if config.tie_word_embeddings:
    self.lm_head.weight.data = self.model.embed_tokens.weight.data
```

`Qwen3ForCausalLM` wraps the decoder model and creates the vocabulary projection. At P=1 the LM-head weight has shape $(151936,1024)$. When weight tying is enabled, the LM head and input embedding weights share storage.

```python
def forward(
    self,
    input_ids: torch.Tensor,
    positions: torch.Tensor,
) -> torch.Tensor:
    return self.model(input_ids, positions)

def compute_logits(
    self,
    hidden_states: torch.Tensor,
) -> torch.Tensor:
    return self.lm_head(hidden_states)
```

`forward` returns final hidden states, not logits. `compute_logits` invokes the vocabulary projection separately. The LM-head implementation selects the required hidden-state rows during prefill, before multiplying by the vocabulary weights. For one sequence requiring one prediction, the resulting logits have shape $(1,151936)$ rather than $(N,151936)$.

For the five-token batch, the LM head keeps rows 1 and 4, the last token of each prompt. One GPU returns logits of shape $(2,151936)$. On four GPUs, each GPU computes $(2,37984)$ and rank 0 gathers the complete $(2,151936)$.

The returned logits are passed to the separate sampler; vocabulary softmax and token sampling are outside this file.

### Dimensional progression — one pass through the code

The table follows the five-token batch through the first decoder layer and out to the logits.

| Operation | One GPU | Each of four GPUs |
| --- | --- | --- |
| `input_ids` | $(5,)$ | $(5,)$ |
| `embed_tokens`, `input_layernorm` | $(5,1024)$ | $(5,1024)$ |
| `qkv_proj` | $(5,4096)$ | $(5,1024)$ |
| Split and view: `q` | $(5,16,128)$ | $(5,4,128)$ |
| Split and view: `k`, `v` | $(5,8,128)$ each | $(5,2,128)$ each |
| `q_norm`, `k_norm`, `rotary_emb` | Unchanged | Unchanged |
| `attn` | $(5,16,128)$ | $(5,4,128)$ |
| `flatten` | $(5,2048)$ | $(5,512)$ |
| `o_proj` | $(5,1024)$ | $(5,1024)$ |
| `post_attention_layernorm` | $(5,1024)$ | $(5,1024)$ |
| `gate_up_proj` | $(5,6144)$ | $(5,1536)$ |
| `act_fn` | $(5,3072)$ | $(5,768)$ |
| `down_proj` | $(5,1024)$ | $(5,1024)$ |
| Remaining layers and final norm | $(5,1024)$ | $(5,1024)$ |
| `lm_head` | $(2,151936)$ | $(2,37984)$, then $(2,151936)$ on rank 0 |

**What changes on the next pass?** If both prompts continue, the runner sends one newly sampled token from each. The same modules run again with two rows instead of five, using the weights already on the GPU. Each layer writes two new rows of keys and values to its own cache, and each query can use every earlier position in its own prompt.
