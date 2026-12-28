# Grouped Bradley–Terry

:::{admonition} Overview
:class: overview

- One human ranking of $K$ completions gives $\binom{K}{2}$ comparisons. They are correlated, because they share a prompt and reuse the same completions.
- Average the comparisons within a prompt first, then across prompts. Otherwise prompts with more completions dominate the loss.
- Score each completion once and build the pairs from the scalar rewards. When $K$ varies, mask the pairs that involve padding.
:::

## From a ranking to comparisons

InstructGPT presents several completions for a prompt (typically $K = 4$ to $9$). For clarity assume a strict ranking $y_1 \succ y_2 \succ \cdots \succ y_K$ with no ties. The observed ordering implies $y_i \succ y_j$ for every $i < j$, producing

$$
C_K = \binom{K}{2} = \frac{K(K-1)}{2}
$$

comparisons. For $K = 4$, the six pairs are $(1,2), (1,3), (1,4), (2,3), (2,4), (3,4)$. Each completion appears in three comparisons, so these are correlated observations from one ranking, not six independently collected labels.

### How is the loss derived for an entire ranking?

Compute each completion reward $r_i = r_\theta(x, y_i)$ once. Each implied preference uses the same Bradley–Terry probability and negative log-likelihood as the {doc}`pairwise case <bradley-terry>`:

$$
P_\theta(y_i \succ y_j \mid x) = \sigma(r_i - r_j), \qquad \ell_{i,j} = -\log \sigma(r_i - r_j).
$$

Normalise the sum by the number of comparisons to form the per-ranking loss:

$$
\mathcal{L}_g(\theta) = -\frac{1}{\binom{K}{2}} \sum_{i<j} \log \sigma(r_i - r_j), \qquad g = (x, y_1, \ldots, y_K).
$$

This is a normalised pairwise composite-likelihood loss, not the negative log-probability of the full ranking under a joint ranking distribution. {doc}`Plackett–Luce <plackett-luce>` gives that instead.

### How does grouping balance the training emphasis?

Suppose two prompts have four and nine completions. A global average over all pairs assigns weights proportional to their pair counts. A per-prompt average first reduces each group independently.

| | Prompt A ($K=4$) | Prompt B ($K=9$) |
|---|---|---|
| Comparisons | 6 | 36 |
| Global pair average | 6/42 = 14.3% | 36/42 = 85.7% |
| Per-prompt average | 50% | 50% |

These are the total coefficients of each prompt's loss terms, not guarantees of equal gradient magnitudes. Grouping also avoids repeated sequence evaluations. InstructGPT reports that independently shuffled pairs caused overfitting within one epoch; grouping improved validation accuracy and loss.

For a minibatch of $B$ rankings, where prompt $b$ has $K_b$ completions:

$$
\mathcal{L}_{\text{batch}} = -\frac{1}{B} \sum_{b=1}^{B} \frac{1}{\binom{K_b}{2}} \sum_{i<j} \log \sigma(r_{b,i} - r_{b,j}).
$$

The inner reduction averages comparisons within a prompt; the outer reduction averages ranking entries.

## Fixed K: the training engine

Start with the same $K \geq 2$ real completions for every prompt. Pack the ranked sequences into `[B, K, T]`, best first, score all $BK$ sequences, then reshape the rewards to `[B, K]`.

Both functions below reuse the {ref}`RewardModel class <reward-model-class>`.

```python
def grouped_bt_loss(model, ids, mask):
    B, K, T = ids.shape                                   # (B,K,T)
    r = model(ids.reshape(B*K, T), mask.reshape(B*K, T))
    r = r.reshape(B, K).float()                           # (B,K)
    i, j = torch.triu_indices(K, K, offset=1,
                              device=r.device)            # (C,), (C,)
    diff = r[:, i] - r[:, j]                              # (B,C)
    pair_loss = -F.logsigmoid(diff)                       # (B,C)
    prompt_loss = pair_loss.mean(dim=1)                   # (B,)
    return prompt_loss.mean()                             # scalar
```

### Why do the indexed rewards have shape [B, C]?

The index tensors `i` and `j` each contain $C_K = \binom{K}{2}$ entries. For $K = 4$ the zero-based indices are

$$
i = [0,0,0,1,1,2], \qquad j = [1,2,3,2,3,3].
$$

In `r[:, i]` the colon selects all prompts, while the index tensor gathers the preferred reward for each comparison. For a single row $r_b = [3,2,1,0]$:

$$
r_{b,i} = [3,3,3,2,2,1], \qquad r_{b,j} = [2,1,0,1,0,0].
$$

The subtraction is elementwise, yielding $[1,2,3,1,2,1]$. The log-sigmoid then produces one loss per comparison without any further transformer evaluations.

### How much computation does reward reuse save?

Scoring each pair independently requires $2C_K = K(K-1)$ sequence evaluations instead of $K$ per prompt, a factor $K - 1$ in sequence evaluations (not necessarily elapsed time).

## Variable K: masking the padding

Now let $K_b \geq 2$ be the number of real completions for prompt $b$, with $K_{\max} = \max_b K_b$ and $N_{\text{real}} = \sum_b K_b$. Pad candidate slots to $K_{\max}$ and tokens to $T$. A separate Boolean mask $v$ of shape `[B, K_max]` marks real candidates in rank order. Unlike the attention mask, it selects whole sequences, not tokens.

Try it: change how many completions each prompt has, and watch which comparisons survive.

```{raw} html
<div class="pair-mask" id="pair-mask">
  <noscript>This demo needs JavaScript. The worked example below shows the same calculation.</noscript>
</div>
```

### Why score only real sequences and scatter their rewards?

Boolean indexing `ids[v]` selects the `[N_real, T]` real sequences. A fully padded sequence has no valid final token and is not guaranteed to score zero. Initialise a rectangular reward tensor with finite zeros and assign the real scores using `r[v] = real_r`; unused slots stay zero and gradients flow to the real scores.

```python
def grouped_bt_loss_variable(model, ids, mask, v):
    B, K_max, T = ids.shape                               # (B,K_max,T)
    v = v.bool()                                          # (B,K_max)
    real_r = model(ids[v], mask[v]).float()               # (N_real,)
    r = real_r.new_zeros(B, K_max)                        # (B,K_max)
    r[v] = real_r                                         # scatter real rewards
    i, j = torch.triu_indices(K_max, K_max, offset=1,
                              device=r.device)            # (C_max,) each
    diff = r[:, i] - r[:, j]                              # (B,C_max)
    pair_loss = -F.logsigmoid(diff)                       # (B,C_max)
    valid_pairs = v[:, i] & v[:, j]                       # (B,C_max)
    losses = pair_loss.masked_fill(~valid_pairs, 0.0)
    prompt_loss = losses.sum(1) / valid_pairs.sum(1)      # (B,)
    return prompt_loss.mean()                             # scalar
```

### How do padded candidates affect the number of comparisons?

For $K_b = (4,3,2)$, $K_{\max} = 4$ and $C_{\max} = \binom{4}{2} = 6$:

$$
v = \begin{bmatrix} 1&1&1&1 \\ 1&1&1&0 \\ 1&1&0&0 \end{bmatrix}, \quad
r = \begin{bmatrix} 4&3&2&1 \\ 3&2&1&0 \\ 2&1&0&0 \end{bmatrix}, \quad
\mathtt{valid\_pairs} = \begin{bmatrix} 1&1&1&1&1&1 \\ 1&1&0&1&0&0 \\ 1&0&0&0&0&0 \end{bmatrix}.
$$

Each comparison is valid only if both candidates exist. All rows retain $C_{\max}$ slots, but the valid counts are $[6,3,1]$. Even two zero dummy rewards yield a loss of $-\log \sigma(0) = \log 2$, so invalid losses must be explicitly zeroed before summation. With $m_{b,i,j} = v_{b,i} v_{b,j}$, the two reductions implement

$$
\mathcal{L}_{\text{batch}} = \frac{1}{B} \sum_{b=1}^{B} \frac{\sum_{i<j} m_{b,i,j}\, \ell_{b,i,j}}{\sum_{i<j} m_{b,i,j}}, \qquad \sum_{i<j} m_{b,i,j} = C_{K_b}.
$$

### What tensor transformations occur?

| Operation | Shape | Meaning |
|---|---|---|
| `ids[v]`, `mask[v]` | $[N_{\text{real}}, T]$ each | Select only real sequences. |
| Model output | $[N_{\text{real}}]$ | One scalar reward per sequence. |
| `r[v] = real_r` | $[B, K_{\max}]$ | Restore candidate slots. |
| `i, j` | $[C_{\max}]$ each | Shared strict upper triangle. |
| Pair loss and validity mask | $[B, C_{\max}]$ each | Mask comparisons involving padding. |
| `valid_pairs.sum(1)` | $[B]$ | Count $C_{K_b} = \binom{K_b}{2}$ per prompt. |
| Masked sum / count | $[B]$ | Average valid comparisons per prompt. |
| `mean()` | scalar | Average across $B$ prompts. |

:::{admonition} Key intuition
:class: intuition

Pad cheap scalar comparisons, not expensive transformer evaluations. The tensor has $C_{\max}$ comparison slots per prompt, but the denominator is the number of valid pairs $C_{K_b}$.
:::

## Sources

- Ouyang et al., *Training language models to follow instructions with human feedback* (2022), Section 3.5, [arXiv:2203.02155](https://arxiv.org/abs/2203.02155).
- Nathan Lambert, *Reinforcement Learning from Human Feedback*, [Chapter 5: Reward Modeling](https://rlhfbook.com/c/05-reward-models).
