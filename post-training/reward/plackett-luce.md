# Plackett–Luce

:::{admonition} Overview
:class: overview

- Plackett–Luce models a whole ranking as a series of choices: pick the best, remove it, pick again.
- Its loss is a sum of cross-entropies over a shrinking set of candidates.
- A reversed cumulative log-sum-exp computes every normaliser in one pass.
:::

## A joint ranking likelihood

### How does Plackett–Luce generalise Bradley–Terry?

For ranked data (e.g. Starling 7B/34B), let $y_1 \succ \cdots \succ y_K$ be separate completions of the same prompt $x$. {doc}`Grouped BT <grouped-bradley-terry>` uses binary comparisons; Plackett–Luce models sequential selections without replacement. Define $r_i := r_\theta(x, y_i)$, the scalar reward from the forward pass.

Previous selections restrict the candidate set, not the individual rewards. At stage $i$, softmax uses the remaining rewards as categorical logits:

$$
P_\theta(y_i \text{ selected} \mid y_1, \ldots, y_{i-1} \text{ selected}, x) = \frac{e^{r_i}}{\sum_{j=i}^{K} e^{r_j}}.
$$

The chain rule for conditional probabilities gives the joint ranking probability:

$$
P_\theta(y_1 \succ \cdots \succ y_K \mid x) = \prod_{i=1}^{K} \frac{e^{r_i}}{\sum_{j=i}^{K} e^{r_j}}.
$$

For $K = 3$, the factors are $e^{r_1}/(e^{r_1} + e^{r_2} + e^{r_3})$, then $e^{r_2}/(e^{r_2} + e^{r_3})$, then 1. Each stage conditions on the previous selections. The final stage is deterministic.

### How is the negative log-likelihood derived?

Take the negative logarithm of the joint probability, convert the product to a sum and expand each log-quotient:

$$
\begin{aligned}
\mathcal{L}_g(\theta) &= -\log \prod_{i=1}^{K} \frac{e^{r_i}}{\sum_{j=i}^{K} e^{r_j}} \\
&= -\sum_{i=1}^{K} \left( r_i - \log \sum_{j=i}^{K} e^{r_j} \right) \\
&= \sum_{i=1}^{K-1} \left( \log \sum_{j=i}^{K} e^{r_j} - r_i \right).
\end{aligned}
$$

The final term is zero since $\log e^{r_K} = r_K$. For $K = 2$, the objective becomes $\log(e^{r_1} + e^{r_2}) - r_1 = -\log \sigma(r_1 - r_2)$: exactly the vanilla Bradley–Terry loss.

### How does this relate to categorical cross-entropy?

At stage $i$, let $\hat{q}_{i,j} = e^{r_j} / \sum_{m=i}^{K} e^{r_m}$ be the predicted distribution and $c_{i,j} = \mathbf{1}\{j = i\}$ the target. The target is one-hot over the remaining candidates, not the token vocabulary:

$$
\ell_i = -\sum_{j=i}^{K} c_{i,j} \log \hat{q}_{i,j} = -\log \hat{q}_{i,i} = \log \sum_{j=i}^{K} e^{r_j} - r_i.
$$

Thus PL sums categorical cross-entropies over progressively smaller candidate sets.

### How does the ranking loss become the dataset and minibatch objective?

Under uniform sampling of ranking entries $g$ from $\mathcal{D}_{\text{rank}}$, $\mathcal{L}_{\text{PL}} = \mathbb{E}_g[\mathcal{L}_g]$. The minibatch estimate is

$$
\mathcal{L}_{\text{batch}} = \frac{1}{B} \sum_{b=1}^{B} \sum_{i=1}^{K_b - 1} \left( \log \sum_{j=i}^{K_b} e^{r_{b,j}} - r_{b,i} \right).
$$

Unlike grouped BT, the inner reduction is a sum because it is the joint ranking NLL. Dividing each ranking loss by $K_b - 1$ is an optional weighting modification; for variable $K_b$ it changes the relative weighting of ranking entries.

:::{admonition} Key intuition
:class: intuition

Bradley–Terry models two-way choices. Plackett–Luce generalises them to a coherent full-ranking probability through sequential categorical choices.
:::

## The training engine

### How can the sequential categorical losses be computed directly?

For rewards `r` of shape $[B, K]$, ranked best first, compute cross-entropy on each suffix `r[:, i:]`. The target is a length-$B$ integer vector of zeros: the human-selected candidate is first in each remaining list.

```python
def pl_loss_direct(r):
    B, K = r.shape                                        # (B,K)
    target = torch.zeros(B, dtype=torch.long, device=r.device)
    stages = [F.cross_entropy(r[:, i:], target, reduction="none")
              for i in range(K-1)]                        # K-1 tensors of (B,)
    return torch.stack(stages, dim=1).sum(1).mean()       # scalar
```

### How can overlapping softmax normalisers be reused?

Write $\ell_i = Z_i - r_i$, where $Z_i = \log \sum_{j=i}^{K} e^{r_j}$. For $K = 4$, the suffixes overlap:

$$
\begin{aligned}
Z_1 &= \log(e^{r_1} + e^{r_2} + e^{r_3} + e^{r_4}), & Z_2 &= \log(e^{r_2} + e^{r_3} + e^{r_4}), \\
Z_3 &= \log(e^{r_3} + e^{r_4}), & Z_4 &= r_4.
\end{aligned}
$$

Since $e^{Z_{i+1}} = \sum_{j=i+1}^{K} e^{r_j}$, reuse the next suffix via the recurrence

$$
Z_i = \log(e^{r_i} + e^{Z_{i+1}}) = \operatorname{logaddexp}(r_i, Z_{i+1}), \qquad Z_K = r_K.
$$

`logcumsumexp` computes prefix log-sum-exp. Reverse the rewards, apply it, then reverse the result to obtain suffix normalisers. This avoids repeated overlapping sums and explicitly exponentiating raw rewards.

### How are the forward pass and vectorised loss implemented for fixed $K$?

Reuse the {ref}`RewardModel class <reward-model-class>` with its default sequence-level forward pass.

```python
def pl_loss(model, ids, mask, normalize=False):
    B, K, T = ids.shape                                   # (B,K,T)
    r = model(ids.reshape(B*K, T), mask.reshape(B*K, T))
    r = r.reshape(B, K).float()                           # (B,K)
    Z = torch.logcumsumexp(r.flip([1]), dim=1).flip([1])  # (B,K)
    stages = (Z - r)[:, :-1]                              # (B,K-1)
    ranking_loss = stages.sum(dim=1)                      # (B,)
    if normalize:
        ranking_loss = ranking_loss / (K-1)
    return ranking_loss.mean()                            # scalar
```

### What tensor transformations occur?

| Operation | Shape | Meaning |
|---|---|---|
| Input IDs and mask | $[B, K, T]$ | Ranked sequences, best first. |
| Flatten + backbone | $[BK, T, d]$ | Process all completions. |
| Gather last token | $[BK, d]$ | Sequence representations. |
| Head + reshape | $[B, K]$ | Scalar completion rewards. |
| `flip`, `logcumsumexp`, `flip` | $[B, K]$ | All suffix normalisers $Z_i$. |
| Subtract + remove last | $[B, K-1]$ | Nontrivial selection losses. |
| `sum(dim=1)` | $[B]$ | Joint ranking NLL. |
| `mean()` | scalar | Average over ranking entries. |

### How does the computation compare with grouped Bradley–Terry?

Both models score $BK$ sequences. Grouped BT forms $B\binom{K}{2}$ loss terms; PL forms $B(K-1)$. The suffix recurrence has linear arithmetic work in $K$ instead of quadratic pair construction. This concerns the loss calculation, not the cost of the transformer. The implementation assumes fixed $K \geq 2$; for variable $K$, group by ranking length or compute valid suffixes separately and average all ranking losses.

:::{admonition} Key intuition
:class: intuition

Grouped BT decomposes a ranking into binary comparisons; PL models the joint ranking likelihood through sequential categorical choices.
:::

## Sources

- Zhu et al., *Principled Reinforcement Learning with Human Feedback from Pairwise or K-wise Comparisons* (2023), [arXiv:2301.11270](https://arxiv.org/abs/2301.11270).
