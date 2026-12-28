# Supervised fine-tuning

:::{admonition} Overview
:class: overview

- The loss at each position is the cross-entropy between a one-hot target and the predicted next-token distribution.
- Summing over positions gives the sequence NLL; averaging over sequences gives the dataset objective.
- SFT masks prompt and padding targets, then divides by the number of supervised tokens.
:::

## From cross-entropy to a sequence loss

### How does cross-entropy become a loss at token position $t$?

Recall $H(p, q) = -\sum_{v \in \mathcal{V}} p(v) \log q(v)$. For a sequence $x$, at position $t$, define the target distribution $p_t(v) = \mathbf{1}\{v = x_t\}$ (one-hot: 1 at the observed token, 0 elsewhere) and the predicted distribution $q_t(v) = \pi_\theta(v \mid x_{<t})$. Thus:

$$
H_t(x; \theta) \equiv H(p_t, q_t) = -\sum_{v \in \mathcal{V}} p_t(v) \log q_t(v) = -\log \pi_\theta(x_t \mid x_{<t})
$$

The subscript $t$ simply identifies which pair of vocabulary distributions we compare. For target $[0, 1, 0, 0]$ and prediction $[0.4, 0.3, 0.2, 0.1]$, the loss is $-\log 0.3$.

### How do token losses become a sequence loss and a dataset expectation?

Let $\mathcal{D} = \{x^{(1)}, \ldots, x^{(N)}\}$ contain $N$ observed sequences. Sequence $i$ has $L_i$ tokens; for instruction data, its first $K_i$ tokens are the prompt and the remaining $L_i - K_i$ are the completion. Both lengths may vary across examples. Summing the same token cross-entropies gives the sequence NLL:

$$
\ell_\theta(x^{(i)}) = \sum_{t=2}^{L_i} H_t(x^{(i)}; \theta) = -\log \underbrace{\prod_{t=2}^{L_i} \pi_\theta(x_t^{(i)} \mid x_{<t}^{(i)})}_{p_\theta(x_{2:L_i}^{(i)} \mid x_1^{(i)})}.
$$

To train on the whole dataset, average these sequence losses. Under uniform sampling of dataset entries, expectation is just shorthand for this average:

$$
\mathcal{L}_{\text{LM}}(\theta) = \frac{1}{N} \sum_{i=1}^{N} \sum_{t=2}^{L_i} H_t(x^{(i)}; \theta) = \mathbb{E}_{x \sim \mathcal{D}} \left[ \sum_{t=2}^{|x|} H_t(x; \theta) \right]
$$

## The batched, masked loss

Instead of scoring all $N$ sequences per update, sample $B$ of them from $\mathcal{D}$. Index them by $b$ and pad to a common length $L$ (e.g. the longest sequence in that batch). The sequence-average estimate is $\frac{1}{B} \sum_b \sum_{t=2}^{L_b} H_{b,t}$, where $H_{b,t} = H_t(x^{(b)}; \theta)$ and $L_b$ is the unpadded length.

SFT instead averages only assistant-token losses: let $m_{b,t} = 1$ for supervised tokens and 0 for prompt or padding targets. Then

$$
\mathcal{L}_{\text{SFT}}(\theta) = \frac{\sum_{b,t} m_{b,t} H_{b,t}}{\sum_{b,t} m_{b,t}} = -\frac{\sum_{b=1}^{B} \sum_{t=2}^{L} m_{b,t} \log \pi_\theta(x_{b,t} \mid x_{b,<t})}{\sum_{b=1}^{B} \sum_{t=2}^{L} m_{b,t}}
$$

Here $x_{b,t}$ is the observed token in sequence $b$ at position $t$; $x_{b,<t}$ is its preceding context. All batch sums start at $t = 2$: position 1 has no preceding input logit (it can be a BOS token). The denominator counts supervised tokens, not sequences.

### How does the training engine compute the loss?

One forward pass scores the existing batch; no new tokens are generated.

| Operation | Shape | Meaning |
|---|---|---|
| `input_ids` | $[B, L]$ | Observed prompt + completion IDs. |
| `model(...).logits` | $[B, L, V]$ | Each position predicts the next token. |
| `logits[:, :-1, :]` | $[B, L-1, V]$ | Drop the last prediction (no target). |
| `input_ids[:, 1:]` | $[B, L-1]$ | Drop the first ID; align targets. |
| `log_softmax(-1)` | $[B, L-1, V]$ | Normalize across the vocabulary. |
| `gather` + `squeeze` | $[B, L-1]$ | Select each observed target's log-prob. |
| `* shifted_mask` | $[B, L-1]$ | Zero out prompt/padding target losses. |
| `-sum() / count` | scalar | Mean; count = shifted mask sum. |

For `gather`, expand target IDs to $[B, L-1, 1]$, select one log-probability along $V$, then squeeze to $[B, L-1]$. The shifted mask is `mask[:, 1:]`. Masked prompt tokens still provide attention context.

:::{admonition} Key intuition
:class: intuition

Every term is the same cross-entropy $H(p_t, q_t)$. Sequence NLL sums those terms, the dataset expectation averages sequence losses, and a padded batch enables parallel scoring. SFT changes which terms count and averages by their number.
:::
