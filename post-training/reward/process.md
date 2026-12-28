# Process reward models

:::{admonition} Overview
:class: overview

- A process reward model (PRM) judges each reasoning step, not just the final answer.
- A three-class head predicts incorrect, neutral or correct at the token that ends each step.
- How you average the step losses decides whether long solutions count for more.
:::

## Step-level supervision

### How does process supervision differ from outcome supervision?

An {doc}`ORM <outcome>` predicts the eventual correctness of an answer and repeats its binary outcome label at every supervised token. A process reward model (PRM) instead evaluates each reasoning step. In a common three-class formulation, a dataset entry contains a prompt $x$, an ordered solution $s = (s_1, \ldots, s_K)$, and step annotations $z_i \in \{-1, 0, +1\}$ (incorrect, neutral, correct). Here $K$ counts annotated steps, not candidate completions. A step may span many tokens; its boundary token occurs after the step (e.g. a newline delimiter).

### How is the probability of a step label modelled?

Let $t_i$ be the token index at the end of step $i$. Causal attention restricts $h_{t_i}$ to the prompt $x$ and steps $s_{\leq i}$, even when the entire solution is processed in one forward pass. Successive hidden states see progressively more reasoning context. The three-class head acts independently on each state:

$$
a_i = W h_{t_i} + b = (a_{i,0}, a_{i,1}, a_{i,2})^\top \in \mathbb{R}^3, \qquad W \in \mathbb{R}^{3 \times d}, \quad b \in \mathbb{R}^3.
$$

The head inherits causality; no extra causal mask is needed. Here $i$ indexes steps, $c \in \{0, 1, 2\}$ classes (not the variable step count $K_b$), and $c_i = z_i + 1$ is the observed class. Softmax maps the three predicted logits of a single step to a probability distribution over possible annotations:

$$
P_\theta(c \mid x, s_{\leq i}) = \frac{e^{a_{i,c}}}{\sum_{j=0}^{2} e^{a_{i,j}}}.
$$

The numerator contains the exponentiated logit for class $c$; the denominator sums all three exponentiated logits. Setting $c = c_i$ selects the probability of the observed annotation.

### How does categorical cross-entropy give the step loss?

Maximum likelihood maximises the probability of the observed annotation; equivalently, minimise its negative logarithm. For a one-hot target, only the annotated class survives:

$$
\ell_i = -\sum_{c=0}^{2} \mathbf{1}\{c = c_i\} \log P_\theta(c \mid x, s_{\leq i}) = -\log P_\theta(c_i \mid x, s_{\leq i}) = \log \sum_{c=0}^{2} e^{a_{i,c}} - a_{i,c_i}.
$$

Unlike {doc}`Plackett–Luce <plackett-luce>`, the softmax classes are step labels, not candidate completions.

### How does the step loss become the PRM objective?

Sum the supervised step losses of a solution, then average over dataset entries $g = (x, s, z)$:

$$
\mathcal{L}_{\text{PRM}}(\theta) = -\mathbb{E}_{g \sim \mathcal{D}} \left[ \sum_{i=1}^{K_g} \log P_\theta(c_i \mid x, s_{\leq i}) \right].
$$

The objective is the expected sum of step losses for a complete solution. For $B$ solutions, the batch estimate is $B^{-1} \sum_b \sum_{i=1}^{K_b} \ell_{b,i}$. This treats step losses as additive contributions; longer annotated solutions can contribute more terms.

### How do the three loss normalisations differ?

Define the binary supervision mask $m_{b,t}$: 1 at annotated step boundaries, 0 elsewhere. It selects losses in the numerator and counts steps in the denominator; $S = \sum_b K_b = \sum_{b,t} m_{b,t} > 0$.

| Normalisation | Loss | In words |
|---|---|---|
| Summed per solution | $\displaystyle \frac{1}{B} \sum_{b=1}^{B} \sum_{i=1}^{K_b} \ell_{b,i}$ | Sum steps, mean solutions. |
| Global step average | $\displaystyle \frac{1}{S} \sum_{b=1}^{B} \sum_{i=1}^{K_b} \ell_{b,i}$ | Mean all supervised steps. |
| Per-solution step average | $\displaystyle \frac{1}{B} \sum_{b=1}^{B} \frac{1}{K_b} \sum_{i=1}^{K_b} \ell_{b,i}$ | Mean steps, mean solutions. |

The global step average equals $S^{-1} \sum_{b,t} m_{b,t}\, \ell_{b,t}$ and is the implementation default; summed-per-solution is also implemented. Within a batch, the summed loss has $S/B$ times the gradient of the global average; across variable-size batches this changes weighting.

:::{admonition} Key intuition
:class: intuition

A PRM learns whether individual steps are sound. Its supervision can distinguish a flawed step from a correct one even within the same solution.
:::

## The training engine

### How is the three-class forward pass implemented?

Reuse the decoder-only backbone from the {ref}`Bradley–Terry engine <reward-model-class>`, but replace the scalar head with a three-logit head. Compute logits at every position, then select the labelled step boundaries for training.

```python
class ProcessRewardModel(nn.Module):
    def __init__(self, backbone, hidden_size):
        super().__init__()
        self.backbone = backbone
        self.head = nn.Linear(hidden_size, 3)

    def forward(self, ids, mask):
        H = self.backbone(input_ids=ids,
                          attention_mask=mask).last_hidden_state  # (B,T,d)
        return self.head(H)                                       # (B,T,3)
```

### How are the step labels aligned with token positions?

Use $-100$ at prompt, padding and unannotated tokens. At each annotated step-end token store a class index: 0 = incorrect, 1 = neutral, 2 = correct. For example, two annotated steps with labels $+1$ and $-1$:

| Tokens | $x_1$ | $x_2$ | $y_1$ | END | $y_2$ | $y_3$ | END | PAD |
|---|---|---|---|---|---|---|---|---|
| Attention mask | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 0 |
| Labels | −100 | −100 | −100 | 2 | −100 | −100 | 0 | −100 |

END denotes a token at the actual boundary, not a required literal token. The annotation belongs to that position; there is no next-token shift as in SFT. Neutral is a supervised class, not an ignored label.

### How is the masked categorical loss implemented?

```python
def prm_loss(model, ids, mask, labels, normalize=True):
    logits = model(ids, mask).float()                     # (B,T,3)
    keep = (labels != -100) & mask.bool()                 # (B,T)
    losses = F.cross_entropy(logits[keep],                # (S,3)
                             labels[keep].long(),         # (S,)
                             reduction="none")            # (S,)
    if normalize:
        return losses.mean()                              # mean over steps
    return losses.sum() / ids.size(0)                     # sum / batch size
```

Assume at least one labelled step per batch. Do not apply softmax before `F.cross_entropy`; it computes log-softmax and negative log-likelihood together.

### What tensor transformations occur?

| Operation | Shape | Meaning |
|---|---|---|
| Input IDs, mask, labels | $[B, T]$ | Full sequences and sparse step targets. |
| Backbone hidden states | $[B, T, d]$ | Causal token representations. |
| Three-class head | $[B, T, 3]$ | Class logits at all positions. |
| Boolean mask | $[B, T]$ | Select $S$ annotated step boundaries. |
| Gather logits / labels | $[S, 3]$ / $[S]$ | Three logits and one class index per step. |
| Cross-entropy | $[S]$ | One negative log-likelihood per step. |
| Mean or sum / $B$ | scalar | Step average or solution-sum average. |

### How does the PRM score a solution at inference?

Gather boundary logits (without labels) and apply softmax. Column 2 is the correct-class probability. Aggregation, e.g. the minimum step score, is a separate choice.

```python
def prm_score(model, ids, mask, boundary_mask):
    # One solution; boundary_mask identifies its step ends
    logits = model(ids, mask)                             # (1,T,3)
    probs = logits[boundary_mask].softmax(-1)             # (S,3)
    step_scores = probs[:, 2]                             # (S,)
    return step_scores.min()                              # scalar
```

:::{admonition} Key intuition
:class: intuition

ORM: one logit per token, repeated outcome target. PRM: three logits per token, distinct targets only at step boundaries.
:::

## Sources

- Lightman et al., *Let's Verify Step by Step* (2023), [arXiv:2305.20050](https://arxiv.org/abs/2305.20050).
- Nathan Lambert, *Reinforcement Learning from Human Feedback*, [Chapter 5: Reward Modeling](https://rlhfbook.com/c/05-reward-models).
