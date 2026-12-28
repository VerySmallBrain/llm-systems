# Outcome reward models

:::{admonition} Overview
:class: overview

- An outcome reward model (ORM) predicts whether a solution ends up correct, from single labelled completions.
- The final label is copied to every completion token, so each prefix gets a prediction.
- It still judges only the final outcome, not whether each reasoning step is right.
:::

## Binary outcome supervision

### How does outcome supervision differ from preference supervision?

An ORM learns from $z = (x, y, c)$, where $c \in \{0, 1\}$ indicates whether the complete solution achieves the desired outcome. Unlike Bradley–Terry, a second completion is not required. To derive the binary objective, let $r = r_\theta(x, y)$ denote the scalar logit defining the predicted probability of correctness $\sigma(r)$. The Bernoulli likelihood gives

$$
P_\theta(c \mid x, y) = \sigma(r)^c (1 - \sigma(r))^{1-c}, \qquad \ell = -c \log \sigma(r) - (1 - c) \log(1 - \sigma(r)).
$$

When $c = 1$ the loss is $-\log \sigma(r)$; when $c = 0$ it is $-\log(1 - \sigma(r))$. There is no second candidate; both loss terms are required: the outcome cannot be encoded by ordering. Absolute logits matter.

### Why can an ORM score every completion token?

For $y = (y_1, \ldots, y_L)$, the causal hidden state at token $t$ contains the prompt and the completion prefix $y_{\leq t}$. Applying the same scalar head at each position gives

$$
r_t = w^\top h_t + a = r_\theta(x, y_{\leq t}), \qquad \text{predicted probability } \sigma(r_t).
$$

Under token-level outcome supervision, the same final outcome $c$ is broadcast to every supervised completion token. Each $\sigma(r_t)$ predicts eventual success under the continuation distribution represented by the training data; it does not assert that the current reasoning step is correct.

$$
\ell_t(z; \theta) = -c \log \sigma(r_t) - (1 - c) \log(1 - \sigma(r_t)).
$$

The logit gradient is $\partial \ell_t / \partial r_t = \sigma(r_t) - c$. The target is at the same token position as the reward logit: unlike SFT vocabulary prediction, no next-token shift is required.

### How does the token loss become the dataset and batch objective?

Let $L_z$ count supervised completion tokens. The global token-average objective (as implemented below) is the sum of all losses divided by the total number of supervised tokens. Expressing both sums as expectations over uniformly sampled dataset entries $z$:

$$
\mathcal{L}_{\text{ORM}}(\theta) = \frac{\sum_{z \in \mathcal{D}} \sum_{t=1}^{L_z} \ell_t(z; \theta)}{\sum_{z \in \mathcal{D}} L_z} = \frac{\mathbb{E}_{z \sim \mathcal{D}}\big[\sum_{t=1}^{L_z} \ell_t\big]}{\mathbb{E}_{z \sim \mathcal{D}}[L_z]}.
$$

For a minibatch of $B$ sequences padded to $T$, let $m_{b,t} = 1$ for supervised completion positions and 0 for prompt or padding positions. The corresponding batch estimate is

$$
\mathcal{L}_{\text{batch}} = \frac{\sum_{b=1}^{B} \sum_{t=1}^{T} m_{b,t}\, \ell_{b,t}}{\sum_{b=1}^{B} \sum_{t=1}^{T} m_{b,t}}.
$$

This is a ratio of sample sums, not necessarily an unbiased estimate of the dataset ratio for finite $B$.

### What if every completion should receive equal weighting?

Alternatively average tokens within each completion, then average completions:

$$
\mathcal{L}_{\text{seq-avg}} = \frac{1}{B} \sum_{b=1}^{B} \frac{\sum_t m_{b,t}\, \ell_{b,t}}{\sum_t m_{b,t}}.
$$

For completions with 100 and 300 supervised tokens, global averaging assigns weights 25% and 75%; per-completion averaging assigns 50% each. This is an explicit training convention, not a different probability model.

:::{admonition} Key intuition
:class: intuition

An ORM predicts final correctness. Applying supervision at every token does not turn it into a {doc}`process reward model <process>` (PRM), whose labels evaluate intermediate reasoning steps.
:::

## The training engine

### How is the token-level forward pass implemented?

Reuse the {ref}`RewardModel class <reward-model-class>`, but apply its head to the full hidden-state tensor instead of gathering the final token. For $B$ sequences:

```python
def orm_logits(model, ids, mask):
    H = model.backbone(input_ids=ids,
                       attention_mask=mask).last_hidden_state  # (B,T,d)
    return model.head(H).squeeze(-1)                           # (B,T)
    # Equivalent: model(ids, mask, token_level=True)
```

### How are outcome labels and masks constructed?

The attention mask identifies valid input tokens; the completion mask identifies tokens supervised by the loss. Expand each binary outcome to the full sequence and use $-100$ as an ignore sentinel (BCE does not automatically ignore this value).

| Input | $x_1$ | $x_2$ | $x_3$ | $y_1$ | $y_2$ | $y_3$ | EOS | PAD |
|---|---|---|---|---|---|---|---|---|
| Attention mask | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 0 |
| Completion mask | 0 | 0 | 0 | 1 | 1 | 1 | 1 | 0 |
| Labels ($c = 1$) | −100 | −100 | −100 | 1 | 1 | 1 | 1 | −100 |

### How is the masked binary cross-entropy loss implemented?

```python
def orm_loss(model, ids, mask, completion_mask, outcomes):
    logits = model(ids, mask, token_level=True).float()   # (B,T)
    valid = completion_mask.bool() & mask.bool()          # (B,T)
    labels = outcomes.float()[:, None].expand_as(logits)  # (B,T)
    labels = labels.masked_fill(~valid, -100)             # (B,T)
    keep = labels != -100                                 # (B,T)
    return F.binary_cross_entropy_with_logits(            # scalar: automatic mean
        logits[keep],                                     # (S,) predicted logits
        labels[keep].float())                             # (S,) binary targets
```

The Boolean indexing compacts the $S = \sum_{b,t} m_{b,t}$ valid positions into a single vector. BCE's default mean reduction divides by $S$. Do not apply sigmoid before `binary_cross_entropy_with_logits`; it already combines sigmoid and cross-entropy stably.

### What tensor transformations occur?

| Operation | Shape | Meaning |
|---|---|---|
| Input IDs / attention mask | $[B, T]$ | Prompt + completion + padding. |
| Backbone | $[B, T, d]$ | Causal hidden states at every position. |
| Head + squeeze | $[B, T]$ | One scalar logit per input token. |
| Outcomes + expand | $[B] \to [B, T]$ | Broadcast each final correctness label. |
| `labels != -100` | $[B, T]$ | Boolean mask of supervised positions. |
| Boolean indexing | $[S]$ | Retain valid logits and targets. |
| BCE with mean | scalar | Average over all $S$ supervised tokens. |

### How is a complete solution scored at inference?

Apply sigmoid to all token logits to obtain $[B, T]$ prefix correctness probabilities. These can be used in filtering or reranking candidates; one option is the last valid token's probability, `torch.sigmoid(r)` for final logits `r = model(ids, mask)`, shape $[B]$.

A BT model trained on correct/incorrect pairs is still a preference RM. A value model instead predicts expected discounted remaining return, not an offline binary outcome probability.

:::{admonition} Key intuition
:class: intuition

A token-level ORM differs from BT in both its supervision and scoring positions. Every supervised token of a given completion has the same binary label. Assume $S > 0$ for every batch.
:::

## Sources

- Cobbe et al., *Training Verifiers to Solve Math Word Problems* (2021), [arXiv:2110.14168](https://arxiv.org/abs/2110.14168).
- Lightman et al., *Let's Verify Step by Step* (2023), [arXiv:2305.20050](https://arxiv.org/abs/2305.20050).
