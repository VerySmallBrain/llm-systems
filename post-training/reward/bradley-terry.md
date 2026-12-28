# Bradley–Terry

:::{admonition} Overview
:class: overview

- Swap a language model's vocabulary head for a scalar head and it scores a whole completion.
- Bradley–Terry turns the difference between two scores into a preference probability.
- Ordering each pair as (winner, loser) reduces binary cross-entropy to one log-sigmoid.
:::

## From preferences to the loss

### How does a language model become a reward model?

For a prompt $x$ and completion $y$, tokenise the concatenated sequence $s = [x; y]$. Prompt and completion lengths may vary; pad the batch to length $T$. A decoder-only transformer backbone produces final-layer hidden states $H \in \mathbb{R}^{N \times T \times d}$ for $N$ sequences, where $d$ is the hidden size. Replace the vocabulary head ($d \to V$) with a scalar head ($d \to 1$):

$$
r_\theta(x, y) = w^\top h_{\text{last}} + a, \qquad w \in \mathbb{R}^d, \quad a \in \mathbb{R}.
$$

The final valid token sees the entire prompt and completion by causal attention. Its hidden state is mapped to a real-valued reward, not a probability. Here $\theta$ includes the trainable backbone and head parameters.

### How is a human preference represented probabilistically?

A dataset entry is $z = (x, y_w, y_l)$, with $y_w$ preferred to $y_l$. Define $r_w = r_\theta(x, y_w)$ and $r_l = r_\theta(x, y_l)$. Bradley–Terry assigns positive strengths $e^{r_w}, e^{r_l}$ and models the probability of selecting the winner as its fraction of total strength:

$$
P_\theta(y_w \succ y_l \mid x) = \frac{e^{r_w}}{e^{r_w} + e^{r_l}} = \frac{1}{1 + e^{-(r_w - r_l)}} = \sigma(r_w - r_l).
$$

The sigmoid $\sigma(u) = 1/(1 + e^{-u})$ maps the reward difference $\Delta = r_w - r_l$ to a preference probability. The probability depends on the difference, not the absolute reward offset.

### How does this become binary cross-entropy?

For arbitrary candidates $a, b$, let $c = 1$ if $a$ is preferred, and $c = 0$ otherwise. With $P = \sigma(r_a - r_b)$, the Bernoulli likelihood and its negative logarithm are

$$
P(c) = P^c (1 - P)^{1-c}, \qquad -\log P(c) = -c \log P - (1 - c) \log(1 - P).
$$

Ordering each pair (preferred, rejected) encodes the label: swapping a pair with $c = 0$ makes $c = 1$. No preference information is lost; the second BCE term vanishes. The pairwise loss becomes

$$
\ell_{\text{BT}}(z; \theta) = -\log \sigma(r_w - r_l) = \log(1 + e^{-\Delta}).
$$

The gradient with respect to the scores explains the learning signal:

$$
\frac{\partial \ell}{\partial r_w} = -\sigma(-\Delta), \qquad \frac{\partial \ell}{\partial r_l} = \sigma(-\Delta).
$$

Gradient descent favours a larger winning score and a smaller losing score. As the reward gap grows in the correct direction, the gradient magnitude decreases.

### How does the pairwise loss become the dataset and minibatch objective?

Let $\mathcal{D} = \{z_n\}_{n=1}^{M}$ contain $M$ observed preference pairs. Averaging the loss across these entries is equivalent to an expectation under uniform sampling from the dataset:

$$
\mathcal{L}_{\text{BT}}(\theta) = \frac{1}{M} \sum_{n=1}^{M} \ell_{\text{BT}}(z_n; \theta) = -\mathbb{E}_{z \sim \mathcal{D}}[\log \sigma(r_w - r_l)].
$$

A training engine samples $B$ preference pairs per update. The minibatch estimate is

$$
\mathcal{L}_{\text{batch}}(\theta) = -\frac{1}{B} \sum_{b=1}^{B} \log \sigma(r_{b,w} - r_{b,l}).
$$

Each pair requires two sequence evaluations. The InstructGPT log-sigmoid and Anthropic softplus forms are mathematically equivalent.

:::{admonition} Key intuition
:class: intuition

The human supplies a relative preference, not a numerical reward. Cross-entropy acts on the difference between two independently computed scalar rewards.
:::

(reward-model-class)=
## The training engine

### How is the forward pass implemented?

Use a transformer backbone such as a compatible `AutoModel`, without its vocabulary head. The same scalar head is used for both candidates. The implementation assumes right padding and at least one valid token per sequence. If EOS is present at the final valid position, this is the EOS representation.

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class RewardModel(nn.Module):
    def __init__(self, backbone, hidden_size):
        super().__init__()
        self.backbone = backbone
        self.head = nn.Linear(hidden_size, 1)

    def forward(self, ids, mask, token_level=False):
        H = self.backbone(input_ids=ids,
                          attention_mask=mask).last_hidden_state  # (N,T,d)
        if token_level:
            return self.head(H).squeeze(-1)                       # (N,T)
        last = mask.long().sum(dim=1) - 1                         # (N,)
        row = torch.arange(H.size(0), device=H.device)
        return self.head(H[row, last]).squeeze(-1)                # (N,)
```

### How is the loss function implemented?

Pack winner and loser into a common tensor, ordered as winner at index 0 and loser at index 1. Flatten the pair axis into the model's batch axis, then restore it after scoring.

```python
def bt_loss(model, ids, mask):
    B, _, T = ids.shape                                   # (B,2,T)
    r = model(ids.reshape(2*B, T), mask.reshape(2*B, T))
    r = r.reshape(B, 2).float()                           # (B,2)
    diff = r[:, 0] - r[:, 1]                              # (B,)
    pair_loss = -F.logsigmoid(diff)                       # (B,)
    return pair_loss.mean()                               # scalar
```

### What tensor transformations occur?

| Operation | Shape | Meaning |
|---|---|---|
| Token IDs and attention mask | $[B, 2, T]$ | Two sequences per preference pair. |
| `reshape` | $[2B, T]$ | Independent sequences in one forward pass. |
| Backbone hidden states | $[2B, T, d]$ | Contextual token representations. |
| `H[row, last]` | $[2B, d]$ | Select last valid token per sequence. |
| Scalar head + squeeze | $[2B]$ | One reward per completion. |
| `reshape(B, 2)` | $[B, 2]$ | Restore winner/loser grouping. |
| Subtract + `logsigmoid` | $[B]$ | One negative log-likelihood per pair. |
| `mean()` | scalar | Average across preference pairs. |

### What about preference strength and inference?

Llama 2's optional margin $m$ (e.g. ratings $5 - 2 = 3$) changes the pair loss to $-\log \sigma(\Delta - m)$, implemented as `-F.logsigmoid(diff - margin).mean()`. At inference a single completion suffices; the scalar is not itself a calibrated preference probability.

:::{admonition} Key intuition
:class: intuition

For $B = 32$, 64 sequences yield 32 losses. Backpropagation updates the trainable backbone and head; no token generation is needed.
:::

When one prompt has more than two ranked completions, continue to {doc}`grouped-bradley-terry`.
