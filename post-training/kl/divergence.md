# Meaning and direction

:::{admonition} Overview
:class: overview

- KL divergence is the expected extra cost of encoding events from $p$ with a code built for $q$.
- It is never negative, and it is zero only when the two distributions are equal.
- The first argument is the distribution you sample from. Supervised learning uses forward KL; RLHF uses reverse KL.
:::

## The bit-encoding intuition

### Why does an event with probability $p_i$ require $-\log_2 p_i$ bits?

A bit has two possible states (0 or 1), so $n$ bits can distinguish between $2^n$ equally probable events. Each event therefore has probability $p_i = 1/2^n$:

$$
p_i = 2^{-n} \quad\Longrightarrow\quad n = -\log_2 p_i
$$

For example, probabilities 1/2, 1/4, 1/8, 1/16 correspond to 1, 2, 3, 4 bits respectively. We use base 2 because information is encoded in binary digits. Natural logarithms measure information in *nats*. More probable events carry less information; a certain event ($p_i = 1$) carries zero.

### Why does this work when the bit length is not an integer?

Four equally likely outcomes use all 2-bit codes: 00, 01, 10, 11. With three outcomes ($p_i = 1/3$ each), 11 is unused, so 2 bits per event wastes capacity. The ideal cost is $-\log_2(1/3) \approx 1.585$ bits. Here $1/3$ is non-dyadic (not of the form $k/2^n$ for integers $k, n$).

To reduce the wasted capacity, encode $m$ independent events together. For $m = 10$, each event has three possible outcomes, so there are $3^{10} = 59{,}049$ possible sequences. Since

$$
2^{15} = 32{,}768 < 3^{10} < 2^{16} = 65{,}536,
$$

we need 16 bits for 10 events, or $16/10 = 1.6$ bits per event, not 10 bits for one event. In general,

$$
\frac{\lceil \log_2(3^m) \rceil}{m} = \frac{\lceil m \log_2 3 \rceil}{m} \xrightarrow{\,m \to \infty\,} \log_2 3 \approx 1.585.
$$

For arbitrary independent events, a block has probability $P = \prod_{j=1}^m p_{i_j}$. A Shannon prefix code uses $\lceil -\log_2 P \rceil$ bits: less than one extra bit per block, hence less than $1/m$ per event, since $-\log_2 P = \sum_{j=1}^m -\log_2 p_{i_j}$. Thus fractional ideal costs are approached by encoding long sequences.

### How does this lead to KL divergence?

Suppose events occur according to $p$, but we encode using $q$. The ideal costs for event $i$ are $-\log_2 p_i$ with the correct code and $-\log_2 q_i$ with the alternative, so

$$
\text{extra cost} = -\log_2 q_i + \log_2 p_i = \log_2 \frac{p_i}{q_i}.
$$

Since events occur according to $p$, we weight the extra cost by $p_i$:

$$
D_{\mathrm{KL}}(p \,\|\, q) = \sum_i p_i \log_2 \frac{p_i}{q_i}
$$

This is the expected extra cost per event in bits. $H(p)$ denotes entropy (average ideal cost using $p$); $H(p, q)$ denotes cross-entropy (average ideal cost using $q$ on events drawn from $p$):

$$
H(p) = -\sum_i p_i \log_2 p_i, \qquad H(p, q) = -\sum_i p_i \log_2 q_i, \qquad D_{\mathrm{KL}}(p \,\|\, q) = H(p, q) - H(p).
$$

**Example:** $p = [0.9, 0.1]$, $q = [0.5, 0.5]$.

| Encoding | Bit costs (A, B) | Expected cost under $p$ |
|---|---|---|
| $p$ | (0.152, 3.322) | $0.9(0.152) + 0.1(3.322) \approx 0.469$ bits |
| $q$ | (1, 1) | 1 bit |

Encoding B using $p$ is more expensive, but B occurs only 10% of the time. The savings on A outweigh that expense: $D_{\mathrm{KL}}(p \,\|\, q) = 1 - 0.469 = 0.531$ bits. Both costs use event frequencies from $p$.

:::{admonition} Key intuition
:class: intuition

There is no inherently superior encoding distribution. The distribution from which events are sampled determines which encoding is optimal.
:::

## Non-negativity and direction

### Why is encoding using $q$ never more efficient than using $p$ when events are drawn from $p$?

Using natural logarithms throughout this proof, recall the inequality $\log x \leq x - 1$ for $x > 0$.

**Direct substitution**, $x = p_i / q_i$:

$$
D_{\mathrm{KL}}(p \,\|\, q) \leq \sum_i p_i \left( \frac{p_i}{q_i} - 1 \right) = \sum_i \frac{p_i^2}{q_i} - 1
$$

This produces an upper bound, but does not establish non-negativity.

**Inverse substitution**, $x = q_i / p_i$ (still proving $D_{\mathrm{KL}}(p \,\|\, q)$). We have only inverted the fraction inside the logarithm: $\log(p_i/q_i) = -\log(q_i/p_i)$. The minus sign preserves the original expression, and the weighting is still $p_i$. This is not reverse KL.

$$
\log \frac{q_i}{p_i} \leq \frac{q_i}{p_i} - 1 \quad\Longrightarrow\quad -\log \frac{q_i}{p_i} \geq 1 - \frac{q_i}{p_i}
$$

Multiplying by $p_i$ and summing gives the lower bound:

$$
\begin{aligned}
D_{\mathrm{KL}}(p \,\|\, q) &= -\sum_i p_i \log \frac{q_i}{p_i} \\
&\geq \sum_i p_i \left( 1 - \frac{q_i}{p_i} \right) = \sum_i (p_i - q_i) = 1 - 1 = 0.
\end{aligned}
$$

The weighting factor $p_i$ cancels the denominator, leaving the difference between two normalized probability distributions. Equality holds only when $p = q$. The proof assumes positive probabilities; the non-negativity result extends to distributions containing zeros.

Individual log-ratios can be negative: if $q_i > p_i$, that event is cheaper to encode using $q$. But the complete weighted sum cannot be negative. Because $D_{\mathrm{KL}}(p \,\|\, q) = H(p, q) - H(p) \geq 0$, we have $H(p, q) \geq H(p)$. With $p$ fixed, the minimum cross-entropy is achieved when $q = p$:

$$
\underset{q:\ \sum_i q_i = 1,\ q_i \geq 0}{\arg\min}\ H(p, q) = p.
$$

### Why does directionality matter?

If we reverse only the logarithmic ratio while retaining the original weighting:

$$
\sum_i p_i \log \frac{q_i}{p_i} = -D_{\mathrm{KL}}(p \,\|\, q) \leq 0
$$

To properly reverse KL, we must also reverse the weighting distribution:

$$
D_{\mathrm{KL}}(q \,\|\, p) = \sum_i q_i \log \frac{q_i}{p_i} \geq 0
$$

Both directions are non-negative but generally unequal. $D_{\mathrm{KL}}(p \,\|\, q)$ evaluates encoding with $q$ on samples from $p$; $D_{\mathrm{KL}}(q \,\|\, p)$ evaluates encoding with $p$ on samples from $q$.

:::{admonition} Key intuition
:class: intuition

The sampling distribution determines the weighting factor and the optimal encoding. Reversing KL requires changing both the weighting distribution and the orientation of the log-ratio.
:::

## Forward KL and reverse KL

From here the distributions are over whole completions, so we switch to the {doc}`site notation </post-training/notation>`: $p_\theta$ is the trainable model.

### Forward KL: supervised learning

Suppose you download a dataset of cybersecurity questions and professionally written answers. These answers were not generated by your current model. They come from an external data distribution, $y_i \sim p_{\text{data}}$.

You feed these existing sequences into your trainable model $p_\theta$ to calculate their probabilities. Since the samples originate from $p_{\text{data}}$, KL divergence is weighted by $p_{\text{data}}$:

$$
D_{\mathrm{KL}}(p_{\text{data}} \,\|\, p_\theta) = \mathbb{E}_{y \sim p_{\text{data}}}\left[ \log p_{\text{data}}(y) - \log p_\theta(y) \right].
$$

Since $p_{\text{data}}$ is fixed, $\log p_{\text{data}}(y)$ does not depend on the trainable weights $\theta$. Therefore, minimizing forward KL is equivalent to minimizing

$$
-\mathbb{E}_{y \sim p_{\text{data}}}\left[ \log p_\theta(y) \right].
$$

This is the cross-entropy objective. You do not need to know the actual probabilities $p_{\text{data}}(y)$ to optimize it; having samples is sufficient. For a given observed sequence, the negative log-probability is its negative log-likelihood (NLL).

### Reverse KL: RLHF

Now you do not obtain the completions from an external dataset. Your current model weights generate the completions, $y_i \sim p_\theta$, so we use $p_\theta$ as the weighting distribution:

$$
D_{\mathrm{KL}}(p_\theta \,\|\, p_{\text{ref}}) = \mathbb{E}_{y \sim p_\theta}\left[ \log p_\theta(y) - \log p_{\text{ref}}(y) \right].
$$

Here $p_{\text{ref}}$ is the frozen reference model, rather than the training-data distribution. The reverse KL penalty regularizes the behaviour of the current policy while rewards determine which behaviours to encourage.

Both the reward and reverse KL can be estimated using the rollouts already generated by the current model. Forward KL could also be used as a regularizer, but it would define a different objective and would not share the same sampling distribution directly.

| | Forward KL | Reverse KL |
|---|---|---|
| Completion source | External data | Current model |
| Trainable distribution | Second argument | First argument |
| Purpose | Match target data | Regularize generated behaviour |

### Can we estimate forward KL using model samples?

Yes, with importance sampling, provided $p_\theta(y) > 0$ wherever $p_{\text{data}}(y) > 0$ and we can evaluate the ratio $p_{\text{data}}(y)/p_\theta(y)$. Then

$$
D_{\mathrm{KL}}(p_{\text{data}} \,\|\, p_\theta) = \mathbb{E}_{y \sim p_{\text{data}}}\left[ \log \frac{p_{\text{data}}(y)}{p_\theta(y)} \right] = \mathbb{E}_{y \sim p_\theta}\left[ \frac{p_{\text{data}}(y)}{p_\theta(y)} \log \frac{p_{\text{data}}(y)}{p_\theta(y)} \right].
$$

The importance weight restores the original weighting: $p_\theta(y)\, p_{\text{data}}(y)/p_\theta(y) = p_{\text{data}}(y)$. PPO uses the same idea to reweight actions sampled from an earlier policy.

:::{admonition} Key intuition
:class: intuition

Forward KL: learn from what the fixed target produces. Reverse KL: regularize what your own model produces. Encoding optimality does not imply superior model performance. The direction follows the distribution whose behaviour the objective evaluates.
:::
