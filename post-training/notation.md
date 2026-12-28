# Notation

One rule covers most of the site: $p$ is a whole sequence, $\pi$ is one token step.

$$
p_\theta(y \mid x) = \prod_{t=1}^{L} \pi_\theta(y_t \mid x, y_{<t})
$$

| Symbol | Meaning |
|---|---|
| $x$, $y$ | A prompt and a completion $y = (y_1, \ldots, y_L)$ |
| $\pi_\theta(y_t \mid x, y_{<t})$ | One-step policy: the probability of the next token |
| $p_\theta(y \mid x)$ | Probability of a whole completion under the trainable model |
| $\pi_{\text{ref}}$, $p_{\text{ref}}$ | The same two quantities for the frozen reference model |
| $p_{\text{data}}$ | The distribution that produced a fixed dataset |
| $p$, $q$ | Any two distributions, in the general theory of {doc}`kl/divergence` |
| $\mathcal{V}$, $V$ | The vocabulary and its size |
| $r$ | A scalar reward |
| $K$ | Completions per prompt in ranking chapters, annotated steps in {doc}`reward/process` |

In general reinforcement learning, a trajectory also includes the environment's transition probability $p(s_{t+1} \mid s_t, a_t)$. For a language model that step is deterministic: it appends the chosen token. So it drops out of the product.

:::{note}
Papers often write $\pi(y \mid x)$ for a whole completion, including the DPO paper. Here that is $p(y \mid x)$.
:::
