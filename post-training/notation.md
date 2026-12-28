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

The {doc}`policy gradient chapters <policy-gradient/foundations>` use reinforcement learning notation, and count tokens from 0 instead of 1:

| Symbol | Meaning |
|---|---|
| $y_0, \ldots, y_T$ | The generated tokens, where $T$ is the index of the last one |
| $s_t$, $a_t$ | The prefix $(x, y_{<t})$ and the token chosen next, $y_t$ |
| $\tau$, $p_\theta(\tau)$ | A whole trajectory (prompt and completion) and its probability |
| $r_t$, $G_t$ | The reward at one step, and the return from step $t$ onwards |
| $V^\pi$, $Q^\pi$, $A^\pi$ | State value, action value and advantage under policy $\pi$ |
| $V_\phi$ | The learned critic, which approximates $V^\pi$ |
| $\epsilon(s)$, $\epsilon$ | The critic's error in {doc}`policy-gradient/estimation`, the clipping range in {doc}`policy-gradient/ppo` |

In general reinforcement learning, a trajectory also includes the environment's transition probability $p(s_{t+1} \mid s_t, a_t)$. For a language model that step is deterministic: it appends the chosen token. So it drops out of the product.

:::{note}
Papers often write $\pi(y \mid x)$ for a whole completion, including the DPO paper. Here that is $p(y \mid x)$.
:::
