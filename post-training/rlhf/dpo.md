# From the optimal policy to DPO

:::{admonition} Overview
:class: overview

- DPO learns from preference pairs without an explicit reward model.
- Rearranging the optimal policy writes the reward as a log-ratio, and the intractable $Z(x)$ cancels within a pair.
- The two log-ratios in the loss are implicit rewards, not KL divergences.
:::

DPO uses a trainable policy and a frozen reference policy. The DPO paper writes $\pi(y \mid x)$ for a whole completion; here that is $p(y \mid x)$, as in the {doc}`site notation </post-training/notation>`.

## Rearrange the optimal policy to express the reward

Taking logarithms of the {doc}`optimal policy <optimal-policy>` and rearranging:

$$
\log p^*(y \mid x) = \log p_{\text{ref}}(y \mid x) + \frac{r_\phi(x, y)}{\beta} - \log Z(x)
$$

$$
r_\phi(x, y) = \beta \log \frac{p^*(y \mid x)}{p_{\text{ref}}(y \mid x)} + \beta \log Z(x)
$$

Computing $Z(x)$ over the entire completion space is intractable, but it cancels for two completions of the same prompt.

## Why are there two log-ratios?

A preference pair contains a preferred completion $y_w$ and a rejected completion $y_l$ for the same prompt $x$. The {doc}`Bradley–Terry model </post-training/reward/bradley-terry>` defines the probability of preferring the winner as

$$
P(y_w \succ y_l \mid x) = \sigma(r_w - r_l), \qquad \sigma(z) = \frac{1}{1 + e^{-z}}.
$$

Substitute $r_w = r_\phi(x, y_w)$ and $r_l = r_\phi(x, y_l)$ using the reward equation above:

$$
\begin{aligned}
r_w - r_l &= \beta \log \frac{p^*(y_w \mid x)}{p_{\text{ref}}(y_w \mid x)} - \beta \log \frac{p^*(y_l \mid x)}{p_{\text{ref}}(y_l \mid x)} + \underbrace{\beta \log Z(x) - \beta \log Z(x)}_{0} \\
&= \beta \log \frac{p^*(y_w \mid x)}{p_{\text{ref}}(y_w \mid x)} - \beta \log \frac{p^*(y_l \mid x)}{p_{\text{ref}}(y_l \mid x)}.
\end{aligned}
$$

## Arrive at the DPO loss: what is actually computed?

The reward and its optimal policy $p^*$ are unknown. We approximate $p^*$ with a trainable policy $p_\theta$ and fit it by maximising the likelihood of observed preferences. The negative log-likelihood for one pair is

$$
\mathcal{L}_{\text{DPO}}(\theta) = -\log \sigma \left( \beta \log \frac{p_\theta(y_w \mid x)}{p_{\text{ref}}(y_w \mid x)} - \beta \log \frac{p_\theta(y_l \mid x)}{p_{\text{ref}}(y_l \mid x)} \right)
$$

Average this loss over preference pairs. Both models score the same $y_w$ and then the same $y_l$: four sequence log-probabilities, two log-ratios. The $\beta$-scaled ratios are implicit reward scores, up to a shared prompt-dependent constant, not outputs of a reward model. Only $p_\theta$ is updated; the frozen reference scores can be precomputed.

## Are these two KL divergences?

No. Each log-ratio compares **one completion under two models**. Exact KL is the expectation of that same ratio over all possible completions:

$$
\underbrace{\sum_{y \in \mathcal{V}^L} p_\theta(y \mid x) \log \frac{p_\theta(y \mid x)}{p_{\text{ref}}(y \mid x)}}_{\text{exact KL: all possible completions}} \qquad\quad \underbrace{\log \frac{p_\theta(y_w \mid x)}{p_{\text{ref}}(y_w \mid x)}}_{\text{one DPO log-ratio}}
$$

| Quantity | Completions per prompt | Models |
|---|---|---|
| Individual DPO log-ratio | 1 | 2 |
| Full DPO loss | 2 (preferred and rejected) | 2 |
| Monte Carlo KL | $N$ sampled | 2 |
| Exact KL | $V^L$ possible (fixed length) | 2 |

Sequence log-probabilities sum over observed tokens; the two completions may have different lengths.

:::{admonition} Key intuition
:class: intuition

DPO increases the winner's relative log-probability compared with the loser's, using the same frozen reference as the baseline. The two ratios are implicit reward scores, not KL divergences. The original KL regularization enters through the derivation.
:::
