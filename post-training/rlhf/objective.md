# The RLHF objective

:::{admonition} Overview
:class: overview

- RLHF maximizes expected reward minus a KL penalty that keeps the model near a frozen reference.
- $p(\cdot \mid x)$ means the whole distribution over completions, not one completion's probability.
- Both terms can be estimated from the same sampled completions.
:::

## What does $p(\cdot \mid x)$ mean?

Let $x$ be the prompt and $y = (y_1, \ldots, y_L) \in \mathcal{V}^L$ a completion of length $L$, with vocabulary size $V = |\mathcal{V}|$. $p(y \mid x)$ is the probability of one particular completion. In contrast, $p(\cdot \mid x)$ denotes the entire probability distribution over all possible completions. For example, if $\mathcal{V} = \{A, B\}$ and $L = 2$:

$$
p(\cdot \mid x) = \big[\, p(AA \mid x),\ p(AB \mid x),\ p(BA \mid x),\ p(BB \mid x) \,\big]
$$

$$
\underbrace{y \in \mathcal{V}^L}_{\text{one completion}} \qquad \underbrace{p(\cdot \mid x) \in \mathbb{R}^{V^L}}_{\text{distribution over all completions}}
$$

## How does the dot relate to sequence-level KL?

KL takes two distributions as arguments. Expanding the notation gives the sequence-level KL from {doc}`/post-training/kl/monte-carlo`:

$$
D_{\mathrm{KL}}\big(p_\theta(\cdot \mid x) \,\|\, p_{\text{ref}}(\cdot \mid x)\big) = \sum_{y \in \mathcal{V}^L} p_\theta(y \mid x) \log \frac{p_\theta(y \mid x)}{p_{\text{ref}}(y \mid x)}
$$

## How do we interpret the full RLHF objective?

Making the expectation over prompts explicit, we maximize expected reward minus a KL penalty:

$$
\max_{\theta}\ \mathbb{E}_{x \sim \mathcal{D}} \Big[ \underbrace{\mathbb{E}_{y \sim p_\theta(\cdot \mid x)}[r_\phi(x, y)]}_{\text{expected reward}} - \underbrace{\beta\, D_{\mathrm{KL}}\big(p_\theta(\cdot \mid x) \,\|\, p_{\text{ref}}(\cdot \mid x)\big)}_{\text{KL penalty}} \Big]
$$

Here $\mathcal{D}$ is the prompt distribution, $r_\phi(x, y)$ is the reward for a prompt–completion pair and $\beta$ controls the penalty strength. For a fixed prompt $x$, both terms expand into one sum over the same completion space:

$$
\sum_{y \in \mathcal{V}^L} p_\theta(y \mid x) \left[ r_\phi(x, y) - \beta \log \frac{p_\theta(y \mid x)}{p_{\text{ref}}(y \mid x)} \right]
$$

## How is this computed in practice?

Enumerating $V^L$ possible completions is intractable for realistic $L$. Instead, sample $N$ completions $y^{(1)}, \ldots, y^{(N)} \sim p_\theta(\cdot \mid x)$ and estimate the objective for the prompt:

$$
\frac{1}{N} \sum_{i=1}^{N} \left[ r_\phi(x, y^{(i)}) - \beta \log \frac{p_\theta(y^{(i)} \mid x)}{p_{\text{ref}}(y^{(i)} \mid x)} \right]
$$

Sampling frequencies supply the weights $p_\theta(y \mid x)$: $N$ counts completions, $L$ counts tokens.

:::{admonition} Key intuition
:class: intuition

The dot is not a mathematical operation. It leaves the completion argument unspecified, so $p(\cdot \mid x)$ denotes the whole distribution over $\mathcal{V}^L$, not a single completion. Reward and KL use the same sampling perspective.
:::
