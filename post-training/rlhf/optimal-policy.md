# The optimal policy

:::{admonition} Overview
:class: overview

- The RLHF objective has a closed-form solution when we optimize the completion probabilities directly.
- The answer is the reference distribution, reweighted by $e^{r/\beta}$ and normalized.
- Smaller $\beta$ chases reward; larger $\beta$ stays near the reference.
:::

## How can we solve the original RLHF objective analytically?

For a fixed prompt $x$, maximize expected reward minus the KL penalty over the completion space:

$$
\max_{p}\ \sum_{y \in \mathcal{V}^L} p(y \mid x) \left[ r_\phi(x, y) - \beta \log \frac{p(y \mid x)}{p_{\text{ref}}(y \mid x)} \right]
$$

Let $i$ index an entire possible completion $y_i$. For this derivation only, use the shorthand $p_i = p_{\text{ref}}(y_i \mid x)$ for the fixed reference, $q_i = p(y_i \mid x)$ for the policy we are solving for, and $r_i = r_\phi(x, y_i)$. The reference probabilities and rewards are fixed; optimize $q_i$:

$$
J(q) = \sum_i q_i r_i - \beta \sum_i q_i \log \frac{q_i}{p_i}
$$

## Why do we need constrained optimization?

The probabilities must satisfy $\sum_i q_i = 1$ and $q_i \geq 0$. Assume a finite completion space, $p_i > 0$, finite rewards and $\beta > 0$. Introduce a Lagrange multiplier $\lambda$ for normalization:

$$
\mathcal{L}(q, \lambda) = \sum_i q_i r_i - \beta \sum_i q_i \log \frac{q_i}{p_i} + \lambda \left( \sum_i q_i - 1 \right)
$$

## Differentiate and solve for the stationary policy

The key derivative follows from the product rule:

$$
\frac{\partial}{\partial q_i} \left( q_i \log \frac{q_i}{p_i} \right) = \frac{\partial}{\partial q_i} (q_i \log q_i - q_i \log p_i) = \log \frac{q_i}{p_i} + 1
$$

Setting the derivative of the Lagrangian to zero and rearranging:

$$
\frac{\partial \mathcal{L}}{\partial q_i} = r_i - \beta \left( \log \frac{q_i}{p_i} + 1 \right) + \lambda = 0
$$

$$
\log \frac{q_i}{p_i} = \frac{r_i}{\beta} + \frac{\lambda}{\beta} - 1 \quad\Longrightarrow\quad q_i = p_i\, e^{r_i/\beta}\, \underbrace{e^{\lambda/\beta - 1}}_{C}
$$

## Determine the normalization constant and optimal policy

The factor $C$ is independent of $i$. Enforcing the probability constraint gives

$$
1 = C \sum_i p_i\, e^{r_i/\beta} \quad\Longrightarrow\quad C = \frac{1}{Z}, \qquad Z = \sum_i p_i\, e^{r_i/\beta}
$$

Returning to language model notation:

$$
p^*(y \mid x) = \frac{p_{\text{ref}}(y \mid x)\, e^{r_\phi(x, y)/\beta}}{Z(x)}, \qquad Z(x) = \sum_{y \in \mathcal{V}^L} p_{\text{ref}}(y \mid x)\, e^{r_\phi(x, y)/\beta}
$$

This is the unique global maximum: the objective is strictly concave in $q$ ($\partial^2 J / \partial q_i^2 = -\beta/q_i < 0$).

The ratio $q_i^*/p_i = e^{r_i/\beta}/Z$ increases with reward; normalization means that absolute probabilities cannot all increase simultaneously. Smaller $\beta$ concentrates probability on higher-reward completions; larger $\beta$ keeps the policy close to the reference. Equal rewards recover the reference exactly.

:::{admonition} Key intuition
:class: intuition

The optimal policy is the reference distribution exponentially reweighted by reward and then normalized. The solution optimizes probabilities over completions, not neural network weights directly. This is the bridge from KL-regularized RLHF to {doc}`DPO <dpo>`.
:::
