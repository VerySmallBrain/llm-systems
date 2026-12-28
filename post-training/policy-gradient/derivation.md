# Policy gradient derivation

:::{admonition} Overview
:class: overview

- The log-derivative identity turns the gradient of an expectation into an expectation we can sample.
- The trajectory's log-probability gradient splits into one term per generated token.
- Rewards received before a token was chosen drop out, leaving the return-to-go as its credit.
:::

## Conceptual progression

::::::{container} sketch-chart
:::::{container} row
::::{container} box
**Policy objective**

$J(\theta)=\mathbb E_\tau[R(\tau)]$
::::
:::::
:::::{container} row
::::{container} box
**Differentiate and recover the sampling distribution**

$\nabla_\theta p_\theta=p_\theta\nabla_\theta\log p_\theta$

$\nabla_\theta J=\mathbb E_\tau[R(\tau)\nabla_\theta\log p_\theta(\tau)]$
::::
:::::
:::::{container} row
::::{container} box
**Monte Carlo estimation**

$\hat g_B=\frac1B\sum_i f(\tau_i)$

$f=R\nabla_\theta\log p_\theta$

Unbiased gradient estimate
::::
::::{container} box
**Trajectory factorisation**

$p_\theta(y\mid x)=\prod_t\pi_\theta$

$\nabla_\theta\log p_\theta(\tau)=\sum_t\nabla_\theta\ell_t$

Token-level decomposition
::::
:::::
:::::{container} row
::::{container} box
**Action-level policy gradient**

$\nabla_\theta J=\mathbb E_\tau\left[\sum_t R\nabla_\theta\ell_t\right]$

$\hat g_B=\frac1B\sum_{i,t}R_i\nabla_\theta\ell_{i,t}$
::::
:::::
:::::{container} row
::::{container} box
**Fixed-batch problem → surrogate objective**

$\nabla_\theta\hat J_{\mathrm{MC}}=0$

$J_{\mathrm{surr}}=\frac1B\sum_{i,t}R_i\ell_{i,t}$

Construct an objective with the required gradient
::::
:::::
:::::{container} row
::::{container} box
**General learning weight**

$R(\tau)\nabla_\theta\ell_t\longrightarrow\Psi_t\nabla_\theta\ell_t$

Can we improve action-level credit assignment?
::::
:::::
:::::{container} row
::::{container} box
**Conditional zero-mean score**

$\mathbb E_\pi[\nabla_\theta\ell_t\mid S_t]=0$

Subtract known quantities without changing the expected gradient
::::
:::::
:::::{container} row
::::{container} box
**Return-to-go**

$R(\tau)=\sum_{k<t}r_k+G_t$

$\mathbb E_\pi[R\nabla_\theta\ell_t]=\mathbb E_\pi[G_t\nabla_\theta\ell_t]$
::::
:::::
:::::{container} row
::::{container} box plain
**Next: improving the credit function**

$G_t\longrightarrow A^\pi(s_t,a_t)$

{doc}`Properties of the true advantage <advantage>`
::::
:::::
::::::

## The policy objective

A trajectory $\tau$ (tau) records one complete interaction with the environment. For an LLM, the prompt and generated completion determine the trajectory. Both lengths can vary across trajectories.

Let $p_\theta(\tau)$ denote the probability of trajectory $\tau$ and $R(\tau)$ its total return. Omitting KL regularisation, we maximise expected return. For this derivation set $\gamma=1$, so $R(\tau)=G_0=\sum_{t=0}^T r_t$.

(eq-9)=
$$
J(\theta)=\mathbb E_{\tau\sim p_\theta}[R(\tau)]\tag{9}
$$

(eq-10)=
$$
J(\theta)=\int p_\theta(\tau)R(\tau)\,d\tau.\tag{10}
$$

For discrete trajectories the integral becomes a sum. With a fixed reward function, changing $\theta$ alters how often each trajectory occurs while leaving its return unchanged.

## Policy-induced trajectory distribution

In reinforcement learning, a trajectory $\tau=(s_0,a_0,s_1,\ldots,a_T,s_{T+1})$ is a sequence of states and actions. The policy $\pi_\theta(\cdot\mid s_t)$ is a distribution over actions in state $s_t$. After $a_t$, the environment produces $s_{t+1}$.

$$
s_0\xrightarrow{a_0}s_1\xrightarrow{a_1}\cdots\xrightarrow{a_{T-1}}s_T\xrightarrow{a_T}s_{T+1}.
$$

Here $T$ indexes the last action, giving $T+1$ actions and $T+2$ states, including the initial state $s_0$.

By assigning action probabilities at each step, the policy induces a distribution $p_\theta(\cdot)$ over trajectories.

(eq-11)=
$$
p_\theta(\tau)=d_0(s_0)\prod_{t=0}^T\pi_\theta(a_t\mid s_t)p(s_{t+1}\mid s_t,a_t).\tag{11}
$$

The probability of a complete trajectory is the probability of starting in its initial state, multiplied by the probability of selecting each recorded action and subsequently reaching each recorded state. For an LLM, the initial-state probability describes prompt selection; the policy probabilities describe token selection; the transition probabilities account for how the state changes after each selected token. Once a token is selected, the next prefix is determined.

## Translating RL notation into LLM notation

| RL notation | LLM interpretation |
| --- | --- |
| $s_0$ | Initial prompt $x$. |
| $s_t$ | Prompt and all previously generated tokens. |
| $a_t$ | Next token selected by the LLM. |
| $\pi_\theta(a_t\mid s_t)$ | Conditional probability of selecting that token. |
| $p(s_{t+1}\mid s_t,a_t)$ | Probability of transitioning to the next state. |
| $\tau$ | Complete generation trajectory. |

For an LLM generating tokens $y_0,\ldots,y_T$ (using zero-based indexing),

$$
s_t=(x,y_0,\ldots,y_{t-1}),\qquad a_t=y_t.
$$

Therefore,

$$
\pi_\theta(a_t\mid s_t)=\pi_\theta(y_t\mid x,y_{<t}).
$$

## Why does the state transition probability disappear?

In general RL, an action does not necessarily determine the next state: a robot moving forward may slip and reach a different position. The transition probability is included to account for this uncertainty.

The LLM samples $y_t$ from its next-token distribution. Appending $y_t$ to the prefix then determines the next state $s_{t+1}=(x,y_0,\ldots,y_t)$ with certainty.

$$
p(s_{t+1}\mid s_t,a_t)=1.
$$

## Connecting trajectory and sequence probabilities

Condition on $x$ to remove $d_0(s_0)$; substitute the token probability and transition factor 1 derived above:

$$
\begin{aligned}
p_\theta(\tau)&=d_0(s_0)\prod_{t=0}^T\pi_\theta(a_t\mid s_t)p(s_{t+1}\mid s_t,a_t)\\
p_\theta(\tau\mid x)&=\prod_{t=0}^T[\pi_\theta(y_t\mid x,y_{<t})\cdot1].
\end{aligned}
$$

With prompt $x$ fixed, each completion determines a unique trajectory, so $p_\theta(\tau\mid x)=p_\theta(y\mid x)$:

$$
p_\theta(y\mid x)=\prod_{t=0}^T\pi_\theta(y_t\mid x,y_{<t}).
$$

:::{admonition} Key intuition
:class: intuition

In autoregressive language generation, the uncertainty lies in which token is selected, not in what happens to the sequence once that token is selected.
:::

## Differentiating the expectation

For a fixed trajectory, the return has no explicit dependence on the policy parameters. Assuming we can differentiate under the integral, the product rule gives

(eq-12)=
```{math}
:nowrap:

\begin{equation}
\begin{aligned}
\nabla_\theta J(\theta)&=\int [R(\tau)\nabla_\theta p_\theta(\tau)+p_\theta(\tau)\underbrace{\nabla_\theta R(\tau)}_{0}]\,d\tau\\
&=\int \nabla_\theta p_\theta(\tau)R(\tau)\,d\tau.
\end{aligned}\tag{12}
\end{equation}
```

The trajectory probability is a scalar, whereas its gradient is a vector with one component per model parameter. Each component describes how the probability of generating that particular trajectory changes in response to a change in the corresponding parameter. Multiplying this vector by the trajectory's return weights that sensitivity by the desirability of the outcome.

For a single LLM completion, we can compute both the probability gradient and the log-probability gradient. The difficulty lies in summing over all possible completions.

We can sample trajectories from $p_\theta(\tau)$. Its gradient $\nabla_\theta p_\theta(\tau)$ can have negative components and sums to zero over trajectories. It is not a probability distribution. How do we get an expectation under $p_\theta$?

## Recovering the sampling distribution

For $p_\theta(\tau)>0$, the chain rule gives the log-derivative identity

(eq-13)=
$$
\nabla_\theta\log p_\theta(\tau)=\frac{\nabla_\theta p_\theta(\tau)}{p_\theta(\tau)}
\quad\Rightarrow\quad
\nabla_\theta p_\theta(\tau)=p_\theta(\tau)\nabla_\theta\log p_\theta(\tau).\tag{13}
$$

Substituting this identity recovers an expectation under the original sampling distribution.

(eq-14)=
```{math}
:nowrap:

\begin{equation}
\begin{aligned}
\nabla_\theta J(\theta)&=\int \nabla_\theta p_\theta(\tau)R(\tau)\,d\tau\\
&=\int\underbrace{p_\theta(\tau)}_{\text{sampling distribution}}\underbrace{R(\tau)\nabla_\theta\log p_\theta(\tau)}_{f(\tau)}\,d\tau\\
&=\mathbb E_{\tau\sim p_\theta}[R(\tau)\nabla_\theta\log p_\theta(\tau)].
\end{aligned}\tag{14}
\end{equation}
```

The log-derivative identity allows us to express the gradient as an expectation under the original trajectory distribution. The quantity being averaged is now the realised return multiplied by the gradient of the trajectory's log-probability. Since we can sample from this distribution, we can estimate the expectation using Monte Carlo sampling, as developed in the next section.

## Monte Carlo estimation

Draw $B$ independent trajectories $\tau_i\sim p_\theta$. For discrete trajectories, let $n_\tau$ count occurrences of trajectory $\tau$. For any integrable $f$,

$$
\underbrace{\mathbb E_{\tau\sim p_\theta}[f(\tau)]=\sum_\tau p_\theta(\tau)f(\tau)}_{\text{exact expectation}}\approx\underbrace{\frac1B\sum_{i=1}^B f(\tau_i)=\sum_\tau\frac{n_\tau}{B}f(\tau)}_{\text{Monte Carlo estimate}}.
$$

By the law of large numbers, each observed frequency approaches its probability as the batch grows.

Multiply each trajectory's log-probability gradient by its return. Average the $B$ resulting vectors.

$$
f(\tau_i)=R(\tau_i)\nabla_\theta\log p_\theta(\tau_i),\qquad \hat g_B=\frac1B\sum_{i=1}^B f(\tau_i),\qquad \tau_i\sim p_\theta.
$$

## Why is the Monte Carlo estimator unbiased even for one trajectory?

Hold the policy fixed and take the expectation over all possible batches of size $B$. By linearity,

$$
\begin{aligned}
\mathbb E_{\tau_1,\ldots,\tau_B\sim p_\theta}[\hat g_B]&=\frac1B\sum_{i=1}^B\mathbb E_{\tau_i\sim p_\theta}[f(\tau_i)]\\
&=\frac1B\sum_{i=1}^B\nabla_\theta J(\theta)=\nabla_\theta J(\theta).
\end{aligned}
$$

One batch may contain more high-return trajectories than another, so their gradient estimates can differ. For any batch size, the expected estimate equals the true gradient.

:::{admonition} Key intuition
:class: intuition

Sampling from the policy accounts for trajectory probabilities through how often each trajectory occurs. Estimate the policy gradient by averaging the reward-weighted log-probability gradients.
:::

## Estimating the gradient from sampled trajectories

Apply the Monte Carlo approximation above using $B$ trajectories $\tau_i\sim p_\theta$.

$$
\nabla_\theta J(\theta)\approx\frac1B\sum_{i=1}^B R(\tau_i)\nabla_\theta\log p_\theta(\tau_i).
$$

## Expressing the trajectory gradient through states and actions

For an LLM, the sum runs over the $T+1$ generated tokens $a_t=y_t$. The prompt forms the initial state $s_0=x$. Taking logarithms of the trajectory factorisation [(11)](#eq-11) converts the product into sums.

(eq-15)=
$$
\log p_\theta(\tau)=\log d_0(s_0)+\sum_{t=0}^T\log\pi_\theta(a_t\mid s_t)+\sum_{t=0}^T\log p(s_{t+1}\mid s_t,a_t).\tag{15}
$$

Taking the logarithm of the LLM completion probability:

$$
\log p_\theta(y\mid x)=\sum_{t=0}^T\log\pi_\theta(y_t\mid x,y_{<t}).
$$

This is the same sequence log-probability encountered in DPO and KL divergence.

By linearity of differentiation, the gradient of a sum is the sum of the gradients. With sampled states and actions fixed, only the policy terms depend on $\theta$.

(eq-16)=
```{math}
:nowrap:

\begin{equation}
\begin{aligned}
\nabla_\theta\log p_\theta(\tau)&=\underbrace{\nabla_\theta\log d_0(s_0)}_0+\sum_{t=0}^T\nabla_\theta\log\pi_\theta(a_t\mid s_t)\\
&\quad+\underbrace{\sum_{t=0}^T\nabla_\theta\log p(s_{t+1}\mid s_t,a_t)}_0\\
&=\sum_{t=0}^T\nabla_\theta\log\pi_\theta(a_t\mid s_t).
\end{aligned}\tag{16}
\end{equation}
```

## From sequence log-probability to its gradient

The initial state distribution and environment transition probabilities do not depend on the policy parameters $\theta$, so their derivatives with respect to $\theta$ vanish, even for stochastic transitions. For ordinary LLM generation, removing the prompt's log-probability therefore leaves the gradient unchanged.

$$
\nabla_\theta\log p_\theta(\tau)=\underbrace{\nabla_\theta\log d_0(s_0)}_0+\nabla_\theta\log p_\theta(\tau\mid x)=\sum_{t=0}^T\nabla_\theta\log\pi_\theta(y_t\mid x,y_{<t}).
$$

## The action-level policy gradient

Substituting [(16)](#eq-16) into the exact expectation [(14)](#eq-14) gives

(eq-17)=
$$
\nabla_\theta J(\theta)=\mathbb E_{\tau\sim p_\theta}\left[\sum_{t=0}^T R(\tau)\nabla_\theta\log\pi_\theta(a_t\mid s_t)\right].\tag{17}
$$

For each possible trajectory, we accumulate the log-probability gradients of its individual actions, weighting each by the same realised trajectory return. The outer expectation averages these return-weighted gradient vectors across all possible trajectories according to their generation probabilities.

## Why can't we differentiate the average return directly?

Trajectory $\tau_i$ has its own final action index $T_i$. We sum over its $T_i+1$ actions, then average over the $B$ sampled trajectories. Each completion contains $T_i+1$ generated tokens, excluding prompt tokens.

$$
\nabla_\theta J(\theta)\approx\hat g_B=\frac1B\sum_{i=1}^B\sum_{t=0}^{T_i}R(\tau_i)\nabla_\theta\log\pi_\theta(a_{i,t}\mid s_{i,t}).
$$

We seek an objective whose gradient equals $\hat g_B$, the Monte Carlo estimate of $\nabla_\theta J(\theta)$.

The Monte Carlo estimate $\hat J_{\mathrm{MC}}$ is unbiased for $J(\theta)$, but its gradient for a fixed batch is zero.

$$
\hat J_{\mathrm{MC}}=\frac1B\sum_{i=1}^B R(\tau_i),\qquad \mathbb E[\hat J_{\mathrm{MC}}]=J(\theta),\qquad \nabla_\theta\hat J_{\mathrm{MC}}=0\quad\text{(fixed batch)}.
$$

## The surrogate objective

Working backwards from $\hat g_B$, observe that the sampled actions and returns are fixed, yet the policy log-probabilities of those actions still depend on $\theta$. We therefore weight each log-probability by the trajectory's return and sum over actions to form a surrogate objective for gradient ascent.

$$
J_{\mathrm{surr}}(\theta)=\frac1B\sum_{i=1}^B\sum_{t=0}^{T_i}R(\tau_i)\log\pi_\theta(a_{i,t}\mid s_{i,t}),\qquad \nabla_\theta J_{\mathrm{surr}}=\hat g_B.
$$

At the sampling policy, its gradient matches the estimate. Its value need not estimate expected return.

For sequence-level weights, the corresponding PyTorch pattern is:

```python
seq_log_probs = (token_log_probs * completion_mask).sum(dim=-1)
loss = -(seq_log_probs * weights.detach()).mean()
loss.backward()
```

Here token_log_probs and completion_mask have shape [B,L], and weights has shape [B]. The log-probabilities must be differentiable with respect to the current model; the weights are fixed. The mask excludes prompt and padding positions. The negative sign converts gradient ascent into loss minimisation. For token-specific weights, multiply before summing over tokens.

## A common form for policy gradient algorithms

Let $\Psi_t$ weight the log-probability gradient of action $a_t$. Generalising equation [(17)](#eq-17) gives the form below; equality to the true gradient requires an appropriate choice of weight.

## Individual token gradient contributions

For a given prompt $x$, the state $s_t=(x,y_{<t})$ is the prefix and the action $a_t=y_t$ is the sampled token. Write $\ell_t=\log\pi_\theta(a_t\mid s_t)$. For $t>T$, define the token’s gradient contribution to be zero.

(eq-18)=
$$
\nabla_\theta J(\theta)=\mathbb E_{\tau\sim p_\theta}\left[\sum_{t=0}^T\underbrace{\Psi_t}_{\text{credit}}\underbrace{\nabla_\theta\ell_t}_{\text{direction}}\right].\tag{18}
$$

The learning weight is a scalar associated with the sampled action; the log-probability gradient is a vector in model-parameter space. A positive weight scales the direction of increasing the sampled action's log-probability; a negative weight reverses that direction. Summing these weighted vectors over the trajectory and averaging across trajectories determines the overall policy gradient.

We will compare six choices for $\Psi_t$ in this chapter and the next two — total return, return-to-go, baselined return, action value, advantage and temporal difference (TD) residual. Each choice must be checked for bias, especially when it uses a learned prediction.

:::{admonition} Key intuition
:class: intuition

Setting $\Psi_t=R(\tau)$ in Equation [(18)](#eq-18) recovers Equation [(17)](#eq-17). The Monte Carlo gradient estimate is unbiased, but every token receives credit for the entire return, even for rewards observed before it was sampled.
:::

**Why past rewards drop out.** With $\gamma=1$, split this return just before drawing $a_t$. Since $r_t$ follows the draw, it belongs to $G_t$.

$$
R(\tau)=\underbrace{\sum_{k=0}^{t-1}r_k}_{\text{past rewards}}
+\underbrace{\sum_{k=t}^T r_k}_{G_t\text{ (return-to-go)}}.
$$

Given the history $H_t=(S_t,r_0,\ldots,r_{t-1})$, past rewards are fixed and the policy still draws the next token from $\pi_\theta(\cdot\mid S_t)$. By the zero-mean score identity,

$$
\begin{aligned}
&\mathbb E_{\pi_\theta}[(R(\tau)-G_t)\nabla_\theta\ell_t\mid H_t]\\
&=\left(\sum_{k<t}r_k\right)
\underbrace{\mathbb E_{\pi_\theta}[\nabla_\theta\ell_t\mid H_t]}_{0}=0.
\end{aligned}
$$

Past rewards can be nonzero. Their expected contribution to the current action’s gradient vanishes. Averaging over histories by the tower property gives

$$
\mathbb E_{\pi_\theta}[R(\tau)\nabla_\theta\ell_t]
=\mathbb E_{\pi_\theta}[G_t\nabla_\theta\ell_t].
$$

**From the full return to the return-to-go.** This identity justifies setting $\Psi_t=G_t$ in Equation [(18)](#eq-18). Summing over time steps gives

$$
\nabla_\theta J(\theta)=\mathbb E_{\tau\sim p_\theta}\left[\sum_{t=0}^T G_t\nabla_\theta\ell_t\right].
$$

**Can we improve credit assignment further?** The return-to-go tells us what followed the selected action. How does that return compare with what the policy typically achieves from the same prefix?

## Sources

These notes work through chapter 6 of Nathan Lambert's [RLHF Book](https://rlhfbook.com/).
