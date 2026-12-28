# Notation and equivalent representations

Start with the symbols. The numbered sections below them are a reference for the {doc}`policy gradient chapters <policy-gradient/foundations>`, to come back to when you reach them.

## Symbols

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

The policy gradient chapters count tokens from 0 instead of 1, so a completion is $(y_0, \ldots, y_T)$ and $T$ is the index of its last token. They also use:

| Symbol | Meaning |
|---|---|
| $V_\phi$ | The learned critic, which approximates the true value $V^\pi$ |
| $\epsilon(s)$ | The critic's error, in {doc}`policy-gradient/estimation` |
| $\epsilon$ | The clipping range, in {doc}`policy-gradient/ppo` |

## Appendix: the objective and its gradient

A compact reference consolidating the notation and equivalent representations of the true policy objective $J(\theta)$ and its true gradient $\nabla_\theta J(\theta)$ established in the chapters from {doc}`Mathematical foundations <policy-gradient/foundations>` to {doc}`Advantage estimation <policy-gradient/estimation>`.

**True** refers to the exact expectation over all possible trajectories and their policy-induced probabilities, as if the entire trajectory distribution were known, rather than an estimate from finitely many sampled trajectories. Value functions and advantages are likewise exact conditional expectations.

Throughout, assume an undiscounted episodic objective, a fixed reward function and a policy-independent initial-state distribution.

## 1. Three representations and their notation

### 1.1 RL — trajectory formulation

$\tau$ denotes a trajectory and $p_\theta(\tau)$ its policy-induced probability.

$$
\tau=(S_0,a_0,r_0,\ldots,S_T,a_T,r_T,S_{T+1})
$$

$$
R(\tau)=G_0=\sum_{k=0}^{T}r_k
$$

### 1.2 RL — state–action formulation

$S_t$ is the state, $a_t$ the selected action, and $r_t$ the immediate reward. The state distribution is $d_t^{\pi_\theta}$; the initial distribution is $d_0$.

$$
a_t\sim\pi_\theta(\cdot\mid S_t),\qquad S_t\sim d_t^{\pi_\theta}
$$

$$
G_t=\sum_{k=t}^{T}r_k
$$

$$
Q^\pi(s,a)=\mathbb E_\pi[G_t\mid S_t=s,a_t=a]
$$

$$
V^\pi(s)=\mathbb E_\pi[G_t\mid S_t=s]
$$

$$
A^\pi(s,a)=Q^\pi(s,a)-V^\pi(s)
$$

### 1.3 LLM — prompt and completion formulation

$x$ is the prompt, $y$ the completion, and $\mathcal D$ the prompt distribution. Each action is a generated token.

$$
x\sim\mathcal D,\qquad y=(a_0,\ldots,a_T)
$$

$$
S_0=x,\qquad S_t=(x,a_0,\ldots,a_{t-1})
$$

$$
p_\theta(\tau\mid x)=p_\theta(y\mid x)
$$

$$
p_\theta(y\mid x)=\prod_{t=0}^{T}\pi_\theta(a_t\mid S_t)
$$

$$
R(\tau)=R(x,y)
$$

## 2. Equivalent representations of the policy objective

### Trajectory and return-to-go representations

$$
\begin{aligned}J(\theta)&=\mathbb E_{\tau\sim p_\theta}[R(\tau)]\\&=\sum_\tau p_\theta(\tau)R(\tau)\\&=\mathbb E_{\pi_\theta}[G_0]\end{aligned}
$$

For continuous trajectories, replace the sum by an integral.

### Initial-state value representation

$$
\begin{aligned}J(\theta)&=\mathbb E_{S_0}[\mathbb E_{\pi_\theta}[G_0\mid S_0]]\\&=\mathbb E_{S_0\sim d_0}[V^{\pi_\theta}(S_0)]\\&=\sum_s d_0(s)V^{\pi_\theta}(s)\end{aligned}
$$

The tower property connects the trajectory objective to the value-function framework.

### LLM specialisation

$$
S_0=x,\qquad p_\theta(\tau\mid x)=p_\theta(y\mid x)
$$

$$
J_x(\theta)=\sum_yp_\theta(y\mid x)R(x,y)
$$

$$
\begin{aligned}J(\theta)&=\mathbb E_{x\sim\mathcal D}[J_x(\theta)]\\&=\mathbb E_{x\sim\mathcal D}[V^{\pi_\theta}(x)]\end{aligned}
$$

Here $\mathcal D$ is the prompt distribution. The fixed-prompt objective is conditional; the overall objective averages over prompts.

### Summary — equivalent objectives

$$
\boxed{\begin{aligned}J(\theta)&=\mathbb E_{\tau\sim p_\theta}[R(\tau)]\\&=\mathbb E_{\pi_\theta}[G_0]\\&=\mathbb E_{S_0\sim d_0}[V^{\pi_\theta}(S_0)]\\&=\sum_s d_0(s)V^{\pi_\theta}(s)\end{aligned}}
$$

$$
\boxed{\begin{aligned}J(\theta)&=\mathbb E_{x\sim\mathcal D}[V^{\pi_\theta}(x)]\\&=\mathbb E_{x\sim\mathcal D}[J_x(\theta)]\\&=\mathbb E_{x,y}[R(x,y)]\end{aligned}}
$$

In the last line, $x\sim\mathcal D$ and $y\sim p_\theta(\cdot\mid x)$.

## 3. Equivalent representations of the policy gradient

### 3.1 Trajectory-level gradient

Log-derivative identity:

$$
\nabla_\theta J(\theta)=\mathbb E_{\tau\sim p_\theta}[R(\tau)\nabla_\theta\log p_\theta(\tau)]
$$

For a fixed prompt:

$$
\nabla_\theta J_x(\theta)=\mathbb E_{y\sim p_\theta(\cdot\mid x)}[R(x,y)\nabla_\theta\log p_\theta(y\mid x)]
$$

### 3.2 Action-level gradient

Autoregressive factorisation:

$$
p_\theta(y\mid x)=\prod_{t=0}^{T}\pi_\theta(a_t\mid S_t)
$$

Define the policy score:

$$
u_t=\nabla_\theta\log\pi_\theta(a_t\mid S_t)
$$

$$
\nabla_\theta J(\theta)=\mathbb E_{\pi_\theta}\left[\sum_t R(\tau)u_t\right]
$$

### 3.3 Equivalent credit assignments

$$
\begin{aligned}\nabla_\theta J(\theta)&=\mathbb E_{\pi_\theta}\left[\sum_t R(\tau)u_t\right]\\&=\mathbb E_{\pi_\theta}\left[\sum_t G_tu_t\right]\\&=\mathbb E_{\pi_\theta}\left[\sum_t Q^{\pi_\theta}(S_t,a_t)u_t\right]\\&=\mathbb E_{\pi_\theta}\left[\sum_t A^{\pi_\theta}(S_t,a_t)u_t\right]\end{aligned}
$$

| Transformation | Justification |
| --- | --- |
| $R(\tau)\to G_t$ | Past rewards are fixed before the action; their expected score-weighted contribution vanishes. |
| $G_t\to Q^\pi$ | Conditional expectation and tower property. |
| $Q^\pi\to Q^\pi-V^\pi$ | Action-independent baseline cancellation. |

:::{note}
The credit assignments are not equal as random variables. Their expected score-weighted gradients are equal.
:::

### 3.4 Marginal state–action representation

Define the joint marginal:

$$
\mu_t^\theta(s,a)=d_t^{\pi_\theta}(s)\pi_\theta(a\mid s)
$$

$$
\nabla_\theta J(\theta)=\sum_t\mathbb E_{(S_t,a_t)\sim\mu_t^\theta}[A^{\pi_\theta}(S_t,a_t)u_t]
$$

Contributions after termination are zero.

### Summary — equivalent policy gradients

$$
\boxed{\begin{aligned}\nabla_\theta J(\theta)&=\mathbb E_\tau[R(\tau)\nabla_\theta\log p_\theta(\tau)]\\&=\mathbb E_\tau[\sum_t R(\tau)u_t]\\&=\mathbb E_\tau[\sum_t G_tu_t]\\&=\mathbb E_\tau[\sum_t Q^{\pi_\theta}(S_t,a_t)u_t]\\&=\mathbb E_\tau[\sum_t A^{\pi_\theta}(S_t,a_t)u_t]\\&=\sum_t\mathbb E_{\mu_t^\theta}[A^{\pi_\theta}(S_t,a_t)u_t]\end{aligned}}
$$

LLM completion representation:

$$
\boxed{\begin{aligned}\nabla_\theta J(\theta)&=\mathbb E_{x,y}[R(x,y)\nabla_\theta\log p_\theta(y\mid x)]\\&=\mathbb E_{x,y}[\sum_t R(x,y)u_t]\end{aligned}}
$$

Here $\tau\sim p_\theta$ and $u_t=\nabla_\theta\log\pi_\theta(a_t\mid S_t)$.
