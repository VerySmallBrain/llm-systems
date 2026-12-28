# Proximal policy optimisation (PPO)

:::{admonition} Overview
:class: overview

- Importance weighting lets one batch of rollouts support several policy updates.
- The surrogate matches the true gradient only at the rollout policy, and clipping discourages moving far from it.
- For RLHF, the reward model's score and a KL penalty become token-level rewards.
:::

## Conceptual progression

::::::{container} sketch-chart
:::::{container} row
::::{container} box
**Policy gradient with advantages**

$\nabla_\theta J=\sum_t\mathbb E_{\pi_\theta}[A^{\pi_\theta}\nabla_\theta\log\pi_\theta]$

The samples must come from the current policy
::::
:::::
:::::{container} row
::::{container} box goal
**Reuse the rollout data**

Problem: after an update, the old samples come from the wrong policy
::::
:::::
:::::{container} row
::::{container} box
**Importance-weighted surrogate**

$\rho_t=\pi_\theta/\pi_{\mathrm{old}}$

$L^{\mathrm{IS}}=\mathbb E_{\pi_{\mathrm{old}}}\left[\sum_t\rho_t\hat A_t\right]$

Reweight each action, keep the old states
::::
:::::
:::::{container} row
::::{container} box
**Gradients match at the start**

$\nabla_\theta L^{\mathrm{IS}}(\theta_{\mathrm{old}})=\nabla_\theta J(\theta_{\mathrm{old}})$

With exact advantages
::::
::::{container} box
**Objectives match nearby**

$J(\theta)-J(\theta_{\mathrm{old}})\approx L^{\mathrm{IS}}(\theta)$

While the state distributions stay similar
::::
:::::
:::::{container} row
::::{container} box goal
**Discourage excessive updates**

Problem: the match is only local, and repeated updates move away from it
::::
:::::
:::::{container} row
::::{container} box
**What the surrogate leaves out**

$\displaystyle\frac{p_\theta(S_t,a_t)}{p_{\mathrm{old}}(S_t,a_t)}=\underbrace{\prod_{u<t}\rho_u}_{\text{omitted}}\;\underbrace{\rho_t}_{\text{kept}}$

How the probability of the prefix has changed
::::
:::::
:::::{container} row
::::{container} box
**Clipped surrogate**

$L^{\mathrm{CLIP}}=\mathbb E_{\pi_{\mathrm{old}}}\left[\sum_t\min(\rho_t\hat A_t,\operatorname{clip}(\rho_t)\hat A_t)\right]$

No gain from pushing a ratio past the clipping range
::::
:::::
:::::{container} row
::::{container} box
**Pessimistic**

$L^{\mathrm{CLIP}}\le L^{\mathrm{IS}}$

Once a token is clipped, its gradient is zero
::::
::::{container} box
**Same starting gradient**

$\nabla_\theta L^{\mathrm{CLIP}}(\theta_{\mathrm{old}})=\nabla_\theta J(\theta_{\mathrm{old}})$

Every ratio is 1, so nothing is clipped
::::
:::::
:::::{container} row
::::{container} box goal
**Train the actor and critic together**

Problem: the advantage estimates need a critic, which must itself be learned
::::
:::::
:::::{container} row
::::{container} box
**Critic target**

$\hat V_t^{\mathrm{target}}=\hat A_t+V_{\phi_{\mathrm{old}}}(S_t)$

Reuses the advantage estimate
::::
::::{container} box
**Value regression**

$L^V=\mathbb E_{\pi_{\mathrm{old}}}\left[\sum_t(V_\phi-\hat V_t^{\mathrm{target}})^2\right]$

The targets stay fixed
::::
:::::
:::::{container} row
::::{container} box
**Actor–critic loss**

$\mathcal L(\theta,\phi)=-L^{\mathrm{CLIP}}(\theta)+c_vL^V(\phi)$

One loss trains both
::::
:::::
:::::{container} row
::::{container} box goal
**Adapt PPO to RLHF**

Problem: reward alone does not keep the policy near the reference model
::::
:::::
:::::{container} row
::::{container} box
**KL-regularised objective**

$J_{\mathrm{RLHF}}=\mathbb E[R_\psi]-\beta\,\mathbb E_x[D_{\mathrm{KL}}(p_\theta\Vert p_{\mathrm{ref}})]$

Reward, minus a penalty for drifting
::::
:::::
:::::{container} row
::::{container} box
**Split the KL into tokens**

$\displaystyle\log\frac{p_\theta(y\mid x)}{p_{\mathrm{ref}}(y\mid x)}=\sum_t\log\frac{\pi_\theta(a_t\mid S_t)}{\pi_{\mathrm{ref}}(a_t\mid S_t)}$

The sequence ratio is a sum of token ratios
::::
:::::
:::::{container} row
::::{container} box
**Token-level rewards**

$r_t^{\mathrm{KL}}=-\beta\log(\pi_{\mathrm{old}}/\pi_{\mathrm{ref}})$

$\sum_t r_t=R_\psi(x,y)+\sum_t r_t^{\mathrm{KL}}$

Every token gets a KL reward; the last one also gets the reward model's score
::::
:::::
:::::{container} row
::::{container} box
**The reward now depends on the policy**

$\mathbb E_{p_\theta}[\nabla_\theta R_\theta(x,y)]=0$

The extra gradient term vanishes on average
::::
:::::
:::::{container} row
::::{container} box
**At the rollout policy**

$\nabla_\theta L^{\mathrm{CLIP}}_{\mathrm{RLHF}}=\nabla_\theta J_{\mathrm{RLHF}}$

The gradients still match
::::
::::{container} box
**After an update**

$J_{\mathrm{RLHF}}=\tilde J_{\mathrm{RLHF}}-\beta\,\mathbb E_x[D_{\mathrm{KL}}(p_\theta\Vert p_{\mathrm{old}})]$

Fixed rewards leave out this KL term
::::
:::::
:::::{container} row
::::{container} box plain
**Next: turn this into an algorithm**

Outer loop: sample with $\pi_{\mathrm{old}}$, then fix $r_t$, $\hat A_t$ and $\hat V_t^{\mathrm{target}}$

Inner loop: update $\theta$ and $\phi$ several times on that batch
::::
:::::
::::::

## 0. Computational motivation

As in the previous chapters, $T$ denotes the final action index: actions run from $a_0$ to $a_T$, and $S_{T+1}$ is the terminal state.

Given a fixed prompt, a specified policy and a specified reward function, the fundamental computational limitation is the intractability of enumerating all possible completion trajectories.

$$
J(\theta)=\sum_{y\in\mathcal Y}p_\theta(y\mid x)R(x,y).
$$

The probability and reward of an individual completion are computable, but the space of all possible completions is computationally intractable to enumerate. The exact policy gradient is therefore also intractable:

$$
\nabla_\theta J(\theta)=\sum_{y\in\mathcal Y}p_\theta(y\mid x)R(x,y)\nabla_\theta\log p_\theta(y\mid x).
$$

The same limitation carries over to calculating exact state values, action values and advantages, because they involve expectations over possible future trajectories.

## 1. Comparison of the gradients — enabling rollout reuse

The true current-policy gradient (undiscounted) is

$$
\nabla_\theta J(\theta)=\sum_t\mathbb E_{S_t\sim d_t^{\pi_\theta},\,a_t\sim\pi_\theta(\cdot\mid S_t)}[A^{\pi_\theta}(S_t,a_t)\nabla_\theta\log\pi_\theta(a_t\mid S_t)].
$$

The importance-weighted surrogate gradient is

$$
\nabla_\theta L_{\hat A}^{\mathrm{IS}}(\theta)=\sum_t\mathbb E_{S_t\sim d_t^{\pi_{\mathrm{old}}},\,a_t\sim\pi_{\mathrm{old}}(\cdot\mid S_t)}[\rho_t(\theta)\hat A_t\nabla_\theta\log\pi_\theta(a_t\mid S_t)],
$$

where

$$
\rho_t(\theta)=\frac{\pi_\theta(a_t\mid S_t)}{\pi_{\mathrm{old}}(a_t\mid S_t)}.
$$

The first formulation requires samples from the current policy. As the policy parameters change, new rollouts are required to obtain fresh on-policy gradient estimates.

The second formulation separates the policy generating the samples, $\pi_{\mathrm{old}}$, from the policy being optimised, $\pi_\theta$. Importance weighting corrects for the difference in their conditional action distributions.

- **Outer loop:** Snapshot the current policy as the rollout policy, generate completions for a batch of prompts using $\pi_{\mathrm{old}}$, and compute the corresponding advantage estimates and old-policy action probabilities.
- **Inner loop:** Hold the prompts, completions, advantage estimates and old-policy probabilities fixed while repeatedly updating $\theta$. Recompute the current-policy probabilities, importance ratios and surrogate gradients at each update.

**The importance-weighted surrogate therefore enables multiple policy updates using the same rollout data, forming the mathematical basis for the inner loop of PPO.**

## 2. Mathematical justification and limitations of the surrogate

### 2.1 Local gradient equivalence

Having constructed a surrogate that enables rollout reuse, we must establish its relationship to the original objective.

At the beginning of the PPO inner loop,

$$
\theta=\theta_{\mathrm{old}}.
$$

Consequently,

$$
\rho_t(\theta_{\mathrm{old}})=\frac{\pi_{\mathrm{old}}(a_t\mid S_t)}{\pi_{\mathrm{old}}(a_t\mid S_t)}=1,
$$

$$
d_t^{\pi_\theta}=d_t^{\pi_{\mathrm{old}}},
$$

$$
A^{\pi_\theta}(S_t,a_t)=A^{\pi_{\mathrm{old}}}(S_t,a_t).
$$

Substituting these identities into the gradient formulations in Section 1, using exact old-policy advantages and population expectations, yields

$$
\boxed{\nabla_\theta L^{\mathrm{IS}}(\theta_{\mathrm{old}})=\nabla_\theta J(\theta_{\mathrm{old}})}
$$

However, as successive inner-loop updates change $\theta$, the state distribution and true advantage function of the current policy may diverge from those of the rollout policy.

Importance weighting corrects the conditional action distribution, but does not correct these remaining differences. Consequently,

$$
\nabla_\theta L^{\mathrm{IS}}(\theta)\ne\nabla_\theta J(\theta)\qquad\text{in general}.
$$

**The surrogate is therefore locally justified, but unrestricted optimisation of it may produce updates that no longer improve the original objective.**

### 2.2 Performance-difference identity — justification at the objective level

Here $J$ denotes the original undiscounted theoretical objective with a fixed reward function, not the policy-dependent RLHF objective introduced in Section 5. Clipping applies to the PPO surrogate, not to $J$ itself.

Recall the Bellman representation of the old-policy advantage:

$$
A^{\pi_{\mathrm{old}}}(S_t,a_t)=\mathbb E[r_t+V^{\pi_{\mathrm{old}}}(S_{t+1})-V^{\pi_{\mathrm{old}}}(S_t)\mid S_t,a_t].
$$

Taking expectations over trajectories generated by the current policy, with shared reward and transition laws,

$$
\begin{aligned}\mathbb E_{\pi_\theta}\left[\sum_t A^{\pi_{\mathrm{old}}}(S_t,a_t)\right]&=\mathbb E_{\pi_\theta}\left[\sum_t(r_t+V^{\pi_{\mathrm{old}}}(S_{t+1})-V^{\pi_{\mathrm{old}}}(S_t))\right]\\&=\mathbb E_{\pi_\theta}\left[\sum_t r_t+V^{\pi_{\mathrm{old}}}(S_{T+1})-V^{\pi_{\mathrm{old}}}(S_0)\right]\\&=J(\theta)-J(\theta_{\mathrm{old}}).\end{aligned}
$$

The intermediate value terms telescope, the terminal value is zero, and the initial prompt distribution is shared.

$$
\boxed{J(\theta)-J(\theta_{\mathrm{old}})=\mathbb E_{\pi_\theta}\left[\sum_t A^{\pi_{\mathrm{old}}}(S_t,a_t)\right]}
$$

This identity holds beyond the rollout parameters: the exact performance difference can be expressed using the old-policy advantage, provided the expectation is taken under the current policy.

Expanding the expectation,

$$
J(\theta)-J(\theta_{\mathrm{old}})=\sum_{t,s,a}d_t^{\pi_\theta}(s)\pi_\theta(a\mid s)A^{\pi_{\mathrm{old}}}(s,a).
$$

Freezing the state distribution at the rollout policy gives the unclipped surrogate with exact advantages:

$$
\begin{aligned}L^{\mathrm{IS}}(\theta)&=\sum_{t,s,a}d_t^{\pi_{\mathrm{old}}}(s)\pi_\theta(a\mid s)A^{\pi_{\mathrm{old}}}(s,a)\\&=\mathbb E_{\pi_{\mathrm{old}}}\left[\sum_t\rho_t(\theta)A^{\pi_{\mathrm{old}}}(S_t,a_t)\right].\end{aligned}
$$

Thus, when the state distributions are sufficiently similar,

$$
\boxed{J(\theta)-J(\theta_{\mathrm{old}})\approx L^{\mathrm{IS}}(\theta)}
$$

The performance-difference identity justifies the surrogate at the objective level, complementing the local gradient equivalence established above. This approximation is not a guaranteed lower bound on actual improvement.

### 2.3 Explicit decomposition of the state–action distribution discrepancy

**Decompose the joint probability**

By the conditional probability rule,

$$
p_\theta(S_t,a_t)=\underbrace{d_t^{\pi_\theta}(S_t)}_{\text{Probability of reaching state}}\underbrace{\pi_\theta(a_t\mid S_t)}_{\text{Probability of selecting action}}.
$$

Therefore, to perform exact importance sampling of the joint distribution, we would require

$$
\begin{aligned}\frac{p_\theta(S_t,a_t)}{p_{\mathrm{old}}(S_t,a_t)}&=\frac{d_t^{\pi_\theta}(S_t)\pi_\theta(a_t\mid S_t)}{d_t^{\pi_{\mathrm{old}}}(S_t)\pi_{\mathrm{old}}(a_t\mid S_t)}\\&=\underbrace{\frac{d_t^{\pi_\theta}(S_t)}{d_t^{\pi_{\mathrm{old}}}(S_t)}}_{\text{State correction}}\underbrace{\frac{\pi_\theta(a_t\mid S_t)}{\pi_{\mathrm{old}}(a_t\mid S_t)}}_{\text{Action correction}}.\end{aligned}
$$

PPO only uses the second factor.

**What is the state distribution for an LLM?**

Recall that the state is simply the prompt and the previously generated tokens:

$$
S_t=(x,a_0,\ldots,a_{t-1}).
$$

The probability of reaching that state is the probability of generating the preceding tokens:

$$
d_t^{\pi_\theta}(S_t)=d_0(x)\prod_{u=0}^{t-1}\pi_\theta(a_u\mid S_u).
$$

Therefore, under a shared prompt distribution and the requisite support, the state distribution ratio becomes

$$
\begin{aligned}\frac{d_t^{\pi_\theta}(S_t)}{d_t^{\pi_{\mathrm{old}}}(S_t)}&=\frac{d_0(x)\prod_{u=0}^{t-1}\pi_\theta(a_u\mid S_u)}{d_0(x)\prod_{u=0}^{t-1}\pi_{\mathrm{old}}(a_u\mid S_u)}\\&=\prod_{u=0}^{t-1}\frac{\pi_\theta(a_u\mid S_u)}{\pi_{\mathrm{old}}(a_u\mid S_u)}\\&=\boxed{\prod_{u=0}^{t-1}\rho_u(\theta)}.\end{aligned}
$$

**What PPO actually omits**

Substituting this result into the joint importance ratio,

$$
\boxed{\frac{p_\theta(S_t,a_t)}{p_{\mathrm{old}}(S_t,a_t)}=\underbrace{\prod_{u=0}^{t-1}\rho_u(\theta)}_{\text{Omitted by PPO}}\underbrace{\rho_t(\theta)}_{\text{Retained by PPO}}}
$$

PPO does not account for how the preceding parameter updates have changed the probability of generating the prefix itself.

**Why this derivation is important**

Previously, we established that PPO freezes the state distribution:

$$
d_t^{\pi_\theta}(S_t)\approx d_t^{\pi_{\mathrm{old}}}(S_t).
$$

We can now express that approximation in relative terms, at states with positive rollout probability, as

$$
\boxed{\prod_{u=0}^{t-1}\rho_u(\theta)\approx1}
$$

At the beginning of the inner loop, this is exactly true because every importance ratio equals one.

After successive parameter updates, it is no longer necessarily true: current token probabilities change while rollout probabilities remain fixed.

This is also why discouraging large changes in individual action ratios is useful, although clipping does not guarantee that the omitted product remains close to one.

## 3. PPO clipping — limiting policy deviation during rollout reuse

After the first inner-loop parameter update, the importance-weighted surrogate gradient is no longer guaranteed to equal the exact current-policy gradient. PPO addresses this limitation by discouraging excessive changes in action probabilities relative to the rollout policy.

### 3.1 Construction of the clipped surrogate

The unclipped surrogate objective is

$$
L_{\hat A}^{\mathrm{IS}}(\theta)=\mathbb E_{\pi_{\mathrm{old}}}\left[\sum_t\rho_t(\theta)\hat A_t\right].
$$

PPO introduces the clipped surrogate objective:

$$
\boxed{L^{\mathrm{CLIP}}(\theta)=\mathbb E_{\pi_{\mathrm{old}}}\left[\sum_t\min\left(\rho_t(\theta)\hat A_t,\operatorname{clip}(\rho_t(\theta),1-\epsilon,1+\epsilon)\hat A_t\right)\right]}
$$

The outer minimum produces asymmetric clipping: positive advantages activate clipping at the upper boundary, whereas negative advantages activate clipping at the lower boundary.

Since the minimum selects the smaller of the two contributions,

$$
\boxed{\ell_t^{\mathrm{CLIP}}(\theta)\le\ell_t^{\mathrm{IS}}(\theta)}
$$

Consequently,

$$
L^{\mathrm{CLIP}}(\theta)\le L_{\hat A}^{\mathrm{IS}}(\theta).
$$

The clipped surrogate is therefore a pessimistic lower bound on the unclipped surrogate, but not necessarily on the original objective.

### 3.2 Effect of clipping on the policy gradient

**Unclipped branch**

When the unclipped contribution is selected,

$$
\ell_t(\theta)=\rho_t(\theta)\hat A_t=\frac{\pi_\theta(a_t\mid S_t)}{\pi_{\mathrm{old}}(a_t\mid S_t)}\hat A_t.
$$

Differentiating with respect to $\theta$,

$$
\begin{aligned}\nabla_\theta\ell_t&=\frac{\hat A_t}{\pi_{\mathrm{old}}(a_t\mid S_t)}\nabla_\theta\pi_\theta(a_t\mid S_t)\\&=\frac{\hat A_t\pi_\theta(a_t\mid S_t)}{\pi_{\mathrm{old}}(a_t\mid S_t)}\nabla_\theta\log\pi_\theta(a_t\mid S_t)\\&=\boxed{\rho_t(\theta)\hat A_t\nabla_\theta\log\pi_\theta(a_t\mid S_t)}.\end{aligned}
$$

The importance-weighted gradient contribution is retained.

**Clipped branch**

When the constant clipped contribution is selected,

$$
\ell_t^{\mathrm{CLIP}}(\theta)=\begin{cases}(1+\epsilon)\hat A_t,&\hat A_t>0,\ \rho_t>1+\epsilon,\\(1-\epsilon)\hat A_t,&\hat A_t<0,\ \rho_t<1-\epsilon.\end{cases}
$$

Since both $\epsilon$ and $\hat A_t$ are fixed during the inner loop, the objective contribution is independent of $\theta$. Consequently,

$$
\boxed{\nabla_\theta\ell_t^{\mathrm{CLIP}}=0}
$$

**Clipping eliminates the entire token-level gradient contribution rather than merely reducing its magnitude.**

It removes the incentive for excessive probability changes in the beneficial direction while retaining the gradient that corrects changes in the detrimental direction.

Clipping does not guarantee that probability ratios remain within the clipping interval, since other tokens can still contribute to the shared parameter update.

### 3.3 Preservation of local gradient equivalence

At the beginning of the inner loop,

$$
\theta=\theta_{\mathrm{old}}\implies\rho_t(\theta)=1.
$$

For $\epsilon>0$, clipping is inactive for every token. Therefore, using exact old-policy advantages and population expectations,

$$
\boxed{\nabla_\theta L^{\mathrm{CLIP}}(\theta_{\mathrm{old}})=\nabla_\theta L^{\mathrm{IS}}(\theta_{\mathrm{old}})=\nabla_\theta J(\theta_{\mathrm{old}})}
$$

PPO clipping thus preserves the initial local gradient equivalence while discouraging excessive policy deviation during subsequent inner-loop parameter updates.

## 4. Construction of a trainable actor–critic system

The clipped policy objective requires advantage estimates, which in the GAE-based implementation depend on a critic. We must now establish how the critic itself is trained.

### 4.1 Construction of critic regression targets

Recall the n-step return and corresponding advantage estimator from {doc}`Advantage estimation <estimation>`:

$$
G_t^{(n)}=\sum_{l=0}^{n-1}\gamma^l r_{t+l}+\gamma^n V_{\phi_{\mathrm{old}}}(S_{t+n}),
$$

$$
\hat A_t^{(n)}=G_t^{(n)}-V_{\phi_{\mathrm{old}}}(S_t).
$$

That chapter set $\gamma=1$. With a general discount, each step into the future is multiplied by $\gamma$, so the residual $l$ steps ahead enters GAE with weight $(\gamma\lambda)^l$ instead of $\lambda^l$; setting $\gamma=1$ recovers the earlier formulas.

The n-step return provides a bootstrapped regression target for the critic.

**Construction of the GAE-based value target**

Recall that GAE is a weighted mixture of n-step advantage estimators:

$$
\hat A_t^{\mathrm{GAE}}=\sum_{n=1}^{H}w_n\hat A_t^{(n)},\qquad\sum_{n=1}^{H}w_n=1,
$$

where $H=T-t+1$ is the remaining trajectory length.

Substituting the n-step advantage estimator,

$$
\begin{aligned}\hat A_t^{\mathrm{GAE}}&=\sum_{n=1}^{H}w_n[G_t^{(n)}-V_{\phi_{\mathrm{old}}}(S_t)]\\&=\sum_{n=1}^{H}w_nG_t^{(n)}-V_{\phi_{\mathrm{old}}}(S_t)\underbrace{\sum_{n=1}^{H}w_n}_{=1}\\&=\sum_{n=1}^{H}w_nG_t^{(n)}-V_{\phi_{\mathrm{old}}}(S_t).\end{aligned}
$$

Define the critic regression target as the corresponding weighted mixture of n-step returns, known as the lambda-return:

$$
\hat V_t^{\mathrm{target}}:=\sum_{n=1}^{H}w_nG_t^{(n)}.
$$

Consequently,

$$
\hat A_t^{\mathrm{GAE}}=\hat V_t^{\mathrm{target}}-V_{\phi_{\mathrm{old}}}(S_t).
$$

Rearranging,

$$
\boxed{\hat V_t^{\mathrm{target}}=\hat A_t^{\mathrm{GAE}}+V_{\phi_{\mathrm{old}}}(S_t)}
$$

Thus, the GAE estimate already computed for actor optimisation can be reused to construct the critic regression target.

**Generalisation to other advantage estimators**

| Advantage estimator | Corresponding value target |
| --- | --- |
| Monte Carlo | $\sum_{l=0}^{H-1}\gamma^l r_{t+l}$ |
| One-step TD | $r_t+\gamma V_{\phi_{\mathrm{old}}}(S_{t+1})$ |
| n-step TD | $\sum_{l=0}^{n-1}\gamma^l r_{t+l}+\gamma^n V_{\phi_{\mathrm{old}}}(S_{t+n})$ |
| GAE | $\sum_{n=1}^{H}w_nG_t^{(n)}$ |

Each has the general structure

$$
\boxed{\underbrace{\hat A_t}_{\text{Advantage estimate}}=\underbrace{\hat V_t^{\mathrm{target}}}_{\text{Return estimate}}-\underbrace{V_{\phi_{\mathrm{old}}}(S_t)}_{\text{Old critic prediction}}}
$$

Therefore,

$$
\boxed{\hat V_t^{\mathrm{target}}=\hat A_t+V_{\phi_{\mathrm{old}}}(S_t)}
$$

This construction must use the original, unnormalised advantage estimates. At a true terminal state, the bootstrap value is zero.

### 4.2 Value-function regression

Having constructed the value targets, the critic is trained by minimising the squared error between its current predictions and the fixed targets:

$$
\boxed{L^V(\phi)=\mathbb E_{\pi_{\mathrm{old}}}\left[\sum_t(V_\phi(S_t)-\hat V_t^{\mathrm{target}})^2\right]}
$$

**Why squared-error regression learns the value function**

For a Monte Carlo return $G_t$ generated under the rollout policy, define

$$
m:=\mathbb E_{\pi_{\mathrm{old}}}[G_t\mid S_t=s]=V^{\pi_{\mathrm{old}}}(s).
$$

Consider the conditional squared-error objective for a prediction $v$ at state $s$:

$$
\min_v\mathbb E_{\pi_{\mathrm{old}}}[(v-G_t)^2\mid S_t=s].
$$

Expanding around the conditional mean,

$$
\begin{aligned}\mathbb E[(v-G_t)^2\mid S_t=s]&=\mathbb E[((v-m)+(m-G_t))^2\mid S_t=s]\\&=(v-m)^2+2(v-m)\underbrace{\mathbb E[m-G_t\mid S_t=s]}_{=0}\\&\quad+\mathbb E[(G_t-m)^2\mid S_t=s]\\&=(v-m)^2+\mathbb E[(G_t-m)^2\mid S_t=s].\end{aligned}
$$

The second term is independent of $v$. The minimum is therefore attained when $v=m$:

$$
\boxed{v^*=\mathbb E_{\pi_{\mathrm{old}}}[G_t\mid S_t=s]=V^{\pi_{\mathrm{old}}}(s)}
$$

Thus squared-error regression against Monte Carlo returns recovers the true state value at the population optimum, assuming sufficient representational capacity. For bootstrapped targets, the same argument establishes regression toward their conditional expectation, which need not equal the true value when the bootstrap critic is inaccurate.

Differentiating with respect to the critic parameters,

$$
\boxed{\nabla_\phi L^V(\phi)=2\mathbb E_{\pi_{\mathrm{old}}}\left[\sum_t(V_\phi(S_t)-\hat V_t^{\mathrm{target}})\nabla_\phi V_\phi(S_t)\right]}
$$

The critic parameters are updated through gradient descent:

$$
\phi\leftarrow\phi-\alpha_v\nabla_\phi L^V(\phi).
$$

### 4.3 Combined actor–critic objective

The actor maximises the clipped surrogate objective, while the critic minimises the value regression loss:

$$
\max_\theta L^{\mathrm{CLIP}}(\theta),\qquad\min_\phi L^V(\phi).
$$

Expressing both as a single minimisation problem yields

$$
\boxed{\mathcal L(\theta,\phi)=\underbrace{-L^{\mathrm{CLIP}}(\theta)}_{\text{Actor loss}}+\underbrace{c_vL^V(\phi)}_{\text{Weighted critic loss}}}
$$

where $c_v$ controls the relative weighting of the critic loss.

### 4.4 Fixed and trainable quantities during the inner loop

Both the actor and critic reuse the same rollout data across successive inner-loop parameter updates.

| Quantity | Inner-loop behaviour |
| --- | --- |
| Prompts and completions | Fixed |
| Rollout rewards $r_t$ | Fixed |
| Old-policy probabilities | Fixed |
| Old critic predictions | Fixed |
| Advantage estimates | Fixed and detached |
| Value targets | Fixed and detached |
| Current-policy probabilities | Recomputed |
| Current critic predictions | Recomputed |
| Actor parameters | Updated |
| Critic parameters | Updated |

At the next outer-loop iteration, new rollouts are generated using the updated actor, and new advantage estimates and value targets are constructed using the updated critic.

## 5. Adaptation of PPO to RLHF

The PPO optimisation machinery has now been established. To adapt PPO to RLHF, we must construct token-level rewards that incorporate both the reward model's evaluation of the completion and KL regularisation against a fixed reference policy.

Recall the GAE estimator from {doc}`Advantage estimation <estimation>`:

$$
\hat A_t^{\mathrm{GAE}}=\sum_{l=0}^{T-t}(\gamma\lambda)^l\delta_{t+l},
$$

where

$$
\boxed{\delta_t=r_t+\gamma V_{\phi_{\mathrm{old}}}(S_{t+1})-V_{\phi_{\mathrm{old}}}(S_t)}
$$

Computing the TD residual at each action requires the corresponding immediate reward. Consequently, computing the advantage estimates for a completion requires the reward sequence

$$
r_0,r_1,\ldots,r_{T}.
$$

The clipped actor objective requires an advantage estimate for each sampled action. The critic regression target likewise depends on that estimate through $\hat V_t^{\mathrm{target}}=\hat A_t+V_{\phi_{\mathrm{old}}}(S_t)$. Both objectives therefore depend indirectly on the constructed rewards.

### 5.1 KL-regularised RLHF objective

The RLHF objective penalises deviation from a fixed reference policy:

$$
\begin{aligned}J_{\mathrm{RLHF}}(\theta)&=\mathbb E_{x\sim\mathcal D,\,y\sim p_\theta(\cdot\mid x)}[R_\psi(x,y)]\\&-\beta\mathbb E_{x\sim\mathcal D}[D_{\mathrm{KL}}(p_\theta(\cdot\mid x)\Vert p_{\mathrm{ref}}(\cdot\mid x))].\end{aligned}
$$

Recall the definition of KL divergence:

$$
D_{\mathrm{KL}}(P\Vert Q)=\mathbb E_{a\sim P}\left[\log\frac{P(a)}{Q(a)}\right].
$$

Expanding the KL divergence in the RLHF objective,

$$
\boxed{J_{\mathrm{RLHF}}(\theta)=\mathbb E_{x\sim\mathcal D,\,y\sim p_\theta(\cdot\mid x)}\left[R_\psi(x,y)-\beta\log\frac{p_\theta(y\mid x)}{p_{\mathrm{ref}}(y\mid x)}\right]}
$$

The expression inside the expectation constitutes the sequence-level KL-regularised reward.

### 5.2 Decomposition of the sequence-level probability ratio

Using the autoregressive factorisation of completion probabilities,

$$
p_\theta(y\mid x)=\prod_{t=0}^{T}\pi_\theta(a_t\mid S_t),
$$

the sequence-level log probability ratio decomposes as

$$
\begin{aligned}\log\frac{p_\theta(y\mid x)}{p_{\mathrm{ref}}(y\mid x)}&=\log\prod_{t=0}^{T}\frac{\pi_\theta(a_t\mid S_t)}{\pi_{\mathrm{ref}}(a_t\mid S_t)}\\&=\sum_{t=0}^{T}\log\frac{\pi_\theta(a_t\mid S_t)}{\pi_{\mathrm{ref}}(a_t\mid S_t)}.\end{aligned}
$$

During rollout construction, the generating policy is the snapshot $\pi_{\mathrm{old}}$. The sampled sequence-level reward is therefore

$$
\begin{aligned}R^{\mathrm{RLHF}}(x,y)&:=R_\psi(x,y)-\beta\log\frac{p_{\mathrm{old}}(y\mid x)}{p_{\mathrm{ref}}(y\mid x)}\\&=R_\psi(x,y)-\beta\sum_{t=0}^{T}\log\frac{\pi_{\mathrm{old}}(a_t\mid S_t)}{\pi_{\mathrm{ref}}(a_t\mid S_t)}.\end{aligned}
$$

### 5.3 Construction of the sampled token-level KL reward

From the preceding decomposition, define the sampled token-level KL reward as

$$
\boxed{r_t^{\mathrm{KL}}:=-\beta\log\frac{\pi_{\mathrm{old}}(a_t\mid S_t)}{\pi_{\mathrm{ref}}(a_t\mid S_t)}}
$$

**Relationship to the token-level KL divergence**

Taking the conditional expectation over actions sampled from the rollout policy,

$$
\begin{aligned}\mathbb E_{\pi_{\mathrm{old}}}[r_t^{\mathrm{KL}}\mid S_t]&=-\beta\mathbb E_{a_t\sim\pi_{\mathrm{old}}(\cdot\mid S_t)}\left[\log\frac{\pi_{\mathrm{old}}(a_t\mid S_t)}{\pi_{\mathrm{ref}}(a_t\mid S_t)}\right]\\&=-\beta D_{\mathrm{KL}}(\pi_{\mathrm{old}}(\cdot\mid S_t)\Vert\pi_{\mathrm{ref}}(\cdot\mid S_t)).\end{aligned}
$$

Hence,

$$
\boxed{\mathbb E_{\pi_{\mathrm{old}}}[r_t^{\mathrm{KL}}\mid S_t]=-\beta D_{\mathrm{KL}}(\pi_{\mathrm{old}}(\cdot\mid S_t)\Vert\pi_{\mathrm{ref}}(\cdot\mid S_t))}
$$

The KL divergence is an expectation over all possible next tokens, whereas the sampled KL reward is calculated using the single token sampled during rollout.

An individual sampled KL reward may be positive or negative, although its conditional expectation is non-positive for $\beta\ge0$.

### 5.4 Construction of the complete token-level reward

Substituting the sampled KL reward into the sequence-level reward,

$$
R^{\mathrm{RLHF}}(x,y)=R_\psi(x,y)+\sum_{t=0}^{T}r_t^{\mathrm{KL}}.
$$

To apply the advantage estimation machinery developed in {doc}`Advantage estimation <estimation>`, we require a sequence of token-level rewards satisfying

$$
R^{\mathrm{RLHF}}(x,y)=\sum_{t=0}^{T}r_t.
$$

Since the reward model evaluates the complete completion, we assign its score to the terminal action, while assigning the sampled KL reward to every action.

We therefore define

$$
\boxed{r_t:=\begin{cases}r_t^{\mathrm{KL}},&t<T,\\r_t^{\mathrm{KL}}+R_\psi(x,y),&t=T.\end{cases}}
$$

**Verification of the reward construction**

$$
\begin{aligned}\sum_{t=0}^{T}r_t&=\sum_{t=0}^{T-1}r_t^{\mathrm{KL}}+r_{T}^{\mathrm{KL}}+R_\psi(x,y)\\&=\sum_{t=0}^{T}r_t^{\mathrm{KL}}+R_\psi(x,y)\\&=R^{\mathrm{RLHF}}(x,y).\end{aligned}
$$

Hence,

$$
\boxed{\sum_{t=0}^{T}r_t=R^{\mathrm{RLHF}}(x,y)}
$$

For an undiscounted return ($\gamma=1$), the constructed token-level rewards recover the sampled sequence-level KL-regularised reward exactly.

Assigning the reward model score to the terminal action is a modelling choice rather than a mathematical necessity.

**This construction converts the sequence-level RLHF reward into token-level rewards compatible with the existing advantage estimation and critic training machinery.**

The rewards are computed during rollout construction and remain fixed throughout the PPO inner loop.

### 5.5 Distinction between the three policies

| Policy | Purpose | Updated when |
| --- | --- | --- |
| $\pi_\theta$ | Current policy being optimised | Inner loop |
| $\pi_{\mathrm{old}}$ | Rollout generation and importance weighting | Beginning of outer loop |
| $\pi_{\mathrm{ref}}$ | Reference for KL regularisation | Never |

PPO clipping and KL regularisation address different forms of policy deviation:

$$
\underbrace{\frac{\pi_\theta(a_t\mid S_t)}{\pi_{\mathrm{old}}(a_t\mid S_t)}}_{\text{PPO importance ratio}}
$$

$$
\underbrace{-\beta\log\frac{\pi_{\mathrm{old}}(a_t\mid S_t)}{\pi_{\mathrm{ref}}(a_t\mid S_t)}}_{\text{Sampled KL reward}}
$$

Clipping discourages excessive deviation from the rollout policy within an inner loop, whereas KL regularisation penalises deviation from the reference policy across the entire training process.

## 6. Mathematical justification of PPO under the RLHF objective

### 6.1 Comparison of the original and RLHF objectives

The original theoretical objective was

$$
J(\theta)=\mathbb E_{\tau\sim p_\theta}\left[\sum_t r_t\right].
$$

We established that, using exact advantages and population expectations,

$$
\boxed{\nabla_\theta L^{\mathrm{CLIP}}(\theta_{\mathrm{old}})=\nabla_\theta L^{\mathrm{IS}}(\theta_{\mathrm{old}})=\nabla_\theta J(\theta_{\mathrm{old}})}
$$

The theoretical objective is now

$$
J_{\mathrm{RLHF}}(\theta)=\mathbb E_{x\sim\mathcal D,\,y\sim p_\theta(\cdot\mid x)}\left[R_\psi(x,y)-\beta\log\frac{p_\theta(y\mid x)}{p_{\mathrm{ref}}(y\mid x)}\right].
$$

Unlike the original objective, the reward itself depends on the policy parameters. We therefore investigate whether the previously established gradient relationships remain valid under the RLHF objective.

### 6.2 Derivation of the KL-regularised policy gradient

Define the policy-dependent sequence-level reward:

$$
R_\theta(x,y):=R_\psi(x,y)-\beta\log\frac{p_\theta(y\mid x)}{p_{\mathrm{ref}}(y\mid x)}.
$$

Then

$$
J_{\mathrm{RLHF}}(\theta)=\mathbb E_{x,y\sim p_\theta}[R_\theta(x,y)],
$$

where prompts are sampled from $\mathcal D$ throughout.

Since both the sampling distribution and the reward depend on $\theta$, differentiating gives

$$
\nabla_\theta J_{\mathrm{RLHF}}(\theta)=\mathbb E_{x,y\sim p_\theta}[R_\theta(x,y)\nabla_\theta\log p_\theta(y\mid x)+\nabla_\theta R_\theta(x,y)].
$$

The additional term arises from the policy dependence of the reward. Since the reward model, reference policy and KL coefficient are fixed,

$$
\nabla_\theta R_\theta(x,y)=-\beta\nabla_\theta\log p_\theta(y\mid x).
$$

However, recall the zero-expectation property of the score function:

$$
\mathbb E_{y\sim p_\theta(\cdot\mid x)}[\nabla_\theta\log p_\theta(y\mid x)]=0.
$$

Consequently,

$$
\mathbb E_{x,y\sim p_\theta}[\nabla_\theta R_\theta(x,y)]=0.
$$

Therefore,

$$
\boxed{\nabla_\theta J_{\mathrm{RLHF}}(\theta)=\mathbb E_{x,y\sim p_\theta}[R_\theta(x,y)\nabla_\theta\log p_\theta(y\mid x)]}
$$

**Despite the reward's dependence on the policy parameters, the additional derivative term vanishes in expectation.**

The KL-regularised policy gradient therefore retains the mathematical structure of the original policy gradient.

### 6.3 Preservation of local gradient equivalence

At the beginning of the inner loop,

$$
\theta=\theta_{\mathrm{old}},
$$

and hence the theoretical policy-dependent reward equals the constructed rollout reward:

$$
R_\theta(x,y)=R^{\mathrm{RLHF}}(x,y).
$$

Using the token-level reward construction established in Section 5, the preceding policy gradient and advantage machinery can be applied without modification.

With exact old-policy advantages, population expectations, an undiscounted return and $\epsilon>0$,

$$
\boxed{\begin{aligned}\nabla_\theta L_{\mathrm{RLHF}}^{\mathrm{CLIP}}(\theta_{\mathrm{old}})&=\nabla_\theta L_{\mathrm{RLHF}}^{\mathrm{IS}}(\theta_{\mathrm{old}})\\&=\nabla_\theta J_{\mathrm{RLHF}}(\theta_{\mathrm{old}}).\end{aligned}}
$$

The local gradient equivalence established for the original PPO objective is therefore preserved under the RLHF objective.

### 6.4 Loss of gradient equivalence during inner-loop optimisation

After the first inner-loop parameter update, the theoretical KL-regularised reward

$$
R_\theta(x,y)=R_\psi(x,y)-\beta\log\frac{p_\theta(y\mid x)}{p_{\mathrm{ref}}(y\mid x)}
$$

may differ from the fixed rollout reward

$$
R^{\mathrm{RLHF}}(x,y)=R_\psi(x,y)-\beta\log\frac{p_{\mathrm{old}}(y\mid x)}{p_{\mathrm{ref}}(y\mid x)}.
$$

Subtracting,

$$
\begin{aligned}R_\theta(x,y)-R^{\mathrm{RLHF}}(x,y)&=-\beta\log\frac{p_\theta(y\mid x)}{p_{\mathrm{ref}}(y\mid x)}+\beta\log\frac{p_{\mathrm{old}}(y\mid x)}{p_{\mathrm{ref}}(y\mid x)}\\&=-\beta\log\frac{p_\theta(y\mid x)}{p_{\mathrm{old}}(y\mid x)}.\end{aligned}
$$

Using the autoregressive decomposition and the previously defined importance ratio, we obtain

$$
\boxed{R_\theta(x,y)-R^{\mathrm{RLHF}}(x,y)=-\beta\sum_{t=0}^{T}\log\rho_t(\theta)}
$$

In addition to the state distribution and advantage function discrepancies established in the original PPO derivation, RLHF introduces a discrepancy between the theoretical policy-dependent reward and the fixed rollout reward.

This reward discrepancy further contributes to the discrepancy between the current-policy and rollout-policy advantage functions.

Consequently, even with exact rollout advantages and population expectations,

$$
\boxed{\nabla_\theta L_{\mathrm{RLHF}}^{\mathrm{CLIP}}(\theta)\ne\nabla_\theta J_{\mathrm{RLHF}}(\theta)\quad\text{in general}}
$$

### 6.5 Quantifying the discrepancy introduced by fixed rollout rewards

To isolate the effect of fixing the reward independently of the other surrogate approximations, define the theoretical objective obtained by holding the rollout reward fixed while varying the sampling policy:

$$
\tilde J_{\mathrm{RLHF}}(\theta):=\mathbb E_{x,y\sim p_\theta}[R^{\mathrm{RLHF}}(x,y)].
$$

From the preceding derivation,

$$
R_\theta(x,y)-R^{\mathrm{RLHF}}(x,y)=-\beta\log\frac{p_\theta(y\mid x)}{p_{\mathrm{old}}(y\mid x)}.
$$

Taking expectations under the current policy,

$$
\begin{aligned}J_{\mathrm{RLHF}}(\theta)-\tilde J_{\mathrm{RLHF}}(\theta)&=-\beta\mathbb E_{x,y\sim p_\theta}\left[\log\frac{p_\theta(y\mid x)}{p_{\mathrm{old}}(y\mid x)}\right]\\&=-\beta\mathbb E_x[D_{\mathrm{KL}}(p_\theta(\cdot\mid x)\Vert p_{\mathrm{old}}(\cdot\mid x))].\end{aligned}
$$

Hence,

$$
\boxed{J_{\mathrm{RLHF}}(\theta)=\tilde J_{\mathrm{RLHF}}(\theta)-\beta\mathbb E_x[D_{\mathrm{KL}}(p_\theta\Vert p_{\mathrm{old}})]}
$$

Since KL divergence is non-negative, for $\beta\ge0$,

$$
\boxed{J_{\mathrm{RLHF}}(\theta)\le\tilde J_{\mathrm{RLHF}}(\theta)}
$$

**The discrepancy introduced by fixing the reward is precisely the expected sequence-level KL divergence between the current and rollout policies, scaled by the KL coefficient.**

At the rollout parameters, the KL divergence and its gradient are zero, assuming differentiability. Consequently,

$$
\tilde J_{\mathrm{RLHF}}(\theta_{\mathrm{old}})=J_{\mathrm{RLHF}}(\theta_{\mathrm{old}})
$$

and

$$
\nabla_\theta\tilde J_{\mathrm{RLHF}}(\theta_{\mathrm{old}})=\nabla_\theta J_{\mathrm{RLHF}}(\theta_{\mathrm{old}}).
$$

This provides an additional justification for fixing the rewards at the beginning of the inner loop.

Note that the fixed-reward theoretical objective is not the PPO surrogate. Its expectation remains under the current policy, whereas the PPO surrogate uses the rollout distribution with importance weighting.

### 6.6 Summary of mathematical properties

| Property | Holds for RLHF? |
| --- | --- |
| Preservation of the original policy gradient formulation | Yes |
| Local gradient equivalence at the rollout parameters | Yes, under the theoretical assumptions |
| Gradient equivalence after inner-loop parameter updates | No, in general |
| Fixed-reward theoretical objective upper-bounds the RLHF objective | Yes, for $\beta\ge0$ |

The remaining clipping properties are unchanged because the mathematical construction of the clipped surrogate is unchanged. In particular, the clipped surrogate remains a lower bound on the unclipped surrogate, and the constant clipped branch continues to have zero gradient. Neither establishes a guarantee of improvement in the theoretical RLHF objective.
