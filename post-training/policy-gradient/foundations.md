# Mathematical foundations

:::{admonition} Overview
:class: overview

- The return $G_t$ is what one sampled continuation earned. The value $V^{\pi_\theta}$ is the average over continuations.
- The objective $J(\theta)$ averages value over prompts, and sampled returns estimate it.
- Changing the policy changes how likely each trajectory is, not what a fixed trajectory earns.
:::

## Conceptual roadmap

::::::{container} sketch-chart
:::::{container} row
::::{container} box
**Return function**

$G_t(\tau)$

What is the outcome of a realised trajectory?
::::
::::{container} box
**Policy-induced distribution**

$\theta\to\pi_\theta\to p_\theta$

How likely is each continuation?
::::
:::::
:::::{container} row
::::{container} box
**Value function**

$V^{\pi_\theta}(s_t)=\mathbb E_\pi[G_t\mid S_t=s_t]$

Fix the prefix; average over continuations
::::
:::::
:::::{container} row
::::{container} box
**Initial-state value**

$V^{\pi_\theta}(x)=\mathbb E_{y\mid x}[R(x,y)]$

Expected performance on one prompt
::::
::::{container} box
**Initial-state distribution**

$x\sim d_0$

Which prompts are encountered?
::::
:::::
:::::{container} row
::::{container} box
**Episodic objective**

$J(\theta)=\mathbb E_{x\sim d_0}[\mathbb E_{y\mid x}[R(x,y)]]$

Average over both levels of randomness
::::
:::::
:::::{container} row
::::{container} box
**Joint trajectory representation**

$p_\theta(x,y)=d_0(x)p_\theta(y\mid x)$

$J(\theta)=\mathbb E_{\tau\sim p_\theta}[R(\tau)]$

Express the objective under one sampling distribution
::::
:::::
:::::{container} row
::::{container} box
**Monte Carlo estimation**

$\displaystyle\hat J(\theta)=\frac1B\sum_{i=1}^{B}R(\tau_i)$

Estimate performance without enumerating trajectories
::::
:::::
:::::{container} row
::::{container} box plain
**Next problem: how do we maximise the objective?**

$\theta\leftarrow\theta+\alpha\nabla_\theta J(\theta)$

{doc}`Policy gradient derivation <derivation>`
::::
:::::
::::::

## The action-level policy update

The eventual policy update has the following action-level form:

(eq-1)=
$$
\Delta\theta\propto\underbrace{\Psi_t}_{\text{Learning weight}}\underbrace{\nabla_\theta\log\pi_\theta(a_t\mid s_t)}_{\text{Log-probability gradient}}.\tag{1}
$$

The scalar learning weight $\Psi_t$ evaluates the sampled action; the log-probability gradient determines its direction of influence on the policy parameters. {doc}`Policy gradient derivation <derivation>` derives the policy gradient estimator; {doc}`Properties of the true advantage <advantage>` and {doc}`Advantage estimation <estimation>` develop the choices of learning weight.

## Return function

The return $G_t$ is the sum of discounted rewards from time $t$ onwards along a particular trajectory:

(eq-2)=
$$
G_t=r_t+\gamma r_{t+1}+\gamma^2r_{t+2}+\cdots=\sum_{k=0}^{\infty}\gamma^k r_{t+k}.\tag{2}
$$

Here $r_t$ is the reward associated with the action at time $t$; $\gamma\in[0,1]$ is the discount factor; $k$ measures the distance from the current time. For a finite episode, the sum ends at the final reward.

(eq-3)=
$$
G_t=r_t+\gamma\underbrace{(r_{t+1}+\gamma r_{t+2}+\cdots)}_{G_{t+1}}=r_t+\gamma G_{t+1}.\tag{3}
$$

**Return versus value:** $G_t$ is the realised return along one sampled continuation; $V^{\pi_\theta}(s)$ is the expected return across possible continuations from state $s$. Before sampling, $G_t$ is a random variable; after sampling, its realised value can be computed.

## Policy-induced trajectory distribution

The expected future return from a state depends on the policy used to select subsequent actions.

(eq-4)=
$$
V(s)=\mathbb E[G_t\mid S_t=s].\tag{4}
$$

This leaves implicit which distribution the expectation is taken over. More explicitly:

$$
V^{\pi_\theta}(s)=\mathbb E_{\pi_\theta}[G_t\mid S_t=s].
$$

The superscript identifies the policy under which future actions are sampled. The expectation is taken over the continuation distribution induced by that policy; this distribution is implicit in the notation.

$$
\theta\longrightarrow\pi_\theta\longrightarrow p_\theta(\tau_{\geq t}\mid s_t)\longrightarrow V^{\pi_\theta}(s_t)
$$

Model parameters determine the action distribution; the action distribution induces a trajectory distribution; the trajectory distribution determines expected future return.

The induced value function is a theoretical expectation, not necessarily a separate neural network. The learned critic $V_\phi(s)$ attempts to approximate this expectation.

## Value function and trajectory notation

In the LLM formulation, fix the current prefix $s_t=(x,y_{<t})$. Let $\tau=(x,y_0,\ldots,y_T)$ denote the full trajectory and $\tau_{\geq t}=(y_t,\ldots,y_T)$ its remaining continuation. At $t=0$, the prefix is just the prompt and the continuation is the entire completion; at later times, it is only the remaining tokens.

The policy induces a distribution over these continuations; throughout these notes, $\pi_\theta$ denotes next-token probabilities and $p_\theta$ denotes induced continuation or trajectory probabilities. At $t=0$, $p_\theta(y\mid x)$ denotes the entire completion probability. For the present derivation, assume rewards are determined by the trajectory and do not depend explicitly on the policy parameters; policy-dependent reward terms are considered separately.

$$
p_\theta(\tau_{\geq t}\mid s_t)=\prod_{k=t}^{T}\pi_\theta(y_k\mid x,y_{<k}).
$$

Expanding the conditional expectation defining the value function:

$$
\begin{aligned}
V^{\pi_\theta}(s_t)
&=\mathbb E_{\pi_\theta}[G_t\mid S_t=s_t]\\
&=\mathbb E_{\tau_{\geq t}\sim p_\theta(\cdot\mid s_t)}[G_t(s_t,\tau_{\geq t})]\\
&=\sum_{\tau_{\geq t}}\underbrace{p_\theta(\tau_{\geq t}\mid s_t)}_{\text{Policy-dependent}}\underbrace{G_t(s_t,\tau_{\geq t})}_{\text{Trajectory-dependent}}.
\end{aligned}
$$

The first expectation identifies the governing policy; the second explicitly identifies the random continuation and its distribution, which already incorporates conditioning on $s_t$. Writing $\tau_{\geq t}$ in the expectation does not imply that a particular continuation has been sampled; both expressions average over possible continuations.

:::{note}
Equivalently, using full trajectories:

$$
V^{\pi_\theta}(s_t)=\sum_\tau p_\theta(\tau\mid s_t)G_t(\tau).
$$

Conditioning on the prefix fixes the historical portion of the trajectory; only compatible trajectories have positive conditional probability. The full trajectory already contains the prefix, so $G_t(\tau)$ needs no separate state argument. Including history in $\tau$ does not include past rewards in $G_t$. Although $G_t$ excludes rewards before time $t$, rewards at or after $t$ may depend on the prefix. For example, a terminal reward model evaluates the prompt and complete response, not merely the remaining tokens. Thus $G_t(s_t,\tau_{\geq t})$ supplies the information needed to compute future rewards; $G_t(\tau)$ already contains that information. The return index determines which rewards are accumulated; the arguments determine the information available to compute them.
:::

$$
\underbrace{G_t(s_t,\tau_{\geq t})}_{\text{Realised return}}
\qquad
\underbrace{V^{\pi_\theta}(s_t)}_{\text{Expected return}}
$$

- $G_t$ requires a complete trajectory to determine the realised return, assuming rewards are determined by that trajectory.
- $V^{\pi_\theta}$ requires only the prefix because it averages over all possible future continuations.

Changing the policy changes the probability of sampling each continuation, not the return associated with an already fixed prefix and continuation (assuming a fixed, policy-independent reward function).

**The distribution of $G_t$ is policy-dependent; its realised value is trajectory-dependent.** The superscript $\pi_\theta$ identifies the distribution over which the value function averages.

:::{note}
Notation — why no policy superscript on $G_t$? Before sampling, $G_t$ is a random variable whose distribution depends on $\pi_\theta$; one could write $G_t^{\pi_\theta}$ to emphasise this. Once the continuation has been sampled and its rewards observed, $G_t(s_t,\tau_{\geq t})$ is a fixed scalar (assuming a fixed, policy-independent reward function). The superscript is conventionally omitted on the return but retained on $V^{\pi_\theta}$ to identify the policy under which returns are averaged.

$$
\underbrace{\tau_{\geq t}\sim p_\theta(\cdot\mid s_t)}_{\text{Stochastic sampling}}\quad\longrightarrow\quad\underbrace{G_t(s_t,\tau_{\geq t})}_{\text{Fixed realised return}}
$$

By contrast,

$$
V^{\pi_\theta}(s_t)=\sum_{\tau_{\geq t}} p_\theta(\tau_{\geq t}\mid s_t)G_t(s_t,\tau_{\geq t})
$$

remains a policy-dependent expectation over all possible continuations, not just the one sampled.

This distinction becomes particularly important when deriving the policy gradient: **assuming a fixed, policy-independent reward function, we differentiate the probability of generating a trajectory, not its realised return.**
:::

## Value function → episodic objective

The value function describes expected return conditional on starting from a particular state:

$$
V^{\pi_\theta}(s)=\mathbb E_{\pi_\theta}[G_0\mid S_0=s].
$$

Here we specifically consider t=0 because we are interested in the performance of the entire episode. However, the agent does not necessarily start from the same state every episode. Let

$$
d_0(s)=P(S_0=s)
$$

denote the probability of starting in state s. We want overall policy performance across all possible starting states. Applying the law of total expectation:

(eq-5)=
```{math}
:nowrap:

\begin{equation}
\begin{aligned}J(\theta)&=\mathbb E[G_0]\\&=\mathbb E_{S_0}[\mathbb E_{\pi_\theta}[G_0\mid S_0]]\\&=\sum_s\underbrace{P(S_0=s)}_{d_0(s)}\underbrace{\mathbb E_{\pi_\theta}[G_0\mid S_0=s]}_{V^{\pi_\theta}(s)}\\&=\sum_s d_0(s)V^{\pi_\theta}(s).\end{aligned}\tag{5}
\end{equation}
```

:::{note}
**Notation detail.** Here $G_0$ denotes the random return induced by the sampled trajectory; $G_0(\tau)$ denotes its realised value for a particular trajectory. Conditioning on $S_0=s$ fixes the initial state but leaves the continuation random. The resulting conditional expectation is precisely the value function $V^{\pi_\theta}(s)$; averaging over the initial-state distribution recovers $J(\theta)$.
:::

In standard LLM training, the initial state is the prompt: the value function measures expected performance on a particular prompt; $J$ averages across the prompt distribution.

## Initial-state distribution versus policy

For the present derivation, assume each episode starts from an externally supplied prompt $S_0=x\sim d_0$; no completion tokens have yet been sampled within the episode. The prompt distribution $d_0$ is fixed independently of $\theta$. The policy generates subsequent tokens conditional on the current state $s_t=(x,y_{<t})$.

| Distribution | Role |
| --- | --- |
| $d_0(x)$ | Selects the initial prompt |
| $\pi_\theta(\cdot\mid s_t)$ | Selects the next token given the current prefix |

**What if the initial state contains a partial completion?** The episode boundary determines the distinction. For example, if the prompt is “The capital of France is” and the policy generates “Paris”, the resulting prefix is an intermediate state. If “The capital of France is Paris” is supplied before generation begins, the same prefix is instead the initial state; “Paris” is not an action sampled within that episode.

A fixed, externally supplied partial completion can therefore be included in $S_0$ without violating the standard assumption. However, if initial prefixes $z$ are sampled from the current policy, the initial-state distribution may itself depend on $\theta$:

$$
d_{0,\theta}(x,z)=d_{\text{prompt}}(x)p_\theta(z\mid x).
$$

Differentiating an objective with this distribution generally requires accounting for its parameter dependence as well. We exclude this case from the present derivation.

## Episodic objective → empirical estimator

Computing the value function exactly requires averaging over every possible continuation. We define $R(x,y)$ as the total discounted return of the prompt–completion pair:

$$
R(x,y):=G_0(x,y)=\sum_{t=0}^{T}\gamma^t r_t.
$$

**Notation:** $R(x,y)$ may instead denote a terminal reward in RLHF literature. Our definition is more general; terminal-only rewards with $\gamma=1$ recover that special case.

**Why does the return start at $t=0$?** The episodic objective evaluates the entire trajectory; hence $R(x,y)=G_0(x,y)$. The return-to-go $G_t$, starting from an arbitrary time step $t$, is used later in the policy gradient derivation to associate each action with its subsequent rewards, without redefining the original objective.

Specialising the general value function to the initial state of an LLM trajectory ($s_0=x$):

$$
\begin{aligned}
V^{\pi_\theta}(x)
&=\mathbb E_{\pi_\theta}[G_0\mid S_0=x]\\
&=\mathbb E_{y\sim p_\theta(\cdot\mid x)}[G_0(x,y)]\\
&=\sum_yp_\theta(y\mid x)G_0(x,y)\\
&=\sum_yp_\theta(y\mid x)R(x,y).
\end{aligned}
$$

Conditioning on the initial state fixes the prompt $x$; the remaining randomness is the sampled completion $y$. Expand the discrete expectation into a probability-weighted sum, then substitute $G_0(x,y)=R(x,y)$.

Substituting into equation [(5)](#eq-5) gives:

$$
\begin{aligned}
J(\theta)&=\mathbb E_{S_0\sim d_0}[V^{\pi_\theta}(S_0)]\\
&=\mathbb E_{S_0\sim d_0}[\mathbb E_{\pi_\theta}[G_0\mid S_0]]\\
&=\sum_x d_0(x)V^{\pi_\theta}(x)\\
&=\sum_x d_0(x)\sum_y p_\theta(y\mid x)G_0(x,y)\\
&=\sum_x d_0(x)\sum_y p_\theta(y\mid x)R(x,y)\\
&=\underbrace{\mathbb E_{x\sim d_0}}_{\text{Prompt}}\left[\underbrace{\mathbb E_{y\sim p_\theta(\cdot\mid x)}}_{\text{Completion given }x}[R(x,y)]\right].
\end{aligned}
$$

The double summation is the expansion of the nested expectation. The joint probability is

$$
p_\theta(x,y)=d_0(x)p_\theta(y\mid x).
$$

The first factor is the probability of receiving a particular prompt; the second is the probability of generating a particular complete response conditional on that prompt. Their product is the probability of observing that prompt–completion pair as a complete trajectory.

Identifying the complete trajectory with the prompt–completion pair gives

$$
\begin{aligned}
\tau&=(x,y),\\
p_\theta(\tau)&=p_\theta(x,y),\\
G_0(\tau)&=G_0(x,y)=R(x,y).
\end{aligned}
$$

We can therefore express the nested expectation as a single joint expectation:

$$
\begin{aligned}
J(\theta)
&=\mathbb E_{S_0\sim d_0}[\mathbb E_{\pi_\theta}[G_0\mid S_0]]\\
&=\sum_x d_0(x)\sum_y p_\theta(y\mid x)G_0(x,y)\\
&=\sum_x\sum_y\underbrace{d_0(x)p_\theta(y\mid x)}_{p_\theta(x,y)}G_0(x,y)\\
&=\sum_x\sum_y p_\theta(x,y)G_0(x,y)\\
&=\sum_\tau p_\theta(\tau)G_0(\tau)\\
&=\mathbb E_{\tau\sim p_\theta}[G_0(\tau)].
\end{aligned}
$$

Equivalently,

$$
J(\theta)=\mathbb E_{\tau\sim p_\theta}[G_0(\tau)]
=\mathbb E_{\substack{x\sim d_0\\y\sim p_\theta(\cdot\mid x)}}[R(x,y)].
$$

The distinction is between supplying information to the return function and conditioning an expectation. In the conditional expectation $\mathbb E_{\pi_\theta}[G_0\mid S_0=x]$, the prompt is fixed throughout the averaging; the completion remains random. In the trajectory expectation $\mathbb E_{\tau\sim p_\theta}[G_0(\tau)]$, **both the prompt and completion are fixed for each evaluation of the return function**, since $\tau=(x,y)$ supplies both arguments. However, neither is fixed across the expectation: the trajectory itself is what we average over.

The subscript $0$ specifies which rewards are accumulated and their discounting relative to time zero; it does not require the initial state to be fixed. Before sampling a trajectory, $G_0$ is a random variable induced by the trajectory distribution.

The nested expectation, joint expectation and double summation are equivalent; they differ only in how the averaging over prompts and completions is organised. The completion distribution depends on the sampled prompt, so independence is not assumed.

## Monte Carlo estimation of the objective

Rather than enumerate every prompt and completion, independently sample $B$ prompt–completion pairs from the joint distribution and average their observed returns:

(eq-6)=
(eq-7)=
$$
\begin{aligned}
\hat J(\theta)&=\frac1B\sum_{i=1}^{B}R(x_i,y_i)&&\text{(6)}\\
&=\frac1B\sum_{i=1}^{B}\underbrace{\sum_{t=0}^{T_i}\gamma^t r_{i,t}}_{G_{i,0}}&&\text{(7)}
\end{aligned}
$$

The index $i$ identifies a sampled prompt–completion pair; $t$ identifies an action within that completion, and $T_i$ is its final action index. The inner sum accumulates the discounted rewards of one trajectory; the outer sum averages these realised returns across the sampled trajectories.

Equations [(6)](#eq-6) and [(7)](#eq-7) are equivalent by our definition of $R(x,y)$; both are Monte Carlo estimates of the episodic objective, without explicitly computing the value function.

## Why is the episodic return discounted relative to the initial state?

The episodic return $G_0$ accumulates discounted future rewards relative to the initial state. To estimate the objective, we first sample a complete trajectory and then compute its realised return. Although the rewards have now been observed, the discounting remains relative to $t=0$; sampling the trajectory does not change the temporal reference point of the return function.

## What is fixed and what is averaged over?

Using our definition $R(x,y):=G_0(x,y)$, there are three levels of evaluation:

$$
\begin{aligned}
G_0(x,y)&=R(x,y)\\[6pt]
V^{\pi_\theta}(x)&=\mathbb E_{y\sim p_\theta(\cdot\mid x)}[R(x,y)]\\[6pt]
J(\theta)&=\mathbb E_{x\sim d_0}[V^{\pi_\theta}(x)]
\end{aligned}
$$

| Quantity | Prompt $x$ | Completion $y$ | Interpretation |
| --- | --- | --- | --- |
| Realised return $G_0(x,y)$ | Fixed | Fixed | Both the prompt and completion are fixed; there is no expectation. |
| Value function $V^{\pi_\theta}(x)$ | Fixed | Averaged over | Condition on the starting prompt; average over possible completions under the policy. |
| Episodic objective $J(\theta)$ | Averaged over | Averaged over | Remove the conditioning on a particular prompt by averaging across the initial-state distribution. |

This is why the double expectation arises naturally:

$$
J(\theta)=\underbrace{\mathbb E_{x\sim d_0}}_{\text{Across prompts}}\left[\underbrace{\mathbb E_{y\sim p_\theta(\cdot\mid x)}}_{\text{Across completions}}[R(x,y)]\right].
$$

Each successive mathematical object averages over another level of randomness, until we obtain an objective measuring the overall performance of the policy.

## Complete mathematical progression

$$
\begin{aligned}
J(\theta)&=\mathbb E_{S_0\sim d_0}[V^{\pi_\theta}(S_0)]\\
&=\mathbb E_{S_0\sim d_0}\left[\mathbb E_{\pi_\theta}[G_0\mid S_0]\right]\\
&=\mathbb E_{x\sim d_0}\left[\mathbb E_{y\sim p_\theta(\cdot\mid x)}[R(x,y)]\right]\\
&=\mathbb E_{(x,y)\sim p_\theta}[R(x,y)]\\
&=\mathbb E_{\tau\sim p_\theta}[G_0(\tau)]\\
&=\mathbb E_{\tau\sim p_\theta}\left[\sum_{t=0}^{T}\gamma^t r_t\right]\\
&\approx\underbrace{\frac1B\sum_{i=1}^{B}R(x_i,y_i)}_{\hat J(\theta)}.
\end{aligned}
$$

The episodic objective measures overall policy performance by averaging the value of each initial state over the initial-state distribution. By definition, the value function is the expected return from the current time step onward, inclusive of the reward at that time step, conditional on the current state. Here we specialise to $t=0$: the initial state contains only the prompt, with no completion tokens yet generated.

$R(x,y)$ denotes the realised return, not the value function. Supplying both the prompt and completion removes the trajectory sampling uncertainty; supplying only the prompt leaves the completion random, which is why we take an expectation to obtain the value function. The inner expectation averages over possible completions for a given prompt; the outer expectation averages these prompt-conditioned values across the prompt distribution.

Rather than enumerate every possible prompt and completion, we sample $B$ prompt–completion pairs and approximate the episodic objective by averaging their realised returns.

## What motivates the policy gradient?

Having established the objective, we want to update the policy parameters to maximise it:

(eq-8)=
$$
\theta\leftarrow\theta+\alpha\nabla_\theta J(\theta).\tag{8}
$$

This is equation [(8)](#eq-8). The next mathematical problem is how to differentiate J with respect to the policy parameters, given that the dependence on theta is through the trajectory distribution. That is what motivates the policy gradient derivation.

## Sources

These notes work through chapter 6 of Nathan Lambert's [RLHF Book](https://rlhfbook.com/).
