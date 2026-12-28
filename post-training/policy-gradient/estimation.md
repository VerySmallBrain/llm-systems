# Advantage estimation

:::{admonition} Overview
:class: overview

- Monte Carlo, one-step TD and GAE are all estimates of the same advantage.
- A wrong critic shifts Monte Carlo credit without biasing the gradient. With bootstrapping, it can bias the gradient.
- In GAE, $\lambda$ moves between one-step TD ($\lambda=0$) and Monte Carlo ($\lambda=1$).
:::

## Conceptual progression

::::::{container} sketch-chart
:::::{container} row
::::{container} box
**The true advantage**

$A^\pi=Q^\pi-V^\pi$

The credit we want for each token
::::
:::::
:::::{container} row
::::{container} box goal
**Express it using state values only**

Problem: $Q^\pi$ would need a second critic
::::
:::::
:::::{container} row
::::{container} box
**Bellman identity**

$Q^\pi=\mathbb E_\pi[r_t+V^\pi(S_{t+1})\mid S_t,A_t]$

One reward, then the value of the next prefix
::::
:::::
:::::{container} row
::::{container} box
**The advantage as a mean TD residual**

$\delta_t^\pi=r_t+V^\pi(S_{t+1})-V^\pi(S_t)$

$A^\pi=\mathbb E_\pi[\delta_t^\pi\mid S_t,A_t]$

One value function is enough
::::
:::::
:::::{container} row
::::{container} box goal
**Build estimators and test them**

Problem: neither these averages nor $V^\pi$ can be computed exactly
::::
:::::
:::::{container} row
::::{container} box
**Monte Carlo**

$G_t-V(S_t)$

Observe every reward
::::
::::{container} box
**One-step TD**

$r_t+V(S_{t+1})-V(S_t)$

Observe one reward, predict the rest
::::
:::::
:::::{container} row
::::{container} box
**Between the two: n-step and GAE**

$\widehat A_t^{(n)}=\sum_{k=t}^{t+n-1}\delta_k$

$\widehat A_t^{\mathrm{GAE}}=\sum_{k\ge t}\lambda^{k-t}\delta_k$

$\lambda=0$ is one-step TD, $\lambda=1$ is Monte Carlo
::::
:::::
:::::{container} row
::::{container} box
**With exact values $V^\pi$**

$\mathbb E_\pi[\widehat A_t^{\pi}\mid S_t,A_t]=A^\pi$

Right on average, so zero mean and an unbiased gradient follow
::::
:::::
:::::{container} row
::::{container} box
**With a learned critic $V_\phi=V^\pi+\epsilon$**

$\widehat A_t^{\mathrm{GAE}}=\widehat A_t^{\mathrm{GAE},\pi}-\epsilon(S_t)+F_t^\lambda$

Which properties survive the critic's errors?
::::
:::::
:::::{container} row
::::{container} box
**Current error**

$\mathbb E_\pi[\epsilon(S_t)u_t]=0$

Biases the credit, but cancels in the gradient
::::
::::{container} box
**Future errors**

$\Delta_\lambda=\mathbb E_\pi\left[\sum_t F_t^\lambda u_t\right]$

Can bias the gradient, except at $\lambda=1$
::::
:::::
:::::{container} row
::::{container} box
**Bias and variance**

Larger $\lambda$ leans on sampled rewards, smaller $\lambda$ on the critic

Still useful while $g^\top(g+\Delta_\lambda)>0$
::::
:::::
:::::{container} row
::::{container} box
**Actor loss**

$\mathcal L_{\mathrm{actor}}=-\frac1B\sum_{i,t}\operatorname{stopgrad}(\widehat A_{i,t})\,\ell_{i,t}$

Treat each estimate as a fixed weight
::::
:::::
:::::{container} row
::::{container} box plain
**Next: can one batch support several updates?**

$\pi_{\mathrm{old}}\longrightarrow\pi_\theta$

{doc}`Proximal policy optimisation (PPO) <ppo>`
::::
:::::
::::::

Equation [(21)](#eq-21) in {doc}`Properties of the true advantage <advantage>` gives the exact credit $A^\pi(S_t,A_t)$. We now estimate it from rollouts sampled under $\pi=\pi_\theta$.

## Four properties of an advantage estimator

At a fixed position $t$, $S_t$ is the prefix, $A_t$ is the selected token and $u_t=\nabla_\theta\log\pi_\theta(A_t\mid S_t)$ is its score. The estimated update from one rollout and the true gradient are

$$
\widehat g=\sum_{t=0}^{T}\widehat A_tu_t,
\qquad g=\nabla_\theta J(\theta).
$$

| Property | Test |
| --- | --- |
| 1. Conditional unbiasedness | $\mathbb E_\pi[\widehat A_t\mid S_t,A_t]=A^\pi(S_t,A_t)$ |
| 2. Conditional zero mean | $\mathbb E_\pi[\widehat A_t\mid S_t]=0$ |
| 3. Policy-gradient unbiasedness | $\mathbb E_\pi[\widehat g]=g$ |
| 4. Useful learning signal | $g^\top\mathbb E_\pi[\widehat g]>0$ for $g\ne0$ |

Property 1 tests each choice separately. Property 2 averages over choices. Property 3 averages the **score-weighted** credit over trajectories. By the two tower-property proofs in {doc}`Properties of the true advantage <advantage>`, Property 1 implies both 2 and 3. Property 2 also yields unconditional zero mean.

Property 4 tests the direction of the expected update. For a small positive step $\eta$ along $d=\mathbb E_\pi[\widehat g]$,

$$
J(\theta+\eta d)=J(\theta)+\eta\,g^\top d+o(\eta).
$$

If the gradient is unbiased, $g^\top d=\|g\|^2>0$ whenever $g\ne0$. With gradient bias $\Delta=d-g$, the exact condition for first-order ascent is

$$
g^\top\Delta>-\|g\|^2.
$$

A nonzero direction can point downhill. At $g=0$ no direction gives strict first-order ascent. These statements concern the expected direction. A sampled step can still reduce the objective.

Throughout, the critic is fixed before sampling and the policy is evaluated at the parameters that generated the rollouts. We assume a finite horizon and finite second moments. We use complete episodes with $\gamma=1$ and final token index $T$, as in {doc}`Properties of the true advantage <advantage>`. Both exact and learned values are set to zero at true termination. We take later rewards, scores and residuals to be zero. A truncated rollout with rewards still to come would need a separate boundary term.

## 1 Monte Carlo

### Sampling the return and estimating the baseline

{doc}`Properties of the true advantage <advantage>` replaced $G_t$ by its conditional mean $Q^\pi$ to isolate the effect of a token. Monte Carlo uses the same identity in reverse. One completed continuation gives a sample of the return whose mean is $Q^\pi(s_t,a_t)$.

$$
A^\pi(s_t,a_t)=Q^\pi(s_t,a_t)-V^\pi(s_t).
$$

First replace only the action value. With the exact baseline the resulting **Monte Carlo advantage estimate** is

$$
\widehat A_t^{\mathrm{MC},\pi}=G_t-V^\pi(S_t).
$$

- $G_t-V^\pi(s_t)$ — how much better or worse **one realised continuation** following the selected action was than expected at that state.
- $A^\pi(s_t,a_t)$ — how much better or worse **the expected return** following the selected action is than expected at that state.

The second substitution replaces the mean return before the draw by a prediction. A **critic** with parameters $\phi$ predicts $V_\phi(s)$ from the prefix. Its signed error $\epsilon(s)$ measures how far the prediction lies above or below the true state value.

$$
\begin{aligned}
\epsilon(s)&=V_\phi(s)-V^\pi(s),\\
V_\phi(s)&=V^\pi(s)+\epsilon(s).
\end{aligned}
$$

Using the same sampled return gives the practical Monte Carlo estimator.

$$
\begin{aligned}
\widehat A_t^{\mathrm{MC}}
&=G_t-V_\phi(S_t)\\
&=G_t-V^\pi(S_t)-\epsilon(S_t).
\end{aligned}
$$

### 1.1 Conditional unbiasedness

**Exact baseline.** Fix the prefix and token, then repeat the continuation. Only the realised return varies.

$$
\begin{aligned}
&\mathbb E_\pi[\widehat A_t^{\mathrm{MC},\pi}\mid S_t,A_t]\\
&=\mathbb E_\pi[G_t\mid S_t,A_t]-V^\pi(S_t)\\
&=Q^\pi(S_t,A_t)-V^\pi(S_t)\\
&=A^\pi(S_t,A_t).
\end{aligned}
$$

**Learned baseline.** At this same prefix the critic makes the same prediction on every repetition.

$$
\begin{aligned}
&\mathbb E_\pi[\widehat A_t^{\mathrm{MC}}\mid S_t,A_t]\\
&=\mathbb E_\pi[G_t\mid S_t,A_t]-V^\pi(S_t)-\epsilon(S_t)\\
&=Q^\pi(S_t,A_t)-V^\pi(S_t)-\epsilon(S_t)\\
&=A^\pi(S_t,A_t)-\epsilon(S_t).
\end{aligned}
$$

The conditional bias is $-\epsilon(S_t)$. Overestimating the prefix value by $0.1$ lowers the mean credit of every possible next token by $0.1$. Sampling more continuations cannot remove that shift.

### 1.2 Conditional zero mean

**Exact baseline.** Conditional unbiasedness gives zero mean at each prefix by {doc}`Properties of the true advantage <advantage>`.

**Learned baseline.** Now let the policy choose the token. The true advantages average to zero. The common prediction error remains.

$$
\begin{aligned}
&\mathbb E_\pi[\widehat A_t^{\mathrm{MC}}\mid S_t]\\
&=\mathbb E_\pi[A^\pi(S_t,A_t)-\epsilon(S_t)\mid S_t]\\
&=0-\epsilon(S_t).
\end{aligned}
$$

The mean is zero at a prefix exactly when the baseline is correct there.

### 1.3 Policy-gradient unbiasedness

**Exact baseline.** The second implication in {doc}`Properties of the true advantage <advantage>` gives the correct expected gradient.

**Learned baseline.** First keep $S_t,A_t$ fixed. They determine $u_t$, so the shift also appears in the mean product for this particular token.

$$
\begin{aligned}
&\mathbb E_\pi[\widehat A_t^{\mathrm{MC}}u_t\mid S_t,A_t]\\
&=u_t\,\mathbb E_\pi[\widehat A_t^{\mathrm{MC}}\mid S_t,A_t]\\
&=A^\pi(S_t,A_t)u_t-\epsilon(S_t)u_t.
\end{aligned}
$$

Next hold only $S_t$ fixed. By the tower property we now average that expression over the token draw. The shift in the product contains the score, whose mean at this prefix is zero.

$$
\begin{aligned}
&\mathbb E_\pi[\widehat A_t^{\mathrm{MC}}u_t\mid S_t]\\
&=\mathbb E_\pi[A^\pi(S_t,A_t)u_t\mid S_t]\\
&\quad-\epsilon(S_t)\underbrace{\mathbb E_\pi[u_t\mid S_t]}_{0}\\
&=\mathbb E_\pi[A^\pi(S_t,A_t)u_t\mid S_t].
\end{aligned}
$$

In the example, the credit shift remains $-0.1$, while its expected gradient contribution is $-0.1\,\mathbb E_\pi[u_t\mid S_t]=0$. This is baseline cancellation [(19)](#eq-19). Averaging over prefixes gives

$$
\mathbb E_\pi[\widehat A_t^{\mathrm{MC}}u_t]
=\mathbb E_\pi[A^\pi(S_t,A_t)u_t].
$$

Summing over positions recovers [(21)](#eq-21). Both Monte Carlo estimators have an unbiased policy gradient.

### 1.4 Useful learning signal

For either baseline, $g^\top\mathbb E_\pi[\widehat g]=\|g\|^2$. Whenever the true gradient is nonzero, the expected update points uphill. With a fixed prefix and token, the sampled return can still vary substantially because of later choices.

### Fitting the critic

The **actor** is the policy being trained. The critic can learn from complete returns even when the actor later uses a shorter estimate.

| Component | Role |
| --- | --- |
| Policy $\pi_\theta(a_t\mid s_t)$ | Determines the next-token distribution. |
| Reward function/model | Assigns rewards to observed actions or completions. |
| Critic $V_\phi(s_t)$ | Predicts expected future return from a prefix under the policy. |

Each generated token supplies a prefix–return pair $(s_t,G_t)$. One way to fit the critic is to minimise the mean squared error over these pairs.

$$
\mathcal L_V(\phi)=\mathbb E_\pi\!\left[(V_\phi(S_t)-G_t)^2\right].
$$

At a fixed prefix, let $b$ be a candidate prediction and $v=V^\pi(s_t)$. Write $G_t-b=(G_t-v)+(v-b)$. The cross term averages to zero because $\mathbb E_\pi[G_t-v\mid S_t=s_t]=0$.

$$
\begin{aligned}
&\mathbb E_\pi[(G_t-b)^2\mid S_t=s_t]\\
&=\mathbb E_\pi[(G_t-v)^2\mid S_t=s_t]+(v-b)^2\\
&=\operatorname{Var}_\pi(G_t\mid S_t=s_t)+(v-b)^2.
\end{aligned}
$$

Only the second term depends on $b$. It vanishes at $b=v$, giving

$$
\begin{aligned}
&\arg\min_b\mathbb E_\pi[(G_t-b)^2\mid S_t=s_t]\\
&=V^\pi(s_t).
\end{aligned}
$$

This is the population target of the regression. Fitting a network to a finite batch can leave prediction errors. At a fixed state, subtracting a constant leaves the variance of $G_t$ unchanged. The variance of the gradient contribution also depends on the score, so its minimising baseline can differ from $V^\pi$.

## 2 One-step temporal difference

Monte Carlo observes the entire return. One-step temporal difference (TD) observes the immediate reward and uses the value of the next prefix for the remaining return. To identify what this estimates, first derive the one-step target with the exact state value.

### Bellman identities

**Prefix and token fixed.** Split the return just after the immediate reward, with $G_{T+1}=0$.

$$
G_t=r_t+G_{t+1}.
$$

The state contains the information needed to predict future rewards under $\pi$. For an LLM it includes the whole prefix. Conditioning first on the next state and then using the Markov property gives

$$
\begin{aligned}
&\mathbb E_\pi[G_{t+1}\mid S_t,A_t]\\
&=\mathbb E_\pi\!\left[
  \mathbb E_\pi[G_{t+1}\mid S_t,A_t,S_{t+1}]
  \mid S_t,A_t\right]\\
&=\mathbb E_\pi[V^\pi(S_{t+1})\mid S_t,A_t].
\end{aligned}
$$

Substitution gives the **action-value Bellman identity**.

$$
\begin{aligned}
&Q^\pi(S_t,A_t)\\
&=\mathbb E_\pi[G_t\mid S_t,A_t]\\
&=\mathbb E_\pi[r_t+G_{t+1}\mid S_t,A_t]\\
&=\mathbb E_\pi[r_t+V^\pi(S_{t+1})\mid S_t,A_t].
\end{aligned}
$$

The quantity $r_t+V^\pi(S_{t+1})$ is the **one-step target**. It still includes any randomness in the immediate reward and next state.

**Prefix alone fixed.** At $S_t=s_t$, the policy draws token $a$ with probability $\pi(a\mid s_t)$. Average both sides of the action-value identity over this draw.

$$
\begin{aligned}
&\underbrace{\sum_a\pi(a\mid s_t)Q^\pi(s_t,a)}_{V^\pi(s_t)}\\
&=\sum_a\pi(a\mid s_t)\\
&\qquad\cdot\mathbb E_\pi\!\left[
 r_t+V^\pi(S_{t+1})
 \,\middle|\,
 \substack{S_t=s_t\\A_t=a}
 \right]\\
&=\mathbb E_\pi\!\left[
 \begin{aligned}
 &\mathbb E_\pi[r_t+V^\pi(S_{t+1})\\
 &\qquad\mid S_t,A_t]
 \end{aligned}
 \,\middle|\, S_t=s_t\right]\\
&=\mathbb E_\pi[r_t+V^\pi(S_{t+1})\mid S_t=s_t].
\end{aligned}
$$

On the left, the policy-weighted average of the action values is the state value. On the right, the inner expectation averages the outcomes of each token. The outer expectation averages over the token draw. By the tower property, only the prefix remains fixed.

This gives the **state-value Bellman recursion**.

$$
\boxed{
\begin{aligned}
&V^\pi(s_t)\\
&=\mathbb E_\pi[r_t+V^\pi(S_{t+1})\mid S_t=s_t].
\end{aligned}}
$$

The same one-step target $r_t+V^\pi(S_{t+1})$ has two conditional means.

| Held fixed | Mean target | After subtracting $V^\pi(s_t)$ |
| --- | --- | --- |
| Prefix and token | $Q^\pi(s_t,a_t)$ | $A^\pi(s_t,a_t)$ |
| Prefix alone | $V^\pi(s_t)$ | $0$ |

### The TD residual

Substitute the first identity into $A^\pi=Q^\pi-V^\pi$. Since $S_t$ fixes the baseline, it can move inside the expectation.

$$
\begin{aligned}
&A^\pi(S_t,A_t)\\
&=\mathbb E_\pi[r_t+V^\pi(S_{t+1})\mid S_t,A_t]\\
&\quad -V^\pi(S_t)\\
&=\mathbb E_\pi\!\left[
 \begin{aligned}
 &r_t+V^\pi(S_{t+1})\\
 &{}-V^\pi(S_t)
 \end{aligned}
 \,\middle|\, S_t,A_t\right].
\end{aligned}
$$

The difference inside the expectation is the **TD residual**, also called the **TD error**. Evaluating it on one transition gives one estimate of the advantage. We write $\delta_t^\pi$ for the residual with exact values and $\delta_t$ for the residual with the learned critic.

$$
\begin{aligned}
\delta_t^\pi &= r_t+V^\pi(S_{t+1})-V^\pi(S_t),\\
\delta_t &= r_t+V_\phi(S_{t+1})-V_\phi(S_t).
\end{aligned}
$$

Using a prediction for the remaining return is called **bootstrapping**. With Monte Carlo the critic supplied only the baseline. Here it also predicts what follows the selected token.

### Deterministic LLM transitions

For an autoregressive LLM, the transition appends $a_t$ to $s_t$.

$$
s_{t+1}=(x,y_{<t},a_t).
$$

If $r_t$ is also determined by $(s_t,a_t)$, both terms of the one-step target are fixed. Averaging a fixed quantity leaves it unchanged, so the action-value identity reduces to

$$
Q^\pi(s_t,a_t)=r_t+V^\pi(s_{t+1}).
$$

Subtracting the current state value gives

(eq-22)=
```{math}
:nowrap:

\begin{equation}
\begin{aligned}
&A^\pi(s_t,a_t)\\
&=r_t+V^\pi(s_{t+1})-V^\pi(s_t).
\end{aligned}\tag{22}
\end{equation}
```

With exact state values the residual then equals the advantage on each transition. Later tokens can still vary. Their possible continuations have already been averaged into $V^\pi(s_{t+1})$. If the immediate reward is stochastic, the conditional expectation is still needed.

### Terminal reward example

Let $r_T$ be the only reward. Then $G_t=r_T$ for every generated token in this rollout. The state value is the expected final score given the prefix.

$$
V^\pi(s_t)=\mathbb E_\pi[r_T\mid S_t=s_t].
$$

For a nonterminal token, $r_t=0$. Equation [(22)](#eq-22) reduces to

$$
A^\pi(s_t,a_t)=V^\pi(s_{t+1})-V^\pi(s_t).
$$

Selecting a token can change the expected final score even when it earns no immediate reward. At true termination there are no further rewards, so $V^\pi(s_{T+1})=0$ and the final residual is $r_T-V^\pi(s_T)$.

The critic predicts an average final score from the prompt and tokens generated so far. The **realised score** $r_T$ is the reward for the particular answer actually completed. For $t<T$ both estimators subtract the same prediction made before the draw.

$$
\begin{aligned}
\widehat A_t^{\mathrm{MC}}&=r_T-V_\phi(s_t),\\
\delta_t&=V_\phi(s_{t+1})-V_\phi(s_t).
\end{aligned}
$$

Suppose the critic predicts a final score of $0.6$ before selecting the token and $0.8$ immediately afterwards. The completed answer eventually scores $0.3$.

- **Monte Carlo** assigns $0.3-0.6=-0.3$. The answer actually generated scored below the prediction made before the draw.
- **One-step TD** assigns $0.8-0.6=+0.2$. Appending the token raised the predicted final score. Computing this weight requires no later tokens, even if both estimates are computed after the rollout.

The token may have been a good choice followed by poor ones. A single completed answer with a score of $0.3$ cannot tell us whether either predicted average was wrong.

Suppose $0.6$ and $0.8$ really are the expected scores at the two prefixes. Both prediction errors are zero while the TD residual is $+0.2$. A nonzero residual can reflect a genuine improvement in expected return.

### 2.1 Conditional unbiasedness

**Exact values.** Fix the prefix and the token. The action-value identity above gives

$$
\mathbb E_\pi[\delta_t^\pi\mid S_t,A_t]=A^\pi(S_t,A_t).
$$

This holds even with random rewards or transitions. Equation [(22)](#eq-22) is the special case in which the residual already equals its conditional mean.

**Learned critic.** Substitute $V_\phi=V^\pi+\epsilon$ at both prefixes on the same transition.

$$
\begin{aligned}
\delta_t
&=r_t+V_\phi(S_{t+1})-V_\phi(S_t)\\
&=r_t+V^\pi(S_{t+1})+\epsilon(S_{t+1})\\
&\quad-V^\pi(S_t)-\epsilon(S_t)\\
&=\delta_t^\pi+\epsilon(S_{t+1})-\epsilon(S_t).
\end{aligned}
$$

An overestimate at the next prefix raises the credit. An overestimate at the current prefix lowers it. Equal errors cancel on that transition.

Average over the possible outcomes of this choice. Subtract the token’s true advantage to isolate its conditional bias.

$$
\begin{aligned}
&\mathbb E_\pi[\delta_t\mid S_t,A_t]-A^\pi(S_t,A_t)\\
&=\mathbb E_\pi[\epsilon(S_{t+1})\mid S_t,A_t]-\epsilon(S_t).
\end{aligned}
$$

This bias vanishes for the token exactly when its mean next-state error equals the current error. For a deterministic transition we can compare the two errors directly.

### 2.2 Conditional zero mean

**Exact values.** Section 2.1 fixed both the prefix and the token. The mean residual for that choice was its advantage. Now fix **only the prefix** and let the policy draw the token. Applying the tower property from {doc}`Properties of the true advantage <advantage>` gives

$$
\begin{aligned}
&\mathbb E_\pi[\delta_t^\pi\mid S_t=s_t]\\
&=\mathbb E_\pi\!\left[
  \mathbb E_\pi[\delta_t^\pi\mid S_t,A_t]
  \mid S_t=s_t\right]\\
&=\sum_a\pi(a\mid s_t)\\
&\qquad\cdot\underbrace{\mathbb E_\pi[\delta_t^\pi\mid S_t{=}s_t,A_t{=}a]}_{A^\pi(s_t,a)}\\
&=\sum_a\pi(a\mid s_t)A^\pi(s_t,a)\\
&=0.
\end{aligned}
$$

The inner mean can be positive or negative for a particular token. It is the policy-weighted average of these advantages that vanishes.

**Alternative derivation.** The state-value Bellman recursion gives the same result directly.

$$
\begin{aligned}
&\mathbb E_\pi[\delta_t^\pi\mid S_t=s_t]\\
&=\mathbb E_\pi[r_t+V^\pi(S_{t+1})\mid S_t=s_t]\\
&\quad-V^\pi(s_t)\\
&=V^\pi(s_t)-V^\pi(s_t)=0.
\end{aligned}
$$

The first proof uses conditional unbiasedness for each token. The second shows exactly when the mean one-step target equals the baseline. We can use that test for a learned critic even when its estimates are biased for individual tokens.

**Learned critic.** Replace $V^\pi$ by $V_\phi$. With only the prefix fixed, the current prediction can be taken outside the average.

$$
\begin{aligned}
&\mathbb E_\pi[\delta_t\mid S_t=s_t]\\
&=\mathbb E_\pi[r_t+V_\phi(S_{t+1})\mid S_t=s_t]\\
&\quad-V_\phi(s_t).
\end{aligned}
$$

Setting this expression to zero gives the necessary and sufficient condition at $s_t$.

$$
V_\phi(s_t)=\mathbb E_\pi[r_t+V_\phi(S_{t+1})\mid S_t=s_t].
$$

The true value satisfies this recursion by construction. A fitted critic can violate it. In terms of the prediction errors, the condition is

$$
\mathbb E_\pi[\epsilon(S_{t+1})\mid S_t=s_t]=\epsilon(s_t).
$$

Section 2.1 required this equality for **each token**. Here it is enough for the errors to balance **across tokens**.

Requiring the recursion at **every** reachable prefix with the correct terminal value is stronger. In a finite episode it recovers $V^\pi$ by backward induction.

### 2.3 Policy-gradient unbiasedness

**Exact values.** Since $S_t,A_t$ fix $u_t$, the second implication in {doc}`Properties of the true advantage <advantage>` applies.

$$
\begin{aligned}
\mathbb E_\pi[\delta_t^\pi u_t\mid S_t,A_t]
&=u_t\,\mathbb E_\pi[\delta_t^\pi\mid S_t,A_t]\\
&=A^\pi(S_t,A_t)u_t.
\end{aligned}
$$

Averaging and summing over positions gives $g$. The result also explains which substitution can introduce bias. Keep the same learned baseline $b_t=V_\phi(S_t)$ throughout the next calculation. Both targets have conditional mean $Q^\pi(S_t,A_t)$.

$$
\begin{aligned}
&\mathbb E_\pi[(G_t-b_t)u_t]\\
&=\mathbb E_\pi[(Q^\pi(S_t,A_t)-b_t)u_t]\\
&=\mathbb E_\pi[(r_t+V^\pi(S_{t+1})-b_t)u_t].
\end{aligned}
$$

Thus replacing the sampled future by its **true** expected return preserves the expected update, even with a learned baseline.

**Learned critic.** Now use $V_\phi$ at the next prefix as well. Multiply the error expansion in Section 2.1 by $u_t$, take expectations and subtract the exact contribution.

$$
\begin{aligned}
&\mathbb E_\pi[(\delta_t-A^\pi(S_t,A_t))u_t]\\
&=\mathbb E_\pi[\epsilon(S_{t+1})u_t]\\
&\quad-\underbrace{\mathbb E_\pi[\epsilon(S_t)u_t]}_{0\ \text{by (19)}}.
\end{aligned}
$$

The current error is common to every token. The next prefix contains the token itself, so the next error can vary with the choice. Summing over positions gives the full gradient bias

$$
\Delta_{\mathrm{TD}}
=\mathbb E_\pi\!\left[\sum_{t=0}^{T}
\epsilon(S_{t+1})u_t\right].
$$

The gradient is unbiased exactly when this vector vanishes. A successor error that has the same conditional mean for every token at a prefix cancels there by [(19)](#eq-19). Other cancellations across positions are possible.

### 2.4 Useful learning signal

**Exact values.** The expected direction is $g$, so the first-order gain is positive whenever $g\ne0$.

**Learned critic.** The expected direction is $g+\Delta_{\mathrm{TD}}$. It is an ascent direction exactly when $g^\top\Delta_{\mathrm{TD}}>-\|g\|^2$.

Consider the two-token example in {doc}`Properties of the true advantage <advantage>`, Section 5. Suppose the first token earns no immediate reward. Each branch then ends with a fixed final action paying $q_a$ or $q_b$, where $q_a>q_b$. Only the first draw depends on $\theta$. Let $v_a,v_b$ be the critic’s predictions just after the two possible first tokens.

$$
\begin{aligned}
g&=p(1-p)(q_a-q_b),\\
\mathbb E_\pi[\widehat g_{\mathrm{TD}}]
&=p(1-p)(v_a-v_b).
\end{aligned}
$$

The critic can get the size of the difference wrong and still favour the better choice if $v_a>v_b$. Equal predictions erase the signal. Reversing their order reverses the update.

### Sampling variance

For a deterministic transition and reward, fixing the prefix and token fixes the one-step residual. Monte Carlo can still vary with every later draw. One-step TD removes that source of variation while relying on the next value prediction. Observing more rewards before bootstrapping lets us vary that reliance.

## 3 Generalised advantage estimation

### From one step to the full return

Monte Carlo and one-step TD differ in how they estimate $Q^\pi$. With the same learned baseline, their weights are

$$
\begin{aligned}
\widehat A_t^{\mathrm{MC}}&=\underbrace{G_t}_{\text{observed return}}-V_\phi(S_t),\\
\delta_t&=\underbrace{r_t+V_\phi(S_{t+1})}_{\text{one-step target}}-V_\phi(S_t).
\end{aligned}
$$

Both estimate the advantage without a separate action-value critic. Monte Carlo observes all remaining rewards. One-step TD observes one reward and predicts the rest. Between these extremes, we can observe several rewards before relying on the critic.

The **next** residual corrects the prediction the first residual used. Provided at least two steps remain, adding them gives

$$
\begin{aligned}
&\delta_t+\delta_{t+1}\\
&=r_t+V_\phi(S_{t+1})-V_\phi(S_t)\\
&\quad+r_{t+1}+V_\phi(S_{t+2})-V_\phi(S_{t+1})\\
&=r_t+r_{t+1}+V_\phi(S_{t+2})-V_\phi(S_t).
\end{aligned}
$$

The two occurrences of $V_\phi(S_{t+1})$ cancel. We have exchanged one prediction for an observed reward and a prediction one step further ahead.

Write $N=T-t+1$ for the number of rewards remaining in a completed rollout. Using the same critic throughout, the **$n$-step estimator** for $1\le n\le N$ is

$$
\begin{aligned}
&\widehat A_t^{(n)}=\sum_{k=t}^{t+n-1}\delta_k\\
&=\sum_{k=t}^{t+n-1} r_k+V_\phi(S_{t+n})-V_\phi(S_t).
\end{aligned}
$$

At $n=N$ there is nothing left to predict. Since $V_\phi(S_{T+1})=0$,

$$
\begin{aligned}
\sum_{k=t}^T\delta_k
&=G_t+V_\phi(S_{T+1})-V_\phi(S_t)\\
&=G_t-V_\phi(S_t)=\widehat A_t^{\mathrm{MC}}.
\end{aligned}
$$

This telescoping identity holds on each completed rollout, even with an inaccurate critic. The original baseline remains. The same derivation applies with $V^\pi$ in place of $V_\phi$.

### Exponentially weighted residuals

Adding a fraction $\lambda\in[0,1]$ of the next correction blends the one-step and two-step estimates.

$$
\begin{aligned}
&\delta_t+\lambda\delta_{t+1}\\
&=(1-\lambda)\delta_t+\lambda(\delta_t+\delta_{t+1})\\
&=(1-\lambda)\widehat A_t^{(1)}+\lambda\widehat A_t^{(2)}.
\end{aligned}
$$

Applying the same factor to each successive correction gives **generalised advantage estimation (GAE)**. We keep the return undiscounted. Here $\lambda$ controls how much of each later residual enters the estimate.

$$
\begin{aligned}
\widehat A_t^{\mathrm{GAE}}&=\sum_{k=t}^{T}\lambda^{k-t}\delta_k,\\
\widehat A_t^{\mathrm{GAE},\pi}&=\sum_{k=t}^{T}\lambda^{k-t}\delta_k^\pi.
\end{aligned}
$$

The first line uses the critic. The second uses exact values. Separating the first term gives the backward recursion $\widehat A_t^{\mathrm{GAE}}=\delta_t+\lambda\widehat A_{t+1}^{\mathrm{GAE}}$ with $\widehat A_{T+1}^{\mathrm{GAE}}=0$.

To see the mixture of horizons, take $\widehat A_t^{(0)}=0$. The residual at offset $n-1$ is the difference $\widehat A_t^{(n)}-\widehat A_t^{(n-1)}$. Collecting the coefficients of the partial sums gives

$$
\begin{aligned}
\widehat A_t^{\mathrm{GAE}}
&=\sum_{n=1}^{N}\lambda^{n-1}
  (\widehat A_t^{(n)}-\widehat A_t^{(n-1)})\\
&=(1-\lambda)\sum_{n=1}^{N-1}\lambda^{n-1}\widehat A_t^{(n)}\\
&\quad+\lambda^{N-1}\widehat A_t^{(N)}.
\end{aligned}
$$

The final horizon receives the remaining weight, so the horizon weights sum to one. The current residual always has coefficient one. With $\lambda=0$ we recover one-step TD. With $\lambda=1$ the sum telescopes to Monte Carlo.

### Critic errors under partial cancellation

In Section 2.1 each learned residual differed from its exact counterpart by $\epsilon(S_{k+1})-\epsilon(S_k)$. The next-state error enters one residual positively and the next residual negatively. Their weights now differ by a factor of $\lambda$.

$$
\begin{aligned}
&\widehat A_t^{\mathrm{GAE}}-\widehat A_t^{\mathrm{GAE},\pi}\\
&=\sum_{j=0}^{N-1}\lambda^j
  [\epsilon(S_{t+j+1})-\epsilon(S_{t+j})]\\
&=-\epsilon(S_t)
 +\sum_{j=1}^{N-1}(\lambda^{j-1}-\lambda^j)\epsilon(S_{t+j})\\
&\quad+\lambda^{N-1}\underbrace{\epsilon(S_{T+1})}_{0}.
\end{aligned}
$$

Write $F_t^\lambda$ for the remaining contribution from **future** prediction errors. This separates them from the error in the original baseline.

$$
\begin{aligned}
F_t^\lambda&=(1-\lambda)\sum_{j=1}^{N-1}\lambda^{j-1}\epsilon(S_{t+j}),\\
\widehat A_t^{\mathrm{GAE}}
&=\widehat A_t^{\mathrm{GAE},\pi}-\epsilon(S_t)+F_t^\lambda.
\end{aligned}
$$

At $\lambda=0$, $F_t^0=\epsilon(S_{t+1})$, including zero at termination. At $\lambda=1$, $F_t^1=0$. These are precisely the TD and Monte Carlo error terms.

### 3.1 Conditional unbiasedness

**Exact values.** Fix the prefix and token at time $t$. The first residual has conditional mean $A^\pi(S_t,A_t)$ by Section 2.1. For any later step $k>t$, the history $H_k$ just before drawing token $k$ contains the prompt, all earlier tokens and their rewards. In particular it fixes $S_t,A_t$. Given $H_k$, the policy draws from $\pi(\cdot\mid S_k)$ and the state determines the distribution of the next outcome. Hence Section 2.2 gives

$$
\begin{aligned}
&\mathbb E_\pi[\delta_k^\pi\mid H_k]
=\mathbb E_\pi[\delta_k^\pi\mid S_k]=0,\\[4pt]
&\mathbb E_\pi[\delta_k^\pi\mid S_t,A_t]\\
&=\mathbb E_\pi\!\left[
  \mathbb E_\pi[\delta_k^\pi\mid H_k]
  \mid S_t,A_t\right]\\
&=\mathbb E_\pi[0\mid S_t,A_t]=0.
\end{aligned}
$$

With variable response lengths, sum to a common finite horizon $K$, padding residuals by zero after termination. This avoids conditioning on the eventual length. For every fixed $\lambda\in[0,1]$,

$$
\begin{aligned}
&\mathbb E_\pi[\widehat A_t^{\mathrm{GAE},\pi}\mid S_t,A_t]\\
&=\mathbb E_\pi[\delta_t^\pi\mid S_t,A_t]\\
&\quad+\sum_{k=t+1}^{K}\lambda^{k-t}
  \underbrace{\mathbb E_\pi[\delta_k^\pi\mid S_t,A_t]}_{0}\\
&=A^\pi(S_t,A_t).
\end{aligned}
$$

**Learned critic.** Apply the same conditioning to the error decomposition.

$$
\begin{aligned}
&\mathbb E_\pi[\widehat A_t^{\mathrm{GAE}}\mid S_t,A_t]
  -A^\pi(S_t,A_t)\\
&=\mathbb E_\pi[F_t^\lambda\mid S_t,A_t]-\epsilon(S_t).
\end{aligned}
$$

For this token, the conditional bias vanishes exactly when the mean contribution from future errors equals the current baseline error.

### 3.2 Conditional zero mean

**Exact values.** {doc}`Properties of the true advantage <advantage>` gives zero mean at every prefix for all $\lambda$.

**Learned critic.** Average over the token draw as well. The exact part cancels, leaving

$$
\begin{aligned}
&\mathbb E_\pi[\widehat A_t^{\mathrm{GAE}}\mid S_t]\\
&=\mathbb E_\pi[F_t^\lambda\mid S_t]-\epsilon(S_t).
\end{aligned}
$$

Zero mean requires the errors to balance only in the average across tokens. For $\lambda=0$ this is the local Bellman condition. For $\lambda=1$ the mean is $-\epsilon(S_t)$.

### 3.3 Policy-gradient unbiasedness

**Exact values.** Section 3.1 and the score-weighted tower argument in {doc}`Properties of the true advantage <advantage>` give the correct expected gradient for every $\lambda$.

**Learned critic.** Multiply by the score before averaging. The current baseline error cancels by [(19)](#eq-19).

$$
\begin{aligned}
&\mathbb E_\pi[(\widehat A_t^{\mathrm{GAE}}-A^\pi(S_t,A_t))u_t]\\
&=\mathbb E_\pi[F_t^\lambda u_t]
 -\underbrace{\mathbb E_\pi[\epsilon(S_t)u_t]}_{0}.
\end{aligned}
$$

The full gradient bias is therefore

$$
\Delta_\lambda=\mathbb E_\pi\!\left[\sum_{t=0}^{T}F_t^\lambda u_t\right].
$$

Policy-gradient unbiasedness holds exactly when $\Delta_\lambda=0$. At $\lambda=0$ we recover $\Delta_{\mathrm{TD}}$. At $\lambda=1$ the bias vanishes for any fixed state baseline. For intermediate values, the future errors can depend on the drawn token and survive multiplication by its score.

### 3.4 Useful learning signal

**Exact values.** For $g\ne0$ the expected update is an ascent direction for every $\lambda$.

**Learned critic.** The condition is $g^\top\Delta_\lambda>-\|g\|^2$. In the two-token example from Section 2.4, the correction at the final step is the realised reward minus the predicted value of that branch. For branch $a$, adding a fraction $\lambda$ of this correction changes $v_a$ to $(1-\lambda)v_a+\lambda q_a$. The same holds for $b$. Thus

$$
\begin{aligned}
&\mathbb E_\pi[\widehat g_{\mathrm{GAE}}]\\
&=p(1-p)\big[(1-\lambda)(v_a-v_b)\\
&\qquad\qquad+\lambda(q_a-q_b)\big].
\end{aligned}
$$

Since $q_a>q_b$, the update points uphill precisely when the bracket is positive. At $\lambda=1$ the true ordering determines the sign. For any fixed $\lambda<1$, sufficiently inaccurate predictions can erase or reverse it.

### Bias and variance

With exact values, later residuals have mean zero given the preceding history. For $t\le j<k$, that history already determines $\delta_j^\pi$, so

$$
\begin{aligned}
&\mathbb E_\pi[\delta_j^\pi\delta_k^\pi\mid S_t,A_t]\\
&=\mathbb E_\pi\!\left[\delta_j^\pi
  \mathbb E_\pi[\delta_k^\pi\mid H_k]\mid S_t,A_t\right]=0.
\end{aligned}
$$

The conditional covariances vanish. Assuming finite second moments,

$$
\begin{aligned}
&\operatorname{Var}_\pi(\widehat A_t^{\mathrm{GAE},\pi}\mid S_t,A_t)\\
&=\sum_{k=t}^{K}\lambda^{2(k-t)}
  \operatorname{Var}_\pi(\delta_k^\pi\mid S_t,A_t).
\end{aligned}
$$

Giving later residuals greater weight can only increase or leave unchanged this single-token conditional variance. With a learned critic the residuals can be correlated. Larger $\lambda$ places more weight on sampled rewards and less on early predictions. Neither the size of the bias nor the variance of the full gradient has a general monotonic guarantee.

## 4 Comparison of estimators

Each row estimates the same credit, $Q^\pi(S_t,A_t)-V^\pi(S_t)$. The first two tests concern credit at a fixed prefix and token, then at a fixed prefix alone. The last two concern the full expected update.

Write $e_t=\epsilon(S_t)$ for the critic’s error at the current prefix. Each entry gives the condition for the property to hold.

| Estimator and value | 1. Correct token mean | 2. Zero prefix mean | 3. Unbiased gradient | 4. Ascent |
| --- | --- | --- | --- | --- |
| Monte Carlo, $V^\pi$ | Yes | Yes | Yes | Yes |
| Monte Carlo, $V_\phi$ | $e_t=0$ | $e_t=0$ | Yes | Yes |
| One-step TD, $V^\pi$ | Yes | Yes | Yes | Yes |
| One-step TD, $V_\phi$ | $\mathbb E_\pi[e_{t+1}\mid S_t,A_t]=e_t$ | $\mathbb E_\pi[e_{t+1}\mid S_t]=e_t$ | $\Delta_{\mathrm{TD}}=0$ | $g^\top(g+\Delta_{\mathrm{TD}})>0$ |
| GAE, $V^\pi$, all $\lambda$ | Yes | Yes | Yes | Yes |
| GAE, $V_\phi$, $0<\lambda<1$ | $\mathbb E_\pi[F_t^\lambda\mid S_t,A_t]=e_t$ | $\mathbb E_\pi[F_t^\lambda\mid S_t]=e_t$ | $\Delta_\lambda=0$ | $g^\top(g+\Delta_\lambda)>0$ |
| GAE, $V_\phi$, $\lambda=1$ | $e_t=0$ | $e_t=0$ | Yes | Yes |

**Yes** means guaranteed under the sampling assumptions above. Ascent assumes $g\ne0$. GAE at $\lambda=0$ gives the one-step TD row.

Monte Carlo with an imperfect baseline illustrates the central distinction. The credit assigned to every token at a prefix can be shifted by the same amount without changing the expected update. Bootstrapping adds errors that can vary with the chosen token.

## 5 Advantage-weighted surrogate objective

### The actor loss

Collect $B$ rollouts under $\pi_{\theta_0}$. In rollout $i$, positions $0,\ldots,T_i$ cover the generated tokens. For each one, compute $\widehat A_{i,t}$ using Monte Carlo, one-step TD or GAE. Write $\ell_{i,t}(\theta)=\log\pi_\theta(a_{i,t}\mid s_{i,t})$.

To obtain the sum in [(21)](#eq-21) by differentiation, multiply each log-probability by its estimated advantage **before** summing over positions. Average the sums over rollouts.

$$
\begin{aligned}
\mathcal L_{\mathrm{actor}}(\theta)
&=-\frac1B\sum_{i=1}^B\sum_{t=0}^{T_i}
 w_{i,t}\,\ell_{i,t}(\theta),\\
w_{i,t}&=\operatorname{stopgrad}(\widehat A_{i,t}).
\end{aligned}
$$

The operator $\operatorname{stopgrad}$ preserves the numerical weight and sets its derivative to zero. If the actor and critic share parameters, differentiating the product without it could add $\ell_{i,t}\nabla_\theta\widehat A_{i,t}$.

### The update at the sampling policy

At $\theta_0$, the negative loss gradient is the batch estimate of the policy gradient.

$$
\begin{aligned}
&-\left.\nabla_\theta\mathcal L_{\mathrm{actor}}(\theta)\right|_{\theta=\theta_0}\\
&=\frac1B\sum_{i=1}^B\sum_{t=0}^{T_i}
 \widehat A_{i,t}\left.\nabla_\theta\ell_{i,t}(\theta)\right|_{\theta=\theta_0}\\
&=\widehat g_B.
\end{aligned}
$$

The minus sign converts loss minimisation into gradient ascent. The choice of advantage estimator determines the mean of $\widehat g_B$. With exact values or a Monte Carlo return and a fixed state baseline, it equals $\nabla_\theta J(\theta_0)$. With a learned critic and bootstrapping, the bias is $\Delta_{\mathrm{TD}}$ or $\Delta_\lambda$. The ascent test applies to this expected update.

## Sources

These notes work through chapter 6 of Nathan Lambert's [RLHF Book](https://rlhfbook.com/).
