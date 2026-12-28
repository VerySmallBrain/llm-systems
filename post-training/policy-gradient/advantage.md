# Properties of the true advantage

:::{admonition} Overview
:class: overview

- The advantage is how much choosing a token changes the expected return: $A^\pi = Q^\pi - V^\pi$.
- Using it as the credit leaves the policy gradient unchanged.
- An estimator with the right mean for every prefix and token also gives zero mean per prefix and the right gradient.
:::

## Conceptual progression

::::::{container} sketch-chart
:::::{container} row
::::{container} box
**Return-to-go as credit**

$\nabla_\theta J=\mathbb E_\pi\left[\sum_t G_tu_t\right]$

The result of the previous chapter
::::
:::::
:::::{container} row
::::{container} box goal
**Show that the advantage is valid credit**

Problem: the return-to-go judges a token by one sampled continuation
::::
:::::
:::::{container} row
::::{container} box
**Subtract a baseline**

$\mathbb E_\pi[V^\pi(S_t)u_t\mid S_t]=0$

The prefix is fixed, so the baseline cancels
::::
::::{container} box
**Average the continuations**

$\mathbb E_\pi[G_t\mid S_t,A_t]=Q^\pi$

The token is fixed, so its score is too
::::
:::::
:::::{container} row
::::{container} box
**Advantage-weighted policy gradient**

$A^\pi=Q^\pi-V^\pi$

$\nabla_\theta J=\mathbb E_\pi\left[\sum_t A^\pi u_t\right]$

Same gradient, new credit
::::
:::::
:::::{container} row
::::{container} box goal
**Find what an estimate must preserve**

Problem: the true advantage is an exact average we cannot compute
::::
:::::
:::::{container} row
::::{container} box
**Fix the prefix and token**

$\mathbb E_\pi[A^\pi\mid S_t,A_t]=A^\pi$

The target for any estimator
::::
::::{container} box
**Fix only the prefix**

$\mathbb E_\pi[A^\pi\mid S_t]=0$

Better and worse tokens balance out
::::
:::::
:::::{container} row
::::{container} box
**The learning signal**

$\mathbb E_\pi[A^\pi u_t\mid S_t]=\sum_a Q^\pi\,\nabla_\theta\pi_\theta$

Zero-mean credit can still give a nonzero gradient
::::
:::::
:::::{container} row
::::{container} box
**Conditional unbiasedness**

$\mathbb E_\pi[\widehat A_t\mid S_t,A_t]=A^\pi$

An estimate that is right on average for every prefix and token
::::
:::::
:::::{container} row
::::{container} box
**Zero mean follows**

$\mathbb E_\pi[\widehat A_t\mid S_t]=0$

Not enough alone: $\widehat A_t=0$ teaches nothing
::::
::::{container} box
**Unbiased gradient follows**

$\mathbb E_\pi\left[\sum_t\widehat A_tu_t\right]=\nabla_\theta J$

Also holds for $A^\pi+c(S_t)$, which is biased
::::
:::::
:::::{container} row
::::{container} box plain
**Next: how do we estimate it from rollouts?**

$A^\pi\longrightarrow\widehat A_t$

{doc}`Advantage estimation <estimation>`
::::
:::::
::::::

## 0 Preliminaries

In {doc}`Policy gradient derivation <derivation>`, a token’s **credit** $\Psi_t$ is the weight multiplying its policy score in [(18)](#eq-18). We showed that the return-to-go $G_t$ is valid credit. Here we show that weighting the score by the change in **expected** return from choosing that token preserves the same policy gradient.

### State and action values

Write $\pi=\pi_\theta$. At position $t$, the prefix $s_t=(x,y_{<t})$ consists of the prompt and the tokens already generated. The selected token is $a_t=y_t$. Uppercase $S_t,A_t$ denote random variables and lowercase $s_t,a_t$ their realised values. The **policy score** is the gradient of the selected token’s log-probability.

$$
\begin{aligned}
\ell_t&=\log\pi_\theta(A_t\mid S_t),\\
u_t&=\nabla_\theta\ell_t.
\end{aligned}
$$

The return-to-go $G_t=\sum_{k=t}^T r_k$ includes the immediate reward $r_t$. As in {doc}`Policy gradient derivation <derivation>`, $T$ is the last generated token index, $\gamma=1$ and $\mathbb E_\pi$ averages under the trajectory distribution $p_\theta$. We take contributions after termination to be zero.

Keep the position $t$ fixed. Read the information to the right of $\mid$ as what stays fixed if we repeat generation.

| Held fixed | Averaged over | Mean return |
| --- | --- | --- |
| Prefix and token | Outcomes of that choice and later draws | $Q^\pi(s_t,a_t)$ |
| Prefix alone | The token draw and its outcomes | $V^\pi(s_t)$ |
| Neither | The prefix reached as well | $\mathbb E_\pi[G_t]$ |

The **state value** is the expected return before the token is drawn. The **action value** is the expected return once we know which token was chosen.

$$
\begin{aligned}
V^\pi(s)&=\mathbb E_\pi[G_t\mid S_t=s],\\
Q^\pi(s,a)&=\mathbb E_\pi[G_t\mid S_t=s,A_t=a].
\end{aligned}
$$

$\mathbb E_\pi[G_t\mid S_t=s_t]$ is a number for one specified prefix. Leaving $S_t$ unspecified gives the random variable $V^\pi(S_t)$, whose value depends on which prefix the rollout reaches.

### The tower property

An average over continuations from a prefix can be computed in two stages. Group the continuations by their first token, average within each group, then weight the group means by the probabilities of the tokens.

For a discrete quantity $X$, abbreviate $P_\pi(X=x\mid S_t=s)$ by $P_\pi(x\mid s)$. The conditional product rule gives $P_\pi(x,a\mid s)=\pi(a\mid s)P_\pi(x\mid s,a)$. Hence

$$
\begin{aligned}
&\mathbb E_\pi[X\mid S_t=s]\\
&=\sum_x xP_\pi(x\mid s)\\
&=\sum_x x\sum_a P_\pi(x,a\mid s)\\
&=\sum_a\pi(a\mid s)\sum_x xP_\pi(x\mid s,a)\\
&=\sum_a\pi(a\mid s)\,
  \mathbb E_\pi[X\mid S_t{=}s,A_t{=}a].
\end{aligned}
$$

The same identity holds for integrable $X$, using integrals where appropriate. In nested expectation notation,

$$
\begin{aligned}
&\mathbb E_\pi[X\mid S_t]\\
&=\mathbb E_\pi\!\left[
 \mathbb E_\pi[X\mid S_t,A_t]\mid S_t\right].
\end{aligned}
$$

With $X=G_t$, the inner mean is the action value. The outer mean averages over the policy’s next-token distribution.

$$
\begin{aligned}
V^\pi(s)&=\mathbb E_\pi[G_t\mid S_t=s]\\
&=\sum_a\pi(a\mid s)Q^\pi(s,a).
\end{aligned}
$$

### The advantage

The **advantage** compares the expected return after choosing $a_t$ with the policy’s average at the same prefix.

$$
A^\pi(s_t,a_t)=Q^\pi(s_t,a_t)-V^\pi(s_t).
$$

A positive advantage means that this token raises the expected return. The answer actually generated can still turn out poorly.

## 1 Policy-gradient preservation

To replace $G_t$ by $Q^\pi-V^\pi$, we justify two changes to the expected update. We subtract a prefix-dependent baseline and average over the continuation that follows the selected token.

### 1.1 Baseline cancellation

Let $b(S_t)$ be fixed before the token draw. Subtracting it changes the weight to $\Psi_t=G_t-b(S_t)$. At a fixed prefix the baseline is constant across tokens, so its contribution depends on the mean score.

$$
\begin{aligned}
&\mathbb E_\pi[u_t\mid S_t=s]\\
&=\sum_a\pi_\theta(a\mid s)\nabla_\theta\log\pi_\theta(a\mid s)\\
&=\nabla_\theta\sum_a\pi_\theta(a\mid s)\\
&=\nabla_\theta 1=0.
\end{aligned}
$$

The log-derivative identity [(13)](#eq-13) from {doc}`Policy gradient derivation <derivation>` turns $\pi_\theta(a\mid s)\nabla_\theta\log\pi_\theta(a\mid s)$ into $\nabla_\theta\pi_\theta(a\mid s)$. The token probabilities sum to one at every prefix, so the derivative of their sum vanishes. With $S_t$ still fixed,

$$
\begin{aligned}
&\mathbb E_\pi[(G_t-b(S_t))u_t\mid S_t]\\
&=\mathbb E_\pi[G_tu_t\mid S_t]
 -b(S_t)\underbrace{\mathbb E_\pi[u_t\mid S_t]}_{0}\\
&=\mathbb E_\pi[G_tu_t\mid S_t].
\end{aligned}
$$

Averaging over the prefixes reached at $t$ gives

(eq-19)=
```{math}
:nowrap:

\begin{equation}
\begin{aligned}
&\mathbb E_\pi[(G_t-b(S_t))u_t]\\
&=\mathbb E_\pi[G_tu_t].
\end{aligned}\tag{19}
\end{equation}
```

Every such baseline preserves the expected gradient. Choosing $b=V^\pi$ also centres the return at each prefix.

$$
\begin{aligned}
&\mathbb E_\pi[G_t-V^\pi(S_t)\mid S_t]\\
&=\mathbb E_\pi[G_t\mid S_t]-V^\pi(S_t)=0.
\end{aligned}
$$

### 1.2 Replacing the return by the action value

Fixing $S_t,A_t$ determines which log-probability we differentiate. The score $u_t$ is then fixed, while later choices can still change $G_t$. The tower property lets us average over those choices first.

(eq-20)=
```{math}
:nowrap:

\begin{equation}
\begin{aligned}
&\mathbb E_\pi[G_tu_t]\\
&=\mathbb E_\pi[\mathbb E_\pi[G_tu_t\mid S_t,A_t]]\\
&=\mathbb E_\pi[u_t\mathbb E_\pi[G_t\mid S_t,A_t]]\\
&=\mathbb E_\pi[Q^\pi(S_t,A_t)u_t].
\end{aligned}\tag{20}
\end{equation}
```

Averaging over the current token as well would give $V^\pi(S_t)$. The two value functions have the same mean return, yet they play different roles in the gradient.

$$
\begin{aligned}
\mathbb E_\pi[G_t]&=\mathbb E_\pi[Q^\pi(S_t,A_t)]\\
&=\mathbb E_\pi[V^\pi(S_t)].
\end{aligned}
$$

$$
\begin{aligned}
\mathbb E_\pi[G_tu_t]&=\mathbb E_\pi[Q^\pi(S_t,A_t)u_t],\\
\mathbb E_\pi[V^\pi(S_t)u_t]&=0.
\end{aligned}
$$

$Q^\pi$ retains the choice that determines the score. $V^\pi$ is common to all choices and cancels by [(19)](#eq-19).

By the law of total variance, replacing $G_tu_t$ by its conditional mean cannot increase the variance of any component at this position. The variance of the trajectory sum also depends on correlations between positions.

### 1.3 Combining the two identities

Use [(19)](#eq-19) with $b=V^\pi$, then apply [(20)](#eq-20) to the return term.

$$
\begin{aligned}
&\mathbb E_\pi[G_tu_t]\\
&=\mathbb E_\pi[(G_t-V^\pi(S_t))u_t]\\
&=\mathbb E_\pi[G_tu_t]-\mathbb E_\pi[V^\pi(S_t)u_t]\\
&=\mathbb E_\pi[Q^\pi(S_t,A_t)u_t]
   -\mathbb E_\pi[V^\pi(S_t)u_t]\\
&=\mathbb E_\pi[\underbrace{(Q^\pi(S_t,A_t)-V^\pi(S_t))}_{A^\pi(S_t,A_t)}u_t].
\end{aligned}
$$

Linearity of expectation lets us sum this identity over positions even though token choices are dependent. Substitution into the return-to-go formula from {doc}`Policy gradient derivation <derivation>` gives

(eq-21)=
```{math}
:nowrap:

\begin{equation}
\begin{aligned}
&\nabla_\theta J(\theta)\\
&=\mathbb E_{\tau\sim p_\theta}\!\left[\sum_{t=0}^T A^{\pi_\theta}(s_t,a_t)u_t\right].
\end{aligned}\tag{21}
\end{equation}
```

Thus $\Psi_t=A^\pi(s_t,a_t)$ is a **valid credit function**. The objective $J$, the rollout distribution $p_\theta$ and the score $u_t=\nabla_\theta\ell_t$ are unchanged. Only the weight multiplying the score has changed.

## 2 Conditional unbiasedness of the true advantage

Given $S_t,A_t$, both $Q^\pi(S_t,A_t)$ and $V^\pi(S_t)$ are fixed. Their difference is therefore fixed as well.

$$
\begin{aligned}
&\mathbb E_\pi[A^\pi(S_t,A_t)\mid S_t,A_t]\\
&=Q^\pi(S_t,A_t)-V^\pi(S_t)\\
&=A^\pi(S_t,A_t).
\end{aligned}
$$

This identity is automatic for the true advantage. Its role is to specify the target for an estimator. Repeating the experiment with the **same prefix and token** should recover that token’s advantage on average. That target can be positive, negative or zero.

## 3 Conditional zero mean

Now fix **only the prefix**. The policy draws the token. Each possible token is judged relative to the same policy average, so the deviations cancel when weighted by their probabilities.

$$
\begin{aligned}
&\mathbb E_\pi[A^\pi(S_t,A_t)\mid S_t=s_t]\\
&=\sum_a\pi(a\mid s_t)A^\pi(s_t,a)\\
&=\underbrace{\sum_a\pi(a\mid s_t)Q^\pi(s_t,a)}_{V^\pi(s_t)}\\
&\quad -V^\pi(s_t)\underbrace{\sum_a\pi(a\mid s_t)}_{1}\\
&=V^\pi(s_t)-V^\pi(s_t)=0.
\end{aligned}
$$

The cancellation uses the definition $V^\pi(s_t)=\sum_a\pi(a\mid s_t)Q^\pi(s_t,a)$. The identity in Section 2 alone would hold for any function of the prefix and token.

## 4 Unconditional zero mean

Section 3 holds at every prefix. The tower property now averages those zeros over the prefixes reached at the same position $t$.

$$
\begin{aligned}
&\mathbb E_\pi[A^\pi(S_t,A_t)]\\
&=\mathbb E_\pi\!\left[
\underbrace{\mathbb E_\pi[A^\pi(S_t,A_t)\mid S_t]}_{0}
\right]=0.
\end{aligned}
$$

## 5 The learning signal

Return to a fixed prefix. The policy update pairs each token’s advantage with **that token’s score** before averaging. Both factors have mean zero, but both depend on the same draw.

$$
\begin{aligned}
&\mathbb E_\pi[A^\pi(S_t,A_t)u_t\mid S_t=s]\\
&=\sum_a\pi_\theta(a\mid s)A^\pi(s,a)\\
&\qquad\cdot\nabla_\theta\log\pi_\theta(a\mid s)\\
&=\sum_a A^\pi(s,a)\nabla_\theta\pi_\theta(a\mid s)\\
&=\sum_a Q^\pi(s,a)\nabla_\theta\pi_\theta(a\mid s)\\
&\quad-V^\pi(s)\underbrace{\nabla_\theta\sum_a\pi_\theta(a\mid s)}_{0}\\
&=\sum_a Q^\pi(s,a)\nabla_\theta\pi_\theta(a\mid s).
\end{aligned}
$$

Only the policy probabilities are differentiated here. Transferring probability from a lower-value token to a higher-value token leaves the total probability unchanged and raises expected return.

**Two possible tokens.** Let $a$ and $b$ have action values $q_a>q_b$. Write $p=\pi_\theta(a\mid s)=\sigma(\theta)$ for a scalar logit $\theta$, so $\pi_\theta(b\mid s)=1-p$ and $dp/d\theta=p(1-p)$. The expression above becomes

$$
\begin{aligned}
&q_a\frac{dp}{d\theta}+q_b\frac{d(1-p)}{d\theta}\\
&=(q_a-q_b)p(1-p)\\
&>0 \quad (0<p<1).
\end{aligned}
$$

Drawing $a$ gives positive advantage and positive score. Drawing $b$ gives negative advantage and negative score. Both products favour increasing the probability of $a$.

This proves that the expected contribution **can** be nonzero. It vanishes here if the action values coincide. In a full trajectory, contributions can also cancel across prefixes or positions.

## Implications for advantage estimators

Let $\widehat A_t$ be an estimate based on a sampled rollout. Its value can vary across continuations even when the prefix and token are fixed. Assume it is **conditionally unbiased** for every sampled pair.

$$
\mathbb E_\pi[\widehat A_t\mid S_t,A_t]
=A^\pi(S_t,A_t).
$$

### Conditional unbiasedness implies conditional zero mean

Hold the prefix fixed. First average over the outcomes for each token, then over the token draw. The inner mean is the estimator’s defining assumption. The final equality uses Section 3.

$$
\begin{aligned}
&\mathbb E_\pi[\widehat A_t\mid S_t=s]\\
&=\mathbb E_\pi\!\left[
 \mathbb E_\pi[\widehat A_t\mid S_t,A_t]\mid S_t=s\right]\\
&=\sum_a\pi(a\mid s)\,
 \mathbb E_\pi[\widehat A_t\mid S_t{=}s,A_t{=}a]\\
&=\sum_a\pi(a\mid s)A^\pi(s,a)\\
&=0.
\end{aligned}
$$

Averaging over prefixes gives unconditional zero mean as in Section 4.

### Conditional unbiasedness implies policy-gradient unbiasedness

Keep the score inside the product until the prefix and token are fixed. Only then can it be taken outside the inner average.

$$
\begin{aligned}
&\mathbb E_\pi[\widehat A_tu_t\mid S_t]\\
&=\mathbb E_\pi\!\left[
 \mathbb E_\pi[\widehat A_tu_t\mid S_t,A_t]\mid S_t\right]\\
&=\mathbb E_\pi\!\left[
 u_t\mathbb E_\pi[\widehat A_t\mid S_t,A_t]\mid S_t\right]\\
&=\mathbb E_\pi[A^\pi(S_t,A_t)u_t\mid S_t].
\end{aligned}
$$

This equality holds at each prefix. Averaging over prefixes and summing over positions gives the full policy gradient by [(21)](#eq-21).

$$
\begin{aligned}
&\mathbb E_\pi\!\left[\sum_{t=0}^T\widehat A_tu_t\right]\\
&=\mathbb E_\pi\!\left[\sum_{t=0}^T A^\pi(S_t,A_t)u_t\right]\\
&=\nabla_\theta J(\theta).
\end{aligned}
$$

### Why the converses fail

**Zero mean alone.** Assigning $\widehat A_t=0$ to every token gives zero mean at every prefix. It misses both advantages in the two-token example and eliminates the learning signal.

**Correct gradient alone.** Let $\widehat A_t=A^\pi(S_t,A_t)+c(S_t)$ for a nonzero prefix-dependent shift. The conditional bias is $c(S_t)$, but by [(19)](#eq-19)

$$
\begin{aligned}
\mathbb E_\pi[c(S_t)u_t\mid S_t]
&=c(S_t)\mathbb E_\pi[u_t\mid S_t]\\
&=0.
\end{aligned}
$$

The expected gradient is unchanged. {doc}`Advantage estimation <estimation>` shows how precisely this shift arises when a learned baseline replaces the exact state value in Monte Carlo estimation.

## Sources

These notes work through chapter 6 of Nathan Lambert's [RLHF Book](https://rlhfbook.com/).
