# Comparing reward models

:::{admonition} Overview
:class: overview

- A reward head only produces scores. The probability model gives them meaning, and the annotation says which event was observed.
- The same scalar head can support four different objectives.
- Adding a constant to every reward changes nothing for BT and PL, but it changes an ORM's prediction.
:::

## Scores, annotations and likelihoods

### What is the relationship between predicted scores and annotations?

The reward head produces unrestricted real-valued scores. A probability model gives them statistical meaning; the annotation specifies the observed event whose negative log-likelihood is minimised.

$$
\underbrace{\text{Model scores}}_{\text{forward pass}} \longrightarrow \underbrace{\text{Probabilities}}_{\text{probability model}} \longrightarrow \underbrace{\text{NLL}}_{\text{observed supervision}}
$$

### Why do preference-based losses not contain explicit annotations?

Bradley–Terry encodes the annotation by ordering winner before loser: $\ell_{\text{BT}} = -\log \sigma(r_w - r_l)$. Grouped BT extracts ordered pairs from a human ranking; Plackett–Luce uses the ranking order itself. An ORM and a PRM have no such ordering, so their labels appear explicitly in the loss.

| Method | Model output | Probability model | Supervision |
|---|---|---|---|
| {doc}`Vanilla BT <bradley-terry>` | Scalar reward per completion | $P_\theta(y_w \succ y_l \mid x) = \sigma(r_w - r_l)$ | Winner/loser ordering |
| {doc}`Grouped BT <grouped-bradley-terry>` | Scalar reward per completion | $P_\theta(y_i \succ y_j \mid x) = \sigma(r_i - r_j)$ | Ordered pairs from a human ranking |
| {doc}`Plackett–Luce <plackett-luce>` | Scalar reward per completion | $\displaystyle P_\theta(y_1 \succ \cdots \succ y_K \mid x) = \prod_{i=1}^{K} \frac{e^{r_i}}{\sum_{j=i}^{K} e^{r_j}}$ | Human ranking order |
| {doc}`ORM <outcome>` | Scalar logit per token | $\sigma(r_t)^c (1 - \sigma(r_t))^{1-c}$ | Final outcome $c \in \{0, 1\}$ |
| {doc}`PRM <process>` | Three logits per step | $\displaystyle \frac{e^{a_{i,c}}}{\sum_{j=0}^{2} e^{a_{i,j}}}$ | Step annotation $c_i \in \{0, 1, 2\}$ |

Grouped BT combines individual pairwise likelihoods rather than defining a joint ranking probability.

### What does each form of supervision teach the reward model?

Preference models learn relative desirability, not necessarily absolute correctness. ORM learns eventual correctness given the current completion prefix; PRM learns current step quality given the reasoning content up to that step.

A completion may be:

- preferred under BT despite being incorrect;
- given a positive ORM outcome despite flawed intermediate reasoning;
- given both correct and incorrect PRM step annotations.

### Why can the same reward head support different supervision objectives?

Vanilla BT, grouped BT, PL and ORM use the same scalar head architecture, $r = w^\top h + a$. In BT, the reward difference represents the log-odds of preference; in ORM, the scalar output itself represents the predicted log-odds of eventual correctness:

$$
\log \frac{P_\theta(y_i \succ y_j \mid x)}{P_\theta(y_j \succ y_i \mid x)} = r_i - r_j, \qquad \log \frac{P_\theta(c = 1 \mid x, y_{\leq t})}{P_\theta(c = 0 \mid x, y_{\leq t})} = r_t.
$$

Adding a common constant $\alpha$ to all candidate rewards leaves BT and PL probabilities unchanged. In ORM, shifting the scalar logit changes the predicted correctness probability:

$$
\sigma((r_i + \alpha) - (r_j + \alpha)) = \sigma(r_i - r_j), \qquad \sigma(r_t + \alpha) \neq \sigma(r_t) \quad (\alpha \neq 0).
$$

PRM uses three outputs for categorical step annotations. The probability model and supervision objective, not the head architecture alone, determine the statistical meaning of its outputs.

:::{admonition} Key intuition
:class: intuition

The annotation is not the loss; it is the supervision against which predicted scores are evaluated. Reward modelling approaches differ in the event whose probability is being modelled.
:::
