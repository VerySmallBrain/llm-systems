# Post-training

From KL divergence to DPO: how a pretrained model is taught to follow preferences.

| Part | Question it answers |
|---|---|
| {doc}`KL divergence <kl/divergence>` | How far apart are two models, and how do we estimate it from samples? |
| {doc}`Supervised fine-tuning <sft>` | How does cross-entropy become a batched, masked loss? |
| {doc}`Reward models <reward/bradley-terry>` | How do preferences and labels become a scalar reward? |
| {doc}`RLHF and DPO <rlhf/objective>` | What policy does the objective want, and how does DPO reach it? |

New here? Read the {doc}`notation` page first.

```{toctree}
:hidden:
:caption: Getting started

notation
```

```{toctree}
:hidden:
:caption: Part I, KL divergence

kl/divergence
kl/monte-carlo
```

```{toctree}
:hidden:
:caption: Part II, Supervised fine-tuning

sft
```

```{toctree}
:hidden:
:caption: Part III, Reward models

reward/bradley-terry
reward/grouped-bradley-terry
reward/plackett-luce
reward/outcome
reward/process
reward/comparing
```

```{toctree}
:hidden:
:caption: Part IV, RLHF and DPO

rlhf/objective
rlhf/optimal-policy
rlhf/dpo
```
