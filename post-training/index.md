# Post-training

From KL divergence to DPO: how a pretrained model is taught to follow preferences.

| Section | Question it answers |
|---|---|
| {doc}`KL divergence <kl/index>` | How far apart are two models, and how do we estimate it from samples? |
| {doc}`Supervised fine-tuning <sft>` | How does cross-entropy become a batched, masked loss? |
| {doc}`Reward models <reward/index>` | How do preferences and labels become a scalar reward? |
| {doc}`RLHF and DPO <rlhf/index>` | What policy does the objective want, and how does DPO reach it? |

New here? Read the {doc}`notation` page first.

```{toctree}
:hidden:

notation
kl/index
sft
reward/index
rlhf/index
```
