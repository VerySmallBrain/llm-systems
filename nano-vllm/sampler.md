# sampler.py: categorical sampling from vocabulary logits

:::{admonition} Overview
:class: overview

- Temperature and softmax turn each row of logits into a probability distribution.
- Dividing each probability by its own exponential draw and taking the largest picks tokens with exactly the right probabilities.
- Only the runner on GPU 0 samples.
:::

Source file: [layers/sampler.py](https://github.com/GeeeekExplorer/nano-vllm/blob/main/nanovllm/layers/sampler.py).

In {doc}`embed_head.py <embed_head>`, prompt A contained two tokens and prompt B contained three. Once both prompts had completed prefill, the LM head used the final contextualised vector of each prompt to compute the next-token logits. GPU 0 assembled the complete matrix of shape $(2,151936)$.

Each row contains a score for every vocabulary entry. From these two rows the sampler selects two token IDs, one to begin each completion.

**Why is the sampler separate from the LM head?** The LM head computes scores using the model’s learned weights. The sampler uses the temperature specified by each request to turn those scores into probabilities and draw a token. This separation lets us change the sampling behaviour while keeping the model’s scores fixed.

## Convert vocabulary logits into next-token probabilities

:::{admonition} Question
:class: question

Each prompt has 151936 logits and one temperature. How does the sampler use that temperature to assign a probability to every possible next token?
:::

### 1.1 Scale the logits of each sequence by its temperature

Let $N_{\mathrm{seq}}$ denote the number of scheduled sequences and $V$ the vocabulary size. The entry $L_{iv}$ is the logit for vocabulary ID $v$ in sequence $i$. Each sequence has its own positive temperature $T_i$.

$$
\begin{gathered}
L\in\mathbb R^{N_{\mathrm{seq}}\times V},\qquad T\in\mathbb R_{>0}^{N_{\mathrm{seq}}},\\
Z_{iv}=\frac{L_{iv}}{T_i}.
\end{gathered}
$$

In the two-prompt example, every logit in row 0 is divided by $T_A$ and every logit in row 1 by $T_B$. The default temperature is 1 for both requests, so the logits pass through unchanged.

### 1.2 Normalise the logits across the vocabulary

Apply softmax separately to each row. The denominator sums over all vocabulary entries for the same sequence.

$$
p_{iv}=\frac{\exp(Z_{iv})}{\displaystyle\sum_{u=0}^{V-1}\exp(Z_{iu})},\qquad \sum_{v=0}^{V-1}p_{iv}=1.
$$

**What changes when we lower the temperature?** Compare two possible next tokens $v$ and $u$. The softmax denominator cancels when we take the ratio of their probabilities.

$$
\frac{p_{iv}}{p_{iu}}=\exp\!\left(\frac{L_{iv}-L_{iu}}{T_i}\right).
$$

Suppose token $v$ is twice as likely as token $u$ at temperature 1. Halving the temperature doubles the exponent, so the ratio increases from 2 to 4. Raising the temperature brings the ratio closer to 1.

The probability matrix still has shape $(2,151936)$. We now have two categorical distributions, one over the possible next tokens of each prompt.

## Sample one token from each distribution

:::{admonition} Question
:class: question

For a fixed vector of probabilities, `argmax()` always selects the same index. How can the sampler use it to select each token with its assigned probability?
:::

### 2.1 Assign a random score to each vocabulary entry

Consider just the first row and write $p_v$ for the probability of token $v$. The sampler introduces randomness before it calls `argmax()`.

Draw an independent positive random number $E_v$ for each vocabulary entry from an exponential distribution with rate 1. Divide each probability by its own draw to form a score $S_v$.

$$
E_v\overset{\mathrm{iid}}{\sim}\operatorname{Exp}(1),\qquad S_v=\frac{p_v}{E_v}.
$$

**Why draw a separate number for each token?** Dividing every probability by the same positive number would preserve their order. With separate draws, a token with a smaller probability can receive a larger score.

### 2.2 Select the token with the largest score

To see one draw in full, temporarily reduce the vocabulary to three tokens with IDs 0, 1 and 2. Suppose the probabilities and exponential draws are

$$
p=(0.6,\ 0.3,\ 0.1),\qquad E=(1.0,\ 0.2,\ 0.5).
$$

Dividing corresponding entries gives

$$
S=\left(\frac{0.6}{1.0},\frac{0.3}{0.2},\frac{0.1}{0.5}\right)=(0.6,\ 1.5,\ 0.2).
$$

Token 0 had the largest probability. Token 1 has the largest random score, so `argmax()` returns ID 1. The scores can exceed 1 because we use them only to rank the tokens.

### 2.3 Derive the probability that a token wins

**Why is the probability of selecting token 1 exactly 0.3?** Let $J$ denote the selected token ID. To calculate the probability that $J=v$, take the reciprocal of each positive score. The largest score corresponds to the smallest reciprocal.

$$
W_v=\frac{E_v}{p_v},\qquad J=\underset{v}{\arg\max}\ \frac{p_v}{E_v}
=\underset{v}{\arg\min}\ W_v.
$$

Think of $W_v$ as the waiting time for token $v$. The first token to arrive wins. In the example, token 1 has the shortest waiting time, $0.2/0.3=2/3$. We use these waiting times only for the proof. The sampler computes the scores directly. A token with $p_v=0$ has score zero and can be assigned an infinite waiting time.

For a unit-rate exponential draw, the probability of waiting longer than $t$ is $e^{-t}$ for $t\geq 0$. For any token with $p_v>0$,

$$
\Pr(W_v>t)=\Pr(E_v>p_vt)=e^{-p_vt}.
$$

Dividing by $p_v$ has given token $v$ an exponential waiting time with rate $p_v$. A larger probability gives a shorter average wait. Differentiating $1-e^{-p_vt}$ gives the density $f_v(t)=p_ve^{-p_vt}$.

**What must be true of the other tokens when token $v$ arrives?** If it wins at time $t$, all the other waiting times must exceed $t$. Ties have probability zero in this continuous model.

The draws are independent, so we multiply the density for token $v$ by the probability that every other token is still waiting. Integrating over all possible arrival times gives

$$
\begin{aligned}
\Pr(J=v)
&=\int_0^\infty f_v(t)\prod_{u\ne v}\Pr(W_u>t)\,dt\\
&=\int_0^\infty p_v e^{-p_vt}\prod_{u\ne v}e^{-p_ut}\,dt\\
&=p_v\int_0^\infty e^{-t\sum_u p_u}\,dt.
\end{aligned}
$$

**This is where the exponential distribution matters.** Multiplying the exponential terms adds their rates. Those rates are the token probabilities, which sum to 1. The remaining integral is therefore $\int_0^\infty e^{-t}\,dt=1$, giving

$$
\boxed{\Pr(J=v)=p_v.}
$$

In the three-token example, token 1 wins with probability $0.3$ on each independent draw. The same [exponential race](https://www.cs.toronto.edu/~cmaddis/pubs/maddison_ppmontecarlo.pdf#page=14) takes place independently for each prompt across all 151936 vocabulary entries.

## Source code and implementation

```python
import torch
from torch import nn

class Sampler(nn.Module):

    @torch.compile
    def forward(self, logits: torch.Tensor, temperatures: torch.Tensor):
        logits = logits.float().div_(temperatures.unsqueeze(dim=1))
        probs = torch.softmax(logits, dim=-1)
        sample_tokens = probs.div_(torch.empty_like(probs).exponential_(1).clamp_min_(1e-10)).argmax(dim=-1)
        return sample_tokens
```

### Convert vocabulary logits into next-token probabilities

:::{admonition} Question
:class: question

Each prompt has 151936 logits and one temperature. How does the sampler use that temperature to assign a probability to every possible next token?
:::

#### Follow the two prompts into the sampler

Each of the four GPU processes constructs a `ModelRunner`. After loading the model weights, each runner creates its own `Sampler` instance. On GPU 0, the runner is `llm.model_runner` and the sampler is `llm.model_runner.sampler`.

```python
# model_runner.py — abbreviated class excerpt
class ModelRunner:
    def __init__(self, config, rank, event):
        # ...
        self.model = Qwen3ForCausalLM(hf_config)
        load_model(self.model, config.model)
        self.sampler = Sampler()
        # ...

    def run(self, seqs, is_prefill):
        # ... prepare input_ids and positions
        temperatures = self.prepare_sample(seqs) if self.rank == 0 else None
        logits = self.run_model(input_ids, positions, is_prefill)
        token_ids = self.sampler(logits, temperatures).tolist() if self.rank == 0 else None
        reset_context()
        return token_ids
```

All four runners call `run_model()`. The LM head gathers the local logit matrices onto GPU 0, where `logits` contains the complete $(2,151936)$ matrix. The other three runners receive `None`. The two `self.rank == 0` checks ensure that only the runner on GPU 0 prepares the temperatures and calls its sampler.

**Where do the two temperatures come from?** The inference script in [llm_engine.py](llm_engine.md#construct-a-sequence-for-each-prompt) supplies a single `SamplingParams()` for prompts A and B. When the engine created a separate `Sequence` for each prompt, each sequence stored the temperature from that configuration.

```python
# sequence.py — Sequence.__init__
self.temperature = sampling_params.temperature

# model_runner.py — ModelRunner.prepare_sample
temperatures = [seq.temperature for seq in seqs]
temperatures = torch.tensor(
    temperatures, dtype=torch.float32, pin_memory=True
).cuda(non_blocking=True)
return temperatures
```

The list comprehension follows the same sequence order as the rows of `logits`. The runner builds a tensor in pinned CPU memory and requests an asynchronous copy to GPU 0. With the default settings, `temperatures` is a float32 tensor on GPU 0 containing `[1.0, 1.0]`. If the caller supplied different settings for A and B, the two entries could differ.

Execution returns to `ModelRunner.run()`, where the runner on GPU 0 evaluates the following expression:

```python
self.sampler(logits, temperatures)
```

Since execution is inside `ModelRunner.run()`, `self` refers to the `ModelRunner` instance, `llm.model_runner`. Recall that its constructor executes `self.sampler = Sampler()`. Python therefore resolves `self.sampler` to the `Sampler` instance stored as an attribute of this runner.

**Which method does `self.sampler(logits, temperatures)` invoke?**

```python
# sampler.py
class Sampler(nn.Module):
    @torch.compile
    def forward(self, logits: torch.Tensor, temperatures: torch.Tensor):
        logits = logits.float().div_(temperatures.unsqueeze(dim=1))
        probs = torch.softmax(logits, dim=-1)
        sample_tokens = probs.div_(
            torch.empty_like(probs).exponential_(1).clamp_min_(1e-10)
        ).argmax(dim=-1)
        return sample_tokens
```

Because `Sampler` inherits from `nn.Module`, calling the `Sampler` instance with `(logits, temperatures)` invokes its inherited `__call__()` mechanism, which in turn invokes `Sampler.forward()` on that same instance.

Inside `Sampler.forward()`, `self` therefore refers to `llm.model_runner.sampler`, rather than `llm.model_runner`. The `logits` argument receives the complete $(2,151936)$ logit matrix, while `temperatures` receives the $(2,)$ temperature vector.

The decorator `@torch.compile` asks PyTorch to optimise this method. The earlier `enforce_eager=True` setting controls whether the runner replays a captured CUDA graph in `run_model()`. The sampler runs after that call, so its decorator still applies.

#### 1.1 Scale the logits of each sequence by its temperature

```python
logits = logits.float().div_(temperatures.unsqueeze(dim=1))
```

**Why insert a dimension?** We want each temperature to divide a whole row of logits. Broadcasting aligns dimensions from the right, so a vector of shape $(2,)$ would align its two entries with the 151936 vocabulary columns. These sizes are incompatible.

`temperatures.unsqueeze(dim=1)` turns the vector into a single column of shape $(2,1)$. That column broadcasts across all 151936 vocabulary entries, applying the first temperature to prompt A and the second to prompt B.

$$
\begin{bmatrix}L_{A,0}&\cdots&L_{A,V-1}\\L_{B,0}&\cdots&L_{B,V-1}\end{bmatrix}
\longrightarrow
\begin{bmatrix}L_{A,0}/T_A&\cdots&L_{A,V-1}/T_A\\L_{B,0}/T_B&\cdots&L_{B,V-1}/T_B\end{bmatrix}.
$$

`logits.float()` supplies a float32 tensor. The trailing underscore in `div_()` means that division modifies this tensor in place. If the incoming logits already have dtype `torch.float32`, the conversion can return the original tensor. Otherwise the operation modifies the converted copy.

**What prevents division by zero?** `SamplingParams` uses Python's `@dataclass` decorator. Its generated `__init__()` method automatically invokes `__post_init__()` after initialising the object's attributes.

```python
# sampling_params.py — validation excerpt
def __post_init__(self):
    assert self.temperature > 1e-10
```

When we construct `SamplingParams(temperature=0)`, the assertion evaluates to `False`, raising an `AssertionError` during construction (assuming assertions are enabled). This prevents an invalid temperature from being supplied through normal construction to the sampler, where it is used as a denominator. This version of Nano-vLLM offers no greedy sampling branch here.

#### 1.2 Normalise the logits across the vocabulary

```python
probs = torch.softmax(logits, dim=-1)
```

The last dimension, `dim=-1`, contains vocabulary IDs. Each row of `probs` sums to 1 up to rounding. Its shape is still $(2,151936)$, where each row represents a separate probability distribution over the vocabulary. The entry $p_{iv}$ gives the probability of selecting vocabulary token $v$ as the next token of sequence $i$.

### Sample one token from each distribution

:::{admonition} Question
:class: question

For a fixed vector of probabilities, `argmax()` always selects the same index. How can the sampler use it to select each token with its assigned probability?
:::

#### 2.1 Assign a random score to each vocabulary entry

The final expression in `Sampler.forward()` combines the random draws, division and selection. Expanding it makes the order of the operations explicit.

```python
# Equivalent expansion of the sampling expression
noise = torch.empty_like(probs)
noise.exponential_(1)
noise.clamp_min_(1e-10)
scores = probs.div_(noise)
sample_tokens = scores.argmax(dim=-1)
```

`torch.empty_like(probs)` allocates an uninitialised tensor with the same shape, dtype and device as `probs`. The call `noise.exponential_(1)` fills all $2\times151936=303872$ entries with exponential draws. The argument 1 specifies the rate. For example, the draws for token 37984 in prompts A and B are independent.

**Why does `1e-10` appear again?** Here it sets a lower bound on the random denominator. The earlier check applied to a request’s temperature. PyTorch’s [exponential sampler](https://docs.pytorch.org/docs/stable/generated/torch.Tensor.exponential_.html) already excludes zero. The call `clamp_min_(1e-10)` raises every positive draw below $10^{-10}$ to that threshold.

The proof in Section 2.3 is exact for independent, continuous exponential draws. The implementation approximates this ideal because of the lower bound and floating-point rounding.

`probs.div_(noise)` overwrites each probability with its random score. In the expansion, `scores` and `probs` now refer to the same tensor. The original probabilities are no longer available in that tensor.

#### 2.2 Select the token with the largest score

Return to the three-token example from the mathematical exposition and add a second row for prompt B. The following fixed values let us check the result by hand.

```python
# Illustrative values for two prompts and three vocabulary IDs
probs = torch.tensor([[0.6, 0.3, 0.1],
                      [0.1, 0.2, 0.7]])
noise = torch.tensor([[1.0, 0.2, 0.5],
                      [0.5, 0.8, 0.5]])

scores = probs.div_(noise)
# tensor([[0.60, 1.50, 0.20],
#         [0.20, 0.25, 1.40]])

sample_tokens = scores.argmax(dim=-1)
# tensor([1, 2])
```

**Why are the answers 1 and 2?** In row A, the largest score is 1.50 in column 1. In row B, it is 1.40 in column 2. `argmax(dim=-1)` returns the column indices.

With the full vocabulary, the same operation reduces the $(2,151936)$ score matrix to a tensor of shape $(2,)$. Because GPU 0 concatenated the vocabulary partitions in rank order, each returned column index is already a global vocabulary ID.

#### Return the sampled IDs to their sequences

`return sample_tokens` takes us back to `ModelRunner.run()`. On GPU 0, `.tolist()` transfers the two IDs to the CPU and converts them to a Python list. The runner clears its batch context and returns the list through `ModelRunner.call()` to the engine.

```python
# llm_engine.py — LLMEngine.step
token_ids = self.model_runner.call("run", seqs, is_prefill)
self.scheduler.postprocess(seqs, token_ids, is_prefill)

# scheduler.py — Scheduler.postprocess (excerpt)
for seq, token_id in zip(seqs, token_ids):
    self.block_manager.hash_blocks(seq)
    seq.num_cached_tokens += seq.num_scheduled_tokens
    seq.num_scheduled_tokens = 0
    if is_prefill and seq.num_cached_tokens < seq.num_tokens:
        continue
    seq.append_token(token_id)
    # ... check whether generation has finished
```

`zip(seqs, token_ids)` pairs each `Sequence` instance with its corresponding sampled token ID, regardless of whether the current step is prefill or decode.

The scheduler appends the sampled token to the sequence's token history during both completed prefill and decode. Only when prefill remains incomplete does the condition evaluate to true and `continue` skip the append.

In our example, both prompts have completed prefill, so each sequence appends its own first completion token.

If both requests continue, `prepare_decode()` reads the two sampled IDs through `seq.last_token`. These are the two inputs to the embedding layer on the next forward pass.
