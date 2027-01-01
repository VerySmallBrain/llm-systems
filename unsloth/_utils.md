# _utils.py: freezing the model

:::{admonition} Overview
:class: overview

- `prepare_model_for_kbit_training()` freezes every parameter before PEFT adds the adapters, and leaves the 16-bit ones in 16 bits.
- `patch_tokenizer()` and `check_tokenizer()` give the tokenizer a padding token and catch a special token whose ID lies past the end of the embedding table.
- The file also decides, once, whether attention runs in FlashAttention or xFormers.
:::

Source file: [models/_utils.py](https://github.com/unslothai/unsloth/blob/808211931/unsloth/models/_utils.py), printed in full on {ref}`the source page <unsloth-models--utils-py>`.

{doc}`llama.py <llama>` imports everything this file exports. The chapter follows the file from the top.

## Source code

```{literalinclude} 808211931/unsloth/models/_utils.py
:language: python
```

## Choose the attention library

The top of the file sets `HAS_FLASH_ATTENTION` when Unsloth is imported. {doc}`llama.py <llama>` explains what it decides, under "Compute attention", and {doc}`the attention chapter <attention>` follows the call it selects, with the install options that decide whether `flash-attn` is there at all.

## Freeze every parameter

:::{admonition} Question
:class: question

Given that only the adapters are trained, how are the 6.7 billion frozen values kept out of the backward pass, and what has to be done so that the gradient still reaches the adapters?
:::

`FastLlamaModel.get_peft_model()` calls this function just before PEFT adds the adapters, with `use_reentrant = True`.

```python
# _utils.py — prepare_model_for_kbit_training()
# Every parameter,
# including the norms and the LM head.
for param in model.parameters():
    param.requires_grad_(False)

if use_gradient_checkpointing:
    model.gradient_checkpointing_enable()

# If use_reentrant = True which is the Pytorch default, we just make the input requires_grad.
if use_reentrant:
    if hasattr(model, "enable_input_require_grads"):
        # Explained in llama.py, under
        # "Make sure the gradient has a path".
        model.enable_input_require_grads()
    # ...

return model
```

PEFT has a function with the same name. Its version also converts every remaining 16-bit parameter, such as the norms and the LM head, to 32 bits. Unsloth's version leaves them in 16 bits. This looks like the first step in Unsloth's benchmark, "reduce data upcasting". It cut the training time by 21.7%, the largest saving of any step.

PEFT 0.7.1, the version this course ran against, does the conversion in `prepare_model_for_kbit_training()` with these two lines. The 4-bit weights are stored as 8-bit integers, two values to a byte, so the test skips them.

```python
# peft/utils/other.py, version 0.7.1, lines 102 and 103
if (param.dtype == torch.float16) or (param.dtype == torch.bfloat16):
    param.data = param.data.to(torch.float32)
```

For Llama-2-7B that covers the 65 norms and the embedding and LM head, about 262 million values. In 32 bits they take about 1 GiB instead of 0.5 GiB.

**What if the model has no `enable_input_require_grads()`?** The part of the code shown above with `# ...` handles it. It registers the same hook by hand on the input embeddings.

```python
# _utils.py — prepare_model_for_kbit_training(), the else branch
else:
    # Called after every forward pass of the embedding layer.
    def make_inputs_require_grad(module, input, output):
        output.requires_grad_(True)
    model.get_input_embeddings().register_forward_hook(make_inputs_require_grad)
```

Llama in Transformers 4.36 has the method, so this branch doesn't run for P.

## Give the tokenizer a padding token

:::{admonition} Question
:class: question

Given that a batch pads its examples to one length and a token ID indexes the embedding table, what does the tokenizer need before training starts?
:::

`FastLlamaModel.from_pretrained()` calls the other two functions after it loads the tokenizer, one before `post_patch()` and one at the end.

`patch_tokenizer()` gives the tokenizer a padding token if it has none, using the unknown token when there is one. `check_tokenizer()` looks up each special token stored as a single string, such as the padding token, and raises an error if its ID lies beyond the end of the embedding table. Without that check, the first example that contains such a token would stop the run inside the embedding. On a CPU PyTorch then says `index out of range in self`, without naming the token. On a GPU the lookup fails an assertion on the device, and the message may point at a later line.

```python
# _utils.py — patch_tokenizer()
def patch_tokenizer(model, tokenizer):
    model.config.update({"unsloth_version" : __version__})
    # Llama-2's tokenizer has no padding token.
    if not hasattr(tokenizer, "pad_token") or tokenizer.pad_token is None:
        # Fixes https://github.com/unslothai/unsloth/issues/5
        # True for every Hugging Face tokenizer,
        # even when unk_token is None.
        if hasattr(tokenizer, "unk_token"):
            # "<unk>", ID 0 for Llama-2.
            tokenizer.add_special_tokens({"pad_token" : tokenizer.unk_token})
            tokenizer.pad_token = tokenizer.unk_token
        else:
            # ... a warning, then the end-of-sequence token
            tokenizer.add_special_tokens({"pad_token" : tokenizer.eos_token})
            tokenizer.pad_token = tokenizer.eos_token
        # Runs in both branches: 2, the ID of "</s>".
        config = model.config.update({"pad_token_id" : tokenizer.eos_token_id})
    pass
    return model, tokenizer
```

**When does the fallback to the end-of-sequence token run?** Never, for a tokenizer from Hugging Face. `unk_token` is a property that every tokenizer has, and it returns `None` when there is no unknown token, so `hasattr()` is always true. This was tested with Transformers 4.36.2 and a small tokenizer without an unknown token: `add_special_tokens()` received `None` and stopped with `ValueError: Token None for key pad_token should be a str or an AddedToken instance`.

**Why not simply pad with the end-of-sequence token?** Because the labels are made from the padding token. For a text dataset, `SFTTrainer` uses Transformers' `DataCollatorForLanguageModeling`, which copies the token IDs into the labels and then sets a label to $-100$ wherever the ID equals the tokenizer's padding ID. It can't tell padding from a real token with the same ID. Take a batch of two examples, each ending with its own `</s>`, ID 2.

| Padding token | Second example's IDs | Its labels |
| --- | --- | --- |
| `<unk>`, ID 0 | `1, 9, 2, 0, 0` | `1, 9, 2, -100, -100` |
| `</s>`, ID 2 | `1, 9, 2, 2, 2` | `1, 9, -100, -100, -100` |

In the second row the real `</s>` has lost its label as well, and so has the one in the first example. No example in the dataset would teach the model to stop, and its completions would run on until the length limit. Both rows come from running the collator.

**Do the tokenizer and the model agree on the padding token?** Not for Llama-2. The tokenizer pads with `<unk>`, ID 0, while the last line sets the model's `pad_token_id` to the ID of `</s>`, 2. In the test, the tokenizer's padding token was `<unk>` and `config.update()` received `{'pad_token_id': 2}`. Training isn't affected, because padded positions have labels of $-100$ and {doc}`llama.py <llama>` explains why the right-hand padding never reaches a real token. Code that looks up `pad_token_id` in the configuration, such as generation, would find a different token from the one used for padding.

```python
# _utils.py — check_tokenizer()
def check_tokenizer(model, tokenizer):
    # Checks tokenizer for out of bounds ids.
    # Mainly a fix for https://huggingface.co/berkeley-nest/Starling-LM-7B-alpha
    # where <sep> had token id=32002.
    # See https://huggingface.co/berkeley-nest/Starling-LM-7B-alpha/discussions/25
    # {"bos_token": "<s>", "eos_token": "</s>", ...}
    special_tokens_map = tokenizer.special_tokens_map
    # 32000 rows for Llama-2.
    max_embedding_size = model.model.embed_tokens.weight.shape[0]

    for token_name, token_content in special_tokens_map.items():
        # A list, such as additional_special_tokens, is skipped.
        if type(token_content) is not str: continue
        token_ids = tokenizer([token_content], add_special_tokens = False, return_attention_mask = False)
        # The first ID of the token's encoding.
        token_ids = token_ids.input_ids[0][0]
        if token_ids < 0 or token_ids >= max_embedding_size:
            raise RuntimeError(
                # ... the token, its ID and the table's size
            )
        pass
    pass
pass
```

**What does the test catch, and what does it miss?** With a table of 4 rows, a `sep_token` of ID 4 raised the error, as intended. The same ID added through `additional_special_tokens` passed, because that entry is a list. When the test ran on the small model used to check this course, it stopped the run: the tokenizer had added `</s>` as ID 128 to a vocabulary of 128.

{doc}`utils.py <utils>`, the first file in `kernels/`, explains what happens each time one of the model's 4-bit weights is used.
