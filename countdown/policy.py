"""Qwen 0.5B, small trainable attention adapters, and batched on-policy sampling."""

from pathlib import Path

import mlx.core as mx
from huggingface_hub import snapshot_download
from mlx.utils import tree_flatten
from mlx_lm import load
from mlx_lm.models.cache import make_prompt_cache
from mlx_lm.tuner.utils import linear_to_lora_layers

MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
REVISION = "7ae557604adf67be50417f59c2c2f167def9a775"
LORA = {
    "num_layers": 16,
    "fine_tune_type": "lora",
    "lora_parameters": {
        "keys": ["self_attn.q_proj", "self_attn.v_proj"],
        "rank": 8,
        "scale": 4.0,
        "dropout": 0.0,
    },
}


def load_policy(seed: int, adapter: Path | None = None):
    # Variable-length batches allocate differently sized buffers. Return unused
    # memory to macOS instead of retaining a large cache across a long run.
    mx.set_cache_limit(1024**3)
    options = {
        "repo_id": MODEL,
        "revision": REVISION,
        "token": False,
        "allow_patterns": ["*.json", "*.safetensors", "merges.txt", "LICENSE"],
    }
    path = (
        snapshot_download(**options, local_files_only=True)
        if cached()
        else snapshot_download(**options)
    )
    mx.random.seed(seed)
    model, tokenizer = load(path)
    model.freeze()
    linear_to_lora_layers(model, LORA["num_layers"], LORA["lora_parameters"])
    if adapter is not None:
        load_adapter(model, mx.load(str(adapter)))
    model.eval()  # No dropout at sampling or gradient time. LoRA remains trainable.
    mx.eval(model.parameters())
    return model, tokenizer


def load_adapter(model, weights):
    names = dict(tree_flatten(model.trainable_parameters()))
    if weights.keys() != names.keys() or any(weights[k].shape != names[k].shape for k in names):
        raise ValueError("Incompatible adapter")
    model.load_weights(list(weights.items()), strict=False)


def cached():
    from huggingface_hub import try_to_load_from_cache

    return all(
        isinstance(try_to_load_from_cache(MODEL, f, revision=REVISION), str)
        for f in ("model.safetensors", "config.json", "tokenizer_config.json", "tokenizer.json")
    )


def prompt(tokenizer, puzzle, examples=()) -> list[int]:
    messages = [
        {
            "role": "system",
            "content": (
                "Use every given number exactly once to make the target. "
                "Allowed operations: + - * and parentheses. Return only the expression."
            ),
        }
    ]
    for index, p in enumerate([*examples, puzzle]):
        numbers = ", ".join(map(str, p.numbers))
        messages.append({"role": "user", "content": f"Numbers: {numbers}\nTarget: {p.target}"})
        if index < len(examples):
            messages.append({"role": "assistant", "content": p.solution})
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    return tokenizer.encode(text, add_special_tokens=False)


def sample(model, tokenizer, prefix: list[int], count: int, limit: int, *, temperature=1.0):
    """Draw full-softmax continuations. Training always uses the default temperature."""
    if temperature <= 0:
        raise ValueError("Sampling temperature must be positive")
    cache = make_prompt_cache(model)
    inputs = mx.array([prefix] * count)
    answers = [[] for _ in range(count)]
    stop = tokenizer.eos_token_ids
    for _ in range(limit):
        logits = model(inputs, cache=cache)[:, -1, :].astype(mx.float32)
        if temperature != 1.0:
            logits = logits / temperature
        ids = mx.random.categorical(logits)
        for answer, token in zip(answers, ids.tolist(), strict=True):
            if not answer or answer[-1] not in stop:
                answer.append(token)
        if all(answer[-1] in stop for answer in answers):
            break
        inputs = ids[:, None]
    texts = [tokenizer.decode(a[:-1] if a[-1] in stop else a) for a in answers]
    return answers, texts


def batch(pairs, pad: int):
    """Right pad sequences and mark the response only, including any sampled EOS."""
    length = max(len(p) + len(a) for p, a in pairs)
    tokens, mask = [], []
    for p, a in pairs:
        extra = length - len(p) - len(a)
        tokens.append(p + a + [pad] * extra)
        mask.append([0] * len(p) + [1] * len(a) + [0] * extra)
    return mx.array(tokens), mx.array(mask, dtype=mx.float32)
