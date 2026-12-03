"""Synthetic benchmark inputs for POST /openarc/bench.

The bench client asks for a token count; the server builds the input with the
loaded model's own tokenizer so the CLI needs no tokenizer of its own.
"""
import random
from functools import lru_cache
from typing import List, Tuple

from transformers import AutoTokenizer


@lru_cache(maxsize=8)
def _tokenizer_and_valid_ids(model_path: str) -> Tuple[object, Tuple[int, ...]]:
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    special = set(tokenizer.all_special_ids)
    valid = tuple(i for i in range(len(tokenizer)) if i not in special)
    return tokenizer, valid


def random_input_ids(model_path: str, num_tokens: int, *, depth: int = 0) -> List[int]:
    """Random non-special token IDs of length ``depth + num_tokens``.

    Follows llama.cpp's approach:
    https://github.com/ggml-org/llama.cpp/blob/683fa6ba/tools/llama-bench/llama-bench.cpp#L1922

    ``depth`` tokens are sampled first as synthetic prior context; ``num_tokens``
    more follow (the swept prompt segment).
    """
    _, valid = _tokenizer_and_valid_ids(model_path)
    return [random.choice(valid) for _ in range(depth + num_tokens)]


def calibrated_prompt(model_path: str, num_tokens: int, *, depth: int = 0) -> str:
    """A text prompt that tokenizes to exactly ``depth + num_tokens`` tokens.

    BPE-stabilized: decode random IDs, re-encode, truncate, decode. Used for
    VLMs, whose pipeline accepts only ``prompt: str``, not ``input_ids``.

    Raises:
        ValueError: If the vocabulary cannot supply enough distinct non-special
            IDs, or calibration fails after several attempts.
    """
    tokenizer, valid = _tokenizer_and_valid_ids(model_path)
    target = depth + num_tokens
    if target <= 0:
        return ""
    if target > len(valid):
        raise ValueError(
            f"Need {target} distinct non-special token IDs but vocabulary only has {len(valid)}."
        )

    max_attempts = 32
    for _ in range(max_attempts):
        raw_ids = random.sample(valid, target)
        decoded = tokenizer.decode(raw_ids, skip_special_tokens=False)
        stabilized = tokenizer.encode(decoded, add_special_tokens=False)
        if len(stabilized) < target:
            continue
        calibrated = tokenizer.decode(stabilized[:target], skip_special_tokens=False)
        if len(tokenizer.encode(calibrated, add_special_tokens=False)) == target:
            return calibrated

    raise ValueError(
        f"Could not calibrate prompt to exactly {target} tokens after {max_attempts} attempts."
    )
