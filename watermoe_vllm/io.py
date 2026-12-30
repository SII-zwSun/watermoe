"""Strict JSON I/O and observed-token scoring alignment."""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path


def read_jsonl(path):
    with Path(path).open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def write_jsonl(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
    temporary.replace(path)


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def observed_logprobs(prompt_logprobs, token_ids, prompt_length):
    """vLLM entry i is log p(token_ids[i] | token_ids[:i]), no shift here."""
    if not 1 <= prompt_length <= len(token_ids):
        raise ValueError("Need a nonempty exact prompt and aligned continuation tokens")
    if prompt_logprobs is None or len(prompt_logprobs) != len(token_ids):
        raise ValueError("vLLM did not return all prompt log probabilities")
    result = []
    for i in range(prompt_length, len(token_ids)):
        entry = prompt_logprobs[i]
        if entry is None or token_ids[i] not in entry:
            raise ValueError(f"Observed token {i} missing from prompt_logprobs")
        item = entry[token_ids[i]]
        value = float(item.logprob if hasattr(item, "logprob") else item["logprob"])
        if not math.isfinite(value) or value > 1e-5:
            raise ValueError(f"Invalid observed-token log probability at {i}: {value}")
        result.append(min(value, 0.0))
    return result


def final_token_offset(generation_ids, closing_ids, *, thinking_expected):
    found = None
    n = len(closing_ids)
    for i in range(len(generation_ids) - n + 1):
        if generation_ids[i:i + n] == closing_ids:
            found = i + n
    return found if found is not None else (len(generation_ids) if thinking_expected else 0)
