"""Exact token boundaries and tokenizer identity shared by all backends."""
from __future__ import annotations

from .config import fingerprint


def load_tokenizer(deployment):
    path = deployment.get("tokenizer") or deployment["model"]
    family = deployment.get("model_family", "auto")
    if family == "deepseek_moe":
        from ..deepseek_tokenizer import load_deepseek_tokenizer
        return load_deepseek_tokenizer(path)
    if family == "phimoe":
        from ..phimoe_tokenizer import load_phi_tokenizer
        return load_phi_tokenizer(path)
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(path, local_files_only=True,
                                         trust_remote_code=deployment.get("trust_remote_code", False))


def tokenizer_identity(tokenizer):
    return fingerprint({"vocabulary": tokenizer.get_vocab(),
                        "special_tokens": {key: str(value) for key, value in tokenizer.special_tokens_map.items()}})


def tokenize_example(example, tokenizer):
    use_chat = example.metadata.get("use_chat_template", False)
    if use_chat:
        if not getattr(tokenizer, "chat_template", None):
            raise ValueError(f"{example.dataset}: tokenizer lacks a chat template; use a dataset prompt_format='completion' or a matching tokenizer")
        ids = tokenizer.apply_chat_template([{"role": "user", "content": example.prompt}],
                                            tokenize=True, add_generation_prompt=True, return_dict=False)
    else:
        ids = tokenizer.encode(example.prompt, add_special_tokens=False)
    if not ids:
        raise ValueError(f"Empty prompt: {example.id}")
    return list(ids)

