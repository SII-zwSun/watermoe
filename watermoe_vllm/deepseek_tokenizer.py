"""Preserve DeepSeekMoE's ByteLevel backend on Transformers 5.

The legacy checkpoint advertises LlamaTokenizerFast. Transformers 5 aliases
that class to a Llama tokenizer that rebuilds the backend with Metaspace,
changing BOTH input token IDs and output decoding. Load the original JSON
backend directly, while retaining the checkpoint's chat/special-token config.
"""
import json
from pathlib import Path

MODE = "watermoe_deepseek_bytelevel"
PROTOCOL = "deepseek-checkpoint-bytelevel-v1"


def load_deepseek_tokenizer(path, **overrides):
    from transformers import AddedToken, PreTrainedTokenizerFast
    root = Path(path)
    backend = json.loads((root / "tokenizer.json").read_text())
    if backend.get("decoder", {}).get("type") != "ByteLevel":
        raise ValueError("DeepSeekMoE-16B requires its original ByteLevel tokenizer.json")
    options = json.loads((root / "tokenizer_config.json").read_text())
    # The chat template already inserts BOS explicitly; keep the checkpoint's
    # post-processor rather than letting Transformers synthesize a new one.
    for key in ("tokenizer_class", "auto_map", "tokenizer_file", "add_bos_token", "add_eos_token"):
        options.pop(key, None)
    for key, value in list(options.items()):
        if key.endswith("_token") and isinstance(value, dict) and "content" in value:
            options[key] = AddedToken(**{k: v for k, v in value.items() if k != "__type"})
    options.update(overrides)
    options["name_or_path"] = str(root)
    tokenizer = PreTrainedTokenizerFast(tokenizer_file=str(root / "tokenizer.json"), **options)
    actual = json.loads(tokenizer.backend_tokenizer.to_str())
    for field in ("normalizer", "pre_tokenizer", "decoder", "post_processor"):
        if actual.get(field) != backend.get(field):
            raise RuntimeError(f"DeepSeek tokenizer changed its checkpoint {field}")
    probe = "Hello world!\n    print('中文')\n"
    if tokenizer.decode(tokenizer.encode(probe, add_special_tokens=False),
                        skip_special_tokens=False, clean_up_tokenization_spaces=False) != probe:
        raise RuntimeError("DeepSeek tokenizer failed whitespace/Unicode round-trip")
    return tokenizer


class DeepseekByteLevelTokenizer:
    @classmethod
    def from_pretrained(cls, path, *args, **kwargs):
        from vllm.tokenizers.hf import get_cached_tokenizer
        for key in ("trust_remote_code", "revision", "download_dir", "cache_dir", "local_files_only"):
            kwargs.pop(key, None)
        return get_cached_tokenizer(load_deepseek_tokenizer(path, **kwargs))
