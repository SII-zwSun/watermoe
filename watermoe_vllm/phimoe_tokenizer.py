"""Preserve Phi-3.5's serialized tokenizer on Transformers 5.

AutoTokenizer's Llama class rebuilds the backend and changes leading-space
handling. The driver and every vLLM worker must use the checkpoint JSON itself.
"""
import json
from pathlib import Path

MODE = 'watermoe_phi_checkpoint'
PROTOCOL = 'phi35-checkpoint-tokenizer-v1'


def load_phi_tokenizer(path, **overrides):
    from tokenizers import Tokenizer
    from transformers import AddedToken, PreTrainedTokenizerFast
    root = Path(path)
    # Normalize old JSON serialization (string merges) with the same Rust
    # library before comparison; newer versions serialize merges as pairs.
    backend = json.loads(Tokenizer.from_file(str(root / 'tokenizer.json')).to_str())
    options = json.loads((root / 'tokenizer_config.json').read_text())
    for key in ('tokenizer_class', 'auto_map', 'tokenizer_file', 'add_bos_token', 'add_eos_token'):
        options.pop(key, None)
    for key, value in list(options.items()):
        if key.endswith('_token') and isinstance(value, dict) and 'content' in value:
            options[key] = AddedToken(**{k: v for k, v in value.items() if k != '__type'})
    options['additional_special_tokens'] = [
        AddedToken(**{k: v for k, v in value.items() if k != '__type'})
        if isinstance(value, dict) else value
        for value in options.get('additional_special_tokens', [])]
    options['added_tokens_decoder'] = {
        int(index): AddedToken(**{k: v for k, v in value.items() if k != '__type'})
        if isinstance(value, dict) else value
        for index, value in options.get('added_tokens_decoder', {}).items()}
    options.update(overrides)
    options['name_or_path'] = str(root)
    tokenizer = PreTrainedTokenizerFast(tokenizer_file=str(root / 'tokenizer.json'), **options)
    actual = json.loads(tokenizer.backend_tokenizer.to_str())
    for field in ('normalizer', 'pre_tokenizer', 'decoder', 'post_processor', 'model'):
        if actual.get(field) != backend.get(field):
            raise RuntimeError(f'Phi tokenizer changed its checkpoint {field}')
    return tokenizer


class PhiCheckpointTokenizer:
    @classmethod
    def from_pretrained(cls, path, *args, **kwargs):
        from vllm.tokenizers.hf import get_cached_tokenizer
        for key in ('trust_remote_code', 'revision', 'download_dir', 'cache_dir', 'local_files_only'):
            kwargs.pop(key, None)
        return get_cached_tokenizer(load_phi_tokenizer(path, **kwargs))
