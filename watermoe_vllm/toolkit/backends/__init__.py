"""Lazy backend construction keeps planning usable without GPU libraries."""


def create_backend(deployment, algorithm, *, seed=42, generation=False):
    if deployment["backend"] == "vllm":
        from .vllm import VLLMBackend
        return VLLMBackend(deployment, algorithm, seed=seed, generation=generation)
    from .hf import HFBackend
    return HFBackend(deployment, algorithm, seed=seed, generation=generation)

