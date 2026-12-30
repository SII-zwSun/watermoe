"""Reference rejection sampling; distributions include identical EOS constraints."""
from __future__ import annotations


def distribution(logits, sampling, generated_count, eos_ids=()):
    import torch
    values = logits.float().clone() / sampling["temperature"]
    if generated_count < sampling["min_tokens"]:
        for token in eos_ids:
            if 0 <= token < values.numel():
                values[token] = -torch.inf
    k = sampling.get("top_k", 0)
    if k and k < values.numel():
        values[values < values.topk(k).values[-1]] = -torch.inf
    p = sampling.get("top_p", 1.0)
    if p < 1:
        sorted_values, order = values.sort(descending=True)
        remove = sorted_values.softmax(-1).cumsum(-1) > p
        remove[1:] = remove[:-1].clone()
        remove[0] = False
        values[order[remove]] = -torch.inf
    probs = values.softmax(-1)
    if not torch.isfinite(probs).all() or probs.sum() <= 0:
        raise ValueError("Sampling distribution is empty or non-finite")
    return probs


def watermark_distribution(logits, sampling, generated_count, eos_ids, algorithm,
                           prompt_ids, generated_ids, *, watermark):
    """Respect processor-specific sampling laws instead of sampling Gumbel twice."""
    import torch
    if not watermark:
        return distribution(logits, sampling, generated_count, eos_ids)
    greedy = getattr(algorithm, "requires_greedy_sampling", False)
    internal = getattr(algorithm, "sampling_temperature_in_processor", False)
    if greedy or internal:
        expected = algorithm.config.get("temperature", 1.0)
        if sampling["temperature"] != expected or sampling.get("top_p", 1) != 1 or sampling.get("top_k", 0) != 0:
            raise ValueError(f"{algorithm.name} requires matching algorithm/sampling temperature and top_p=1, top_k=0")
    processed = algorithm.apply_logits(prompt_ids, generated_ids, logits)
    options = dict(sampling, temperature=1.0) if internal or greedy else sampling
    if greedy:
        masked = processed.clone()
        if generated_count < sampling["min_tokens"]:
            for token in eos_ids:
                if 0 <= token < masked.numel():
                    masked[token] = -torch.inf
        probs = torch.zeros_like(masked, dtype=torch.float32)
        probs[masked.argmax()] = 1.0
        return probs
    return distribution(processed, options, generated_count, eos_ids)


def strict_rejection_step(p, q, proposed, *, generator):
    """Leviathan et al. 2023: min(1,p(x)/q(x)), residual (p-q)+.

    Returning a residual token immediately commits it and discards the remaining
    draft suffix. This is also valid when only the draft is watermarked: its
    marginal then remains the CLEAN target distribution.
    """
    import torch
    if p.shape != q.shape or q[proposed] <= 0:
        raise ValueError("Target/draft vocabulary mismatch or impossible draft token")
    accept = min(1.0, float(p[proposed] / q[proposed]))
    if float(torch.rand((), generator=generator)) < accept:
        return proposed, True
    residual = (p - q).clamp_min(0)
    mass = residual.sum()
    if not torch.isfinite(mass) or mass <= 0:
        raise RuntimeError("Rejected proposal has no residual probability mass")
    return int(torch.multinomial((residual / mass).cpu(), 1, generator=generator)), False


def sentence_end(tokenizer, ids):
    """Conservative token-boundary sentence stop, preserving original token IDs."""
    text = tokenizer.decode(ids, skip_special_tokens=True)
    return bool(text.rstrip().endswith((".", "!", "?", "。", "！", "？", "\n")))
