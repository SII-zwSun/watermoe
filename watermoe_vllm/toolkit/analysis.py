"""Paired token-budget and aligned teacher-forced hidden-state analyses."""
from __future__ import annotations

from collections import defaultdict
import math
from typing import Any, Iterable, Mapping, Sequence


def paired_length_analysis(
    rows: Iterable[Mapping[str, Any]], min_tokens: int, max_tokens: int,
) -> dict[str, Any]:
    """Compare paired clean/watermarked lengths with identical generation budgets.

    ``finish_reason`` must come from the engine (stop/length); ``eos_reached``
    should distinguish EOS from another stop condition. Hitting the token cap is
    right censoring, so equal lengths at that cap do not establish equal task
    completion cost. Task success is evaluated separately, never inferred from
    EOS or the number of generated tokens.
    """
    if min_tokens < 0 or max_tokens < max(1, min_tokens):
        raise ValueError("Require 0 <= min_tokens <= max_tokens and max_tokens > 0")
    grouped: dict[tuple[str, str], dict[str, Mapping[str, Any]]] = defaultdict(dict)
    for row in rows:
        mode = row.get("mode")
        if mode not in ("clean", "watermarked"):
            raise ValueError("Length-analysis mode must be clean or watermarked")
        if row.get("id") is None or not row.get("dataset"):
            raise ValueError("Length analysis requires id and dataset")
        budget = row.get("sampling_budget", row.get("metadata", {}).get("sampling_budget", {}))
        row_min = row.get("min_tokens", budget.get("min_tokens"))
        row_max = row.get("max_tokens", budget.get("max_tokens"))
        if row_min is None or row_max is None:
            raise ValueError("Every length row must record its actual min_tokens and max_tokens")
        if row_min != min_tokens or row_max != max_tokens:
            raise ValueError("Compared methods must use exactly the same min_tokens and max_tokens")
        tokens = row.get("generated_token_ids")
        if not isinstance(tokens, (list, tuple)):
            raise ValueError("Token count requires generated_token_ids, not text/word approximations")
        if any(not isinstance(token, int) or isinstance(token, bool) or token < 0 for token in tokens):
            raise ValueError("generated_token_ids must contain nonnegative integers")
        if len(tokens) > max_tokens:
            raise ValueError("Generated token count exceeds the recorded max_tokens")
        key = (str(row["dataset"]), str(row["id"]))
        if mode in grouped[key]:
            raise ValueError("Duplicate id/mode in paired token analysis")
        grouped[key][mode] = row
    pairs, missing = [], []
    for (dataset, identifier), modes in grouped.items():
        if len(modes) != 2:
            missing.append({"dataset": dataset, "id": identifier, "missing_mode": "watermarked" if "clean" in modes else "clean"})
            continue
        clean, wm = modes["clean"], modes["watermarked"]
        if clean.get("prompt_token_ids") is None or wm.get("prompt_token_ids") is None:
            raise ValueError("Paired length analysis requires prompt_token_ids")
        if list(clean["prompt_token_ids"]) != list(wm["prompt_token_ids"]):
            raise ValueError("Paired length analysis requires the same prompt token IDs")
        pair: dict[str, Any] = {"dataset": dataset, "id": identifier}
        for mode, row in (("clean", clean), ("watermarked", wm)):
            count = len(row["generated_token_ids"])
            # Some backends only expose finish_reason. Unknown EOS remains
            # unknown; a generic 'stop' is not automatically an EOS event.
            reason = row.get("finish_reason")
            capped = reason == "length" or (count >= max_tokens and reason is None)
            pair[mode] = {
                "token_count": count, "finish_reason": reason,
                "eos_reached": row.get("eos_reached"), "right_censored": capped,
                "below_min_tokens": count < min_tokens,
                "task_success": row.get("task_success"),
            }
        pair["delta_tokens"] = pair["watermarked"]["token_count"] - pair["clean"]["token_count"]
        pair["ratio_tokens"] = pair["watermarked"]["token_count"] / pair["clean"]["token_count"] if pair["clean"]["token_count"] else None
        pair["both_uncensored"] = not pair["clean"]["right_censored"] and not pair["watermarked"]["right_censored"]
        pair["both_successful"] = pair["clean"]["task_success"] is True and pair["watermarked"]["task_success"] is True
        pairs.append(pair)

    def summarize(items: list[dict[str, Any]]) -> dict[str, Any]:
        valid_task = [pair for pair in items if pair["both_successful"] and pair["both_uncensored"]]
        mode_stats = {}
        for mode in ("clean", "watermarked"):
            eos = [p[mode]["eos_reached"] for p in items if isinstance(p[mode]["eos_reached"], bool)]
            success = [p[mode]["task_success"] for p in items if isinstance(p[mode]["task_success"], bool)]
            mode_stats[mode] = {
                "mean_tokens": sum(p[mode]["token_count"] for p in items) / len(items) if items else None,
                "right_censored_count": sum(p[mode]["right_censored"] for p in items),
                "eos_rate": sum(eos) / len(eos) if eos else None, "eos_coverage": len(eos),
                "task_success_rate": sum(success) / len(success) if success else None,
                "task_success_coverage": len(success),
                "below_min_tokens_count": sum(p[mode]["below_min_tokens"] for p in items),
            }
        return {
            "paired_examples": len(items), "modes": mode_stats,
            "mean_delta_tokens": sum(p["delta_tokens"] for p in items) / len(items) if items else None,
            "watermarked_longer_rate": sum(p["delta_tokens"] > 0 for p in items) / len(items) if items else None,
            "completed_successful_pair_count": len(valid_task),
            "mean_delta_tokens_completed_successful": sum(p["delta_tokens"] for p in valid_task) / len(valid_task) if valid_task else None,
        }
    names = sorted({pair["dataset"] for pair in pairs})
    return {"status": "ok" if pairs and not missing else "partial" if pairs else "unavailable",
            "overall": summarize(pairs), "datasets": {name: summarize([p for p in pairs if p["dataset"] == name]) for name in names},
            "per_pair": pairs, "unpaired": missing,
            "protocol": {"min_tokens": min_tokens, "max_tokens": max_tokens,
                         "censoring": "Token-cap observations are right-censored; task-completion cost uses only both-successful uncensored pairs",
                         "pairing": "same dataset/id, identical prompt tokens, identical token budgets"}}


def hidden_cosine(
    clean: Any, watermarked: Any, *, clean_token_ids: Sequence[int],
    watermarked_token_ids: Sequence[int], positions: Sequence[int] | None = None,
    clean_positions: Sequence[int] | None = None, watermarked_positions: Sequence[int] | None = None,
    layer_names: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Cosine by layer on identical teacher-forced token IDs and positions.

    Inputs have shape [layers, tokens, hidden] (a batch dimension of one is also
    accepted for each layer). Tensor backends are converted lazily; NumPy is the
    only required dependency when this function is actually called. Comparing
    different generated trajectories is intentionally a separate experiment.
    Logit-only watermarks should yield identical hidden states in this protocol;
    trajectory changes and inference-model differences are distinct effects.
    """
    if list(clean_token_ids) != list(watermarked_token_ids):
        raise ValueError("Teacher-forced hidden comparison requires identical token IDs; differing trajectories are not aligned interventions")
    import numpy as np

    def array(value: Any) -> Any:
        if isinstance(value, (list, tuple)) and value and hasattr(value[0], "detach"):
            value = [v.detach().float().cpu().numpy() for v in value]
        elif hasattr(value, "detach"):
            value = value.detach().float().cpu().numpy()
        result = np.asarray(value, dtype=np.float64)
        if result.ndim == 4 and result.shape[1] == 1:
            result = result[:, 0, :, :]
        if result.ndim != 3:
            raise ValueError("Hidden states must have shape [layers,tokens,hidden]")
        return result

    left, right = array(clean), array(watermarked)
    if left.shape != right.shape:
        raise ValueError("Hidden states must have matching layer, token and hidden dimensions")
    layers, tokens, _ = left.shape
    if len(clean_token_ids) != tokens:
        raise ValueError("Token IDs must cover every hidden-state token position")
    lp = list(clean_positions) if clean_positions is not None else list(range(tokens))
    rp = list(watermarked_positions) if watermarked_positions is not None else list(range(tokens))
    if lp != rp or len(lp) != tokens:
        raise ValueError("Teacher-forced hidden comparison requires identical absolute positions")
    selected = list(range(tokens)) if positions is None else list(positions)
    if len(selected) != len(set(selected)) or any(isinstance(p, bool) or not isinstance(p, int) or p < 0 or p >= tokens for p in selected):
        raise ValueError("positions must be unique valid token indices")
    if layer_names is not None and len(layer_names) != layers:
        raise ValueError("layer_names must match hidden-state layers")
    per_layer = []
    all_cosines = []
    for layer in range(layers):
        a, b = left[layer, selected, :], right[layer, selected, :]
        norms = np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1)
        valid = np.isfinite(a).all(axis=-1) & np.isfinite(b).all(axis=-1) & np.isfinite(norms) & (norms > 0)
        values = np.clip(np.einsum("ij,ij->i", a[valid], b[valid]) / norms[valid], -1.0, 1.0)
        mean = float(values.mean()) if len(values) else None
        all_cosines.extend(values.tolist())
        per_layer.append({"layer": str(layer_names[layer]) if layer_names is not None else layer,
                          "mean_cosine": mean, "scored_positions": int(valid.sum()),
                          "total_positions": len(selected), "coverage": float(valid.mean()) if len(valid) else None,
                          "per_position": [float(v) if ok else None for v, ok in zip(np.clip(np.divide(np.einsum("ij,ij->i", a, b), norms, out=np.zeros_like(norms), where=valid), -1.0, 1.0), valid)]})
    return {"status": "ok" if all(r["scored_positions"] == r["total_positions"] for r in per_layer) and all_cosines else "partial" if all_cosines else "unavailable",
            "mean_cosine": sum(all_cosines) / len(all_cosines) if all_cosines else None,
            "layers": per_layer, "selected_token_indices": selected,
            "absolute_positions": [lp[p] for p in selected],
            "protocol": {"type": "aligned_teacher_forced", "identical_input_tokens": True, "identical_positions": True,
                         "interpretation": "Logit-only watermarking changes sampling; hidden changes on different trajectories must not be attributed to a direct hidden-layer intervention"}}


compare_hidden_states = hidden_cosine


def trajectory_hidden_cosine(
    clean: Any, watermarked: Any, *, clean_token_ids: Sequence[int],
    watermarked_token_ids: Sequence[int], clean_prompt_length: int,
    watermarked_prompt_length: int,
) -> dict[str, Any]:
    """Describe hidden similarity along two independently generated trajectories.

    Token IDs cover each full prompt+continuation sequence. The first generated
    position on the clean trajectory is paired with the first on the marked
    trajectory, up to the shorter continuation; tokens need not match. This is
    a descriptive positional comparison, confounded by differing token/context
    histories. It does not identify a direct causal watermark effect on hidden
    states. Use ``hidden_cosine`` for an identical-token teacher-forced study.
    """
    import numpy as np

    def array(value: Any) -> Any:
        if isinstance(value, (list, tuple)) and value and hasattr(value[0], "detach"):
            value = [v.detach().float().cpu().numpy() for v in value]
        elif hasattr(value, "detach"):
            value = value.detach().float().cpu().numpy()
        result = np.asarray(value, dtype=np.float64)
        if result.ndim == 4 and result.shape[1] == 1:
            result = result[:, 0, :, :]
        if result.ndim != 3:
            raise ValueError("Hidden states must have shape [layers,tokens,hidden]")
        return result

    left, right = array(clean), array(watermarked)
    if left.shape[0] != right.shape[0] or left.shape[2] != right.shape[2]:
        raise ValueError("Trajectory hidden states must share layer and hidden dimensions")
    clean_ids, marked_ids = list(clean_token_ids), list(watermarked_token_ids)
    if len(clean_ids) != left.shape[1] or len(marked_ids) != right.shape[1]:
        raise ValueError("Token IDs must cover every hidden-state position on each trajectory")
    for name, count, ids in (("clean_prompt_length", clean_prompt_length, clean_ids),
                             ("watermarked_prompt_length", watermarked_prompt_length, marked_ids)):
        if isinstance(count, bool) or not isinstance(count, int) or not 0 <= count <= len(ids):
            raise ValueError(f"{name} must be an integer within its full token sequence")
    clean_generated, marked_generated = clean_ids[clean_prompt_length:], marked_ids[watermarked_prompt_length:]
    aligned = min(len(clean_generated), len(marked_generated))
    same_tokens = [a == b for a, b in zip(clean_generated[:aligned], marked_generated[:aligned])]
    per_layer = []
    all_values = []
    for layer in range(left.shape[0]):
        a = left[layer, clean_prompt_length:clean_prompt_length + aligned, :]
        b = right[layer, watermarked_prompt_length:watermarked_prompt_length + aligned, :]
        norm = np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1)
        valid = np.isfinite(a).all(axis=-1) & np.isfinite(b).all(axis=-1) & np.isfinite(norm) & (norm > 0)
        cosines = np.clip(np.divide(np.einsum("ij,ij->i", a, b), norm,
                                    out=np.zeros_like(norm), where=valid), -1., 1.)
        values = cosines[valid].tolist()
        all_values.extend(values)
        per_layer.append({"layer": layer, "mean_cosine": sum(values) / len(values) if values else None,
                          "scored_positions": len(values), "total_positions": aligned,
                          "coverage": len(values) / aligned if aligned else None,
                          "per_position": [float(value) if available else None for value, available in zip(cosines, valid)]})
    return {
        "status": "ok" if all_values and all(row["scored_positions"] == aligned for row in per_layer) else "partial" if all_values else "unavailable",
        "mean_cosine": sum(all_values) / len(all_values) if all_values else None,
        "layers": per_layer, "aligned_positions": aligned,
        "clean_continuation_tokens": len(clean_generated),
        "watermarked_continuation_tokens": len(marked_generated),
        "alignment_coverage": {"clean": aligned / len(clean_generated) if clean_generated else None,
                               "watermarked": aligned / len(marked_generated) if marked_generated else None},
        "identical_token_fraction": sum(same_tokens) / aligned if aligned else None,
        "identical_token_positions": same_tokens,
        "clean_absolute_positions": list(range(clean_prompt_length, clean_prompt_length + aligned)),
        "watermarked_absolute_positions": list(range(watermarked_prompt_length, watermarked_prompt_length + aligned)),
        "protocol": {"type": "descriptive_generation_trajectory",
                     "alignment": "relative generated position, truncated to shorter continuation",
                     "identical_prompt_tokens": clean_ids[:clean_prompt_length] == marked_ids[:watermarked_prompt_length],
                     "direct_causal_interpretation": False,
                     "interpretation": "Different observed tokens and context histories confound cosine changes; this comparison does not identify a direct causal effect of watermarking on hidden states"},
    }
