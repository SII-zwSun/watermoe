"""Frozen, leakage-checked upper-tail calibration, independent of model runtimes.

Only clean held-out scores select the threshold.  With n exchangeable finite
clean scores, order statistic ceil((n+1)*(1-alpha)) and a STRICT score > threshold
rule give a conservative marginal false-positive bound (ties remain negative).
If the requested rank exceeds n, no finite threshold can certify that FPR: the
artifact explicitly uses +infinity.  This is a marginal exchangeability result,
not a guarantee against arbitrary production distribution shifts.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from fractions import Fraction
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Iterable, Mapping


def fingerprint(value: Any) -> str:
    """Stable SHA256 identity for JSON-compatible algorithm/engine settings."""
    payload = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _finite_score(row: Mapping[str, Any]) -> float | None:
    if row.get("available") is False:
        return None
    value = row.get("score")
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("score must be a finite number or null")
    value = float(value)
    return value if math.isfinite(value) else None


def _identity(row: Mapping[str, Any]) -> str:
    if row.get("id") is None or not str(row.get("dataset", "")).strip():
        raise ValueError("Every score row needs id and dataset for leakage checks")
    return fingerprint([str(row["dataset"]), str(row["id"])])


def _tokens(row: Mapping[str, Any], key: str) -> tuple[int, ...]:
    values = row.get(key)
    if not isinstance(values, (list, tuple)) or any(isinstance(v, bool) or not isinstance(v, int) or v < 0 for v in values):
        raise ValueError(f"Every row requires {key} as nonnegative integer token IDs")
    return tuple(values)


def _content_hashes(row: Mapping[str, Any]) -> tuple[str, str | None, str]:
    prompt = _tokens(row, "prompt_token_ids")
    generated = _tokens(row, "generated_token_ids")
    # Empty generation is uninformative for duplicate-text detection. Prompt
    # overlap and full sequence overlap still reject that calibration sample.
    return fingerprint(prompt), fingerprint(generated) if generated else None, fingerprint([prompt, generated])


def _one_fingerprint(rows: list[Mapping[str, Any]], key: str, expected: str | None = None, *, required: bool = True) -> str | None:
    values = {str(row[key]) for row in rows if row.get(key) is not None}
    if required and any(not row.get(key) for row in rows):
        raise ValueError(f"Every score row must include {key}")
    if len(values) > 1 or (expected is not None and values and values != {expected}):
        raise ValueError(f"Incompatible {key}; calibrate each detector configuration separately")
    if expected is not None:
        return expected
    return next(iter(values)) if values else None


@dataclass(frozen=True)
class CalibrationArtifact:
    schema_version: int
    algorithm: str
    algorithm_fingerprint: str
    detector_fingerprint: str
    tokenizer_fingerprint: str | None
    protocol: str
    dataset: str | None
    target_fpr: float
    threshold: float | None
    comparison: str
    calibration_count: int
    calibration_total: int
    order_statistic_rank: int
    marginal_fpr_bound: float
    calibration_ids: tuple[str, ...]
    prompt_hashes: tuple[str, ...]
    generated_hashes: tuple[str, ...]
    sequence_hashes: tuple[str, ...]
    calibration_datasets: tuple[str, ...]

    @property
    def artifact_id(self) -> str:
        return fingerprint(self.to_dict())

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "CalibrationArtifact":
        data = dict(value)
        for key in ("calibration_ids", "prompt_hashes", "generated_hashes", "sequence_hashes", "calibration_datasets"):
            data[key] = tuple(data[key])
        artifact = cls(**data)
        if artifact.schema_version != 1 or artifact.comparison != ">":
            raise ValueError("Unsupported calibration artifact version/comparison")
        if artifact.threshold is not None and not math.isfinite(artifact.threshold):
            raise ValueError("Use null to represent an infinite calibration threshold")
        if artifact.protocol not in ("pooled", "per_dataset"):
            raise ValueError("Invalid calibration protocol")
        if not 0 < artifact.target_fpr < 1 or artifact.calibration_count < 1:
            raise ValueError("Invalid calibration target FPR or sample count")
        if artifact.protocol == "per_dataset" and not artifact.dataset:
            raise ValueError("per_dataset calibration requires a dataset")
        return artifact

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "CalibrationArtifact":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))

    def detects(self, score: float | None) -> bool | None:
        if score is None or not math.isfinite(score):
            return None
        return self.threshold is not None and score > self.threshold


def fit_calibration(
    rows: Iterable[Mapping[str, Any]], target_fpr: float = 0.01, *,
    algorithm: str | None = None, tokenizer_fingerprint: str | None = None,
    protocol: str = "pooled", dataset: str | None = None,
) -> CalibrationArtifact:
    """Fit once on independent clean rows; reuse this artifact for every test set.

    ``per_dataset`` retains the traditional protocol but requires the named
    dataset's independent clean calibration split, not the evaluation negatives.
    Null/nonfinite scores have explicit missing-score coverage; the conformal
    statement is conditional on score availability.
    """
    rows = list(rows)
    if not rows:
        raise ValueError("Calibration requires nonempty held-out clean rows")
    if not math.isfinite(target_fpr) or not 0 < target_fpr < 1:
        raise ValueError("target_fpr must be strictly between zero and one")
    if protocol not in ("pooled", "per_dataset"):
        raise ValueError("protocol must be pooled or per_dataset")
    if any(row.get("mode") != "clean" for row in rows):
        raise ValueError("Calibration must contain only independent clean scores")
    if protocol == "per_dataset":
        if not dataset or any(row.get("dataset") != dataset for row in rows):
            raise ValueError("per_dataset calibration rows must all belong to the specified dataset")
    elif dataset is not None:
        raise ValueError("dataset is only valid for the per_dataset protocol")
    algorithm_fp = _one_fingerprint(rows, "algorithm_fingerprint")
    detector_fp = _one_fingerprint(rows, "detector_fingerprint")
    tokenizer_fp = _one_fingerprint(rows, "tokenizer_fingerprint", tokenizer_fingerprint, required=False)
    if tokenizer_fp is not None and any(not row.get("tokenizer_fingerprint") for row in rows) and tokenizer_fingerprint is None:
        raise ValueError("Partial tokenizer fingerprints are not allowed")
    names = {str(row["algorithm"]) for row in rows if row.get("algorithm")}
    if len(names) > 1 or (algorithm and names and names != {algorithm}):
        raise ValueError("Calibration algorithm names disagree")
    algorithm = algorithm or (next(iter(names)) if names else "unspecified")
    ids, prompts, generated, sequences = set(), set(), set(), set()
    scores = []
    for row in rows:
        identity = _identity(row)
        ph, gh, sh = _content_hashes(row)
        if identity in ids or ph in prompts or sh in sequences:
            raise ValueError("Duplicate calibration id/prompt would invalidate independent calibration")
        ids.add(identity)
        prompts.add(ph)
        sequences.add(sh)
        if gh is not None:
            generated.add(gh)
        score = _finite_score(row)
        if score is not None:
            scores.append(score)
    if not scores:
        raise ValueError("No finite calibration scores are available")
    scores.sort()
    alpha = Fraction(str(target_fpr))
    rank_value = (len(scores) + 1) * (1 - alpha)
    rank = -(-rank_value.numerator // rank_value.denominator)
    threshold = scores[rank - 1] if rank <= len(scores) else None
    bound = (len(scores) + 1 - rank) / (len(scores) + 1) if rank <= len(scores) else 0.0
    return CalibrationArtifact(
        schema_version=1, algorithm=algorithm, algorithm_fingerprint=algorithm_fp,
        detector_fingerprint=detector_fp, tokenizer_fingerprint=tokenizer_fp,
        protocol=protocol, dataset=dataset, target_fpr=float(target_fpr),
        threshold=threshold, comparison=">", calibration_count=len(scores),
        calibration_total=len(rows), order_statistic_rank=rank, marginal_fpr_bound=bound,
        calibration_ids=tuple(sorted(ids)), prompt_hashes=tuple(sorted(prompts)),
        generated_hashes=tuple(sorted(generated)), sequence_hashes=tuple(sorted(sequences)),
        calibration_datasets=tuple(sorted({str(row["dataset"]) for row in rows})),
    )


def _roc(rows: list[Mapping[str, Any]]) -> tuple[list[dict[str, Any]], float | None]:
    finite = [(score, row["mode"] == "watermarked") for row in rows if (score := _finite_score(row)) is not None]
    positives = sum(label for _, label in finite)
    negatives = len(finite) - positives
    if not positives or not negatives:
        return [], None
    buckets: dict[float, list[int]] = {}
    for score, positive in finite:
        counts = buckets.setdefault(score, [0, 0])
        counts[int(positive)] += 1
    # ROC uses >= at each observed threshold, unlike the frozen strict > rule;
    # both are labeled so ties cannot silently change operating-point metrics.
    points = [{"threshold": None, "fpr": 0.0, "tpr": 0.0}]
    tp = fp = 0
    auc = 0.0
    for score in sorted(buckets, reverse=True):
        negative, positive = buckets[score]
        old_fpr, old_tpr = fp / negatives, tp / positives
        fp += negative
        tp += positive
        fpr, tpr = fp / negatives, tp / positives
        auc += (fpr - old_fpr) * (tpr + old_tpr) / 2
        points.append({"threshold": score, "fpr": fpr, "tpr": tpr})
    return points, auc


def _metrics(rows: list[Mapping[str, Any]], artifact: CalibrationArtifact | None = None, *, threshold=None) -> dict[str, Any]:
    counts = {mode: {"total": 0, "scored": 0, "detected": 0} for mode in ("clean", "watermarked")}
    for row in rows:
        group = counts[row["mode"]]
        group["total"] += 1
        score = _finite_score(row)
        prediction = artifact.detects(score) if artifact is not None else (
            None if score is None else threshold is not None and score > threshold)
        if prediction is not None:
            group["scored"] += 1
            group["detected"] += int(prediction)
    roc, auc = _roc(rows)
    clean, wm = counts["clean"], counts["watermarked"]
    return {
        "num_rows": len(rows), "counts": counts,
        "fpr": clean["detected"] / clean["scored"] if clean["scored"] else None,
        "tpr": wm["detected"] / wm["scored"] if wm["scored"] else None,
        "auc": auc, "roc": roc, "roc_comparison": ">=",
        "coverage": {mode: c["scored"] / c["total"] if c["total"] else None for mode, c in counts.items()},
        "status": "ok" if all(c["scored"] == c["total"] for c in counts.values()) and rows else "partial" if any(c["scored"] for c in counts.values()) else "unavailable",
    }


def evaluate_dynamic_scores(rows: Iterable[Mapping[str, Any]], target_fpr: float = .01) -> dict[str, Any]:
    """Empirical ROC operating points, explicitly using evaluation negatives.

    At most floor(alpha * n_clean) finite negatives may exceed the selected
    threshold. Ties stay negative. This is descriptive ROC evaluation, not an
    independent calibration artifact or an out-of-sample FPR guarantee.
    """
    rows = list(rows)
    if not rows or not math.isfinite(target_fpr) or not 0 < target_fpr < 1:
        raise ValueError("Dynamic evaluation needs rows and 0 < target_fpr < 1")
    for key in ("algorithm_fingerprint", "detector_fingerprint", "tokenizer_fingerprint"):
        _one_fingerprint(rows, key)
    groups, seen = {}, set()
    for row in rows:
        if row.get("mode") not in ("clean", "watermarked"):
            raise ValueError("Dynamic evaluation requires clean/watermarked rows")
        key = (_identity(row), row["mode"])
        if key in seen:
            raise ValueError("Duplicate evaluation id/mode")
        seen.add(key)
        _tokens(row, "prompt_token_ids")
        _tokens(row, "generated_token_ids")
        groups.setdefault(str(row["dataset"]), []).append(row)
    reports = {}
    for name, selected in groups.items():
        paired = {mode: {str(r["id"]): r for r in selected if r["mode"] == mode}
                  for mode in ("clean", "watermarked")}
        if not paired["clean"] or paired["clean"].keys() != paired["watermarked"].keys():
            raise ValueError(f"{name}: dynamic evaluation needs paired clean/watermarked IDs")
        if any(paired["clean"][key]["prompt_token_ids"] != paired["watermarked"][key]["prompt_token_ids"]
               for key in paired["clean"]):
            raise ValueError("Paired modes must use identical prompt tokens")
        clean = sorted(value for row in selected if row["mode"] == "clean"
                       if (value := _finite_score(row)) is not None)
        if not clean:
            raise ValueError(f"{name}: no finite clean scores")
        allowed = int(Fraction(str(target_fpr)) * len(clean))
        threshold = clean[len(clean) - allowed - 1]
        report = _metrics(selected, threshold=threshold)
        report.update(threshold=threshold, comparison=">", target_fpr=target_fpr,
                      tpr_at_fpr=report["tpr"], empirical_fpr=report["fpr"],
                      threshold_source="evaluation clean scores", clean_count_for_threshold=len(clean))
        reports[name] = report
    result = {"protocol": {"name": "dynamic", "target_fpr": target_fpr,
        "threshold_source": "per-dataset evaluation clean scores",
        "independent_calibration": False, "out_of_sample_fpr_guarantee": False,
        "rule": "strict score > threshold; at most floor(target_fpr * n_clean) evaluation negatives detected"},
        "datasets": reports}
    if len(reports) == 1:
        result.update(overall=next(iter(reports.values())), threshold=next(iter(reports.values()))["threshold"])
    return result


class BaseCalibrator:
    """Algorithm-specific entry point sharing the statistically identical rule."""
    algorithm_name: str = "unspecified"

    def fit(self, rows: Iterable[Mapping[str, Any]], target_fpr: float = 0.01, **kwargs: Any) -> CalibrationArtifact:
        return fit_calibration(rows, target_fpr, algorithm=self.algorithm_name, **kwargs)

    def evaluate(self, rows: Iterable[Mapping[str, Any]], artifact: CalibrationArtifact) -> dict[str, Any]:
        if artifact.algorithm != self.algorithm_name:
            raise ValueError(f"Expected {self.algorithm_name} calibration, got {artifact.algorithm}")
        return evaluate_scores(rows, artifact)


def evaluate_scores(rows: Iterable[Mapping[str, Any]], artifact: CalibrationArtifact | Mapping[str, Any]) -> dict[str, Any]:
    """Apply the same immutable threshold to all datasets, refusing data leakage."""
    if not isinstance(artifact, CalibrationArtifact):
        artifact = CalibrationArtifact.from_dict(artifact)
    rows = list(rows)
    _one_fingerprint(rows, "algorithm_fingerprint", artifact.algorithm_fingerprint)
    _one_fingerprint(rows, "detector_fingerprint", artifact.detector_fingerprint)
    if artifact.tokenizer_fingerprint is not None:
        _one_fingerprint(rows, "tokenizer_fingerprint", artifact.tokenizer_fingerprint)
    ids, prompts, generated, sequences = (set(artifact.calibration_ids), set(artifact.prompt_hashes), set(artifact.generated_hashes), set(artifact.sequence_hashes))
    seen = set()
    by_dataset: dict[str, list[Mapping[str, Any]]] = {}
    for row in rows:
        if row.get("mode") not in ("clean", "watermarked"):
            raise ValueError("mode must be clean or watermarked")
        identity = _identity(row)
        ph, gh, sh = _content_hashes(row)
        if identity in ids or ph in prompts or sh in sequences or (gh is not None and gh in generated):
            raise ValueError("Evaluation overlaps calibration by namespaced id, prompt or generated token content")
        pair_key = (identity, row["mode"])
        if pair_key in seen:
            raise ValueError("Duplicate evaluation id/mode would bias metrics")
        seen.add(pair_key)
        if artifact.protocol == "per_dataset" and row["dataset"] != artifact.dataset:
            raise ValueError("per_dataset artifact cannot be applied to another dataset; use pooled calibration")
        by_dataset.setdefault(str(row["dataset"]), []).append(row)
    return {
        "artifact_id": artifact.artifact_id,
        "threshold": artifact.threshold, "threshold_is_infinite": artifact.threshold is None,
        "comparison": artifact.comparison, "target_fpr": artifact.target_fpr,
        "overall": _metrics(rows, artifact),
        "datasets": {name: _metrics(values, artifact) for name, values in sorted(by_dataset.items())},
        "protocol": {
            "name": artifact.protocol, "fixed_artifact_for_all_datasets": True,
            "calibration_count": artifact.calibration_count,
            "calibration_total": artifact.calibration_total,
            "calibration_datasets": artifact.calibration_datasets,
            "order_statistic_rank": artifact.order_statistic_rank,
            "marginal_fpr_bound_under_exchangeability": artifact.marginal_fpr_bound,
            "score_availability": "Metrics use finite scores only; coverage is reported separately",
            "guarantee_scope": "Marginal over exchangeable independent clean calibration/test draws conditional on scoring availability; distribution shift may change FPR",
        },
    }
