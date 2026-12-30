"""Auditable subprocess pipeline with frozen calibration and independent engines."""
from __future__ import annotations

from dataclasses import asdict
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from ..io import read_jsonl, write_json, write_jsonl
from .config import detector_fingerprint, fingerprint, merge
from .detection import DetectionContext, PROMPT_CONTEXT_PROTOCOL


def plan(config):
    from .algorithms.registry import create_watermark
    from .backends.vllm import capabilities
    algorithm = create_watermark(config["algorithm"]["name"], config["algorithm"]["config"])
    issues = capabilities(config["generation"], algorithm)
    # Detection is teacher forcing. Speculative sampling has no role in scoring
    # an already observed sequence, and its absence is made explicit in output.
    return {"algorithm": algorithm.name, "kind": algorithm.kind,
            "algorithm_fingerprint": algorithm.fingerprint,
            "detection_requirements": asdict(algorithm.detection_requirements),
            "prompt_context": PROMPT_CONTEXT_PROTOCOL,
            "generation": config["generation"], "detection": config["detection"],
            "datasets": config["datasets"], "calibration": config["calibration"],
            "capability": "unsupported" if issues else "implementation_available_gpu_unvalidated",
            "issues": issues,
            "detection_semantics": "Model-dependent scores use clean teacher forcing with detection deployment; token-only detectors do not run an inference engine",
            "native_performance": config["generation"]["backend"] == "vllm",
            "config_fingerprint": fingerprint(config)}


def prepare(config, output, *, split=None):
    from .datasets import load_dataset, SamplingBudget
    from .tokenization import load_tokenizer, tokenizer_identity, tokenize_example
    output = Path(output)
    tokenizer = load_tokenizer(config["generation"])
    detector_tokenizer = load_tokenizer(config["detection"])
    identity = tokenizer_identity(tokenizer)
    if tokenizer_identity(detector_tokenizer) != identity:
        raise ValueError("Generation/detection token-ID vocabularies differ; set detection.tokenizer to the generation tokenizer for quantized copies")
    seen = set()
    selected_split = split
    for split, specs in (("test", config["datasets"]), ("calibration", config["calibration"]["datasets"] if not config["calibration"]["artifact"] else [])):
        if selected_split is not None and split != selected_split:
            continue
        rows = []
        for raw in specs:
            spec = {"name": raw} if isinstance(raw, str) else dict(raw)
            sampling = merge(config["generation"]["sampling"], spec.get("sampling", {}))
            budget = SamplingBudget(**{key: sampling[key] for key in ("min_tokens", "max_tokens", "temperature", "top_p")})
            examples = load_dataset(spec["name"], **{key: spec[key] for key in ("path", "dataset_root", "limit", "offset") if key in spec}, budget=budget)
            if not examples:
                raise ValueError(f"No samples in {split} dataset {spec['name']}")
            for example in examples:
                if (config["quality"]["enabled"] and config["quality"].get("allow_code_execution")
                        and example.dataset in ("apps", "codecontests")):
                    from ..apps import apps_tests_error
                    error = apps_tests_error(example.metadata.get("input_output"))
                    if error:
                        raise ValueError(f"{example.id}: {error}")
                if spec.get("prompt_format") == "completion":
                    example.metadata["use_chat_template"] = False
                ids = tokenize_example(example, tokenizer)
                rendered = tokenizer.decode(ids, skip_special_tokens=False)
                example.metadata["thinking_expected"] = rendered.rfind("<think>") > rendered.rfind("</think>")
                if len(ids) + sampling["max_tokens"] + 1 > config["generation"]["engine"].get("max_model_len", 4096):
                    raise ValueError(f"{example.id}: prompt + output budget + scoring token exceeds generation max_model_len")
                if len(ids) + sampling["max_tokens"] + 1 > config["detection"]["engine"].get("max_model_len", 4096):
                    raise ValueError(f"{example.id}: requested generation cannot fit detection max_model_len")
                key = (split, example.dataset, example.id)
                if key in seen:
                    raise ValueError(f"Duplicate dataset/id in {split}: {key}")
                seen.add(key)
                # Stable prompt-based seeds preserve pairing across algorithm
                # and deployment matrices, independent of dataset iteration.
                seed = (config["seed"] + int(fingerprint([example.dataset, example.id])[:8], 16)) % 2**31
                rows.append(dict(asdict(example), prompt_token_ids=ids, sampling=sampling,
                                 min_tokens=sampling["min_tokens"], max_tokens=sampling["max_tokens"],
                                 seed=seed, split=split, tokenizer_fingerprint=identity))
        if (split == "test" and config["quality"]["enabled"] and config["quality"].get("allow_code_execution")
                and any(row["dataset"] in ("apps", "codecontests") for row in rows)):
            from .quality import preflight_code_quality
            write_json(output / "quality_preflight.json", preflight_code_quality(config["quality"]))
        write_jsonl(output / f"examples.{split}.jsonl", rows)
    write_json(output / "tokenizer.json", {"fingerprint": identity,
        "generation": config["generation"].get("tokenizer") or config["generation"]["model"],
        "detection": config["detection"].get("tokenizer") or config["detection"]["model"]})


def generate_phase(config, output, *, mode, split):
    from .algorithms.registry import create_watermark
    from .backends import create_backend
    output = Path(output)
    rows = read_jsonl(output / f"examples.{split}.jsonl")
    if not rows:
        write_jsonl(output / f"generation.{split}.{mode}.jsonl", [])
        return
    algorithm = create_watermark(config["algorithm"]["name"], config["algorithm"]["config"])
    backend = create_backend(config["generation"], algorithm, seed=config["seed"], generation=True)
    try:
        responses = backend.generate(rows, watermark=mode == "watermarked")
        if len(responses) != len(rows):
            raise RuntimeError("Backend returned a different number of responses than prompts")
        records = []
        for row, response in zip(rows, responses):
            tokens = list(response["token_ids"])
            if not all(isinstance(token, int) and token >= 0 for token in tokens):
                raise RuntimeError("Backend returned invalid token IDs")
            if len(tokens) > row["max_tokens"]:
                raise RuntimeError("Backend exceeded the shared output token budget")
            if len(tokens) < row["min_tokens"]:
                raise RuntimeError("Backend returned fewer tokens than the shared minimum token budget")
            eos = getattr(backend, "eos_ids", [backend.tokenizer.eos_token_id])
            record = dict(row, mode=mode, generated_token_ids=tokens, text=response["text"],
                finish_reason=response.get("finish_reason", "stop" if response.get("finished") else "length" if len(tokens) >= row["max_tokens"] else "semantic_stop"),
                eos_reached=bool(tokens and tokens[-1] in eos and not row["sampling"].get("ignore_eos")),
                algorithm=algorithm.name, algorithm_fingerprint=algorithm.fingerprint,
                generation_fingerprint=fingerprint(config["generation"]),
                generation_metadata=response.get("metadata", {}))
            records.append(record)
        write_jsonl(output / f"generation.{split}.{mode}.jsonl", records)
        write_json(output / f"generation.{split}.{mode}.meta.json", backend.metadata)
    finally:
        backend.close()


def _candidates(output, split=None):
    output = Path(output)
    return [row for part, modes in (("test", ("clean", "watermarked")), ("calibration", ("clean",)))
            if split is None or part == split
            for mode in modes for row in read_jsonl(output / f"generation.{part}.{mode}.jsonl")]


def _quality_candidates(rows):
    from .quality import uses_reference_perplexity
    return [row for row in rows if row["split"] == "test" and uses_reference_perplexity(row["dataset"])]


def needs_quality_logprobs(config):
    from .quality import uses_reference_perplexity
    return (config["quality"]["enabled"] and config["quality"]["reference_logprobs"] and
            any(uses_reference_perplexity(spec if isinstance(spec, str) else spec["name"])
                for spec in config["datasets"]))


def evidence_phase(config, output, *, mode, split=None):
    from .algorithms.registry import create_watermark
    from .backends import create_backend
    algorithm = create_watermark(config["algorithm"]["name"], config["algorithm"]["config"])
    rows = _candidates(output, split)
    if mode not in algorithm.detection_requirements.evidence_modes:
        # Quality-only likelihoods never run on task datasets or calibration.
        rows = _quality_candidates(rows)
    for row in rows:
        DetectionContext.from_record(row)
    backend = create_backend(config["detection"], algorithm, seed=config["seed"])
    try:
        evidence = backend.evidence(rows, routing_mode=mode == "watermarked",
            entropies=algorithm.detection_requirements.spike_entropies)
        if len(evidence) != len(rows):
            raise RuntimeError("Evidence is not aligned with candidates")
        write_jsonl(Path(output) / f"evidence.{mode}.jsonl", [dict(item,
            candidate_fingerprint=fingerprint(row)) for row, item in zip(rows, evidence)])
        write_json(Path(output) / f"evidence.{mode}.meta.json", dict(backend.metadata, prompt_context=PROMPT_CONTEXT_PROTOCOL))
    finally:
        backend.close()


def detect_rows(config, rows, *, evidence_clean=None, evidence_watermarked=None):
    from .algorithms.registry import create_watermark
    from .tokenization import load_tokenizer, tokenizer_identity
    rows = list(rows)
    contexts = [DetectionContext.from_record(row) for row in rows]
    for supplied in (evidence_clean, evidence_watermarked):
        if supplied is not None and len(supplied) != len(rows):
            raise ValueError("Evidence must contain exactly one entry per detection context")
    tokenizer = load_tokenizer(config["detection"])
    identity = tokenizer_identity(tokenizer)
    algorithm = create_watermark(config["algorithm"]["name"], config["algorithm"]["config"], tokenizer=tokenizer)
    detector_fp = detector_fingerprint(config, identity)
    if any(row.get("tokenizer_fingerprint") != identity for row in rows):
        raise ValueError("Candidate tokenizer differs from configured detector")
    backend = None
    if algorithm.detection_requirements.sentence_sampling:
        from .backends import create_backend
        backend = create_backend(config["detection"], algorithm, seed=config["seed"])
    scored = []
    try:
        for index, (row, context) in enumerate(zip(rows, contexts)):
            kwargs = {}
            for label, supplied in (("clean", evidence_clean), ("watermarked", evidence_watermarked)):
                if supplied is not None:
                    item = supplied[index]
                    if item.get("candidate_fingerprint") != fingerprint(row):
                        raise ValueError("Evidence fingerprints disagree with candidate data")
                    if len(item["logprobs"]) != len(context.generated_token_ids):
                        raise ValueError("Evidence logprobs must cover exactly the generated tokens, excluding the prompt")
                    kwargs[f"{label}_logprobs"] = item["logprobs"]
                    if label == "clean":
                        if item.get("token_entropies") is not None and len(item["token_entropies"]) != len(context.generated_token_ids):
                            raise ValueError("Spike entropy evidence must align with the generated tokens")
                        kwargs["token_entropies"] = item.get("token_entropies")
            if backend is not None:
                def sample(context, *, seed, max_tokens, min_tokens=0, stop_at_sentence=True):
                    options = dict(config["detection"]["sampling"], min_tokens=min_tokens, max_tokens=max_tokens)
                    if config["detection"]["backend"] == "hf":
                        return backend.generate_one(context, options, watermark=False, seed=seed, stop_at_sentence=stop_at_sentence)
                    return backend.sample(context, seed=seed, max_tokens=max_tokens, min_tokens=min_tokens,
                                          stop_at_sentence=stop_at_sentence, sampling=options)
                kwargs["sample"] = sample
            result = algorithm.detect(context.prompt_ids, context.generated_ids, text=context.text, **kwargs)
            if not result.available:
                result.score = None
            scored.append(dict(row, **result.as_dict(), detector_fingerprint=detector_fp,
                               algorithm_fingerprint=algorithm.fingerprint, candidate_fingerprint=fingerprint(row)))
        return scored
    finally:
        if backend:
            backend.close()


def score_phase(config, output, *, split=None):
    from .algorithms.registry import create_watermark
    output = Path(output)
    required = create_watermark(**config["algorithm"]).detection_requirements.evidence_modes
    clean = read_jsonl(output / "evidence.clean.jsonl") if "clean" in required else None
    marked = read_jsonl(output / "evidence.watermarked.jsonl") if "watermarked" in required else None
    rows = detect_rows(config, _candidates(output, split), evidence_clean=clean, evidence_watermarked=marked)
    write_jsonl(output / "scores.jsonl", rows)


def quality_evidence_phase(config, output):
    """Optional fixed external quality model, independent of detector precision."""
    from ..data import DatasetExample
    from .algorithms.registry import create_watermark
    from .backends import create_backend
    from .tokenization import tokenize_example
    deployment = config["quality"]["reference_deployment"]
    # No watermark is applied to the reference model. KGW provides only the
    # backend's ordinary token interface; .evidence never calls apply_logits.
    backend = create_backend(deployment, create_watermark("kgw"), seed=config["seed"])
    candidates = _quality_candidates(_candidates(output))
    inputs = []
    for row in candidates:
        metadata = dict(row["metadata"])
        if config["quality"].get("reference_prompt_format") == "completion":
            metadata["use_chat_template"] = False
        example = DatasetExample(row["id"], row["dataset"], row["prompt"], [], metadata)
        inputs.append(dict(row, prompt_token_ids=tokenize_example(example, backend.tokenizer),
                           generated_token_ids=backend.tokenizer.encode(row["text"], add_special_tokens=False)))
    try:
        values = backend.evidence(inputs)
        write_jsonl(Path(output) / "evidence.quality.jsonl", [dict(item, candidate_fingerprint=fingerprint(row)) for row, item in zip(candidates, values)])
        write_json(Path(output) / "evidence.quality.meta.json", dict(backend.metadata,
            tokenization="Reference-model prompt and continuation separately encoded; continuation is decoded generation text excluding special tokens"))
    finally:
        backend.close()


def report(config, output):
    from ..data import DatasetExample
    from .analysis import paired_length_analysis
    from .calibration.base import CalibrationArtifact, evaluate_scores, fit_calibration
    from .quality import evaluate_quality
    output = Path(output)
    scores = read_jsonl(output / "scores.jsonl")
    tests = [row for row in scores if row["split"] == "test"]
    cal = config["calibration"]
    if cal["protocol"] == "dynamic":
        from .calibration.base import evaluate_dynamic_scores
        detection = evaluate_dynamic_scores(tests, cal["target_fpr"])
    elif cal["protocol"] == "fixed":
        artifact = CalibrationArtifact.load(cal["artifact"]) if cal["artifact"] else fit_calibration(
            [row for row in scores if row["split"] == "calibration"], cal["target_fpr"], algorithm=config["algorithm"]["name"])
        artifact.save(output / "calibration.json")
        detection = evaluate_scores(tests, artifact)
    else:
        selected, detection = [], {"protocol": "per_dataset", "datasets": {}}
        for dataset in dict.fromkeys(row["dataset"] for row in tests):
            rows = [row for row in tests if row["dataset"] == dataset]
            ids = list(dict.fromkeys(row["id"] for row in rows))
            count = cal["pairs_per_dataset"]
            if len(ids) <= count:
                raise ValueError(f"{dataset}: per_dataset requires more than {count} prompt pairs")
            heldout = set(ids[:count])
            calibration = [row for row in rows if row["id"] in heldout and row["mode"] == "clean"]
            evaluation = [row for row in rows if row["id"] not in heldout]
            artifact = fit_calibration(calibration, cal["target_fpr"], algorithm=config["algorithm"]["name"], protocol="per_dataset", dataset=dataset)
            artifact.save(output / f"calibration.{dataset}.json")
            detection["datasets"][dataset] = evaluate_scores(evaluation, artifact)
            selected.extend(evaluation)
        tests = selected
    quality = {}
    evidence_path = output / "evidence.quality.jsonl" if (output / "evidence.quality.jsonl").exists() else output / "evidence.clean.jsonl"
    evidence = {row["candidate_fingerprint"]: row["logprobs"] for row in read_jsonl(evidence_path)} if evidence_path.exists() else {}
    for dataset in dict.fromkeys(row["dataset"] for row in tests):
        quality[dataset] = {}
        for mode in ("clean", "watermarked"):
            rows = [row for row in tests if row["dataset"] == dataset and row["mode"] == mode]
            if not config["quality"]["enabled"]:
                quality[dataset][mode] = {"status": "disabled"}
                continue
            examples = [DatasetExample(row["id"], dataset, row["prompt"], row["references"], row["metadata"]) for row in rows]
            result = evaluate_quality(examples, [row["text"] for row in rows],
                reference_logprobs=[evidence.get(row["candidate_fingerprint"]) for row in rows] if evidence else None,
                thinking_expected=config["quality"].get("thinking_expected") if config["quality"].get("thinking_expected") is not None else [row["metadata"].get("thinking_expected", False) for row in rows],
                **{key: value for key, value in config["quality"].items() if key not in ("enabled", "reference_logprobs", "reference_deployment", "reference_prompt_format", "thinking_expected")})
            if (dataset in ("apps", "codecontests") and config["quality"].get("allow_code_execution")
                    and result["availability"].get("code", {}).get("status") != "ok"):
                write_json(output / f"quality_failure.{dataset}.{mode}.json", result)
                raise RuntimeError(f"{dataset}/{mode}: code evaluator unavailable or incomplete; inspect quality_failure.{dataset}.{mode}.json")
            for row, per in zip(rows, result["per_example"]):
                if "task_success" in per:
                    row["task_success"] = per["task_success"]
            quality[dataset][mode] = result
    lengths = {}
    for dataset in dict.fromkeys(row["dataset"] for row in tests):
        rows = [row for row in tests if row["dataset"] == dataset]
        budgets = {(row["min_tokens"], row["max_tokens"]) for row in rows}
        if len(budgets) != 1:
            raise ValueError("Unequal token budgets within dataset")
        low, high = next(iter(budgets))
        lengths[dataset] = paired_length_analysis(rows, low, high)
    summary = {"schema_version": 1, "algorithm": config["algorithm"], "detection": detection,
               "quality": quality, "token_lengths": lengths, "deployment": {"generation": config["generation"], "detection": config["detection"]},
               "hidden_states": "hidden_states.json" if config["hidden_states"]["enabled"] else "disabled",
               "performance_scope": "native offline engine" if config["generation"]["backend"] == "vllm" else "reference implementation; not a production speedup measurement"}
    summary["performance"] = {mode: json.loads((output / f"generation.test.{mode}.meta.json").read_text())
        for mode in ("clean", "watermarked") if (output / f"generation.test.{mode}.meta.json").exists()}
    summary["quality_reference"] = ((config["quality"].get("reference_deployment") or
        {"deployment": "clean detector", "tokenization": "original exact continuation IDs"})
        if needs_quality_logprobs(config) else {"status": "not_applicable", "metrics": "dataset task metrics"})
    if (output / "quality_preflight.json").exists():
        summary["code_quality_preflight"] = json.loads((output / "quality_preflight.json").read_text())
    write_json(output / "summary.json", summary)
    write_jsonl(output / "evaluated_samples.jsonl", tests)
    return summary


def hidden_phase(config, output):
    from .algorithms.registry import create_watermark
    from .analysis import hidden_cosine, trajectory_hidden_cosine
    from .backends import create_backend
    from .config import merge
    candidates = [row for row in _candidates(output) if row["split"] == "test"]
    rows = [row for row in candidates if row["mode"] == config["hidden_states"]["source_mode"]][:config["hidden_states"]["limit"]]
    deployment = merge(config["detection"], config["hidden_states"].get("deployment", {}))
    if "engine" in config["hidden_states"].get("deployment", {}):
        deployment["engine"] = config["hidden_states"]["deployment"]["engine"]
    if deployment["backend"] != "hf":
        raise ValueError("Hidden-state export uses an explicit HF detector/reference deployment; set hidden_states.deployment.backend='hf' and its engine options")
    algorithm = create_watermark(config["algorithm"]["name"], config["algorithm"]["config"])
    backend = create_backend(deployment, algorithm, seed=config["seed"])
    reports = []
    try:
        for row in rows:
            ids = row["prompt_token_ids"] + row["generated_token_ids"]
            clean, marked = backend.hidden(ids, watermark=False), backend.hidden(ids, watermark=True)
            result = hidden_cosine(clean, marked, clean_token_ids=ids, watermarked_token_ids=ids,
                                   positions=list(range(len(row["prompt_token_ids"]), len(ids))))
            reports.append({"id": row["id"], "dataset": row["dataset"], "source_mode": row["mode"],
                            "comparison": "same_token_teacher_forcing", "result": result})
            if config["hidden_states"].get("trajectory", True):
                pair = {item["mode"]: item for item in candidates if item["dataset"] == row["dataset"] and item["id"] == row["id"]}
                left, right = pair["clean"], pair["watermarked"]
                left_ids = left["prompt_token_ids"] + left["generated_token_ids"]
                right_ids = right["prompt_token_ids"] + right["generated_token_ids"]
                reports[-1]["trajectory"] = trajectory_hidden_cosine(
                    backend.hidden(left_ids, watermark=False), backend.hidden(right_ids, watermark=True),
                    clean_token_ids=left_ids, watermarked_token_ids=right_ids,
                    clean_prompt_length=len(left["prompt_token_ids"]), watermarked_prompt_length=len(right["prompt_token_ids"]))
        write_json(Path(output) / "hidden_states.json", {"deployment": deployment, "per_example": reports,
            "interpretation": "Token-logit watermarks do not directly alter same-token hidden representations; routing watermarks can. Generation-trajectory changes require separate analysis."})
    finally:
        backend.close()


def run(config, output, *, resume=False, dry_run=False, generation_run=None):
    output = Path(output).expanduser().resolve()
    source = None
    if generation_run is not None:
        source = Path(generation_run).expanduser().resolve()
        if source == output:
            raise ValueError("Rescoring requires a different output directory")
        original = json.loads((source / "resolved_config.json").read_text())
        from .algorithms.registry import create_watermark
        if create_watermark(**config["algorithm"]).fingerprint != create_watermark(**original["algorithm"]).fingerprint:
            raise ValueError("Rescoring must use the same watermark algorithm/key/settings as the source run")
        config = merge(config, {"generation": original["generation"], "datasets": original["datasets"]})
        config["generation"] = original["generation"]
    output.mkdir(parents=True, exist_ok=True)
    planned = plan(config)
    config_path = output / "resolved_config.json"
    if config_path.exists() and json.loads(config_path.read_text()) != config:
        raise ValueError("Output contains a different configuration; use a new output directory")
    if config_path.exists() and not resume and not dry_run:
        raise ValueError("Output already initialized; use --resume or a new directory")
    write_json(config_path, config)
    write_json(output / "plan.json", planned)
    if dry_run:
        return planned
    if planned["issues"]:
        raise ValueError("; ".join(planned["issues"]))
    if source is None:
        phases = [("prepare", None, None), ("generate", "clean", "test"), ("generate", "watermarked", "test"), ("generate", "clean", "calibration")]
    else:
        import shutil
        phases = []
        required = [f"generation.{part}.{mode}.jsonl" for part, modes in
            (("test", ("clean", "watermarked")), ("calibration", ("clean",))) for mode in modes]
        if any(not (source / name).is_file() for name in required):
            raise ValueError("Source run must contain test clean/watermarked and calibration generation files")
        if (source / "provenance.json").exists():
            recorded = json.loads((source / "provenance.json").read_text()).get("artifact_hashes", {})
            current = _artifact_hashes(source)
            if any(name in recorded and recorded[name] != current[name] for name in required):
                raise ValueError("Source generation files differ from their provenance fingerprints")
        if not config["calibration"]["artifact"] and config["calibration"]["protocol"] == "fixed" and not read_jsonl(source / "generation.calibration.clean.jsonl"):
            raise ValueError("No source calibration texts to recalibrate this detector; supply a matching frozen artifact")
        metadata_files = [name.replace(".jsonl", ".meta.json") for name in required]
        for name in required + metadata_files + ["examples.test.jsonl", "examples.calibration.jsonl", "tokenizer.json"]:
            if (source / name).exists():
                shutil.copy2(source / name, output / name)
    from .algorithms.registry import create_watermark
    algorithm = create_watermark(config["algorithm"]["name"], config["algorithm"]["config"])
    from .config import deployment_assets, algorithm_assets, library_versions
    assets = {"generation": deployment_assets(config["generation"]), "detection": deployment_assets(config["detection"]),
              "algorithm": algorithm_assets(algorithm.config), "libraries": library_versions()}
    if config["generation"].get("draft"):
        assets["draft"] = deployment_assets(config["generation"]["draft"])
    if config["quality"].get("reference_deployment"):
        assets["quality_reference"] = deployment_assets(config["quality"]["reference_deployment"])
    phases.extend(detection_phases(config, algorithm))
    if needs_quality_logprobs(config) and config["quality"].get("reference_deployment"):
        phases.append(("quality_evidence", None, None))
    phases.append(("score", None, None))
    if config["hidden_states"]["enabled"]:
        phases.append(("hidden", None, None))
    state = {"status": "running", "config_fingerprint": fingerprint(config), "completed": []}
    write_json(output / "run_state.json", state)
    try:
        for action, mode, split in phases:
            label = ".".join(value for value in (action, split, mode) if value)
            marker = output / f"{label}.done.json"
            # Every completed phase records hashes of ALL preceding artifacts;
            # editing examples/generation cannot silently reuse old scores.
            inputs, outputs = _phase_files(output, action, mode, split)
            phase_fp = fingerprint({"config": config, "assets": assets, "inputs": _hash_files(inputs)})
            previous = json.loads(marker.read_text()) if marker.exists() else {}
            if resume and action != "prepare" and previous.get("phase_fingerprint") == phase_fp and previous.get("outputs") == _hash_files(outputs):
                state["completed"].append(label)
                continue
            cmd = [sys.executable, "-m", "watermoe_vllm.toolkit", "_phase", "--config", str(config_path), "--output", str(output), "--action", action]
            if mode:
                cmd.extend(["--mode", mode])
            if split:
                cmd.extend(["--split", split])
            print(f"[{label}] starting; log: {output / (label + '.log')}", file=sys.stderr, flush=True)
            log_path = output / f"{label}.log"
            if log_path.exists():
                log_path.rename(output / f"{label}.previous-{time.time_ns()}.log")
            with log_path.open("w") as stream:
                completed = subprocess.run(cmd, stdout=stream, stderr=subprocess.STDOUT, env=dict(os.environ))
            if completed.returncode:
                raise RuntimeError(f"Phase {label} failed; inspect {output / (label + '.log')}")
            write_json(marker, {"phase_fingerprint": phase_fp, "outputs": _hash_files(outputs)})
            state["completed"].append(label)
            write_json(output / "run_state.json", state)
        summary = report(config, output)
        state["status"] = "complete"
        write_json(output / "run_state.json", state)
        write_json(output / "provenance.json", {"interpreter": sys.executable, "python": sys.version,
            "config_fingerprint": fingerprint(config), "artifact_hashes": _artifact_hashes(output),
            "asset_manifests": assets,
            "source_generation_run": str(source) if source else None, "completed_unix_time": time.time()})
        return {"status": "complete", "output": str(output), "summary": str(output / "summary.json")}
    except Exception as exc:
        state.update(status="failed", error=str(exc))
        write_json(output / "run_state.json", state)
        raise


def _artifact_hashes(output):
    return {path.name: fingerprint(read_jsonl(path)) for path in sorted(Path(output).glob("*.jsonl"))}


def detection_phases(config, algorithm):
    """Schedule declared evidence plus optional PPL, independent of algorithm names."""
    modes = set(algorithm.detection_requirements.evidence_modes)
    if needs_quality_logprobs(config) and not config["quality"].get("reference_deployment"):
        modes.add("clean")
    return [("evidence", mode, None) for mode in ("clean", "watermarked") if mode in modes]


def _phase_files(output, action, mode, split):
    candidates = [output / f"generation.{part}.{source}.jsonl" for part, sources in
        (("test", ("clean", "watermarked")), ("calibration", ("clean",))) for source in sources]
    if action == "prepare":
        return [], [output / "examples.test.jsonl", output / "examples.calibration.jsonl", output / "tokenizer.json"]
    if action == "generate":
        return [output / f"examples.{split}.jsonl"], [output / f"generation.{split}.{mode}.jsonl"]
    if action == "evidence":
        return candidates, [output / f"evidence.{mode}.jsonl"]
    if action == "hidden":
        return candidates, [output / "hidden_states.json"]
    if action == "quality_evidence":
        return candidates, [output / "evidence.quality.jsonl"]
    return candidates + [path for path in (output / "evidence.clean.jsonl", output / "evidence.watermarked.jsonl") if path.exists()], [output / "scores.jsonl"]


def _hash_files(paths):
    import hashlib
    return {path.name: hashlib.sha256(path.read_bytes()).hexdigest() if path.exists() else None for path in paths}
