#!/usr/bin/env python3
"""Prepare a reproducible APPS test subset and pinned upstream evaluator.

Streams the official test JSONL, without downloading model tensors or the APPS
training set. Selects the first N problems with tests whose COMPLETE prompts
fit the configured budget; the selected IDs and skipped counts are recorded.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import sys
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from watermoe_vllm.data import _example
from watermoe_vllm.io import write_json, write_jsonl

EVALUATOR_COMMIT = "362aedc3c71cd7d9bd2fc96a6c80e11dbc38c7a5"
DATASET_COMMIT = "21e74ddf8de1a21436da12e3e653065c5213e9d1"


def fetch(url):
    return urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "WaterMoE-APPS-setup"}), timeout=60)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="Local model/tokenizer used to filter prompt lengths")
    parser.add_argument("--limit", type=int, default=200)
    parser.add_argument("--max-prompt-tokens", type=int, default=2047)
    parser.add_argument("--endpoint", default="https://huggingface.co")
    args = parser.parse_args()
    if args.limit < 1 or args.max_prompt_tokens < 1:
        parser.error("limit and max-prompt-tokens must be positive")
    vendor = ROOT / "watermoe_vllm/_vendor/apps"
    vendor.mkdir(parents=True, exist_ok=True)
    files = []
    for name, source in [("testing_util.py", "eval/testing_util.py"), ("LICENSE", "LICENSE")]:
        url = f"https://raw.githubusercontent.com/hendrycks/apps/{EVALUATOR_COMMIT}/{source}"
        with fetch(url) as stream:
            data = stream.read()
        if name.endswith(".py"):
            compile(data, name, "exec")
        (vendor / name).write_bytes(data)
        files.append({"path": name, "source_url": url, "sha256": hashlib.sha256(data).hexdigest()})
    write_json(vendor / "manifest.json", {"commit": EVALUATOR_COMMIT, "files": files,
        "runtime_adapter": "stdlib ModuleType+exec for pyext.RuntimeModule.from_string; upstream source unchanged"})
    from watermoe_vllm.deepseek_tokenizer import PROTOCOL, load_deepseek_tokenizer
    tokenizer = load_deepseek_tokenizer(args.model)
    url = f"{args.endpoint.rstrip('/')}/datasets/codeparrot/apps/resolve/{DATASET_COMMIT}/test.jsonl"
    selected, skipped = [], {"missing_tests": 0, "prompt_too_long": 0}
    with fetch(url) as stream:
        for index, line in enumerate(stream):
            row = json.loads(line)
            tests = row.get("input_output")
            tests = json.loads(tests) if isinstance(tests, str) and tests.strip() else tests
            if not isinstance(tests, dict) or not tests.get("inputs") or len(tests["inputs"]) != len(tests.get("outputs", [])):
                skipped["missing_tests"] += 1
                continue
            # Keep reference solutions out of both the prompt and export.
            record = {key: row.get(key) for key in ("problem_id", "question", "starter_code", "difficulty")}
            problem_id = row.get("problem_id", row.get("id", index))
            record.update(problem_id=problem_id, _id=f"apps-test-{problem_id}", input_output=tests,
                          source_split="test", source_index=index)
            example = _example("apps", record, index, Path("official_APPS_test.jsonl"))
            tokens = tokenizer.apply_chat_template([{"role": "user", "content": example.prompt}],
                                                   tokenize=True, add_generation_prompt=True, return_dict=False)
            if len(tokens) > args.max_prompt_tokens:
                skipped["prompt_too_long"] += 1
                continue
            selected.append(record)
            if len(selected) >= args.limit:
                break
    if len(selected) != args.limit:
        raise RuntimeError(f"Only {len(selected)} eligible APPS test problems; requested {args.limit}")
    destination = ROOT / "data/apps/test.jsonl"
    write_jsonl(destination, selected)
    tokenizer_fingerprints = {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                              for p in Path(args.model).glob("tokenizer*") if p.is_file()}
    write_json(destination.with_suffix(".manifest.json"), {
        "source": url, "dataset_commit": DATASET_COMMIT, "split": "test", "count": len(selected),
        "selected_problem_ids": [row["problem_id"] for row in selected], "skipped": skipped,
        "selection": "first N test problems with nonempty tests and complete prompt within budget",
        "max_prompt_tokens": args.max_prompt_tokens, "tokenizer_files_sha256": tokenizer_fingerprints,
        "tokenizer_protocol": PROTOCOL,
        "export_sha256": hashlib.sha256(destination.read_bytes()).hexdigest()})
    print(json.dumps({"output": str(destination), "problems": len(selected), "skipped": skipped}, indent=2))


if __name__ == "__main__":
    main()
