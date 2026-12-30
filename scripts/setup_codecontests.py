#!/usr/bin/env python3
"""Export the pinned official CodeContests test split with original gold tests.

Downloads only when --download is supplied. Never includes human solutions in
the export, truncates tests, or derives expected outputs from reference code.
"""
from __future__ import annotations
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from watermoe_vllm.apps import apps_tests_error
from watermoe_vllm.io import write_json

REVISION = "802411c3010cb00d1b05bad57ca77365a3c699d6"
REMOTE_FILE = "data/test-00000-of-00001-9c49eeff30aacaa8.parquet"
PARQUET_SHA256 = "aa426cbdb202bf8703b658bcb31fd1878ca7cfd33ca07d3b703dc94ca6a2b651"
PARQUET_SIZE = 63077400
COLUMNS = ["name", "description", "public_tests", "private_tests", "generated_tests",
           "source", "cf_contest_id", "cf_index", "time_limit", "memory_limit_bytes",
           "input_file", "output_file"]


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verify_parquet(path):
    size, digest = path.stat().st_size, file_hash(path)
    if size != PARQUET_SIZE or digest != PARQUET_SHA256:
        raise ValueError(f"CodeContests parquet mismatch: expected {PARQUET_SIZE} bytes / {PARQUET_SHA256}; got {size} bytes / {digest}")


def download(destination, endpoint):
    url = f"{endpoint.rstrip('/')}/datasets/deepmind/code_contests/resolve/{REVISION}/{REMOTE_FILE}"
    destination.parent.mkdir(parents=True, exist_ok=True)
    descriptor, name = tempfile.mkstemp(prefix="test-", suffix=".partial", dir=destination.parent)
    temporary = Path(name)
    try:
        request = urllib.request.Request(url, headers={"User-Agent": "WaterMoE-CodeContests-setup", "Cache-Control": "no-cache"})
        with os.fdopen(descriptor, "wb") as output, urllib.request.urlopen(request, timeout=60) as response:
            if response.status != 200:
                raise ValueError(f"Expected a full HTTP 200 download, got {response.status}")
            count = 0
            while block := response.read(1024 * 1024):
                count += len(block)
                if count > PARQUET_SIZE:
                    raise ValueError("Downloaded data exceeds the pinned file size")
                output.write(block)
                if count % (16 * 1024 * 1024) == 0:
                    print(f"Downloaded {count}/{PARQUET_SIZE} bytes", flush=True)
        verify_parquet(temporary)
        os.replace(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)
    return url


def export_record(row, index):
    description = row.get("description")
    if not isinstance(description, str) or not description.strip():
        raise ValueError(f"Test row {index} has no problem description")
    if row.get("input_file") or row.get("output_file"):
        return None, "requires_file_io"
    inputs, outputs, groups = [], [], {}
    for group in ("public_tests", "private_tests", "generated_tests"):
        tests = row.get(group)
        if not isinstance(tests, dict):
            raise ValueError(f"Test row {index}: missing or malformed {group}")
        ins, outs = tests.get("input"), tests.get("output")
        if (not isinstance(ins, list) or not isinstance(outs, list) or len(ins) != len(outs)
                or not all(isinstance(value, str) for value in ins + outs)):
            raise ValueError(f"Test row {index}: malformed {group} input/output pairs")
        groups[group] = len(ins)
        inputs.extend(ins)
        outputs.extend(outs)
    tests = {"inputs": inputs, "outputs": outputs}
    error = apps_tests_error(tests)
    if error:
        return None, "missing_tests"
    name = row.get("name", f"test-{index}")
    prompt = (f"Solve the following competitive programming problem:\n\n{name}\n\n{description}\n\n"
              "Write a Python program that reads stdin and writes stdout. "
              "Return the solution as one Python code block.")
    metadata = {key: row.get(key) for key in COLUMNS if key not in
                ("description", "public_tests", "private_tests", "generated_tests")}
    metadata.update(task_type="code_generation", use_chat_template=True,
        source_dataset="deepmind/code_contests", source_revision=REVISION,
        source_split="test", source_index=index, input_output=tests, test_groups=groups)
    return {"id": f"codecontests-test-{index}", "prompt": prompt,
            "references": [], "metadata": metadata}, None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parquet", type=Path,
        default=ROOT / ".cache/datasets/codecontests" / REVISION / "test.parquet")
    parser.add_argument("--output", type=Path, default=ROOT / "data/codecontests/test.jsonl")
    parser.add_argument("--endpoint", default="https://huggingface.co")
    parser.add_argument("--download", action="store_true")
    args = parser.parse_args()
    path = args.parquet.expanduser().resolve()
    if not path.is_file():
        if not args.download:
            raise FileNotFoundError("Pinned parquet missing; supply --parquet or explicitly use --download")
        download(path, args.endpoint)
    verify_parquet(path)
    import pyarrow.parquet as parquet
    source = parquet.ParquetFile(path)
    if not set(COLUMNS) <= set(source.schema_arrow.names):
        raise ValueError("Pinned parquet has an unexpected schema")
    destination = args.output.expanduser().resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    descriptor, name = tempfile.mkstemp(prefix="test-", suffix=".partial", dir=destination.parent)
    temporary = Path(name)
    skipped, counts, ids, names, rows = Counter(), Counter(), [], [], 0
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as output:
            for batch in source.iter_batches(batch_size=4, columns=COLUMNS):
                for row in batch.to_pylist():
                    record, reason = export_record(row, rows)
                    rows += 1
                    if reason:
                        skipped[reason] += 1
                        continue
                    output.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
                    ids.append(record["id"])
                    names.append(record["metadata"]["name"])
                    counts.update(record["metadata"]["test_groups"])
        if not ids:
            raise ValueError("No eligible CodeContests test problems")
        os.replace(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)
    write_json(destination.with_suffix(".manifest.json"), {
        "source": f"https://huggingface.co/datasets/deepmind/code_contests/resolve/{REVISION}/{REMOTE_FILE}",
        "dataset_revision": REVISION, "split": "test", "parquet_path": str(path),
        "parquet_sha256": PARQUET_SHA256, "source_rows": rows, "exported_rows": len(ids),
        "skipped": dict(skipped), "ids": ids, "names": names, "test_group_counts": dict(counts),
        "selection": "All test problems with original nonempty tests and stdin/stdout I/O; no difficulty or solution filter",
        "solutions_exported": False, "export_sha256": file_hash(destination)})
    print(json.dumps({"output": str(destination), "source_rows": rows, "exported_rows": len(ids),
        "test_group_counts": dict(counts), "skipped": dict(skipped)}, indent=2), flush=True)


if __name__ == "__main__":
    main()
