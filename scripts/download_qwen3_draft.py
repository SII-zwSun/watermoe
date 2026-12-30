#!/usr/bin/env python3
"""Download the ordinary BF16 Qwen3 draft through HF Mirror and verify token IDs."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import time
from concurrent.futures import ThreadPoolExecutor

REPO = "Qwen/Qwen3-0.6B"
REVISION = "c1899de289a04d12100db370d81485cdf75e47ca"
WEIGHTS_SHA256 = "f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b"
ROOT = Path(__file__).resolve().parents[1]


def mirror_download(output):
    """Mirror redirects can break Hub HEAD metadata; stream verified GETs."""
    import requests
    from huggingface_hub import HfApi
    info = HfApi(endpoint="https://hf-mirror.com").model_info(REPO, revision=REVISION, files_metadata=True)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    files = [f for f in info.siblings if f.rfilename.endswith((".json", ".safetensors")) or f.rfilename == "merges.txt"]

    def file_hash(path, item):
        algo = hashlib.sha256() if item.lfs else hashlib.sha1(f"blob {item.size}\0".encode())
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
                algo.update(chunk)
        expected = item.lfs.sha256 if item.lfs else item.blob_id
        return algo.hexdigest() == expected

    def fetch(item):
        dest = output / item.rfilename
        if dest.exists() and dest.stat().st_size == item.size and file_hash(dest, item):
            return
        partial = dest.with_name(dest.name + ".mirror-part")
        for attempt in range(3):
            try:
                offset = partial.stat().st_size if partial.exists() else 0
                if offset != item.size:
                    url = f"https://hf-mirror.com/{REPO}/resolve/{REVISION}/{item.rfilename}"
                    with requests.get(url, headers={"Range": f"bytes={offset}-"} if offset else {},
                                      stream=True, timeout=(30, 120)) as response:
                        response.raise_for_status()
                        append = offset and response.status_code == 206
                        if append and not response.headers.get("Content-Range", "").startswith(f"bytes {offset}-"):
                            raise ValueError("Mirror returned the wrong byte range")
                        with partial.open("ab" if append else "wb") as stream:
                            for chunk in response.iter_content(chunk_size=8 * 1024 * 1024):
                                stream.write(chunk)
                if partial.stat().st_size != item.size or not file_hash(partial, item):
                    partial.unlink(missing_ok=True)
                    raise ValueError(f"Mirror size/checksum mismatch: {item.rfilename}")
                partial.replace(dest)
                print(f"Verified {item.rfilename}: {item.size:,} bytes", flush=True)
                return
            except Exception:
                if attempt == 2:
                    raise
                time.sleep(5 * (attempt + 1))
        raise RuntimeError("Unreachable")
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(fetch, files))


def tokenizer_identity(folder):
    raw = json.loads((Path(folder) / "tokenizer.json").read_text())
    # Compare vocabulary IDs and BPE merges, not chat templates: the draft
    # consumes the target's token IDs and never independently formats prompts.
    relevant = {key: raw.get(key) for key in ("model", "added_tokens", "normalizer", "pre_tokenizer", "decoder")}
    # Tokenizers versions serialize BPE merge pairs either as strings or as
    # two-element arrays; an absent ignore_merges means false in both versions.
    relevant["model"]["ignore_merges"] = relevant["model"].get("ignore_merges", False)
    relevant["model"]["merges"] = [pair.split(" ") if isinstance(pair, str) else pair
                                      for pair in relevant["model"].get("merges", [])]
    return hashlib.sha256(json.dumps(relevant, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def verify(target, draft):
    target, draft = Path(target), Path(draft)
    tc = json.loads((target / "config.json").read_text())
    dc = json.loads((draft / "config.json").read_text())
    if dc.get("model_type") != "qwen3" or dc.get("architectures") != ["Qwen3ForCausalLM"]:
        raise ValueError("Expected the original Qwen3-0.6B dense BF16 draft")
    if tc["vocab_size"] != dc["vocab_size"]:
        raise ValueError("Target and draft output vocabulary sizes differ")
    ti, di = tokenizer_identity(target), tokenizer_identity(draft)
    if ti != di:
        raise ValueError("Target and draft token IDs/BPE definitions differ; unsafe for draft_model speculation")
    weights = draft / "model.safetensors"
    if weights.stat().st_size != 1503300328:
        raise ValueError("Draft checkpoint size differs from the pinned official snapshot")
    checksum = hashlib.sha256()
    with weights.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            checksum.update(chunk)
    if checksum.hexdigest() != WEIGHTS_SHA256:
        raise ValueError("Draft weight SHA256 differs from the pinned official snapshot")
    # Verify the safetensors header without loading 1.5 GB of tensors into RAM.
    with weights.open("rb") as stream:
        size = int.from_bytes(stream.read(8), "little")
        if not 0 < size < 10_000_000:
            raise ValueError("Invalid safetensors header")
        header = json.loads(stream.read(size))
        offsets = [v["data_offsets"][1] for k, v in header.items() if k != "__metadata__"]
        if not offsets or 8 + size + max(offsets) != weights.stat().st_size:
            raise ValueError("Incomplete draft safetensors data")
    return {"repo": REPO, "revision": REVISION, "endpoint": "https://hf-mirror.com",
            "draft": str(draft.resolve()), "target": str(target.resolve()),
            "vocab_size": tc["vocab_size"], "tokenizer_identity": ti,
            "weights_bytes": weights.stat().st_size, "weights_sha256": checksum.hexdigest(), "status": "verified"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", type=Path, default=ROOT.parent / "models/qwen3-30b-a3b-thinking-2507")
    parser.add_argument("--output", type=Path, default=ROOT.parent / "models/Qwen3-0.6B")
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
    os.environ["HF_HUB_DISABLE_XET"] = "1"
    # Avoid concurrent writes when a container bootstrap and an interactive
    # download use the same model directory.
    import fcntl
    args.output.mkdir(parents=True, exist_ok=True)
    lock = (args.output / ".watermoe-download.lock").open("w")
    fcntl.flock(lock, fcntl.LOCK_EX)
    # A completed local download should work without any further network
    # access, including when the job container has no outbound connectivity.
    if not args.verify_only:
        try:
            result = verify(args.target, args.output)
        except (OSError, ValueError, KeyError):
            pass
        else:
            (args.output / "watermoe_draft_manifest.json").write_text(json.dumps(result, indent=2) + "\n")
            print(json.dumps(result, indent=2), flush=True)
            return
    if not args.verify_only:
        from huggingface_hub import snapshot_download
        # Pin a real commit and download only the inference assets. Hub checks
        # ETags and resumes partial downloads; no PyTorch duplicate weights.
        try:
            snapshot_download(REPO, revision=REVISION, local_dir=str(args.output),
                              endpoint="https://hf-mirror.com", max_workers=4,
                              allow_patterns=["*.json", "*.safetensors", "merges.txt", "LICENSE", "README.md"])
        except Exception as exc:
            print(f"Hub download failed ({type(exc).__name__}); using resumable mirror GET + API checksums", flush=True)
            mirror_download(args.output)
    result = verify(args.target, args.output)
    (args.output / "watermoe_draft_manifest.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
