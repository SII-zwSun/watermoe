#!/usr/bin/env python3
"""Vendor the official IFEval checker at an immutable Google Research commit.

Run with the Python interpreter used for evaluation. Only the IFEval package
files and the upstream license are downloaded, never the full research repo.
Optional Python dependencies and NLTK resources remain inside this project.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import importlib.metadata
import importlib.util
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import urllib.request


ROOT = Path(__file__).resolve().parents[1]
PINNED_COMMIT = "e6890f85757dd84e27ca6df2dd30651dafad28e0"
REPOSITORY = "google-research/google-research"
SOURCE_FILES = (
    "evaluation_lib.py", "evaluation_main.py", "instructions.py",
    "instructions_registry.py", "instructions_util.py", "requirements.txt", "README.md",
)
DEPENDENCIES = {
    "langdetect": "langdetect==1.0.9",
    "immutabledict": "immutabledict==4.2.2",
    "nltk": "nltk==3.9.2",
    "absl": "absl-py==2.3.1",
}


def fetch(url: str) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": "WaterMoE-vLLM-official-IFEval-setup"})
    with urllib.request.urlopen(request, timeout=60) as response:
        return response.read()


def atomic_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".download")
    temporary.write_bytes(data)
    temporary.replace(path)


def verify_sources(vendor: Path, commit: str | None = None) -> dict:
    manifest_path = vendor / "ifeval_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if commit is not None and manifest["commit"] != commit:
        raise ValueError(f"Installed IFEval commit {manifest['commit']} does not match requested {commit}")
    for entry in manifest["files"]:
        path = vendor / entry["path"]
        observed = hashlib.sha256(path.read_bytes()).hexdigest()
        if observed != entry["sha256"]:
            raise ValueError(f"IFEval source hash mismatch: {path}")
    return manifest


def download_sources(vendor: Path, commit: str) -> dict:
    if not re.fullmatch(r"[0-9a-f]{40}", commit):
        raise ValueError("Use a full immutable 40-character Git commit, not a branch or tag")
    entries = []
    downloads = [(f"instruction_following_eval/{name}", f"instruction_following_eval/{name}") for name in SOURCE_FILES]
    downloads.append(("LICENSE", "instruction_following_eval/LICENSE"))
    for source, destination in downloads:
        url = f"https://raw.githubusercontent.com/{REPOSITORY}/{commit}/{source}"
        data = fetch(url)
        if source.endswith(".py"):
            # Syntax-check only; downloaded source is not executed by fetching.
            compile(data, destination, "exec")
        atomic_bytes(vendor / destination, data)
        entries.append({"path": destination, "source_url": url, "sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data)})
    # Upstream uses an implicit namespace package. A local marker makes the
    # vendored package deterministic even beside another checkout on sys.path.
    marker = b'"""Official Google Research IFEval; see LICENSE and ../ifeval_manifest.json."""\n'
    atomic_bytes(vendor / "instruction_following_eval/__init__.py", marker)
    entries.append({"path": "instruction_following_eval/__init__.py", "source_url": None,
                    "sha256": hashlib.sha256(marker).hexdigest(), "bytes": len(marker), "generated": True})
    manifest = {"repository": f"https://github.com/{REPOSITORY}", "commit": commit,
                "license": "Apache-2.0", "files": entries}
    atomic_bytes(vendor / "ifeval_manifest.json", (json.dumps(manifest, indent=2) + "\n").encode())
    return manifest


def activate(vendor: Path) -> None:
    for path in (vendor, vendor / "site-packages"):
        if str(path) not in sys.path:
            sys.path.insert(0, str(path))
    os.environ["NLTK_DATA"] = str(vendor / "nltk_data")
    importlib.invalidate_caches()


def install_dependencies(vendor: Path) -> list[str]:
    activate(vendor)
    missing = [requirement for module, requirement in DEPENDENCIES.items() if importlib.util.find_spec(module) is None]
    if missing:
        subprocess.run([
            sys.executable, "-m", "pip", "install", "--disable-pip-version-check",
            "--no-cache-dir", "--no-warn-script-location", "--target", str(vendor / "site-packages"), *missing,
        ], check=True)
        importlib.invalidate_caches()
    return missing


def ensure_nltk_data(vendor: Path) -> dict:
    import nltk
    destination = vendor / "nltk_data"
    destination.mkdir(parents=True, exist_ok=True)
    if str(destination) not in nltk.data.path:
        nltk.data.path.insert(0, str(destination))
    results = {}
    # punkt_tab is used by NLTK >=3.9; punkt keeps older environments usable.
    for package, resource in (("punkt", "tokenizers/punkt"), ("punkt_tab", "tokenizers/punkt_tab")):
        try:
            nltk.data.find(resource)
            results[package] = "available"
        except LookupError:
            success = nltk.download(package, download_dir=str(destination), quiet=True, raise_on_error=True)
            if not success:
                raise RuntimeError(f"NLTK download failed: {package}")
            results[package] = "downloaded"
    return results


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--vendor-dir", type=Path, default=ROOT / "vendor")
    parser.add_argument("--commit", default=PINNED_COMMIT)
    parser.add_argument("--verify-only", action="store_true", help="Verify pinned source hashes without using the network")
    parser.add_argument("--refresh", action="store_true", help="Download source again even when verified local source exists")
    dependency_options = parser.add_mutually_exclusive_group()
    dependency_options.add_argument("--skip-dependencies", action="store_true")
    dependency_options.add_argument("--install-deps", action="store_true", help="Install missing dependencies into vendor/site-packages (the default)")
    parser.add_argument("--skip-nltk-data", action="store_true")
    args = parser.parse_args(argv)
    vendor = args.vendor_dir.resolve()
    if args.verify_only:
        manifest = verify_sources(vendor, args.commit)
        print(json.dumps({"status": "verified", "commit": manifest["commit"], "files": len(manifest["files"])}))
        return 0
    if (vendor / "ifeval_manifest.json").exists() and not args.refresh:
        manifest = verify_sources(vendor, args.commit)
    else:
        manifest = download_sources(vendor, args.commit)
    activate(vendor)
    installed = [] if args.skip_dependencies else install_dependencies(vendor)
    resources = {} if args.skip_nltk_data else ensure_nltk_data(vendor)
    module = importlib.import_module("instruction_following_eval.evaluation_lib")
    for name in ("InputExample", "test_instruction_following_strict", "test_instruction_following_loose"):
        if not hasattr(module, name):
            raise RuntimeError(f"Official IFEval API missing: {name}")
    distributions = {}
    for distribution in ("langdetect", "immutabledict", "nltk", "absl-py"):
        distributions[distribution] = importlib.metadata.version(distribution)
    result = {"status": "ready", "commit": manifest["commit"], "source_files": len(manifest["files"]),
              "python": sys.executable, "installed_to_vendor": installed,
              "dependencies": distributions, "nltk_resources": resources,
              "module_path": module.__file__}
    atomic_bytes(vendor / "ifeval_environment.json", (json.dumps(result, indent=2) + "\n").encode())
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
