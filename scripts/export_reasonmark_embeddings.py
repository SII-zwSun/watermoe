#!/usr/bin/env python3
"""Export a local checkpoint's input embedding tensor without loading the LLM."""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--tensor-key", default="model.embed_tokens.weight")
    args = parser.parse_args()
    import torch
    from safetensors import safe_open
    index = args.model / "model.safetensors.index.json"
    if index.exists():
        mapping = json.loads(index.read_text())["weight_map"]
        if args.tensor_key not in mapping:
            raise ValueError(f"No {args.tensor_key!r}; choose the checkpoint's input embedding key")
        shard = args.model / mapping[args.tensor_key]
    else:
        shard = args.model / "model.safetensors"
    with safe_open(shard, framework="pt", device="cpu") as stream:
        weight = stream.get_tensor(args.tensor_key)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(weight, args.output)
    print(json.dumps({"output": str(args.output.resolve()), "shape": list(weight.shape),
                      "dtype": str(weight.dtype), "source": str(shard.resolve()), "tensor_key": args.tensor_key}))


if __name__ == "__main__":
    main()
