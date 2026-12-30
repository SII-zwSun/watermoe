"""Standalone native-vLLM generation entry point for speculative watermarks."""
import argparse
import json
import os
from pathlib import Path

from . import METHODS, engine_options


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--draft-model", required=True)
    parser.add_argument("-spec_water_algor", "--spec_water_algor", choices=METHODS, default="iclr26_gumbel")
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--prompt")
    inputs.add_argument("--input", type=Path, help="JSONL: id, prompt (plain completion)")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--num-speculative-tokens", type=int, default=5)
    parser.add_argument("--max-tokens", type=int, default=128)
    parser.add_argument("--min-tokens", type=int, default=0)
    parser.add_argument("--max-model-len", type=int, default=4096)
    parser.add_argument("--temperature", type=float, default=1.)
    parser.add_argument("--top-p", type=float, default=1.)
    parser.add_argument("--top-k", type=int, default=-1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--key", type=int, default=42)
    parser.add_argument("--context-width", type=int, default=4)
    parser.add_argument("--synthid-depth", type=int, default=30)
    args = parser.parse_args(argv)
    if args.num_speculative_tokens < 1 or args.max_tokens < 1:
        parser.error("Token budgets must be positive")
    os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
    if os.environ.get("VLLM_PLUGINS"):
        os.environ["VLLM_PLUGINS"] = ",".join(dict.fromkeys([*os.environ["VLLM_PLUGINS"].split(","), "spec_water"]))
    from importlib.metadata import entry_points
    if not any(ep.name == "spec_water" for ep in entry_points(group="vllm.general_plugins")):
        parser.error("Install with pip install -e . --no-deps to register spawned worker plugins")
    from transformers import AutoTokenizer
    target = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    draft = AutoTokenizer.from_pretrained(args.draft_model, local_files_only=True)
    from ..toolkit.tokenization import tokenizer_identity
    if tokenizer_identity(target) != tokenizer_identity(draft):
        parser.error("Target and draft token-ID vocabularies must match")
    if set(target.get_vocab().values()) != set(range(len(target))):
        parser.error("spec_water currently requires contiguous tokenizer IDs")
    from . import register
    register()
    from vllm import LLM, SamplingParams
    options = engine_options(args.spec_water_algor, key=args.key, context_width=args.context_width,
                             synthid_depth=args.synthid_depth, vocab_size=len(target))
    llm = LLM(model=args.model, max_model_len=args.max_model_len, tensor_parallel_size=1,
              speculative_config={"method": "draft_model", "model": args.draft_model,
                                  "num_speculative_tokens": args.num_speculative_tokens,
                                  "disable_padded_drafter_batch": True}, **options)
    rows = ([{"id": "0", "prompt": args.prompt}] if args.prompt is not None else
            [json.loads(line) for line in args.input.read_text().splitlines() if line.strip()])
    params = SamplingParams(temperature=args.temperature, top_p=args.top_p, top_k=args.top_k,
                            min_tokens=args.min_tokens, max_tokens=args.max_tokens, seed=args.seed)
    responses = llm.generate([row["prompt"] for row in rows], params)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w") as stream:
        for row, response in zip(rows, responses):
            output = response.outputs[0]
            stream.write(json.dumps({**row, "prompt_token_ids": response.prompt_token_ids,
                "generated_token_ids": list(output.token_ids), "text": output.text,
                "spec_water_algor": args.spec_water_algor, "key_expansion": "spec-water-v1"},
                ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
