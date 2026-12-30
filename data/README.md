# Local datasets

Datasets are not distributed with this repository. Put local files at
`$DATASET_ROOT/<dataset>/test.jsonl`, or pass an explicit dataset path.

Canonical JSONL:

```json
{"id":"example-1","prompt":"Question or continuation prefix","references":["Reference answer"],"metadata":{}}
```

Preserve task metadata (numeric answers, code tests, or IFEval instructions) for
quality evaluation. See [data formats](../docs/toolkit/README_REFERENCE.md#数据格式与准备)
and [dataset configurations](../configs/datasets).

Optional preparation, run from the repository root:

```bash
python scripts/setup_apps.py --model "$MODEL" --limit 200 --max-prompt-tokens 8191
python scripts/setup_codecontests.py --download
python scripts/setup_ifeval.py
```

APPS and CodeContests exports go under this directory and are ignored by Git.
Provide C4 and other datasets locally, subject to their respective licenses.
