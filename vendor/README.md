# Pinned evaluation sources

## APPS evaluator

The pinned APPS source, license and SHA256 manifest live only in
`watermoe_vllm/_vendor/apps/`. They are included in wheel installations, so the
checker works outside a checkout. `scripts/setup_apps.py` refreshes that copy;
See `docs/toolkit/EVALUATION_RELIABILITY.md` for the comparison policy.

## IFEval evaluator

`instruction_following_eval/` contains the unmodified evaluation implementation
from Google Research, pinned to commit
`e6890f85757dd84e27ca6df2dd30651dafad28e0`. The only generated Python file is the
package's `__init__.py`. Upstream copyright notices and the Apache 2.0 license
are preserved. `ifeval_manifest.json` records each source URL and SHA-256 hash.

Recreate or verify this installation with the Python interpreter used to run
evaluation:

```bash
python scripts/setup_ifeval.py --install-deps
python scripts/setup_ifeval.py --verify-only
```

Missing Python dependencies are installed into `site-packages/`; Punkt resources
are stored in `nltk_data/`. Existing environment packages can be reused; their
actual versions are recorded locally in `ifeval_environment.json`. These installed
dependencies, resources and reports are ignored by Git. The runtime activates
these paths, including when NLTK was imported earlier. Language detection uses
`langdetect.DetectorFactory.seed = 0` for repeatability.
