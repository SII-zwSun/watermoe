# Toolkit source attribution

Original project contributions are licensed under the MIT License in `LICENSE`.
Third-party and adapted components retain their upstream licenses and notices.
The WaterMoE implementation is attributed in `NOTICE`.

* KGW, EXP-Gumbel, EWD, SynthID, MorphMark and SemStamp were ported with reference
  to the user's `SmartWater-main/watermark` implementations, derived from
  [THU-BPM/MarkLLM](https://github.com/THU-BPM/MarkLLM), Copyright 2024 THU-BPM
  MarkLLM, Apache License 2.0. Algorithm files document intentional port changes.
* ReasonMark adapts the Apache-2.0 implementation in
  [Lix0101/ReasonMark](https://github.com/Lix0101/ReasonMark).
* PMark is an independent implementation of the semantic channel construction,
  reviewed against the user's local `PMark/utils/{sample,detect,rand}.py` and
  [PMark paper](https://arxiv.org/abs/2509.21057). Local PMark files were not copied
  into this repository.
* The speculative coupling rules are independently implemented from the paper
  and [hwq0726/watermark-tradeoff](https://github.com/hwq0726/watermark-tradeoff),
  inspected commit `7f82df1596ebb4bdd9b28dea043a50e7fbd7535a`. Its repository did
  not expose a root license during inspection; no upstream source is vendored.
* ROUGE uses Google's `rouge-score`; IFEval/APPS preserve existing pinned vendor
  provenance and upstream notices. See `vendor/README.md` and manifests.

Full Apache-2.0 license text for adapted components is in
`LICENSES/Apache-2.0.txt`. Third-party models, datasets and evaluation fixtures
remain subject to their respective providers' terms; they are not distributed
as part of the toolkit. The MIT license does not replace the licenses of third-party components.
