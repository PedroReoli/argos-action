---
language: en
license: apache-2.0
base_model: Qwen/Qwen2.5-1.5B-Instruct
library_name: peft
---

# Argos-Action v3 experiment

Draft card for `experiments/v3` in the existing `pedroreoli/argos-action-1.5b` repository. The model weights and final evaluation are pending a completed GPU run.

The v3 experiment studies whether a compact model can distinguish an actionable UI goal from a missing, ambiguous, out-of-scope, stale, disabled, read-only or option-mismatched target. Its output is a proposed action. The neural evaluation is offline and does not dispatch UI calls.

## Lineage

- The root adapter is LoRA v1, evaluated on 132 historical cards and on the later independent-72 suite.
- `experiments/v2` holds the original full v2 training run. It scored 35/72 exact actions and 6/36 valid escalations on independent-72.
- `experiments/v2-evidence` holds the continuation that reached 25/36 valid escalations and 10/36 unnecessary escalations on its own test.
- `experiments/v3` is reserved for the selected v3 candidate with its adapter, verified digests and measured report.

## Final evaluation

Report the frozen `ladder.json` once measured. The gate requires 66/72 valid escalations, at most 6/72 unnecessary escalations and 66/72 or more schema-valid actionable responses. Include tool, target, exact action, Wilson intervals, McNemar v2 versus v3, and measured p50/p95 latency. Use the training provenance to identify the selected seed and recipe.

The bridge's 60/60 result measures simulated interception. This dataset is synthetic and shares scenario archetypes within each split. The benchmark does not establish task success in a real application. [Protocol and reproduction](V3_PROTOCOL.md)
