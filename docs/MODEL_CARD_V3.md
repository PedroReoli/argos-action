---
language: en
license: apache-2.0
base_model: Qwen/Qwen2.5-1.5B-Instruct
library_name: peft
---

# Argos-Action v3 experiment

Release draft for the experimental `experiments/v3` path in the existing `pedroreoli/argos-action-1.5b` repository. The trained candidate and measured report were verified locally. Hub publication is pending.

The v3 experiment studies whether a compact model can distinguish an actionable UI goal from a missing, ambiguous, out-of-scope, stale, disabled, read-only or option-mismatched target. Its output is a proposed action. The neural evaluation is offline and does not dispatch UI calls.

## Lineage

- The root adapter is LoRA v1, evaluated on 132 historical cards and on the later independent-72 suite.
- `experiments/v2` holds the original full v2 training run. It scored 35/72 exact actions and 6/36 valid escalations on independent-72.
- `experiments/v2-evidence` holds the continuation that reached 25/36 valid escalations and 10/36 unnecessary escalations on its own test.
- `experiments/v3` is reserved for the selected v3 candidate with its adapter, verified digests and measured report.

## Final evaluation

On the frozen 144-case suite, seed 43 reached 144/144 schema-valid responses, 113/144 correct tools, 55/72 correct targets and 112/144 exact actions. The candidate failed the gate with 58/72 valid escalations (minimum 66) and 17/72 unnecessary escalations (maximum 6), while 72/72 actionable responses satisfied the schema (minimum 66). See the [benchmark report](results/v3/REPORT.md) for the adapter SHA-256, training recipe, Wilson intervals and paired comparison. Batch-1 p50/p95 latency was unmeasured.

The bridge's 60/60 result measures simulated interception. This dataset is synthetic and shares scenario archetypes within each split. The benchmark does not establish task success in a real application. [Protocol and reproduction](V3_PROTOCOL.md)
