---
language: en
license: apache-2.0
base_model: Qwen/Qwen2.5-1.5B-Instruct
library_name: peft
---

# Argos-Action v3 experiment

**Experimental candidate. It failed the preregistered acceptance criterion.** The v3 adapter is packaged for the `v3-candidate` revision of the existing `pedroreoli/argos-action-1.5b` repository.

The v3 experiment studies whether a compact model can distinguish an actionable UI goal from a missing, ambiguous, out-of-scope, stale, disabled, read-only or option-mismatched target. Its output is a proposed action. The neural evaluation is offline and does not dispatch UI calls.

## Lineage

- The root adapter is LoRA v1, evaluated on 132 historical cards and on the later independent-72 suite.
- `experiments/v2` holds the original full v2 training run. It scored 35/72 exact actions and 6/36 valid escalations on independent-72.
- `experiments/v2-evidence` holds the continuation that reached 25/36 valid escalations and 10/36 unnecessary escalations on its own test.
- The branch `v3-candidate` contains the selected seed 43 adapter at its root. Load the adapter with `revision='v3-candidate'` and use the Qwen2.5 base revision `989aa7980e4cf806f80c7fef2b1adb7bc71aa306`.

## Final evaluation

Each cell gives a count and a 95% Wilson interval in percent. All checkpoints used the same prompt on the frozen synthetic suite.

| Checkpoint | Valid schema | Exact decision | Correct escalation | Unnecessary escalation | Actionable schema |
| --- | ---: | ---: | ---: | ---: | ---: |
| base | 97/144 [59.34–74.48] | 33/144 [16.81–30.43] | 8/72 [5.74–20.42] | 1/72 [0.25–7.46] | 52/72 [60.95–81.24] |
| v1 | 45/144 [24.25–39.22] | 26/144 [12.63–25.14] | 7/72 [4.79–18.74] | 1/72 [0.25–7.46] | 23/72 [22.33–43.39] |
| v2 | 137/144 [90.31–97.63] | 59/144 [33.28–49.14] | 8/72 [5.74–20.42] | 2/72 [0.77–9.57] | 66/72 [82.99–96.12] |
| v2-evidence | 144/144 [97.40–100.00] | 91/144 [55.07–70.63] | 27/72 [27.22–49.05] | 6/72 [3.88–17.01] | 72/72 [94.93–100.00] |
| v3 | 144/144 [97.40–100.00] | 112/144 [70.32–83.80] | 58/72 [69.97–88.05] | 17/72 [15.30–34.60] | 72/72 [94.93–100.00] |

The gate required at least 66 correct escalations, at most 6 unnecessary escalations and at least 66 schema-valid actionable responses, each out of 72. The v3 met the schema threshold and failed the two escalation thresholds.

Frozen suite SHA-256: `745b8e5704b3ca159a5644dddb1e5259b868f81c2d82aab1be70bd32d23eee9f`.

Adapter weight SHA-256: `6010a9b0ceaec98c53f93e43a53051feb247fd092a56db5848bcd4a1083cfd75`.

See the [benchmark report](results/v3/REPORT.md) for the paired comparisons, error analysis and measurement scope.

The v3-pro report separately measured the same seed 43 adapter on a Tesla T4 with NF4 weights and batch size 1. Across 50 requests, generation took 5.67 s at p50 and 6.24 s at p95. First-token latency was 161.2 ms at p50 and 184.2 ms at p95. The experimental status and the frozen acceptance outcome remain the same. [Raw latency measurements](results/v3/latency.json)

The bridge's 60/60 result measures simulated interception. This dataset is synthetic and shares scenario archetypes within each split. The benchmark does not establish task success in a real application. [Protocol and reproduction](V3_PROTOCOL.md)
