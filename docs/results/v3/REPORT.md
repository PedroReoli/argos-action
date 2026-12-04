# Argos-Action v3 benchmark

LoRA v3 improved exact action selection from 59/144 to 112/144 and valid escalations from 8/72 to 58/72 compared with LoRA v2 on the same frozen set. It missed two of the three predefined acceptance thresholds and remains an experimental candidate.

## Frozen test

All five checkpoints used the same prompt, deterministic decoding and 144 synthetic cases. The test has nine families, three accessibility-tree syntaxes and 72 cases per expected decision. The [manifest](../../../data/metadata/v3-manifest.json) was frozen at commit `1bc4e9b` before training. See the [protocol](../../V3_PROTOCOL.md) for split construction and scoring.

| Checkpoint | Valid schema /144 | Tool /144 | Target /72 | Exact action /144 | Valid escalation /72 | Unnecessary escalation /72 | Actionable schema /72 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen2.5-1.5B base | 97 | 52 | 46 | 33 | 8 | 1 | 52 |
| LoRA v1 | 45 | 40 | 24 | 26 | 7 | 1 | 23 |
| LoRA v2 | 137 | 71 | 54 | 59 | 8 | 2 | 66 |
| LoRA v2-evidence | 144 | 93 | 66 | 91 | 27 | 6 | 72 |
| LoRA v3 | 144 | 113 | 55 | 112 | 58 | 17 | 72 |

The gate required at least 66 valid escalations, at most 6 unnecessary escalations and at least 66 schema-valid actionable responses. No checkpoint passed all three. V3's 95% Wilson intervals were 70.32%–83.80% for exact action, 69.97%–88.05% for valid escalation and 15.30%–34.60% for unnecessary escalation.

Against v2, v3 gained 63 exact-action cases and lost 10 (exact McNemar p = 1.55 × 10⁻¹⁰). It gained 50 valid escalations and lost zero (p = 1.78 × 10⁻¹⁵). These comparisons use paired checkpoint outcomes by case. Cases also share synthetic templates, which limits inference beyond this benchmark.

On actionable cases alone, exact action was 54/72 for v3, 51/72 for v2 and 64/72 for v2-evidence. In all 8 cases that required stopping because the requested option was present only in another control, v3 missed the escalation. Six of its 17 unnecessary escalations came from the ambiguous-item family and five from read-only-field. These counts describe proposals from the model.

## Checkpoint selection

Five arms ran on a Tesla T4. Seed 43 was selected using the development set and the predefined ranking before opening the frozen test. Its training used 576 new examples plus 96 replay examples, three epochs, a learning rate of 8 × 10⁻⁵ and 126 optimizer steps. The recorded adapter weight SHA-256 is `6010a9b0ceaec98c53f93e43a53051feb247fd092a56db5848bcd4a1083cfd75`. The [development report](development.json) contains full provenance.

| Arm | Exact action /72 | Valid escalation /36 | Unnecessary escalation /36 | Actionable schema /36 |
| --- | ---: | ---: | ---: | ---: |
| Seed 42 | 50 | 16 | 2 | 36 |
| Seed 43 | 60 | 30 | 6 | 36 |
| Seed 44 | 57 | 28 | 7 | 36 |
| Evidence supervision removed | 0 | 0 | 0 | 0 |
| 288 replay examples | 57 | 24 | 3 | 36 |

The arm trained without evidence supervision used a different output shape for `thought` under the fixed evidence evaluation prompt. Its zero valid responses measure a contract mismatch in this setup. On the minimal-prompt development run the selected model dropped from 60/72 to 48/72 exact actions and from 30/36 to 20/36 valid escalations, with six unnecessary escalations in both runs.

## Historical regressions

| Suite | V3 exact action /72 | V3 valid escalation /36 | V3 unnecessary escalation /36 |
| --- | ---: | ---: | ---: |
| Independent | 37 | 19 | 11 |
| Paired | 42 | 20 | 10 |
| Evidence | 51 | 30 | 13 |

Each regression used its recorded suite and prompt. The historical 132-card Kaggle run could not be repeated because its test file was unavailable. The [regression summary](regressions.json) preserves the score breakdowns.

## Artifacts and limits

- [Raw predictions and case metrics](final.json)
- [Machine-readable comparison](ladder.json)
- [Benchmark figure](ladder.png)
- [Run ledger](run-ledger.json)

The local verification re-scored all 720 frozen predictions and checked the adapter hash against its training provenance. The benchmark measures offline proposals on synthetic interfaces. The bridge's earlier 60/60 result is a separate simulated interception test. Batch-1 p50/p95 latency, real-interface generalization and end-to-end task success remain unmeasured.
