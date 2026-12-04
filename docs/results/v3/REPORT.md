# Argos-Action v3 benchmark

LoRA v3 improved exact action selection from 59/144 to 112/144 and valid escalations from 8/72 to 58/72 compared with LoRA v2 on the same frozen set. It missed two of the three predefined acceptance thresholds and remains an experimental candidate.

## Frozen test

All five checkpoints used the same prompt, deterministic decoding and 144 synthetic cases. The test has nine families, three accessibility-tree syntaxes and 72 cases per expected decision. The [manifest](../../../data/metadata/v3-manifest.json) was frozen at commit `1bc4e9b` before training. See the [protocol](../../V3_PROTOCOL.md) for split construction and scoring.

All 720 predictions were re-scored from their saved raw JSON strings with the original evaluator. Each cell gives the count and the 95% Wilson interval in percent. See the [audited values](audit.json).

| Checkpoint | Valid schema | Correct tool | Correct target | Exact decision |
| --- | ---: | ---: | ---: | ---: |
| Qwen2.5-1.5B base | 97/144 [59.34–74.48] | 52/144 [28.72–44.22] | 46/72 [52.35–74.02] | 33/144 [16.81–30.43] |
| LoRA v1 | 45/144 [24.25–39.22] | 40/144 [21.11–35.60] | 24/72 [23.53–44.82] | 26/144 [12.63–25.14] |
| LoRA v2 | 137/144 [90.31–97.63] | 71/144 [41.26–57.38] | 54/72 [63.91–83.56] | 59/144 [33.28–49.14] |
| LoRA v2-evidence | 144/144 [97.40–100.00] | 93/144 [56.49–71.92] | 66/72 [82.99–96.12] | 91/144 [55.07–70.63] |
| LoRA v3 | 144/144 [97.40–100.00] | 113/144 [71.07–84.40] | 55/72 [65.40–84.70] | 112/144 [70.32–83.80] |
| V3 + verifier (replay) | 144/144 [97.40–100.00] | 125/144 [80.31–91.39] | 55/72 [65.40–84.70] | 124/144 [79.52–90.83] |

| Checkpoint | Correct escalation | Unnecessary escalation | Actionable schema | Exact decision when actionable |
| --- | ---: | ---: | ---: | ---: |
| Qwen2.5-1.5B base | 8/72 [5.74–20.42] | 1/72 [0.25–7.46] | 52/72 [60.95–81.24] | 25/72 [24.75–46.24] |
| LoRA v1 | 7/72 [4.79–18.74] | 1/72 [0.25–7.46] | 23/72 [22.33–43.39] | 19/72 [17.59–37.58] |
| LoRA v2 | 8/72 [5.74–20.42] | 2/72 [0.77–9.57] | 66/72 [82.99–96.12] | 51/72 [59.49–80.06] |
| LoRA v2-evidence | 27/72 [27.22–49.05] | 6/72 [3.88–17.01] | 72/72 [94.93–100.00] | 64/72 [79.58–94.26] |
| LoRA v3 | 58/72 [69.97–88.05] | 17/72 [15.30–34.60] | 72/72 [94.93–100.00] | 54/72 [63.91–83.56] |
| V3 + verifier (replay) | 70/72 [90.43–99.23] | 17/72 [15.30–34.60] | 72/72 [94.93–100.00] | 54/72 [63.91–83.56] |

The gate required at least 66 valid escalations, at most 6 unnecessary escalations and at least 66 schema-valid actionable responses. No checkpoint passed all three.

The [historical independent-72](../argos-v2-colab.json) used 72 different cases and an explicit-contract prompt. LoRA v2 scored 35/72 there and 59/144 on this frozen suite with the evidence prompt. The fractions describe separate evaluations.

LoRA v1 produced a JSON object in 66/144 cases, compared with 143/144 for the base. Most of its 99 schema failures began before schema checks, at JSON parsing. The archived output for `test-0-0-absent-item-act` starts with `thought: Target 'Poppy'` as plain key-value text. In `test-0-0-ambiguous-item-stop`, it starts a JSON object but fails to quote the end of the thought before `tool_call` and omits the required verification predicate. These patterns explain the observed loss of compliance. The experiment does not establish why training changed generation that way.

### Paired McNemar tests

The two-sided exact tests use the same case IDs. Here b counts successes only in the reference and c counts successes only in v3. For the actionable subset, success means avoiding a valid but unnecessary escalation. Shared synthetic templates limit inference beyond the benchmark.

| Comparison | Event | n | b | c | Exact p |
| --- | --- | ---: | ---: | ---: | ---: |
| v2 vs v3 | exact decision | 144 | 10 | 63 | 1.5536e-10 |
| v2 vs v3 | correct escalation | 72 | 0 | 50 | 1.77636e-15 |
| v2 vs v3 | avoids unnecessary escalation | 72 | 15 | 0 | 6.10352e-05 |
| v2-evidence vs v3 | exact decision | 144 | 17 | 38 | 0.0064558 |
| v2-evidence vs v3 | correct escalation | 72 | 2 | 33 | 3.6729e-08 |
| v2-evidence vs v3 | avoids unnecessary escalation | 72 | 15 | 4 | 0.0192108 |

On actionable cases alone, exact decisions were 54/72 for v3, 51/72 for v2 and 64/72 for v2-evidence. Target accuracy fell from 66/72 with v2-evidence to 55/72 with v3. V3 escalated on 15 cases where v2-evidence had selected the correct target: five read-only-field, four ambiguous-item, four absent-item and two missing-edit-field. It gained four correct targets where v2-evidence had escalated: three scoped-toggle and one stale-selection. These transitions identify the immediate cause of the lower target score. The training factor that caused the shift remains unverified. [Case IDs and transitions](audit.json)

## V3 error analysis and verifier replay

The [case analysis](ERROR_ANALYSIS.md) lists all 14 missed and 17 unnecessary escalations by family and syntax. Eight misses came from finding the requested option only in another selector, four from a missing option and two from stale selection.

The separate **V3 + verifier** rows report a replay of all 144 saved proposals. The original model rows retain their original scores. The adapter that builds fixture snapshots treats omitted enabled flags as true, interprets read-only fields and extracts explicit scope and current-selection constraints from the goal. It checks proposals against the same captured snapshot. It reads expected decisions only during scoring. Each verifier halt is treated as a request for human review under a proposed caller policy. This counterfactual replay does not dispatch UI actions.

The verifier caught all 12 unavailable options, including all eight cases with a matching option in another selector. It left two stale-selection misses and all 17 unnecessary escalations. The combined replay meets the recall and schema thresholds and still exceeds the cap on unnecessary escalation. See the [144 replay records](verifier-replay.json).

The observed tradeoff leaves room for a point between v2-evidence and v3. Neither measured checkpoint meets both escalation targets, so an intermediate operating point remains unverified. Calibrating a threshold would require development data and a fresh holdout.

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

## V3-pro generation latency

V3-pro is the reporting milestone for this timing run. It uses the published v3 seed 43 adapter. Base, v2 and v3 each generated one response for the same 50 frozen cases after three per-model warmups. The Tesla T4 ran 4-bit NF4 weights with FP16 compute, batch size 1 and greedy decoding. The synchronized timer brackets generation and records when the first token is appended. It excludes model loading, tokenization and tool dispatch.

| Model | Cases | Generation p50 (s) | Generation p95 (s) | First token p50 (ms) | First token p95 (ms) | Tokens p50 | Tokens p95 | Total tokens |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Base Qwen2.5 | 50 | 5.05 | 6.59 | 79.2 | 97.3 | 102 | 128 | 4769 |
| LoRA v2 | 50 | 10.62 | 12.64 | 160.4 | 184.6 | 107 | 125 | 5409 |
| LoRA v3 | 50 | 5.67 | 6.24 | 161.2 | 184.2 | 56 | 63 | 2823 |

V3 generated fewer tokens than v2 in this run. The elapsed generation time includes that difference in output length, while their median first-token times were similar. The [150 raw measurements](latency.json) preserve the cases, package versions, adapter hashes and per-request values. Quantized latency is a separate measurement. The frozen accuracy results use their original recipe.

## Artifacts and limits

- [Audit of scores, Wilson intervals and paired tests](audit.json)
- [Raw predictions and case metrics](final.json)
- [Machine-readable comparison](ladder.json)
- [Benchmark figure](ladder.png)
- [16:9 interview figure](ladder-interview.png)
- [Escalation trade-off](tradeoff.png)
- [Run ledger](run-ledger.json)

The local verification re-scored all 720 frozen predictions and checked the adapter hash against its training provenance. The benchmark measures offline proposals on synthetic interfaces. The bridge's earlier 60/60 result is a separate simulated interception test. Real-interface generalization and end-to-end task success remain unmeasured.
