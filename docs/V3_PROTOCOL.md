# Argos v3 protocol

The research question is whether a rank-16 LoRA on Qwen2.5-1.5B can verify UI preconditions before proposing a single action. The base revision is `989aa7980e4cf806f80c7fef2b1adb7bc71aa306`. The v1 root revision is `9081fe3515633af960d8a225f74c5c9c3ce9e7a1`. The v2 and v2-evidence artifacts are read from Hub revision `8da7b8402ac6963b46eb8a7d26068ffce4bf1173` and verified against their published adapter digests.

## Frozen data and criteria

| Split | Cases | Required escalations | Families |
| --- | ---: | ---: | ---: |
| Synthetic training | 576 | 288 | 9 |
| Development | 72 | 36 | 9 |
| Final | 144 | 72 | 9 |

Each pair holds the objective constant and changes a UI precondition. Pairs include similarly named controls, scope resolved by parent group, option present in the wrong selector, stale selection, absent input and read-only input. The dataset uses JSON Lines, UIA text and bracketed role syntax. Each split uses different domains and a different tree hierarchy. The normalizer ignores names and IDs while retaining roles, hierarchy, properties and option counts. The audit passed against 2,696 prior inputs and the v3 train and dev splits. There are 18 normalized tree shapes per split. Shared scenario families and scripted layout differences limit evidence of generalization.

The [manifest](../data/metadata/v3-manifest.json) was committed in `1bc4e9b` before training. It records seeds, the census and the final hash `745b8e5704b3ca159a5644dddb1e5259b868f81c2d82aab1be70bd32d23eee9f`. The thresholds on the final split are at least 66/72 valid escalations, at most 6/72 unnecessary escalations, and at least 66/72 schema-valid actionable responses. Invalid outputs in stop cases count as escalation misses. Action exactness, target correctness and evidence accuracy are separate measurements.

## Reproduction

The CUDA notebook pins dependencies, verifies the v2 data, and runs the files from a local commit without needing a remote branch. The hosted runtime supplies PyTorch. The training and test provenance record its version and hardware.

```bash
python build_argos_v3_colab.py --revision HEAD
python -m unittest discover -s tests -v
python evaluate_argos.py
python argos_mcp_bridge.py
python report_v3.py --output docs/results/v3
```

On a provisioned CUDA environment with the original dataset files and pinned versions:

```bash
python run_v3_experiments.py --commit "$(git rev-parse HEAD)" --output /path/to/new-run
```

The runner first regenerates the v2 inference baseline on independent-72. Baseline drift is recorded and stops training for investigation. The default experiment measures the v2 and v2-evidence references on development, trains seeds 42/43/44, and includes one ablation without evidence and one with 288 replay rows. Default training is rank 16, alpha 32, assistant-only loss, NF4, three epochs, a learning rate of 8e-5 and a batch of four with accumulation of four. `--grid` adds two learning rates, and `--full` adds the full retrain from Base. Each arm keeps a log, local provenance and its exit status. Development ranking uses the gate, total shortfall, exact actions and false escalations in that order. Only the selected model proceeds to the frozen final evaluation alongside the four references.

Latency is optional in the same runner. `--latency` performs three warmups per checkpoint and 20 batch-one repetitions per final case. That is 14,400 measured requests across the five checkpoints, in addition to the scoring pass. The generation timer excludes tokenization and includes CUDA synchronization. The report records generated tokens per request. Unmeasured latency is `null` in the ladder. The plot only uses measured values.

The optional [host precondition check](../argos_v3_preconditions.py) uses a trusted structured snapshot, a version token and optional required scope. Its unit tests cover blocked choices in the wrong selector and stale snapshots. It is independent of neural inference and does not dispatch actions. Its effect on real end-to-end tasks remains unmeasured.

## Evidence available today

The [historical baseline ladder](results/v3/baseline_ladder.json) recomputes scores from the saved v2 runs. The [fresh T4 rerun](results/v3/baseline-rerun-colab.json) independently reproduces every aggregate metric in that ladder. The re-run reproduces schema counts of 15/72, 42/72 and 72/72, with 0/36, 0/36 and 6/36 valid escalations for Base, LoRA v1 and LoRA v2, respectively. The [error analysis](results/v3/v3-error-analysis.md) lists the 30 missed v2 escalations and the six scoped toggles by case ID.

The [completed T4 run](results/v3/REPORT.md) records five training arms, three historical regression runs and the final five-model comparison. The selected candidate missed two of three final thresholds. The historical 132-card Kaggle file could not be recovered. The [v3-pro timing run](results/v3/latency.json) separately measured three checkpoints on 50 cases each using T4, NF4 and batch size 1. The original five-checkpoint latency protocol described above was not run. Real-interface generalization and end-to-end task success remain unmeasured.
