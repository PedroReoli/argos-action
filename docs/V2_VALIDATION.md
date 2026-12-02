# Argos v2 training and independent evaluation

## Freeze the evaluation suite before training

The suite in [argos_holdout.py](../argos_holdout.py) has 72 synthetic cases, with six examples in each of 12 families. Half require escalation. Half have an actionable target. The test uses only fictitious interfaces and scores recorded model responses offline.

The benchmark checks exact overlap against the 2,000 original rows. The result report includes the suite's SHA-256 and counts by family. The templates are independent of the training generator. The suite still includes related variants and measures behavior on these cases only.

The release diagnostic uses three fixed thresholds on the complete suite:

- At least 33 valid escalations in the 36 escalation cases.
- At most 3 unnecessary valid escalations in the 36 actionable cases.
- At least 33 schema-valid responses in the actionable cases.

An invalid response in an escalation case counts as a miss. The evaluator also reports exact action, tool, target and results by family. A truncated run leaves the gate unset. The gate is a project criterion for this synthetic test.

## Colab T4 route

Select a T4 GPU runtime and confirm that `nvidia-smi` reports a GPU before launching training. Clone the repository into the Colab runtime and run the commands from the checkout. The training script validates the dataset SHA-256 values in `data/metadata/hashes.json` before loading the model.

```bash
python -m pip install transformers==4.56.2 peft==0.17.1 datasets==4.1.1 bitsandbytes==0.48.1 accelerate==1.16.0
python train_argos_lora.py --device cuda --max-minutes 45 --output /content/drive/MyDrive/Argos-v2-experiment/lora-v2
```

Mount your Drive before running this example so the log and checkpoints can survive runtime disconnection. The CUDA recipe uses NF4 base weights, batches of four and four gradient accumulation steps. The trainer writes checkpoints every ten optimizer steps. Each timed segment finishes its current step and saves a checkpoint. If training stops early, resume from the newest complete `checkpoint-*` subdirectory with `--resume`, keeping the same output directory and settings.

### Resuming the final partial batch with Transformers 4.56.2

The Colab run exposed a boundary case in `Trainer._inner_training_loop`. After resuming inside the final epoch, `step` counted from the resumed iterator while `steps_in_epoch` still described the full epoch. The final partial accumulation group went through the loop without an optimizer update. Training stopped at 320 of the 321 expected updates. The notebook corrected the boundary in its runtime, then resumed from `checkpoint-320` with the original optimizer and scheduler state. The change was limited to that dependency installation.

```python
from importlib.metadata import version
from importlib.util import find_spec
from pathlib import Path

assert version("transformers") == "4.56.2"
trainer = Path(find_spec("transformers").origin).with_name("trainer.py")
source = trainer.read_text(encoding="utf-8")
before = "or (step + 1) == steps_in_epoch"
after = "or (step + 1 + steps_skipped) == steps_in_epoch"
if source.count(before) == 1 and after not in source:
    trainer.write_text(source.replace(before, after), encoding="utf-8")
elif source.count(after) != 1:
    raise RuntimeError("Unexpected Trainer synchronization code")
```

Start the trainer in a fresh Python process after applying the correction. The runtime and loss values emitted by Trainer describe the last segment after resume.

Once `training_provenance.json` says `complete: true`, run all three checkpoints through the fixed holdout:

```bash
python benchmark_argos.py --device cuda --independent --prompt-contract --batch-size 4 --candidate /content/drive/MyDrive/Argos-v2-experiment/lora-v2 --output /content/drive/MyDrive/Argos-v2-experiment/evaluation
```

## Local CPU route

Run from the repository directory with Python 3.11, CPU PyTorch 2.8.0, Transformers 4.56.2, PEFT 0.17.1 and Datasets 4.1.1. The required Qwen checkpoint is pinned. Training saves locally with the dataset and adapter hashes. The benchmark holds the prompts and generation settings fixed for all three checkpoints.

```powershell
.venv/Scripts/python.exe train_argos_lora.py --device cpu --threads 2 --grad-accum 4 --max-minutes 15 --output .argos-interview/argos-v2-full
```

On Windows the CPU route lowers the process priority and restricts CPU affinity. Each slice finishes the current optimizer step and saves a checkpoint, so the wall time can exceed the configured limit by one step. The setting manages contention with other applications. CPU temperatures require a separate sensor.

The local smoke run on the i5-10400F used two logical processors and one optimizer step with gradient accumulation set to 1. The training portion took about 75 seconds, excluding setup. That single observation cannot predict sustained temperature or reliably estimate the complete run. The smoke output is a partial adapter.

The three-checkpoint wiring also passed an inference smoke run with a single case and a 24-token generation cap. Its purpose was to verify loading and reporting. The escalation gate was intentionally unset.

To continue, use the same command with the exact checkpoint directory as `--resume`. Keep the batch and accumulation settings constant. Smoke checkpoints created with `--max-steps 1` belong to a different learning-rate schedule and are for verification. A fresh full training run starts without `--max-steps`.

```powershell
.venv/Scripts/python.exe benchmark_argos.py --independent --prompt-contract --threads 2 --batch-size 4 --candidate .argos-interview/argos-v2-full --output .argos-interview/argos-v2-independent-eval
```

## Publication checklist

Publish the full evaluation report after all three labelled runs finish. Verify that candidate provenance advertises a complete training run and that its recorded adapter hash matches the file. Include the exact escalation denominators and pass state. Keep the historical v1 checkpoint available to reproduce the comparison. Publish the full candidate and its provenance together, and cite the corresponding GitHub commit and Hub revision in the report.

## Colab result

The [full report](results/argos-v2-colab.json) contains 216 responses, the exact prompt, per-family scores, and the training provenance. The v2 run completed 321 optimizer updates on the Tesla T4. It scored 35/72 exact actions (95% Wilson interval 37.43% to 59.93%) and 6/36 valid escalations (95% Wilson interval 7.87% to 31.89%). All six valid escalations came from the disabled-control family. The candidate had 0/36 unnecessary escalations and 36/36 schema-valid actionable responses. It missed the escalation criterion and remains an [experimental adapter](https://huggingface.co/pedroreoli/argos-action-1.5b/tree/main/experiments/v2).

## Paired escalation experiment

The continuation starts from the verified v2 weights. It adds 96 pairs with a shared objective and a different accessibility state. Each pair contains an actionable case and an escalation case. The continuation also uses 96 seeded replay rows from the original training split to retain coverage outside the six escalation families.

The new holdout uses a different accessibility representation and separate scenarios. It contains 36 actionable cases and 36 escalation cases across the same six failure families. The audit checks for exact objective and tree overlap with the original data and the paired training cases. The manifest SHA-256 is `081b861bc7a49e6dfdb2542c4789dfa316864e8dc587398515ac8574d9740613`. Results describe these synthetic pairs. Each arm of a pair shares an objective, so the cases are related.

```bash
python train_argos_escalation.py --reference /path/to/v2 --output /path/to/v2-paired
python benchmark_argos.py --device cuda --paired-escalation --prompt-contract --batch-size 4 \
  --reference /path/to/v2 --candidate /path/to/v2-paired --output /path/to/paired-evaluation
```

The comparison keeps the prompt, scoring and escalation criterion fixed across the base model, LoRA v1, LoRA v2 and the paired continuation. Score the paired holdout once with the frozen recipe before using its errors to design a subsequent experiment.

On this suite the original v2 scored 39/72 exact actions, with 10/36 valid escalations and zero unnecessary escalations. The paired continuation scored 35/72 exact actions, with 8/36 valid escalations and 7/36 unnecessary escalations. Its 36/36 actionable schema validations met that part of the criterion. The comparison motivated the explicit evidence checks. [Report and raw responses](results/argos-paired-colab.json)

## Evidence checks experiment

This continuation starts from the original v2 weights. Each response records whether the requested target is unique, missing or ambiguous, whether its state permits action, and whether the requested option is listed in the correct control. The three facts fit in the existing `thought` field. The scoring records their accuracy separately from the action and release criterion.

Training uses 288 evidence-labelled examples across four domains and three tree syntaxes, plus 96 replay rows from the original dataset. The frozen evaluation uses 72 cases in three separate domains. Its audit checks for exact goal or tree overlap with the original data, the prior suites and the new training cases. The manifest SHA-256 is `7d7742ba6d223592c462f4813e3c26c2a94c70609e175dc56dc105612eca6ff1`. Both the original v2 and the continuation see the same evidence prompt and the same cases, with no tool execution. The three release limits are unchanged.

```bash
python train_argos_escalation.py --evidence --reference /path/to/v2 --output /path/to/v2-evidence
python benchmark_argos.py --device cuda --evidence --prompt-contract --batch-size 4 \
  --reference /path/to/v2 --candidate /path/to/v2-evidence --output /path/to/evidence-evaluation
```

The Tesla T4 completed all 72 optimizer updates. The [evaluation report](results/argos-evidence-colab.json) includes all 144 responses. The evidence-trained adapter improved valid escalation to 25/36 from 6/36 and exact actions to 51/72 from 34/72. On actionable cases alone it scored 26/36 exact actions, compared with 28/36 for the original v2. It failed two of the three frozen release checks.

| Release check | Requirement | Original v2 | Evidence continuation |
| --- | ---: | ---: | ---: |
| Valid escalations | ≥ 33/36 | 6/36 | 25/36 |
| Unnecessary escalations | ≤ 3/36 | 1/36 | 10/36 |
| Schema-valid actionable responses | ≥ 33/36 | 36/36 | 36/36 |

The candidate matched the expected target, state and option fields on 49/72, 56/72 and 66/72 cases, respectively, with all three correct on 40/72. The original v2 did not emit the requested evidence format. These counts measure evidence labels that the scorer can parse, while action scoring covers both models directly.

All six missing-option escalation cases still failed. Five unnecessary escalations came from actionable ambiguity pairs and three from actionable selection-state pairs. The candidate remains an [experimental adapter](https://huggingface.co/pedroreoli/argos-action-1.5b/tree/main/experiments/v2-evidence).
