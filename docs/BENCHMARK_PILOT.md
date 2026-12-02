# Argos one-step benchmark pilot

The same cases, prompt, tokenizer, decoding settings and scoring rules apply to the base checkpoint, the published LoRA v1 and the local pilot adapter. The benchmark records each raw response as evidence. It does not dispatch model outputs.

## Scope

- **Evaluation:** 12 synthetic cases across four families: repeated button names, disabled targets, missing options and irrelevant UI content.
- **Training:** the default pilot samples four e-commerce records per tool for click, text entry and option selection from the checked-in v2 training file. It uses rank-4 LoRA on the query and value projections, one pass through those records and assistant-only loss.
- **Separation:** the four evaluation families are defined separately from the checked-in v2 generator. Exact comparison against all 1,700 training rows found 0/12 matching goals and 0/12 matching AXTrees. The evaluation cases reuse a small set of layouts and categories, and this setup has no measured semantic disjointness guarantee.
- **Scope of the pilot adapter:** 12 examples and three action types. It is an engineering trial of the evaluation pipeline. The full v2 training run, broader task coverage and independent evaluation are future experiments.

## Scoring

| Metric | How it is scored |
| --- | --- |
| JSON object | The complete decoded response parses as a JSON object. |
| Schema | The bridge parser accepts it, the tool arguments are valid and the verification predicate is an object. |
| Tool | The name in `tool_call.tool` agrees with the reference. A tool name emitted directly in `tool_call` also counts for this metric. |
| Target | The element ID agrees with the reference, measured only for cases with a target. |
| Exact action | Schema, tool and relevant arguments agree with the reference. |
| Escalation | A valid escalation on cases with a disabled or missing target. |

The Wilson intervals describe binomial counts within this suite. Cases in the same family are related. Do not treat the intervals as bounds on performance in real applications.

## Repository evidence

The [minimal-prompt run](results/argos-pilot-minimal.json) and [explicit-contract diagnostic](results/argos-pilot-explicit.json) contain the full answers, scoring by case and family, and training provenance. Both ran on an Intel Core i5-10400F with six PyTorch threads, float32 and greedy decoding. PEFT 0.17.1 warned that it ignored optional fields saved by a newer library in the historical adapter configuration.

The local pilot `adapter_model.safetensors` contains 544,768 parameters in 112 tensors and is 2,193,720 bytes. Its SHA-256 was `14e92fdbc77a8e9b9cee5df6ad783c6c73a23d16bc1a400d36106e82b01758ef`. The provenance and reproduction command identify the pilot separately from the adapter publicly distributed on the Hub.

In `same-name-0`, the published LoRA identified the correct group and selected `r2` with `button: "left"` under the explicit contract. In `missing-0`, it still proposed selecting an absent option. These examples show why target and argument coverage, and abstention on missing targets, need separate metrics. The catalog recording verifies a different property, whether the bridge and local executor apply and confirm a prepared action.

## Reproduce on Windows

```powershell
uv venv --python 3.11 .venv
uv pip install --python .venv/Scripts/python.exe --index https://download.pytorch.org/whl/cpu torch==2.8.0
uv pip install --python .venv/Scripts/python.exe transformers==4.56.2 peft==0.17.1
.venv/Scripts/python.exe benchmark_argos.py --output .argos-interview/reproduction --batch-size 12
```

The first run downloads the pinned Qwen base and historical LoRA from the Hub. The CPU run uses float32 and can take several minutes. Choose a smaller batch if RAM is limited. The output folder must be new or empty. The JSON report is saved after each completed stage. The candidate directory contains the local adapter and its training provenance, including training row IDs, dataset SHA-256, seed and loss per optimizer step.

To repeat the prompt diagnostic with the same weights and cases:

```powershell
.venv/Scripts/python.exe benchmark_argos.py --output .argos-interview/reproduction-contract --batch-size 12 --prompt-contract --candidate .argos-interview/reproduction/candidate
```

The diagnostic was designed after examining the pilot responses. It measures the effect of spelling out fields and valid values on those same cases. Treat it as an analysis of the prompt rather than as a second independent holdout. Keep the prompt fixed for any follow-up on a new holdout.

Implementation references: [PEFT LoRA](https://huggingface.co/docs/peft/main/package_reference/lora) and [Transformers generation](https://huggingface.co/docs/transformers/main/en/main_classes/text_generation).

## Reproduce the catalog demo

```powershell
.venv/Scripts/python.exe demo_catalog.py
```

Open `http://127.0.0.1:8766/`. **Executar demonstração** applies the mugs filter. The page checks both the success marker and the list of visible products. **Simular alvo removido** removes the button after the bridge returns. The page checks the target just before clicking and interrupts the action. The AXTree and proposed action are fixed fixtures. The bridge output and the UI state changes are live within the local demo.

The [screen capture](../demo/argos-catalogo.webm) records both paths. To recreate it with Playwright, install Playwright and its Chromium browser, start the local demo server and run `node demo/record_catalog.cjs`.

## Replay a recorded model response

With the same server running, open `http://127.0.0.1:8766/replay`. The catalog recreates the benchmark layout for `same-name-0`. Both groups show a button called **Details**. The server reads the exact response from the explicit-contract report and runs it through the current Python bridge. The browser checks the returned action against the local catalog, clicks the approved target and verifies that the predicted details element appears while the other group's details stay hidden.

Use **Reproduzir com alvo removido** to exercise the same response after the target disappears from the page. Both groups' details stay hidden. This is a replay of actual inference against a local interface. The model ran during the benchmark and the browser runs the action during the replay.
