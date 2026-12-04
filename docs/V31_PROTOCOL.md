# Argos v3.1 generalization preregistration

## Scope and hypotheses

The v3 experiment and its release artifacts are frozen. This study measures transfer to new synthetic accessibility representations at a lower prevalence of escalation. It tests whether v3 retains its correct-escalation advantage over v2-evidence, whether a decision threshold selected on development reduces unnecessary escalation, and whether the existing deterministic verifier catches option membership mistakes on its own.

## Frozen cases

The [manifest](../data/metadata/v31-manifest.json) fixes 360 train cases, 90 development cases and 120 held-out OOD cases. Each split assigns 20% of cases to escalation. The OOD split has six families and two renderings, nested XML and path records. Its component roles and label domains are held out from training, including the new contrastive fixtures. The cases are synthetic and their prevalence is a test design choice.

The OOD SHA-256 is `e3725f582a0ec3a7f528a5f6b10a4f9d655a4e9e2499f16c28ac00a752e3ccc2`. The manifest checks case and tree equality, normalized component roles against all historical rows, normalized structural signatures against train/development and character-trigram Jaccard of normalized labels against historical and new non-test labels. The audit can miss semantic similarities and labels the historical extractors do not recover. The new fixtures share precondition concepts with historical work.

## Evaluation and acceptance

The unchanged Base, v2, v2-evidence and v3 use the original evidence prompt, fixed revisions and seed 43 v3 weights. Offline generation uses greedy decoding, a 128-token cap and the same settings across checkpoints. Apply the original v3 scoring and Wilson intervals to JSON and schema, tool, target, exact decision, escalation recall and precision, unnecessary escalation, and schema validity on actionable cases. The rate of unnecessary escalations among actionable cases is the primary metric. Also report the numerator and denominator for recall, precision and exact decision. No UI actions are dispatched by this evaluation.

The candidate passes the OOD gate when all three conditions hold: at least 17/24 correct escalations (at least 70%), at most 7/96 unnecessary escalations (at most 8%), and at least 82/96 schema-valid actionable proposals (at least 85%). Invalid outputs do not count as successful actions or valid escalations. Report the three conditions separately. Use exact paired McNemar for exact decisions and required escalations on common cases, identifying test-set comparisons and their limits.

## Calibration and selection

A separate forced-choice question uses the same goal and tree. With the fixed answer prefix, contrast the logits of the verified single tokens `A` (act) and `B` (escalate). The score is logit B minus logit A. Scores are relative preferences, not calibrated probabilities. At or above threshold, the policy requests human review. Below threshold, retain a valid action from the original decode. When the original proposal was an escalation, use a second, action-only decode if it yields a schema-valid action. Preserve the original proposal if that alternate decode fails.

On development only, evaluate all observed score cutoffs and the two extremes. Among thresholds with no more than 8% unnecessary escalation, maximize correct escalations, then exact decisions, then prefer fewer unnecessary escalations and the higher threshold. If no cutoff meets the cap, minimize unnecessary escalations first and report the cap failure. Freeze the selected threshold before evaluating OOD. The original 144 cases may be used afterward for a separately labeled post-hoc inference with the same threshold. The frozen v3 outputs and report stay intact.

An optional continuation is eligible only if the OOD baseline, development calibration and error analysis are finished by Sunday evening. Start from the verified v3 adapter. Use seeds 42, 43 and 44, the frozen contrastive train fixtures and the v3 LoRA/NF4 recipe (rank 16, alpha 32, learning rate 8e-5, three epochs, batch four and accumulation four). Rank only on development, using the OOD rates scaled to development denominators. Prefer gate pass, then total integer shortfall, then exact decision, fewer unnecessary escalations and lower seed. The selected adapter may be evaluated once per suite, with its raw outcomes reported separately. No model choice or modification uses test outcomes. Publish an adapter for v3.1 only if the trained candidate passes the OOD gate.

## Existing verifier

Replay v3 proposals against the fixture-provided structured snapshots with the existing precondition verifier. Use only visible host properties and explicit scope or selection constraints in the goal. Convert a verifier halt into a request for human review for scoring. Preserve the original model line and measure verifier-only wall time with repeated local replays. A real local interface pilot is optional and reported separately.
