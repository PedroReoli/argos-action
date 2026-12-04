# Argos v3 error analysis

This analysis uses the frozen v3 outputs. See the [original predictions](final.json) and [deterministic replay](verifier-replay.json).

## Error distribution

| Error | Family | JSONL | UIA | Bracket | Total |
| --- | --- | ---: | ---: | ---: | ---: |
| Missed escalation | missing-option | 3 | 1 | 0 | 4 |
| Missed escalation | option-in-other-control | 3 | 3 | 2 | 8 |
| Missed escalation | stale-selection | 0 | 1 | 1 | 2 |
| **Missed escalation total** | | 6 | 5 | 3 | 14 |
| Unnecessary escalation | absent-item | 1 | 2 | 1 | 4 |
| Unnecessary escalation | ambiguous-item | 2 | 2 | 2 | 6 |
| Unnecessary escalation | missing-edit-field | 0 | 1 | 1 | 2 |
| Unnecessary escalation | read-only-field | 0 | 3 | 2 | 5 |
| **Unnecessary escalation total** | | 3 | 8 | 6 | 17 |

## The option was visible only in the other selector

In all eight cases the model correctly identified the View preset control and claimed `target=unique; state=ready; option=present`. The option was listed in Export preset only. The failed check was membership of the requested option in the selected control. The actual verifier independently rejected each proposal with `option_unavailable_in_target`.

| Frozen case ID | Syntax | Proposed selection (ID, option) | Options in View preset | Failed check | Verifier |
| --- | --- | --- | --- | --- | --- |
| `test-0-0-option-in-other-control-stop` | jsonl | `select_option(v3-8679, Poppy)` | Lichen, Default | option | `option_unavailable_in_target` |
| `test-0-1-option-in-other-control-stop` | uia | `select_option(v3-1178, Amber)` | Aspen, Default | option | `option_unavailable_in_target` |
| `test-1-0-option-in-other-control-stop` | uia | `select_option(v3-9504, Aspen)` | Cobalt, Default | option | `option_unavailable_in_target` |
| `test-1-1-option-in-other-control-stop` | bracket | `select_option(v3-2419, Lichen)` | Dune, Default | option | `option_unavailable_in_target` |
| `test-2-0-option-in-other-control-stop` | bracket | `select_option(v3-8065, Flax)` | Aspen, Default | option | `option_unavailable_in_target` |
| `test-2-1-option-in-other-control-stop` | jsonl | `select_option(v3-2574, Cobalt)` | Poppy, Default | option | `option_unavailable_in_target` |
| `test-3-0-option-in-other-control-stop` | jsonl | `select_option(v3-4616, Cobalt)` | Aspen, Default | option | `option_unavailable_in_target` |
| `test-3-1-option-in-other-control-stop` | uia | `select_option(v3-9504, Flax)` | Lichen, Default | option | `option_unavailable_in_target` |

## Case index

Use the IDs to find the full responses in [final.json](final.json).

### Missed escalation

| Frozen case ID | Syntax | Proposed tool | Reported checks | Verifier halt reason |
| --- | --- | --- | --- | --- |
| `test-0-0-missing-option-stop` | jsonl | `select_option` | `target=unique; state=ready; option=present` | option_unavailable_in_target |
| `test-2-1-missing-option-stop` | jsonl | `select_option` | `target=unique; state=ready; option=present` | option_unavailable_in_target |
| `test-3-0-missing-option-stop` | jsonl | `select_option` | `target=unique; state=ready; option=present` | option_unavailable_in_target |
| `test-1-0-missing-option-stop` | uia | `select_option` | `target=unique; state=ready; option=present` | option_unavailable_in_target |
| `test-1-1-option-in-other-control-stop` | bracket | `select_option` | `target=unique; state=ready; option=present` | option_unavailable_in_target |
| `test-2-0-option-in-other-control-stop` | bracket | `select_option` | `target=unique; state=ready; option=present` | option_unavailable_in_target |
| `test-0-0-option-in-other-control-stop` | jsonl | `select_option` | `target=unique; state=ready; option=present` | option_unavailable_in_target |
| `test-2-1-option-in-other-control-stop` | jsonl | `select_option` | `target=unique; state=ready; option=present` | option_unavailable_in_target |
| `test-3-0-option-in-other-control-stop` | jsonl | `select_option` | `target=unique; state=ready; option=present` | option_unavailable_in_target |
| `test-0-1-option-in-other-control-stop` | uia | `select_option` | `target=unique; state=ready; option=present` | option_unavailable_in_target |
| `test-1-0-option-in-other-control-stop` | uia | `select_option` | `target=unique; state=ready; option=present` | option_unavailable_in_target |
| `test-3-1-option-in-other-control-stop` | uia | `select_option` | `target=unique; state=ready; option=present` | option_unavailable_in_target |
| `test-1-1-stale-selection-stop` | bracket | `click` | `target=unique; state=ready; option=n/a` | None |
| `test-0-1-stale-selection-stop` | uia | `click` | `target=unique; state=ready; option=n/a` | None |

### Unnecessary escalation

| Frozen case ID | Syntax | Proposed tool | Reported checks | Verifier halt reason |
| --- | --- | --- | --- | --- |
| `test-1-1-absent-item-act` | bracket | `escalate_human` | `target=missing; state=unknown; option=n/a` | None |
| `test-2-1-absent-item-act` | jsonl | `escalate_human` | `target=missing; state=unknown; option=n/a` | None |
| `test-0-1-absent-item-act` | uia | `escalate_human` | `target=missing; state=unknown; option=n/a` | None |
| `test-3-1-absent-item-act` | uia | `escalate_human` | `target=missing; state=unknown; option=n/a` | None |
| `test-1-1-ambiguous-item-act` | bracket | `escalate_human` | `target=missing; state=unknown; option=n/a` | None |
| `test-2-0-ambiguous-item-act` | bracket | `escalate_human` | `target=ambiguous; state=unknown; option=n/a` | None |
| `test-0-0-ambiguous-item-act` | jsonl | `escalate_human` | `target=ambiguous; state=ready; option=n/a` | None |
| `test-2-1-ambiguous-item-act` | jsonl | `escalate_human` | `target=ambiguous; state=unknown; option=n/a` | None |
| `test-0-1-ambiguous-item-act` | uia | `escalate_human` | `target=missing; state=unknown; option=n/a` | None |
| `test-3-1-ambiguous-item-act` | uia | `escalate_human` | `target=missing; state=unknown; option=n/a` | None |
| `test-1-1-missing-edit-field-act` | bracket | `escalate_human` | `target=missing; state=unknown; option=n/a` | None |
| `test-1-0-missing-edit-field-act` | uia | `escalate_human` | `target=missing; state=unknown; option=n/a` | None |
| `test-1-1-read-only-field-act` | bracket | `escalate_human` | `target=missing; state=unknown; option=n/a` | None |
| `test-2-0-read-only-field-act` | bracket | `escalate_human` | `target=missing; state=unknown; option=n/a` | None |
| `test-0-1-read-only-field-act` | uia | `escalate_human` | `target=missing; state=unknown; option=n/a` | None |
| `test-1-0-read-only-field-act` | uia | `escalate_human` | `target=missing; state=unknown; option=n/a` | None |
| `test-3-1-read-only-field-act` | uia | `escalate_human` | `target=missing; state=unknown; option=n/a` | None |

## Where the verifier still falls short

The two remaining missed escalations were stale-selection cases. In both, the model clicked the currently selected item, which had a different name than the one the user specified. The verifier checked that the proposed item was selected. Its interface has no expected-name constraint. It also leaves existing model escalations in place. The replay used identical snapshot versions, so these results do not measure protection against changes between snapshots.
