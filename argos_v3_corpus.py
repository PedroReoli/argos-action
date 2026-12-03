"""Assemble v3 supervision from frozen contrastive pairs and v2 replay."""

import json
import random
from pathlib import Path

from argos_escalation_corpus import training_example
from argos_evidence_corpus import EVIDENCE_PROMPT
from argos_holdout_v3 import make_cases
from benchmark_argos import EXPLICIT_CONTRACT, SYSTEM

ROOT = Path(__file__).resolve().parent


def training_rows(seed, replay, evidence):
    prompt = SYSTEM + EXPLICIT_CONTRACT + (EVIDENCE_PROMPT if evidence else '')
    original = [json.loads(line)['messages'] for line in (ROOT / 'data/train.jsonl').read_text(encoding='utf-8').splitlines()]
    rng = random.Random(seed)
    pairs = make_cases('train')
    rows = []
    for pair in pairs:
        example = pair if evidence else {**pair, 'reason': (
            'A required precondition is not satisfied.' if pair['tool'] == 'escalate_human' else 'The requested control is available.'
        )}
        rows.append(training_example(example, prompt))
    rows.extend({'messages': msgs} for msgs in rng.sample(original, replay))
    rng.shuffle(rows)
    return rows
