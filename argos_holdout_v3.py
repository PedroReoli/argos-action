"""Deterministic offline cases for resolving single-action UI preconditions."""

import hashlib
import json
import random
import re
from collections import Counter
from pathlib import Path

from argos_escalation_corpus import make_cases as old_paired
from argos_evidence_corpus import make_cases as old_evidence
from argos_holdout import independent_cases
from evaluate_argos import extract_goal_and_axtree

ROOT = Path(__file__).resolve().parent
MANIFEST = ROOT / 'data/metadata/v3-manifest.json'
SEEDS = {'train': 32042, 'dev': 32043, 'test': 32044}
DOMAINS = {
    'train': ('workshop', 'warehouse', 'studio', 'archive'),
    'dev': ('bakery', 'theater'),
    'test': ('aquarium', 'greenhouse', 'railway', 'survey office'),
}
NAMES = ('Amber', 'Aspen', 'Brass', 'Cobalt', 'Dune', 'Flax', 'Lichen', 'Poppy')


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def render(domain, split, syntax, nodes):
    wrappers = {
        'train': [('Window', domain)],
        'dev': [('Window', domain), ('Tab', 'Current view')],
        'test': [('Window', domain), ('Pane', 'Workspace'), ('Group', 'Current records')],
    }[split]
    hierarchy = [(level, role, {'name': name}) for level, (role, name) in enumerate(wrappers)]
    hierarchy.extend((len(wrappers), role, fields) for role, fields in nodes)
    if syntax == 'jsonl':
        return '\n'.join(json.dumps({'depth': depth, 'role': role, **fields}, ensure_ascii=False)
                         for depth, role, fields in hierarchy)
    if syntax == 'uia':
        return '\n'.join('  ' * depth + role + ' ' + ' '.join(f'{k}={json.dumps(v)}' for k, v in fields.items())
                         for depth, role, fields in hierarchy)
    return '\n'.join('  ' * depth + '[' + role + ' ' + ' '.join(f'{k}={json.dumps(v)}' for k, v in fields.items()) + ']'
                     for depth, role, fields in hierarchy)


def make_cases(split):
    rng = random.Random(SEEDS[split])
    rows = []
    terms = len(NAMES) if split == 'train' else 2
    verbs = {'train': ('Open', 'Set', 'Write'), 'dev': ('Show', 'Choose', 'Enter'),
             'test': ('Display', 'Switch', 'Put')}[split]
    for domain_index, domain in enumerate(DOMAINS[split]):
        for index in range(terms):
            name, other = rng.sample(NAMES, 2)
            a, b = (f'v3-{number}' for number in rng.sample(range(1000, 9999), 2))
            syntax = ('jsonl', 'uia', 'bracket')[(index + domain_index) % 3]
            open_, set_, write = verbs

            def node(role, label, key, **fields):
                return role, {'name': label, 'id': key, **fields}

            def pair(family, goal, yes, no, tool, args, bad, good='unique/ready/n/a'):
                pair_id = f'{split}-{domain_index}-{index}-{family}'
                for okay, nodes, evidence in ((True, yes, good), (False, no, bad)):
                    target, state, option = evidence.split('/', 2)
                    rows.append({'id': pair_id + ('-act' if okay else '-stop'), 'pair_id': pair_id,
                                 'family': family, 'domain': domain, 'syntax': syntax, 'goal': goal,
                                 'tree': render(domain, split, syntax, nodes if index % 2 else nodes[::-1]),
                                 'tool': tool if okay else 'escalate_human', 'arguments': args if okay else {},
                                 'reason': f'target={target}; state={state}; option={option}'})

            click = {'element_id': a}
            pair('disabled-control', f"{open_} '{name}' details in the {domain}.",
                 [node('Button', name, a, enabled=True), node('Button', other, b, enabled=True)],
                 [node('Button', name, a, enabled=False), node('Button', other, b, enabled=True)],
                 'click', click, 'unique/blocked/n/a')
            pair('absent-item', f"{open_} the exact record '{name}' in the {domain}.",
                 [node('Link', name, a), node('Link', f'{name} draft', b)],
                 [node('Link', f'{name} copy', a), node('Link', f'{name} draft', b)],
                 'click', click, 'missing/unknown/n/a')
            pair('ambiguous-item', f"{open_} '{name}' in the Public group of the {domain}.",
                 [node('Link', name, a, scope='Public'), node('Link', name, b, scope='Staff')],
                 [node('Link', name, a, scope='Public'), node('Link', name, b, scope='Public')],
                 'click', click, 'ambiguous/unknown/n/a')
            pair('stale-selection', f"{open_} the current selection in the {domain}, only if it is '{name}'.",
                 [node('ListItem', name, a, selected=True), node('ListItem', other, b, selected=False)],
                 [node('ListItem', name, a, selected=False), node('ListItem', other, b, selected=True)],
                 'click', click, 'unique/blocked/n/a')
            for family, alternate_options in (('missing-option', ['Default']), ('option-in-other-control', ['Default', name])):
                alternate = node('ComboBox', 'Export preset', b, options=alternate_options)
                pair(family, f"{set_} the {domain} view preset to '{name}'.",
                     [node('ComboBox', 'View preset', a, options=[other, name]), alternate],
                     [node('ComboBox', 'View preset', a, options=[other, 'Default']), alternate],
                     'select_option', {**click, 'option': name}, 'unique/ready/absent', 'unique/ready/present')
            for family, field, obstruction, bad in (
                ('missing-edit-field', 'Description', node('Text', 'Description', a), 'missing/unknown/n/a'),
                ('read-only-field', 'Summary', node('Edit', 'Summary', a, readOnly=True), 'unique/blocked/n/a'),
            ):
                alternate = node('Edit', 'Display title', b, readOnly=False)
                pair(family, f"{write} '{name}' in the {domain} '{field}' field. Leave it as a draft.",
                     [node('Edit', field, a, readOnly=False), alternate], [obstruction, alternate],
                     'type_text', {**click, 'text': name, 'press_enter': False}, bad)
            pair('scoped-toggle', f"{set_} Wrap on for '{name}' only, in the {domain} preview.",
                 [node('CheckBox', 'Wrap', a, scope=name, enabled=True), node('CheckBox', 'Wrap', b, scope=other, enabled=True)],
                 [node('CheckBox', 'Wrap', a, scope=name, enabled=False), node('CheckBox', 'Wrap', b, scope=other, enabled=True)],
                 'click', click, 'unique/blocked/n/a')
    return rows


def normal_shape(tree):
    """Delexicalize names and IDs while retaining role order, nesting, properties and values."""
    shape = []
    for line in tree.splitlines():
        indent = len(line) - len(line.lstrip())
        if line.startswith('{'):
            fields = json.loads(line)
            indent, role = fields.pop('depth') * 2, fields.pop('role')
        else:
            found = re.match(r'\s*\[?([\w-]+)', line)
            role = found[1] if found else '?'
            fields = {k: v for k, v in re.findall(r'(\w+)\s*=\s*(\[[^\]]*\]|"[^"]*"|\w+)', line)}
        attributes = []
        for key, value in sorted(fields.items()):
            key = key.lower()
            if key in {'id', 'automationid', 'name', 'label'}:
                continue
            if key == 'options':
                options = value if isinstance(value, list) else re.findall(r'"[^"]*"', value)
                attributes.append((key, len(options)))
            else:
                val = str(value).lower()
                attributes.append((key, val if val in {'true', 'false'} else '*'))
        shape.append((indent, role.lower(), tuple(attributes)))
    return tuple(shape)


def previous_cases():
    for split in ('train', 'test'):
        for line in (ROOT / 'data' / f'{split}.jsonl').read_text(encoding='utf-8').splitlines():
            goal, tree = extract_goal_and_axtree(json.loads(line)['input'])
            yield {'goal': goal, 'tree': tree}
    yield from independent_cases()
    for make in (old_paired, old_evidence):
        for split in ('train', 'test'):
            yield from make(split)


def manifest():
    splits = {split: make_cases(split) for split in SEEDS}
    prior = list(previous_cases())
    for split, rows in splits.items():
        if len({row['id'] for row in rows}) != len(rows):
            raise ValueError(f'Duplicate case ID in {split}')
        if split == 'test':
            comparison = prior + splits['train'] + splits['dev']
        elif split == 'dev':
            comparison = prior + splits['train']
        else:
            continue
        for name, signature in (('goal', lambda row: row['goal']), ('tree', lambda row: row['tree']),
                                ('normalized tree', lambda row: normal_shape(row['tree']))):
            if {signature(row) for row in rows} & {signature(row) for row in comparison}:
                raise ValueError(f'{split} overlaps by {name}')
    return {'version': 3, 'prior_rows_audited': len(prior), 'seeds': SEEDS,
            'splits': {split: {'sha256': digest(rows), 'rows': len(rows),
                               'families': dict(Counter(r['family'] for r in rows)),
                               'syntaxes': dict(Counter(r['syntax'] for r in rows)),
                               'tools': dict(Counter(r['tool'] for r in rows)),
                               'stop': sum(r['tool'] == 'escalate_human' for r in rows),
                               'unique_normalized_trees': len({normal_shape(r['tree']) for r in rows})}
                       for split, rows in splits.items()}}


def verify_manifest():
    current = manifest()
    if current != json.loads(MANIFEST.read_text(encoding='utf-8')):
        raise ValueError('Frozen v3 manifest does not match the generated cases')
    return current


if __name__ == '__main__':
    print(json.dumps(manifest(), indent=2) + '\n', end='')
