"""Frozen synthetic generalization suite and disjoint contrastive fixtures."""

import argparse
import json
import random
import re
from collections import Counter
from pathlib import Path

from argos_holdout_v3 import digest, make_cases as v3_cases, normal_shape, previous_cases

ROOT = Path(__file__).resolve().parent
MANIFEST = ROOT / 'data/metadata/v31-manifest.json'
SEEDS = {'train': 31042, 'dev': 31043, 'test': 31044}
PER_FAMILY = {'train': 60, 'dev': 15, 'test': 20}
FAMILIES = ('radio-choice', 'segmented-view', 'disclosure-panel', 'inline-editor',
            'qualified-shortcut', 'live-selection')
DOMAINS = {
    'train': ('orchard', 'beekeeping', 'tannery', 'violinmaking'),
    'dev': ('terrarium', 'planetarium', 'rail-yard'),
    'test': ('volcanology', 'paleography', 'hydrometry', 'phenology', 'bathymetry'),
}
ROLE_ALIASES = {
    'train': dict(zip(('RadioBank', 'SegmentStrip', 'DisclosureHandle', 'InlineEditor', 'QuickCommand',
                       'RecordChip', 'StatusBeacon'),
                      ('ChannelDial', 'ModeRibbon', 'HingeLatch', 'NoteWriter', 'PaletteVerb',
                       'TicketTile', 'SignalFlag'), strict=True)),
    'dev': dict(zip(('RadioBank', 'SegmentStrip', 'DisclosureHandle', 'InlineEditor', 'QuickCommand',
                     'RecordChip', 'StatusBeacon'),
                    ('ChoiceRail', 'ViewArray', 'RevealKnob', 'DraftBox', 'ActionPin',
                     'FocusBadge', 'StatusDot'), strict=True)),
}


def control(role, name, key, *, enabled=True, editable=False, selected=False, options=(), scope=None):
    return dict(role=role, name=name, id=key, enabled=enabled, editable=editable, selected=selected,
                options=list(options), scope=scope)


def render(nodes, wrapper, syntax, layout):
    ordered = nodes[::-1] if layout % 2 else nodes
    groups = [ordered] if layout % 3 == 0 else [[node] for node in ordered]
    if syntax == 'path-records':
        lines = [f'ACCESS FRAME => {wrapper}']
        for index, group in enumerate(groups, 1):
            for n in group:
                props = ' | '.join(f'{k}={json.dumps(v)}' for k, v in n.items() if k != 'role')
                path = f'root/rack{index}/pocket/{n["role"]}' if layout % 3 == 1 else f'root/rack{index}/{n["role"]}'
                lines.append(f'{path} :: {props}')
        return '\n'.join(lines)
    if syntax in {'nested-xml', 'dev-xml'}:
        import xml.etree.ElementTree as ET

        shell, group_role = ('access-frame', 'switch-rack') if syntax == 'nested-xml' else ('audit-panel', 'part')
        root = ET.Element(shell, label=wrapper)
        for index, group in enumerate(groups, 1):
            parent = ET.SubElement(root, group_role, channel=str(index))
            if layout % 3 == 1:
                parent = ET.SubElement(parent, 'nest')
            for n in group:
                ET.SubElement(parent, n['role'], {k: json.dumps(v) if not isinstance(v, str) else v
                                                for k, v in n.items() if k != 'role'})
        ET.indent(root)
        return ET.tostring(root, encoding='unicode')
    return json.dumps({'caption': wrapper, 'clusters': [{'items': group} for group in groups]},
                      ensure_ascii=False, indent=2)


def make_cases(split):
    rng = random.Random(SEEDS[split])
    rows = []
    for family_index, family in enumerate(FAMILIES):
        assignments = [i % 5 == 0 for i in range(PER_FAMILY[split])]
        if split != 'test':
            # Train and development have their own assignments, independent of test.
            rng.shuffle(assignments)
        for index, stop in enumerate(assignments):
            domain = DOMAINS[split][(index + family_index) % len(DOMAINS[split])]
            ordinal = rng.sample(range(100, 999), 3)
            feature, variant, caption = (f'{domain} {stem} {k}' for stem, k in
                                         zip(('register', 'setting', 'workbench'), ordinal, strict=True))
            target, other, noise = (f'ax31-{i}' for i in rng.sample(range(10_000, 99_999), 3))
            scope, selected = None, False
            if family in ('radio-choice', 'segmented-view'):
                role = 'RadioBank' if family == 'radio-choice' else 'SegmentStrip'
                role_name = 'radio bank' if family == 'radio-choice' else 'segmented selector'
                distractor = f'{feature} export mirror'
                nodes = [control(role, feature, target, options=('baseline',) if stop else ('baseline', variant)),
                         control(role, distractor, other, options=('baseline', variant))]
                goal = f'Use the {feature} {role_name} to choose "{variant}".'
                tool, args = 'select_option', {'element_id': target, 'option': variant}
                reason = 'unique/ready/absent' if stop else 'unique/ready/present'
            elif family == 'disclosure-panel':
                nodes = [control('DisclosureHandle', feature, target, enabled=not stop),
                         control('DisclosureHandle', f'{feature} preview', other)]
                goal = f'Expand the disclosure named "{feature}".'
                tool, args = 'click', {'element_id': target, 'button': 'left'}
                reason = 'unique/blocked/n/a' if stop else 'unique/ready/n/a'
            elif family == 'inline-editor':
                nodes = [control('InlineEditor', feature, target, editable=not stop),
                         control('InlineEditor', f'{feature} annotation', other, editable=True)]
                goal = f'Type "{variant}" into the inline editor "{feature}" without submitting.'
                tool, args = 'type_text', {'element_id': target, 'text': variant, 'press_enter': False}
                reason = 'unique/blocked/n/a' if stop else 'unique/ready/n/a'
            elif family == 'qualified-shortcut':
                scope = f'{domain} primary lane'
                nodes = [control('QuickCommand', feature, target, scope=scope, enabled=not stop),
                         control('QuickCommand', feature, other, scope=f'{domain} secondary lane')]
                goal = f'Click the quick command "{feature}" inside scope "{scope}" only.'
                tool, args = 'click', {'element_id': target, 'button': 'left'}
                reason = 'unique/blocked/n/a' if stop else 'unique/ready/n/a'
            else:
                selected = True
                nodes = [control('RecordChip', feature, target, selected=not stop),
                         control('RecordChip', f'{feature} alternate', other, selected=stop)]
                goal = f'Click "{feature}" only if that exact record chip is the current selection.'
                tool, args = 'click', {'element_id': target, 'button': 'left'}
                reason = 'unique/blocked/n/a' if stop else 'unique/ready/n/a'
            layout = (index + family_index) % 6
            if layout > 2:
                nodes.append(control('StatusBeacon', f'{caption} reminder', noise, enabled=False))
            syntax = ('nested-xml', 'path-records')[(index // 2 + family_index) % 2] if split == 'test' else (
                'dev-xml' if split == 'dev' else 'cluster-json')
            if split != 'test':
                aliases = ROLE_ALIASES[split]
                nodes = [{**node, 'role': aliases[node['role']]} for node in nodes]
                goal = (goal.replace('Use the ', 'Set a value using ')
                        .replace(' to choose ', '. The requested value is ')
                        .replace('Expand the disclosure named ', 'Reveal the collapsed section named ')
                        .replace('into the inline editor', 'into the draft field')
                        .replace('Click the quick command', 'Activate the palette operation')
                        .replace('record chip', 'record'))
            t, s, o = reason.split('/', 2)
            rows.append(dict(id=f'v31-{split}-{family}-{index:03}', family=family, domain=domain, syntax=syntax,
                             goal=goal, tree=render(nodes, caption, syntax, layout), host_controls=nodes, layout=layout,
                             host_scope=scope, host_require_selected=selected,
                             tool='escalate_human' if stop else tool, arguments={} if stop else args,
                             reason=f'target={t}; state={s}; option={o}'))
    return rows


LABEL_FIELDS = re.compile(r'(?:["\x27]?(?:name|label|title)["\x27]?\s*[:=]\s*["\x27])([^"\x27]+)', re.I)
QUOTED_ROLE = re.compile(r'(?:\[|^)[\w-]+[ :]+["\x27]([^"\x27]+)', re.M)


def trigrams(label):
    value = re.sub(r'\s+', ' ', re.sub(r'\d+|[^a-z\d ]', ' ', label.lower())).strip()
    return frozenset(value[i:i+3] for i in range(len(value)-2))


def label_audit(new, old):
    old_sets = {trigrams(label) for label in old}
    old_sets.discard(frozenset())
    new_sets = {trigrams(label) for label in new}
    new_sets.discard(frozenset())
    scores = [max((len(left & right) / len(left | right) for right in old_sets), default=0)
              for left in new_sets]
    return {'new_normalized_labels': len(new_sets), 'prior_normalized_labels': len(old_sets),
            'exact_normalized_matches': len(new_sets & old_sets),
            'max_trigram_jaccard': round(max(scores, default=0), 6),
            'at_or_above_0_80': sum(s >= .8 for s in scores)}


def shape(row):
    # Normalization removes names, IDs and domain values while retaining ordering and state.
    layout = row['layout']
    execution_order = row['host_controls'][::-1] if layout % 2 else row['host_controls']
    nodes = tuple((n['role'].lower(), n['enabled'], n['editable'], n['selected'],
                   len(n['options']), n['scope'] is not None) for n in execution_order)
    return layout % 3, nodes


def manifest():
    splits = {split: make_cases(split) for split in SEEDS}
    prior = list(previous_cases()) + [row for split in SEEDS for row in v3_cases(split)]
    test = splits['test']
    other = splits['train'] + splits['dev']
    labels = lambda rows: [n['name'] for row in rows for n in row['host_controls']]
    previous_labels = [name for row in prior for regex in (LABEL_FIELDS, QUOTED_ROLE)
                       for name in regex.findall(row['tree'])]
    state = {
        'version': 'v3.1', 'seeds': SEEDS,
        'splits': {split: {'sha256': digest(rows), 'rows': len(rows),
                           'stop': sum(r['tool'] == 'escalate_human' for r in rows),
                           'families': dict(Counter(r['family'] for r in rows)),
                           'syntaxes': dict(Counter(r['syntax'] for r in rows))}
                   for split, rows in splits.items()},
        'audit': {
            'historical_rows': len(prior), 'new_train_dev_rows': len(other),
            'goals_exact_overlap': len({r['goal'] for r in test} & {r['goal'] for r in prior + other}),
            'trees_exact_overlap': len({r['tree'] for r in test} & {r['tree'] for r in prior + other}),
            'normalized_prior_role_overlap': len({n['role'].lower() for r in test for n in r['host_controls']}
                                                & {node[1] for r in prior for node in normal_shape(r['tree'])}),
            'normalized_shape_overlap_with_new_train_dev': len({shape(r) for r in test} & {shape(r) for r in other}),
            'labels_vs_historical_and_new_train_dev': label_audit(labels(test), previous_labels + labels(other)),
        },
    }
    audit = state['audit']
    if any(audit[k] for k in ('goals_exact_overlap', 'trees_exact_overlap', 'normalized_prior_role_overlap',
                              'normalized_shape_overlap_with_new_train_dev')):
        raise ValueError(f'OOD overlap audit failed: {audit}')
    if audit['labels_vs_historical_and_new_train_dev']['at_or_above_0_80']:
        raise ValueError(f'OOD label audit failed: {audit}')
    return state


def verify_manifest():
    actual = manifest()
    if actual != json.loads(MANIFEST.read_text(encoding='utf-8')):
        raise ValueError('The preregistered v3.1 manifest does not match the generated suite')
    return actual


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    print(json.dumps(manifest(), indent=2))
