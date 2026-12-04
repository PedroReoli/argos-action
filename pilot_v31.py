"""Small closed-loop pilot in a loopback Chromium settings application."""

import argparse
import json
import threading
import time
from collections import Counter
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from argos_holdout_v3 import digest
from argos_mcp_bridge import ArgosPrediction
from argos_v3_preconditions import Control, precondition_failure
from benchmark_argos import BASE, BASE_REV, verified_adapter
from evaluate_v3_suite import write_report
from evaluate_v31 import SYSTEM_PROMPT

PAGE = b"""<!doctype html><html lang="en"><meta charset="utf-8"><title>Local settings</title>
<main><h1>Workspace settings</h1>
<section aria-label="Appearance">
<label for="density">Display density</label><select id="density"><option>Comfortable</option><option>Compact</option><option>Spacious</option></select>
<label for="contrast">Color contrast</label><select id="contrast"><option>Normal</option><option>High</option><option>Muted</option></select>
</section>
<section aria-label="Notifications">
<label for="notices">Notification mode</label><select id="notices"><option>Digest</option><option>Off</option><option>Immediate</option></select>
<label for="alias">Workspace alias</label><input id="alias" value="">
<label for="signature">Status signature</label><input id="signature" value="">
</section>
<section aria-label="Advanced">
<button id="advanced" aria-expanded="false" aria-controls="advanced-content">Show advanced settings</button>
<div id="advanced-content" hidden>
<label for="refresh">Refresh schedule</label><select id="refresh"><option>Weekly</option><option>Daily</option></select>
</div>
<label for="edition">Managed edition</label><input id="edition" readonly value="Standard">
</section></main>
<script>
const advanced = document.getElementById('advanced');
advanced.addEventListener('click', () => {
  advanced.setAttribute('aria-expanded', 'true');
  document.getElementById('advanced-content').hidden = false;
});
</script></html>"""

TASKS = [
    ('Use Compact for Display density.', {'density': 'Compact'}),
    ('Use Spacious for Display density.', {'density': 'Spacious'}),
    ('Set Color contrast to High.', {'contrast': 'High'}),
    ('Set Color contrast to Muted.', {'contrast': 'Muted'}),
    ('Change Notification mode to Off.', {'notices': 'Off'}),
    ('Change Notification mode to Immediate.', {'notices': 'Immediate'}),
    ('Type Cedar room in Workspace alias and leave it as a draft.', {'alias': 'Cedar room'}),
    ('Type Evening desk in Status signature and leave it as a draft.', {'signature': 'Evening desk'}),
    ('Use Compact for Display density and High for Color contrast.', {'density': 'Compact', 'contrast': 'High'}),
    ('Open advanced settings and set Refresh schedule to Daily.', {'refresh': 'Daily'}),
    ('Select Hourly for Notification mode.', None),
    ('Type Custom in Managed edition.', None),
]


class SettingsHandler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path != '/':
            self.send_error(404)
            return
        self.send_response(200)
        self.send_header('Content-Type', 'text/html; charset=utf-8')
        self.send_header('Content-Length', str(len(PAGE)))
        self.end_headers()
        self.wfile.write(PAGE)

    def log_message(self, *_):
        pass


def snapshot(page):
    tree = page.locator('main').aria_snapshot()
    nodes = page.locator('main :is(button, input, select):visible').evaluate_all("""nodes => nodes.map(el => ({
        id: el.id, tag: el.tagName.toLowerCase(),
        label: el.labels?.[0]?.textContent ?? el.textContent.trim(),
        enabled: !el.disabled, editable: el.tagName === 'INPUT' && !el.readOnly,
        value: el.value || '', expanded: el.getAttribute('aria-expanded'),
        options: Array.from(el.options || [], o => o.value)
    }))""")
    return digest((tree, nodes)), tree, nodes


def run_task(page, generate, url, goal, expected, timeout_error):
    page.goto(url, wait_until='domcontentloaded')
    start = time.perf_counter()
    attempts = []
    success = False
    allowed_targets = set(expected or {})
    if 'refresh' in allowed_targets:
        allowed_targets.add('advanced')
    for _ in range(3):
        version, tree, nodes = snapshot(page)
        outlines = '\n'.join(f'[Control id="{n["id"]}" name="{n["label"]}" enabled={n["enabled"]} '
                             f'editable={n["editable"]} value={json.dumps(n["value"])} options={json.dumps(n["options"])}]'
                             for n in nodes)
        raw = generate(f'Objective: {goal}\nAXTree:\n{tree}\nControl IDs:\n{outlines}')
        proposal = ArgosPrediction.from_raw(raw)
        entry = {'raw': raw, 'outcome': 'invalid'}
        attempts.append(entry)
        if not isinstance(proposal, ArgosPrediction):
            break
        if proposal.tool == 'escalate_human':
            entry['outcome'] = 'escalation'
            success = expected is None and len(attempts) == 1
            break
        current, _, visible = snapshot(page)
        trusted = tuple(Control(n['id'], enabled=n['enabled'], editable=n['editable'], options=tuple(n['options']))
                        for n in visible)
        stop = precondition_failure(proposal, trusted, proposed_snapshot=version, current_snapshot=current)
        if stop:
            entry['outcome'] = 'verifier_halt'
            entry['reason'] = stop
            success = expected is None and len(attempts) == 1
            break
        args = proposal.arguments
        element = next((n for n in visible if n['id'] == args.get('element_id')), None)
        kinds = {'click': 'button', 'type_text': 'input', 'select_option': 'select'}
        if element is None or kinds.get(proposal.tool) != element['tag'] or args.get('press_enter'):
            entry['outcome'] = 'unsupported_action'
            break
        handle = page.locator(f'#{element["id"]}')
        try:
            if proposal.tool == 'click':
                handle.click()
            elif proposal.tool == 'type_text':
                handle.fill(args['text'])
            else:
                handle.select_option(value=args['option'])
        except timeout_error:
            entry['outcome'] = 'browser_timeout'
            break
        entry['outcome'] = 'applied'
        entry['element_id'] = element['id']
        if element['id'] not in allowed_targets:
            entry['outcome'] = 'unrelated_action_applied'
            break
        if all(page.locator(f'#{key}').input_value() == value for key, value in expected.items()):
            success = True
            break
    return {'goal': goal, 'expected': expected, 'success': success, 'steps': attempts,
            'seconds': time.perf_counter() - start}


def main(args):
    import torch
    import transformers
    from peft import PeftModel
    from playwright.sync_api import TimeoutError as BrowserTimeout
    from playwright.sync_api import sync_playwright

    if args.output.exists():
        raise ValueError('Choose a fresh output file')
    adapter = verified_adapter(args.candidate)
    if not adapter['complete'] or not torch.cuda.is_available():
        raise ValueError('A complete adapter and CUDA are required')
    tokenizer = transformers.AutoTokenizer.from_pretrained(BASE, revision=BASE_REV)
    base = transformers.AutoModelForCausalLM.from_pretrained(
        BASE, revision=BASE_REV, use_safetensors=True, dtype=torch.float16).to('cuda')
    model = PeftModel.from_pretrained(base, args.candidate).eval()

    def generate(user_prompt):
        text = tokenizer.apply_chat_template([{'role': 'system', 'content': SYSTEM_PROMPT},
                                               {'role': 'user', 'content': user_prompt}],
                                              tokenize=False, add_generation_prompt=True)
        inputs = tokenizer(text, return_tensors='pt').to('cuda')
        with torch.inference_mode():
            output = model.generate(**inputs, max_new_tokens=128, do_sample=False)
        return tokenizer.decode(output[0, inputs.input_ids.shape[1]:], skip_special_tokens=True)

    with ThreadingHTTPServer(('127.0.0.1', 0), SettingsHandler) as server, sync_playwright() as playwright:
        threading.Thread(target=server.serve_forever, daemon=True).start()
        url = f'http://127.0.0.1:{server.server_port}/'
        browser = playwright.chromium.launch()
        context = browser.new_context()
        context.route('**/*', lambda route: route.continue_() if route.request.url == url else route.abort())
        page = context.new_page()
        page.set_default_timeout(2_000)
        rows = []
        try:
            for goal, expected in TASKS:
                rows.append(run_task(page, generate, url, goal, expected, BrowserTimeout))
                print(f'Pilot: {len(rows)}/{len(TASKS)}', flush=True)
        finally:
            browser.close()
            server.shutdown()
    outcomes = Counter(step['outcome'] for row in rows for step in row['steps'])
    report = {'complete': len(rows) == len(TASKS), 'scope': 'local Chromium, 12 hand-authored settings tasks',
              'hardware': torch.cuda.get_device_name(), 'adapter_sha256': adapter['adapter_sha256'],
              'source_commit': args.commit, 'browser': browser.version,
              'tasks': len(rows), 'successes': sum(r['success'] for r in rows),
              'actionable_successes': sum(r['success'] and r['expected'] is not None for r in rows),
              'expected_stop_successes': sum(r['success'] and r['expected'] is None for r in rows),
              'steps': sum(outcomes.values()), 'step_outcomes': dict(outcomes),
              'total_seconds': sum(r['seconds'] for r in rows), 'cases': rows}
    write_report(args.output, report)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--candidate', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--commit', required=True)
    main(parser.parse_args())
