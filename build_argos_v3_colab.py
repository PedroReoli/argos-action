"""Build a private Colab notebook from the committed source of a v3 branch."""

import argparse
import base64
import hashlib
import json
import subprocess
from pathlib import Path


FILES = (
    'argos_holdout_v3.py', 'argos_v3_corpus.py', 'argos_holdout.py', 'argos_escalation_corpus.py',
    'argos_evidence_corpus.py', 'argos_mcp_bridge.py', 'benchmark_argos.py', 'evaluate_argos.py',
    'evaluate_v3_suite.py', 'train_argos_lora.py', 'train_argos_v3.py', 'run_v3_experiments.py', 'report_v3.py',
    'data/metadata/hashes.json', 'data/metadata/v3-manifest.json',
)


def cell(kind, text):
    row = {'cell_type': kind, 'metadata': {}, 'source': text.splitlines(keepends=True)}
    if kind == 'code':
        row.update(execution_count=None, outputs=[])
    return row


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, default=Path('.argos-interview/Argos_v3_Colab.ipynb'))
    p.add_argument('--revision', default='HEAD')
    args = p.parse_args()
    commit = subprocess.check_output(['git', 'rev-parse', args.revision + '^{commit}'], text=True).strip()
    bundle = subprocess.check_output(['git', 'archive', '--format=zip', commit, *FILES])
    payload, sha = base64.b64encode(bundle).decode('ascii'), hashlib.sha256(bundle).hexdigest()
    cells = [cell('markdown', f'# Argos v3 no Colab\n\nCódigo do commit `{commit}`. Use GPU e autorize o Drive para salvar logs, checkpoints e relatórios. O notebook lê os artefatos públicos fixados por revisão. Ele não publica resultados.'),
             cell('code', "import subprocess\nsubprocess.run(['nvidia-smi'], check=True)"),
             cell('code', '%pip install -q transformers==4.56.2 peft==0.17.1 datasets==4.1.1 bitsandbytes==0.48.1 accelerate==1.16.0 matplotlib==3.10.7'),
             cell('code', f'''from base64 import b64decode
from io import BytesIO
from hashlib import sha256
from pathlib import Path
from shutil import copyfile
from zipfile import ZipFile
import json
from huggingface_hub import hf_hub_download
from google.colab import drive

drive.mount('/content/drive')
workspace = Path('/content/argos-v3-{commit[:8]}')
workspace.mkdir(exist_ok=True)
bundle = b64decode({payload!r})
assert sha256(bundle).hexdigest() == {sha!r}
with ZipFile(BytesIO(bundle)) as archive:
    archive.extractall(workspace)
manifest = json.loads((workspace / 'data/metadata/hashes.json').read_text())
for split in ('train', 'test'):
    name = split + '.jsonl'
    path = hf_hub_download('pedroreoli/argos-computer-use-mcp', name, repo_type='dataset',
                           revision='e3e935409dff2ffb640c80a43fde273e5ef78d9e')
    assert sha256(Path(path).read_bytes()).hexdigest() == manifest[split]['sha256']
    copyfile(path, workspace / 'data' / name)
'''), cell('code', f'''from datetime import datetime, timezone
import sys
if 'job' in globals() and job.poll() is None:
    raise RuntimeError('Argos v3 is already running')
output = Path('/content/drive/MyDrive/Argos-v3') / datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
output.parent.mkdir(parents=True, exist_ok=True)
progress = output.with_suffix('.log')
flags = []  # Optional: --grid, --full, --latency, or --stop-after baseline
with progress.open('w') as log:
    job = subprocess.Popen([sys.executable, '-u', 'run_v3_experiments.py', '--commit', {commit!r},
                            '--output', str(output), *flags], cwd=workspace, stdout=log,
                           stderr=subprocess.STDOUT, start_new_session=True)
print('Run:', output)
'''), cell('code', '''print('Process exit:', job.poll())
print(progress.read_text(errors='replace')[-2400:])
for p in sorted(output.glob('*.log'))[-8:]:
    with p.open('rb') as stream:
        stream.seek(max(0, p.stat().st_size - 1200))
        print(p.name, stream.read().decode(errors='replace').splitlines()[-1:])
''')]
    notebook = {'nbformat': 4, 'nbformat_minor': 0, 'metadata': {'accelerator': 'GPU',
                'kernelspec': {'display_name': 'Python 3', 'name': 'python3'}}, 'cells': cells}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(notebook, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    print(args.output)


if __name__ == '__main__':
    main()
