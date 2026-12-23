"""What the numbers were computed from, plus proof that the baseline code is untouched."""
import importlib.metadata
import platform
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import torch

from measure.cache import ROOT, commit, digest, json_save

BASE_COMMIT = '7c92f39'      # tip of safe-delta-moe that this branch starts from
RELEASE_COMMIT = '5440b6f'   # last commit before any measurement code touched the runner
OURS = 'llama2/measure/cost_audit/'
PACKAGES = ('torch', 'transformers', 'accelerate', 'safetensors', 'numpy', 'tokenizers', 'datasets',
            'peft', 'sentencepiece', 'huggingface-hub', 'matplotlib')
CURVATURE = ('H = (2/n) sum over calibration sequences and tokens of x x^T, n = forward calls. Zero '
             'diagonals become 1, then 1% of the mean diagonal is added. Cost = 1/2 d H d. Each selected '
             'entry is charged delta^2/U_jj^2 without 1/2, U^T U = H^-1, so budget = 1/2 sum of cutoffs.')


def git(*args):
    return subprocess.run(['git', *args], cwd=ROOT, text=True, capture_output=True, check=True).stdout


def original_changes():
    """Tracked files outside this package that differ from safe-delta-moe, uncommitted edits included."""
    changed = git('diff', '--name-only', BASE_COMMIT, '--', ':/').split()
    return [p for p in changed if not p.startswith(OURS)]


def version(name):
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def write_provenance(source, out, options, synthetic=False):
    out = Path(out)
    outputs = [p for p in ('matrix_costs.csv', 'row_costs.csv', 'tile_costs.csv', 'summary.json')
               if (out / p).exists()]
    cuda = torch.cuda.is_available()
    json_save(out / 'provenance.json', dict(
        source.provenance(), synthetic=synthetic, written_at=datetime.now(timezone.utc).isoformat(),
        source_commit=commit(), baseline_commit=BASE_COMMIT, release_commit=RELEASE_COMMIT,
        original_files_changed=original_changes(), audit_dirty=bool(git('status', '--porcelain')),
        datasets={k: dict(path=str(Path(p).relative_to(ROOT) if Path(p).is_relative_to(ROOT) else p),
                          sha256=digest(p)) for k, p in source.dataset.items()},
        repair=dict(scale=source.scale, blocksize=2048, compensation_group=4, damping=0.01,
                    runner_sha256=digest(ROOT / 'safedelta/safedelta_runner.py')),
        curvature_convention=CURVATURE, audit_options=options,
        audit_precision='float64 quadratics and solves; float32 official replay',
        versions={p: version(p) for p in PACKAGES}, python=platform.python_version(),
        cuda=torch.version.cuda, gpu=torch.cuda.get_device_name() if cuda else None,
        outputs={p: digest(out / p) for p in outputs}))
