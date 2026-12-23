"""Safe Delta cost audit. Run from llama2/. See measure/cost_audit/README.md."""
import argparse
import json
import tarfile
from pathlib import Path

EXPORTS = ('matrix_costs.csv', 'row_costs.csv', 'tile_costs.csv', 'summary.json', 'provenance.json',
           'crosscheck.json', 'spec.json')


def report(out):
    from .report.statistics import write_summary
    s = write_summary(out)
    d = s['stored_over_budget']
    print(json.dumps({k: s.get(k) for k in ('model', 'matrices', 'matrices_over_budget',
                     'percent_over_budget', 'total_stored_over_total_budget', 'maximum',
                     'matrix_status', 'flags')}, indent=2))
    print('stored / budget:', {k: d.get(k) for k in ('min', 'median', 'mean', 'p90', 'p95', 'p99', 'max')})


def audit(source, a, options):
    from .audit import run_audit
    from .provenance import write_provenance
    only = set(a.only.split(',')) if a.only else None
    if run_audit(source, a.out, device=a.device, only=only, **options):
        report(a.out)
        write_provenance(source, a.out, options)
        print('Results:', a.out)


def rows_option(value):
    return value if value == 'all' else int(value)


def main():
    p = argparse.ArgumentParser(prog='python -m measure.cost_audit', description=__doc__)
    sub = p.add_subparsers(dest='stage', required=True)
    sub.add_parser('verify-original', help='Fail if any file of safe-delta-moe was modified')
    q = sub.add_parser('olmoe-preflight', help='Write protocol.json without MMLU or Llama Guard')
    q.add_argument('--run', type=Path, required=True)
    q.add_argument('--scale', type=float, default=.11)
    q.add_argument('--revision', help='Hub commit; resolved from main and recorded if omitted')
    for name in ('audit-llama', 'audit-olmoe'):
        q = sub.add_parser(name)
        q.add_argument('--run', type=Path, required=True)
        q.add_argument('--out', type=Path, required=True)
        q.add_argument('--device', default='cuda')
        q.add_argument('--rows', type=rows_option, default=64, help="Rows sampled per matrix, or 'all'")
        q.add_argument('--seed', type=int, default=42)
        q.add_argument('--budget-only', action='store_true', help='Skip exact joint costs')
        q.add_argument('--max-groups', type=int, default=256,
                       help='Above this many distinct masks, solve only the sampled rows')
        q.add_argument('--only', help='Comma-separated module names (partial run, no CSV export)')
        if name == 'audit-llama':
            q.add_argument('--repaired', required=True, help='Directory written by run_safedelta.py')
            q.add_argument('--scale', type=float, required=True, help='The --scale given to run_safedelta.py')
            q.add_argument('--samples', type=int, default=128)
            q.add_argument('--cache', default='runs/curvature')
            q.add_argument('--curvature', help='Explicit curvature directory from measure.run prepare')
            q.add_argument('--model-revision', help='Hub commit of the aligned model, for the record')
            q.add_argument('--world-size', type=int, help='Training ranks, for the record')
    q = sub.add_parser('report', help='Recompute summary.json from the CSV files')
    q.add_argument('--out', type=Path, required=True)
    q = sub.add_parser('figures', help='Regenerate figure data and all figures. No GPU')
    q.add_argument('--inputs', type=Path, nargs='+', required=True, help='One audit directory per model')
    q.add_argument('--out', type=Path, required=True)
    q = sub.add_parser('export', help='Pack CSV, JSON and figures for download')
    q.add_argument('--inputs', type=Path, nargs='+', required=True)
    q.add_argument('--figures', type=Path)
    q.add_argument('--archive', type=Path, required=True)
    a = p.parse_args()

    if a.stage == 'verify-original':
        from .provenance import BASE_COMMIT, original_changes
        changed = original_changes()
        if changed:
            raise SystemExit(f'Files of the original branch were modified: {changed}')
        print(f'All files of safe-delta-moe ({BASE_COMMIT}) are unmodified')
    elif a.stage == 'olmoe-preflight':
        from measure.cache import lock
        from .olmoe_protocol import cost_only_preflight
        with lock(a.run / '.stage.lock'):
            cost_only_preflight(a.run, a.scale, a.revision)
    elif a.stage in ('audit-llama', 'audit-olmoe'):
        import torch
        from .sources import Llama, Olmoe
        options = dict(rows=a.rows, seed=a.seed, budget_only=a.budget_only, max_groups=a.max_groups)
        with torch.no_grad():
            source = Olmoe(a.run) if a.stage == 'audit-olmoe' else Llama(
                a.run, a.repaired, a.scale, a.samples, a.cache, a.curvature, a.model_revision, a.world_size)
            audit(source, a, options)
        if torch.cuda.is_available():
            print(f'Peak CUDA reserved: {torch.cuda.max_memory_reserved() / 2**30:.2f} GiB')
    elif a.stage == 'report':
        report(a.out)
    elif a.stage == 'figures':
        from .report.figures import draw
        draw(a.inputs, a.out)
    else:
        a.archive.parent.mkdir(parents=True, exist_ok=True)
        with tarfile.open(a.archive, 'w:gz') as tar:
            for folder in a.inputs:
                name = json.loads((folder / 'summary.json').read_text())['model']
                for f in EXPORTS:
                    tar.add(folder / f, f'{name}/{f}')
            if a.figures:
                tar.add(a.figures, 'figures')
        print(f'{a.archive}: {a.archive.stat().st_size / 2**20:.1f} MiB')


if __name__ == '__main__':
    main()
