"""Every reported number, recomputed from the exported CSV files alone."""
import csv
import json
import math
from pathlib import Path

import numpy as np

from .schema import INFINITE, UNDEFINED, number

QUANTILES = {'min': 0, 'p05': 5, 'p10': 10, 'p25': 25, 'median': 50, 'p75': 75, 'p90': 90, 'p95': 95,
             'p99': 99, 'max': 100}


def table(path):
    with Path(path).open(newline='') as f:
        return list(csv.DictReader(f))


def distribution(values):
    """Linear-interpolated percentiles over finite values. Everything else is counted, not dropped."""
    parsed = [number(v) for v in values]
    finite = np.array([v for v in parsed if v is not None and math.isfinite(v)], dtype=float)
    result = dict(n=len(parsed), finite=len(finite),
                  infinite=sum(v in (INFINITE, '-inf') for v in values),
                  undefined=sum(v == UNDEFINED for v in values),
                  unavailable=sum(v is None for v in parsed) - sum(v == UNDEFINED for v in values))
    if len(finite):
        result.update({k: float(np.percentile(finite, q)) for k, q in QUANTILES.items()},
                      mean=float(finite.mean()), above_one=int((finite > 1).sum()),
                      below_one=int((finite < 1).sum()))
    return result


def total(records, field):
    values = [number(r[field]) for r in records]
    return None if not values or any(v is None for v in values) else math.fsum(values)


def divide(a, b):
    return None if a is None or not b else a / b


def summarize(folder):
    folder = Path(folder)
    matrices, rows = table(folder / 'matrix_costs.csv'), table(folder / 'row_costs.csv')
    model, = {r['model'] for r in matrices}
    ratios = [r['stored_over_budget'] for r in matrices]
    defined = [(number(v), r) for v, r in zip(ratios, matrices) if number(v) is not None]
    exceed = [r for v, r in defined if v > 1]
    result = dict(model=model, matrices=len(matrices),
                  matrices_with_defined_ratio=len(defined), matrices_over_budget=len(exceed),
                  percent_over_budget=100 * len(exceed) / len(defined) if defined else None,
                  stored_over_budget=distribution(ratios))
    if defined:
        # An infinite ratio (positive cost on a zero budget) is reported as the maximum if present.
        _, worst = max(defined, key=lambda pair: pair[0])
        result['maximum'] = {k: worst[k] for k in ('module', 'layer', 'projection', 'expert', 'budget',
                                                   'stored_cost', 'stored_over_budget')}
    fields = ('budget', 'charged_cost', 'sum_cost', 'joint_cost', 'sequential_cost', 'comp_cost',
              'stored_cost', 'rounding_only_cost', 'cast_aligned_only_cost')
    totals = {f: total(matrices, f) for f in fields}
    result['totals'] = totals
    result['total_stored_over_total_budget'] = divide(totals['stored_cost'], totals['budget'])
    # Successive differences over the total budget. They telescope to stored/budget exactly.
    chain = [('selection_charge', None, 'charged_cost'), ('pricing_vs_joint', 'charged_cost', 'joint_cost'),
             ('column_order', 'joint_cost', 'sequential_cost'),
             ('groups_of_four_and_fp32', 'sequential_cost', 'comp_cost'),
             ('serialization', 'comp_cost', 'stored_cost')]
    result['stage_contributions_over_budget'] = {
        label: (None if totals[b] is None or (a and totals[a] is None)
                else divide(totals[b] - (totals[a] if a else 0.), totals['budget'])) for label, a, b in chain}
    names = ('joint_over_sum', 'sum_underestimate_percent', 'joint_over_charged', 'sequential_over_joint',
             'comp_over_joint', 'comp_extra_percent', 'stored_over_comp')
    result['matrix_ratios'] = {n: distribution([r[n] for r in matrices]) for n in names}
    under = [number(r['joint_over_sum']) for r in rows]
    under = [v for v in under if v is not None]
    result['rows'] = dict(sampled=len(rows), status=counts(rows, 'numerical_status'),
                          sum_underestimates=sum(v > 1 for v in under),
                          sum_overestimates=sum(v < 1 for v in under), sum_exact=sum(v == 1 for v in under),
                          ratios={n: distribution([r[n] for r in rows]) for n in names})
    result['matrix_status'] = counts(matrices, 'numerical_status')
    flags = {}
    for r in matrices:
        for f in filter(None, r['flags'].split(';')):
            flags[f] = flags.get(f, 0) + 1
    result['flags'] = flags
    result['mask_source'] = counts(matrices, 'mask_source')
    result['storage_path'] = counts([dict(p=f"{r['base_dtype']} -> {r['stored_dtype']}") for r in matrices], 'p')
    result['max_budget_closed_form_relative_error'] = max(
        (abs(number(r['budget_closed_form']) / number(r['budget']) - 1) for r in matrices
         if number(r['budget'])), default=None)
    result['method'] = 'percentiles: numpy linear interpolation over finite values; see README 2.4'
    return result


def counts(records, field):
    result = {}
    for r in records:
        result[r[field]] = result.get(r[field], 0) + 1
    return result


def write_summary(folder):
    result = summarize(folder)
    (Path(folder) / 'summary.json').write_text(json.dumps(result, indent=2, allow_nan=True) + '\n')
    return result
