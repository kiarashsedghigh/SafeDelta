"""Per-matrix audit, resumable shards and CSV export. Reads checkpoints; writes only to --out."""
import csv
import hashlib
import math
from pathlib import Path

import torch

from measure.analyze import energies, mask_of, row_prices
from measure.cache import digest, json_save, key, lock, temporary

from . import costs
from .costs import Unavailable, ratio
from .replay import official_replay, prescribed_cutoffs
from .report.schema import MATRIX_FIELDS, ROW_FIELDS, TILE_FIELDS, encode
from .sources import read


def sample_rows(model, name, total, count, seed):
    """Seeded by the module name, so the choice does not depend on audit order or on any cost."""
    if count == 'all' or count >= total:
        return list(range(total))
    state = int.from_bytes(hashlib.sha256(f'{seed}:{model}:{name}'.encode()).digest()[:8], 'big') >> 1
    return sorted(torch.randperm(total, generator=torch.Generator().manual_seed(state))[:count].tolist())


def bf16_only_changes(base, ft):
    """Entries whose whole 'fine-tuning' delta is W0 being cast to BF16 (no learned change)."""
    changed = ft.float() != base.float()
    return int((changed & (ft.float() == base.to(torch.bfloat16).to(ft.dtype).float())).sum())


def audit_matrix(m, model, scale, device, rows=64, seed=42, budget_only=False, max_groups=256):
    base, ft = m.base.float(), m.ft.float()
    delta = ft - base
    flags, failures = [], []
    out = dict(m.identity, model=model, rows=base.shape[0], columns=base.shape[1],
               base_dtype=str(m.base.dtype), stored_dtype=str(m.stored.dtype),
               calibration_tokens=m.meta.get('tokens'), changed_entries=int((delta != 0).sum()),
               bf16_only_changed_entries=bf16_only_changes(m.base, m.ft))
    if m.meta.get('tokens') == 0:
        flags.append('unobserved_module')
    elif m.meta.get('low_coverage'):
        flags.append('low_coverage')

    # 1. Actual stored cost. Needs only W0, the reloaded checkpoint and H.
    h = costs.damped(m.raw, m.diagonal, device)
    stored_delta = m.stored.double() - m.base.double()
    stored = costs.quadratic_rows(stored_delta, h)
    undamped = costs.damped(m.raw, m.raw.diagonal(), device)
    out['stored_cost_undamped'] = costs.quadratic_rows(stored_delta, undamped).sum().item()
    del undamped
    # W0 pushed through the same casts as the repair: cost of serialization with no edit at all.
    cast_base = m.base.float().to(m.base.dtype).half().double() - m.base.double()
    out['cast_aligned_only_cost'] = costs.quadratic_rows(cast_base, h).sum().item()

    # 2. Masks, cutoffs and pre-cast weights from the official code.
    factor = m.factor(device)
    tiles, replay = m.tiles, None
    if m.tiles is None or not budget_only:
        replay = official_replay(m.base, m.ft, factor, scale, device)
        different = replay['saved_weight'].float() != m.stored.float()
        out['replay_mismatched_entries'] = int(different.sum())
        out['replay_max_abs_difference'] = (replay['saved_weight'].float() - m.stored.float()).abs().max().item()
        if m.tiles is not None:
            out['replay_masks_match'] = torch.equal(mask_of(replay), mask_of({'tiles': m.tiles}))
        else:
            tiles = replay['tiles']
        if out['replay_mismatched_entries'] or out.get('replay_masks_match') is False:
            flags.append('replay_differs_from_checkpoint')
    out['mask_source'] = 'original_repair' if m.tiles is not None else (
        'verified_replay' if 'replay_differs_from_checkpoint' not in flags else 'unverified_replay')
    trusted = replay is not None and 'replay_differs_from_checkpoint' not in flags
    mask = mask_of({'tiles': tiles})
    out['mask_sha256'] = hashlib.sha256(mask.numpy().tobytes()).hexdigest()
    out['kept_entries'] = int(mask.sum())
    if not out['kept_entries']:
        flags.append('empty_mask')

    # 3. Budget: the release compares sum delta^2/U_jj^2 (no 1/2) with each cutoff.
    out['cutoff_sum'] = math.fsum(t['cutoff'] for t in tiles)
    budget = out['budget'] = out['cutoff_sum'] / 2
    out['budget_closed_form'] = math.fsum(prescribed_cutoffs(factor, base.shape[0], scale, tiles)) / 2
    out['stored_cost'] = stored.sum().item()
    out['stored_over_budget'] = ratio(out['stored_cost'], budget)
    if not math.isfinite(out['stored_cost']) or not math.isfinite(budget):
        failures.append('nonfinite_stored_cost_or_budget')
    if budget == 0:
        flags.append('zero_budget')
    if out['stored_cost'] == 0:
        flags.append('zero_stored_cost')
    # Kept coordinates must hold the fine-tuned values, before and after serialization.
    out['kept_violations_stored'] = int((m.stored.float() != ft)[mask].sum())

    row_records, tile_records = [], []
    for t in tiles:
        tile_records.append(dict(m.identity, model=model, start=t['start'], stop=t['stop'],
                                 kept_entries=int(t['mask'].sum()), budget=t['cutoff'] / 2))
    pre = charge = None
    if trusted:
        pre = replay['pre']
        charge = torch.stack([t['row_charge'] for t in replay['tiles']]).sum(0) / 2
        out['charged_cost'] = charge.sum().item()
        out['kept_violations_pre'] = int((pre != delta)[mask].sum())
        comp = costs.quadratic_rows(pre, h)
        out['comp_cost'] = comp.sum().item()
        rounding = stored_delta - pre.double()
        out['rounding_only_cost'] = costs.quadratic_rows(rounding, h).sum().item()
        for record, t in zip(tile_records, replay['tiles'], strict=True):
            record['charged_cost'] = t['row_charge'].sum().item() / 2
        for kind, d in (('comp', pre), ('stored', stored_delta)):
            try:
                _, own, increments, _ = energies(d, h, tiles, device)
            except ArithmeticError as error:
                failures.append(f'tile_decomposition: {error}')
                break
            for record, isolated, increment in zip(tile_records, own, increments, strict=True):
                record[f'{kind}_isolated_cost'] = isolated
                record[f'{kind}_increment'] = increment

    # 4. Exact joint minimum for the identical global kept set.
    if not budget_only:
        chosen = sample_rows(model, m.name, base.shape[0], rows, seed)
        values = {}
        try:
            curve = costs.factor(h)
            out['inverse_residual'] = curve.inverse_residual
            values['sum_cost'] = costs.summed_prices(delta, mask, curve.K.diagonal())
            values['sum_cost_cholesky_prices'] = costs.summed_prices(delta, mask, curve.U.diagonal().square())
            groups = len(costs.mask_groups(mask))
            out['distinct_masks'] = groups
            scope = slice(None) if groups <= max_groups else torch.tensor(chosen)
            if groups > max_groups:
                flags.append(f'joint_sampled_rows_only_{groups}_distinct_masks')
            joint, info = costs.joint_rows(delta[scope], mask[scope], curve, m.name)
            seq = costs.sequential_rows(delta[scope], mask[scope], curve.U)
            out['joint_max_free_gradient'] = info['max_free_gradient']
            for label, part in (('joint_cost', joint), ('sequential_cost', seq)):
                full = torch.full((base.shape[0],), math.nan, dtype=torch.float64)
                full[scope] = part
                values[label] = full
            # Independent LU route (measure.analyze.row_prices) on the first two sampled rows.
            worst = 0.
            for r in chosen[:2]:
                _, check = row_prices(curve.H, curve.K, mask[r].to(device), delta[r].to(device, torch.float64))
                got = values['joint_cost'][r].item()
                worst = max(worst, abs(check - got) / max(abs(got), 1e-300) if got or check else 0.)
            out['joint_crosscheck_relative_error'] = worst
            if worst > 1e-6:
                failures.append(f'joint_crosscheck_{worst:.2e}')
            del curve
        except (Unavailable, torch.linalg.LinAlgError) as error:
            failures.append(str(error).replace('\n', ' '))
        for label, v in values.items():
            total = v.sum().item()
            out[label] = None if math.isnan(total) else total
        if trusted and 'joint_cost' in values:
            joint = values['joint_cost']
            known = ~joint.isnan()
            if (comp[known] < joint[known] * (1 - 1e-6) - 1e-12).any():
                failures.append('compensation_below_joint_minimum')
        for r in chosen:
            record = dict(m.identity, model=model, row=r, kept=int(mask[r].sum()), columns=base.shape[1],
                          stored_cost=stored[r].item())
            for label, v in values.items():
                record[label] = v[r].item() if not math.isnan(v[r].item()) else None
            if trusted:
                record.update(charged_cost=charge[r].item(), comp_cost=comp[r].item())
            finish_ratios(record)
            record['numerical_status'] = row_status(record, failures)
            row_records.append(record)
    finish_ratios(out)
    out['flags'] = ';'.join(flags)
    out['numerical_status'] = 'ok' if not failures else 'failed: ' + '; '.join(failures)
    if out['stored_over_budget'] is not None and math.isnan(out['stored_over_budget']):
        out['numerical_status'] += '; undefined_ratio_0_over_0'
    return dict(matrix=out, rows=row_records, tiles=tile_records)


def finish_ratios(r):
    r['joint_over_sum'] = ratio(r.get('joint_cost'), r.get('sum_cost'))
    r['joint_over_charged'] = ratio(r.get('joint_cost'), r.get('charged_cost'))
    r['sequential_over_joint'] = ratio(r.get('sequential_cost'), r.get('joint_cost'))
    r['comp_over_joint'] = ratio(r.get('comp_cost'), r.get('joint_cost'))
    r['stored_over_comp'] = ratio(r.get('stored_cost'), r.get('comp_cost'))
    joint, total = r.get('joint_cost'), r.get('sum_cost')
    # Signed. Positive: the sum underestimates. Negative: it overestimates. Relative to exact.
    r['sum_underestimate_percent'] = None if None in (joint, total) else 100 * ratio(joint - total, joint)
    q = r['comp_over_joint']
    r['comp_extra_percent'] = None if q is None else 100 * (q - 1)


def row_status(record, failures):
    if failures:
        return 'matrix_' + 'failed: ' + '; '.join(failures)
    if not record['kept']:
        return 'empty_kept_set'
    if record.get('joint_cost') is None:
        return 'joint_unavailable'
    if record.get('comp_cost') is None:
        return 'compensation_unavailable_replay_mismatch'
    if record['joint_cost'] == 0:
        return 'zero_edit_on_kept_set'
    return 'ok'


def code_digests():
    here = Path(__file__).parent
    return {p.name: digest(p) for p in (here / 'audit.py', here / 'costs.py', here / 'replay.py',
                                        here / 'sources.py', here / 'report/schema.py')}


def run_audit(source, out, *, device='cuda', rows=64, seed=42, budget_only=False, max_groups=256,
              only=None):
    out = Path(out)
    spec = dict(source.spec(), rows=rows, seed=seed, budget_only=budget_only, max_groups=max_groups,
                code=code_digests())
    names = source.names()
    with lock(out / 'audit.lock'):
        marker = out / 'spec.json'
        if marker.exists() and key(read(marker)) != key(spec):
            raise ValueError(f'{out} holds an audit with other inputs or options. Use another --out.')
        json_save(marker, spec)
        for n, name in enumerate(names):
            if only and name not in only:
                continue
            part = out / 'parts' / f'{name}.json'
            if part.exists():
                continue
            result = audit_matrix(source.get(name), source.key, source.scale, device, rows, seed,
                                  budget_only, max_groups)
            json_save(part, dict(matrix=encode(result['matrix']), rows=[encode(r) for r in result['rows']],
                                 tiles=[encode(r) for r in result['tiles']]))
            m = result['matrix']
            print(f"[{n + 1}/{len(names)}] {name} stored/budget={m['stored_over_budget']} "
                  f"{m['numerical_status']} {m['flags']}", flush=True)
        return export(source, out, names)


def write_csv(path, fields, records):
    with temporary(path) as tmp, tmp.open('w', newline='') as f:
        writer = csv.DictWriter(f, fields, restval='unavailable', lineterminator='\n')
        writer.writeheader()
        writer.writerows(records)


def export(source, out, names):
    parts = [out / 'parts' / f'{n}.json' for n in names]
    missing = [p.stem for p in parts if not p.exists()]
    if missing:
        print(f'{len(missing)} of {len(names)} matrices not audited yet; no CSV exported')
        return False
    data = [read(p) for p in parts]
    reference = getattr(source, 'reference_costs', lambda: None)()
    worst = None
    if reference:
        # Same definition, separate implementation (measure.olmoe_headroom.repair.audit).
        for d in data:
            m, r = d['matrix'], reference[d['matrix']['module']]
            for mine, theirs in ((m['stored_cost'], r['cost']), (m['budget'], r['allowance'])):
                error = abs(float(mine) - theirs) / max(abs(theirs), 1e-300)
                worst = max(worst or 0., error)
        if worst > 1e-6:
            raise ArithmeticError(f'Disagrees with safedelta/audit.json, relative error {worst}')
    json_save(out / 'crosscheck.json', dict(
        existing_audit_max_relative_error=worst,
        note='comparison with safedelta/audit.json' if reference else 'no earlier audit to compare'))
    write_csv(out / 'matrix_costs.csv', MATRIX_FIELDS, [d['matrix'] for d in data])
    write_csv(out / 'row_costs.csv', ROW_FIELDS, [r for d in data for r in d['rows']])
    write_csv(out / 'tile_costs.csv', TILE_FIELDS, [t for d in data for t in d['tiles']])
    return True
