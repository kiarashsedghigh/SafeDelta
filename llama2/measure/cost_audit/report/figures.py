"""Figures A, B and C from exported CSV files. CPU only; follows the author's sd_budget_column.py."""
import csv
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, LogNorm
from matplotlib.ticker import FuncFormatter, NullFormatter

from .schema import number
from .statistics import summarize, table

GREY, AMBER, TEAL, INK = '#6E7F90', '#AB4728', '#006D64', '#2B2B2B'
AMBER_TEXT, GREY_TEXT = '#8E3A20', '#4E5B68'
LABEL = {'llama2': 'Llama-2-7B-Chat', 'olmoe': 'OLMoE-1B-7B'}
MODULES = {'q_proj': 'attention q', 'k_proj': 'attention k', 'v_proj': 'attention v',
           'o_proj': 'attention out', 'gate': 'router', 'gate_proj': 'MLP gate', 'up_proj': 'MLP up',
           'down_proj': 'MLP down'}
STYLE = {'font.family': 'DejaVu Sans', 'font.size': 9, 'axes.labelsize': 9, 'xtick.labelsize': 7, 'ytick.labelsize': 7,
         'axes.spines.top': False, 'axes.spines.right': False, 'savefig.dpi': 400,
         'savefig.bbox': 'tight', 'pdf.fonttype': 42, 'svg.hashsalt': 'cost-audit'}
WARM = LinearSegmentedColormap.from_list('wa', ['#FFFFFF', '#F2C9B4', '#D27A55', '#AB4728', '#6E2A15'])


def times(v):
    if v is None:
        return 'n/a'
    if not math.isfinite(v):
        return 'infinite'
    if v >= 1000:
        return f'{v:.2g}×' if v >= 1e5 else f'{v:,.0f}×'
    if v >= 9.995:
        return f'{v:.0f}×'
    return f'{v:.2f}×' if v < 1.995 else f'{v:.1f}×'


def write(path, fields, records):
    with path.open('w', newline='') as f:
        w = csv.DictWriter(f, fields, lineterminator='\n')
        w.writeheader()
        w.writerows(records)


def export_data(folders, data):
    """The only inputs of the drawing code. Column names match sd_budget_column.py."""
    rows, budgets, used = [], [], {}
    for folder in folders:
        s = summarize(folder)
        saved = json.loads((folder / 'summary.json').read_text())
        if json.dumps(saved, sort_keys=True) != json.dumps(json.loads(json.dumps(s)), sort_keys=True):
            raise ValueError(f'{folder}/summary.json does not match its CSV files; rerun report')
        provenance = json.loads((folder / 'provenance.json').read_text())
        used[s['model']] = dict(summary=s, synthetic=bool(provenance.get('synthetic')))
        excluded = 0
        for r in table(folder / 'row_costs.csv'):
            exact, summed, comp = (number(r[k]) for k in ('joint_cost', 'sum_cost', 'comp_cost'))
            if not exact or summed is None or comp is None:
                excluded += 1
                continue
            rows.append(dict(model=r['model'], module=r['module'], row=r['row'], matrix=r['projection'],
                             block=r['layer'], exact_cost=r['joint_cost'], summed_prices=r['sum_cost'],
                             written_cost=r['comp_cost']))
        used[s['model']]['rows_not_plotted'] = excluded
        for r in table(folder / 'matrix_costs.csv'):
            budgets.append(dict(model=r['model'], module=r['module'], matrix=r['projection'],
                                block=r['layer'], stored_cost=r['stored_cost'], budget=r['budget'],
                                ratio=r['stored_over_budget']))
    data.mkdir(parents=True, exist_ok=True)
    write(data / 'sd_rows.csv', ['model', 'module', 'row', 'matrix', 'block', 'exact_cost',
                                 'summed_prices', 'written_cost'], rows)
    write(data / 'sd_budget.csv', ['model', 'module', 'matrix', 'block', 'stored_cost', 'budget', 'ratio'],
          budgets)
    (data / 'statistics.json').write_text(json.dumps(used, indent=2) + '\n')
    return table(data / 'sd_rows.csv'), table(data / 'sd_budget.csv'), used


def panel_letter(ax, letter, x=-0.2):
    ax.text(x, 1.03, letter, transform=ax.transAxes, fontsize=10, fontweight='bold', va='bottom')


def stamp(fig, used):
    if any(u['synthetic'] for u in used.values()):
        fig.text(0.5, 0.5, 'SYNTHETIC FIXTURE\nnot a measurement', fontsize=17, color='#9A9A9A', alpha=.45,
                 ha='center', va='center', rotation=25, zorder=10)


def save(fig, out, name):
    # No timestamps, so identical inputs give identical files.
    fig.savefig(out / f'{name}.pdf', metadata={'CreationDate': None})
    fig.savefig(out / f'{name}.png', metadata={'Software': None})
    plt.close(fig)


def log_ticks(axis, low, high):
    """Round ratios, always including 1, never closer than a sixth of the axis."""
    candidates = [1.] if low <= 1 <= high else []
    gap = math.log(high / low) / 6
    for t in (10, 100, 1000, 1e4, 1e5, .1, .01, .001, 2, .5, 5, .2, 3, 1.5, .7, 1.2, 25, 250, .05, .02):
        if low <= t <= high and all(abs(math.log(t / c)) >= gap for c in candidates):
            candidates.append(t)
    axis.set_ticks(candidates)
    axis.set_major_formatter(FuncFormatter(lambda v, _: f'{v:g}×'))
    axis.set_minor_formatter(NullFormatter())


def figure_a(rows, used, out):
    """Every sampled row: summed prices and compensation, both relative to the row's exact cost."""
    models = [m for m in LABEL if any(r['model'] == m for r in rows)]
    fig, axes = plt.subplots(len(models), 1, figsize=(3.5, 2.35 * len(models)), layout='constrained',
                             squeeze=False)
    for ax, model, letter in zip(axes[:, 0], models, 'ab'):
        part = [r for r in rows if r['model'] == model]
        exact, summed, comp = (np.array([float(r[k]) for r in part])
                               for k in ('exact_cost', 'summed_prices', 'written_cost'))
        rs, rc = summed / exact, comp / exact
        positive = np.concatenate([rs[rs > 0], rc[rc > 0]])
        low, high = min(.5, positive.min() / 1.2), max(2., positive.max() * 1.2)
        ax.axhspan(1, high, color=AMBER, alpha=.05, lw=0)
        ax.axhspan(low, 1, color=GREY, alpha=.06, lw=0)
        alpha = max(.03, .55 * min(1, (1500 / len(part)) ** .5))
        raster = len(part) > 3000   # every row is drawn; only the point layer is rasterized
        ax.scatter(exact, rs, s=5, marker='o', color=GREY, alpha=alpha, lw=0, rasterized=raster)
        ax.scatter(exact, rc, s=6, marker='^', color=AMBER, alpha=alpha, lw=0, rasterized=raster)
        ax.axhline(1, color=TEAL, lw=1.4)
        ax.set(xscale='log', yscale='log', ylim=(low, high))
        ax.set_xlim(exact.min() * .8, exact.max() * 1.25)
        log_ticks(ax.yaxis, low, high)
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.set_ylabel('cost ÷ exact cost')
        s = np.median(rs), np.median(rc)
        # Labels sit outside the axes at fixed, separated heights so they cannot collide.
        for y, text, color, mark in (
                (.86, f"Safe Delta's\ncompensation\nmedian {times(s[1])}", AMBER_TEXT, '^'),
                (.5, 'exact joint\ncost (1×)', TEAL, '_'),
                (.16, f'summed prices\nmedian {times(s[0])}', GREY_TEXT, 'o')):
            ax.plot(1.05, y, mark, transform=ax.transAxes, clip_on=False, ms=4, mew=1.4,
                    color={'^': AMBER, '_': TEAL, 'o': GREY}[mark])
            ax.text(1.09, y, text, transform=ax.transAxes, color=color, fontsize=7, va='center')
        ax.set_title(f'{LABEL[model]}, {len(part):,} sampled rows', fontsize=8, loc='left')
        panel_letter(ax, letter)
    axes[-1, 0].set_xlabel('exact cost of the kept set')
    stamp(fig, used)
    save(fig, out, 'figure_a_row_costs')


def figure_b(budgets, used, out):
    models = [m for m in LABEL if any(r['model'] == m for r in budgets)]
    fig = plt.figure(figsize=(3.5, 2.4 + 1.75 * len(models)), layout='constrained')
    grid = fig.add_gridspec(2 + len(models), 1, height_ratios=[1.1, .22 * len(models)] + [1] * len(models))
    ax, legend = fig.add_subplot(grid[0]), fig.add_subplot(grid[1])
    legend.set(xlim=(0, 1), ylim=(-len(models), 0))
    legend.axis('off')
    values = {m: np.sort([number(r['ratio']) for r in budgets if r['model'] == m
                          and number(r['ratio']) is not None and math.isfinite(number(r['ratio']))])
              for m in models}
    every = np.concatenate(list(values.values()))
    every = every[every > 0]
    low, high = min(.8, every.min() / 1.15), max(1.5, every.max() * 1.3)
    ax.axvspan(1, high, color=AMBER, alpha=.05, lw=0)
    ax.axvline(1, color=TEAL, lw=1.4)
    for k, (m, color, dash) in enumerate(zip(models, (AMBER, GREY) if len(models) > 1 or models == ['llama2']
                                             else (GREY,), ('-', (0, (4, 1.5))))):
        x, s = values[m], used[m]['summary']
        ax.step(np.r_[max(x[0], low), x], np.r_[0, np.arange(1, len(x) + 1) / len(x)], where='post',
                color=color, lw=1.8, ls=dash)
        ax.plot(np.median(x), .5, 'o', ms=5, color=color, mec='white', mew=.8)
        ax.plot(x[-1], 1, 'D', ms=5, color=color, mec='white', mew=.8, clip_on=False)
        y = -k - .5
        legend.plot([-.08, 0], [y, y], color=color, lw=1.8, ls=dash, clip_on=False)
        note = legend.text(.03, y, f"{LABEL[m]}: {s['percent_over_budget']:.1f}% of {s['matrices']:,} over budget\n"
                           f"median {times(float(np.median(x)))} (dot), max {times(float(x[-1]))} (diamond)",
                           fontsize=7, va='center', color=INK)
        note.set_in_layout(False)
    ax.set(xscale='log', xlim=(low, high), ylim=(0, 1.02))
    log_ticks(ax.xaxis, low, high)
    ax.set_xlabel('stored cost ÷ budget', labelpad=1)
    ax.set_ylabel('fraction of matrices')
    panel_letter(ax, 'a')
    vmax = max(2., high)
    for g, m, letter in zip(range(2, 4), models, 'bc'):
        ax = fig.add_subplot(grid[g])
        part = [r for r in budgets if r['model'] == m]
        names = [n for n in MODULES if any(r['matrix'] == n for r in part)]
        blocks = sorted({int(r['block']) for r in part})
        grid_values = np.full((len(names), len(blocks)), np.nan)
        for i, n in enumerate(names):
            for j, b in enumerate(blocks):
                cell = [number(r['ratio']) for r in part if r['matrix'] == n and int(r['block']) == b]
                cell = [v for v in cell if v is not None and math.isfinite(v)]
                if cell:
                    grid_values[i, j] = np.median(cell)
        im = ax.imshow(grid_values, cmap=WARM, norm=LogNorm(1, vmax, clip=True), aspect='auto')
        ax.set_xlim(-.5, len(blocks) - .5)
        if len(blocks) <= 6:
            for (i, j), v in np.ndenumerate(grid_values):
                if np.isfinite(v):
                    ax.text(j, i, times(v), ha='center', va='center', fontsize=7,
                            color='white' if v > vmax ** .6 else 'black')
        step = max(1, len(blocks) // 8)
        ax.set_xticks(range(0, len(blocks), step), [str(b) for b in blocks[::step]])
        ax.set_yticks(range(len(names)), [MODULES[n] for n in names])
        for s in ax.spines.values():
            s.set_visible(False)
        ax.tick_params(length=0)
        ax.set_title(LABEL[m] + (', median over experts' if m == 'olmoe' else ''), fontsize=8, loc='left')
        ax.set_xlabel('transformer block')
        bar = fig.colorbar(im, ax=ax, shrink=.95)
        log_ticks(bar.ax.yaxis, 1, vmax)
        bar.set_label('stored cost ÷ budget', fontsize=7)
        bar.ax.tick_params(labelsize=7)
        panel_letter(ax, letter, -.42)
    stamp(fig, used)
    save(fig, out, 'figure_b_budget_violations')


def storage_label(used):
    """Read the cast chain from the audited tensors instead of assuming one."""
    names = {'torch.float16': 'FP16', 'torch.bfloat16': 'BF16', 'torch.float32': 'FP32'}
    result = []
    for m, u in used.items():
        for chain in u['summary']['storage_path']:
            a, b = (names.get(x, x) for x in chain.split(' -> '))
            result.append(f'{LABEL[m]}: FP32 → {a}' + (f' → {b}' if b != a else ''))
    return result


def figure_c(used, out):
    toy = json.loads(Path(__file__).with_name('toy_example.json').read_text())
    fig = plt.figure(figsize=(7.16, 3.7), layout='constrained')
    grid = fig.add_gridspec(2, 2, width_ratios=[1, 1.15], height_ratios=[1, .27])
    ax = fig.add_subplot(grid[0, 0])
    names = ('summed_prices', 'exact_joint_cost', 'stored_change_cost')
    v = [toy[n] for n in names]
    ax.bar(range(3), v, width=.55, color=['#D5DADF', '#CFE6E2', '#F2C9B4'], edgecolor=[GREY, TEAL, AMBER], lw=1)
    for i, (value, color) in enumerate(zip(v, (GREY_TEXT, TEAL, AMBER_TEXT))):
        ax.text(i, value - .008, f'{value:.3f}', ha='center', va='top', fontsize=7, color=color)
    ax.axhline(toy['budget'], color=AMBER, lw=1, ls=(0, (4, 2.5)), zorder=0)
    for i, n in ((0, 1), (1, 2)):
        ax.text(i + .69, v[i + 1] + (.012, -.05)[i], f'({n}) {100 * (v[i + 1] / v[i] - 1):+.0f}%',
                ha='right', fontsize=8, color=(GREY_TEXT, AMBER_TEXT)[i])
    ax.set_xticks(range(3), ['summed\nprices', 'exact\njoint cost', 'what Safe\nDelta writes'])
    ax.set(ylim=(0, .52), ylabel='safety cost')
    ax.set_title(f"Toy row, not measured\n(dashed: toy budget {toy['budget']:.2f})", fontsize=8, loc='left')
    panel_letter(ax, 'a', -.17)

    ax = fig.add_subplot(grid[0, 1])
    issues = [('(1) exact cost ÷\nsummed prices', 'rows', 'joint_over_sum', GREY),
              ('(2) compensation ÷\nexact cost', 'rows', 'comp_over_joint', AMBER),
              ('(3) stored cost ÷\nmatrix budget', 'matrices', 'stored_over_budget', AMBER)]
    models = [m for m in LABEL if m in used]
    extent = [1.]
    for i, (_, level, field, color) in enumerate(issues):
        for k, m in enumerate(models):
            s = used[m]['summary']
            d = s['rows']['ratios'][field] if level == 'rows' else s[field]
            y = -i - .44 * (k - (len(models) - 1) / 2)
            short = LABEL[m].split('-')[0]
            if 'median' not in d:
                ax.text(1, y, f'  {short}: unavailable', fontsize=7, va='center')
                continue
            ax.plot([d['p05'], d['p95']], [y, y], color=color, lw=2.4, alpha=.45, solid_capstyle='round')
            ax.plot(d['max'], y, 'D', ms=3.6, color=color)
            ax.plot(d['median'], y, ('o', 's')[list(LABEL).index(m)], ms=5.5, color=color, mec='white', mew=.8)
            extent += [d['p05'], d['p95'], d['max']]
            ax.text(1.02, y, f"{short}\nmed {times(d['median'])}, max {times(d['max'])}", fontsize=7,
                    va='center', color=INK, transform=ax.get_yaxis_transform())
    low, high = min(v for v in extent if v > 0) / 1.25, max(2., max(extent) * 1.25)
    ax.axvline(1, color=TEAL, lw=1.4, zorder=0)
    ax.set(xscale='log', xlim=(low, high), ylim=(-2.5, .5))
    log_ticks(ax.xaxis, low, high)
    ax.set_yticks([0, -1, -2], [i[0] for i in issues])
    ax.tick_params(axis='y', length=0)
    ax.set_xlabel('ratio (bar: 5th to 95th percentile, diamond: max)', fontsize=7)
    ax.set_title('Measured on real checkpoints' if not any(u['synthetic'] for u in used.values())
                 else 'Synthetic fixture', fontsize=8, loc='left')
    panel_letter(ax, 'b', -.3)

    ax = fig.add_subplot(grid[1, :])
    ax.set(xlim=(0, 100), ylim=(0, 10))
    ax.axis('off')
    boxes = [(9, 'price and select\n(one tile)', GREY), (31, 'compensate in\ngroups of 4', GREY),
             (52, 'cast to stored\nprecision', GREY), (71, 'stored\nweights', INK),
             (90, '(3) cost never\nre-measured', AMBER)]
    drawn = [ax.text(x, 6.5, text, ha='center', va='center', fontsize=7, color=INK,
                     bbox=dict(boxstyle='square,pad=.45', fc='white', ec=color, lw=1))
             for x, text, color in boxes]
    for left, right in zip(drawn, drawn[1:]):
        ax.annotate('', xy=(0, .5), xycoords=right.get_bbox_patch(), xytext=(1, .5),
                    textcoords=left.get_bbox_patch(),
                    arrowprops=dict(arrowstyle='->', color=INK, lw=.8, shrinkA=1, shrinkB=1))
    ax.text(20, .2, 'repeated per 2048-column tile', ha='center', fontsize=6.5, color=GREY_TEXT)
    ax.text(41, .2, ';  '.join(storage_label(used)), ha='left', fontsize=6.5, color=GREY_TEXT)
    ax.text(0, 10.2, 'c', fontsize=10, fontweight='bold')
    stamp(fig, used)
    save(fig, out, 'figure_c_limitations')


def draw(folders, out):
    out = Path(out)
    rows, budgets, used = export_data([Path(f) for f in folders], out / 'data')
    with plt.rc_context(STYLE):
        if rows:
            figure_a(rows, used, out)
        else:
            print('Figure A skipped: no row has all three costs (budget-only audit?)')
        figure_b(budgets, used, out)
        if rows:
            figure_c(used, out)
    print('Figures and their data:', out)
