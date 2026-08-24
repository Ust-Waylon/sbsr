"""Build markdown tables and figures from results/corrected/*.json."""
import argparse
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
DATASETS = ('yoochoose64', 'retailrocket', 'diginetica')
MODELS = ('SASRec', 'MiaSRec', 'Atten-Mixer+')
TARGETS = ('0.5', '0.7', '0.9')
MAIN_METHODS = ('Top-K', 'Naive', 'Naive-TS', 'LCSC', 'RASC')
DIST_METHODS = ('LCSC', 'RASC')


def load_payloads(in_dir):
    by_key = {}
    for path in sorted(Path(in_dir).glob('*.json')):
        data = json.loads(path.read_text())
        by_key[(data['dataset'], data['model'])] = data
    return by_key


def _fmt_pct(x):
    return f'{x * 100:.1f}%'


def _fmt_sz(x):
    return f'{x:.1f}'


def _fmt_metric(x):
    if x is None:
        return '--'
    return f'{x:.4f}'


def table_rq12(payloads):
    lines = [
        '# Evaluation-protocol results',
        '',
        'Protocol: \(T\) fit on validation, \(\gamma\) fit on calibration, '
        r'\(\lambda=0.02\), \(k_{\mathrm{reg}}=5\), '
        r'prespecified \(1-\alpha \in \{0.5, 0.7, 0.9\}\).',
        'Top-K uses the smallest \(K\) with validation HR@\(K \ge\) target, then evaluated on test.',
        '',
        '## RQ1 / RQ2 — hit rate and average set size',
        '',
    ]
    for target in TARGETS:
        lines.append(f'### Target \(1-\\alpha = {target}\)')
        lines.append('')
        header = ['Dataset', 'Method']
        for model in MODELS:
            header += [f'{model} HR', f'{model} AvgSz']
        lines.append('| ' + ' | '.join(header) + ' |')
        lines.append('|' + '|'.join(['---'] * len(header)) + '|')
        for ds in DATASETS:
            for i, method in enumerate(MAIN_METHODS):
                row = [f'**{ds}**' if i == 0 else '', method]
                for model in MODELS:
                    payload = payloads.get((ds, model))
                    if payload is None:
                        row += ['--', '--']
                        continue
                    rec = payload['results'][target][method]
                    row += [_fmt_pct(rec['coverage']), _fmt_sz(rec['avg_set_size'])]
                    if method == 'Top-K':
                        row[-1] = f"{rec['avg_set_size']:.1f} (K={rec.get('K', '?')})"
                lines.append('| ' + ' | '.join(row) + ' |')
        lines.append('')
        lines.append('Matching \(K\) chosen on validation:')
        k_bits = []
        for ds in DATASETS:
            for model in MODELS:
                payload = payloads.get((ds, model))
                if payload:
                    k_bits.append(f"{ds}/{model}={payload['matching_k'][target]}")
        lines.append(', '.join(k_bits))
        lines.append('')
    return '\n'.join(lines)


def table_stratified(payloads, target='0.7'):
    lines = [
        f'## RQ3 — simple / difficult (top-20 split) at target {target}',
        '',
        'Simple = ground truth in the backbone top-20; difficult = otherwise.',
        '',
    ]
    header = ['Dataset', 'Method', 'Group', 'Count', 'HR', 'AvgSz', 'MedSz', 'Min', 'Max']
    lines.append('| ' + ' | '.join(header) + ' |')
    lines.append('|' + '|'.join(['---'] * len(header)) + '|')
    for ds in DATASETS:
        first_ds = True
        for model in MODELS:
            payload = payloads.get((ds, model))
            if payload is None:
                continue
            for method in ('LCSC', 'RASC'):
                rec = payload['results'][target][method]
                for group in ('simple', 'difficult'):
                    g = rec['group_metrics'][group]
                    row = [
                        f'**{ds}**' if first_ds else '',
                        f'{model} / {method}',
                        group,
                        str(g['count']),
                        _fmt_pct(g['coverage']),
                        _fmt_sz(g['avg_set_size']),
                        f"{g['median_set_size']:.1f}",
                        str(g['min_set_size']),
                        str(g['max_set_size']),
                    ]
                    lines.append('| ' + ' | '.join(row) + ' |')
                    first_ds = False
    lines.append('')
    return '\n'.join(lines)


def table_adaptiveness(payloads):
    lines = [
        '## PDC@20 and QGap@20',
        '',
    ]
    for target in TARGETS:
        lines.append(f'### Target {target}')
        lines.append('')
        header = ['Dataset', 'Method']
        for model in MODELS:
            header += [f'{model} PDC', f'{model} QGap']
        lines.append('| ' + ' | '.join(header) + ' |')
        lines.append('|' + '|'.join(['---'] * len(header)) + '|')
        for ds in DATASETS:
            for i, method in enumerate(('LCSC', 'RASC')):
                row = [f'**{ds}**' if i == 0 else '', method]
                for model in MODELS:
                    payload = payloads.get((ds, model))
                    if payload is None:
                        row += ['--', '--']
                        continue
                    rec = payload['results'][target][method]
                    row += [_fmt_metric(rec['pdc']), _fmt_metric(rec['qgap'])]
                lines.append('| ' + ' | '.join(row) + ' |')
        lines.append('')
    return '\n'.join(lines)


def table_size_dist(payloads, target='0.7'):
    lines = [
        f'## Set-size distribution at target {target}',
        '',
        '| Dataset | Model | Method | min | p25 | median | p75 | max | mean |',
        '|---|---|---|---:|---:|---:|---:|---:|---:|',
    ]
    for ds in DATASETS:
        for model in MODELS:
            payload = payloads.get((ds, model))
            if payload is None:
                continue
            for method in DIST_METHODS:
                rec = payload['results'][target][method]
                lines.append(
                    f"| {ds} | {model} | {method} | "
                    f"{rec['min_set_size']} | {rec['p25_set_size']:.1f} | "
                    f"{rec['median_set_size']:.1f} | {rec['p75_set_size']:.1f} | "
                    f"{rec['max_set_size']} | {rec['avg_set_size']:.2f} |"
                )
    lines.append('')
    return '\n'.join(lines)


def table_t_ablation(payloads):
    lines = [
        '## LCSC ablation: \(T=1\) vs validation-fit \(T\)',
        '',
        '| Dataset | Model | Target | LCSC-T1 HR | LCSC-T1 AvgSz | LCSC HR | LCSC AvgSz | T |',
        '|---|---|---:|---:|---:|---:|---:|---:|',
    ]
    for ds in DATASETS:
        for model in MODELS:
            payload = payloads.get((ds, model))
            if payload is None:
                continue
            for target in TARGETS:
                t1 = payload['results'][target]['LCSC-T1']
                ts = payload['results'][target]['LCSC']
                lines.append(
                    f"| {ds} | {model} | {target} | "
                    f"{_fmt_pct(t1['coverage'])} | {_fmt_sz(t1['avg_set_size'])} | "
                    f"{_fmt_pct(ts['coverage'])} | {_fmt_sz(ts['avg_set_size'])} | "
                    f"{payload['T']:.3f} |"
                )
    lines.append('')
    return '\n'.join(lines)


def table_temperatures(payloads):
    lines = [
        '## Learned temperatures (validation NLL)',
        '',
        '| Dataset | SASRec T | MiaSRec T | Atten-Mixer+ T |',
        '|---|---:|---:|---:|',
    ]
    for ds in DATASETS:
        row = [ds]
        for model in MODELS:
            payload = payloads.get((ds, model))
            row.append(f"{payload['T']:.4f}" if payload else '--')
        lines.append('| ' + ' | '.join(row) + ' |')
    lines.append('')
    return '\n'.join(lines)


def plot_histogram(in_dir, out_path):
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except ImportError:
        print('matplotlib not available; skip histogram')
        return
    lcsc = in_dir / 'sizes_sasrec_yoochoose64_0.7_lcsc.npy'
    rasc = in_dir / 'sizes_sasrec_yoochoose64_0.7_rasc.npy'
    if not (lcsc.exists() and rasc.exists()):
        print('size dumps missing; skip histogram')
        return
    a = np.load(lcsc)
    b = np.load(rasc)
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.6), sharey=True)
    for ax, sizes, name in ((axes[0], a, 'LCSC'), (axes[1], b, 'RASC')):
        cap = np.quantile(sizes, 0.99)
        ax.hist(sizes[sizes <= cap], bins=40, color='#3b6ea5', edgecolor='white', linewidth=0.4)
        ax.axvline(np.median(sizes), color='#c0392b', linestyle='--', linewidth=1.2, label=f'median={np.median(sizes):.0f}')
        ax.axvline(np.mean(sizes), color='#1a7f37', linestyle=':', linewidth=1.2, label=f'mean={np.mean(sizes):.1f}')
        ax.set_title(f'{name}  (SASRec / Yoochoose64, 70%)')
        ax.set_xlabel('set size')
        ax.legend(frameon=False, fontsize=8)
    axes[0].set_ylabel('count')
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)
    print(f'wrote {out_path}')


def plot_fig1(payloads, out_path):
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except ImportError:
        print('matplotlib not available; skip fig1')
        return
    payload = payloads.get(('diginetica', 'SASRec'))
    if payload is None:
        print('SASRec/diginetica missing; skip fig1')
        return
    recs = payload['results']['0.5']
    names = ['Top-K', 'Naive', 'Naive-TS', 'LCSC', 'RASC']
    hrs = [recs[n]['coverage'] * 100 for n in names]
    szs = [recs[n]['avg_set_size'] for n in names]
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.4))
    colors = ['#7f8c8d', '#c0392b', '#e67e22', '#2980b9', '#1a7f37']
    axes[0].bar(names, hrs, color=colors)
    axes[0].axhline(50.0, color='black', linestyle='--', linewidth=1, label='target 50%')
    axes[0].set_ylabel('hit rate (%)')
    axes[0].set_ylim(0, 80)
    axes[0].legend(frameon=False)
    axes[0].set_title('SASRec / Diginetica, target 50%')
    axes[1].bar(names, szs, color=colors)
    axes[1].set_ylabel('average set size')
    axes[1].set_title('Average set size')
    for ax in axes:
        ax.tick_params(axis='x', rotation=20)
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)
    print(f'wrote {out_path}')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--in-dir', default='results/corrected')
    args = p.parse_args()
    in_dir = Path(args.in_dir)
    payloads = load_payloads(in_dir)
    if not payloads:
        raise SystemExit(f'no json results in {in_dir}')
    print(f'loaded {len(payloads)} payloads from {in_dir}')

    md = '\n'.join([
        table_rq12(payloads),
        table_stratified(payloads, '0.7'),
        table_adaptiveness(payloads),
        table_size_dist(payloads, '0.7'),
        table_t_ablation(payloads),
        table_temperatures(payloads),
    ])
    out_md = in_dir / 'tables.md'
    out_md.write_text(md)
    print(f'wrote {out_md}')
    plot_histogram(in_dir, in_dir / 'fig_setsize_hist.png')
    plot_fig1(payloads, in_dir / 'fig_naive.png')


if __name__ == '__main__':
    main()
