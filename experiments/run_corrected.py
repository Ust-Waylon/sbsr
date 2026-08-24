"""Paper evaluation suite: T on validation, gamma on calibration.

One job = one backbone x one or more datasets. All targets and methods share
a single test forward pass.

Protocol:
  lambda=0.02, k_reg=5 frozen
  1-alpha in {0.5, 0.7, 0.9}
  matching Top-K chosen on validation, then frozen for test
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from dataset import read_dataset, AugmentedDataset
from set_rec.methods import (
    learn_temperature,
    collect_conformity_scores,
    conformal_quantile,
    matching_topk,
    summarize_from_arrays,
    _collect_logits_and_labels,
    _compute_group_split_metrics,
    _gt_ranks_from_logits,
    _rasc_prefix_sizes,
    _lcsc_set_stats,
    _naive_set_stats,
    _covered_by_prefix,
    _topk_set_stats,
)

TARGETS = (0.5, 0.7, 0.9)
LAMBDA = 0.02
K_REG = 5
FIXED_K = 20
SEED = 0
DIST_TARGET = 0.7

DATASETS = ('yoochoose64', 'retailrocket', 'diginetica')

MODEL_PATHS = {
    'sasrec': {
        'yoochoose64': ROOT / 'saved_models' / 'sasrec_yoochoose64.pth',
        'retailrocket': ROOT / 'saved_models' / 'sasrec_retailrocket.pth',
        'diginetica': ROOT / 'saved_models' / 'sasrec_diginetica.pth',
    },
    'miasrec': {
        'yoochoose64': ROOT / 'saved_models' / 'miasrec_yoochoose64.pth',
        'retailrocket': ROOT / 'saved_models' / 'miasrec_retailrocket.pth',
        'diginetica': ROOT / 'saved_models' / 'miasrec_diginetica.pth',
    },
    'atten_mixer_plus': {
        'yoochoose64': ROOT / 'saved_models' / 'atten_mixer_plus_yoochoose64.pth',
        'retailrocket': ROOT / 'saved_models' / 'atten_mixer_plus_retailrocket.pth',
        'diginetica': ROOT / 'saved_models' / 'atten_mixer_plus_diginetica.pth',
    },
}

PAPER_MODEL_NAMES = {
    'sasrec': 'SASRec',
    'miasrec': 'MiaSRec',
    'atten_mixer_plus': 'Atten-Mixer+',
}


def collate_fn(samples):
    sessions, labels = zip(*samples)
    return torch.LongTensor(sessions), torch.LongTensor(labels)


def build_model(model_name, num_items, max_session_len):
    if model_name == 'sasrec':
        from sasrec.model import SelfAttentiveSessionEncoder
        return SelfAttentiveSessionEncoder(
            num_items=num_items, n_layers=3, hidden_size=64,
            hidden_dropout_prob=0.2, max_session_length=max_session_len,
            n_head=2, logit_type='dot', scale=1.0, batchnorm=False,
        )
    if model_name == 'miasrec':
        from miasrec.model import MiaSRecModel
        return MiaSRecModel(
            num_items=num_items, hidden_size=100, n_layers=2, n_heads=2,
            inner_size=256, hidden_dropout_prob=0.1, attn_dropout_prob=0.1,
            hidden_act='gelu', layer_norm_eps=1e-5, entmax_alpha=-1,
            max_repeat=2, max_session_length=max_session_len,
            sess_dropout=0.1, item_dropout=0.1, temperature=0.07,
            beta_logit=0.9,
        )
    if model_name == 'atten_mixer_plus':
        from atten_mixer_plus.model import AttenMixerPlusModel
        return AttenMixerPlusModel(
            num_items=num_items, hidden_size=256, heads=8, last_k=8,
            dropout=0.1, norm=True, scale=True, use_lp_pool=True, l_p=4,
            max_session_len=max_session_len, decay_lambda=0.8,
        )
    raise ValueError(model_name)


def make_loaders(dataset_dir, model_name, batch_size, num_workers):
    train_sessions, valid_sessions, cal_sessions, test_sessions, num_items = read_dataset(dataset_dir)
    if valid_sessions is None:
        raise FileNotFoundError(f'{dataset_dir / "valid.txt"} is required')
    pad_right = model_name == 'atten_mixer_plus'
    max_session_len = 50 if model_name == 'atten_mixer_plus' else 19
    ds_kwargs = dict(max_session_len=max_session_len, pad_right=pad_right)
    val_set = AugmentedDataset(valid_sessions, **ds_kwargs)
    cal_set = AugmentedDataset(cal_sessions, **ds_kwargs)
    test_set = AugmentedDataset(test_sessions, **ds_kwargs)
    loader_kw = dict(num_workers=num_workers, collate_fn=collate_fn, pin_memory=True)
    val_loader = DataLoader(val_set, batch_size=batch_size, shuffle=False, **loader_kw)
    cal_loader = DataLoader(cal_set, batch_size=batch_size, shuffle=False, **loader_kw)
    test_loader = DataLoader(test_set, batch_size=batch_size, shuffle=False, **loader_kw)
    return {
        'num_items': num_items,
        'max_session_len': max_session_len,
        'n_valid_sessions': len(valid_sessions),
        'n_cal_sessions': len(cal_sessions),
        'n_test_sessions': len(test_sessions),
        'n_valid': len(val_set),
        'n_cal': len(cal_set),
        'n_test': len(test_set),
        'val_loader': val_loader,
        'cal_loader': cal_loader,
        'test_loader': test_loader,
    }


def _jsonable_group(group_metrics):
    out = {}
    for name, g in group_metrics.items():
        out[name] = {k: (None if isinstance(v, float) and np.isnan(v) else v) for k, v in g.items()}
    return out


def pack_result(summary, extra=None):
    group = _compute_group_split_metrics(
        summary['is_covered'], summary['is_topk_covered'], summary['set_sizes'],
    )
    payload = {
        'coverage': summary['coverage'],
        'topk_coverage': summary['topk_coverage'],
        'avg_set_size': summary['avg_set_size'],
        'min_set_size': summary['min_set_size'],
        'p25_set_size': summary['p25_set_size'],
        'median_set_size': summary['median_set_size'],
        'p75_set_size': summary['p75_set_size'],
        'max_set_size': summary['max_set_size'],
        'pdc': None if np.isnan(summary['pdc']) else float(summary['pdc']),
        'qgap': None if np.isnan(summary['qgap']) else float(summary['qgap']),
        'group_metrics': _jsonable_group(group),
    }
    if extra:
        payload.update(extra)
    return payload, summary['set_sizes']


@torch.no_grad()
def evaluate_all_on_test(model, test_loader, device, T, taus, matching_ks, rng):
    """One test pass. taus keys: lcsc, rasc, lcsc_t1 — each a dict target->tau."""
    buckets = {}
    for target in TARGETS:
        buckets[target] = {
            'Top-K': {'cov': [], 'sz': [], 'topk': []},
            'Naive': {'cov': [], 'sz': [], 'topk': []},
            'Naive-TS': {'cov': [], 'sz': [], 'topk': []},
            'LCSC': {'cov': [], 'sz': [], 'topk': []},
            'RASC': {'cov': [], 'sz': [], 'topk': []},
            'LCSC-T1': {'cov': [], 'sz': [], 'topk': []},
        }

    model.eval()
    for item_seq, labels in test_loader:
        item_seq = item_seq.to(device)
        labels = labels.to(device)
        logits = model.forward(item_seq)
        probs_t = torch.softmax(logits / T, dim=1)
        probs_1 = torch.softmax(logits, dim=1)
        ranks = _gt_ranks_from_logits(logits, labels)
        is_simple = ranks <= FIXED_K
        u = torch.from_numpy(rng.uniform(0.0, 1.0, size=labels.size(0)).astype(np.float32)).to(device)

        for target in TARGETS:
            alpha = 1.0 - target
            k_star = matching_ks[target]
            topk_cov, topk_sz = _topk_set_stats(ranks, k_star)
            naive_cov, naive_sz = _naive_set_stats(probs_1, labels, alpha)
            naivets_cov, naivets_sz = _naive_set_stats(probs_t, labels, alpha)
            lcsc_cov, lcsc_sz = _lcsc_set_stats(probs_t, labels, taus['lcsc'][target])
            rasc_sz, rasc_idx = _rasc_prefix_sizes(
                probs_t, taus['rasc'][target], LAMBDA, K_REG, u,
            )
            rasc_cov = _covered_by_prefix(rasc_idx, labels, rasc_sz)
            lcsc1_cov, lcsc1_sz = _lcsc_set_stats(probs_1, labels, taus['lcsc_t1'][target])

            pairs = {
                'Top-K': (topk_cov, topk_sz),
                'Naive': (naive_cov, naive_sz),
                'Naive-TS': (naivets_cov, naivets_sz),
                'LCSC': (lcsc_cov, lcsc_sz),
                'RASC': (rasc_cov, rasc_sz),
                'LCSC-T1': (lcsc1_cov, lcsc1_sz),
            }
            simple_np = is_simple.cpu().numpy()
            for name, (cov, sz) in pairs.items():
                buckets[target][name]['cov'].append(cov.cpu().numpy())
                buckets[target][name]['sz'].append(sz.cpu().numpy())
                buckets[target][name]['topk'].append(simple_np)

    out = {}
    size_dump = {}
    for target in TARGETS:
        out[f'{target:.1f}'] = {}
        for name, buf in buckets[target].items():
            summary = summarize_from_arrays(
                np.concatenate(buf['cov']),
                np.concatenate(buf['topk']),
                np.concatenate(buf['sz']),
            )
            extra = {'target': target, 'alpha': 1.0 - target}
            if name == 'Top-K':
                extra['K'] = int(matching_ks[target])
            packed, sizes = pack_result(summary, extra)
            out[f'{target:.1f}'][name] = packed
            if abs(target - DIST_TARGET) < 1e-9 and name in ('LCSC', 'RASC'):
                size_dump[name] = sizes
    return out, size_dump


def run_one(model_name, dataset_name, device, batch_size, num_workers, out_dir):
    dataset_dir = ROOT / 'datasets' / dataset_name
    model_path = MODEL_PATHS[model_name][dataset_name]
    if not model_path.exists():
        raise FileNotFoundError(f'missing checkpoint {model_path}')

    print(f'\n======== {PAPER_MODEL_NAMES[model_name]} / {dataset_name} ========', flush=True)
    print(f'checkpoint: {model_path.relative_to(ROOT)}', flush=True)
    data = make_loaders(dataset_dir, model_name, batch_size, num_workers)
    print(
        f"splits: valid_sess={data['n_valid_sessions']} cal_sess={data['n_cal_sessions']} "
        f"test_sess={data['n_test_sessions']} | prefixes valid={data['n_valid']} "
        f"cal={data['n_cal']} test={data['n_test']}",
        flush=True,
    )

    model = build_model(model_name, data['num_items'], data['max_session_len'])
    state = torch.load(model_path, map_location=device, weights_only=True)
    model.load_state_dict(state)
    model.to(device)
    model.eval()

    print('collecting validation logits (one pass) ...', flush=True)
    val_logits, val_labels = _collect_logits_and_labels(model, data['val_loader'], device)
    print(f'val logits {val_logits.shape}', flush=True)
    print('fitting T on validation logits ...', flush=True)
    T = learn_temperature(val_logits, val_labels, device=str(device))
    print(f'T = {T:.6f}', flush=True)

    print('computing validation ranks for matching K ...', flush=True)
    logit_y = val_logits[np.arange(len(val_labels)), val_labels]
    val_ranks = 1 + (val_logits > logit_y[:, None]).sum(axis=1)
    del val_logits, val_labels, logit_y
    matching_ks = {t: matching_topk(val_ranks, t) for t in TARGETS}
    val_hr = {t: float(np.mean(val_ranks <= matching_ks[t])) for t in TARGETS}
    print('matching K (validation):', {f'{t:.1f}': matching_ks[t] for t in TARGETS}, flush=True)
    print('validation HR@K*:', {f'{t:.1f}': f'{val_hr[t]*100:.2f}%' for t in TARGETS}, flush=True)

    rng = np.random.RandomState(SEED)
    print('collecting calibration scores ...', flush=True)
    cal_lcsc = collect_conformity_scores(model, data['cal_loader'], device, T, 'lcsc')
    cal_rasc = collect_conformity_scores(
        model, data['cal_loader'], device, T, 'rasc',
        lambda_=LAMBDA, k_reg=K_REG, rng=rng,
    )
    cal_lcsc_t1 = collect_conformity_scores(model, data['cal_loader'], device, 1.0, 'lcsc')

    taus = {'lcsc': {}, 'rasc': {}, 'lcsc_t1': {}}
    for t in TARGETS:
        alpha = 1.0 - t
        taus['lcsc'][t], q_l = conformal_quantile(cal_lcsc, alpha)
        taus['rasc'][t], q_r = conformal_quantile(cal_rasc, alpha)
        taus['lcsc_t1'][t], q_1 = conformal_quantile(cal_lcsc_t1, alpha)
        print(
            f'  target={t:.1f}: tau_lcsc={taus["lcsc"][t]:.6f} (q={q_l:.4f}) '
            f'tau_rasc={taus["rasc"][t]:.6f} (q={q_r:.4f}) '
            f'tau_lcsc_T1={taus["lcsc_t1"][t]:.6f} (q={q_1:.4f})',
            flush=True,
        )

    print('evaluating test ...', flush=True)
    rng_test = np.random.RandomState(SEED + 1)
    results, size_dump = evaluate_all_on_test(
        model, data['test_loader'], device, T, taus, matching_ks, rng_test,
    )

    payload = {
        'dataset': dataset_name,
        'model': PAPER_MODEL_NAMES[model_name],
        'model_key': model_name,
        'checkpoint': str(model_path.relative_to(ROOT)),
        'protocol': {
            'lambda': LAMBDA,
            'k_reg': K_REG,
            'T_source': 'validation',
            'gamma_source': 'calibration',
            'targets': list(TARGETS),
            'fixed_k_difficulty': FIXED_K,
            'seed': SEED,
        },
        'T': T,
        'n_valid_sessions': data['n_valid_sessions'],
        'n_cal_sessions': data['n_cal_sessions'],
        'n_test_sessions': data['n_test_sessions'],
        'n_valid_prefixes': data['n_valid'],
        'n_cal_prefixes': data['n_cal'],
        'n_test_prefixes': data['n_test'],
        'matching_k': {f'{t:.1f}': int(matching_ks[t]) for t in TARGETS},
        'valid_hr_at_matching_k': {f'{t:.1f}': val_hr[t] for t in TARGETS},
        'tau': {
            'LCSC': {f'{t:.1f}': float(taus['lcsc'][t]) for t in TARGETS},
            'RASC': {f'{t:.1f}': float(taus['rasc'][t]) for t in TARGETS},
            'LCSC-T1': {f'{t:.1f}': float(taus['lcsc_t1'][t]) for t in TARGETS},
        },
        'results': results,
    }

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / f'{model_name}_{dataset_name}.json'
    json_path.write_text(json.dumps(payload, indent=2))
    print(f'wrote {json_path}', flush=True)

    if size_dump:
        for name, sizes in size_dump.items():
            npy_path = out_dir / f'sizes_{model_name}_{dataset_name}_{DIST_TARGET:.1f}_{name.lower()}.npy'
            np.save(npy_path, sizes)
            print(f'wrote {npy_path}', flush=True)

    for t in TARGETS:
        print(f'--- target {t:.0%} ---', flush=True)
        for name, row in results[f'{t:.1f}'].items():
            print(
                f"  {name:<8} HR={row['coverage']*100:6.2f}%  "
                f"AvgSz={row['avg_set_size']:8.2f}  "
                f"med={row['median_set_size']:6.1f}  "
                f"PDC={row['pdc'] if row['pdc'] is not None else float('nan'):.4f}",
                flush=True,
            )
    return payload


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--model', required=True, choices=sorted(MODEL_PATHS))
    p.add_argument('--dataset', default='all', choices=('all',) + DATASETS)
    p.add_argument('--out-dir', default='results/corrected')
    p.add_argument('--batch-size', type=int, default=512)
    p.add_argument('--num-workers', type=int, default=4)
    return p.parse_args()


def main():
    args = parse_args()
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'device={device}', flush=True)
    if device.type == 'cuda':
        print(f'gpu={torch.cuda.get_device_name(0)}', flush=True)
    datasets = DATASETS if args.dataset == 'all' else (args.dataset,)
    failures = []
    for ds in datasets:
        try:
            run_one(args.model, ds, device, args.batch_size, args.num_workers, args.out_dir)
        except Exception as exc:
            print(f'FAILED {args.model}/{ds}: {exc}', flush=True)
            failures.append((ds, repr(exc)))
    if failures:
        print('failures:', failures, flush=True)
        sys.exit(1)


if __name__ == '__main__':
    main()
