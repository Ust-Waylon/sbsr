"""
Set recommendation methods for session-based recommendation: LCSC and RASC.

Evaluation protocol:
  - Fit temperature T on the validation set.
  - Reserve the calibration set for the threshold gamma only.
  - lambda=0.02 and k_reg=5 are frozen user-specified defaults.

RASC: Regularized Adaptive Set Calibration
LCSC: Least-Cardinality Set Calibration
Naive / Naive-TS: cumulative-probability baselines (no gamma calibration).
"""
import numpy as np
import torch
from torch import nn, optim
from torch.utils.data import DataLoader as TorchDataLoader, TensorDataset


# ---------------------------------------------------------------------------
#  Temperature
# ---------------------------------------------------------------------------

def learn_temperature(logits, labels, max_iters=10, lr=0.01, epsilon=0.01,
                      device='cuda'):
    """Learn a single temperature T by minimizing NLL on stored logits via SGD."""
    nll_criterion = nn.CrossEntropyLoss()
    T = nn.Parameter(torch.tensor([1.3], device=device))
    logits_t = torch.from_numpy(np.ascontiguousarray(logits, dtype=np.float32))
    labels_t = torch.from_numpy(np.ascontiguousarray(labels, dtype=np.int64))
    dataset = TensorDataset(logits_t, labels_t)
    loader = TorchDataLoader(dataset, batch_size=32, shuffle=True)

    optimizer_obj = optim.SGD([T], lr=lr)
    for _ in range(max_iters):
        T_old = T.item()
        for x, y in loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            optimizer_obj.zero_grad()
            loss = nll_criterion(x / T, y)
            loss.backward()
            optimizer_obj.step()
        if abs(T_old - T.item()) < epsilon:
            break
    return T.item()


def learn_temperature_from_loader(model, loader, device, max_iters=10, lr=0.01,
                                  epsilon=0.01):
    """Fit T on a data loader without materializing the full logit matrix."""
    nll_criterion = nn.CrossEntropyLoss()
    T = nn.Parameter(torch.tensor([1.3], device=device))
    optimizer_obj = optim.SGD([T], lr=lr)
    model.eval()
    for _ in range(max_iters):
        T_old = T.item()
        for item_seq, labels in loader:
            item_seq = item_seq.to(device)
            labels = labels.to(device)
            with torch.no_grad():
                logits = model.forward(item_seq)
            optimizer_obj.zero_grad()
            loss = nll_criterion(logits / T, labels)
            loss.backward()
            optimizer_obj.step()
        if abs(T_old - T.item()) < epsilon:
            break
    return T.item()


# ---------------------------------------------------------------------------
#  Helpers
# ---------------------------------------------------------------------------

def _collect_logits_and_labels(model, loader, device):
    logits_list, labels_list = [], []
    model.eval()
    with torch.no_grad():
        for batch in loader:
            item_seq, labels = batch
            item_seq = item_seq.to(device)
            labels = labels.cpu().numpy()
            logits = model.forward(item_seq)
            logits_list.append(logits.cpu().numpy())
            labels_list.append(labels)
    return np.vstack(logits_list), np.concatenate(labels_list)


def conformal_quantile(scores, alpha):
    """Finite-sample conformal quantile of conformity scores (smaller = more conforming)."""
    scores = np.sort(np.asarray(scores, dtype=np.float64))
    n = len(scores)
    if n == 0:
        raise ValueError('empty calibration scores')
    order_stat_idx = int(np.ceil((n + 1) * (1.0 - alpha))) - 1
    order_stat_idx = min(max(order_stat_idx, 0), n - 1)
    tau = float(scores[order_stat_idx])
    q_level = (order_stat_idx + 1) / (n + 1)
    return tau, q_level


def matching_topk(ranks, target):
    """Smallest K such that mean(rank <= K) >= target."""
    ranks = np.asarray(ranks)
    n = ranks.size
    if n == 0:
        return 1
    k_idx = int(np.ceil(n * target)) - 1
    k_idx = min(max(k_idx, 0), n - 1)
    return int(np.sort(ranks)[k_idx])


def _pairwise_difficulty_concordance(set_sizes, is_topk_covered):
    set_sizes = np.asarray(set_sizes)
    is_topk_covered = np.asarray(is_topk_covered, dtype=bool)
    miss_sizes = set_sizes[~is_topk_covered]
    hit_sizes = set_sizes[is_topk_covered]
    num_miss = miss_sizes.size
    num_hit = hit_sizes.size
    if num_miss == 0 or num_hit == 0:
        return float("nan")
    hit_counts = {}
    for size in hit_sizes:
        hit_counts[size] = hit_counts.get(size, 0) + 1
    smaller_hits = 0
    concordant_pairs = 0.0
    for size in sorted(hit_counts):
        hit_count = hit_counts[size]
        miss_count = int(np.sum(miss_sizes == size))
        if miss_count > 0:
            concordant_pairs += miss_count * (smaller_hits + 0.5 * hit_count)
        smaller_hits += hit_count
    remaining_sizes = set(np.unique(miss_sizes)) - set(hit_counts)
    for size in remaining_sizes:
        miss_count = int(np.sum(miss_sizes == size))
        smaller_hits_at_size = int(np.sum(hit_sizes < size))
        concordant_pairs += miss_count * smaller_hits_at_size
    auc_like = concordant_pairs / (num_miss * num_hit)
    return 2.0 * auc_like - 1.0


def _quantile_hit_rate_gap(is_topk_covered, set_sizes, quantile=0.2):
    is_topk_covered = np.asarray(is_topk_covered, dtype=float)
    set_sizes = np.asarray(set_sizes)
    num_samples = set_sizes.size
    if num_samples == 0:
        return float("nan")
    group_size = max(1, int(np.floor(num_samples * quantile)))
    order = np.argsort(set_sizes, kind="mergesort")
    small_group = is_topk_covered[order[:group_size]]
    large_group = is_topk_covered[order[-group_size:]]
    return float(np.mean(small_group) - np.mean(large_group))


def size_distribution(set_sizes):
    s = np.asarray(set_sizes)
    return {
        'avg_set_size': float(np.mean(s)),
        'min_set_size': int(np.min(s)),
        'p25_set_size': float(np.percentile(s, 25)),
        'median_set_size': float(np.median(s)),
        'p75_set_size': float(np.percentile(s, 75)),
        'max_set_size': int(np.max(s)),
    }


def _compute_group_split_metrics(is_covered, is_topk_covered, set_sizes):
    """Split samples into simple (GT in top-k) and difficult (GT not in top-k)."""
    groups = {}
    for name, mask in [('simple', is_topk_covered), ('difficult', ~is_topk_covered)]:
        n = int(mask.sum())
        if n == 0:
            groups[name] = {
                'count': 0,
                'coverage': float('nan'),
                'avg_set_size': float('nan'),
                'median_set_size': float('nan'),
                'min_set_size': float('nan'),
                'max_set_size': float('nan'),
            }
        else:
            sz = set_sizes[mask]
            groups[name] = {
                'count': n,
                'coverage': float(np.mean(is_covered[mask])),
                'avg_set_size': float(np.mean(sz)),
                'median_set_size': float(np.median(sz)),
                'min_set_size': int(np.min(sz)),
                'max_set_size': int(np.max(sz)),
            }
    return groups


def _print_group_results(group_metrics, fixed_k, alpha):
    target_cov = 1.0 - alpha
    print(f"\n--- Group Analysis (top-{fixed_k} split) ---")
    header = f"  {'Group':<12} {'Count':>7} {'Coverage':>10} {'AvgSz':>8} {'MedSz':>8} {'MinSz':>7} {'MaxSz':>7}"
    print(header)
    print(f"  {'-'*12} {'-'*7} {'-'*10} {'-'*8} {'-'*8} {'-'*7} {'-'*7}")
    for group_name in ['simple', 'difficult']:
        g = group_metrics[group_name]
        print(f"  {group_name:<12} {g['count']:>7d} {g['coverage']*100:>9.2f}% {g['avg_set_size']:>8.2f} "
              f"{g['median_set_size']:>8.1f} {g['min_set_size']:>7d} {g['max_set_size']:>7d}")
    print(f"  Target coverage: {target_cov*100:.1f}%")


def summarize_from_arrays(is_covered, is_topk_covered, set_sizes):
    dist = size_distribution(set_sizes)
    return {
        'coverage': float(np.mean(is_covered)),
        'topk_coverage': float(np.mean(is_topk_covered)),
        **dist,
        'pdc': _pairwise_difficulty_concordance(set_sizes, is_topk_covered),
        'qgap': _quantile_hit_rate_gap(is_topk_covered, set_sizes),
        'is_covered': np.asarray(is_covered, dtype=bool),
        'is_topk_covered': np.asarray(is_topk_covered, dtype=bool),
        'set_sizes': np.asarray(set_sizes),
    }


def _print_cp_results(name, results, alpha, fixed_k):
    print(f"Coverage: {results['coverage'] * 100:.2f}% (target: {(1-alpha)*100:.1f}%)")
    print(f"Top-{fixed_k} Coverage: {results['topk_coverage'] * 100:.2f}%")
    print(
        f"Avg set size: {results['avg_set_size']:.2f}, "
        f"p25/med/p75: {results['p25_set_size']:.1f}/"
        f"{results['median_set_size']:.1f}/{results['p75_set_size']:.1f}, "
        f"min/max: {results['min_set_size']}/{results['max_set_size']}"
    )
    print(f"PDC@{fixed_k}: {results['pdc']:.4f}")
    print(f"QGap@{fixed_k}: {results['qgap']:.4f}")


# ---------------------------------------------------------------------------
#  Batched scoring (GPU)
# ---------------------------------------------------------------------------

def _gt_ranks_from_logits(logits, labels):
    logit_y = logits.gather(1, labels.view(-1, 1))
    return 1 + (logits > logit_y).sum(dim=1)


def _rasc_conformity_torch(probs, labels, lambda_, k_reg, u):
    """RAPS-style conformity (smaller is more conforming). u is [B] in (0, 1]."""
    sorted_p, sorted_idx = torch.sort(probs, dim=1, descending=True)
    match = sorted_idx.eq(labels.view(-1, 1))
    rank = match.to(torch.long).argmax(dim=1) + 1
    p_y = probs.gather(1, labels.view(-1, 1)).squeeze(1)
    cumsum = torch.cumsum(sorted_p, dim=1)
    cum_incl = cumsum.gather(1, (rank - 1).view(-1, 1)).squeeze(1)
    prob_before = cum_incl - p_y
    penalty = lambda_ * torch.clamp(rank.to(probs.dtype) - k_reg, min=0)
    return prob_before + u * p_y + penalty


def _rasc_prefix_sizes(probs, tau, lambda_, k_reg, u):
    sorted_p, sorted_idx = torch.sort(probs, dim=1, descending=True)
    bsz, n_items = probs.shape
    ranks = torch.arange(1, n_items + 1, device=probs.device, dtype=probs.dtype).unsqueeze(0)
    penalty = lambda_ * torch.clamp(ranks - k_reg, min=0)
    cumsum_before = torch.zeros_like(sorted_p)
    cumsum_before[:, 1:] = torch.cumsum(sorted_p, dim=1)[:, :-1]
    scores = cumsum_before + sorted_p * u.view(-1, 1) + penalty
    include = scores <= tau
    sizes = include.sum(dim=1)
    sizes = torch.clamp(sizes, min=1)
    return sizes, sorted_idx


def _lcsc_set_stats(probs, labels, tau):
    thresh = 1.0 - tau
    sizes = (probs >= thresh).sum(dim=1)
    p_y = probs.gather(1, labels.view(-1, 1)).squeeze(1)
    covered = p_y >= thresh
    empty = sizes == 0
    sizes = torch.where(empty, torch.ones_like(sizes), sizes)
    pred = probs.argmax(dim=1)
    covered = torch.where(empty, pred == labels, covered)
    return covered, sizes


def _naive_set_stats(probs, labels, alpha):
    sorted_p, sorted_idx = torch.sort(probs, dim=1, descending=True)
    cumsum = torch.cumsum(sorted_p, dim=1)
    target = 1.0 - alpha
    ge = cumsum > target
    n_items = probs.size(1)
    first = ge.to(torch.long).argmax(dim=1)
    idx = torch.where(ge.any(dim=1), first, torch.full_like(first, n_items))
    sizes = torch.where(idx >= n_items, idx, idx + 1)
    sizes = torch.clamp(sizes, min=1, max=n_items)
    match = sorted_idx.eq(labels.view(-1, 1))
    rank_y = match.to(torch.long).argmax(dim=1) + 1
    covered = rank_y <= sizes
    return covered, sizes


def _topk_set_stats(ranks, k):
    covered = ranks <= k
    sizes = torch.full_like(ranks, int(k))
    return covered, sizes


def _covered_by_prefix(sorted_idx, labels, sizes):
    match = sorted_idx.eq(labels.view(-1, 1))
    rank_y = match.to(torch.long).argmax(dim=1) + 1
    return rank_y <= sizes


# ---------------------------------------------------------------------------
#  Loader-level collection
# ---------------------------------------------------------------------------

@torch.no_grad()
def collect_gt_ranks(model, loader, device):
    ranks = []
    model.eval()
    for item_seq, labels in loader:
        item_seq = item_seq.to(device)
        labels = labels.to(device)
        logits = model.forward(item_seq)
        ranks.append(_gt_ranks_from_logits(logits, labels).cpu())
    return torch.cat(ranks).numpy()


@torch.no_grad()
def collect_conformity_scores(model, loader, device, T, method, lambda_=0.02,
                              k_reg=5, rng=None):
    scores = []
    model.eval()
    if rng is None:
        rng = np.random.RandomState()
    for item_seq, labels in loader:
        item_seq = item_seq.to(device)
        labels = labels.to(device)
        logits = model.forward(item_seq)
        probs = torch.softmax(logits / T, dim=1)
        if method == 'lcsc':
            p_y = probs.gather(1, labels.view(-1, 1)).squeeze(1)
            batch_scores = 1.0 - p_y
        elif method == 'rasc':
            u = torch.from_numpy(rng.uniform(0.0, 1.0, size=labels.size(0)).astype(np.float32)).to(device)
            batch_scores = _rasc_conformity_torch(probs, labels, lambda_, k_reg, u)
        else:
            raise ValueError(method)
        scores.append(batch_scores.detach().cpu().numpy())
    return np.concatenate(scores)


# ---------------------------------------------------------------------------
#  Public evaluation entry points
# ---------------------------------------------------------------------------

def _require_val_loader(val_loader):
    if val_loader is None:
        raise ValueError(
            'Validation loader is required: fit T on valid.txt, not on calibration.'
        )


def _fit_or_use_temperature(model, val_loader, device, temperature, verbose, name):
    if temperature is None:
        _require_val_loader(val_loader)
        T = learn_temperature_from_loader(model, val_loader, device)
        if verbose:
            print(f'{name}: learned T={T:.4f} on validation')
        return T
    if verbose:
        print(f'{name}: using provided T={float(temperature):.4f}')
    return float(temperature)


def evaluate_with_rasc(
    model, val_loader, cal_loader, test_loader, device,
    alpha=0.1, lambda_=0.02, k_reg=5, fixed_k=20, verbose=True,
    smoothed=True, rng=None, temperature=None,
):
    model.eval()
    if rng is None:
        rng = np.random.RandomState()
    T = _fit_or_use_temperature(model, val_loader, device, temperature, verbose, 'RASC')
    cal_scores = collect_conformity_scores(
        model, cal_loader, device, T, 'rasc',
        lambda_=lambda_, k_reg=k_reg, rng=rng,
    )
    tau, q_level = conformal_quantile(cal_scores, alpha)
    if verbose:
        print(f"RASC: alpha={alpha}, lambda={lambda_}, k_reg={k_reg}, T={T:.4f}"
              + (" smoothed" if smoothed else ""))
        print(f"Calibration: n={len(cal_scores)}, order_stat={q_level:.4f}, tau={tau:.4f}")

    covered, sizes, topk = [], [], []
    with torch.no_grad():
        for item_seq, labels in test_loader:
            item_seq = item_seq.to(device)
            labels = labels.to(device)
            logits = model.forward(item_seq)
            probs = torch.softmax(logits / T, dim=1)
            u = torch.from_numpy(rng.uniform(0.0, 1.0, size=labels.size(0)).astype(np.float32)).to(device)
            set_sizes, sorted_idx = _rasc_prefix_sizes(probs, tau, lambda_, k_reg, u)
            is_covered = _covered_by_prefix(sorted_idx, labels, set_sizes)
            ranks = _gt_ranks_from_logits(logits, labels)
            covered.append(is_covered.cpu().numpy())
            sizes.append(set_sizes.cpu().numpy())
            topk.append((ranks <= fixed_k).cpu().numpy())

    summary = summarize_from_arrays(
        np.concatenate(covered), np.concatenate(topk), np.concatenate(sizes),
    )
    results = {k: summary[k] for k in [
        'coverage', 'topk_coverage', 'avg_set_size', 'p25_set_size',
        'median_set_size', 'p75_set_size', 'max_set_size', 'min_set_size',
        'pdc', 'qgap',
    ]}
    results['T'] = T
    results['tau'] = tau
    group_metrics = _compute_group_split_metrics(
        summary['is_covered'], summary['is_topk_covered'], summary['set_sizes'],
    )
    results['group_metrics'] = group_metrics
    if verbose:
        _print_cp_results('RASC', results, alpha, fixed_k)
        _print_group_results(group_metrics, fixed_k, alpha)
    return results, summary['set_sizes']


def evaluate_with_lcsc(
    model, val_loader, cal_loader, test_loader, device,
    alpha=0.1, fixed_k=20, verbose=True, temperature=None,
):
    model.eval()
    T = _fit_or_use_temperature(model, val_loader, device, temperature, verbose, 'LCSC')
    cal_scores = collect_conformity_scores(model, cal_loader, device, T, 'lcsc')
    tau, q_level = conformal_quantile(cal_scores, alpha)
    if verbose:
        print(f"LCSC: alpha={alpha}, T={T:.4f}")
        print(f"Calibration: n={len(cal_scores)}, order_stat={q_level:.4f}, tau={tau:.4f}")
        print(f"Probability threshold: {1.0 - tau:.4f}")

    covered, sizes, topk = [], [], []
    with torch.no_grad():
        for item_seq, labels in test_loader:
            item_seq = item_seq.to(device)
            labels = labels.to(device)
            logits = model.forward(item_seq)
            probs = torch.softmax(logits / T, dim=1)
            is_covered, set_sizes = _lcsc_set_stats(probs, labels, tau)
            ranks = _gt_ranks_from_logits(logits, labels)
            covered.append(is_covered.cpu().numpy())
            sizes.append(set_sizes.cpu().numpy())
            topk.append((ranks <= fixed_k).cpu().numpy())

    summary = summarize_from_arrays(
        np.concatenate(covered), np.concatenate(topk), np.concatenate(sizes),
    )
    results = {k: summary[k] for k in [
        'coverage', 'topk_coverage', 'avg_set_size', 'p25_set_size',
        'median_set_size', 'p75_set_size', 'max_set_size', 'min_set_size',
        'pdc', 'qgap',
    ]}
    results['T'] = T
    results['tau'] = tau
    group_metrics = _compute_group_split_metrics(
        summary['is_covered'], summary['is_topk_covered'], summary['set_sizes'],
    )
    results['group_metrics'] = group_metrics
    if verbose:
        _print_cp_results('LCSC', results, alpha, fixed_k)
        _print_group_results(group_metrics, fixed_k, alpha)
    return results, summary['set_sizes']


def evaluate_with_naive(
    model, test_loader, device, alpha=0.1, fixed_k=20, verbose=True,
):
    """Cumulative raw softmax mass until > 1-alpha. No T, no gamma."""
    model.eval()
    if verbose:
        print(f"Naive (no temperature scaling): alpha={alpha}, T=1.0")
        print(f"  Strategy: include top items until cumulative prob > {1-alpha:.4f}")
    covered, sizes, topk = [], [], []
    with torch.no_grad():
        for item_seq, labels in test_loader:
            item_seq = item_seq.to(device)
            labels = labels.to(device)
            logits = model.forward(item_seq)
            probs = torch.softmax(logits, dim=1)
            is_covered, set_sizes = _naive_set_stats(probs, labels, alpha)
            ranks = _gt_ranks_from_logits(logits, labels)
            covered.append(is_covered.cpu().numpy())
            sizes.append(set_sizes.cpu().numpy())
            topk.append((ranks <= fixed_k).cpu().numpy())
    summary = summarize_from_arrays(
        np.concatenate(covered), np.concatenate(topk), np.concatenate(sizes),
    )
    results = {k: summary[k] for k in [
        'coverage', 'topk_coverage', 'avg_set_size', 'p25_set_size',
        'median_set_size', 'p75_set_size', 'max_set_size', 'min_set_size',
        'pdc', 'qgap',
    ]}
    results['T'] = 1.0
    group_metrics = _compute_group_split_metrics(
        summary['is_covered'], summary['is_topk_covered'], summary['set_sizes'],
    )
    results['group_metrics'] = group_metrics
    if verbose:
        _print_cp_results('Naive', results, alpha, fixed_k)
        _print_group_results(group_metrics, fixed_k, alpha)
    return results, summary['set_sizes']


def evaluate_with_naive_ts(
    model, val_loader, test_loader, device,
    alpha=0.1, fixed_k=20, verbose=True, temperature=None,
):
    """Naive with validation-fit temperature. No gamma calibration."""
    model.eval()
    T = _fit_or_use_temperature(model, val_loader, device, temperature, verbose, 'Naive-TS')
    if verbose:
        print(f"Naive-TS: alpha={alpha}, T={T:.4f}")
        print(f"  Strategy: include top items until cumulative prob > {1-alpha:.4f}")
    covered, sizes, topk = [], [], []
    with torch.no_grad():
        for item_seq, labels in test_loader:
            item_seq = item_seq.to(device)
            labels = labels.to(device)
            logits = model.forward(item_seq)
            probs = torch.softmax(logits / T, dim=1)
            is_covered, set_sizes = _naive_set_stats(probs, labels, alpha)
            ranks = _gt_ranks_from_logits(logits, labels)
            covered.append(is_covered.cpu().numpy())
            sizes.append(set_sizes.cpu().numpy())
            topk.append((ranks <= fixed_k).cpu().numpy())
    summary = summarize_from_arrays(
        np.concatenate(covered), np.concatenate(topk), np.concatenate(sizes),
    )
    results = {k: summary[k] for k in [
        'coverage', 'topk_coverage', 'avg_set_size', 'p25_set_size',
        'median_set_size', 'p75_set_size', 'max_set_size', 'min_set_size',
        'pdc', 'qgap',
    ]}
    results['T'] = T
    group_metrics = _compute_group_split_metrics(
        summary['is_covered'], summary['is_topk_covered'], summary['set_sizes'],
    )
    results['group_metrics'] = group_metrics
    if verbose:
        _print_cp_results('Naive-TS', results, alpha, fixed_k)
        _print_group_results(group_metrics, fixed_k, alpha)
    return results, summary['set_sizes']
