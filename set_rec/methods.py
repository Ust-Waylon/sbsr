"""
Set recommendation methods for session-based recommendation: RASC and LCSC.

RASC: Regularized Adaptive Set Calibration
LCSC: Least-Cardinality Set Calibration
"""
import numpy as np
import torch
from torch import nn, optim
from torch.utils.data import DataLoader as TorchDataLoader, TensorDataset


# ---------------------------------------------------------------------------
#  Helper functions
# ---------------------------------------------------------------------------

def learn_temperature(logits, labels, max_iters=10, lr=0.01, epsilon=0.01,
                      device='cuda'):
    """Learn a single temperature T by minimizing NLL on logits via SGD."""
    nll_criterion = nn.CrossEntropyLoss()
    T = nn.Parameter(torch.Tensor([1.3]).to(device))
    logits_t = torch.from_numpy(logits.astype(np.float32)).to(device)
    labels_t = torch.from_numpy(labels.astype(np.int64)).to(device)
    dataset = TensorDataset(logits_t, labels_t)
    loader = TorchDataLoader(dataset, batch_size=32, shuffle=True)

    optimizer_obj = optim.SGD([T], lr=lr)
    for _ in range(max_iters):
        T_old = T.item()
        for x, y in loader:
            optimizer_obj.zero_grad()
            loss = nll_criterion(x / T, y)
            loss.backward()
            optimizer_obj.step()
        if abs(T_old - T.item()) < epsilon:
            break

    return T.item()


def _collect_logits_and_labels(model, loader, device):
    """Collect raw logits and labels from a model/data loader."""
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


def _compute_group_split_metrics(is_covered, is_topk_covered, set_sizes):
    """Split samples into simple (GT in top-k) and difficult (GT not in top-k) groups."""
    simple_mask = is_topk_covered
    difficult_mask = ~is_topk_covered

    groups = {}
    for name, mask in [('simple', simple_mask), ('difficult', difficult_mask)]:
        n = mask.sum()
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
                'count': int(n),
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


def _summarize_prediction_sets(test_labels, prediction_sets, test_probs, fixed_k):
    is_covered = np.array([test_labels[i] in prediction_sets[i] for i in range(len(test_labels))])
    topk_preds = np.argsort(-test_probs, axis=1)[:, :fixed_k]
    is_topk_covered = np.array([test_labels[i] in topk_preds[i] for i in range(len(test_labels))])
    set_sizes = np.array([len(ps) for ps in prediction_sets])
    return {
        "coverage": float(np.mean(is_covered)),
        "topk_coverage": float(np.mean(is_topk_covered)),
        "avg_set_size": float(np.mean(set_sizes)),
        "median_set_size": float(np.median(set_sizes)),
        "max_set_size": int(np.max(set_sizes)),
        "min_set_size": int(np.min(set_sizes)),
        "pdc": _pairwise_difficulty_concordance(set_sizes, is_topk_covered),
        "qgap": _quantile_hit_rate_gap(is_topk_covered, set_sizes),
        "is_covered": is_covered,
        "is_topk_covered": is_topk_covered,
        "set_sizes": set_sizes,
    }


def _print_cp_results(name, results, alpha, fixed_k):
    print(f"Coverage: {results['coverage'] * 100:.2f}% (target: {(1-alpha)*100:.1f}%)")
    print(f"Top-{fixed_k} Coverage: {results['topk_coverage'] * 100:.2f}%")
    print(f"Avg set size: {results['avg_set_size']:.2f}, Median set size: {results['median_set_size']:.1f}, "
          f"Max set size: {results['max_set_size']:.1f}, Min set size: {results['min_set_size']:.1f}")
    print(f"PDC@{fixed_k}: {results['pdc']:.4f}")
    print(f"QGap@{fixed_k}: {results['qgap']:.4f}")


# ---------------------------------------------------------------------------
#  Conformity score and prediction set constructors
# ---------------------------------------------------------------------------

def _rasc_conformity_scores(probs, labels, lambda_, k_reg, randomized=False, rng=None):
    n_samples = probs.shape[0]
    scores = np.zeros(n_samples)
    for i in range(n_samples):
        p = probs[i]
        y = labels[i]
        sorted_idx = np.argsort(-p)
        rank = np.where(sorted_idx == y)[0][0] + 1
        penalty = lambda_ * max(0, rank - k_reg)
        if randomized:
            U = (rng.uniform(0, 1) if rng else np.random.uniform(0, 1))
            prob_before = np.sum(p[sorted_idx[:rank - 1]])
            p_at_true = p[y]
            scores[i] = prob_before + U * p_at_true + penalty
        else:
            prob_sum = np.sum(p[sorted_idx[:rank]])
            scores[i] = prob_sum + penalty
    return scores


def _rasc_prediction_sets(probs, tau, lambda_, k_reg, rng=None):
    n_samples = probs.shape[0]
    prediction_sets = []
    for i in range(n_samples):
        p = probs[i]
        sorted_idx = np.argsort(-p)
        cumsum = 0.0
        included = []
        u_test = (rng.uniform(0, 1) if rng else np.random.uniform(0, 1))
        for k, idx in enumerate(sorted_idx):
            pi_k = p[idx]
            rank = k + 1
            penalty = lambda_ * max(0, rank - k_reg)
            score = cumsum + pi_k * u_test + penalty
            cumsum += pi_k
            if score <= tau:
                included.append(idx)
            else:
                break
        prediction_sets.append(np.array(included) if included else np.array([sorted_idx[0]]))
    return prediction_sets


def _lcsc_conformity_scores(probs, labels):
    n_samples = probs.shape[0]
    scores = np.zeros(n_samples)
    for i in range(n_samples):
        scores[i] = 1.0 - probs[i, labels[i]]
    return scores


def _lcsc_prediction_sets(probs, tau):
    n_samples = probs.shape[0]
    prediction_sets = []
    for i in range(n_samples):
        scores_i = 1.0 - probs[i]
        mask = scores_i <= tau
        included = np.where(mask)[0]
        if len(included) == 0:
            included = np.array([np.argmax(probs[i])])
        prediction_sets.append(included)
    return prediction_sets


# ---------------------------------------------------------------------------
#  CP evaluation functions
# ---------------------------------------------------------------------------

def evaluate_with_rasc(
    model, calibration_loader, test_loader, device,
    alpha=0.1, lambda_=0.05, k_reg=5, fixed_k=20, verbose=True,
    smoothed=False, rng=None,
):
    model.eval()
    cal_logits, cal_labels = _collect_logits_and_labels(model, calibration_loader, device)
    T = learn_temperature(cal_logits, cal_labels, device=str(device))
    cal_probs = torch.softmax(torch.from_numpy(cal_logits) / T, dim=1).numpy()
    n_cal = len(cal_labels)
    if smoothed:
        if rng is None:
            rng = np.random.RandomState()
        cal_scores = _rasc_conformity_scores(cal_probs, cal_labels, lambda_, k_reg, randomized=True, rng=rng)
        tau = float(np.quantile(cal_scores, 1 - alpha, interpolation='higher'))
        q_level = 1 - alpha
    else:
        cal_scores = _rasc_conformity_scores(cal_probs, cal_labels, lambda_, k_reg, randomized=False)
        order_stat_idx = int(np.ceil((n_cal + 1) * (1 - alpha))) - 1
        order_stat_idx = min(max(order_stat_idx, 0), n_cal - 1)
        tau = np.sort(cal_scores)[order_stat_idx]
        q_level = (order_stat_idx + 1) / (n_cal + 1)
    if verbose:
        print(f"RASC: alpha={alpha}, lambda={lambda_}, k_reg={k_reg}, T={T:.4f}" + (" smoothed" if smoothed else ""))
        print(f"Calibration: n={n_cal}, order_stat={q_level:.4f}, tau={tau:.4f}")
    test_logits, test_labels = _collect_logits_and_labels(model, test_loader, device)
    test_probs = torch.softmax(torch.from_numpy(test_logits) / T, dim=1).numpy()
    prediction_sets = _rasc_prediction_sets(test_probs, tau, lambda_, k_reg, rng=rng)
    summary = _summarize_prediction_sets(
        test_labels, prediction_sets, test_probs, fixed_k,
    )
    results = {k: summary[k] for k in [
        "coverage", "topk_coverage", "avg_set_size", "median_set_size",
        "max_set_size", "min_set_size", "pdc", "qgap",
    ]}
    group_metrics = _compute_group_split_metrics(
        summary['is_covered'], summary['is_topk_covered'], summary['set_sizes'],
    )
    results['group_metrics'] = group_metrics
    if verbose:
        _print_cp_results("RASC", results, alpha, fixed_k)
        _print_group_results(group_metrics, fixed_k, alpha)
    return results, prediction_sets


def evaluate_with_lcsc(
    model, calibration_loader, test_loader, device,
    alpha=0.1, fixed_k=20, verbose=True,
):
    model.eval()
    cal_logits, cal_labels = _collect_logits_and_labels(model, calibration_loader, device)
    T = learn_temperature(cal_logits, cal_labels, device=str(device))
    cal_probs = torch.softmax(torch.from_numpy(cal_logits) / T, dim=1).numpy()
    cal_scores = _lcsc_conformity_scores(cal_probs, cal_labels)
    n_cal = len(cal_scores)
    order_stat_idx = int(np.ceil((n_cal + 1) * (1 - alpha))) - 1
    order_stat_idx = min(max(order_stat_idx, 0), n_cal - 1)
    tau = np.sort(cal_scores)[order_stat_idx]
    q_level = (order_stat_idx + 1) / (n_cal + 1)
    if verbose:
        print(f"LCSC: alpha={alpha}, T={T:.4f}")
        print(f"Calibration: n={n_cal}, order_stat={q_level:.4f}, tau={tau:.4f}")
        print(f"Probability threshold: {1.0 - tau:.4f}")
    test_logits, test_labels = _collect_logits_and_labels(model, test_loader, device)
    test_probs = torch.softmax(torch.from_numpy(test_logits) / T, dim=1).numpy()
    prediction_sets = _lcsc_prediction_sets(test_probs, tau)
    summary = _summarize_prediction_sets(
        test_labels, prediction_sets, test_probs, fixed_k,
    )
    results = {k: summary[k] for k in [
        "coverage", "topk_coverage", "avg_set_size", "median_set_size",
        "max_set_size", "min_set_size", "pdc", "qgap",
    ]}
    group_metrics = _compute_group_split_metrics(
        summary['is_covered'], summary['is_topk_covered'], summary['set_sizes'],
    )
    results['group_metrics'] = group_metrics
    if verbose:
        _print_cp_results("LCSC", results, alpha, fixed_k)
        _print_group_results(group_metrics, fixed_k, alpha)
    return results, prediction_sets
