"""
Model-agnostic set recommendation evaluation runner.

Takes a trained model and dataloaders, runs specified set recommendation methods,
and prints a summary table.
"""
import numpy as np

from .methods import (
    evaluate_with_rasc,
    evaluate_with_lcsc,
    evaluate_with_naive,
    evaluate_with_naive_ts,
)

METHOD_LABELS = {
    'rasc': 'RASC', 'lcsc': 'LCSC',
    'naive': 'Naive', 'naive_ts': 'Naive-TS',
}

VALID_METHODS = {'rasc', 'lcsc', 'naive', 'naive_ts'}


def print_summary_table(method_results, fixed_k):
    headers = [
        "Method", "Coverage", "Avg size", "p25", "Median", "p75",
        "Min", "Max", f"PDC@{fixed_k}", f"QGap@{fixed_k}",
    ]
    rows = []
    for method_name, results in method_results:
        rows.append([
            method_name,
            f"{results['coverage'] * 100:.2f}%",
            f"{results['avg_set_size']:.2f}",
            f"{results['p25_set_size']:.1f}",
            f"{results['median_set_size']:.1f}",
            f"{results['p75_set_size']:.1f}",
            str(results["min_set_size"]),
            str(results["max_set_size"]),
            f"{results['pdc']:.4f}",
            f"{results['qgap']:.4f}",
        ])

    widths = []
    for col_idx, header in enumerate(headers):
        widths.append(max(len(header), max(len(row[col_idx]) for row in rows)))

    def format_row(values):
        return " | ".join(value.ljust(width) for value, width in zip(values, widths))

    print("\n=== Set Recommendation Summary Table ===")
    print(format_row(headers))
    print("-+-".join("-" * width for width in widths))
    for row in rows:
        print(format_row(row))


def run_set_rec_methods(model, train_loader, val_loader, cal_loader, test_loader, device, args):
    """Run selected set recommendation methods.

    Temperature is fit on val_loader. The calibration loader is used only for gamma.
    """
    selected_methods = {m.strip().lower().replace('-', '_') for m in args.methods.split(',') if m.strip()}
    unknown = selected_methods - VALID_METHODS
    if unknown:
        raise ValueError(f'Unknown methods requested: {sorted(unknown)}')

    smoothed = getattr(args, 'smoothed', True)
    alpha = args.alpha
    fixed_k = args.fixed_k
    temperature = getattr(args, 'temperature_override', None)

    dispatch = {
        'rasc': lambda: evaluate_with_rasc(
            model, val_loader, cal_loader, test_loader, device,
            alpha=alpha, lambda_=args.lambda_, k_reg=args.k_reg,
            fixed_k=fixed_k, verbose=True, smoothed=smoothed,
            temperature=temperature,
        ),
        'lcsc': lambda: evaluate_with_lcsc(
            model, val_loader, cal_loader, test_loader, device,
            alpha=alpha, fixed_k=fixed_k, verbose=True,
            temperature=temperature,
        ),
        'naive': lambda: evaluate_with_naive(
            model, test_loader, device,
            alpha=alpha, fixed_k=fixed_k, verbose=True,
        ),
        'naive_ts': lambda: evaluate_with_naive_ts(
            model, val_loader, test_loader, device,
            alpha=alpha, fixed_k=fixed_k, verbose=True,
            temperature=temperature,
        ),
    }

    method_results = []
    save_sets = getattr(args, 'save_sets', None)

    for method_name in sorted(selected_methods):
        if method_name in dispatch:
            print(f"\n--- Running {method_name} ---")
            results, prediction_sets = dispatch[method_name]()
            label = METHOD_LABELS.get(method_name, method_name)
            method_results.append((label, results))

            if save_sets is not None:
                out = save_sets if len(selected_methods) == 1 else f'{save_sets}.{method_name}'
                np.save(out, np.array(prediction_sets, dtype=object), allow_pickle=True)
                print(f'Prediction sets saved to {out}')

    return method_results
