"""
SASRec-specific set recommendation evaluation entry point.

Loads SASRec model and dataset, then runs set recommendation methods from set_rec/.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch as th
from torch.utils.data import DataLoader

from sasrec.model import SelfAttentiveSessionEncoder
from dataset import read_dataset, AugmentedDataset
from set_rec.evaluate import run_set_rec_methods, print_summary_table


def collate_fn(samples):
    sessions, labels = zip(*samples)
    sessions = th.LongTensor(sessions)
    labels = th.LongTensor(labels)
    return sessions, labels


def build_parser():
    parser = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    # Dataset / model
    parser.add_argument('--dataset-dir', default='datasets/yoochoose64/', help='the dataset directory')
    parser.add_argument('--model-path', required=True, help='path to the trained model weights (.pth file)')
    parser.add_argument('--embedding-dim', type=int, default=64, help='the embedding size')
    parser.add_argument('--num-layers', type=int, default=3, help='the number of layers')
    parser.add_argument('--num-heads', type=int, default=2, help='the number of attention heads')
    parser.add_argument('--feat-drop', type=float, default=0.2, help='the dropout ratio for features')
    parser.add_argument('--batch-size', type=int, default=512, help='the batch size for evaluation')
    parser.add_argument('--num-workers', type=int, default=4, help='the number of processes to load data')
    parser.add_argument('--max-session-len', type=int, default=19, help='maximum length of a session')
    parser.add_argument('--logit_type', type=str, default='dot', choices=['dot', 'euclidean'], help='logit function type')
    parser.add_argument('--scale', type=float, default=1.0, help='scale of the logit function')
    parser.add_argument('--batchnorm', action='store_true', help='use batch normalization')
    # Set recommendation parameters
    parser.add_argument('--alpha', type=float, default=0.1, help='miscoverage level')
    parser.add_argument('--lambda', dest='lambda_', type=float, default=0.02, help='RASC regularization parameter')
    parser.add_argument('--k-reg', type=int, default=5, help='RASC k_reg parameter')
    parser.add_argument('--fixed-k', type=int, default=20, help='k for top-k predictions')
    parser.add_argument(
        '--methods', type=str, default='rasc,lcsc',
        help='comma-separated methods: rasc,lcsc,naive,naive_ts',
    )
    parser.add_argument('--save-sets', type=str, default=None, help='path to save prediction sets as .npy')
    parser.add_argument('--no-smoothed', action='store_true', help='disable smoothed CP')
    parser.add_argument('--temperature', type=float, default=None, help='override T (default: fit on validation)')
    return parser


def main():
    parser = build_parser()
    args = parser.parse_args()
    args.smoothed = not args.no_smoothed
    args.temperature_override = args.temperature
    print(args)

    dataset_dir = Path(args.dataset_dir)
    print(f'reading dataset from {dataset_dir}')
    train_sessions, valid_sessions, cal_sessions, test_sessions, num_items = read_dataset(dataset_dir)
    if valid_sessions is None:
        raise FileNotFoundError(f'{dataset_dir / "valid.txt"} is required to fit T')

    train_set = AugmentedDataset(train_sessions)
    val_set = AugmentedDataset(valid_sessions)
    cal_set = AugmentedDataset(cal_sessions)
    test_set = AugmentedDataset(test_sessions)

    loader_kwargs = dict(
        batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, collate_fn=collate_fn, pin_memory=True,
    )
    train_loader = DataLoader(train_set, **loader_kwargs)
    val_loader = DataLoader(val_set, **loader_kwargs)
    cal_loader = DataLoader(cal_set, **loader_kwargs)
    test_loader = DataLoader(test_set, **loader_kwargs)

    device = th.device('cuda' if th.cuda.is_available() else 'cpu')
    print(f'Using device: {device}')
    print(f'CUDA available: {th.cuda.is_available()}')
    if th.cuda.is_available():
        print(f'CUDA device count: {th.cuda.device_count()}')
        print(f'CUDA device 0 name: {th.cuda.get_device_name(0)}')

    model = SelfAttentiveSessionEncoder(
        num_items=num_items, n_layers=args.num_layers,
        hidden_size=args.embedding_dim, hidden_dropout_prob=args.feat_drop,
        max_session_length=args.max_session_len, n_head=args.num_heads,
        logit_type=args.logit_type, scale=args.scale, batchnorm=args.batchnorm,
    )
    print(f'Loading model weights from {args.model_path}')
    model.load_state_dict(th.load(args.model_path, map_location=device))
    model.to(device)

    method_results = run_set_rec_methods(
        model, train_loader, val_loader, cal_loader, test_loader, device, args,
    )
    print_summary_table(method_results, fixed_k=args.fixed_k)


if __name__ == '__main__':
    main()
