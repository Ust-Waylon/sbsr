"""
Atten-Mixer+ set recommendation evaluation entry point.

Loads AttenMixerPlusModel and dataset, then runs set recommendation methods from set_rec/.
"""
import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch as th
from torch.utils.data import DataLoader

from atten_mixer_plus.model import AttenMixerPlusModel
from dataset import read_dataset, AugmentedDataset
from set_rec.evaluate import run_set_rec_methods, print_summary_table


def collate_fn(samples):
    sessions, labels = zip(*samples)
    sessions = th.LongTensor(sessions)
    labels = th.LongTensor(labels)
    return sessions, labels


def build_parser():
    parser = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument('--dataset-dir', default='datasets/yoochoose64/', help='the dataset directory')
    parser.add_argument('--model-path', required=True, help='path to the trained model weights (.pth file)')
    parser.add_argument('--hidden-size', type=int, default=256, help='hidden state size')
    parser.add_argument('--heads', type=int, default=8, help='number of attention heads')
    parser.add_argument('--last-k', type=int, default=8, help='max intent levels (l_max)')
    parser.add_argument('--feat-drop', type=float, default=0.1, help='dropout ratio')
    parser.add_argument('--no-norm', action='store_true', help='disable L2 normalization')
    parser.add_argument('--no-scale', action='store_true', help='disable score scaling by 12')
    parser.add_argument('--no-lp-pool', action='store_true', help='disable LP pooling in attention')
    parser.add_argument('--lp', type=int, default=4, help='LP norm order for pooling')
    parser.add_argument('--decay-lambda', type=float, default=0.8, help='soft allocator decay factor')
    parser.add_argument('--batch-size', type=int, default=512, help='the batch size for evaluation')
    parser.add_argument('--num-workers', type=int, default=4, help='the number of processes to load data')
    parser.add_argument('--max-session-len', type=int, default=50, help='maximum length of a session')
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
    parser.add_argument('--cuda-device', type=str, default='0', help='CUDA device ID')
    return parser


def main():
    parser = build_parser()
    args = parser.parse_args()
    args.smoothed = not args.no_smoothed
    args.temperature_override = args.temperature
    os.environ['CUDA_VISIBLE_DEVICES'] = args.cuda_device
    print(args)

    dataset_dir = Path(args.dataset_dir)
    print(f'reading dataset from {dataset_dir}')
    train_sessions, valid_sessions, cal_sessions, test_sessions, num_items = read_dataset(dataset_dir)
    if valid_sessions is None:
        raise FileNotFoundError(f'{dataset_dir / "valid.txt"} is required to fit T')

    ds_kwargs = dict(max_session_len=args.max_session_len, pad_right=True)
    train_set = AugmentedDataset(train_sessions, **ds_kwargs)
    val_set = AugmentedDataset(valid_sessions, **ds_kwargs)
    cal_set = AugmentedDataset(cal_sessions, **ds_kwargs)
    test_set = AugmentedDataset(test_sessions, **ds_kwargs)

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

    model = AttenMixerPlusModel(
        num_items=num_items,
        hidden_size=args.hidden_size,
        heads=args.heads,
        last_k=args.last_k,
        dropout=args.feat_drop,
        norm=not args.no_norm,
        scale=not args.no_scale,
        use_lp_pool=not args.no_lp_pool,
        l_p=args.lp,
        max_session_len=args.max_session_len,
        decay_lambda=args.decay_lambda,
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
