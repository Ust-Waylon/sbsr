"""
Training script for Atten-Mixer+ with adaptive intent scaling and soft allocation.
"""
import argparse
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch as th
from torch import nn, optim
from torch.utils.data import DataLoader
from tqdm import tqdm

from dataset import read_dataset, AugmentedDataset
from atten_mixer_plus.model import AttenMixerPlusModel


def build_parser():
    parser = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument('--dataset-dir', default='datasets/yoochoose64/', help='dataset directory')
    # Model
    parser.add_argument('--hidden-size', type=int, default=256, help='hidden state size')
    parser.add_argument('--heads', type=int, default=8, help='number of attention heads')
    parser.add_argument('--last-k', type=int, default=8, help='max intent levels (l_max)')
    parser.add_argument('--feat-drop', type=float, default=0.1, help='dropout ratio')
    parser.add_argument('--no-norm', action='store_true', help='disable L2 normalization')
    parser.add_argument('--no-scale', action='store_true', help='disable score scaling')
    parser.add_argument('--no-lp-pool', action='store_true', help='disable LP pooling in attention')
    parser.add_argument('--lp', type=int, default=4, help='LP norm order for pooling')
    parser.add_argument('--decay-lambda', type=float, default=0.8, help='soft allocator decay factor')
    # Training
    parser.add_argument('--lr', type=float, default=1e-3, help='learning rate')
    parser.add_argument('--lr-dc-step', type=int, default=3, help='lr scheduler step size')
    parser.add_argument('--lr-dc', type=float, default=0.1, help='lr scheduler decay factor')
    parser.add_argument('--batch-size', type=int, default=100, help='batch size')
    parser.add_argument('--epochs', type=int, default=100, help='number of epochs')
    parser.add_argument('--weight-decay', type=float, default=1e-5, help='L2 regularization')
    parser.add_argument('--Ks', default='10,20', help='values of K for evaluation metrics')
    parser.add_argument('--patience', type=int, default=5, help='early stopping patience')
    parser.add_argument('--num-workers', type=int, default=4, help='data loading workers')
    parser.add_argument('--valid-split', type=float, default=0.1, help='validation split fraction')
    parser.add_argument('--log-interval', type=int, default=100, help='log every N batches')
    parser.add_argument('--max-session-len', type=int, default=50, help='max session length')
    parser.add_argument('--pretrain-model-path', type=str, default=None, help='load pretrained weights')
    parser.add_argument('--cuda-device', type=int, default=0, help='CUDA device ID')
    parser.add_argument('--save-dir', type=str, default='saved_models', help='directory to save model weights')
    return parser


def collate_fn(samples):
    sessions, labels = zip(*samples)
    sessions = th.LongTensor(sessions)
    labels = th.LongTensor(labels)
    return sessions, labels


def train(model, loader, optimizer, criterion, device, epoch, log_interval=100):
    model.train()
    for i, batch in tqdm(enumerate(loader), total=len(loader), leave=False):
        item_seq, labels = batch
        item_seq = item_seq.to(device)
        labels = labels.to(device)
        optimizer.zero_grad()
        logits = model.forward(item_seq)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()
        if i % log_interval == 0:
            print(f'Epoch {epoch} | Batch {i} | Loss {loss.item():.4f}')


def print_results(results):
    for metric in results:
        print(f'{metric}: {results[metric]:.4f}')


def evaluate(model, data_loader, device, Ks=(20,)):
    model.eval()
    num_samples = 0
    results = defaultdict(float)
    with th.no_grad():
        for batch in data_loader:
            item_seq, labels = batch
            item_seq = item_seq.to(device)
            labels = labels.to(device)
            logits = model.forward(item_seq)
            topk_ids = th.topk(logits, max(Ks), dim=1)[1]
            batch_size = topk_ids.shape[0]
            num_samples += batch_size
            for K in Ks:
                hit_ranks = th.where(topk_ids[:, :K] == labels.unsqueeze(1))[1] + 1
                hit_ranks = hit_ranks.float().cpu()
                results[f'HR@{K}'] += hit_ranks.numel()
                results[f'MRR@{K}'] += hit_ranks.reciprocal().sum().item()
                results[f'NDCG@{K}'] += th.log2(1 + hit_ranks).reciprocal().sum().item()
    for metric in results:
        results[metric] /= num_samples
    print_results(results)
    return results


def main():
    parser = build_parser()
    args = parser.parse_args()
    print(args)

    os.environ['CUDA_VISIBLE_DEVICES'] = str(args.cuda_device)
    args.Ks = [int(K) for K in args.Ks.split(',')]

    dataset_dir = Path(args.dataset_dir)
    print(f'reading dataset from {dataset_dir}')
    train_sessions, _file_valid, cal_sessions, test_sessions, num_items = read_dataset(dataset_dir)

    if args.valid_split is not None:
        num_valid = int(len(train_sessions) * args.valid_split)
        valid_sessions = train_sessions[-num_valid:]
        train_sessions = train_sessions[:-num_valid]
    else:
        valid_sessions = cal_sessions

    train_set = AugmentedDataset(train_sessions, max_session_len=args.max_session_len, pad_right=True)
    valid_set = AugmentedDataset(valid_sessions, max_session_len=args.max_session_len, pad_right=True)
    test_set = AugmentedDataset(test_sessions, max_session_len=args.max_session_len, pad_right=True)

    train_loader = DataLoader(
        train_set, batch_size=args.batch_size, shuffle=True, drop_last=True,
        num_workers=args.num_workers, collate_fn=collate_fn, pin_memory=True,
    )
    valid_loader = DataLoader(
        valid_set, batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, collate_fn=collate_fn, pin_memory=True,
    )
    test_loader = DataLoader(
        test_set, batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, collate_fn=collate_fn, pin_memory=True,
    )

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
    device = th.device('cuda' if th.cuda.is_available() else 'cpu')
    model.to(device)
    criterion = nn.CrossEntropyLoss()

    optimizer_params = [{'params': model.parameters(), 'weight_decay': args.weight_decay}]
    optimizer = optim.Adam(optimizer_params, lr=args.lr)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=args.lr_dc_step, gamma=args.lr_dc)

    os.makedirs(args.save_dir, exist_ok=True)
    timestamp = time.strftime('%Y-%m-%d-%H-%M-%S', time.localtime(time.time()))
    ds_name = Path(args.dataset_dir).name.rstrip('/')
    best_model_path = os.path.join(args.save_dir, f'atten_mixer_plus_{ds_name}_{timestamp}.pth')

    patience = args.patience
    best_results = defaultdict(float)

    if args.pretrain_model_path:
        print(f"=== Loading pretrained model from {args.pretrain_model_path} ===")
        model.load_state_dict(th.load(args.pretrain_model_path))
        best_model_path = args.pretrain_model_path
    else:
        print("=== Stage 1: Training Atten-Mixer+ ===")
        for epoch in range(args.epochs):
            train(model, train_loader, optimizer, criterion, device, epoch, args.log_interval)
            scheduler.step()
            results = evaluate(model, valid_loader, device, Ks=args.Ks)
            if results['HR@20'] > best_results.get('HR@20', 0):
                best_results = results
                patience = args.patience
                th.save(model.state_dict(), best_model_path)
                print(f"  New best HR@20: {results['HR@20']:.4f}, saved to {best_model_path}")
            else:
                patience -= 1
                print(f"  patience remaining: {patience}")
                if patience == 0:
                    break

        print("Best validation results:")
        print_results(best_results)

    model.load_state_dict(th.load(best_model_path))
    print("\nTest results:")
    evaluate(model, test_loader, device, Ks=args.Ks)

    print("\nDone.")


if __name__ == '__main__':
    main()
