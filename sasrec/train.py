"""
Training script for SASRec.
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
from sasrec.model import SelfAttentiveSessionEncoder


def build_parser():
    parser = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument('--dataset-dir', default='datasets/yoochoose64/', help='dataset directory')
    parser.add_argument('--embedding-dim', type=int, default=64, help='embedding size')
    parser.add_argument('--num-layers', type=int, default=3, help='number of layers')
    parser.add_argument('--num-heads', type=int, default=2, help='number of attention heads')
    parser.add_argument('--feat-drop', type=float, default=0.2, help='dropout ratio')
    parser.add_argument('--lr', type=float, default=1e-3, help='learning rate')
    parser.add_argument('--batch-size', type=int, default=512, help='batch size')
    parser.add_argument('--epochs', type=int, default=100, help='number of epochs')
    parser.add_argument('--weight-decay', type=float, default=1e-4, help='L2 regularization')
    parser.add_argument('--Ks', default='10,20', help='values of K for evaluation metrics')
    parser.add_argument('--patience', type=int, default=5, help='early stopping patience')
    parser.add_argument('--num-workers', type=int, default=4, help='data loading workers')
    parser.add_argument('--valid-split', type=float, default=0.1, help='validation split fraction')
    parser.add_argument('--log-interval', type=int, default=100, help='log every N batches')
    parser.add_argument('--max-session-len', type=int, default=19, help='max session length')
    parser.add_argument('--logit-type', type=str, default='dot', choices=['dot', 'euclidean'])
    parser.add_argument('--scale', type=float, default=1.0, help='logit scale')
    parser.add_argument('--batchnorm', action='store_true', help='use batch normalization')
    parser.add_argument('--pretrain-model-path', type=str, default=None, help='load pretrained weights')
    parser.add_argument('--cuda-device', type=int, default=0, help='CUDA device ID')
    parser.add_argument('--save-dir', type=str, default='saved_models', help='directory to save model weights')
    return parser


def collate_fn(samples):
    sessions, labels = zip(*samples)
    sessions = th.LongTensor(sessions)
    labels = th.LongTensor(labels)
    return sessions, labels


def prepare_batch(batch, device):
    inputs, labels = batch
    inputs_gpu = th.stack([th.LongTensor(x) for x in inputs]).to(device)
    labels_gpu = labels.to(device)
    return inputs_gpu, labels_gpu


def train(model, train_loader, optimizer, criterion, device, epoch,
          log_interval=100, bpr_max_args=None, valid_loader=None):
    model.train()
    threshold = None
    if bpr_max_args is not None and bpr_max_args.bpr_max:
        model.eval()
        cal_scores = []
        with th.no_grad():
            for batch in valid_loader:
                inputs, labels = prepare_batch(batch, device)
                logits = model.forward(inputs)
                probs = th.nn.functional.softmax(logits, dim=1)
                cal_scores.append(probs[th.arange(logits.size(0)), labels])
        cal_scores = th.cat(cal_scores)
        n = cal_scores.size(0)
        threshold = th.quantile(cal_scores, bpr_max_args.alpha * (1 + 1 / n), interpolation='higher')
        model.train()

    for i, batch in tqdm(enumerate(train_loader), total=len(train_loader), leave=False):
        inputs, labels = prepare_batch(batch, device)
        optimizer.zero_grad()
        logits = model.forward(inputs)
        loss = criterion(logits, labels)
        if bpr_max_args is not None and bpr_max_args.bpr_max:
            bpr_max_loss = _calculate_bpr_max_loss(logits, labels, threshold,
                                                    getattr(bpr_max_args, 'bpr_max_reg', 0.01))
            loss = loss + bpr_max_args.bpr_max_weight * bpr_max_loss
        loss.backward()
        optimizer.step()
        if i % log_interval == 0:
            print(f'Epoch {epoch} | Batch {i} | Loss {loss.item():.4f}')


def _calculate_bpr_max_loss(logits, labels, threshold, reg_weight=0.01):
    probs = th.nn.functional.softmax(logits, dim=1)
    in_set_mask = probs >= threshold
    in_set_mask.scatter_(1, labels.unsqueeze(1), False)
    pos_logits = logits.gather(1, labels.unsqueeze(1))
    neg_logits = logits.masked_fill(~in_set_mask, -1e9)
    neg_softmax = th.nn.functional.softmax(neg_logits, dim=1)
    bpr_loss = -(neg_softmax * th.nn.functional.logsigmoid(pos_logits - neg_logits)).sum(dim=1)
    reg_loss = reg_weight * (neg_softmax * (neg_logits ** 2)).sum(dim=1)
    bpr_max_loss = bpr_loss + reg_loss
    has_negatives = in_set_mask.any(dim=1)
    return th.where(has_negatives, bpr_max_loss, th.zeros_like(bpr_max_loss)).mean()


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

    train_set = AugmentedDataset(train_sessions, max_session_len=args.max_session_len)
    valid_set = AugmentedDataset(valid_sessions, max_session_len=args.max_session_len)
    test_set = AugmentedDataset(test_sessions, max_session_len=args.max_session_len)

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

    model = SelfAttentiveSessionEncoder(
        num_items=num_items, n_layers=args.num_layers,
        hidden_size=args.embedding_dim, hidden_dropout_prob=args.feat_drop,
        max_session_length=args.max_session_len, n_head=args.num_heads,
        logit_type=args.logit_type, scale=args.scale, batchnorm=args.batchnorm,
    )
    device = th.device('cuda' if th.cuda.is_available() else 'cpu')
    model.to(device)
    criterion = nn.CrossEntropyLoss()

    if args.logit_type == 'euclidean':
        item_emb_param_ids = {id(p) for p in model.item_embedding.parameters()}
        base_params = [p for p in model.parameters() if id(p) not in item_emb_param_ids]
        optimizer_params = [
            {'params': base_params, 'weight_decay': args.weight_decay},
            {'params': model.item_embedding.parameters(), 'weight_decay': 0.0},
        ]
    else:
        optimizer_params = [{'params': model.parameters(), 'weight_decay': args.weight_decay}]

    if hasattr(criterion, 'parameters'):
        optimizer_params.append({'params': criterion.parameters(), 'weight_decay': args.weight_decay})

    optimizer = optim.AdamW(optimizer_params, lr=args.lr)

    os.makedirs(args.save_dir, exist_ok=True)
    timestamp = time.strftime('%Y-%m-%d-%H-%M-%S', time.localtime(time.time()))
    best_model_path = os.path.join(args.save_dir, f'sasrec_{timestamp}.pth')

    patience = args.patience
    best_results = defaultdict(float)

    # Stage 1: Train model
    if args.pretrain_model_path:
        print(f"=== Loading pretrained model from {args.pretrain_model_path} ===")
        model.load_state_dict(th.load(args.pretrain_model_path))
        best_model_path = args.pretrain_model_path
    else:
        print("=== Stage 1: Training SASRec ===")
        for epoch in range(args.epochs):
            train(model, train_loader, optimizer, criterion, device, epoch, args.log_interval)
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

    # Load best model for testing
    model.load_state_dict(th.load(best_model_path))
    print("\nTest results:")
    evaluate(model, test_loader, device, Ks=args.Ks)

    print("\nDone.")


if __name__ == '__main__':
    main()
