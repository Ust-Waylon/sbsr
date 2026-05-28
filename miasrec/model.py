"""
MiaSRec model — Multi-interest Adaptive Session Recommendation.
Standalone PyTorch implementation compatible with cp_sbr CP evaluation.
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence
from entmax import entmax_bisect


# ---------------------------------------------------------------------------
#  Reverse-sequence helpers (required by MiaSRec's reversed-session design)
# ---------------------------------------------------------------------------

def _accumulate_sizes(sizes):
    acc = torch.zeros_like(sizes)
    acc[1:] = torch.cumsum(sizes, dim=0)[:-1]
    return acc


def _reverse_packed_indices(batch_sizes, device=None):
    if device is None:
        device = batch_sizes.device
    batch_sizes = batch_sizes.to(device=device)
    acc_batch_sizes = _accumulate_sizes(batch_sizes)
    minor_ptr = torch.repeat_interleave(batch_sizes)
    major_ptr = torch.repeat_interleave(acc_batch_sizes, batch_sizes)
    major_ptr = torch.arange(major_ptr.size(0), device=major_ptr.device) - major_ptr
    _, token_sizes = torch.unique(major_ptr, sorted=True, return_counts=True)
    token_ptr = token_sizes[major_ptr] - minor_ptr - 1
    return acc_batch_sizes[token_ptr] + major_ptr


def _reverse_packed_sequence(sequence):
    indices = _reverse_packed_indices(
        batch_sizes=sequence.batch_sizes, device=sequence.data.device,
    )
    from torch.nn.utils.rnn import PackedSequence
    return PackedSequence(
        data=sequence.data[indices],
        batch_sizes=sequence.batch_sizes.detach().cpu(),
        sorted_indices=sequence.sorted_indices,
        unsorted_indices=sequence.unsorted_indices,
    )


# ---------------------------------------------------------------------------
#  TransNet — transformer-based session encoder
# ---------------------------------------------------------------------------

class TransNet(nn.Module):
    def __init__(self, hidden_size=100, n_layers=2, n_heads=2, inner_size=256,
                 hidden_dropout_prob=0.1, attn_dropout_prob=0.1, hidden_act='gelu',
                 layer_norm_eps=1e-5, initializer_range=0.02,
                 entmax_alpha=-1, max_repeat=2, max_session_length=19):
        super().__init__()
        self.hidden_size = hidden_size
        self.entmax_alpha = entmax_alpha
        self.max_repeat = max_repeat
        self.initializer_range = initializer_range

        self.position_embedding = nn.Embedding(
            max_session_length + 1, hidden_size,  # +1 for prepended mean token
        )
        self.repeat_embedding = nn.Embedding(
            max_repeat + 1, hidden_size, padding_idx=0,
        )

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_size, nhead=n_heads, dim_feedforward=inner_size,
            dropout=hidden_dropout_prob, activation=hidden_act,
            layer_norm_eps=layer_norm_eps, batch_first=True,
        )
        self.trm_encoder = nn.TransformerEncoder(
            encoder_layer, num_layers=n_layers,
        )

        self.LayerNorm = nn.LayerNorm(hidden_size, eps=layer_norm_eps)
        self.dropout = nn.Dropout(hidden_dropout_prob)

        self.highway_fn = nn.Linear(hidden_size * 2, hidden_size)
        self.importance_fn = nn.Linear(hidden_size * 2, 1)

        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            module.weight.data.normal_(mean=0.0, std=self.initializer_range)
        elif isinstance(module, nn.LayerNorm):
            module.bias.data.zero_()
            module.weight.data.fill_(1.0)
        if isinstance(module, nn.Linear) and module.bias is not None:
            module.bias.data.zero_()

    def forward(self, item_seq, item_emb):
        """item_seq: [B, L] (with prepended ones for mean token).
        item_emb:  [B, L, D] (with prepended mean embedding)."""
        B, L = item_seq.shape
        device = item_seq.device

        mask = item_seq.gt(0)  # [B, L]

        position_ids = torch.arange(L, dtype=torch.long, device=device)
        position_ids = position_ids.unsqueeze(0).expand(B, -1)
        position_embedding = self.position_embedding(position_ids)

        input_emb = item_emb + position_embedding

        # Repeat embedding: count how many times each item appears in the session
        is_repeat = (item_seq.unsqueeze(1) == item_seq.unsqueeze(2)).sum(dim=-1)
        is_repeat = torch.where(mask, is_repeat, 0)
        is_repeat = torch.clamp(is_repeat, max=self.max_repeat)
        repeat_emb = self.repeat_embedding(is_repeat)
        input_emb = input_emb + repeat_emb

        input_emb = self.LayerNorm(input_emb)
        input_emb = self.dropout(input_emb)

        # Bidirectional attention — only mask padding
        padding_mask = ~mask  # True = ignore in PyTorch Transformer

        trm_output = self.trm_encoder(
            input_emb, src_key_padding_mask=padding_mask,
        )  # [B, L, D]

        # Highway gate
        gate_vector = torch.sigmoid(
            self.highway_fn(torch.cat([item_emb, trm_output], dim=-1)),
        )
        output = gate_vector * item_emb + (1 - gate_vector) * trm_output

        # Importance scoring: concat mean-token output with each position
        output_w_mean = torch.cat([
            output[:, 0, :].unsqueeze(1).repeat(1, L, 1),  # mean-token repr
            output,
        ], dim=-1)
        importance = self.importance_fn(output_w_mean).to(torch.double)
        importance = torch.where(mask.unsqueeze(-1), importance, -9e15)

        gamma_prob = entmax_bisect(importance, self.entmax_alpha, dim=1)

        return output, gamma_prob


# ---------------------------------------------------------------------------
#  MiaSRecModel — top-level model
# ---------------------------------------------------------------------------

class MiaSRecModel(nn.Module):
    def __init__(self, num_items, hidden_size=100, n_layers=2, n_heads=2,
                 inner_size=256, hidden_dropout_prob=0.1, attn_dropout_prob=0.1,
                 hidden_act='gelu', layer_norm_eps=1e-5, initializer_range=0.02,
                 entmax_alpha=-1, max_repeat=2, max_session_length=19,
                 sess_dropout=0.1, item_dropout=0.1, temperature=0.07,
                 beta_logit=0.9):
        super().__init__()
        self.hidden_size = hidden_size
        self.temperature = temperature
        self.beta_logit = beta_logit
        self.max_session_length = max_session_length
        self.num_items = num_items
        self.initializer_range = initializer_range

        self.item_embedding = nn.Embedding(num_items, hidden_size, padding_idx=0)
        self.sess_dropout = nn.Dropout(sess_dropout)
        self.item_dropout = nn.Dropout(item_dropout)

        self.net = TransNet(
            hidden_size=hidden_size, n_layers=n_layers, n_heads=n_heads,
            inner_size=inner_size, hidden_dropout_prob=hidden_dropout_prob,
            attn_dropout_prob=attn_dropout_prob, hidden_act=hidden_act,
            layer_norm_eps=layer_norm_eps, initializer_range=initializer_range,
            entmax_alpha=entmax_alpha, max_repeat=max_repeat,
            max_session_length=max_session_length,
        )

        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, nn.Embedding) and module is not self.item_embedding:
            return  # TransNet handles its own embeddings
        if isinstance(module, nn.Linear):
            module.weight.data.normal_(mean=0.0, std=self.initializer_range)
            if module.bias is not None:
                module.bias.data.zero_()
        elif isinstance(module, nn.LayerNorm):
            module.bias.data.zero_()
            module.weight.data.fill_(1.0)

    def _reverse_session(self, item_seq):
        """Reverse each session so the most recent item comes first.
        The dataset uses LEFT-padding; flip(1) moves padding to the right
        and puts the most recent item at position 0."""
        return item_seq.flip(1)

    def get_item_embedding(self):
        item_emb = self.item_embedding.weight
        return F.normalize(item_emb, dim=-1)

    def get_session_embedding(self, item_seq):
        """Return a single session embedding [B, D] for rank-predictor use."""
        item_seq = self._reverse_session(item_seq)

        x = self.item_embedding(item_seq)  # [B, L, D]

        # Mean embedding (average over non-pad items)
        mask = item_seq.gt(0).to(torch.float)
        alpha = mask / mask.sum(dim=-1, keepdim=True)
        mean_emb = torch.sum(alpha.unsqueeze(-1) * x, dim=1)  # [B, D]

        x = torch.cat([mean_emb.unsqueeze(1), x], dim=1)  # [B, 1+L, D]
        x = self.sess_dropout(x)
        item_seq_w_mean = torch.cat([
            torch.ones_like(item_seq)[:, 0].view(-1, 1), item_seq,
        ], dim=1)

        output, importance_alpha = self.net(item_seq_w_mean, x)

        # Importance-weighted average of all output positions
        output = output * importance_alpha.to(torch.float)  # [B, 1+L, D]
        session_emb = output.sum(dim=1)  # [B, D]
        return F.normalize(session_emb, dim=-1)

    def forward(self, item_seq):
        """Return logits [B, N]."""
        item_seq = self._reverse_session(item_seq)

        x = self.item_embedding(item_seq)  # [B, L, D]

        # Mean embedding (average over non-pad items)
        mask = item_seq.gt(0).to(torch.float)
        alpha = mask / mask.sum(dim=-1, keepdim=True)
        mean_emb = torch.sum(alpha.unsqueeze(-1) * x, dim=1)  # [B, D]

        x = torch.cat([mean_emb.unsqueeze(1), x], dim=1)  # [B, 1+L, D]
        x = self.sess_dropout(x)
        item_seq_w_mean = torch.cat([
            torch.ones_like(item_seq)[:, 0].view(-1, 1), item_seq,
        ], dim=1)

        output, importance_alpha = self.net(item_seq_w_mean, x)
        output = output * importance_alpha.to(torch.float)

        # Zero out items whose importance went to zero
        zero_mask = (importance_alpha == 0)
        item_seq_w_mean[zero_mask[:, :, 0]] = 0

        output = F.normalize(output, dim=2)

        all_item_emb = self.item_embedding.weight
        all_item_emb = self.item_dropout(all_item_emb)
        all_item_emb = F.normalize(all_item_emb, dim=-1)

        logits_all = output @ all_item_emb.T  # [B, 1+L, N]

        max_logits = torch.max(logits_all, dim=1)[0] / self.temperature

        logits_all[item_seq_w_mean == 0] = 0
        mean_logits = torch.sum(logits_all, dim=1) / torch.sum(
            item_seq_w_mean != 0, dim=1, keepdim=True,
        )
        mean_logits = mean_logits / self.temperature

        logits = max_logits * self.beta_logit + mean_logits * (1 - self.beta_logit)
        return logits
