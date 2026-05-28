"""
Atten-Mixer+ — Dynamic and Adaptive Multi-Level Intent Mining.

Reference: Zhang et al., "Advancing Session-Based Recommendations with
Atten-Mixer+: Dynamic and Adaptive Multi-Level Intent Mining", ACM TIST 2025.

Hyperparameters from paper: L_max=8, decay λ=0.8, scale factor f=12, τ=0.01.
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
#  Adaptive Intent Scaler (AIS) — Section 4.4, Eqs 9-13
# ---------------------------------------------------------------------------

class AdaptiveIntentScaler(nn.Module):

    def __init__(self, hidden_size, l_max=8, reduction=64):
        super().__init__()
        self.hidden_size = hidden_size
        self.l_max = l_max
        # Input: d (hidden_size) + 2 (length + variance) = hidden_size + 2
        input_dim = hidden_size + 2
        self.fc1 = nn.Linear(input_dim, reduction)
        self.fc2 = nn.Linear(reduction, l_max)
        self.reset_parameters()

    def reset_parameters(self):
        for weight in self.parameters():
            weight.data.normal_(std=0.1)

    def forward(self, hidden, lengths):
        # hidden: [B, L, D]  (normalized)
        # lengths: [B]
        B, L, D = hidden.shape
        device = hidden.device

        # Compute mean per embedding dimension: [B, D]
        mask = (torch.arange(L, device=device).unsqueeze(0) < lengths.unsqueeze(1)).float()
        valid_counts = lengths.float().clamp(min=1)
        mean = (hidden * mask.unsqueeze(-1)).sum(dim=1) / valid_counts.unsqueeze(-1)

        # Compute variance per dimension: [B, D]
        diff = (hidden - mean.unsqueeze(1)) * mask.unsqueeze(-1)
        var = (diff ** 2).sum(dim=1) / valid_counts.unsqueeze(-1)  # [B, D]

        # Mean-pool the variance and mean to get scalar session features
        mean_pooled = mean.mean(dim=-1, keepdim=True)  # [B, 1]
        var_pooled = var.mean(dim=-1, keepdim=True)    # [B, 1]

        # Expand length to [B, 1]
        len_feat = lengths.float().unsqueeze(-1) / L  # normalized

        # Concatenate to form input vector I for each item position
        # Each position gets the same session-level features
        feat = torch.cat([mean_pooled, var_pooled, len_feat], dim=-1)  # [B, 3]

        # But the paper says the input I ∈ R^{n×(d+2)} — per-item features
        # So: concat each hidden state with its variance and session length
        # Actually the paper says: expand n and VAR to match H̃ shape
        # Meaning: each item position gets [h_i, len_expanded, var_expanded]
        len_expanded = lengths.float().view(B, 1, 1).expand(B, L, 1) / L
        var_expanded = var.unsqueeze(1).expand(B, L, D)
        var_per_item = (diff ** 2).mean(dim=-1, keepdim=True)  # per-item variance
        input_vec = torch.cat([hidden, var_per_item, len_expanded], dim=-1)  # [B, L, D+2]

        # First transformation: [B, L, D+2] → [B, L, reduction]
        h1 = F.relu(self.fc1(input_vec))
        # Second transformation: [B, L, reduction] → [B, L, l_max]
        h2 = self.fc2(h1)  # F.relu applied in the paper, but softmax later

        # Mask invalid positions
        h2 = h2 * mask.unsqueeze(-1)
        # Mean-pool over valid positions → [B, l_max]
        h2_pooled = h2.sum(dim=1) / valid_counts.unsqueeze(-1)

        # Softmax over levels → P(L_B): [B, l_max]
        p_lb = F.softmax(h2_pooled, dim=-1)

        # Soft argmax: L_B = Σ i * P(L_B)_i  (continuous, differentiable)
        level_indices = torch.arange(1, self.l_max + 1, device=device).float()  # [l_max]
        lb_soft = (p_lb * level_indices).sum(dim=-1)  # [B]  — continuous value in [1, l_max]

        return lb_soft, p_lb


# ---------------------------------------------------------------------------
#  Soft Allocator — Section 4.4, Eqs 14-16
# ---------------------------------------------------------------------------

class SoftAllocator(nn.Module):

    def __init__(self, hidden_size, l_max=8, decay_lambda=0.8, tau=0.01):
        super().__init__()
        self.hidden_size = hidden_size
        self.l_max = l_max
        self.decay_lambda = decay_lambda
        self.tau = tau

        # Trainable weight vector W and bias for relevance scoring
        self.W = nn.Parameter(torch.randn(hidden_size) * 0.1)
        self.b = nn.Parameter(torch.zeros(1))

        # Per-level linear projections (like original Atten-Mixer)
        # For level k, input is a pooled representation of top-k items
        # The pooling output has size hidden_size, so each linear_q maps D → D
        self.linear_q = nn.ModuleList([
            nn.Linear(hidden_size, hidden_size)
            for _ in range(l_max)
        ])

        self.reset_parameters()

    def reset_parameters(self):
        for weight in self.parameters():
            weight.data.normal_(std=0.1)

    def forward(self, hidden, lengths, lb_soft):
        # hidden: [B, L, D]  (normalized)
        # lengths: [B]
        # lb_soft: [B]  — continuous level from AIS
        B, L, D = hidden.shape
        device = hidden.device

        # Position indices for decay: n - i (distance from end)
        pos_idx = torch.arange(L, device=device).float()  # [L]
        dist_from_end = (lengths.unsqueeze(-1) - 1 - pos_idx).float()  # [B, L]

        # Eq 14: relevance weight r_i = σ(W^T h̃_i + b) · e^{-λ(n-i)}
        relevance_raw = torch.matmul(hidden, self.W) + self.b  # [B, L]
        relevance_sigmoid = torch.sigmoid(relevance_raw)
        decay = torch.exp(-self.decay_lambda * dist_from_end)  # [B, L]
        relevance = relevance_sigmoid * decay  # [B, L]

        # Mask invalid positions
        mask = (torch.arange(L, device=device).unsqueeze(0) < lengths.unsqueeze(1)).float()
        relevance = relevance * mask

        # Eq 15: softmax normalization
        relevance = relevance.masked_fill(mask == 0, float('-inf'))
        relevance_norm = F.softmax(relevance, dim=-1)  # [B, L]

        # Compute ranks of items by relevance (0-indexed, descending)
        # Higher relevance → lower rank number
        ranks = torch.argsort(torch.argsort(relevance_norm, dim=-1, descending=True),
                              dim=-1).float()  # [B, L]  — 0-indexed ranks

        hts_list = []
        for k in range(1, self.l_max + 1):
            # Eq 17: differentiable top-k mask
            # mask_i = 1 / (1 + exp((rank_i - k) / τ))
            soft_mask = torch.sigmoid(-(ranks - k) / self.tau)  # [B, L]

            # Apply mask to select top-k items
            selected = hidden * soft_mask.unsqueeze(-1)  # [B, L, D]

            # Deep sets (permutation-invariant operation): mean over selected items
            # Normalize by the expected number of selected items ≈ k
            group_repr = selected.sum(dim=1) / k  # [B, D]

            # Linear projection to form level-k query
            q_k = self.linear_q[k - 1](group_repr).unsqueeze(1)  # [B, 1, D]
            hts_list.append(q_k)

        hts = torch.cat(hts_list, dim=1)  # [B, l_max, D]

        # Normalize queries
        hts = hts / (torch.norm(hts, p=2, dim=-1, keepdim=True) + 1e-12)
        return hts


# ---------------------------------------------------------------------------
#  LastAttention — multi-head attention over last-k encodings (same as original)
# ---------------------------------------------------------------------------

class LastAttention(nn.Module):

    def __init__(self, hidden_size, heads, last_k=7, dropout=0.1,
                 use_lp_pool=True, l_p=4):
        super().__init__()
        self.hidden_size = hidden_size
        self.heads = heads
        self.last_k = last_k
        self.dropout = dropout
        self.use_lp_pool = use_lp_pool
        self.l_p = l_p

        self.linear_zero = nn.Linear(hidden_size, hidden_size, bias=True)
        self.linear_one = nn.Linear(hidden_size, hidden_size, bias=True)
        self.linear_two = nn.Linear(hidden_size, hidden_size, bias=True)
        self.linear_three = nn.Linear(hidden_size, heads, bias=False)
        self.linear_four = nn.Linear(hidden_size, hidden_size, bias=False)
        self.linear_five = nn.Linear(hidden_size, hidden_size, bias=False)
        self.last_layernorm = nn.LayerNorm(hidden_size, eps=1e-8)
        self.reset_parameters()

    def reset_parameters(self):
        for weight in self.parameters():
            weight.data.normal_(std=0.1)

    def forward(self, ht, hidden, mask):
        B, L = hidden.shape[:2]
        D_h = self.hidden_size // self.heads

        q0 = self.linear_zero(ht).view(-1, ht.size(1), D_h)
        q1 = self.linear_one(hidden).view(-1, L, D_h)
        q2 = self.linear_two(hidden).view(-1, L, D_h)

        alpha = torch.sigmoid(torch.matmul(q0, q1.permute(0, 2, 1)))
        alpha = alpha.view(B, -1, L).permute(0, 2, 1)
        alpha = torch.softmax(2 * alpha, dim=1)

        if self.use_lp_pool:
            m = nn.LPPool1d(self.l_p, ht.size(1), stride=ht.size(1))
            alpha = m(alpha)
            alpha = torch.masked_fill(
                alpha, ~mask.bool().unsqueeze(-1), float('-inf'),
            )
            alpha = torch.softmax(2 * alpha, dim=1)

        alpha = F.dropout(alpha, p=self.dropout, training=self.training)

        a = torch.sum(
            (alpha.unsqueeze(-1) *
             q2.view(B, L, self.heads, D_h)).view(B, L, self.hidden_size) *
            mask.view(B, L, 1).float(), 1,
        )
        a = self.last_layernorm(a)
        return a, alpha


# ---------------------------------------------------------------------------
#  AttenMixerPlusModel — top-level model
# ---------------------------------------------------------------------------

class AttenMixerPlusModel(nn.Module):

    def __init__(self, num_items, hidden_size=256, heads=8, last_k=8,
                 dropout=0.1, norm=True, scale=True, use_lp_pool=True,
                 l_p=4, max_session_len=50, decay_lambda=0.8):
        super().__init__()
        self.hidden_size = hidden_size
        self.norm = norm
        self.scale = scale
        self.last_k = last_k  # l_max
        self.num_items = num_items
        self.max_session_len = max_session_len

        self.embedding = nn.Embedding(num_items, hidden_size)

        # Atten-Mixer+ specific modules
        self.ais = AdaptiveIntentScaler(hidden_size=hidden_size, l_max=last_k)
        self.soft_allocator = SoftAllocator(
            hidden_size=hidden_size, l_max=last_k,
            decay_lambda=decay_lambda,
        )

        self.mattn = LastAttention(
            hidden_size=hidden_size, heads=heads, last_k=last_k,
            dropout=dropout, use_lp_pool=use_lp_pool, l_p=l_p,
        )

        self.linear_transform = nn.Linear(hidden_size * 2, hidden_size, bias=True)
        self.dropout = dropout
        self.reset_parameters()

    def reset_parameters(self):
        stdv = 1.0 / math.sqrt(self.hidden_size)
        for weight in self.parameters():
            weight.data.uniform_(-stdv, stdv)

    def get_item_embedding(self):
        b = self.embedding.weight[1:]
        if self.norm:
            b = F.normalize(b, dim=-1)
        return b

    def get_session_embedding(self, item_seq):
        mask = (item_seq != 0).long()
        lengths = mask.sum(dim=1)
        hidden = self.embedding(item_seq)
        if self.norm:
            hidden = F.normalize(hidden, dim=-1)
        hidden = F.dropout(hidden, self.dropout, training=self.training)

        # AIS: predict optimal user intent level L_B
        lb_soft, _ = self.ais(hidden, lengths)

        # Soft Allocator: generate multi-level queries with differentiable top-k
        hts = self.soft_allocator(hidden, lengths, lb_soft)

        # Last item for hybrid preference
        ht0 = hidden[torch.arange(item_seq.size(0), device=item_seq.device), lengths - 1]

        ais, _ = self.mattn(hts, hidden, mask)
        a = self.linear_transform(torch.cat([ais, ht0], dim=-1))

        if self.norm:
            a = F.normalize(a, dim=-1)
        return a

    def forward(self, item_seq):
        mask = (item_seq != 0).long()
        lengths = mask.sum(dim=1)
        B, L = item_seq.shape
        device = item_seq.device

        hidden = self.embedding(item_seq)
        if self.norm:
            hidden = F.normalize(hidden, dim=-1)
        hidden = F.dropout(hidden, self.dropout, training=self.training)

        # AIS: predict optimal user intent level L_B
        lb_soft, _ = self.ais(hidden, lengths)

        # Soft Allocator: generate multi-level queries with differentiable top-k
        hts = self.soft_allocator(hidden, lengths, lb_soft)

        # Last item embedding
        ht0 = hidden[torch.arange(B, device=device), lengths - 1]

        ais, _ = self.mattn(hts, hidden, mask)
        a = self.linear_transform(torch.cat([ais, ht0], dim=-1))

        b = self.embedding.weight[1:]  # [N-1, D]

        if self.norm:
            a = F.normalize(a, dim=-1)
            b = F.normalize(b, dim=-1)

        b = F.dropout(b, self.dropout, training=self.training)
        scores = torch.matmul(a, b.T)

        if self.scale:
            # Paper uses scale factor f=12 for Atten-Mixer+
            scores = 12 * scores

        full_scores = torch.cat([
            torch.full((B, 1), -1e9, device=device, dtype=scores.dtype),
            scores,
        ], dim=1)
        return full_scores
