"""
SASRec model definition — Self-Attentive Session Encoder.
"""
import torch
import torch.nn as nn


class SelfAttentionSessionEncoderLayer(nn.Module):
    def __init__(self, hidden_size, n_head, hidden_dropout_prob,
                 attn_dropout_prob, layer_norm_eps=1e-5):
        super().__init__()
        self.self_attention = nn.MultiheadAttention(
            embed_dim=hidden_size, num_heads=n_head,
            dropout=attn_dropout_prob, batch_first=True,
        )
        self.feedforward = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.Dropout(hidden_dropout_prob),
            nn.ReLU(),
            nn.Linear(hidden_size, hidden_size),
            nn.Dropout(hidden_dropout_prob),
        )
        self.out_dropout = nn.Dropout(hidden_dropout_prob)
        self.LayerNorm = nn.LayerNorm(hidden_size, eps=layer_norm_eps)

    def forward(self, input_tensor, attention_mask, padding_mask):
        input_tensor = self.LayerNorm(input_tensor)
        attn_output, _ = self.self_attention(
            input_tensor, input_tensor, input_tensor, attn_mask=attention_mask
        )
        attn_output = input_tensor + attn_output
        attn_output = self.LayerNorm(attn_output)
        ff_output = self.feedforward(attn_output)
        ff_output = input_tensor + ff_output
        ff_output = ff_output * padding_mask.unsqueeze(-1)
        return ff_output


class SelfAttentiveSessionEncoder(nn.Module):
    def __init__(self, num_items, hidden_size=50, n_head=1,
                 hidden_dropout_prob=0.5, attn_dropout_prob=0.5,
                 layer_norm_eps=1e-5, n_layers=2, max_session_length=10,
                 logit_type='dot', scale=1.0, batchnorm=False):
        super().__init__()
        self.num_items = num_items
        self.hidden_size = hidden_size
        self.n_head = n_head
        self.hidden_dropout_prob = hidden_dropout_prob
        self.attn_dropout_prob = attn_dropout_prob
        self.layer_norm_eps = layer_norm_eps
        self.n_layers = n_layers
        self.max_session_length = max_session_length
        self.logit_type = logit_type
        self.scale = scale
        self.batchnorm = batchnorm

        self.item_embedding = nn.Embedding(num_items, hidden_size)
        self.classifier_embedding = nn.Embedding(num_items, hidden_size)
        self.position_embedding = nn.Embedding(max_session_length, hidden_size)
        self.dropout = nn.Dropout(hidden_dropout_prob)
        self.layer_norm = nn.LayerNorm(hidden_size, eps=layer_norm_eps)
        self.layers = nn.ModuleList([
            SelfAttentionSessionEncoderLayer(
                hidden_size, n_head, hidden_dropout_prob,
                attn_dropout_prob, layer_norm_eps,
            ) for _ in range(n_layers)
        ])
        if self.batchnorm:
            self.item_bn = nn.BatchNorm1d(hidden_size)
            self.sess_bn = nn.BatchNorm1d(hidden_size)

    def get_attention_mask(self, item_seq, bidirectional=False):
        if bidirectional:
            return torch.zeros(item_seq.size(1), item_seq.size(1),
                               device=item_seq.device).bool()
        return torch.triu(torch.ones(item_seq.size(1), item_seq.size(1),
                                     device=item_seq.device), diagonal=1).bool()

    def get_padding_mask(self, item_seq):
        return (item_seq == 0).bool()

    def get_item_embedding(self):
        return self.item_embedding.weight

    def get_session_embedding(self, item_seq):
        position_ids = torch.arange(item_seq.size(1), dtype=torch.long,
                                    device=item_seq.device)
        position_ids = position_ids.unsqueeze(0).expand_as(item_seq)
        position_embedding = self.position_embedding(position_ids)
        item_embedding = self.item_embedding(item_seq)
        input_embedding = item_embedding + position_embedding
        input_embedding = self.dropout(input_embedding)

        padding_mask_bool = self.get_padding_mask(item_seq)
        padding_mask = torch.where(padding_mask_bool,
                                    torch.zeros_like(padding_mask_bool),
                                    torch.ones_like(padding_mask_bool))
        attention_mask = self.get_attention_mask(item_seq)

        for layer in self.layers:
            input_embedding = layer(input_embedding, attention_mask, padding_mask)

        return input_embedding[:, -1, :]

    def forward(self, item_seq):
        session_embedding = self.get_session_embedding(item_seq)
        item_embedding = self.get_item_embedding()

        if self.batchnorm:
            session_embedding = self.sess_bn(session_embedding)
            item_embedding = self.item_bn(item_embedding)

        if self.logit_type == 'dot':
            logits = torch.matmul(session_embedding, item_embedding.T)
        elif self.logit_type == 'euclidean':
            logits = -torch.cdist(session_embedding, item_embedding, p=2)
            logits = logits * self.scale
        else:
            raise ValueError(f"Invalid logit type: {self.logit_type}")

        return logits
