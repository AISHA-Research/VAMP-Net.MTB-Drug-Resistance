import torch
import torch.nn as nn
import torch.nn.functional as F

from .layers import SAB, PMA, gumbel_sigmoid, make_conv_block


# Main drug resistance prediction model with dual input paths
class DrugResistanceModel(nn.Module):
    def __init__(self, vocab_size, emb_dim=128, hidden_dim=128, token_size=5,
                 num_features=8, num_classes=2, num_heads=4, num_layers=2, conv_layers=1, conv_kernel=3,
                 dropout=0.1, pooling='mean', fusion_activation='sigmoid', activation='relu', gumbel_hard=False):
        super().__init__()
        vocab_size = vocab_size + 1  # for padding
        self.fusion_activation = fusion_activation
        self.gumbel_hard = gumbel_hard

        self.embedding = nn.Embedding(vocab_size, emb_dim, padding_idx=0)
        self.project_embedding = nn.Linear(emb_dim, hidden_dim) if emb_dim != hidden_dim else nn.Identity()

        self.encoder_sab = nn.Sequential(
            SAB(hidden_dim * token_size, hidden_dim, num_heads),
            *[SAB(hidden_dim, hidden_dim, num_heads) for _ in range(num_layers - 1)]
        )

        self.pma = PMA(hidden_dim, num_heads)

        self.conv2d_block = make_conv_block(
            num_features=num_features,
            hidden_dim=hidden_dim,
            num_layers=conv_layers,
            kernel_size=conv_kernel,
            dropout=dropout,
            activation=activation,
            fusion_activation=fusion_activation
        )

        if activation == "relu":
            self.act = nn.ReLU()
        elif activation == "gelu":
            self.act = nn.GELU()

        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim, 32),
            self.act,
            nn.Dropout(dropout),
            nn.Linear(32, num_classes)
        )

    def apply_fusion_gate(self, z_b):
        if self.fusion_activation == "sigmoid":
            return torch.sigmoid(z_b)
        elif self.fusion_activation == "gumbel":
            return gumbel_sigmoid(z_b, tau=1.0, hard=self.gumbel_hard)
        elif self.fusion_activation == "glu":
            return F.glu(z_b, dim=-1)
        elif self.fusion_activation == "tanh":
            return torch.tanh(z_b)
        elif self.fusion_activation == "softsign":
            return F.softsign(z_b)
        elif self.fusion_activation == "swish":
            return z_b * torch.sigmoid(z_b)
        else:
            raise ValueError(f"Unsupported fusion activation: {self.fusion_activation}")

    def forward(self, sequences, features, mask=None, per_variant_attention=None, return_attention=False):
        B, V, F = features.shape

        x_a = self.embedding(sequences)
        x_a = self.project_embedding(x_a)
        x_a = x_a.view(x_a.size(0), x_a.size(1), -1)
        z_a = x_a
        for sab_layer in self.encoder_sab:
            z_a = sab_layer(z_a, mask)

        x_b = features.permute(0, 2, 1).unsqueeze(-1)
        x_b = self.conv2d_block(x_b)
        z_b = x_b.squeeze(-1).permute(0, 2, 1)

        z_fused_list = []
        attn_list = []

        for i in range(B):
            valid_positions = mask[i].bool()
            a_i = z_a[i][valid_positions]
            b_i = z_b[i][valid_positions]

            gate = self.apply_fusion_gate(b_i)
            fused = a_i * gate + a_i
            z_fused_list.append(fused)

            pooled_i, attn_i = self.pma(fused.unsqueeze(0), return_attention=True)
            attn_vec = attn_i.mean(dim=0).squeeze(0).detach()
            attn_list.append(attn_vec)

        pooled = torch.stack([
            self.pma(fused.unsqueeze(0)).squeeze(0).squeeze(0)
            for fused in z_fused_list
        ])

        logits = self.classifier(pooled)

        if return_attention:
            return logits, attn_list
        return logits


# Scientific References
# Set Transformer (Lee et al., 2019):
# https://arxiv.org/abs/1810.00825
# Used for SAB and PMA to model sets (unordered SNPs or variants).
#
# For Gating:
# https://arxiv.org/pdf/1912.09363
# https://arxiv.org/pdf/1907.00135
