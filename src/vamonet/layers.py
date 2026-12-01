import math

import torch
import torch.nn as nn
import torch.nn.functional as F

# code from https://github.com/juho-lee/set_transformer
# Official PyTorch implementation of the paper Set Transformer: A Framework for Attention-based Permutation-Invariant Neural Networks .
# Set Attention Block (SAB): from "Set Transformer" (Lee et al., 2019)
# Designed to model permutation-invariant sets using self-attention.
# Helps encode unordered SNP/variant sequences where position isn't strictly fixed.
# Pooling by Multihead Attention (PMA): also from Set Transformer paper
# Learns to aggregate variable-length sequences into fixed-size representations


class MAB(nn.Module):
    def __init__(self, dim_Q, dim_K, dim_V, num_heads, ln=False):
        super(MAB, self).__init__()
        self.dim_V = dim_V
        self.num_heads = num_heads
        self.fc_q = nn.Linear(dim_Q, dim_V)
        self.fc_k = nn.Linear(dim_K, dim_V)
        self.fc_v = nn.Linear(dim_K, dim_V)
        if ln:
            self.ln0 = nn.LayerNorm(dim_V)
            self.ln1 = nn.LayerNorm(dim_V)
        self.fc_o = nn.Linear(dim_V, dim_V)
        self.last_attention = None

    def forward(self, Q, K, masks=None, return_attention=False):
        Q = self.fc_q(Q)
        K, V = self.fc_k(K), self.fc_v(K)

        dim_split = self.dim_V // self.num_heads
        Q_ = torch.cat(Q.split(dim_split, 2), 0)
        K_ = torch.cat(K.split(dim_split, 2), 0)
        V_ = torch.cat(V.split(dim_split, 2), 0)

        scores = Q_.bmm(K_.transpose(1, 2)) / math.sqrt(self.dim_V)

        if masks is not None:
            masks = masks.bool()
            batch_size, seq_len = masks.size()

            q_mask = masks.unsqueeze(2)
            k_mask = masks.unsqueeze(1)
            attention_mask = (q_mask & k_mask)

            attention_mask = attention_mask.unsqueeze(1).expand(-1, self.num_heads, -1, -1)
            attention_mask = attention_mask.reshape(-1, seq_len, seq_len)

            scores = scores.masked_fill(~attention_mask, float("-inf"))

            max_scores, _ = scores.max(dim=-1, keepdim=True)
            exp_scores = torch.exp(scores - max_scores)
            exp_scores = exp_scores.masked_fill(~attention_mask, 0.0)
            A = exp_scores / (exp_scores.sum(dim=-1, keepdim=True) + 1e-9)
        else:
            A = torch.softmax(scores, dim=-1)

        self.last_attention = A.detach()

        O = torch.cat((Q_ + A.bmm(V_)).split(Q.size(0), 0), 2)
        O = O if getattr(self, "ln0", None) is None else self.ln0(O)
        O = O + F.relu(self.fc_o(O))
        O = O if getattr(self, "ln1", None) is None else self.ln1(O)

        if return_attention:
            return O, A
        return O


class SAB(nn.Module):
    def __init__(self, dim_in, dim_out, num_heads, ln=False):
        super(SAB, self).__init__()
        self.mab = MAB(dim_in, dim_in, dim_out, num_heads, ln=ln)

    def forward(self, X, mask=None, return_attention=False):
        return self.mab(X, X, mask, return_attention=return_attention)


class PMA(nn.Module):
    def __init__(self, dim, num_heads, num_seeds=1, ln=False):
        super(PMA, self).__init__()
        self.S = nn.Parameter(torch.Tensor(1, num_seeds, dim))
        nn.init.xavier_uniform_(self.S)
        self.mab = MAB(dim, dim, dim, num_heads, ln=ln)

    def forward(self, X, return_attention=False):
        if return_attention:
            return self.mab(self.S.repeat(X.size(0), 1, 1), X, return_attention=True)
        return self.mab(self.S.repeat(X.size(0), 1, 1), X)


def sample_gumbel(shape, eps=1e-20):
    U = torch.rand(shape)
    return -torch.log(-torch.log(U + eps) + eps)


# using Gumbel-Sigmoid (also known as the Binary Concrete distribution) allows you to create a differentiable approximation of a Bernoulli (binary) gate,
# which can be trained with backpropagation. It's useful when you want to sample binary gates (0 or 1) but still keep the model differentiable.
# serves as sort of feature selection
def gumbel_sigmoid(logits, tau=1.0, hard=False):
    """
    Differentiable binary gate using Gumbel-Sigmoid (Binary Concrete)
    """
    gumbel_noise = sample_gumbel(logits.shape).to(logits.device)
    y = torch.sigmoid((logits + gumbel_noise) / tau)

    if hard:
        y_hard = (y > 0.5).float()
        return (y_hard - y).detach() + y
    else:
        return y


def make_conv_block(num_features, hidden_dim, num_layers, kernel_size, dropout, activation, fusion_activation):
    layers = []
    in_channels = num_features
    out_channels = hidden_dim * (2 if fusion_activation == "glu" else 1)

    for i in range(num_layers):
        layers.append(nn.Conv2d(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=(kernel_size, 1),
            padding=(kernel_size // 2, 0)
        ))
        layers.append(nn.BatchNorm2d(out_channels))
        if activation == "relu":
            layers.append(nn.ReLU())
        elif activation == "gelu":
            layers.append(nn.GELU())
        layers.append(nn.Dropout(dropout))
        in_channels = out_channels
    return nn.Sequential(*layers)
