"""Risk-aware Temporal Graph Attention layer (Eq. 3-6 of the paper).
风险感知时序图注意力层（论文式3–6）。

Key design: time-decay and risk factors are injected INTO the attention logits
(multiplicative in coefficient space), not applied as post-hoc edge weights.
核心设计：时间衰减与风险因子注入注意力logit（系数空间乘性），而非事后边加权。
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class TimeEncoder(nn.Module):
    """Learnable-frequency cosine time encoding phi(Δt) = cos(ω·Δt). / 可学习频率余弦时间编码。"""

    def __init__(self, dim: int):
        super().__init__()
        self.omega = nn.Parameter(torch.randn(dim) * 0.1)

    def forward(self, dt: torch.Tensor):
        # dt: [E] -> [E, dim]
        return torch.cos(dt.unsqueeze(-1) * self.omega.unsqueeze(0))


class RiskAwareTemporalAttentionLayer(nn.Module):
    """Single RA-TGAT layer with H heads. / 单层H头RA-TGAT。"""

    def __init__(self, in_dim, out_dim, time_dim, heads=4, lam=0.01, gamma=1.0,
                 dropout=0.2, negative_slope=0.2):
        super().__init__()
        self.heads, self.out_dim = heads, out_dim
        self.lam, self.gamma = lam, gamma
        self.W = nn.Linear(in_dim, heads * out_dim, bias=False)
        self.a = nn.Parameter(torch.empty(heads, 2 * out_dim + time_dim))
        nn.init.xavier_uniform_(self.a)
        self.time_enc = TimeEncoder(time_dim)
        self.leaky = nn.LeakyReLU(negative_slope)
        self.dropout = nn.Dropout(dropout)

    def forward(self, h, edge_index, edge_dt, edge_risk):
        """h: [N, in_dim]; edge_index: [2, E]; edge_dt: [E]; edge_risk: [E].
        Returns [N, heads*out_dim]."""
        N = h.size(0)
        Wh = self.W(h).view(N, self.heads, self.out_dim)      # [N, H, d]
        src, dst = edge_index[0], edge_index[1]
        phi = self.time_enc(edge_dt)                          # [E, d_T]

        # structural logit per head: a^T [Wh_src || Wh_dst || phi]
        cat = torch.cat([Wh[src], Wh[dst],
                         phi.unsqueeze(1).expand(-1, self.heads, -1)], dim=-1)  # [E, H, 2d+d_T]
        struct = self.leaky((cat * self.a.unsqueeze(0)).sum(-1))                # [E, H]

        # inject temporal decay and risk factors INTO the logit (Eq. 3), tanh-bounded
        # for optimization stability; bounded injection preserves Theorem 2 (monotonic decay).
        # 注入项以tanh有界化保证优化稳定；有界注入保持定理2的单调衰减性质。
        inject = torch.log(torch.exp(-self.lam * edge_dt) * (1 + self.gamma * edge_risk) + 1e-12)
        e = struct + torch.tanh(inject).unsqueeze(-1)                           # [E, H]

        # softmax over incoming edges of each dst node (per head)
        alpha = self._edge_softmax(e, dst, N)                                   # [E, H]
        alpha = self.dropout(alpha)

        # aggregate with residual connection to stabilize deep stacking
        out = torch.zeros(N, self.heads, self.out_dim, device=h.device)
        msg = Wh[src] * alpha.unsqueeze(-1)
        out.index_add_(0, dst, msg)
        out = F.elu(out.reshape(N, self.heads * self.out_dim))
        return out + h if h.shape == out.shape else out

    @staticmethod
    def _edge_softmax(e, index, N):
        # numerically stable softmax grouped by `index`
        e_max = torch.full((N, e.size(1)), float("-inf"), device=e.device)
        e_max.scatter_reduce_(0, index.unsqueeze(-1).expand_as(e), e, reduce="amax", include_self=True)
        e_exp = torch.exp(e - e_max[index])
        denom = torch.zeros(N, e.size(1), device=e.device)
        denom.index_add_(0, index, e_exp)
        return e_exp / (denom[index] + 1e-16)


class RATGATEncoder(nn.Module):
    """L-layer RA-TGAT encoder. / L层RA-TGAT编码器。"""

    def __init__(self, in_dim, hidden_dim, time_dim, heads, layers, lam, gamma, dropout):
        super().__init__()
        self.in_proj = nn.Linear(in_dim, hidden_dim)
        self.layers = nn.ModuleList([
            RiskAwareTemporalAttentionLayer(hidden_dim, hidden_dim // heads, time_dim,
                                            heads=heads, lam=lam, gamma=gamma,
                                            dropout=dropout)
            for _ in range(layers)
        ])
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, edge_index, edge_dt, edge_risk):
        h = self.in_proj(x)
        for layer in self.layers:
            h = self.dropout(layer(h, edge_index, edge_dt, edge_risk))
        return h
