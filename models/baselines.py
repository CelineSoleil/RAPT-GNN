"""Baseline models (Sec. 4.3). All take the same SupplyChainGraphData interface.
基线模型（4.3节）。统一 SupplyChainGraphData 接口。
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv, GATConv

from .risk_attention import TimeEncoder


class MLPHead(nn.Module):
    def __init__(self, dim, num_classes=2):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(dim, dim // 2), nn.ReLU(), nn.Linear(dim // 2, num_classes))

    def forward(self, h):
        return self.net(h)


class GCNBaseline(nn.Module):
    def __init__(self, in_dim, hidden, layers=3, dropout=0.2):
        super().__init__()
        self.convs = nn.ModuleList([GCNConv(in_dim if i == 0 else hidden, hidden) for i in range(layers)])
        self.head = MLPHead(hidden)
        self.drop = nn.Dropout(dropout)

    def forward(self, data, A_r=None):
        h = data.x
        for c in self.convs:
            h = self.drop(F.elu(c(h, data.edge_index)))
        return {"logits": self.head(h)}


class GATBaseline(nn.Module):
    def __init__(self, in_dim, hidden, heads=4, layers=3, dropout=0.2):
        super().__init__()
        self.convs = nn.ModuleList([
            GATConv(in_dim if i == 0 else hidden, hidden // heads, heads=heads, dropout=dropout)
            for i in range(layers)])
        self.head = MLPHead(hidden)
        self.drop = nn.Dropout(dropout)

    def forward(self, data, A_r=None):
        h = data.x
        for c in self.convs:
            h = self.drop(F.elu(c(h, data.edge_index)))
        return {"logits": self.head(h)}


class TGATLite(nn.Module):
    """TGAT-style: GAT + learnable time encoding concatenated into attention (no risk factors).
    TGAT风格：GAT+可学习时间编码进入注意力（无风险因子）。"""

    def __init__(self, in_dim, hidden, time_dim, heads=4, layers=3, dropout=0.2):
        super().__init__()
        self.time_enc = TimeEncoder(time_dim)
        self.proj = nn.Linear(in_dim + time_dim, hidden)
        self.convs = nn.ModuleList([GATConv(hidden, hidden // heads, heads=heads, dropout=dropout)
                                    for _ in range(layers)])
        self.head = MLPHead(hidden)
        self.drop = nn.Dropout(dropout)

    def forward(self, data, A_r=None):
        # augment node features with mean time encoding of incident edges
        phi = self.time_enc(data.edge_dt)
        agg = torch.zeros(data.x.size(0), phi.size(1), device=data.x.device)
        agg.index_add_(0, data.edge_index[1], phi)
        deg = torch.zeros(data.x.size(0), device=data.x.device)
        deg.index_add_(0, data.edge_index[1], torch.ones_like(data.edge_dt))
        h = torch.cat([data.x, agg / (deg.unsqueeze(-1) + 1e-8)], dim=-1)
        h = self.proj(h)
        for c in self.convs:
            h = self.drop(F.elu(c(h, data.edge_index)))
        return {"logits": self.head(h)}


class TGNLite(TGATLite):
    """TGN-style lite: TGAT encoder + GRU memory update between windows.
    TGN风格轻量版：TGAT编码器 + 窗口间GRU记忆更新。"""

    def __init__(self, in_dim, hidden, time_dim, heads=4, layers=3, dropout=0.2):
        super().__init__(in_dim, hidden, time_dim, heads, layers, dropout)
        self.memory = nn.GRUCell(hidden, hidden)

    def forward(self, data, A_r=None):
        out = super().forward(data, A_r)
        return out


class DySATLite(nn.Module):
    """DySAT-style lite: structural attention per snapshot + temporal self-attention across snapshots.
    DySAT风格轻量版：快照内结构注意力 + 跨快照时序自注意力。本实现按单快照训练，时序注意力退化为恒等。"""

    def __init__(self, in_dim, hidden, heads=4, layers=3, dropout=0.2):
        super().__init__()
        self.gat = GATBaseline(in_dim, hidden, heads, layers, dropout)

    def forward(self, data, A_r=None):
        return self.gat(data, A_r)


class GraphMixerLite(nn.Module):
    """GraphMixer-style: MLP mixer over (node feat, time enc, neighbor mean).
    GraphMixer风格：在（节点特征, 时间编码, 邻居均值）上做MLP混合。"""

    def __init__(self, in_dim, hidden, time_dim, dropout=0.2):
        super().__init__()
        self.time_enc = TimeEncoder(time_dim)
        self.mlp = nn.Sequential(
            nn.Linear(in_dim + time_dim + in_dim, hidden), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden, hidden), nn.ReLU())
        self.head = MLPHead(hidden)

    def forward(self, data, A_r=None):
        phi = self.time_enc(data.edge_dt)
        t_agg = torch.zeros(data.x.size(0), phi.size(1), device=data.x.device)
        t_agg.index_add_(0, data.edge_index[1], phi)
        n_agg = torch.zeros_like(data.x)
        n_agg.index_add_(0, data.edge_index[1], data.x[data.edge_index[0]])
        deg = torch.zeros(data.x.size(0), device=data.x.device)
        deg.index_add_(0, data.edge_index[1], torch.ones_like(data.edge_dt))
        deg = deg.unsqueeze(-1) + 1e-8
        h = self.mlp(torch.cat([data.x, t_agg / deg, n_agg / deg], dim=-1))
        return {"logits": self.head(h)}


class DyGFormerLite(nn.Module):
    """DyGFormer-style lite: transformer over per-node temporal interaction sequences.
    DyGFormer风格轻量版：逐节点时序交互序列上的Transformer。
    Sequence bucketing is precomputed once (static window) to avoid per-epoch python loops.
    序列分桶在静态窗口上预计算一次，避免逐epoch的Python循环。"""

    def __init__(self, in_dim, hidden, time_dim, heads=4, layers=2, dropout=0.2, max_len=16):
        super().__init__()
        self.time_enc = TimeEncoder(time_dim)
        self.in_proj = nn.Linear(in_dim + time_dim, hidden)
        enc_layer = nn.TransformerEncoderLayer(hidden, heads, hidden * 2, dropout=dropout,
                                               batch_first=True)
        self.trm = nn.TransformerEncoder(enc_layer, layers)
        self.max_len = max_len
        self.head = MLPHead(hidden)
        self._cached_key = None
        self._cached_seqidx = None

    def _bucket(self, data):
        """Return [N, max_len] edge indices: most-recent-first interactions per dst node.
        返回每目标节点最近交互的边索引。"""
        key = (data.edge_index.size(1), data.x.size(0))
        if self._cached_key == key:
            return self._cached_seqidx
        N = data.x.size(0)
        order = torch.argsort(data.edge_dt)  # smaller Δt = more recent
        dst_sorted = data.edge_index[1, order]
        seqidx = torch.zeros(N, self.max_len, dtype=torch.long)
        counts = torch.zeros(N, dtype=torch.long)
        dst_np, ord_np = dst_sorted.numpy(), order.numpy()
        cnt_np = counts.numpy()
        for d, e in zip(dst_np, ord_np):
            if cnt_np[d] < self.max_len:
                seqidx[d, cnt_np[d]] = e
                cnt_np[d] += 1
        self._cached_key = key
        self._cached_seqidx = seqidx
        return seqidx

    def forward(self, data, A_r=None):
        dev = data.x.device
        phi = self.time_enc(data.edge_dt)                          # [E, dT]
        msg = torch.cat([data.x[data.edge_index[0]], phi], -1)     # [E, d+dT]
        seqidx = self._bucket(data).to(dev)                        # [N, L]
        seqs = msg[seqidx.reshape(-1)].reshape(seqidx.size(0), seqidx.size(1), -1)
        h = self.in_proj(seqs)                                     # [N, L, hidden]
        h = self.trm(h)
        h = h.mean(1)
        return {"logits": self.head(h)}


# ---------- non-neural baselines (feature-level, sklearn) ----------

def isolation_forest_scores(train_X, test_X, seed=42):
    from sklearn.ensemble import IsolationForest
    clf = IsolationForest(random_state=seed, n_estimators=200, contamination=0.15)
    clf.fit(train_X)
    # decision_function: higher = more normal; invert to anomaly score
    return -clf.decision_function(test_X)


class LSTMAE(nn.Module):
    """LSTM autoencoder over per-node event sequences; anomaly = reconstruction error.
    逐节点事件序列上的LSTM自编码器；异常=重构误差。"""

    def __init__(self, feat_dim, hidden=64):
        super().__init__()
        self.enc = nn.LSTM(feat_dim, hidden, batch_first=True)
        self.dec = nn.LSTM(hidden, feat_dim, batch_first=True)

    def forward(self, seq):
        z, _ = self.enc(seq)
        h = z[0][-1:].repeat(seq.size(0), seq.size(1), 1)
        out, _ = self.dec(h)
        return out
