"""Graph dataset construction: temporal snapshots, event->node label aggregation (Eq. 1),
risk propagation matrix (Eq. 7), leakage-free temporal split.
图数据集构建：时序快照、事件→节点标签聚合（式1）、风险传播矩阵（式7）、无泄漏时间序划分。
"""
import numpy as np
import pandas as pd
import torch


class SupplyChainGraphData:
    """Container for one temporal window of the dynamic graph. / 动态图单时间窗容器。"""

    def __init__(self, x, prior_risk, edge_index, edge_dt, edge_risk, y, node_ids):
        self.x = x                      # [N, d] node features
        self.prior_risk = prior_risk    # [N] prior risk R
        self.edge_index = edge_index    # [2, E]
        self.edge_dt = edge_dt          # [E] time interval Δt_ij (days, float)
        self.edge_risk = edge_risk      # [E] event risk r_ij
        self.y = y                      # [N] node labels (Eq. 1) or None for test-window inference
        self.node_ids = node_ids

    def to(self, device):
        for k in ("x", "prior_risk", "edge_index", "edge_dt", "edge_risk"):
            setattr(self, k, getattr(self, k).to(device))
        if self.y is not None:
            self.y = self.y.to(device)
        return self


def _node_features(nodes: pd.DataFrame, ev: pd.DataFrame = None):
    """Node features: static attributes + within-window event evidence aggregates.
    节点特征：静态属性 + 窗口内事件证据聚合（平均/最大事件风险、平均温度、平均时长、度数）。
    The aggregates give the detector measurable signals consistent with the paper's
    anomaly semantics (temperature violation, delay, deviation), cf. Sec. 3.1 Table 1.
    聚合特征为检测器提供与论文异常语义一致的可测信号（温控、延迟、偏移），见3.1节表1。"""
    base = nodes[["production", "temperature", "humidity", "trust"]].values.astype(np.float32)
    mr_raw = None
    if ev is not None and len(ev):
        agg_s = ev.groupby("source").agg(mr=("risk_score", "mean"), xr=("risk_score", "max"),
                                         mt=("temperature", "mean"), md=("transport_time", "mean"),
                                         deg=("risk_score", "size"))
        agg_t = ev.groupby("target").agg(mr2=("risk_score", "mean"), deg2=("risk_score", "size"))
        agg_s = agg_s.reindex(nodes.node_id.values, fill_value=0.0)
        agg_t = agg_t.reindex(nodes.node_id.values, fill_value=0.0)
        # raw (unnormalized) mean event risk, used as R̂ anchor for L_risk (Sec. 3.8)
        mr_raw = agg_s["mr"].values.astype(np.float32).copy()
        ev_agg = np.hstack([agg_s.values, agg_t.values]).astype(np.float32)
        feats = np.hstack([base, ev_agg])
    else:
        feats = base
    # keep prior risk as an explicit input feature as well (paper Table 1: historical risk)
    feats = np.hstack([feats, nodes["risk"].values.astype(np.float32).reshape(-1, 1)])
    feats = (feats - feats.mean(0)) / (feats.std(0) + 1e-8)
    if mr_raw is not None:
        # append raw R̂ channel AFTER normalization (it is a target anchor, not a feature)
        feats = np.hstack([feats, mr_raw.reshape(-1, 1)])
    return torch.tensor(feats, dtype=torch.float)


def build_window(nodes: pd.DataFrame, events: pd.DataFrame, t_lo: int, t_hi: int,
                 ref_time: int, tau: float, with_labels: bool):
    """Build graph for events in [t_lo, t_hi]; Δt measured w.r.t. ref_time.
    以 [t_lo, t_hi] 内事件建图；Δt 相对 ref_time 计算。"""
    ev = events[(events.timestamp >= t_lo) & (events.timestamp <= t_hi)]
    x = _node_features(nodes, ev)
    prior_risk = torch.tensor(nodes["risk"].values, dtype=torch.float)
    edge_index = torch.tensor(ev[["source", "target"]].values.T, dtype=torch.long)
    edge_dt = torch.tensor((ref_time - ev["timestamp"]).values, dtype=torch.float)
    edge_risk = torch.tensor(ev["risk_score"].values, dtype=torch.float)

    y = None
    if with_labels:
        ev = ev.copy()
        ev["anom"] = (ev.event_type != "normal").astype(int)
        total = pd.concat([ev.groupby("source")["anom"].size(),
                           ev.groupby("target")["anom"].size()]).groupby(level=0).sum()
        anom = pd.concat([ev[ev.anom == 1].groupby("source")["anom"].size(),
                          ev[ev.anom == 1].groupby("target")["anom"].size()]).groupby(level=0).sum()
        ratio = (anom.reindex(nodes.node_id.values, fill_value=0)
                 / total.reindex(nodes.node_id.values, fill_value=0).clip(lower=1))
        y = torch.tensor((ratio.values >= tau).astype(np.int64))
    return SupplyChainGraphData(x, prior_risk, edge_index, edge_dt, edge_risk, y,
                                nodes.node_id.values)


def build_propagation_matrix(nodes: pd.DataFrame, events: pd.DataFrame, t_lo: int, t_hi: int,
                             eta: float = 0.01):
    """Risk propagation matrix A_r (Eq. 7), row-normalized, built from TRAIN window only.
    风险传播矩阵 A_r（式7），行归一化，仅用训练窗构建（防泄漏）。"""
    n = len(nodes)
    ev = events[(events.timestamp >= t_lo) & (events.timestamp <= t_hi)]
    # connection strength c_ij: normalized interaction frequency
    cnt = ev.groupby(["source", "target"]).size()
    c_max = max(cnt.max(), 1)
    # risk correlation q_ij: mean co-occurring event risk
    q = ev.groupby(["source", "target"])["risk_score"].mean()
    # normalized distance d_ij
    d = ev.groupby(["source", "target"])["distance"].mean()
    d_max = max(d.max(), 1e-8)

    A = torch.zeros(n, n)
    for (s, t), c in cnt.items():
        A[s, t] = (c / c_max) * float(q[(s, t)]) * float(np.exp(-eta * d[(s, t)] / d_max * 100))
    # row normalization; isolated rows get self-loop
    row_sum = A.sum(1, keepdim=True)
    isolated = (row_sum.squeeze(1) == 0)
    A[isolated, isolated] = 1.0
    row_sum = A.sum(1, keepdim=True)
    A = A / row_sum
    return A


def spectral_radius(A: torch.Tensor, iters: int = 100) -> float:
    """Power iteration estimate of rho(A). / 幂迭代估计谱半径。"""
    n = A.shape[0]
    v = torch.rand(n)
    v = v / v.norm()
    for _ in range(iters):
        v = A @ v
        nrm = v.norm()
        if nrm < 1e-12:
            return 0.0
        v = v / nrm
    return float((A @ v).norm())


def temporal_splits(days: int):
    """Leakage-free temporal split per paper Sec. 4.4. / 按论文4.4节的无泄漏时间序划分。"""
    d1, d2 = int(days * 240 / 365), int(days * 300 / 365)
    return {"train": (1, d1), "val": (d1 + 1, d2), "test": (d2 + 1, days)}
