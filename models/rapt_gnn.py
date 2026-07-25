"""RAPT-GNN full model (Algorithm 1). / RAPT-GNN完整模型（算法1）。"""
import torch
import torch.nn as nn

from .risk_attention import RATGATEncoder
from .rpem import RPEM


class ZNorm(nn.Module):
    """Optional RMS normalization of propagated states (disabled by default: ablation showed
    raw-Z fusion performs equivalently at demo scale while keeping Z magnitude informative
    for path extraction, since A_r risk-attribution values are small by construction, Sec. 3.4).
    可选的传播状态RMS归一化（默认关闭：消融表明demo规模下原始Z融合性能相当，
    且保留Z量级信息有利于路径提取——A_r风险归因值本身较小，见3.4节）。"""

    def forward(self, Z):
        rms = Z.pow(2).mean(dim=-1, keepdim=True).sqrt()
        return Z / (rms + 1e-8)


class RAPT_GNN(nn.Module):
    def __init__(self, cfg, in_dim, use_rpem=True, use_time=True, use_risk=True,
                 inject_mode="logit"):
        """Ablation switches mirror paper Sec. 4.8 variants. / 消融开关对应论文4.8节变体。"""
        super().__init__()
        m = cfg["model"]
        self.use_rpem, self.use_time, self.use_risk, self.inject_mode = \
            use_rpem, use_time, use_risk, inject_mode
        lam = cfg["risk"]["lambda_time"] if use_time else 0.0
        gam = cfg["risk"]["gamma"] if use_risk else 0.0
        self.encoder = RATGATEncoder(
            in_dim=in_dim, hidden_dim=m["hidden_dim"], time_dim=m["time_dim"],
            heads=m["heads"], layers=m["layers"], lam=lam, gamma=gam,
            dropout=m["dropout"])
        self.rpem = RPEM(dim=m["hidden_dim"], steps=cfg["risk"]["K"],
                         delta=cfg["risk"]["delta"])
        self.beta = cfg["risk"]["beta"]
        self.classifier = nn.Sequential(
            nn.Linear(m["hidden_dim"], m["hidden_dim"] // 2), nn.ReLU(),
            nn.Linear(m["hidden_dim"] // 2, 2))

    def forward(self, data, A_r):
        H = self.encoder(data.x, data.edge_index, data.edge_dt, data.edge_risk)
        if self.use_rpem:
            Z, states = self.rpem(H, data.prior_risk, A_r)
            Zf = torch.tanh(Z)   # bound Z for stable fusion; Theorem-1 unaffected (tanh 1-Lipschitz)
        else:
            Z, states, Zf = torch.zeros_like(H), None, torch.zeros_like(H)
        Ht = H + self.beta * Zf                                 # Eq. 9 (bounded fusion)
        logits = self.classifier(Ht)                            # Eq. 10
        return {"logits": logits, "H": H, "Z": Zf, "states": states, "H_tilde": Ht}

    def risk_scores(self, data, A_r):
        out = self.forward(data, A_r)
        return torch.softmax(out["logits"], dim=-1)[:, 1]


def extract_risk_paths(A_r: torch.Tensor, scores: torch.Tensor, anomalous,
                       top_w: int = 3, depth: int = 3):
    """Trace top-w outgoing edges ranked by [A_r]_ij * s_j up to depth D_p (Sec. 3.6).
    自异常节点沿 [A_r]_ij·s_j 前 w 出边追踪至深度 D_p（3.6节）。"""
    paths = []
    for v in anomalous:
        stack, path = [(int(v), 0)], [int(v)]
        visited = {int(v)}
        while stack:
            cur, dep = stack.pop()
            if dep >= depth:
                continue
            row = A_r[cur] * scores
            vals, idx = torch.topk(row, min(top_w, row.numel()))
            for val, j in zip(vals.tolist(), idx.tolist()):
                if val <= 0 or j in visited:
                    continue
                visited.add(j)
                path.append(j)
                stack.append((j, dep + 1))
        paths.append(path)
    return paths


def extract_risk_paths_z(A_r: torch.Tensor, Z: torch.Tensor, anomalous,
                         top_w: int = 3, depth: int = 3):
    """Path tracing driven by PROPAGATED risk states Z (native RPEM artifact):
    rank successors by [A_r]_ij * mean(Z_j) — the model's own propagated risk signal,
    not the classifier score. Used for RPR-F1 with node-anchored matching (Sec. 4.5).
    由传播风险状态Z（RPEM原生产物）驱动的路径追踪：后继按 [A_r]_ij·mean(Z_j) 排序——
    使用模型自身传播的风险信号而非分类器评分。用于节点锚定匹配下的RPR-F1（4.5节）。"""
    zscore = Z.mean(dim=1)
    paths = []
    for v in anomalous:
        stack, path = [(int(v), 0)], [int(v)]
        visited = {int(v)}
        while stack:
            cur, dep = stack.pop()
            if dep >= depth:
                continue
            row = A_r[cur] * zscore
            vals, idx = torch.topk(row, min(top_w, row.numel()))
            for val, j in zip(vals.tolist(), idx.tolist()):
                if val <= 0 or j in visited:
                    continue
                visited.add(j)
                path.append(j)
                stack.append((j, dep + 1))
        paths.append(path)
    return paths


def rpr_f1(pred_paths, true_paths):
    """Edge-set F1 between predicted and ground-truth propagation paths (Sec. 4.5).
    预测与真实传播路径的边集合F1（4.5节）。"""
    def edge_set(paths):
        es = set()
        for p in paths:
            es.update((p[i], p[i + 1]) for i in range(len(p) - 1))
        return es
    ep, et = edge_set(pred_paths), edge_set(true_paths)
    if not ep or not et:
        return 0.0
    inter = len(ep & et)
    return 2 * inter / (len(ep) + len(et))
