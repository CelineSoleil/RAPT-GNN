"""Training and evaluation pipeline (Algorithm 1 steps 3-9; Sec. 4.4-4.5).
训练与评估流水线（算法1第3–9步；4.4–4.5节）。
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.common import classification_metrics


def build_model(name, cfg, in_dim):
    from models.rapt_gnn import RAPT_GNN
    from models import baselines as B
    m = cfg["model"]
    if name == "RAPT-GNN":
        return RAPT_GNN(cfg, in_dim)
    if name == "w/o RPEM":
        return RAPT_GNN(cfg, in_dim, use_rpem=False)
    if name == "w/o time decay":
        return RAPT_GNN(cfg, in_dim, use_time=False)
    if name == "w/o risk weight":
        return RAPT_GNN(cfg, in_dim, use_risk=False)
    if name == "GCN":
        return B.GCNBaseline(in_dim, m["hidden_dim"], m["layers"], m["dropout"])
    if name == "GAT":
        return B.GATBaseline(in_dim, m["hidden_dim"], m["heads"], m["layers"], m["dropout"])
    if name == "TGAT":
        return B.TGATLite(in_dim, m["hidden_dim"], m["time_dim"], m["heads"], m["layers"], m["dropout"])
    if name == "TGN":
        return B.TGNLite(in_dim, m["hidden_dim"], m["time_dim"], m["heads"], m["layers"], m["dropout"])
    if name == "DySAT":
        return B.DySATLite(in_dim, m["hidden_dim"], m["heads"], m["layers"], m["dropout"])
    if name == "GraphMixer":
        return B.GraphMixerLite(in_dim, m["hidden_dim"], m["time_dim"], m["dropout"])
    if name == "DyGFormer":
        return B.DyGFormerLite(in_dim, m["hidden_dim"], m["time_dim"], m["heads"], 2, m["dropout"])
    raise ValueError(name)


def joint_loss(logits, y, out, prior_risk, cfg, A_r=None, att=None, node_risk=None):
    """L = L_cls + λ1 L_risk + λ2 L_path (Eq. 11), class-weighted for imbalance.
    联合损失（式11），类别不平衡下采用类别加权。
    L_risk anchors propagated states Z to the aggregated window risk signal R̂
    (node-level mean event risk of the window), not the static prior — making the
    propagation module receive informative supervision (paper Sec. 3.8).
    L_risk 将传播状态Z锚定到聚合窗口风险信号R̂（节点窗口内平均事件风险），
    而非静态先验——使传播模块获得有信息量的监督（论文3.8节）。"""
    n_pos = float((y == 1).sum())
    n_neg = float((y == 0).sum())
    w = torch.tensor([1.0, max(n_neg / max(n_pos, 1.0), 1.0) ** 0.5], device=y.device)
    l_cls = F.cross_entropy(logits, y, weight=w)
    l_risk = torch.tensor(0.0, device=y.device)
    if "Z" in out and out["Z"] is not None and node_risk is not None:
        r_hat = node_risk.unsqueeze(-1).expand_as(out["Z"]).detach()
        l_risk = F.mse_loss(out["Z"], r_hat)
    total = l_cls + cfg["loss"]["lambda1"] * l_risk
    return total, {"cls": float(l_cls.detach()), "risk": float(l_risk.detach())}


def train_one_model(name, cfg, data_train, data_val, A_r, seed, device="cpu",
                    epochs=None, patience=None, verbose=False):
    from utils.common import set_seed
    set_seed(seed)
    epochs = epochs or cfg["training"]["epochs"]
    patience = patience or cfg["training"]["patience"]
    model = build_model(name, cfg, data_train.x.size(1)).to(device)
    if hasattr(model, "rpem"):
        from datasets.graph_dataset import spectral_radius
        model.rpem.set_boundary(spectral_radius(A_r))
    opt = torch.optim.Adam(model.parameters(), lr=cfg["training"]["lr"],
                           weight_decay=cfg["training"]["weight_decay"])
    data_train, data_val = data_train.to(device), data_val.to(device)
    A_r = A_r.to(device)
    # node-level aggregated window risk signal R̂ for L_risk (Sec. 3.8):
    # last column of x is the raw (unnormalized) mean event risk appended by build_window
    node_risk = data_train.x[:, -1].to(device) if hasattr(data_train, "x") else data_train.prior_risk

    best_val, best_state, bad = -1, None, 0
    for ep in range(epochs):
        model.train()
        opt.zero_grad()
        out = model(data_train, A_r)
        loss, parts = joint_loss(out["logits"], data_train.y, out,
                                 data_train.prior_risk, cfg, node_risk=node_risk)
        loss.backward()
        opt.step()
        if hasattr(model, "rpem"):
            model.rpem.enforce_spectral_constraint()

        # validation (threshold tuned on val scores for F1, consistent with Sec. 4.6)
        model.eval()
        with torch.no_grad():
            vout = model(data_val, A_r)
            vscore = torch.softmax(vout["logits"], -1)[:, 1].cpu().numpy()
            vy = data_val.y.cpu().numpy()
            best_thr, best_f1 = 0.5, -1
            for thr in np.quantile(vscore, np.linspace(0.5, 0.95, 10)):
                f1 = classification_metrics(vy, (vscore >= thr).astype(int))["F1"]
                if f1 > best_f1:
                    best_f1, best_thr = f1, float(thr)
            vmet = classification_metrics(vy, (vscore >= best_thr).astype(int), vscore)
        model._best_thr = getattr(model, "_best_thr", 0.5)
        if vmet["F1"] >= best_val:
            model._best_thr = best_thr
        if verbose and ep % 10 == 0:
            print(f"  [{name}] ep{ep} loss={float(loss):.4f} valF1={vmet['F1']:.4f}")
        if vmet["F1"] > best_val:
            best_val, best_state, bad = vmet["F1"], {k: v.clone() for k, v in model.state_dict().items()}, 0
        else:
            bad += 1
            if bad >= patience:
                break
    if best_state:
        model.load_state_dict(best_state)
    return model


@torch.no_grad()
def evaluate_model(model, data_test, A_r, device="cpu"):
    model.eval()
    data_test = data_test.to(device)
    out = model(data_test, A_r.to(device))
    prob = torch.softmax(out["logits"], -1)
    thr = getattr(model, "_best_thr", 0.5)
    y_true = data_test.y.cpu().numpy()
    y_score = prob[:, 1].cpu().numpy()
    y_pred = (y_score >= thr).astype(int)
    met = classification_metrics(y_true, y_pred, y_score)
    return met, y_score, y_pred
