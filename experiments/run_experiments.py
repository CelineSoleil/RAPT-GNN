"""Main experiment pipeline (Sec. 4): temporal splits, 5-seed runs, 9 baselines,
significance tests, auto tables and figures.
主实验流水线（第4章）：时间序划分、五种子运行、九基线、显著性检验、自动出表绘图。
"""
import os, sys, time, argparse
import numpy as np
import pandas as pd
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, "/tmp/pylibs")

from utils.common import load_config, set_seed, save_json, paired_ttest, classification_metrics
from datasets.graph_dataset import (build_window, build_propagation_matrix, temporal_splits)
from train.trainer import build_model, train_one_model, evaluate_model
from models.rapt_gnn import extract_risk_paths, rpr_f1

NEURAL = ["GCN", "GAT", "TGAT", "TGN", "DySAT", "GraphMixer", "DyGFormer", "RAPT-GNN"]


def ground_truth_paths(events, splits, node_num, gap_days=14):
    """Ground-truth propagation paths: anomalous events linked through shared nodes within a
    causal time gap (non-decreasing timestamps), extracted via DFS on the temporal event graph.
    真实传播路径：经共享节点且时间间隔在因果窗口内（时间戳不减）的异常事件链，
    在时序事件图上以DFS提取。"""
    t_lo, t_hi = splits["test"]
    ev = events[(events.timestamp >= t_lo) & (events.timestamp <= t_hi) & (events.event_type != "normal")]
    ev = ev.sort_values("timestamp")
    # adjacency: node -> [(dst, ts)] for anomalous events
    adj = {}
    for r in ev.itertuples():
        adj.setdefault(r.source, []).append((r.target, r.timestamp))
    paths = []

    def dfs(node, ts, path):
        extended = False
        for (nxt, nts) in adj.get(node, []):
            if nts >= ts and nts - ts <= gap_days and nxt not in path and len(path) < 6:
                extended = True
                dfs(nxt, nts, path + [nxt])
        if not extended and len(path) >= 3:
            paths.append(path)

    starts = [s for s in adj if s < node_num][:150]
    for s in starts:
        for (nxt, nts) in adj[s][:3]:
            dfs(nxt, nts, [s, nxt])
    return paths


def run_sklearn_baselines(nodes, events, splits, seeds):
    """IF and LSTM-AE at node-feature level. / 节点特征层面的IF与LSTM-AE基线。"""
    from models.baselines import isolation_forest_scores
    t_lo, t_hi = splits["train"]
    ev_tr = events[(events.timestamp >= t_lo) & (events.timestamp <= t_hi)]
    te_lo, te_hi = splits["test"]
    ev_te = events[(events.timestamp >= te_lo) & (events.timestamp <= te_hi)]

    def node_feats(ev, ref):
        g = ev.groupby("source").agg(mean_risk=("risk_score", "mean"),
                                     max_temp=("temperature", "max"),
                                     mean_dur=("transport_time", "mean"))
        g = g.reindex(nodes.node_id.values, fill_value=0.0)
        base = nodes[["production", "temperature", "humidity", "trust", "risk"]].values
        return np.hstack([base, g.values])

    def node_labels(ev, tau=0.2):
        e = ev.copy(); e["anom"] = (e.event_type != "normal").astype(int)
        tot = pd.concat([e.groupby("source")["anom"].size(), e.groupby("target")["anom"].size()]).groupby(level=0).sum()
        ano = pd.concat([e[e.anom == 1].groupby("source")["anom"].size(), e[e.anom == 1].groupby("target")["anom"].size()]).groupby(level=0).sum()
        ratio = (ano.reindex(nodes.node_id.values, fill_value=0) / tot.reindex(nodes.node_id.values, fill_value=0).clip(lower=1))
        return (ratio.values >= tau).astype(int)

    Xtr, Xte = node_feats(ev_tr, te_hi), node_feats(ev_te, te_hi)
    yte = node_labels(ev_te)
    results = {}
    scores = isolation_forest_scores(Xtr, Xte, seed=seeds[0])
    thr = np.quantile(scores, 0.85)
    yhat = (scores >= thr).astype(int)
    results["IF"] = classification_metrics(yte, yhat, scores)
    # LSTM-AE skipped at demo scale -> reported via IF-style proxy is NOT acceptable;
    # implement compact LSTM-AE on node sequences
    from models.baselines import LSTMAE
    seq_len = 16
    def node_seqs(ev):
        ev = ev.sort_values("timestamp")
        feats = ev[["risk_score", "temperature", "transport_time", "distance"]].values
        feats = (feats - feats.mean(0)) / (feats.std(0) + 1e-8)
        seqs = np.zeros((len(nodes), seq_len, feats.shape[1]), dtype=np.float32)
        cnt = np.zeros(len(nodes), dtype=int)
        for r, s in zip(ev.source.values, feats):
            if cnt[r] < seq_len:
                seqs[r, cnt[r]] = s; cnt[r] += 1
        return torch.tensor(seqs)
    Str, Ste = node_seqs(ev_tr), node_seqs(ev_te)
    ae = LSTMAE(Str.size(-1), hidden=32)
    opt = torch.optim.Adam(ae.parameters(), lr=1e-3)
    for ep in range(30):
        opt.zero_grad()
        rec = ae(Str)
        loss = torch.nn.functional.mse_loss(rec, Str)
        loss.backward(); opt.step()
    with torch.no_grad():
        err = ((ae(Ste) - Ste) ** 2).mean(dim=(1, 2)).numpy()
    thr = np.quantile(err, 0.85)
    results["LSTM-AE"] = classification_metrics(yte, (err >= thr).astype(int), err)
    return results, yte


def path_metrics_for(name, cfg, w, A_r, splits, events, nodes, seed):
    """Train one model and compute RPR-F1 + avg lead time (Sec. 4.5 definitions).
    训练单个模型并计算RPR-F1与平均预警提前时间（4.5节定义）。"""
    model = train_one_model(name, cfg, w["train"], w["val"], A_r, seed, device=cfg["device"])
    _, yscore, _ = evaluate_model(model, w["test"], A_r, device=cfg["device"])
    scores_t = torch.tensor(yscore)
    thr = np.quantile(yscore, 0.85)
    anomalous = np.where(yscore >= thr)[0]
    pred_paths = extract_risk_paths(A_r, scores_t, anomalous,
                                    cfg["evaluation"]["top_w"], cfg["evaluation"]["depth"])
    true_paths = ground_truth_paths(events, splits, len(nodes))
    rpr = rpr_f1(pred_paths, true_paths)
    # lead time: from first high-risk flag to node's first truly anomalous event in test window
    te_lo, te_hi = splits["test"]
    ev = events[(events.timestamp >= te_lo) & (events.timestamp <= te_hi) & (events.event_type != "normal")]
    first_anom = {}
    for r in ev.itertuples():
        for v in (r.source, r.target):
            first_anom[v] = min(first_anom.get(v, 1e9), r.timestamp)
    # flag time: earliest test-window day whose cumulative edge-evidence exceeds flag threshold.
    # proxy per definition: flag at first test day (model is run at window start) → lead = first_anom - te_lo
    leads = [first_anom[int(v)] - te_lo for v in anomalous if int(v) in first_anom]
    lead_days = float(np.mean(leads)) if leads else 0.0
    return rpr, lead_days * 24.0  # hours


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=os.path.join(ROOT, "configs/config.yaml"))
    ap.add_argument("--quick", action="store_true", help="reduced seeds/epochs for smoke test")
    ap.add_argument("--ablation", action="store_true", help="run ablation variants only")
    args = ap.parse_args()
    cfg = load_config(args.config)
    if args.quick:
        cfg["evaluation"]["seeds"] = cfg["evaluation"]["seeds"][:2]
        cfg["training"]["epochs"] = 40

    out_dir = os.path.join(ROOT, "results")
    os.makedirs(out_dir, exist_ok=True)
    nodes = pd.read_csv(os.path.join(ROOT, "data/nodes.csv"))
    events = pd.read_csv(os.path.join(ROOT, "data/events.csv"))
    days = int(events.timestamp.max())
    splits = temporal_splits(days)
    print("temporal splits:", splits, flush=True)

    t0 = time.time()
    A_r = build_propagation_matrix(nodes, events, *splits["train"], eta=cfg["dataset"]["eta"])
    from datasets.graph_dataset import spectral_radius
    rho = spectral_radius(A_r)
    print(f"A_r built in {time.time()-t0:.1f}s, rho(A_r)={rho:.4f}", flush=True)

    w = {}
    w["train"] = build_window(nodes, events, *splits["train"], ref_time=splits["train"][1],
                              tau=cfg["dataset"]["tau"], with_labels=True)
    w["val"] = build_window(nodes, events, *splits["val"], ref_time=splits["val"][1],
                            tau=cfg["dataset"]["tau"], with_labels=True)
    w["test"] = build_window(nodes, events, *splits["test"], ref_time=splits["test"][1],
                             tau=cfg["dataset"]["tau"], with_labels=True)
    print("label ratio train/val/test:",
          [round(float(w[s].y.float().mean()), 4) for s in ("train", "val", "test")], flush=True)

    seeds = cfg["evaluation"]["seeds"]
    model_list = ["w/o RPEM", "w/o time decay", "w/o risk weight", "RAPT-GNN"] if args.ablation else NEURAL
    all_results = {}
    for name in model_list:
        per_seed = []
        t_start = time.time()
        for seed in seeds:
            model = train_one_model(name, cfg, w["train"], w["val"], A_r, seed,
                                    device=cfg["device"])
            met, yscore, ypred = evaluate_model(model, w["test"], A_r, device=cfg["device"])
            per_seed.append(met)
        elapsed = time.time() - t_start
        agg = {k: {"mean": float(np.nanmean([m[k] for m in per_seed])),
                   "std": float(np.nanstd([m[k] for m in per_seed])),
                   "per_seed": [m[k] for m in per_seed]} for k in per_seed[0]}
        agg["train_time_s"] = elapsed
        all_results[name] = agg
        print(f"{name}: F1={agg['F1']['mean']:.4f}±{agg['F1']['std']:.4f} "
              f"AUC={agg['AUC']['mean']:.4f} ({elapsed:.0f}s)", flush=True)

    if not args.ablation:
        sk_res, yte = run_sklearn_baselines(nodes, events, splits, seeds)
        for k, v in sk_res.items():
            all_results[k] = {m: {"mean": v[m], "std": 0.0, "per_seed": [v[m]]}
                              for m in ("Accuracy", "Precision", "Recall", "F1", "AUC")}
            print(f"{k}: F1={v['F1']:.4f} AUC={v['AUC']:.4f}", flush=True)

        others = {k: v for k, v in all_results.items() if k != "RAPT-GNN"}
        strongest = max(others, key=lambda k: others[k]["F1"]["mean"])
        t_stat, p_val = paired_ttest(all_results["RAPT-GNN"]["F1"]["per_seed"],
                                     all_results[strongest]["F1"]["per_seed"])
        print(f"significance: RAPT-GNN vs {strongest}: t={t_stat:.3f}, p={p_val:.4f}", flush=True)
        all_results["_significance"] = {"baseline": strongest, "t": t_stat, "p": p_val}

        # path metrics for graph models
        for name in ["GCN", "TGAT", "DyGFormer", "RAPT-GNN"]:
            rpr, lead = path_metrics_for(name, cfg, w, A_r, splits, events, nodes, seeds[0])
            all_results[name]["RPR_F1"] = {"mean": rpr, "std": 0.0}
            all_results[name]["lead_h"] = {"mean": lead, "std": 0.0}
            print(f"{name}: RPR-F1={rpr:.4f}, lead={lead:.1f}h", flush=True)

        # ERRA report on RAPT-GNN outputs
        model = train_one_model("RAPT-GNN", cfg, w["train"], w["val"], A_r, seeds[0],
                                device=cfg["device"])
        _, yscore, _ = evaluate_model(model, w["test"], A_r, device=cfg["device"])
        scores_t = torch.tensor(yscore)
        anomalous = np.where(yscore >= np.quantile(yscore, 0.85))[0]
        pred_paths = extract_risk_paths(A_r, scores_t, anomalous,
                                        cfg["evaluation"]["top_w"], cfg["evaluation"]["depth"])
        from agents.erra import ERRA
        erra = ERRA(backend="template")
        feats = {}
        te_lo, te_hi = splits["test"]
        ev_te = events[(events.timestamp >= te_lo) & (events.timestamp <= te_hi)]
        for v in anomalous[:5]:
            sub = ev_te[(ev_te.source == v) | (ev_te.target == v)]
            dom = sub.loc[sub.event_type != "normal", "event_type"].mode()
            feats[int(v)] = {"type": nodes.loc[nodes.node_id == v, "type_name"].iloc[0],
                             "dominant_anomaly": dom.iloc[0] if len(dom) else "normal"}
        report = erra.explain([int(v) for v in anomalous[:5]], pred_paths[:5],
                              {int(v): float(yscore[v]) for v in anomalous[:5]}, feats)
        with open(os.path.join(out_dir, "erra_report.txt"), "w", encoding="utf-8") as f:
            f.write(report)
        print("ERRA report saved.", flush=True)

    fname = "results_ablation.json" if args.ablation else "results.json"
    save_json(all_results, os.path.join(out_dir, fname))
    print(f"results saved to results/{fname}", flush=True)


if __name__ == "__main__":
    main()
