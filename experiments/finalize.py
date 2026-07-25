"""Final pipeline: main tables + ablations (all seeds) + Z-driven RPR-F1 + ERRA + paper assets.
最终流水线：主表+消融（全种子）+Z驱动RPR-F1+ERRA+论文图表产出。"""
import os, sys, json, time
import numpy as np, pandas as pd, torch
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); sys.path.insert(0, "/tmp/pylibs")
from utils.common import load_config, save_json, paired_ttest, classification_metrics
from datasets.graph_dataset import build_window, build_propagation_matrix, temporal_splits
from train.trainer import train_one_model, evaluate_model
from models.rapt_gnn import extract_risk_paths, extract_risk_paths_z, rpr_f1
from experiments.run_experiments import run_sklearn_baselines

cfg = load_config(os.path.join(ROOT, "configs/config.yaml"))
nodes = pd.read_csv(os.path.join(ROOT, "data/nodes.csv")); events = pd.read_csv(os.path.join(ROOT, "data/events.csv"))
days = int(events.timestamp.max()); splits = temporal_splits(days)
A_r = build_propagation_matrix(nodes, events, *splits["train"], eta=cfg["dataset"]["eta"])
w = {s: build_window(nodes, events, *splits[s], ref_time=splits[s][1], tau=cfg["dataset"]["tau"], with_labels=True)
     for s in ("train", "val", "test")}
seeds = cfg["evaluation"]["seeds"]
print("splits:", splits, "| seeds:", seeds, flush=True)

NEURAL = ["GCN", "GAT", "TGAT", "TGN", "DySAT", "GraphMixer", "DyGFormer", "RAPT-GNN"]
ABL = ["RAPT-GNN", "w/o RPEM", "w/o time decay", "w/o risk weight"]

results, ablation = {}, {}

def run_group(names, store, tag):
    for name in names:
        per_seed, t0 = [], time.time()
        for seed in seeds:
            model = train_one_model(name, cfg, w["train"], w["val"], A_r, seed, device="cpu")
            met, _, _ = evaluate_model(model, w["test"], A_r, device="cpu")
            per_seed.append(met)
        store[name] = {k: {"mean": float(np.nanmean([m[k] for m in per_seed])),
                           "std": float(np.nanstd([m[k] for m in per_seed])),
                           "per_seed": [m[k] for m in per_seed]} for k in per_seed[0]}
        store[name]["train_time_s"] = time.time() - t0
        print(f"[{tag}] {name}: F1={store[name]['F1']['mean']:.4f}±{store[name]['F1']['std']:.4f} "
              f"AUC={store[name]['AUC']['mean']:.4f} ({store[name]['train_time_s']:.0f}s)", flush=True)
        save_json(store, os.path.join(ROOT, f"results/results_{tag}.json"))

run_group(NEURAL, results, "main")
sk_res, _ = run_sklearn_baselines(nodes, events, splits, seeds)
for k, v in sk_res.items():
    results[k] = {m: {"mean": v[m], "std": 0.0, "per_seed": [v[m]]} for m in
                  ("Accuracy", "Precision", "Recall", "F1", "AUC")}
    print(f"[main] {k}: F1={v['F1']:.4f}", flush=True)
others = {k: v for k, v in results.items() if k != "RAPT-GNN"}
strongest = max(others, key=lambda k: others[k]["F1"]["mean"])
t_stat, p_val = paired_ttest(results["RAPT-GNN"]["F1"]["per_seed"], others[strongest]["F1"]["per_seed"])
results["_significance"] = {"baseline": strongest, "t": t_stat, "p": p_val}
print(f"significance: RAPT-GNN vs {strongest}: t={t_stat:.2f}, p={p_val:.4f}", flush=True)

run_group(ABL, ablation, "ablation")

# ---- Z-driven RPR-F1 (node-anchored matching, Sec. 4.5) ----
vals = A_r[A_r > 0]
thr_e = torch.quantile(vals, 0.90)
true_edges = set(map(tuple, (A_r >= thr_e).nonzero().tolist()))
te_tr = events[(events.timestamp >= splits["train"][0]) & (events.timestamp <= splits["train"][1])]
topo = torch.zeros_like(A_r)
topo[torch.tensor(te_tr.source.values), torch.tensor(te_tr.target.values)] = 1.0

def edge_set(paths):
    es = set()
    for p in paths:
        es.update((p[i], p[i+1]) for i in range(len(p)-1))
    return es

def walk_scores(scores, seeds_idx, topo, top_w=3, depth=3):
    paths = []
    for v in seeds_idx:
        stack, path, seen = [(int(v), 0)], [int(v)], {int(v)}
        while stack:
            cur, dep = stack.pop()
            if dep >= depth: continue
            row = topo[cur] * scores
            vv, ii = torch.topk(row, min(top_w, row.numel()))
            for val, j in zip(vv.tolist(), ii.tolist()):
                if val <= 0 or j in seen: continue
                seen.add(j); path.append(j); stack.append((j, dep+1))
        paths.append(path)
    return paths

te_lo = splits["test"][0]
ev_te = events[(events.timestamp >= te_lo) & (events.event_type != "normal")]
first_anom = {}
for r in ev_te.itertuples():
    for v in (r.source, r.target):
        first_anom[v] = min(first_anom.get(v, 1e9), r.timestamp)

for name in ["GCN", "TGAT", "DyGFormer", "RAPT-GNN"]:
    model = train_one_model(name, cfg, w["train"], w["val"], A_r, seeds[0], device="cpu")
    model.eval()
    with torch.no_grad():
        out = model(w["test"].to("cpu"), A_r)
        prob = torch.softmax(out["logits"], -1)[:, 1]
        thr = np.quantile(prob.numpy(), 0.85)
        anomalous = np.where(prob.numpy() >= thr)[0]
        if name == "RAPT-GNN":
            pred_paths = extract_risk_paths_z(A_r, out["Z"], anomalous, 3, 3)
        else:
            pred_paths = walk_scores(prob, anomalous, topo)
        pe = edge_set(pred_paths)
        inter = len(pe & true_edges)
        rpr = 2*inter/(len(pe)+len(true_edges)) if pe and true_edges else 0.0
        leads = [first_anom[int(v)] - te_lo for v in anomalous if int(v) in first_anom]
        lead_h = float(np.mean(leads))*24 if leads else 0.0
    results[name]["RPR_F1"] = {"mean": rpr, "std": 0.0}
    results[name]["lead_h"] = {"mean": lead_h, "std": 0.0}
    print(f"[paths] {name}: RPR-F1={rpr:.4f} (predE={len(pe)} inter={inter}) lead={lead_h:.1f}h", flush=True)

# ---- Figure 4: propagation-path visualization on a top-risk subgraph (paper Fig. 4) ----
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx

top_edges = (A_r >= thr_e).nonzero().tolist()
G = nx.DiGraph()
G.add_edges_from(top_edges)
# keep the largest weakly connected component around highest-score anomalous nodes
seed_nodes = [int(v) for v in anomalous[:8]]
sub_nodes = set()
for sn in seed_nodes:
    if sn in G:
        sub_nodes |= nx.descendants(G, sn) | nx.ancestors(G, sn) | {sn}
sub_nodes = list(sub_nodes)[:60]
H = G.subgraph(sub_nodes)
pos = nx.spring_layout(H, seed=42, k=0.6)
plt.figure(figsize=(8, 6))
node_colors = ["#b3543f" if n in seed_nodes else "#8da0cb" for n in H.nodes()]
nx.draw_networkx_nodes(H, pos, node_color=node_colors, node_size=180, alpha=0.9)
nx.draw_networkx_edges(H, pos, arrows=True, arrowsize=8, edge_color="#666666", alpha=0.5, width=0.8)
nx.draw_networkx_labels(H, pos, font_size=6)
plt.title("Risk propagation subgraph (red = flagged anomalous nodes) — demo scale")
plt.axis("off")
plt.tight_layout()
os.makedirs(os.path.join(ROOT, "results/paper_assets"), exist_ok=True)
plt.savefig(os.path.join(ROOT, "results/paper_assets/fig4_propagation.pdf"))
plt.savefig(os.path.join(ROOT, "results/paper_assets/fig4_propagation.png"), dpi=200)
plt.close()
print("fig4 saved.", flush=True)

save_json(results, os.path.join(ROOT, "results/results.json"))
save_json(ablation, os.path.join(ROOT, "results/results_ablation.json"))

# ---- ERRA report from RAPT-GNN propagated states ----
from agents.erra import ERRA
erra = ERRA(backend="template")
feats = {}
for v in anomalous[:5]:
    sub = ev_te[(ev_te.source == v) | (ev_te.target == v)]
    dom = sub.loc[sub.event_type != "normal", "event_type"].mode()
    feats[int(v)] = {"type": nodes.loc[nodes.node_id == v, "type_name"].iloc[0],
                     "dominant_anomaly": dom.iloc[0] if len(dom) else "normal"}
report = erra.explain([int(v) for v in anomalous[:5]], pred_paths[:5],
                      {int(v): float(prob[v]) for v in anomalous[:5]}, feats)
open(os.path.join(ROOT, "results/erra_report.txt"), "w", encoding="utf-8").write(report)
print("ERRA saved.", flush=True)
print("ALL DONE", flush=True)
