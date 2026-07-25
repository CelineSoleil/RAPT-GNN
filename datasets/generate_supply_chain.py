"""ASC-Sim simulator: agricultural supply chain dynamic graph generator.
ASC-Sim 模拟器：农产品供应链动态图生成器。

Scale is controlled by config (demo / full). Node types: Farm, Processing,
Warehouse, Logistics, Retail. Events carry distance/duration/temperature/risk;
four anomaly types are injected under domain rules (overall ratio 12%).
规模由配置控制（demo/full）。节点五类；事件携带距离/时长/温度/风险；
按领域规则注入四类异常（总比例12%）。
"""
import os, argparse, random
import numpy as np
import pandas as pd

NODE_TYPES = {0: "Farm", 1: "Processing", 2: "Warehouse", 3: "Logistics", 4: "Retail"}
TYPE_RATIO = {0: 0.30, 1: 0.15, 2: 0.20, 3: 0.25, 4: 0.10}
# downstream topology: farm->processing->warehouse->logistics->retail
NEXT = {0: (1, 3), 1: (2, 3), 2: (3, 3), 3: (4, 2)}  # type -> (next type, #targets)


def generate_nodes(node_num, rng):
    rows = []
    types = list(TYPE_RATIO.keys())
    weights = list(TYPE_RATIO.values())
    for i in range(node_num):
        t = rng.choices(types, weights=weights)[0]
        rows.append([
            i, t, NODE_TYPES[t],
            float(np.random.normal(500, 100)),   # production
            float(np.random.normal(4, 2)),       # temperature
            float(np.random.normal(60, 10)),     # humidity
            float(np.random.uniform(0.5, 1.0)),  # trust
            float(np.random.beta(2, 8)),         # historical risk
        ])
    return pd.DataFrame(rows, columns=["node_id", "node_type", "type_name",
                                       "production", "temperature", "humidity",
                                       "trust", "risk"])


def generate_edges(nodes, rng):
    by_type = {t: nodes.loc[nodes.node_type == t, "node_id"].values for t in NODE_TYPES}
    edges = []
    for row in nodes.itertuples():
        if row.node_type not in NEXT:
            continue
        nxt, k = NEXT[row.node_type]
        pool = list(by_type[nxt])
        if len(pool) == 0:
            continue
        for dst in rng.sample(pool, min(k, len(pool))):
            edges.append([row.node_id, int(dst)])
    return edges


def generate_events(edges, event_num, days, rng):
    edge_arr = np.asarray(edges)
    rows = []
    for i in range(event_num):
        src, dst = edge_arr[rng.randrange(len(edge_arr))]
        ts = int(rng.randrange(1, days + 1))
        distance = float(np.random.gamma(3, 30))
        duration = float(np.random.normal(12, 4))
        temp = float(np.random.normal(4, 3))
        u = rng.random()
        if u < 0.05:        # cold-chain violation
            temp, risk, atype = float(np.random.uniform(10, 20)), 0.9, "temperature"
        elif u < 0.08:      # delay
            duration, risk, atype = duration * 3, 0.8, "delay"
        elif u < 0.10:      # route deviation
            distance, risk, atype = distance * 5, 0.85, "path"
        elif u < 0.12:      # data tampering
            risk, atype = 0.95, "tampering"
        else:
            risk, atype = float(np.random.uniform(0, 0.3)), "normal"
        rows.append([i, int(src), int(dst), ts, distance, duration, temp, risk, atype])
    return pd.DataFrame(rows, columns=["event_id", "source", "target", "timestamp",
                                       "distance", "transport_time", "temperature",
                                       "risk_score", "event_type"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nodes", type=int, default=2000)
    ap.add_argument("--events", type=int, default=60000)
    ap.add_argument("--days", type=int, default=365)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--out", type=str, default="data")
    args = ap.parse_args()

    rng = random.Random(args.seed)
    np.random.seed(args.seed)
    os.makedirs(args.out, exist_ok=True)

    nodes = generate_nodes(args.nodes, rng)
    edges = generate_edges(nodes, rng)
    events = generate_events(edges, args.events, args.days, rng)

    nodes.to_csv(os.path.join(args.out, "nodes.csv"), index=False)
    events.to_csv(os.path.join(args.out, "events.csv"), index=False)
    pd.DataFrame(edges, columns=["source", "target"]).to_csv(
        os.path.join(args.out, "edges.csv"), index=False)
    print(f"nodes={len(nodes)} edges={len(edges)} events={len(events)} "
          f"anomaly_ratio={(events.event_type != 'normal').mean():.4f}")


if __name__ == "__main__":
    main()
