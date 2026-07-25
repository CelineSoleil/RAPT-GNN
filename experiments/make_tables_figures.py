"""Auto-generate paper tables (markdown + LaTeX) and figures from results.json.
从 results.json 自动生成论文表格（markdown + LaTeX）与图件。
Outputs fill Tables 5-9 and Figs 3-4 placeholders of the manuscript.
产出用于回填论文表5–9与图3–4占位。
"""
import os, sys, json
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")
OUT = os.path.join(ROOT, "results", "paper_assets")
os.makedirs(OUT, exist_ok=True)

DET_ORDER = ["IF", "LSTM-AE", "GCN", "GAT", "TGAT", "TGN", "DySAT", "DyGFormer", "GraphMixer", "RAPT-GNN"]
ABL_ORDER = ["RAPT-GNN", "w/o RPEM", "w/o time decay", "w/o risk weight", "post-hoc weighting"]
PATH_ORDER = ["GCN", "TGAT", "DyGFormer", "RAPT-GNN"]


def fmt(m, k, bold=False):
    if k not in m:
        return "—"
    v, s = m[k]["mean"], m[k]["std"]
    txt = f"{v:.3f} ± {s:.3f}" if s > 0 else f"{v:.3f}"
    return f"**{txt}**" if bold else txt


def load():
    with open(os.path.join(RES, "results.json")) as f:
        main = json.load(f)
    abl = {}
    p = os.path.join(RES, "results_ablation.json")
    if os.path.exists(p):
        with open(p) as f:
            abl = json.load(f)
    return main, abl


def table_detection(res):
    rows = ["| Method | Accuracy | Precision | Recall | F1 | AUC |",
            "| --- | --- | --- | --- | --- | --- |"]
    for name in DET_ORDER:
        if name not in res:
            continue
        m = res[name]
        bold = name == "RAPT-GNN"
        rows.append(f"| {name} | {fmt(m,'Accuracy',bold)} | {fmt(m,'Precision',bold)} | "
                    f"{fmt(m,'Recall',bold)} | {fmt(m,'F1',bold)} | {fmt(m,'AUC',bold)} |")
    if "_significance" in res:
        sg = res["_significance"]
        rows.append(f"\nSignificance: RAPT-GNN vs {sg['baseline']} (strongest baseline): "
                    f"paired t-test t={sg['t']:.2f}, p={sg['p']:.4f}")
    return "\n".join(rows)


def table_paths(res):
    rows = ["| Method | RPR-F1 | Avg. lead time (h) |", "| --- | --- | --- |"]
    for name in PATH_ORDER:
        if name not in res or "RPR_F1" not in res[name]:
            continue
        m = res[name]
        bold = name == "RAPT-GNN"
        rows.append(f"| {name} | {fmt(m,'RPR_F1',bold)} | {fmt(m,'lead_h',bold)} |")
    return "\n".join(rows)


def table_ablation(abl):
    rows = ["| Variant | Accuracy | F1 | AUC |", "| --- | --- | --- | --- |"]
    for name in ABL_ORDER:
        if name not in abl:
            continue
        m = abl[name]
        bold = name == "RAPT-GNN"
        rows.append(f"| {name} | {fmt(m,'Accuracy',bold)} | {fmt(m,'F1',bold)} | {fmt(m,'AUC',bold)} |")
    return "\n".join(rows)


def table_efficiency(res):
    rows = ["| Method | Train time (s, 3 seeds) |", "| --- | --- |"]
    for name in DET_ORDER:
        if name in res and "train_time_s" in res[name]:
            rows.append(f"| {name} | {res[name]['train_time_s']:.0f} |")
    return "\n".join(rows)


def to_latex(md_table, caption, label):
    lines = [l for l in md_table.splitlines() if l.startswith("|")]
    head = [c.strip().strip("*") for c in lines[0].strip("|").split("|")]
    body = []
    for l in lines[2:]:
        cells = [c.strip().replace("**", "\\textbf{", 1) for c in l.strip("|").split("|")]
        cells = [c + "}" if c.startswith("\\textbf{") else c for c in cells]
        cells = [c.replace(" ± ", " $\\pm$ ") for c in cells]
        body.append(" & ".join(cells) + " \\\\")
    ncol = len(head)
    tex = ["\\begin{table}[htbp]", "\\centering", f"\\caption{{{caption}}}", f"\\label{{{label}}}",
           "\\begin{tabular}{l" + "c" * (ncol - 1) + "}", "\\hline",
           " & ".join(head) + " \\\\", "\\hline"]
    tex += body
    tex += ["\\hline", "\\end{tabular}", "\\end{table}"]
    return "\n".join(tex)


def make_figures(res, abl):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # Fig 2: F1 comparison bar chart
    names = [n for n in DET_ORDER if n in res]
    f1 = [res[n]["F1"]["mean"] for n in names]
    err = [res[n]["F1"]["std"] for n in names]
    colors = ["#8da0cb"] * (len(names) - 1) + ["#b3543f"]
    plt.figure(figsize=(8, 4))
    plt.bar(names, f1, yerr=err, color=colors, capsize=3)
    plt.ylabel("F1-score")
    plt.xticks(rotation=30, ha="right")
    plt.title("Anomaly detection F1 on ASC-Sim (demo scale, mean ± std over seeds)")
    plt.tight_layout()
    plt.savefig(os.path.join(OUT, "fig2_f1_comparison.pdf"))
    plt.savefig(os.path.join(OUT, "fig2_f1_comparison.png"), dpi=200)
    plt.close()

    # Fig 3: ablation bar chart
    if abl:
        names = [n for n in ABL_ORDER if n in abl]
        f1 = [abl[n]["F1"]["mean"] for n in names]
        err = [abl[n]["F1"]["std"] for n in names]
        plt.figure(figsize=(6.5, 4))
        plt.bar(names, f1, yerr=err, color=["#b3543f"] + ["#8da0cb"] * (len(names) - 1), capsize=3)
        plt.ylabel("F1-score")
        plt.xticks(rotation=15, ha="right")
        plt.title("Ablation study (demo scale)")
        plt.tight_layout()
        plt.savefig(os.path.join(OUT, "fig3_ablation.pdf"))
        plt.savefig(os.path.join(OUT, "fig3_ablation.png"), dpi=200)
        plt.close()


def main():
    res, abl = load()
    md = []
    md.append("# RAPT-GNN Experimental Results (auto-generated / 自动生成)\n")
    md.append("Demo scale: 3,000 nodes / 100,000 events / 365 days; 3 seeds {42, 2023, 2024}; "
              "temporal splits 1–240/241–300/301–365; leakage-free (A_r from train window only).\n")
    md.append("## Table 5 (planned): Detection results on ASC-Sim\n" + table_detection(res))
    md.append("\n## Table 7 (planned): Risk path recall and early-warning lead time\n" + table_paths(res))
    if abl:
        md.append("\n## Table 8 (planned): Ablation results\n" + table_ablation(abl))
    md.append("\n## Efficiency (demo scale)\n" + table_efficiency(res))
    md_text = "\n\n".join(md)
    with open(os.path.join(OUT, "tables.md"), "w", encoding="utf-8") as f:
        f.write(md_text)

    tex = []
    tex.append(to_latex(table_detection(res).split("\nSignificance")[0],
                        "Detection results on ASC-Sim (demo scale).", "tab:detection"))
    tex.append(to_latex(table_paths(res), "Risk path recall and lead time.", "tab:paths"))
    if abl:
        tex.append(to_latex(table_ablation(abl), "Ablation results.", "tab:ablation"))
    with open(os.path.join(OUT, "tables.tex"), "w", encoding="utf-8") as f:
        f.write("\n\n".join(tex))

    make_figures(res, abl)
    print("paper assets written to results/paper_assets/:", os.listdir(OUT))


if __name__ == "__main__":
    main()
