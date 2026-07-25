# RAPT-GNN: 风险感知传播时序图学习框架

**Risk-aware Propagation Temporal Graph Learning Framework with Convergence Guarantees for Anomaly Detection in Agricultural Supply Chains**

本仓库为论文《RAPT-GNN》（目标期刊：*Computers and Electronics in Agriculture*）的配套代码，实现论文算法1与第4章评估协议：注入式风险感知时序注意力（式3–6）、谱归一化风险传播增强模块 RPEM（式7–9，定理1收敛条件强制）、事件→节点标签聚合（式1）、LLM辅助解释模块 ERRA（结构化提示，3.7节）、九基线对比、多种子显著性检验与自动出表绘图。

---

## 1. 环境安装 / Setup

```bash
pip install -r requirements.txt
```

测试环境：Python 3.10–3.12, PyTorch 2.1+, PyTorch Geometric 2.x, CPU/GPU 均可（demo规模CPU约40分钟）。

## 2. 快速开始 / Quick Start

```bash
# (1) 生成 ASC-Sim 数据集（demo规模；全规模改为 --nodes 10000 --events 500000）
python3 datasets/generate_supply_chain.py --nodes 3000 --events 100000 --days 365 --seed 2026 --out data

# (2) 主实验：10个检测模型 × 3种子，时间序划分，显著性检验，路径指标，ERRA报告
python3 experiments/run_experiments.py

# (3) 消融实验：w/o RPEM / w/o time decay / w/o risk weight
python3 experiments/run_experiments.py --ablation

# (4) 自动生成论文表格（markdown + LaTeX）与图件（PDF/PNG）
python3 experiments/make_tables_figures.py
```

产出位于 `results/`：`results.json`（全部指标）、`results_ablation.json`（消融）、`erra_report.txt`（ERRA风险报告）、`paper_assets/`（tables.md / tables.tex / fig2_f1_comparison / fig3_ablation）。

## 3. 项目结构 / Structure

```
RAPT-GNN/
├── configs/config.yaml          # 全部超参数（含论文式号注释）
├── datasets/
│   ├── generate_supply_chain.py # ASC-Sim 模拟器（四类异常，总比例12%）
│   └── graph_dataset.py         # 时序窗口构建、标签聚合(式1)、A_r构建(式7)、谱半径、时间序划分
├── models/
│   ├── risk_attention.py        # RA-TGAT：注入式风险感知时序注意力（式3–6）
│   ├── rpem.py                  # RPEM：tanh迭代传播+谱归一化（定理1条件强制，注2–3）
│   ├── rapt_gnn.py              # RAPT-GNN主模型+路径提取+RPR-F1（算法1）
│   └── baselines.py             # GCN/GAT/TGAT/TGN/DySAT/GraphMixer/DyGFormer/IF/LSTM-AE
├── agents/erra.py               # ERRA：结构化提示解释模块（模板后端默认；LLM后端接口预留）
├── train/trainer.py             # 训练/评估：类别加权联合损失(式11)、早停、阈值校准
├── experiments/
│   ├── run_experiments.py       # 主流水线（第4章协议）
│   └── make_tables_figures.py   # 自动出表（md+tex）绘图（pdf+png）
├── data/                        # nodes.csv / events.csv / edges.csv
└── results/                     # 全部实验产出
```

## 4. 论文-代码对应 / Paper-Code Mapping

| 论文 | 代码 |
| --- | --- |
| 定义2 式(1) 标签聚合 | `datasets/graph_dataset.py::build_window` |
| 式(3)–(6) 注入式注意力 | `models/risk_attention.py`（inject 注入 logit，非事后加权） |
| 式(7) A_r 构建 | `build_propagation_matrix`（仅用训练窗，防泄漏） |
| 式(8)–(9) RPEM 与融合 | `models/rpem.py`, `models/rapt_gnn.py::forward` |
| 定理1 谱条件 ω_max ≤ (1−δ)/ρ(A_r) | `rpem.py::set_boundary` + `enforce_spectral_constraint` |
| 式(10) 异常评分 | `classifier` + `risk_scores` |
| 式(11) 联合损失 | `train/trainer.py::joint_loss` |
| 算法1 | `experiments/run_experiments.py` |
| 3.7节 ERRA | `agents/erra.py`（TemplateBackend / LLMBackend） |
| 4.5节 RPR-F1 / 提前时间 | `models/rapt_gnn.py::rpr_f1`, `run_experiments.py::path_metrics_for` |
| 4.8节 消融变体 | `build_model("w/o RPEM" | "w/o time decay" | "w/o risk weight")` |
| 4.4节 时间序划分 | `temporal_splits`（1–240 / 241–300 / 301–365） |

## 5. 可复现性声明 / Reproducibility

- **随机种子**：demo 配置为 {42, 2023, 2024}（3组）；全规模论文配置为 {42, 2023, 2024, 2025, 2026}（5组），见 `configs/config.yaml: evaluation.seeds`。
- **无泄漏保证**：A_r 仅由训练窗（1–240天）构建；数据按时间顺序切分；验证集仅用于早停与阈值校准。
- **规模说明**：本仓库默认 demo 规模（3,000节点/10万事件）用于全流程正确性验证；论文全规模为 10,000节点/50万事件（`--nodes 10000 --events 500000`，建议GPU）。
- **数值回填**：`results/paper_assets/tables.md` 与 `tables.tex` 即论文表5/7/8的回填来源；FDA-Recall 真实数据集构建脚本将于投稿版补充（论文4.1.2节）。
- **稳定性修复记录**：注入项 tanh 有界化（保持定理2单调性前提下的优化稳定化）、注意力层残差连接——均为数值稳定性工程措施，不改变式(3)–(9)的数学定义。

## 6. ERRA 后端切换 / ERRA Backends

默认 `TemplateBackend`（确定性、零外部依赖）。切换 LLM 后端：

```python
from agents.erra import ERRA
erra = ERRA(backend="llm", client=my_client)  # my_client.complete(prompt)->str
report = erra.explain(anomalous_nodes, paths, scores, features)
```

LLM 选型（GPT-4级API）将在投稿版确定；提示模板见 `agents/erra.py::LLMBackend.build_prompt`（与论文附录A一致）。
