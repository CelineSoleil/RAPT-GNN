"""ERRA: LLM-assisted explanation module (Sec. 3.7, Appendix A).
ERRA：LLM辅助解释模块（3.7节，附录A）。

Architecture: a fixed three-section structured template filled deterministically
from detector outputs O = (A, P, S, F). Two interchangeable backends:
- TemplateBackend: fully deterministic, no external dependency (default).
- LLMBackend: pluggable interface; the concrete LLM is selected later.
架构：固定三段式结构化模板，由检测器输出 O=(A,P,S,F) 确定性填充。
后端可插拔：TemplateBackend 为确定性默认实现；LLMBackend 预留接口，LLM选型后定。
"""
from dataclasses import dataclass, field


RISK_BANDS = [(0.85, "Critical / 严重"), (0.6, "High / 高"), (0.4, "Medium / 中"), (0.0, "Low / 低")]
RECOMMENDATION_LIBRARY = {
    "temperature": "Quarantine batches routed through the node in the last 72 h; inspect cold-chain equipment; verify sensor calibration. / 隔离近72小时经该节点运输批次；检查冷链设备；校验传感器。",
    "delay": "Audit carrier schedules; re-route pending shipments; notify downstream inventory managers. / 审计承运方排期；改道在途货物；通知下游库存管理方。",
    "path": "Verify GPS logs against planned routes; investigate deviation cause; flag carrier for review. / 核对GPS日志与计划路径；调查偏移原因；将承运方列入复核。",
    "tampering": "Freeze affected records; initiate provenance audit; cross-check ledger entries. / 冻结受影响记录；启动溯源审计；交叉核验台账。",
    "normal": "Routine monitoring. / 常规监控。",
}


@dataclass
class Observation:
    anomalous_nodes: list
    paths: list
    scores: dict
    features: dict


class TemplateBackend:
    """Deterministic structured-prompt backend (no LLM). / 确定性结构化提示后端（无LLM）。"""

    def generate(self, obs: Observation) -> str:
        parts = ["=" * 60, "RISK ANALYSIS REPORT / 风险分析报告", "=" * 60]
        # Section 1: domain grounding
        parts.append("\n[Section 1] Detected Anomalies / 检测到的异常")
        for v in obs.anomalous_nodes:
            s = obs.scores.get(v, 0.0)
            f = obs.features.get(v, {})
            band = next(lbl for thr, lbl in RISK_BANDS if s >= thr)
            parts.append(f"  Node {v} | score={s:.3f} | level={band} | "
                         f"type={f.get('type', '?')} | dominant anomaly={f.get('dominant_anomaly', 'normal')}")
        # Section 2: propagation scope
        parts.append("\n[Section 2] Propagation Scope / 传播范围")
        for p in obs.paths:
            seq = " -> ".join(f"{n}({obs.scores.get(n, 0):.2f})" for n in p)
            parts.append(f"  Path: {seq}")
        # Section 3: recommendations
        parts.append("\n[Section 3] Recommendations / 处置建议")
        seen = set()
        for v in obs.anomalous_nodes:
            at = obs.features.get(v, {}).get("dominant_anomaly", "normal")
            if at not in seen:
                seen.add(at)
                parts.append(f"  - {RECOMMENDATION_LIBRARY.get(at, RECOMMENDATION_LIBRARY['normal'])}")
        return "\n".join(parts)


class LLMBackend:
    """Pluggable LLM backend interface (backend selected later). / 可插拔LLM后端接口（后端后定）。"""

    def __init__(self, client=None):
        self.client = client  # e.g., OpenAI-compatible client; None = not configured

    def build_prompt(self, obs: Observation) -> str:
        return ("[Section 1: Domain grounding] Restate each anomaly in domain terms using "
                "ONLY the facts below.\n[Section 2: Propagation-scope analysis] Enumerate "
                "downstream entities along the paths; do not invent entities.\n"
                "[Section 3: Report generation] Produce Cause/Range/Level/Recommendations.\n\n"
                f"A={obs.anomalous_nodes}\nP={obs.paths}\nS={obs.scores}\nF={obs.features}")

    def generate(self, obs: Observation) -> str:
        if self.client is None:
            raise RuntimeError("LLM backend not configured; use TemplateBackend.")
        prompt = self.build_prompt(obs)
        return self.client.complete(prompt)  # interface contract: .complete(str)->str


class ERRA:
    """LLM-assisted explanation module: g: O -> Report. / LLM辅助解释模块：g: O → 报告。"""

    def __init__(self, backend="template", client=None):
        self.backend = TemplateBackend() if backend == "template" else LLMBackend(client)

    def explain(self, anomalous_nodes, paths, scores, features) -> str:
        obs = Observation(anomalous_nodes, paths,
                          {int(k): float(v) for k, v in scores.items()},
                          {int(k): v for k, v in features.items()})
        return self.backend.generate(obs)
