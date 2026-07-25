"""Risk Propagation Enhancement Module (Eq. 7-9, Theorem 1).
风险传播增强模块（式7–9，定理1）。

Implements the iterative operator Z^{(k+1)} = tanh(A_r Z^{(k)} W_p) with
spectrally-normalized W_p enforcing the convergence boundary condition
omega_max <= (1 - delta) / rho(A_r) (Remark 2-3).
实现迭代算子 Z^{(k+1)} = tanh(A_r Z^{(k)} W_p)，W_p 经谱归一化强制满足
收敛边界条件 omega_max <= (1-delta)/rho(A_r)（注2–3）。
"""
import torch
import torch.nn as nn


def spectral_norm_(W: torch.Tensor, iters: int = 20) -> float:
    """Estimate ||W||_2 via power iteration. / 幂迭代估计谱范数。"""
    u = torch.randn(W.size(1), device=W.device)
    u = u / (u.norm() + 1e-12)
    for _ in range(iters):
        v = W @ u
        v = v / (v.norm() + 1e-12)
        u = W.t() @ v
        u = u / (u.norm() + 1e-12)
    return float((W @ u).norm())


class RPEM(nn.Module):
    def __init__(self, dim: int, steps: int = 3, delta: float = 0.05):
        super().__init__()
        self.steps = steps
        self.delta = delta
        self.Wp = nn.Parameter(torch.empty(dim, dim))
        nn.init.xavier_uniform_(self.Wp)
        self.register_buffer("omega_cap", torch.tensor(1.0))  # set via set_boundary()

    def set_boundary(self, rho_Ar: float):
        """Set the spectral cap from rho(A_r) with safety margin delta. / 按谱半径设上限（含安全裕量）。"""
        cap = (1.0 - self.delta) / max(rho_Ar, 1e-8)
        self.omega_cap.fill_(min(cap, 1.0))

    @torch.no_grad()
    def enforce_spectral_constraint(self):
        """Project Wp onto the spectral ball ||Wp||_2 <= omega_cap (call after each opt step).
        将Wp投影到谱球 ||Wp||_2 <= omega_cap（每步优化后调用）。"""
        s = spectral_norm_(self.Wp)
        cap = float(self.omega_cap)
        if s > cap:
            self.Wp.mul_(cap / s)

    def forward(self, H: torch.Tensor, prior_risk: torch.Tensor, A_r: torch.Tensor):
        """H: [N, d]; prior_risk: [N]; A_r: [N, N] row-normalized.
        Returns Z^{(K)} and all intermediate states."""
        Z = prior_risk.unsqueeze(-1) * H           # Z^{(0)} = R ⊙ H
        states = [Z]
        for _ in range(self.steps):
            Z = torch.tanh(A_r @ Z @ self.Wp)      # Z^{(k+1)} = tanh(A_r Z^{(k)} W_p)
            states.append(Z)
        return Z, states
