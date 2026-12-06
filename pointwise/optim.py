"""AdamW。状态 (m, v, t) 与参数一样按 key 存字典，可随分片保存/迁移。"""

from __future__ import annotations

import numpy as np


class AdamW:
    def __init__(
        self,
        lr: float = 0.05,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 1e-4,
    ) -> None:
        self.lr = lr
        self.b1, self.b2 = betas
        self.eps = eps
        self.weight_decay = weight_decay

    def init_state(self, params: dict[str, np.ndarray]) -> dict:
        return {
            "t": 0,
            "m": {k: np.zeros_like(v) for k, v in params.items()},
            "v": {k: np.zeros_like(v) for k, v in params.items()},
        }

    def step(
        self,
        params: dict[str, np.ndarray],
        grads: dict[str, np.ndarray],
        state: dict,
        keys: list[str],
    ) -> None:
        """只更新 ``keys``（本 worker 拥有的分片），其余 key 属于别的 worker。"""
        state["t"] += 1
        t = state["t"]
        bias1 = 1.0 - self.b1**t
        bias2 = 1.0 - self.b2**t
        for k in keys:
            g = grads[k]
            m = state["m"][k]
            v = state["v"][k]
            m *= self.b1
            m += (1.0 - self.b1) * g
            v *= self.b2
            v += (1.0 - self.b2) * g * g
            m_hat = m / bias1
            v_hat = v / bias2
            if self.weight_decay:
                params[k] = params[k] - self.lr * self.weight_decay * params[k]
            params[k] = params[k] - self.lr * m_hat / (np.sqrt(v_hat) + self.eps)
