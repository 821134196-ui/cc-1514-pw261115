"""两层 MLP。所有参数以 ``{名称: ndarray}`` 字典表示，方便按 key 分片。"""

from __future__ import annotations

import numpy as np

PARAM_KEYS = ["W1", "b1", "W2", "b2"]
_WEIGHT_KEYS = ("W1", "W2")


def init_params(input_dim: int, hidden: int, classes: int, seed: int) -> dict[str, np.ndarray]:
    """He 初始化；所有 worker 用同一 seed，保证起点一致。"""
    rng = np.random.default_rng(seed)
    return {
        "W1": (rng.normal(0, np.sqrt(2.0 / input_dim), (hidden, input_dim))).astype(np.float64),
        "b1": np.zeros(hidden, dtype=np.float64),
        "W2": (rng.normal(0, np.sqrt(2.0 / hidden), (classes, hidden))).astype(np.float64),
        "b2": np.zeros(classes, dtype=np.float64),
    }


def forward(params: dict[str, np.ndarray], x: np.ndarray) -> np.ndarray:
    a1 = np.maximum(x @ params["W1"].T + params["b1"], 0.0)
    return a1 @ params["W2"].T + params["b2"]


def loss_and_grad(
    params: dict[str, np.ndarray], x: np.ndarray, y: np.ndarray, weight_decay: float = 0.0
) -> tuple[float, dict[str, np.ndarray]]:
    """softmax 交叉熵 + 反向传播，返回 (平均损失, 全参数梯度)。"""
    n = x.shape[0]
    z1 = x @ params["W1"].T + params["b1"]
    a1 = np.maximum(z1, 0.0)
    logits = a1 @ params["W2"].T + params["b2"]
    logits -= logits.max(axis=1, keepdims=True)
    probs = np.exp(logits)
    probs /= probs.sum(axis=1, keepdims=True)

    loss = float(-np.log(probs[np.arange(n), y] + 1e-12).mean())
    if weight_decay:
        loss += 0.5 * weight_decay * sum(float((params[k] ** 2).sum()) for k in _WEIGHT_KEYS)

    dlogits = probs.copy()
    dlogits[np.arange(n), y] -= 1.0
    dlogits /= n

    grads: dict[str, np.ndarray] = {}
    grads["W2"] = dlogits.T @ a1
    grads["b2"] = dlogits.sum(axis=0)
    if weight_decay:
        grads["W2"] = grads["W2"] + weight_decay * params["W2"]
    da1 = dlogits @ params["W2"]
    dz1 = da1 * (z1 > 0.0)
    grads["W1"] = dz1.T @ x
    grads["b1"] = dz1.sum(axis=0)
    if weight_decay:
        grads["W1"] = grads["W1"] + weight_decay * params["W1"]
    return loss, grads


def accuracy(params: dict[str, np.ndarray], x: np.ndarray, y: np.ndarray) -> float:
    pred = forward(params, x).argmax(axis=1)
    return float((pred == y).mean())
