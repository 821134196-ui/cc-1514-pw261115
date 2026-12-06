"""固定随机种子的合成数据集：一个“教师”网络生成标签，保证任务可学习、可复现。"""

from __future__ import annotations

import numpy as np


def make_dataset(
    n_train: int = 2048,
    n_test: int = 512,
    input_dim: int = 16,
    hidden: int = 32,
    classes: int = 4,
    seed: int = 2026,
    noise: float = 0.15,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    Wt = rng.normal(size=(hidden, input_dim))
    bt = rng.normal(size=hidden)
    Vt = rng.normal(size=(classes, hidden))
    ct = rng.normal(size=classes)

    def _sample(n: int) -> tuple[np.ndarray, np.ndarray]:
        x = rng.normal(size=(n, input_dim))
        h = np.maximum(x @ Wt.T + bt, 0.0)
        logits = h @ Vt.T + ct + noise * rng.normal(size=(n, classes))
        return x.astype(np.float64), logits.argmax(axis=1).astype(np.int64)

    x_train, y_train = _sample(n_train)
    x_test, y_test = _sample(n_test)
    return x_train, y_train, x_test, y_test
