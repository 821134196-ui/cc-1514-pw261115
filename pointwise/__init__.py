"""pointwise：本地多进程训练 + 独立评估的检查点生命周期演示。

设计与 ``torch.distributed.checkpoint`` 的概念对应：

- :mod:`pointwise.layout`   —— 分片布局（world size 变化即换 layout_id）
- :mod:`pointwise.store`    —— 版本化检查点存储：原子发布、租约引用、GC、磁盘预算
- :mod:`pointwise.train`    —— 多进程训练驱动（真多进程、真分片、真优化器状态）
- :mod:`pointwise.evaluate` —— 独立评估进程（reference / copy 两种取数模式）
"""

from .model import PARAM_KEYS, accuracy, forward, init_params, loss_and_grad

__all__ = ["PARAM_KEYS", "accuracy", "forward", "init_params", "loss_and_grad"]
__version__ = "1.0.0"
