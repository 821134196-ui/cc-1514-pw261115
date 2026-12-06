"""参数/优化器状态的分片布局。

一个 layout 描述：world_size 个 rank，各自拥有哪些 key 的哪些切片。
**world_size 一变，layout_id 必变**；layout_id 会内嵌进每个分片文件，
加载时逐分片校验，任何一个分片与期望布局不符都会直接拒绝（不允许把
不同布局的分片拼成一个快照）。
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass

# 每个训练分片包含的逻辑条目：参数 + 优化器一阶/二阶矩。
PARAM_ENTRIES = ("param", "m", "v")


@dataclass(frozen=True)
class Slice:
    key: str
    entry: str  # param / m / v
    rank: int
    offset: int
    length: int  # 沿第 0 轴的元素数；length == -1 表示整块（bias 等小张量整体指派）

    def to_dict(self) -> dict:
        return {"key": self.key, "entry": self.entry, "rank": self.rank,
                "offset": self.offset, "length": self.length}


@dataclass(frozen=True)
class Layout:
    layout_id: str
    world_size: int
    shapes: dict[str, list[int]]
    slices: tuple[Slice, ...]

    def rank_slices(self, rank: int) -> list[Slice]:
        return [s for s in self.slices if s.rank == rank]

    def rank_entries(self, rank: int) -> dict[tuple[str, str], Slice]:
        return {(s.key, s.entry): s for s in self.rank_slices(rank)}

    def to_manifest(self) -> dict:
        return {
            "layout_id": self.layout_id,
            "world_size": self.world_size,
            "shapes": {k: list(v) for k, v in sorted(self.shapes.items())},
            "slices": [s.to_dict() for s in self.slices],
        }

    @staticmethod
    def from_manifest(man: dict) -> "Layout":
        slices = tuple(Slice(**s) for s in man["slices"])
        return Layout(
            layout_id=man["layout_id"],
            world_size=man["world_size"],
            shapes={k: tuple(v) for k, v in man["shapes"].items()},
            slices=slices,
        )


class LayoutMismatchError(RuntimeError):
    """分片内嵌的 layout_id / 切片元数据与期望布局不一致。"""


def _greedy_assignment(numel: list[tuple[str, int]], world_size: int) -> dict[str, int]:
    """LPT 贪心：把整块（按元素数）均衡分给 rank，尽量减少负载倾斜。"""
    loads = [0] * world_size
    owner: dict[str, int] = {}
    for key, size in sorted(numel, key=lambda kv: -kv[1]):
        r = min(range(world_size), key=lambda i: loads[i])
        owner[key] = r
        loads[r] += size
    return owner


def build_layout(shapes: dict[str, tuple[int, ...]], world_size: int) -> Layout:
    """根据张量形状与 worker 数构造布局。

    规则（确定性的，同样输入必得同样 layout_id）：

    - 一维张量（bias 等）整体指派，贪心均衡；
    - 二维张量先整块贪心；最大的张量若超过平均负载 1.5 倍，则沿第 0 轴
      切成 ``world_size`` 段，让所有 rank 都参与，避免单 rank 热点。
    """
    if world_size < 1:
        raise ValueError("world_size must be >= 1")
    numel = [(k, int(np_prod(v))) for k, v in shapes.items()]
    owner = _greedy_assignment(numel, world_size)
    split_threshold = (sum(s for _, s in numel) / world_size) * 1.5
    largest_key, largest_size = max(numel, key=lambda kv: kv[1])

    slices: list[Slice] = []
    for key, shape in sorted(shapes.items()):
        rows = shape[0]
        split = (
            len(shape) > 1
            and key == largest_key
            and largest_size > split_threshold
            and world_size > 1
        )
        for entry in PARAM_ENTRIES:
            if split:
                bounds = np_linspace(rows, world_size)
                for r in range(world_size):
                    start, end = bounds[r], bounds[r + 1]
                    slices.append(Slice(key, entry, r, start, end - start))
            else:
                slices.append(Slice(key, entry, owner[key], 0, -1))

    pre = {
        "world_size": world_size,
        "shapes": {k: list(v) for k, v in sorted(shapes.items())},
        "slices": [s.to_dict() for s in slices],
    }
    layout_id = hashlib.sha256(
        json.dumps(pre, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()[:16]
    return Layout(layout_id=layout_id, world_size=world_size,
                  shapes=dict(shapes), slices=tuple(slices))


def np_prod(shape: tuple[int, ...]) -> int:
    p = 1
    for d in shape:
        p *= d
    return p


def np_linspace(rows: int, world_size: int) -> list[int]:
    """确定性的等长切分边界：[0, ..., rows]，长度 world_size+1。"""
    base, rem = divmod(rows, world_size)
    bounds = [0]
    for r in range(world_size):
        bounds.append(bounds[-1] + base + (1 if r < rem else 0))
    return bounds
