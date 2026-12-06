"""布局：world_size 决定 layout_id、分片完整覆盖、确定性。"""

import pytest

from pointwise.layout import (
    PARAM_ENTRIES,
    LayoutMismatchError,
    build_layout,
)

SHAPES = {"W1": (32, 16), "b1": (32,), "W2": (4, 32), "b2": (4,)}


def test_world_size_changes_layout_id():
    ids = {build_layout(SHAPES, w).layout_id for w in (1, 2, 3, 4, 8)}
    assert len(ids) == 5


def test_layout_is_deterministic():
    a = build_layout(SHAPES, 4)
    b = build_layout(dict(reversed(list(SHAPES.items()))), 4)
    assert a.layout_id == b.layout_id
    assert a.slices == b.slices


def test_slices_cover_every_entry_exactly_once():
    layout = build_layout(SHAPES, 3)
    for key, shape in SHAPES.items():
        for entry in PARAM_ENTRIES:
            relevant = [s for s in layout.slices
                        if s.key == key and s.entry == entry]
            assert relevant, (key, entry)
            if len(shape) == 1:
                # 一维张量整块指派给一个 rank
                assert len(relevant) == 1
                assert relevant[0].length == -1
            else:
                # 二维张量要么整块、要么切分后行区间无缝拼接
                if len(relevant) == 1:
                    assert relevant[0].length == -1
                else:
                    intervals = sorted((s.offset, s.offset + s.length)
                                       for s in relevant)
                    assert intervals[0][0] == 0
                    assert intervals[-1][1] == shape[0]
                    for (_, end), (start, _) in zip(intervals, intervals[1:]):
                        assert end == start


def test_every_rank_has_work():
    for w in (2, 3, 4):
        layout = build_layout(SHAPES, w)
        ranks = {s.rank for s in layout.slices}
        assert ranks == set(range(w))


def test_manifest_roundtrip():
    layout = build_layout(SHAPES, 4)
    again = type(layout).from_manifest(layout.to_manifest())
    assert again == layout


def test_invalid_world_size():
    with pytest.raises(ValueError):
        build_layout(SHAPES, 0)


def test_mismatch_error_type():
    assert issubclass(LayoutMismatchError, RuntimeError)
