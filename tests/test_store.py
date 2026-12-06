"""存储层：原子发布、完整性校验、跨布局拒绝拼装、租约、GC 与磁盘预算。"""

import json
import time

import numpy as np
import pytest

from pointwise.layout import LayoutMismatchError, build_layout
from pointwise.model import PARAM_KEYS, init_params
from pointwise.store import CheckpointStore

SHAPES = {"W1": (32, 16), "b1": (32,), "W2": (4, 32), "b2": (4,)}


def _concurrent_publisher(q, root, shapes):
    # 模块级函数：spawn 要求可 pickle
    layout, shards = _make_shards_from_shapes(shapes, 2)
    store = CheckpointStore(root)
    q.put(store.publish(layout, shards))


def _make_shards_from_shapes(shapes, world_size: int, seed: int = 0):
    layout = build_layout(shapes, world_size)
    params = init_params(16, 32, 4, seed=seed)
    shards = {r: {} for r in range(world_size)}
    for sl in layout.slices:
        base = params[sl.key]
        arr = base if sl.length == -1 else base[sl.offset: sl.offset + sl.length]
        filler = {"param": arr, "m": arr + 1.0, "v": arr + 2.0}[sl.entry]
        shards[sl.rank][(sl.key, sl.entry)] = filler.copy()
    return layout, shards


def _make_shards(world_size: int, seed: int = 0):
    layout = build_layout(SHAPES, world_size)
    params = init_params(16, 32, 4, seed=seed)
    shards = {r: {} for r in range(world_size)}
    for sl in layout.slices:
        base = params[sl.key]
        arr = base if sl.length == -1 else base[sl.offset: sl.offset + sl.length]
        # m/v 用不同的值，确保三种条目都真正落盘且可区分
        filler = {
            "param": arr,
            "m": arr + 1.0,
            "v": arr + 2.0,
        }[sl.entry]
        shards[sl.rank][(sl.key, sl.entry)] = filler.copy()
    return layout, shards


@pytest.fixture()
def store(tmp_path):
    return CheckpointStore(tmp_path / "store", lease_ttl=0.3)


def test_publish_atomic_and_verifiable(store):
    layout, shards = _make_shards(3)
    v = store.publish(layout, shards, meta={"step": 1})
    assert v == "v000001"
    # 暂存残骸不应残留
    assert not list(store.versions_dir.glob(".staging-*"))
    manifest = store.verify_version(v)
    assert manifest["layout"]["layout_id"] == layout.layout_id
    assert len(manifest["shards"]) == 3


def test_load_roundtrip_reconstructs_all_entries(store):
    layout, shards = _make_shards(3, seed=7)
    v = store.publish(layout, shards)
    params, opt_state, manifest = store.load_version(v)
    expected = init_params(16, 32, 4, seed=7)
    for k in PARAM_KEYS:
        np.testing.assert_array_equal(params[k], expected[k])
        np.testing.assert_array_equal(opt_state["m"][k], expected[k] + 1.0)
        np.testing.assert_array_equal(opt_state["v"][k], expected[k] + 2.0)


def test_corrupted_shard_fails_verification(store):
    layout, shards = _make_shards(2)
    v = store.publish(layout, shards)
    target = store.version_path(v) / "shard-1.npz"
    # 直接改字节：摘要必须能抓到
    raw = bytearray(target.read_bytes())
    raw[200] ^= 0xFF
    target.write_bytes(bytes(raw))
    with pytest.raises(RuntimeError, match="digest mismatch"):
        store.verify_version(v)


def test_torn_manifest_fails_verification(store):
    layout, shards = _make_shards(2)
    v = store.publish(layout, shards)
    mp = store.manifest_path(v)
    manifest = json.loads(mp.read_text())
    manifest["meta"]["step"] = 999  # 改内容但不改 digest
    mp.write_text(json.dumps(manifest))
    with pytest.raises(RuntimeError, match="manifest digest mismatch"):
        store.verify_version(v)


def test_missing_shard_fails_verification(store):
    layout, shards = _make_shards(3)
    v = store.publish(layout, shards)
    (store.version_path(v) / "shard-2.npz").unlink()
    with pytest.raises(RuntimeError, match="shard set mismatch"):
        store.verify_version(v)
    with pytest.raises(RuntimeError):
        store.load_version(v)


def test_cross_layout_shards_cannot_be_assembled(store, tmp_path):
    # 用 world_size=2 的布局发布 A，再用 world_size=4 的分片替换其中一个文件
    layout2, shards2 = _make_shards(2, seed=1)
    va = store.publish(layout2, shards2)
    layout4, shards4 = _make_shards(4, seed=1)
    other = CheckpointStore(tmp_path / "other", lease_ttl=0.3)
    vb = other.publish(layout4, shards4)
    foreign = (other.version_path(vb) / "shard-0.npz").read_bytes()
    (store.version_path(va) / "shard-0.npz").write_bytes(foreign)
    # 字节摘要先拦下被替换的分片
    with pytest.raises(RuntimeError):
        store.verify_version(va)


def test_embedded_layout_id_directly_rejected(store):
    layout2, shards2 = _make_shards(2, seed=2)
    va = store.publish(layout2, shards2)
    layout4, shards4 = _make_shards(4, seed=2)
    other_store_root = store.root.parent / "other2"
    other = CheckpointStore(other_store_root, lease_ttl=0.3)
    vb = other.publish(layout4, shards4)
    # 连同 manifest 一起换成 4-worker 版本，但目录里混入 2-worker 的分片文件
    foreign_manifest = other.manifest_path(vb).read_text()
    store.manifest_path(va).write_text(foreign_manifest)
    (store.version_path(va) / "shard-2.npz").write_bytes(
        (other.version_path(vb) / "shard-2.npz").read_bytes()
    )
    # shard-1.npz 仍是旧 2-worker 布局，内嵌 layout_id 必然对不上
    with pytest.raises((LayoutMismatchError, RuntimeError)):
        store.verify_version(va)


def test_lease_protects_version_from_gc(store):
    layout, shards = _make_shards(2)
    v1 = store.publish(layout, shards)
    store.publish(layout, shards)
    lease = store.acquire_lease(v1, mode="reference")
    result = store.gc(keep_latest=1)
    assert v1 not in result["removed_versions"]
    assert store.version_path(v1).exists()
    assert v1 in store.leased_versions()
    store.release_lease(lease)
    result = store.gc(keep_latest=1)
    assert v1 in result["removed_versions"]
    assert not store.version_path(v1).exists()


def test_expired_lease_is_reaped(store):
    layout, shards = _make_shards(2)
    v1 = store.publish(layout, shards)
    store.publish(layout, shards)
    store.acquire_lease(v1)
    assert store.leased_versions() == {v1}
    time.sleep(0.4)  # > lease_ttl
    assert store.leased_versions() == set()
    result = store.gc(keep_latest=1)
    assert v1 in result["removed_versions"]


def test_disk_budget_reclaims_oldest_first(store):
    layout, shards = _make_shards(2)
    versions = [store.publish(layout, shards) for _ in range(4)]
    sizes = store.disk_usage()["versions"]
    # 预算精确装下最新两个版本（再留 1KB 余量），旧版本须被淘汰
    budget = sizes[versions[-1]] + sizes[versions[-2]] + 1024
    result = store.gc(disk_budget_bytes=budget)
    remaining = set(store.list_versions())
    # 最旧的优先被删；预算内的新版本保留，删除从最旧开始逐个进行
    assert versions[-1] in remaining and versions[-2] in remaining
    assert versions[0] in result["removed_versions"]
    assert result["removed_versions"] == sorted(result["removed_versions"])
    assert result["budget_exceeded"] is False
    assert store.disk_usage()["total_bytes"] <= budget


def test_budget_never_deletes_protected_version(store):
    layout, shards = _make_shards(2)
    v1 = store.publish(layout, shards)
    store.publish(layout, shards)
    store.acquire_lease(v1)
    result = store.gc(disk_budget_bytes=1)  # 极端紧张
    assert v1 not in result["removed_versions"]
    assert result["budget_exceeded"] is True


def test_copy_bundle_is_param_only_and_independent(store):
    layout, shards = _make_shards(3, seed=3)
    v = store.publish(layout, shards)
    lease = store.acquire_lease(v, mode="copy")
    path = store.materialize_eval_bundle(v, lease)
    with np.load(path) as z:
        keys = [k for k in z.files if not k.startswith("__")]
        assert set(keys) == set(PARAM_KEYS)  # 没有 m/v
    # 原版本回收后 bundle 仍可读，且布局不符会被拒绝
    store.release_lease(lease)  # 正常结束会删 bundle；这里重新模拟长评估场景
    lease = store.acquire_lease(v, mode="copy")
    path = store.materialize_eval_bundle(v, lease)
    store.gc(keep_latest=0)
    assert not store.version_path(v).exists()
    params = store.load_eval_bundle(lease, layout.layout_id)
    expected = init_params(16, 32, 4, seed=3)
    for k in PARAM_KEYS:
        np.testing.assert_array_equal(params[k], expected[k])
    with pytest.raises(LayoutMismatchError):
        store.load_eval_bundle(lease, "deadbeefdeadbeef")
    store.release_lease(lease)
    assert not path.exists()


def test_stale_bundle_reaped_after_ttl(store):
    layout, shards = _make_shards(2)
    v = store.publish(layout, shards)
    lease = store.acquire_lease(v, mode="copy")
    path = store.materialize_eval_bundle(v, lease)
    assert path.exists()
    time.sleep(0.4)
    result = store.gc()
    assert result["stale_bundles_freed"] > 0
    assert not path.exists()


def test_report_reaped_together_with_version(store):
    layout, shards = _make_shards(2)
    v1 = store.publish(layout, shards)
    v2 = store.publish(layout, shards)
    l1 = store.acquire_lease(v1)
    l2 = store.acquire_lease(v2)
    store.write_report(v1, l1, {"version": v1, "lease_id": l1,
                                "manifest_digest": store.read_manifest(v1)["digest"]})
    store.write_report(v2, l2, {"version": v2, "lease_id": l2,
                                "manifest_digest": store.read_manifest(v2)["digest"]})
    assert len(store.list_reports()) == 2
    store.release_lease(l1)
    store.release_lease(l2)
    store.gc(keep_latest=1)  # v1 被回收，其报告联动删除
    report_versions = {r["version"] for r in store.list_reports()}
    # 磁盘上每份报告都必须能对应到一个完整存活版本
    assert report_versions <= set(store.list_versions())
    assert v1 not in report_versions and v2 in report_versions


def test_report_rejected_on_digest_mismatch(store):
    layout, shards = _make_shards(2)
    v = store.publish(layout, shards)
    lease = store.acquire_lease(v)
    with pytest.raises(RuntimeError, match="digest"):
        store.write_report(v, lease, {"manifest_digest": "wrong"})
    assert store.list_reports() == []


def test_lease_on_missing_version_fails(store):
    with pytest.raises(FileNotFoundError):
        store.acquire_lease("v999999")


def test_version_numbers_monotonic_never_reused_after_gc(store):
    layout, shards = _make_shards(2)
    v1 = store.publish(layout, shards)
    v2 = store.publish(layout, shards)
    assert (v1, v2) == ("v000001", "v000002")
    # 全部回收后，新发布也不得复用 v1/v2
    store.gc(keep_latest=0)
    assert store.list_versions() == []
    v3 = store.publish(layout, shards)
    assert v3 == "v000003"
    # 计数器文件丢失时，靠现存版本号兜底仍然不复用
    (store.root / "version_counter.json").unlink()
    v4 = store.publish(layout, shards)
    assert v4 == "v000004"


def test_concurrent_publishers_serialized_by_flock(store):
    import multiprocessing as mp

    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    procs = [
        ctx.Process(target=_concurrent_publisher,
                    args=(q, str(store.root), SHAPES))
        for _ in range(3)
    ]
    for p in procs:
        p.start()
    names = {q.get(timeout=30) for _ in procs}
    for p in procs:
        p.join(10)
    assert names == {"v000001", "v000002", "v000003"}
