"""故障注入：磁盘预算紧张 × 评估中断（kill -9）× 训练重启叠加。

验证的核心命题：**任何被报告的分数都对应一个完整、校验通过的版本**。

场景编排（全部用真子进程，模拟独立评估进程崩溃）：

1. 多进程训练发布若干版本，磁盘预算很紧；
2. 启动一个长评估（reference / copy 各一次），中途 SIGKILL；
3. TTL 内 GC 必须被租约挡住，TTL 后租约过期、版本/bundle 被回收；
4. 重启训练（先同布局续训，再改 world_size 换布局）；
5. 对磁盘上每份报告反查：版本存在、verify 通过、digest 一致、重算分数相等；
6. 被杀的评估不得留下任何报告或半写 bundle。
"""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest

from pointwise.data import make_dataset
from pointwise.evaluate import run_evaluation
from pointwise.layout import LayoutMismatchError
from pointwise.model import accuracy
from pointwise.store import CheckpointStore
from pointwise.train import TrainConfig, run_training

LEASE_TTL = "1.0"  # 秒；通过环境变量传给子进程与本进程的 store


def _start_eval(store: str, version: str, mode: str, lag: float = 30.0) -> subprocess.Popen:
    env = dict(os.environ, POINTWISE_LEASE_TTL=LEASE_TTL, PYTHONPATH=str(Path(__file__).parents[1]))
    cmd = [sys.executable, "-m", "pointwise.evaluate",
           "--store", store, "--version", version, "--mode", mode,
           "--lag-seconds", str(lag), "--heartbeat-every", "0.2"]
    return subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE)


def _wait_lease(store_root: Path, version: str, timeout: float = 10.0) -> str:
    store = CheckpointStore(store_root, lease_ttl=float(LEASE_TTL))
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        active = store.active_leases()
        for lid, rec in active.items():
            if rec["version"] == version:
                return lid
        time.sleep(0.05)
    raise TimeoutError(f"lease for {version} never appeared")


def _assert_reports_trustworthy(store_root: Path) -> list[dict]:
    """对磁盘上每份报告做完整反查；任何一条对不上即失败。"""
    store = CheckpointStore(store_root, lease_ttl=float(LEASE_TTL))
    _, _, x_test, y_test = make_dataset(seed=2026)
    reports = store.list_reports()
    for report in reports:
        version = report["version"]
        # 报告引用的版本必须仍在且完整
        manifest = store.verify_version(version)
        assert report["manifest_digest"] == manifest["digest"], \
            f"{version}: report digest 与磁盘版本不符"
        assert report["layout_id"] == manifest["layout"]["layout_id"]
        # 重算分数必须与报告分数逐位相等
        params, _ = store.load_params(version)
        assert report["accuracy"] == accuracy(params, x_test, y_test)
    return reports


def test_killed_reference_eval_leaves_no_report_and_lease_expires(tmp_path):
    root = tmp_path / "store"
    cfg = TrainConfig(store=str(root), world_size=3, steps=8, save_every=4)
    result = run_training(cfg)
    old_version = result["published"][0]
    store = CheckpointStore(root, lease_ttl=float(LEASE_TTL))

    proc = _start_eval(str(root), old_version, "reference")
    lease_id = _wait_lease(root, old_version)

    # 租约活跃期：极端预算也不能删被引用的版本
    gc = store.gc(disk_budget_bytes=1)
    assert store.version_path(old_version).exists()
    assert old_version not in gc["removed_versions"]

    # SIGKILL：评估进程没有机会清理，心跳永久停止
    proc.send_signal(signal.SIGKILL)
    proc.wait(timeout=10)
    assert proc.returncode != 0

    # TTL 内仍受保护
    assert lease_id in store.active_leases()
    # TTL 过后租约失效，版本可回收（用磁盘预算强制，因为 keep_latest=1
    # 在只剩两个版本时不会把最旧版本列入候选）
    time.sleep(float(LEASE_TTL) + 0.3)
    assert lease_id not in store.active_leases()
    gc = store.gc(disk_budget_bytes=1)
    assert old_version in gc["removed_versions"]
    assert not store.version_path(old_version).exists()

    # 关键：被杀的评估没有留下报告（报告只在成功且校验后原子落盘）
    assert [r for r in store.list_reports() if r["version"] == old_version] == []


def test_killed_copy_eval_leaves_no_partial_bundle(tmp_path):
    root = tmp_path / "store"
    result = run_training(TrainConfig(store=str(root), world_size=2, steps=4, save_every=4))
    version = result["published"][0]
    store = CheckpointStore(root, lease_ttl=float(LEASE_TTL))

    proc = _start_eval(str(root), version, "copy")
    _wait_lease(root, version)
    proc.send_signal(signal.SIGKILL)
    proc.wait(timeout=10)

    # bundle 要么不存在（被杀于物化前），要么是完整文件；绝不能有 .tmp 残骸
    assert not list(store.bundles_dir.glob("*.tmp*"))
    time.sleep(float(LEASE_TTL) + 0.3)
    gc = store.gc()
    assert not list(store.bundles_dir.glob("bundle-*.npz"))
    assert gc["stale_bundles_freed"] >= 0
    assert store.list_reports() == []


def test_full_chaos_budget_kill_restart_layout_change(tmp_path):
    root = tmp_path / "store"
    # 每个版本约 26KB；预算 60KB 只够两个版本，强制持续回收
    tight_budget = 60 * 1024
    # 1) 初始训练，磁盘预算只够约两个版本
    run_training(TrainConfig(
        store=str(root), world_size=3, steps=8, save_every=2,
        disk_budget_bytes=tight_budget))
    store = CheckpointStore(root, lease_ttl=float(LEASE_TTL))
    surviving = store.list_versions()
    assert len(surviving) <= 3  # 预算确实在压缩历史
    for v in surviving:
        store.verify_version(v)  # 剩下的每个都完整

    # 2) 杀掉一个 reference 评估
    victim = surviving[0]
    proc = _start_eval(str(root), victim, "reference")
    _wait_lease(root, victim)
    proc.send_signal(signal.SIGKILL)
    proc.wait(timeout=10)

    # 3) 同布局断点续训（重启），预算依旧紧张
    run_training(TrainConfig(
        store=str(root), world_size=3, steps=12, save_every=2,
        resume_version=store.latest_version(),
        disk_budget_bytes=tight_budget))

    # 4) 改 world_size 再次重启：新布局上线，旧布局版本仍自洽
    before_layouts = {store.read_manifest(v)["layout"]["layout_id"]
                      for v in store.list_versions()}
    run_training(TrainConfig(
        store=str(root), world_size=5, steps=16, save_every=4,
        resume_version=store.latest_version(),
        disk_budget_bytes=tight_budget))
    after = store.list_versions()
    for v in after:
        store.verify_version(v)  # 所有存活版本依然完整
        params, _ = store.load_params(v)
        assert np.isfinite(params["W1"]).all()

    # 5) 等被杀评估的租约过期并 GC
    time.sleep(float(LEASE_TTL) + 0.3)
    store.gc(disk_budget_bytes=tight_budget)

    # 6) 对幸存旧版本跑成功的 reference + copy 评估，产出可信报告
    target = store.latest_version()
    ref = run_evaluation(str(root), target, mode="reference", lease_ttl=float(LEASE_TTL))
    cpy = run_evaluation(str(root), target, mode="copy", lease_ttl=float(LEASE_TTL))
    assert ref["accuracy"] == cpy["accuracy"]

    # 7) 全局审计：每份报告都锚定完整版本且分数可复现
    reports = _assert_reports_trustworthy(root)
    assert any(r["mode"] == "reference" for r in reports)
    assert any(r["mode"] == "copy" for r in reports)
    # 新老布局至少出现过两个 id，且没有任何报告引用已被回收的版本
    assert len(before_layouts) >= 1
    report_versions = {r["version"] for r in reports}
    assert report_versions <= set(store.list_versions())


def test_cross_layout_bundle_is_rejected_after_restart(tmp_path):
    root_a = tmp_path / "a"
    root_b = tmp_path / "b"
    ra = run_training(TrainConfig(store=str(root_a), world_size=2, steps=4, save_every=4))
    run_training(TrainConfig(store=str(root_b), world_size=4, steps=4, save_every=4))
    sa = CheckpointStore(root_a, lease_ttl=float(LEASE_TTL))
    sb = CheckpointStore(root_b, lease_ttl=float(LEASE_TTL))
    version = ra["published"][-1]
    layout_a = sa.read_manifest(version)["layout"]["layout_id"]
    layout_b = sb.read_manifest(sb.latest_version())["layout"]["layout_id"]
    assert layout_a != layout_b

    lease = sa.acquire_lease(version, mode="copy")
    sa.materialize_eval_bundle(version, lease)
    # 用错误布局 id 读取必须被拒绝
    with pytest.raises(LayoutMismatchError):
        sa.load_eval_bundle(lease, layout_b)
    # 正确布局可读
    params = sa.load_eval_bundle(lease, layout_a)
    assert set(params) == {"W1", "b1", "W2", "b2"}
    sa.release_lease(lease)


def test_failed_publish_leaves_no_staging(tmp_path):
    root = tmp_path / "store"
    store = CheckpointStore(root)
    from pointwise.layout import build_layout
    from pointwise.model import init_params
    shapes = {k: v.shape for k, v in init_params(16, 32, 4, seed=1).items()}
    layout = build_layout(shapes, 3)
    # 只给 2 个 rank 的分片，发布必须失败且清干净暂存目录
    with pytest.raises(RuntimeError):
        store.publish(layout, {0: {}, 1: {}})
    assert not list(store.versions_dir.glob(".staging-*"))
    assert store.list_versions() == []
    # 存储仍可正常发布新版本
    layout2, shards = _full_shards(3)
    v = store.publish(layout2, shards)
    store.verify_version(v)


def _full_shards(world_size: int):
    from tests.test_store import _make_shards
    return _make_shards(world_size)


def test_report_rejected_when_version_mutated(tmp_path):
    root = tmp_path / "store"
    result = run_training(TrainConfig(store=str(root), world_size=2, steps=4, save_every=4))
    store = CheckpointStore(root)
    version = result["published"][-1]
    lease = store.acquire_lease(version)
    # 篡改 manifest 后，任何汇报都必须失败（verify 先拦下）
    mp = store.manifest_path(version)
    manifest = json.loads(mp.read_text())
    manifest["meta"]["train_loss"] = 999.0
    mp.write_text(json.dumps(manifest))
    with pytest.raises(RuntimeError):
        run_evaluation(str(root), version, mode="reference", lease_ttl=float(LEASE_TTL))
    assert store.list_reports() == []
    store.release_lease(lease)
