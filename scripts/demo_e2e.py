#!/usr/bin/env python3
"""端到端演示：多进程训练 → 发布 → 独立评估 → 故障注入 → 审计。

一条命令跑通整个生命周期并打印关键证据，不依赖 pytest：

  .venv/bin/python scripts/demo_e2e.py --root /tmp/pw-demo
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pointwise.evaluate import run_evaluation  # noqa: E402
from pointwise.store import CheckpointStore  # noqa: E402
from pointwise.train import TrainConfig, run_training  # noqa: E402

TTL = 1.0


def hr(title: str) -> None:
    print(f"\n{'=' * 70}\n{title}\n{'=' * 70}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="/tmp/pw-demo")
    args = ap.parse_args()
    shutil.rmtree(args.root, ignore_errors=True)
    root = Path(args.root)

    hr("1) 多进程训练（world_size=3），含参数+Adam 状态+RNG 流的分片检查点")
    r1 = run_training(TrainConfig(store=str(root), world_size=3, steps=8, save_every=2))
    print("发布版本:", r1["published"])
    print("layout_id:", r1["layout_ids"])

    hr("2) 独立评估：reference（租约钉住整份快照）与 copy（参数-only 副本）")
    store = CheckpointStore(root, lease_ttl=TTL)
    target = store.latest_version()
    ref = run_evaluation(str(root), target, "reference", lease_ttl=TTL)
    cpy = run_evaluation(str(root), target, "copy", lease_ttl=TTL)
    print(f"reference 准确率={ref['accuracy']:.4f}  copy 准确率={cpy['accuracy']:.4f}  "
          f"一致={ref['accuracy'] == cpy['accuracy']}")

    hr("3) 故障注入：SIGKILL 一个长评估，验证无残留报告、租约 TTL 后可回收")
    env = dict(os.environ, POINTWISE_LEASE_TTL=str(TTL),
               PYTHONPATH=str(Path(__file__).resolve().parents[1]))
    victim = store.list_versions()[0]
    proc = subprocess.Popen(
        [sys.executable, "-m", "pointwise.evaluate", "--store", str(root),
         "--version", victim, "--mode", "reference",
         "--lag-seconds", "60", "--heartbeat-every", "0.2"],
        env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    deadline = time.time() + 10
    while not store.active_leases() and time.time() < deadline:
        time.sleep(0.05)
    blocked = store.gc(disk_budget_bytes=1)
    print(f"租约活跃期 GC 被阻止，版本仍存在: {store.version_path(victim).exists()}，"
          f"删除列表={blocked['removed_versions']}")
    proc.send_signal(signal.SIGKILL)
    proc.wait()
    time.sleep(TTL + 0.3)
    reaped = store.gc(disk_budget_bytes=1)
    print(f"TTL 过期后 GC 回收: {reaped['removed_versions']}")
    print(f"被杀评估留下的报告: {[r for r in store.list_reports() if r['version'] == victim]}")
    print(f"暂存/半写残骸: {list(store.versions_dir.glob('.staging-*'))}")

    hr("4) 训练重启：同布局续训 + 改 world_size=5 产生新布局")
    r2 = run_training(TrainConfig(store=str(root), world_size=3, steps=12, save_every=2,
                                  resume_version=store.latest_version()))
    r3 = run_training(TrainConfig(store=str(root), world_size=5, steps=16, save_every=4,
                                  resume_version=store.latest_version()))
    print("续训发布:", r2["published"])
    print("新布局发布:", r3["published"], "layout_ids:", r3["layout_ids"])

    # 对最终存活版本补做两种评估（早期版本已按预算回收，其报告也联动清理）
    final_version = store.latest_version()
    run_evaluation(str(root), final_version, "reference", lease_ttl=TTL)
    run_evaluation(str(root), final_version, "copy", lease_ttl=TTL)

    hr("5) 全局审计：磁盘上每份报告都锚定完整版本，重算分数逐位相等")
    _, _, x_test, y_test = _test_data()
    from pointwise.model import accuracy
    reports = store.list_reports()
    assert reports, "应至少有 reference/copy 两份报告"
    for report in reports:
        # 版本被 GC 时其报告会联动删除，故能读到的报告必然有完整版本可校验
        manifest = store.verify_version(report["version"])
        params, _ = store.load_params(report["version"])
        recomputed = accuracy(params, x_test, y_test)
        ok = (report["manifest_digest"] == manifest["digest"]
              and recomputed == report["accuracy"])
        print(f"  {report['version']} [{report['mode']}] 报告={report['accuracy']:.4f} "
              f"重算={recomputed:.4f} digest匹配={ok}")
        assert ok, f"可信分数审计失败: {report['version']}"
    print(f"  共 {len(reports)} 份报告全部审计通过，无悬空报告")
    print("\n磁盘占用:", json.dumps(store.disk_usage(), indent=2, sort_keys=True))
    print("\n演示完成：所有被报告的分数均对应完整且校验通过的版本。")


def _test_data():
    from pointwise.data import make_dataset
    return make_dataset(seed=2026)


if __name__ == "__main__":
    main()
