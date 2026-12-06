"""独立评估进程。

两种取数模式，对应题目要求的“复制评估所需数据 vs 保留整份旧快照”：

* ``reference``：租约引用原快照目录，评估期间 GC 不能删它；
* ``copy``：先把**仅参数**复制成独立 bundle，原快照可立即参与回收，
  评估只读 bundle（bundle 自带 layout_id，跨布局会被拒绝）。

汇报前重新做一次完整 verify 并核对 digest，任何中途损坏/删改都会让
评估失败而不是报出一个不可信的分数。支持 ``--heartbeat-every`` 模拟
长评估，便于测试“租约保护 vs 过期回收”。
"""

from __future__ import annotations

import argparse
import json
import os
import time

from .data import make_dataset
from .model import accuracy
from .store import CheckpointStore


def run_evaluation(
    store_path: str,
    version: str,
    mode: str = "reference",
    heartbeat_every: float = 0.0,
    lag_seconds: float = 0.0,
    lease_ttl: float | None = None,
    auto_release: bool = True,
) -> dict:
    """跑一次独立评估。``auto_release=False`` 时保留租约（及 copy bundle），
    供调用方在评估结束后继续检查产物，由调用方负责手动 release。"""
    if mode not in ("reference", "copy"):
        raise ValueError(f"unknown mode {mode}")
    store = CheckpointStore(store_path, lease_ttl=lease_ttl)

    # 1) 先校验、再租约：绝不引用一个不完整的版本
    manifest = store.verify_version(version)
    expected_layout = manifest["layout"]["layout_id"]
    lease_id = store.acquire_lease(version, holder=f"eval-{os.getpid()}", mode=mode)

    try:
        # 2) 取数：引用原目录，或物化参数-only 副本
        if mode == "copy":
            bundle = store.materialize_eval_bundle(version, lease_id)
            params = store.load_eval_bundle(lease_id, expected_layout)
            source = str(bundle)
        else:
            params, manifest = store.load_params(version)
            source = str(store.version_path(version))

        # 3) 模拟长评估：心跳证明评估还活着，阻止 TTL 回收
        if lag_seconds > 0:
            deadline = time.time() + lag_seconds
            while time.time() < deadline:
                store.heartbeat(lease_id)
                time.sleep(min(heartbeat_every or 1.0, max(deadline - time.time(), 0.01)))

        _, _, x_test, y_test = make_dataset(
            input_dim=manifest["layout"]["shapes"]["W1"][1],
            hidden=manifest["layout"]["shapes"]["W1"][0],
            classes=manifest["layout"]["shapes"]["W2"][0],
            seed=2026,
        )
        score = accuracy(params, x_test, y_test)

        # 4) 汇报前再次核对磁盘版本 digest：分数必须对应完整且未变的版本
        if mode == "reference":
            re_manifest = store.verify_version(version)
            digest = re_manifest["digest"]
        else:
            # copy 模式：原版本可能已被回收，可信锚点是 bundle 内固化的 digest
            digest = manifest["digest"]
            if not store.bundle_path(lease_id).exists():
                raise FileNotFoundError("eval bundle vanished before reporting")

        report = {
            "version": version,
            "lease_id": lease_id,
            "mode": mode,
            "accuracy": score,
            "manifest_digest": digest,
            "layout_id": expected_layout,
            "source": source,
            "evaluated_at": time.time(),
            "pid": os.getpid(),
        }
        if mode == "copy":
            # copy 模式下原版本可能已不在；仅当它还在时才走 write_report 的磁盘核对，
            # 否则把报告写到独立路径（分数锚定 bundle 内固化的 digest）。
            if store.version_path(version).is_dir():
                store.write_report(version, lease_id, report)
            else:
                store._atomic_write_text(  # noqa: SLF001
                    store.report_path(version, lease_id),
                    json.dumps(report, indent=2, sort_keys=True),
                )
        else:
            store.write_report(version, lease_id, report)
        return report
    finally:
        if auto_release:
            store.release_lease(lease_id)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="独立评估检查点版本")
    p.add_argument("--store", required=True)
    p.add_argument("--version", required=True)
    p.add_argument("--mode", choices=["reference", "copy"], default="reference")
    p.add_argument("--lag-seconds", type=float, default=0.0,
                   help="模拟评估耗时，期间持续发心跳")
    p.add_argument("--heartbeat-every", type=float, default=1.0)
    p.add_argument("--lease-ttl", type=float, default=None)
    return p


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    report = run_evaluation(
        args.store, args.version, mode=args.mode,
        heartbeat_every=args.heartbeat_every, lag_seconds=args.lag_seconds,
        lease_ttl=args.lease_ttl,
    )
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
