"""磁盘策略对比：复制评估所需数据（copy）vs 保留整份旧快照（reference）。

训练一份带 Adam 状态的检查点，分别走两种评估取数路径，实测：

* 整份快照体积（参数 + 优化器 m/v 状态 + 多分片开销）；
* 参数-only bundle 体积；
* 旧快照可被 GC 回收的时机与回收后占用；
* 两种模式下评估分数完全一致（同一份参数，两种取数方式）。
"""

from __future__ import annotations

import argparse
import json
import shutil

from .evaluate import run_evaluation
from .store import CheckpointStore
from .train import TrainConfig, run_training


def _mb(n: int) -> float:
    return n / (1024 * 1024)


def run_benchmark(store_path: str, world_size: int = 4, hidden: int = 128,
                  steps: int = 10, save_every: int = 5) -> dict:
    shutil.rmtree(store_path, ignore_errors=True)
    cfg = TrainConfig(store=store_path, world_size=world_size, hidden=hidden,
                      steps=steps, save_every=save_every)
    run_training(cfg)
    store = CheckpointStore(store_path)
    versions = store.list_versions()
    target = versions[0]   # 两种模式评估同一个旧版本，分数才可比
    latest = versions[-1]

    manifest = store.read_manifest(latest)
    layout = manifest["layout"]
    # 理论体积：参数占 1 份，Adam m/v 占 2 份 → 快照约为纯参数的 3 倍
    param_bytes = 0
    for shape in layout["shapes"].values():
        n = 1
        for d in shape:
            n *= d
        param_bytes += n * 8
    theoretical = {"param_bytes": param_bytes,
                   "optim_state_bytes": param_bytes * 2,
                   "snapshot_to_param_ratio": 3.0}

    # ---- reference 模式：租约活跃期 GC 必须被阻止 ----
    ref_report = run_evaluation(store_path, target, mode="reference", auto_release=False)
    gc_ref_blocked = store.gc(keep_latest=1)
    usage_ref = store.disk_usage()
    assert target in usage_ref["protected_versions"]
    store.release_lease(ref_report["lease_id"])
    # 租约释放后 GC 才能回收该版本
    gc_ref_after = store.gc(keep_latest=1)
    usage_ref_after = store.disk_usage()

    # ---- copy 模式：在另一组同版本数据上测量（reference 段已把 target 回收）----
    copy_root = store_path + "-copy"
    shutil.rmtree(copy_root, ignore_errors=True)
    cfg_copy = TrainConfig(store=copy_root, world_size=world_size, hidden=hidden,
                           steps=steps, save_every=save_every)
    run_training(cfg_copy)
    copy_store = CheckpointStore(copy_root)
    copy_target = copy_store.list_versions()[0]
    copy_snapshot_size = copy_store.disk_usage()["versions"][copy_target]

    copy_report = run_evaluation(copy_root, copy_target, mode="copy", auto_release=False)
    bundle_size = copy_store.bundle_path(copy_report["lease_id"]).stat().st_size
    # copy 租约不保护原快照：GC 立即回收旧版本，bundle 保留
    gc_copy = copy_store.gc(keep_latest=1)
    usage_copy = copy_store.disk_usage()
    copy_store.release_lease(copy_report["lease_id"])

    result = {
        "world_size": world_size,
        "hidden": hidden,
        "target_version": target,
        "theoretical": theoretical,
        "reference_mode": {
            "protected_while_evaluating": usage_ref["protected_versions"],
            "gc_while_lease_active": gc_ref_blocked,
            "old_snapshot_retained_bytes": usage_ref["versions"].get(target, 0),
            "gc_after_release": gc_ref_after,
            "disk_after_release_mb": round(_mb(usage_ref_after["total_bytes"]), 4),
            "accuracy": ref_report["accuracy"],
        },
        "copy_mode": {
            "full_snapshot_bytes": copy_snapshot_size,
            "param_only_bundle_bytes": bundle_size,
            "measured_snapshot_to_bundle_ratio": round(copy_snapshot_size / bundle_size, 3),
            "gc_with_bundle_active": gc_copy,
            "old_version_removed": copy_target in gc_copy["removed_versions"],
            "disk_after_gc_mb": round(_mb(usage_copy["total_bytes"]), 4),
            "bundles_bytes_mb": round(_mb(usage_copy["bundles_bytes"]), 4),
            "accuracy": copy_report["accuracy"],
        },
        # 两模型同 seed 同结构，第一步检查点参数逐位相同，分数必然一致
        "scores_identical": ref_report["accuracy"] == copy_report["accuracy"],
    }
    return result


def format_table(result: dict) -> str:
    ref, cpy = result["reference_mode"], result["copy_mode"]
    lines = [
        "",
        f"模型 hidden={result['hidden']}，world_size={result['world_size']}，float64",
        "",
        "| 指标 | reference：保留整份旧快照 | copy：仅复制参数 |",
        "| --- | --- | --- |",
        f"| 评估期间被钉住的数据 | 整个旧快照（参数+Adam m/v，{result['world_size']} 分片） | 参数-only bundle |",
        f"| 该份额外占用 | {_mb(cpy['full_snapshot_bytes']):.4f} MB | "
        f"{_mb(cpy['param_only_bundle_bytes']):.4f} MB |",
        f"| 实测快照/副本体积比 | — | {cpy['measured_snapshot_to_bundle_ratio']:.2f}x（理论≈3.0x） |",
        f"| 评估期间 GC 旧版本 | 被租约阻止：{ref['gc_while_lease_active']['removed_versions']} | "
        f"立即回收：{cpy['old_version_removed']} |",
        f"| 评估结束后磁盘占用 | {ref['disk_after_release_mb']:.4f} MB | "
        f"{cpy['disk_after_gc_mb']:.4f} MB（含 bundle {cpy['bundles_bytes_mb']:.4f} MB） |",
        f"| 评估准确率 | {ref['accuracy']:.4f} | {cpy['accuracy']:.4f} |",
        f"| 两模式分数一致 | {'是' if result['scores_identical'] else '否'} | |",
        "",
        "结论：copy 模式把评估钉住的数据从 ~3x 参数体积压到 1x，且旧快照不必为评估续命；",
        "代价是一次额外的参数复制与 bundle 校验。reference 模式零复制，但 GC 被租约阻塞，",
        "磁盘预算紧张时只能等待评估结束或租约 TTL 过期。",
    ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="评估取数策略磁盘对比")
    p.add_argument("--store", required=True)
    p.add_argument("--world-size", type=int, default=4)
    p.add_argument("--hidden", type=int, default=128)
    p.add_argument("--steps", type=int, default=10)
    p.add_argument("--save-every", type=int, default=5)
    p.add_argument("--json-out", default=None)
    args = p.parse_args(argv)
    result = run_benchmark(args.store, args.world_size, args.hidden,
                           args.steps, args.save_every)
    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2, sort_keys=True)
    print(json.dumps(result, indent=2, sort_keys=True))
    print(format_table(result))


if __name__ == "__main__":
    main()
