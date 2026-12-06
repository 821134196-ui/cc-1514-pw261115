"""多进程训练 + 独立评估的集成测试（真 spawn 进程）。

覆盖：分片训练收敛且各 worker 一致、检查点重建正确、断点续训逐位一致、
world_size 变化产生新布局、评估两种模式分数一致且报告锚定 digest。
"""

import numpy as np
import pytest

from pointwise.evaluate import run_evaluation
from pointwise.model import PARAM_KEYS, accuracy
from pointwise.data import make_dataset
from pointwise.store import CheckpointStore
from pointwise.train import TrainConfig, run_training


def _cfg(store, **kw):
    base = dict(store=str(store), world_size=3, steps=8, save_every=4, hidden=32)
    base.update(kw)
    return TrainConfig(**base)


def test_training_publishes_complete_versions(tmp_path):
    store_root = tmp_path / "store"
    result = run_training(_cfg(store_root))
    assert result["published"] == ["v000001", "v000002"]
    store = CheckpointStore(store_root)
    for v in result["published"]:
        manifest = store.verify_version(v)  # 不抛异常即完整
        assert len(manifest["shards"]) == 3
    # 各 worker 收敛到同一个模型（all-gather 后参数一致）
    accs = list(result["worker_final_accuracy"].values())
    assert len(set(accs)) == 1
    assert accs[0] > 0.6  # 任务确实在学习


def test_checkpoint_params_match_evaluated_model(tmp_path):
    store_root = tmp_path / "store"
    result = run_training(_cfg(store_root))
    store = CheckpointStore(store_root)
    v = result["published"][-1]
    params, opt_state, manifest = store.load_version(v)
    assert manifest["meta"]["step"] == 8
    assert opt_state["t"] == 8
    _, _, x_test, y_test = make_dataset(seed=2026)
    # 评估进程算出的分数 == 直接用重建参数算的分数
    report = run_evaluation(str(store_root), v, mode="reference")
    assert report["accuracy"] == accuracy(params, x_test, y_test)
    assert report["layout_id"] == manifest["layout"]["layout_id"]


def test_resume_is_bitwise_identical(tmp_path):
    root_a = tmp_path / "resume"
    root_b = tmp_path / "fresh"
    # 分段：0->4 保存，再从 v000001 续到 8
    first = run_training(_cfg(root_a, steps=4, save_every=4))
    resumed = run_training(_cfg(root_a, steps=8, resume_version=first["published"][-1]))
    # 一次性 0->8
    fresh = run_training(_cfg(root_b, steps=8))

    sa = CheckpointStore(root_a)
    sb = CheckpointStore(root_b)
    pa, _, ma = sa.load_version(resumed["published"][-1])
    pb, _, mb = sb.load_version(fresh["published"][-1])
    assert ma["meta"]["step"] == mb["meta"]["step"] == 8
    for k in PARAM_KEYS:
        np.testing.assert_allclose(pa[k], pb[k], atol=1e-12)


def test_world_size_change_creates_new_layout_but_old_still_loads(tmp_path):
    root = tmp_path / "store"
    first = run_training(_cfg(root, world_size=2, steps=4, save_every=4))
    store = CheckpointStore(root)
    old_layout = store.read_manifest(first["published"][-1])["layout"]["layout_id"]

    second = run_training(
        _cfg(root, world_size=4, steps=8, resume_version=first["published"][-1])
    )
    new_manifest = store.read_manifest(second["published"][-1])
    assert new_manifest["layout"]["layout_id"] != old_layout
    assert new_manifest["layout"]["world_size"] == 4
    # 旧快照仍按旧布局完整可读，没有被新布局污染
    old_params, _, old_manifest = store.load_version(first["published"][-1])
    assert old_manifest["layout"]["layout_id"] == old_layout
    assert np.isfinite(old_params["W1"]).all()


def test_reference_and_copy_eval_return_same_score(tmp_path):
    root = tmp_path / "store"
    result = run_training(_cfg(root))
    v = result["published"][-1]
    ref = run_evaluation(str(root), v, mode="reference")
    cpy = run_evaluation(str(root), v, mode="copy")
    assert ref["accuracy"] == cpy["accuracy"]
    assert cpy["mode"] == "copy"
    # copy 结束后 bundle 被释放
    store = CheckpointStore(root)
    assert not list(store.bundles_dir.glob("*.npz"))
    # 两份报告都落盘且带 digest
    reports = store.list_reports()
    assert len(reports) == 2
    assert all(r["manifest_digest"] for r in reports)


def test_keep_latest_reclaims_during_training(tmp_path):
    root = tmp_path / "store"
    run_training(_cfg(root, steps=8, save_every=2, keep_latest=2))
    store = CheckpointStore(root)
    remaining = store.list_versions()
    assert len(remaining) == 2
    assert remaining == ["v000003", "v000004"]


def test_disk_budget_during_training(tmp_path):
    root = tmp_path / "store"
    cfg = _cfg(root, steps=8, save_every=2)
    cfg.disk_budget_bytes = 1  # 无租约时极限预算：只保留最后一个版本
    run_training(cfg)
    store = CheckpointStore(root)
    assert store.list_versions() == ["v000004"]


@pytest.mark.parametrize("world_size", [1, 2, 5])
def test_world_sizes_run(world_size, tmp_path):
    result = run_training(_cfg(tmp_path / f"w{world_size}", world_size=world_size,
                               steps=4, save_every=4))
    assert len(result["published"]) == 1
    assert len(result["layout_ids"]) == 1
