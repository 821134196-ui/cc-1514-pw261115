"""本地多进程训练驱动。

真 ``multiprocessing`` 进程：每个 worker 持有一份完整参数用于前向/反向，
但只**拥有并更新**自己 layout 分片内的参数；每步通过队列做梯度 all-reduce
与参数 all-gather。检查点按 worker 分片落盘，内含参数与 Adam 状态。

通信拓扑（每个 worker 独立双向通道，避免共享队列的多生产者乱序，
也避免单 pipe 缓冲写满导致的死锁）：

* 每 worker 一个**结果队列**：worker -> 驱动，该 worker 的消息严格有序；
* 每 worker 一个**命令队列**：驱动 -> worker，驱动广播即逐队列 put；
* 驱动轮询排空所有结果队列，并把提前到达的消息缓存在按 rank 分桶的
  inbox 里，任何一个 worker 的管道都不会因为没人读而写满阻塞。

支持断点续训：从指定版本恢复时按当时的 layout 重建分片归属，优化器
步数 ``t`` 一并恢复；world size 变化会自然产生新的 layout_id。
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import queue as queue_mod
import time
from dataclasses import dataclass

import numpy as np

from .data import make_dataset
from .layout import build_layout
from .model import accuracy, init_params, loss_and_grad
from .optim import AdamW
from .store import CheckpointStore, _atomic_write_text, _digest_manifest

_GATHER_TIMEOUT = 120.0
_POLL_TIMEOUT = 0.2


@dataclass
class TrainConfig:
    store: str
    steps: int = 40
    world_size: int = 4
    batch_size: int = 128
    lr: float = 0.05
    hidden: int = 32
    input_dim: int = 16
    classes: int = 4
    seed: int = 2026
    save_every: int = 10
    keep_latest: int | None = None
    disk_budget_bytes: int | None = None
    resume_version: str | None = None


def _worker(rank: int, results_q, cmd_q, cfg: TrainConfig) -> None:
    try:
        _worker_body(rank, results_q, cmd_q, cfg)
    except BaseException as exc:  # 回传，避免静默死亡导致驱动死等
        import traceback
        results_q.put(("worker-error", rank,
                       f"{type(exc).__name__}: {exc}\n{traceback.format_exc()}"))
        raise


def _worker_body(rank: int, results_q, cmd_q, cfg: TrainConfig) -> None:
    rng = np.random.default_rng(cfg.seed + 1000 + rank)
    x_train, y_train, x_test, y_test = make_dataset(
        input_dim=cfg.input_dim, hidden=cfg.hidden, classes=cfg.classes, seed=cfg.seed
    )
    n = x_train.shape[0]
    params = init_params(cfg.input_dim, cfg.hidden, cfg.classes, seed=cfg.seed)
    opt = AdamW(lr=cfg.lr)
    state = opt.init_state(params)
    start_step = 0
    resume_digest = None

    if cfg.resume_version:
        store = CheckpointStore(cfg.store)
        params, state, manifest = store.load_version(cfg.resume_version)
        start_step = int(manifest["meta"].get("step", 0))
        resume_digest = manifest["digest"]
        # 还原本 rank 的采样流，保证续训 minibatch 序列与连续训练一致
        saved_rng = manifest["meta"].get("rng_states", {}).get(str(rank))
        if saved_rng is not None:
            rng.bit_generator.state = saved_rng
        results_q.put(("ready", rank, manifest["layout"]["layout_id"]))
    else:
        results_q.put(("ready", rank, None))

    shapes = {k: v.shape for k, v in params.items()}

    for step in range(start_step, cfg.steps):
        layout = build_layout(shapes, cfg.world_size)
        owned = sorted({s.key for s in layout.rank_slices(rank) if s.entry == "param"})
        idx = rng.integers(0, n, size=cfg.batch_size)
        loss, grads = loss_and_grad(params, x_train[idx], y_train[idx], opt.weight_decay)

        # 1) 梯度 all-reduce：各 worker 平均后得到一致梯度
        results_q.put(("grads", rank, grads))
        all_grads = cmd_q.get()
        avg_grads = {k: np.zeros_like(v) for k, v in grads.items()}
        for g in all_grads:
            for k in avg_grads:
                avg_grads[k] += g[k]
        for k in avg_grads:
            avg_grads[k] /= cfg.world_size

        # 2) 各 worker 只更新自己拥有的分片
        opt.step(params, avg_grads, state, owned)

        # 3) 参数 all-gather：同步本 rank 改动的分片，拼成完整新参数
        results_q.put(("params", rank, {k: params[k].copy() for k in owned}))
        for patch in cmd_q.get():
            params.update(patch)

        if (step + 1) % cfg.save_every == 0 or step == cfg.steps - 1:
            # RNG 流也是训练态：不保存的话重启后采样序列与连续训练不一致。
            # 整个 bit_generator 状态都是纯 Python int，可直接 JSON 化，
            # 不依赖 numpy 版本的内部字段名。
            rng_state = rng.bit_generator.state
            results_q.put(("save", rank, loss,
                           _collect_shard(rank, layout, params, state),
                           {k: list(v.shape) for k, v in params.items()},
                           rng_state))
            cmd_q.get()  # ("saved", version)
            results_q.put(("saved-meta", rank, {
                "step": step + 1,
                "optim_t": state["t"],
                "world_size": cfg.world_size,
                "rank": rank,
                "train_loss": loss,
                "resume_digest": resume_digest,
            }))
            cmd_q.get()  # ("ok",)
    results_q.put(("done", rank, float(accuracy(params, x_test, y_test))))


def _collect_shard(rank: int, layout, params, opt_state) -> dict:
    holders = {"param": params, "m": opt_state["m"], "v": opt_state["v"]}
    out: dict[tuple[str, str], np.ndarray] = {}
    for sl in layout.rank_slices(rank):
        arr = holders[sl.entry][sl.key]
        out[(sl.key, sl.entry)] = (
            arr.copy() if sl.length == -1 else arr[sl.offset: sl.offset + sl.length].copy()
        )
    return out


def _gather(result_queues, inbox, world_size: int, expected_tag: str) -> list:
    """从各 worker 的独立结果队列严格收齐 world_size 条同 tag 消息。

    每个队列对单个 worker 严格 FIFO；提前到达的其它 tag 消息进 inbox 缓存，
    轮询式 get 保证所有 worker 的输出都被及时排空，不会写满管道而阻塞。
    """
    collected: dict[int, tuple] = {}
    # 先消费上一轮缓存的消息
    for rank in range(world_size):
        buf = inbox[rank]
        kept: list[tuple] = []
        for msg in buf:
            if msg[0] == "worker-error":
                raise RuntimeError(f"worker {rank} crashed:\n{msg[2]}")
            if msg[0] == expected_tag and rank not in collected:
                collected[rank] = msg
            else:
                kept.append(msg)
        inbox[rank] = kept

    deadline = time.monotonic() + _GATHER_TIMEOUT
    while len(collected) < world_size:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError(f"timed out gathering {expected_tag}")
        for rank in range(world_size):
            if rank in collected:
                continue
            try:
                msg = result_queues[rank].get(timeout=min(_POLL_TIMEOUT, remaining))
            except queue_mod.Empty:
                continue
            if msg[0] == "worker-error":
                raise RuntimeError(f"worker {rank} crashed:\n{msg[2]}")
            if msg[0] == expected_tag:
                collected[rank] = msg
            else:
                inbox[rank].append(msg)
    return [collected[r] for r in sorted(collected)]


def _broadcast(cmd_queues, payload) -> None:
    for q in cmd_queues:
        q.put(payload)


def run_training(cfg: TrainConfig) -> dict:
    """派生 worker、驱动每步通信、收集分片并原子发布检查点。"""
    store = CheckpointStore(cfg.store)
    ctx = mp.get_context("spawn")
    result_queues = [ctx.Queue() for _ in range(cfg.world_size)]
    cmd_queues = [ctx.Queue() for _ in range(cfg.world_size)]
    inbox: dict[int, list] = {r: [] for r in range(cfg.world_size)}
    procs = []
    for rank in range(cfg.world_size):
        p = ctx.Process(
            target=_worker,
            args=(rank, result_queues[rank], cmd_queues[rank], cfg),
            name=f"worker-{rank}",
        )
        p.start()
        procs.append(p)

    published: list[str] = []
    layout_ids: set[str] = set()
    worker_acc: dict[int, float] = {}
    failure: BaseException | None = None

    def gather(tag: str) -> list:
        return _gather(result_queues, inbox, cfg.world_size, tag)

    try:
        ready = gather("ready")
        resumed = {msg[2] for msg in ready if msg[2] is not None}
        if len(resumed) > 1:
            raise RuntimeError(f"workers resumed from inconsistent layouts: {resumed}")
        layout_ids.update(resumed)

        start_step = int(
            store.read_manifest(cfg.resume_version)["meta"].get("step", 0)
        ) if cfg.resume_version else 0

        step = start_step
        while step < cfg.steps:
            save_at = min(
                ((step // cfg.save_every) + 1) * cfg.save_every, cfg.steps
            )
            while step < save_at:
                grad_msgs = gather("grads")
                _broadcast(cmd_queues, [m[2] for m in grad_msgs])

                patch_msgs = gather("params")
                _broadcast(cmd_queues, [m[2] for m in patch_msgs])
                step += 1

            save_msgs = gather("save")
            shards = {m[1]: m[3] for m in save_msgs}
            losses = {m[1]: m[2] for m in save_msgs}
            rng_states = {str(m[1]): m[5] for m in save_msgs}
            # 布局必须由**完整逻辑形状**构建，不能用 rank0 分片的局部切片形状
            shape_reports = [
                tuple(sorted((k, tuple(v)) for k, v in m[4].items()))
                for m in save_msgs
            ]
            if len(set(shape_reports)) != 1:
                raise RuntimeError(f"workers disagree on parameter shapes: {shape_reports}")
            full_shapes = {k: tuple(v) for k, v in shape_reports[0]}
            layout = build_layout(full_shapes, cfg.world_size)

            # 发布前校验：每个 worker 实际写出的条目 == 布局给该 rank 的条目，形状吻合
            for m in save_msgs:
                rank = m[1]
                want = {f"{s.key}__{s.entry}": s for s in layout.rank_slices(rank)}
                got_keys = {f"{k}__{e}" for (k, e) in m[3]}
                if got_keys != set(want):
                    raise RuntimeError(
                        f"rank {rank}: shard entries {sorted(got_keys)} != "
                        f"layout {sorted(want)}"
                    )
            version = store.publish(
                layout, dict(sorted(shards.items())),
                meta={"world_size": cfg.world_size,
                      "layout_id": layout.layout_id,
                      "train_loss": float(np.mean(list(losses.values())))},
                keep_latest=cfg.keep_latest,
                disk_budget_bytes=cfg.disk_budget_bytes,
            )
            layout_ids.add(layout.layout_id)
            _broadcast(cmd_queues, ("saved", version))

            meta_msgs = gather("saved-meta")
            metas = [m[2] for m in meta_msgs]
            _patch_manifest_meta(store, version, {
                "step": max(m["step"] for m in metas),
                "optim_t": max(m["optim_t"] for m in metas),
                "world_size": cfg.world_size,
                "layout_id": layout.layout_id,
                "train_loss": float(np.mean(list(losses.values()))),
                "rng_states": rng_states,
                "resume_digest": next(
                    (m["resume_digest"] for m in metas if m["resume_digest"]), None),
            })
            _broadcast(cmd_queues, ("ok",))
            published.append(version)

        done_msgs = gather("done")
        worker_acc = {m[1]: m[2] for m in done_msgs}
    except BaseException as exc:  # 超时/协议错误：不留下孤儿进程
        failure = exc
        for p in procs:
            if p.is_alive():
                p.terminate()
    finally:
        for p in procs:
            p.join(timeout=10)
        for q in result_queues:
            q.close()
        for q in cmd_queues:
            q.close()
    if failure is not None:
        raise failure

    return {
        "published": published,
        "layout_ids": sorted(layout_ids),
        "worker_final_accuracy": worker_acc,
    }


def _patch_manifest_meta(store: CheckpointStore, version: str, meta: dict) -> None:
    """收齐 worker meta 后重写 manifest（重新计算 digest，保持自校验有效）。"""
    path = store.manifest_path(version)
    with open(path, encoding="utf-8") as f:
        manifest = json.load(f)
    manifest.pop("digest", None)
    manifest["meta"] = meta
    manifest["digest"] = _digest_manifest(manifest)
    _atomic_write_text(path, json.dumps(manifest, indent=2))


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="多进程分片训练")
    p.add_argument("--store", required=True)
    p.add_argument("--steps", type=int, default=40)
    p.add_argument("--world-size", type=int, default=4)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=0.05)
    p.add_argument("--hidden", type=int, default=32)
    p.add_argument("--save-every", type=int, default=10)
    p.add_argument("--keep-latest", type=int, default=None)
    p.add_argument("--disk-budget-mb", type=float, default=None)
    p.add_argument("--resume", default=None, help="从该版本恢复（如 v000002）")
    p.add_argument("--seed", type=int, default=2026)
    return p


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    cfg = TrainConfig(
        store=args.store, steps=args.steps, world_size=args.world_size,
        batch_size=args.batch_size, lr=args.lr, hidden=args.hidden, seed=args.seed,
        save_every=args.save_every, keep_latest=args.keep_latest,
        disk_budget_bytes=int(args.disk_budget_mb * 1024 * 1024)
        if args.disk_budget_mb is not None else None,
        resume_version=args.resume,
    )
    t0 = time.time()
    result = run_training(cfg)
    print(f"[train] published={result['published']}")
    print(f"[train] layout_ids={result['layout_ids']}")
    print(f"[train] worker final accuracy={result['worker_final_accuracy']} "
          f"elapsed={time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
