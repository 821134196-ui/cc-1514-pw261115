"""版本化检查点存储：原子发布、租约引用、垃圾回收、磁盘预算、评估取数。

目录结构::

    root/
      versions/v000001/
        manifest.json            布局/分片/摘要（含自身 digest，防半写、防篡改）
        shard-0.npz ... shard-W  每个 worker 一个分片，内嵌 layout_id
      eval-bundles/
        v000001-<lease>.npz      copy 模式：只含参数的评估副本
      reports/
        v000001-<lease>.json     评估报告（仅成功且校验通过后原子落盘）
      leases.json                租约登记表（flock 保护，原子替换）
      lock                       进程互斥锁

关键不变量：

* 发布是两段式的：先写暂存目录，全部 fsync 后再原子 rename，读者永远看不到半版本；
* 每个分片内嵌 layout_id，加载时与 manifest 逐一核对，不同布局的分片拼不起来；
* 评估靠**租约 + 心跳**引用快照，进程被杀则租约到期，GC 即可回收；
* 报告里带版本 digest，汇报前重新核对磁盘上的字节，分数只可能属于完整版本。
"""

from __future__ import annotations

import contextlib
import fcntl
import hashlib
import json
import os
import time
import uuid
from pathlib import Path

import numpy as np

from .layout import PARAM_ENTRIES, Layout, LayoutMismatchError

MANIFEST_NAME = "manifest.json"
LEASES_NAME = "leases.json"
LOCK_NAME = "lock"
VERSIONS_DIR = "versions"
BUNDLES_DIR = "eval-bundles"
REPORTS_DIR = "reports"
COUNTER_NAME = "version_counter.json"
STAGING_PREFIX = ".staging-"
# 测试可用环境变量调短租约 TTL；默认 5 分钟无心跳即视为评估进程已死。
DEFAULT_LEASE_TTL = float(os.environ.get("POINTWISE_LEASE_TTL", "300"))


def _sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _atomic_write_text(path: Path, text: str) -> None:
    """tmp 文件 + fsync + 同目录 rename，保证读者要么看到旧文件要么看到新文件。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp-{os.getpid()}-{uuid.uuid4().hex[:8]}")
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    _fsync_dir(path.parent)


def _fsync_dir(path: Path) -> None:
    with contextlib.suppress(OSError):
        fd = os.open(path, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)


def _digest_manifest(payload: dict) -> str:
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    return _sha256_bytes(canonical)


class CheckpointStore:
    def __init__(self, root: str | os.PathLike, lease_ttl: float | None = None) -> None:
        self.root = Path(root)
        self.versions_dir = self.root / VERSIONS_DIR
        self.bundles_dir = self.root / BUNDLES_DIR
        self.reports_dir = self.root / REPORTS_DIR
        self.lock_path = self.root / LOCK_NAME
        self.leases_path = self.root / LEASES_NAME
        for d in (self.root, self.versions_dir, self.bundles_dir, self.reports_dir):
            d.mkdir(parents=True, exist_ok=True)
        self.lease_ttl = DEFAULT_LEASE_TTL if lease_ttl is None else lease_ttl

    # ------------------------------------------------------------------ 锁
    @contextlib.contextmanager
    def _locked(self):
        self.root.mkdir(parents=True, exist_ok=True)
        with open(self.lock_path, "w") as lock_f:
            fcntl.flock(lock_f.fileno(), fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(lock_f.fileno(), fcntl.LOCK_UN)

    # ------------------------------------------------------------ 租约登记
    def _read_leases(self) -> dict:
        if not self.leases_path.exists():
            return {}
        with open(self.leases_path, encoding="utf-8") as f:
            return json.load(f)

    def _write_leases(self, leases: dict) -> None:
        _atomic_write_text(self.leases_path, json.dumps(leases, indent=2, sort_keys=True))

    def _is_active(self, rec: dict, now: float | None = None) -> bool:
        now = time.time() if now is None else now
        return float(rec["last_heartbeat"]) + self.lease_ttl > now

    def active_leases(self) -> dict[str, dict]:
        """返回仍有效的租约（自动过滤过期记录，不修改登记表）。"""
        now = time.time()
        return {lid: rec for lid, rec in self._read_leases().items() if self._is_active(rec, now)}

    # ------------------------------------------------------------ 版本列举
    def list_versions(self) -> list[str]:
        return sorted(p.name for p in self.versions_dir.iterdir()
                      if p.is_dir() and p.name.startswith("v"))

    def version_path(self, version: str) -> Path:
        return self.versions_dir / version

    def manifest_path(self, version: str) -> Path:
        return self.version_path(version) / MANIFEST_NAME

    def read_manifest(self, version: str) -> dict:
        with open(self.manifest_path(version), encoding="utf-8") as f:
            return json.load(f)

    def latest_version(self) -> str | None:
        vs = self.list_versions()
        return vs[-1] if vs else None

    # ------------------------------------------------------------ 版本号
    def _next_version_index(self) -> int:
        """分配下一个全局单调版本号。

        计数器持久化在 ``version_counter.json``；同时与磁盘上现存最大版本号
        取 max 兜底（计数器文件被误删时也不会复用已存在的版本名）。
        调用方必须已持有 ``_locked()``。
        """
        existing = [int(v[1:]) for v in self.list_versions()]
        floor = max(existing, default=0)
        counter_path = self.root / COUNTER_NAME
        stored_next = 1
        if counter_path.exists():
            with open(counter_path, encoding="utf-8") as f:
                stored_next = int(json.load(f).get("next", 1))
        next_idx = max(floor + 1, stored_next)
        _atomic_write_text(counter_path, json.dumps({"next": next_idx + 1}))
        return next_idx

    # ------------------------------------------------------------ 分片读写
    @staticmethod
    def shard_name(rank: int) -> str:
        return f"shard-{rank}.npz"

    def write_staging_shard(
        self,
        staging: Path,
        rank: int,
        layout: Layout,
        shard_data: dict[tuple[str, str], np.ndarray],
    ) -> None:
        """worker 调用：把自己负责的条目写进暂存分片，并内嵌 layout_id。"""
        arrays: dict[str, np.ndarray] = {}
        for (key, entry), arr in sorted(shard_data.items()):
            arrays[f"{key}__{entry}"] = np.ascontiguousarray(arr)
        arrays["__layout_id__"] = np.frombuffer(layout.layout_id.encode(), dtype=np.uint8)
        arrays["__rank__"] = np.array([rank], dtype=np.int64)
        tmp = staging / f".tmp-{self.shard_name(rank)}"
        np.savez(tmp, **arrays)
        os.replace(tmp, staging / self.shard_name(rank))

    def publish(
        self,
        layout: Layout,
        shard_bytes: dict[int, dict],
        meta: dict | None = None,
        keep_latest: int | None = None,
        disk_budget_bytes: int | None = None,
    ) -> str:
        """两段式原子发布一个新版本，随后按保留策略与磁盘预算回收。

        ``shard_bytes``: {rank: {(key, entry): ndarray}}。
        返回新版本号（如 ``v000003``）。
        """
        with self._locked():
            # 版本号**全局单调递增、永不复用**：即便旧版本已被 GC 删除，
            # 也不能重新分配同名版本，否则会覆盖历史目录、让旧报告的 digest 失效。
            next_idx = self._next_version_index()
            version = f"v{next_idx:06d}"
            staging = self.versions_dir / f"{STAGING_PREFIX}{version}"
            staging.mkdir(parents=True, exist_ok=True)
            try:
                shard_files = []
                shard_digests: dict[str, str] = {}
                for rank in range(layout.world_size):
                    if rank not in shard_bytes:
                        raise RuntimeError(f"missing shard for rank {rank}")
                    self.write_staging_shard(staging, rank, layout, shard_bytes[rank])
                    name = self.shard_name(rank)
                    shard_digests[name] = _sha256_bytes(
                        (staging / name).read_bytes()
                    )
                    shard_files.append(name)

                payload = {
                    "version": version,
                    "created_at": time.time(),
                    "layout": layout.to_manifest(),
                    "shards": sorted(shard_files),
                    "shard_digests": shard_digests,
                    "meta": meta or {},
                }
                payload["digest"] = _digest_manifest(payload)
                _atomic_write_text(staging / MANIFEST_NAME, json.dumps(payload, indent=2))
                _fsync_dir(staging)

                final_dir = self.version_path(version)
                os.replace(staging, final_dir)
                _fsync_dir(self.versions_dir)
            except BaseException:
                # 发布失败：清掉暂存目录，绝不留下“看起来像版本”的残骸
                with contextlib.suppress(OSError):
                    for child in staging.iterdir():
                        child.unlink()
                    staging.rmdir()
                raise

            # 刚发布的版本是本次训练的续跑锚点，即便预算超限也不能删自己
            self._gc_locked(keep_latest=keep_latest,
                            disk_budget_bytes=disk_budget_bytes,
                            protected_extra={version})
            return version

    def verify_version(self, version: str) -> dict:
        """完整性校验：manifest 自摘要、分片齐全、分片字节摘要、内嵌 layout_id。

        任何一项不过都抛异常——评估/汇报前调用，确保分数对应完整版本。
        """
        path = self.version_path(version)
        if not path.is_dir():
            raise FileNotFoundError(f"version missing: {version}")
        manifest = self.read_manifest(version)
        stored_digest = manifest.pop("digest")
        if _digest_manifest(manifest) != stored_digest:
            raise RuntimeError(f"{version}: manifest digest mismatch (torn/corrupted manifest)")
        layout = Layout.from_manifest(manifest["layout"])
        present = sorted(p.name for p in path.glob("shard-*.npz"))
        if present != sorted(manifest["shards"]):
            raise RuntimeError(
                f"{version}: shard set mismatch, manifest={manifest['shards']} disk={present}"
            )
        for name, want in manifest["shard_digests"].items():
            got = _sha256_bytes((path / name).read_bytes())
            if got != want:
                raise RuntimeError(f"{version}/{name}: byte digest mismatch")
        # 逐分片核对内嵌布局标识：不同布局的分片无法拼装
        for name in manifest["shards"]:
            with np.load(path / name) as z:
                embedded = bytes(z["__layout_id__"].tolist()).decode()
                if embedded != layout.layout_id:
                    raise LayoutMismatchError(
                        f"{version}/{name}: embedded layout {embedded} != "
                        f"manifest layout {layout.layout_id}"
                    )
        manifest["digest"] = stored_digest
        return manifest

    def load_version(self, version: str) -> tuple[dict, dict, dict]:
        """加载完整状态并重建逻辑张量，返回 (params, optim_state, manifest)。"""
        manifest = self.verify_version(version)
        layout = Layout.from_manifest(manifest["layout"])
        params: dict[str, np.ndarray] = {
            k: np.empty(tuple(shape), dtype=np.float64) for k, shape in layout.shapes.items()
        }
        m_state = {k: np.empty_like(v) for k, v in params.items()}
        v_state = {k: np.empty_like(v) for k, v in params.items()}
        holders = {"param": params, "m": m_state, "v": v_state}

        seen: set[tuple[str, str]] = set()
        for name in manifest["shards"]:
            shard_rank = int(name.removeprefix("shard-").removesuffix(".npz"))
            with np.load(self.version_path(version) / name) as z:
                embedded = bytes(z["__layout_id__"].tolist()).decode()
                if embedded != layout.layout_id:
                    raise LayoutMismatchError(
                        f"{version}/{name}: layout {embedded} != {layout.layout_id}"
                    )
                if int(z["__rank__"][0]) != shard_rank:
                    raise LayoutMismatchError(
                        f"{version}/{name}: embedded rank {int(z['__rank__'][0])} "
                        f"!= filename rank {shard_rank}"
                    )
                # 只重建本分片负责的切片，避免把别的 rank 的数据按错误偏移写入
                for sl in layout.rank_slices(shard_rank):
                    key = f"{sl.key}__{sl.entry}"
                    if key not in z.files:
                        raise LayoutMismatchError(
                            f"{version}/{name}: expected array {key} missing"
                        )
                    arr = z[key]
                    tgt = holders[sl.entry][sl.key]
                    if sl.length == -1:
                        if arr.shape != tgt.shape:
                            raise LayoutMismatchError(f"{version}: shape mismatch on {key}")
                        tgt[:] = arr
                    else:
                        if arr.shape[0] != sl.length:
                            raise LayoutMismatchError(
                                f"{version}/{key}: shard rows {arr.shape[0]} != "
                                f"layout length {sl.length}"
                            )
                        tgt[sl.offset: sl.offset + sl.length] = arr
                    seen.add((sl.key, sl.entry))
        expected_pairs = {(k, e) for k in layout.shapes for e in PARAM_ENTRIES}
        if seen != expected_pairs:
            raise LayoutMismatchError(
                f"{version}: incomplete reconstruction, missing={expected_pairs - seen}"
            )
        return params, {"t": int(manifest["meta"].get("optim_t", 0)),
                        "m": m_state, "v": v_state}, manifest

    def load_params(self, version: str) -> tuple[dict[str, np.ndarray], dict]:
        """评估用：只重建参数（不碰优化器状态），同样强制布局校验。"""
        params, _, manifest = self.load_version(version)
        return params, manifest

    # ------------------------------------------------------------ 租约生命周期
    def acquire_lease(
        self, version: str, holder: str = "evaluator", mode: str = "reference"
    ) -> str:
        """登记一份租约并返回 lease_id。版本不存在直接失败（不引用幽灵版本）。"""
        if not self.version_path(version).is_dir():
            raise FileNotFoundError(f"cannot lease missing version: {version}")
        lease_id = uuid.uuid4().hex[:12]
        now = time.time()
        with self._locked():
            leases = self._read_leases()
            leases[lease_id] = {
                "version": version,
                "holder": holder,
                "mode": mode,
                "acquired_at": now,
                "last_heartbeat": now,
                "pid": os.getpid(),
            }
            self._write_leases(leases)
        return lease_id

    def heartbeat(self, lease_id: str) -> None:
        with self._locked():
            leases = self._read_leases()
            if lease_id not in leases:
                raise KeyError(f"unknown lease {lease_id}")
            leases[lease_id]["last_heartbeat"] = time.time()
            self._write_leases(leases)

    def release_lease(self, lease_id: str) -> None:
        with self._locked():
            leases = self._read_leases()
            rec = leases.pop(lease_id, None)
            self._write_leases(leases)
        if rec is not None and rec.get("mode") == "copy":
            # copy 模式：评估结束，参数副本立即回收
            with contextlib.suppress(FileNotFoundError):
                self.bundle_path(lease_id).unlink()

    def leased_versions(self) -> set[str]:
        """受租约保护、GC 不得删除的版本。

        只有 ``reference`` 租约钉住原快照目录；``copy`` 租约钉住的是
        独立 bundle，原快照可以立即回收。
        """
        return {rec["version"] for rec in self.active_leases().values()
                if rec.get("mode", "reference") == "reference"}

    # ------------------------------------------------------------ 评估副本
    def bundle_path(self, lease_id: str) -> Path:
        return self.bundles_dir / f"bundle-{lease_id}.npz"

    def materialize_eval_bundle(self, version: str, lease_id: str) -> Path:
        """copy 模式：把**仅参数**复制成独立自描述文件（内含 layout_id 与摘要）。

        副本不再依赖原快照目录；原快照被回收也不影响进行中的评估。
        """
        params, manifest = self.load_params(version)
        layout = Layout.from_manifest(manifest["layout"])
        out = self.bundle_path(lease_id)
        arrays = {k: np.ascontiguousarray(v) for k, v in sorted(params.items())}
        arrays["__layout_id__"] = np.frombuffer(layout.layout_id.encode(), dtype=np.uint8)
        arrays["__version__"] = np.frombuffer(version.encode(), dtype=np.uint8)
        arrays["__manifest_digest__"] = np.frombuffer(
            manifest["digest"].encode(), dtype=np.uint8
        )
        # np.savez 会自动追加 .npz，先写带双后缀的 tmp，再原子替换到目标名
        tmp = out.with_name(out.name + ".tmp.npz")
        np.savez(tmp, **arrays)
        os.replace(tmp, out)
        _fsync_dir(self.bundles_dir)
        return out

    def load_eval_bundle(self, lease_id: str, expected_layout_id: str) -> dict[str, np.ndarray]:
        """读取评估副本并校验布局；副本与当前布局不符直接拒绝，绝不混用。"""
        path = self.bundle_path(lease_id)
        if not path.exists():
            raise FileNotFoundError(f"eval bundle missing: {path}")
        with np.load(path) as z:
            embedded = bytes(z["__layout_id__"].tolist()).decode()
            if embedded != expected_layout_id:
                raise LayoutMismatchError(
                    f"bundle {lease_id}: layout {embedded} != expected {expected_layout_id}"
                )
            return {k: z[k].copy() for k in z.files if not k.startswith("__")}

    # ------------------------------------------------------------ 回收
    def _remove_version(self, version: str) -> int:
        path = self.version_path(version)
        if not path.exists():
            return 0
        freed = sum(f.stat().st_size for f in path.rglob("*") if f.is_file())
        for f in sorted(path.rglob("*"), reverse=True):
            if f.is_file() or f.is_symlink():
                f.unlink()
            else:
                f.rmdir()
        path.rmdir()
        # 联动清理该版本的历史报告：reports/ 中只允许存在锚定完整版本的报告，
        # 从磁盘层面保证“每份现存报告的分数都对应一个完整版本”。
        for rp in self.reports_dir.glob(f"{version}-*.json"):
            freed += rp.stat().st_size
            rp.unlink()
        return freed

    def _remove_stale_bundles(self, now: float) -> int:
        """评估进程被杀后，copy 副本与租约一样靠 TTL 兜底回收。"""
        leases = self._read_leases()
        active = {lid for lid, rec in leases.items() if self._is_active(rec, now)}
        freed = 0
        for p in self.bundles_dir.glob("bundle-*.npz"):
            lease_id = p.stem.removeprefix("bundle-")
            if lease_id not in active:
                freed += p.stat().st_size
                p.unlink()
        return freed

    def gc(self, keep_latest: int | None = None,
           disk_budget_bytes: int | None = None) -> dict:
        """回收（加锁入口）：先按 keep_latest 淘汰旧版本，再按磁盘预算继续淘汰。

        活跃租约保护的版本与未结束的 copy 副本一律不删；预算仍超用时
        返回 ``budget_exceeded=True`` 而不是强删正在被评估的数据。
        """
        with self._locked():
            return self._gc_locked(keep_latest, disk_budget_bytes)

    def _gc_locked(self, keep_latest: int | None,
                   disk_budget_bytes: int | None,
                   protected_extra: set[str] | None = None) -> dict:
        """GC 主体。**调用方必须已持有 ``_locked()``**——flock 不随 fd 递归，
        同进程再开一个 fd 加 LOCK_EX 会把自己锁死，故发布路径直接复用本方法。
        """
        result = {"removed_versions": [], "freed_bytes": 0,
                  "budget_exceeded": False, "stale_bundles_freed": 0}
        now = time.time()
        leases = self._read_leases()
        active = {lid: rec for lid, rec in leases.items() if self._is_active(rec, now)}
        # 顺手清掉过期租约登记
        for lid in [lid for lid in leases if lid not in active]:
            del leases[lid]
        if leases != self._read_leases():
            self._write_leases(leases)
        result["stale_bundles_freed"] = self._remove_stale_bundles(now)
        result["freed_bytes"] += result["stale_bundles_freed"]

        versions = self.list_versions()
        # 仅 reference 租约保护版本目录；copy 租约保护的是 bundle
        protected = {rec["version"] for rec in active.values()
                     if rec.get("mode", "reference") == "reference"}
        if protected_extra:
            protected |= set(protected_extra)
        removable = [v for v in versions if v not in protected]

        def _usage() -> int:
            total = 0
            for base in (self.versions_dir, self.bundles_dir):
                total += sum(f.stat().st_size for f in base.rglob("*") if f.is_file())
            return total

        def _delete(v: str) -> None:
            result["freed_bytes"] += self._remove_version(v)
            result["removed_versions"].append(v)

        # 1) keep_latest 策略先淘汰
        if keep_latest is not None and len(versions) > keep_latest:
            cutoff = versions[-keep_latest:] if keep_latest > 0 else []
            for v in removable:
                if v not in cutoff:
                    _delete(v)

        # 2) 磁盘预算：从最旧的可删版本开始，**删一个就重新计占用**，
        #    一旦回到预算内立即停止，避免过度回收
        if disk_budget_bytes is not None:
            for v in self.list_versions():
                if _usage() <= disk_budget_bytes:
                    break
                if v in protected:
                    continue
                _delete(v)
            result["budget_exceeded"] = _usage() > disk_budget_bytes
        return result

    def disk_usage(self) -> dict:
        def _sz(base: Path) -> int:
            return sum(f.stat().st_size for f in base.rglob("*") if f.is_file()) if base.exists() else 0
        versions = {v: _sz(self.version_path(v)) for v in self.list_versions()}
        return {
            "total_bytes": sum(versions.values()) + _sz(self.bundles_dir),
            "versions": versions,
            "bundles_bytes": _sz(self.bundles_dir),
            "protected_versions": sorted(self.leased_versions()),
        }

    # ------------------------------------------------------------ 评估报告
    def report_path(self, version: str, lease_id: str) -> Path:
        return self.reports_dir / f"{version}-{lease_id}.json"

    def write_report(self, version: str, lease_id: str, report: dict) -> Path:
        """报告原子落盘；digest 字段必须与当前磁盘版本一致，否则拒绝汇报。"""
        manifest = self.read_manifest(version)
        if report.get("manifest_digest") != manifest["digest"]:
            raise RuntimeError(
                f"report digest does not match on-disk version {version}; "
                "refusing to report a score for a mutated/partial snapshot"
            )
        path = self.report_path(version, lease_id)
        _atomic_write_text(path, json.dumps(report, indent=2, sort_keys=True))
        return path

    def list_reports(self) -> list[dict]:
        out = []
        for p in sorted(self.reports_dir.glob("*.json")):
            with open(p, encoding="utf-8") as f:
                out.append(json.load(f))
        return out
