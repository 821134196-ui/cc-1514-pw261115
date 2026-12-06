# pointwise：本地多进程训练 + 独立评估的检查点生命周期

一个自包含实现（numpy + 标准库，无重型框架依赖），演示分布式训练中检查点从
**发布 → 评估引用 → 回收**的完整生命周期，重点解决四件事：

1. 训练检查点含**参数 + 优化器状态（Adam m/v）+ RNG 流**，按 worker 分片；
   独立评估只需要参数，却可能长期占着一个已被淘汰的旧快照。
2. worker 数变化会落一份**新布局（layout）**，评估绝不允许把不同布局的分片拼起来。
3. 发布、评估引用（租约 + 心跳）与垃圾回收的完整协议，含磁盘预算。
4. 在磁盘预算紧张、评估被 `SIGKILL`、训练重启三者叠加时，保证**被报告的每个分数
   都对应一个完整且校验通过的版本**。

## 目录结构

```
pointwise/
  model.py      两层 MLP：前向、交叉熵反向、准确率
  data.py       固定种子的可学习合成数据集
  optim.py      AdamW，状态 (m, v, t) 随分片保存/迁移
  layout.py     分片布局：world_size 决定 layout_id，确定性、可复算
  store.py      版本化存储：原子发布、完整性校验、租约、GC、磁盘预算、评估 bundle
  train.py      真 multiprocessing(spawn) 多 worker 训练驱动，支持断点续训
  evaluate.py   独立评估进程：reference / copy 两种取数模式
  benchmark.py  复制参数-only vs 保留整份旧快照的磁盘对比
scripts/
  demo_e2e.py   一条命令跑通全生命周期 + 故障注入 + 审计
tests/          41 个 pytest 用例（单元 / 集成 / 故障注入）
```

## 核心设计与不变量

### 1. 布局（layout）是 world_size 的确定性函数

- `build_layout(shapes, world_size)` 把每个参数张量（及 Adam 的 m/v）映射到 rank；
  一维张量整块指派，二维大张量沿第 0 轴切分，LPT 贪心均衡负载。
- 布局内容做 SHA-256 得到 `layout_id`。**world_size 一变，layout_id 必变**；
  同样输入永远得到同一 id。
- 每个分片 `.npz` 内嵌自己的 `layout_id` 与 `rank`。加载时逐分片与 manifest 核对，
  任何一个分片来自别的布局，直接抛 `LayoutMismatchError`——不同布局物理上拼不起来。

### 2. 发布是两段式原子操作

- 所有 worker 的分片先写进 `versions/.staging-vXXXXXX/`，逐文件 fsync；
- 写 manifest（含每个分片的字节级 SHA-256 与 manifest 自身摘要），最后一次
  `os.replace` 把整个目录原子改名成正式版本。读者永远看不到半版本。
- 发布失败清空暂存目录，不留“看起来像版本”的残骸。
- 版本号由持久化计数器分配，**全局单调递增、永不复用**——即使旧版本已被 GC 删除，
  也不会重新分配同名版本去覆盖历史、使旧报告的摘要失效。

### 3. 完整性校验是汇报的前置条件

`verify_version` 检查四层：

1. manifest 自摘要（防半写 / 篡改）；
2. 分片集合与 manifest 声明一致（防缺片）；
3. 每个分片字节 SHA-256（防损坏 / 被替换）；
4. 分片内嵌 `layout_id` 与 `rank`（防跨布局拼装）。

评估在**开始前**和**汇报前**各校验一次；报告落盘时再核对磁盘版本摘要。
任何一环不过，评估失败且不产生报告，而不是报出一个不可信的分数。

### 4. 评估引用：租约 + 心跳；两种取数模式

| 模式 | 钉住的数据 | 对 GC 的影响 | 额外成本 |
| --- | --- | --- | --- |
| `reference` | 整个旧快照目录（参数 + Adam m/v，多分片） | 租约活跃期间版本受保护，不能删 | 零复制 |
| `copy` | 参数-only 的独立 bundle（自带 layout_id + 摘要） | 原快照可**立即**回收，bundle 独立存活 | 一次参数复制 |

- 租约登记在 `leases.json`（flock 保护、原子替换），评估进程周期性发心跳。
- 评估被 `kill -9` 时没有机会清理：TTL 内租约仍保护数据，TTL 过后租约失效，
  版本 / bundle 被 GC 回收。被杀的评估不会留下报告（报告只在成功后原子落盘）。
- 只有 `reference` 租约保护版本目录；`copy` 租约保护的是 bundle。

### 5. 垃圾回收与磁盘预算

- `keep_latest`：保留最新 N 个版本；
- `disk_budget_bytes`：从最旧的可删版本开始，**删一个就重新计占用**，回到预算内
  立即停止，避免过度回收；
- 活跃 `reference` 租约保护的版本绝不删除；预算仍超用时返回
  `budget_exceeded=True` 而不是强删正在被评估的数据；
- 版本被删除时，其历史报告与 bundle 联动清理——**磁盘上每份现存报告都能对应到
  一个完整存活版本**。

### 6. 断点续训的逐位一致性

检查点不仅存参数和优化器状态，还存每个 worker 的 **RNG bit_generator 状态**。
重启后还原采样流，续训从相同 minibatch 序列继续。测试验证：分段训练
（0→4 保存、再续到 8）与一次性训练（0→8）的最终参数在 `1e-12` 容差内逐位相等。

## 实测：复制 vs 保留整份快照

```
.venv/bin/python -m pointwise.benchmark --store /tmp/pw-bench \
    --world-size 4 --hidden 256 --steps 6 --save-every 3
```

| 指标 | reference：保留整份旧快照 | copy：仅复制参数 |
| --- | --- | --- |
| 评估期间钉住的数据 | 整个旧快照（参数+Adam m/v，4 分片） | 参数-only bundle |
| 该份额外占用 | 0.1346 MB | 0.0428 MB |
| 实测快照 / 副本体积比 | — | **3.15x**（理论 ≈ 3.0x） |
| 评估期间 GC 旧版本 | 被租约阻止 | 立即回收 |
| 评估准确率 | 0.6602 | 0.6602（完全一致） |

结论：copy 把评估钉住的数据从约 3 倍参数体积压到 1 倍，且旧快照不必为评估续命；
代价是一次额外复制与校验。reference 零复制，但磁盘紧张时 GC 只能等评估结束或
租约 TTL 过期。

## 使用方式

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt

# 多进程训练（每 10 步存一个检查点，只保留最新 2 个）
.venv/bin/python -m pointwise.train --store /tmp/pw --world-size 4 \
    --steps 40 --save-every 10 --keep-latest 2

# 从某版本断点续训（worker 数变化会自动产生新 layout）
.venv/bin/python -m pointwise.train --store /tmp/pw --world-size 2 \
    --steps 80 --resume v000003

# 独立评估
.venv/bin/python -m pointwise.evaluate --store /tmp/pw --version v000003 --mode reference
.venv/bin/python -m pointwise.evaluate --store /tmp/pw --version v000003 --mode copy

# 端到端演示（含 SIGKILL 故障注入与可信分数审计）
.venv/bin/python scripts/demo_e2e.py --root /tmp/pw-demo

# 全部测试
.venv/bin/python -m pytest tests/ -q
```

租约 TTL 默认 300 秒，可用环境变量 `POINTWISE_LEASE_TTL` 调小（测试 / 演示用 1 秒）。

## 存储布局

```
root/
  version_counter.json     单调版本号计数器
  lock                     flock 互斥
  leases.json              租约登记表
  versions/
    v000003/
      manifest.json        布局、分片清单、字节摘要、自摘要、训练 meta（含 RNG 状态）
      shard-0.npz ...      每 worker 一个分片，内嵌 layout_id 与 rank
  eval-bundles/
    bundle-<lease>.npz     copy 模式的参数-only 自描述副本
  reports/
    v000003-<lease>.json   评估报告（仅成功且校验通过后原子落盘）
```
