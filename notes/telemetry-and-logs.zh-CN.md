# 日志与遥测：设置、产物、消费者与开销

Scope: SimRL 的 CLI 仿真（`python -m srl.cli.main`，即 `examples/simulate/*.sh` 背后的入口）。
内容对应当前工作区代码（分支 `refactor/instance-telemetry-split`，2026-11-05 实测）。

---

## 0. 先回答：log 和 telemetry 是一个东西吗？

不完全是。这个仓库里”log”有两种含义，管的东西也不统一：

| 名字 | 是什么 | 谁控制 | 产物 |
|---|---|---|---|
| 文本日志 | Python `logging` 的 INFO/DEBUG 行 | `log_level` | 控制台 + `run.log` |
| 遥测（telemetry） | 结构化 JSONL 事件流 | `telemetry.level` / `telemetry.exclude` | `logs/*.jsonl` + `manifest.json` |
| 图 | 从遥测派生的 PNG | 没有独立开关；`telemetry.level` 不是 `off` 就画 | `plots/*.png` |

所以：

- `telemetry.level` 控制的是**遥测**，不是文本日志。
- `log_level` 控制的是**文本日志**，和遥测无关。
- `telemetry.exclude` 是独立于 `telemetry.level` 的第二个开关，在**组装记录之前**按流名/前缀跳过，无论级别是什么。
- `telemetry.level=off` 时仍然会写 `run.log`，也仍然会在控制台打印 Consumed / Throughput / SCG / staleness 汇总；那份汇总是内存里的 `SimResult` 算出来的，不读 JSONL。`off` 时也不写 `manifest.json`。

---

## 1. 设置一览

全部在 `srl/config/defaults/simulate.yaml`，并由 `srl/config/schema.py` 的 `SimulateConfig`
约束。CLI 覆盖时，**已经在 YAML/schema 里的 key 直接写 `key=value`；不在里面的 key 要加 `+`**。

| 设置 | 默认 | 作用 | 覆盖示例 |
|---|---|---|---|
| `output_dir` | `outputs` | 本次 run 的根目录 | `output_dir=/dev/shm/run1` |
| `telemetry.level` | `standard` | 遥测级别总开关。`off` 不建 `logs/`、不写 `manifest.json`、不画图；`standard` 写 `instance/*`、`rollout_step`、`train`、`request`（生命周期行）、`gateway`、`buffer`、`reshape`、`offline`（colocate run 才有）、`agent`；`full` 在 `standard` 之上加 `instance_detail/*`、`request` 的 `park`/`hold`/`resume` 行、`route_decision` | `telemetry.level=off`、`telemetry.level=full` |
| `telemetry.exclude` | `[]` | 流名/前缀列表，在**组装记录之前**跳过，不管 `telemetry.level` 是什么 | `telemetry.exclude=[instance,rollout_step]` |
| `log_level` | `INFO` | 文本日志级别，只影响 `run.log`/控制台 | `log_level=DEBUG` |

两个容易踩的语法点：

- `telemetry.exclude` 的值是 Hydra 列表语法 `[a,b]`，不是逗号分隔字符串，整体带方括号：
  ```bash
  EXTRA_OVERRIDES="telemetry.exclude=[instance,rollout_step]"
  ```
- `telemetry.level` 和 `telemetry.exclude` 都已经声明在 `simulate.yaml` 和 schema 里（`telemetry:`
  块下的两个子键），**不要**加 `+`。

`telemetry.exclude` 的匹配规则是 `stream == prefix` 或 `stream.startswith(prefix + "/")`
（`srl/telemetry/store.py`）。因此：

- `telemetry.exclude=[instance]` 覆盖 `instance/0`、`instance/1`，**不覆盖** `instance_detail/0`。
  两者是独立抑制的，`full` 级别下要关掉 `instance_detail` 必须把它也单独写进 `exclude`。

---

## 2. 产物长什么样

一次默认 run（`bash examples/simulate/verl_aligned.sh`）的目录：

```text
<output_dir>/
├── manifest.json               # 产物清单：source/telemetry_level/streams/config/git/gated/...
├── run.log                     # 文本日志，始终写
├── logs/                       # 遥测，telemetry.level 不是 off 才建
│   ├── train.jsonl
│   ├── offline.jsonl           # 只有 colocate run 才写：每个训练 step 的 GPU 交接窗口
│   ├── request.jsonl
│   ├── rollout_step.jsonl
│   ├── gateway.jsonl
│   ├── buffer.jsonl            # 只有 policy 暴露 inventory_snapshot 时（PSRL）
│   ├── reshape.jsonl           # 只有配置了 dynamic_parallel 时
│   ├── agent.jsonl             # standard 起就写：n_in_tool/n_held/n_sessions/returns/continues/hangs
│   ├── instance/
│   │   ├── 0.jsonl             # 聚合占用
│   │   └── 1.jsonl
│   └── instance_detail/        # 只有 telemetry.level=full
│       ├── 0.jsonl
│       └── 1.jsonl
└── plots/                      # 遥测开启时自动画
    ├── instance_load.png
    ├── rollout_step.png
    ├── staleness_distribution.png
    ├── request_timeline.png
    ├── throughput.png
    ├── scg_curve.png
    └── agentic_timeline.png
```

每次 run 都 `overwrite=True` 重建 `logs/` 与 `manifest.json`。`run.log` 始终写。

### 各流的记录粒度与字段

| 流 | 一条记录代表 | 主要字段 | 何时不存在 |
|---|---|---|---|
| `instance/{id}` | 一次已提交的占用变化 | `t, instance_id, tp, num_running_reqs, num_waiting_reqs, kv_cache_usage` | `telemetry.level=off`，或 `telemetry.exclude` 含 `instance` |
| `instance_detail/{id}` | 同上的逐请求快照 | `t, instance_id, running_len, waiting_len`（每请求 `generated, target_len, ctx, prefilled, num_aborts`） | 默认不存在，除非 `telemetry.level=full` |
| `rollout_step` | 引擎的一步（prefill/decode） | `t, instance_id, phase, steps, n_prefill, n_prefill_hit, n_prefill_computed, n_decode, n_tokens, dt, saturated, saturated_steps` | `telemetry.exclude` 含 `rollout_step` |
| `request` | 一次请求生命周期事件 | `t, event, rid, group_id, instance_id, prompt_len, target_len, generated, ctx, v_traj/v_min/v_max, staleness_true/reported, num_preemptions, num_aborts, num_reroutes, reprefill_tokens, prefix_hit_tokens, drop_reason, retry` | `telemetry.exclude` 含 `request` |
| `train` | 一次训练 step | `t, start, end, dt, version, n_groups, group_size, n_reqs, total_tokens, train_time, recompute_time, sync_time, peak_memory_bytes, tp/pp/dp/cp, micro_batch_size, schedule, activation_recompute, n_inflight/n_ready/n_pending/n_dropped_step` | `telemetry.exclude` 含 `train` |
| `offline` | 一次 colocated 训练 step，从抢占 GPU 到发布归还 | `t, start, end, version, rollout_to_train_time, train_to_rollout_time, n_interrupted, reprefill_tokens` | 非 colocate run 不写 |
| `gateway` | 路由队列深度采样 | `t, queue_len, queue_by_version, n_routed, n_reroutes, n_cross_instance_reroutes, running_request_num` | 没有 router 时不会写 |
| `buffer` | PSRL 库存快照 | `t, train_version, rollout_version, buffers[{buffer_id, ready_num_entries, n_occupied, n_reserved, reserved_group_ids}]` | policy 不暴露 `inventory_snapshot` 时（如 verl） |
| `reshape` | 动态并行舰队的一次重构 | `t, from_awake, to_awake, from_shape, to_shape, slots_slept, slots_woken, n_aborted, reprefill_tokens` | 未配置 `dynamic_parallel` 时 |
| `agent` | agent proxy 状态变化 | `t, n_in_tool, n_held, n_sessions, returns, continues, hangs`。仿真侧全部字段都真实；真实 psrl 转换只有 `--include-agentic-turns` 时才写，且 `n_held/n_sessions/continues/hangs` 恒为 `null`（真实侧区分不出 tool 等待和 scheduler 扣留） | `telemetry.level=off`，或没有 agent proxy 的 run（真实 verl 转换永远没有） |

`request` 流的 `event` 取值：`admit`、`enqueue`、`complete`、`consume`、`drop`，
以及 `telemetry.level=full` 时的 `park`/`resume`/`hold`。

---

## 3. 不同设置产出什么（含示例）

### 3.1 默认：聚合遥测 + 全部图

```bash
bash examples/simulate/verl_aligned.sh
```

- 产物：55 MB 日志（`instance` 19 MB + `rollout_step` 32 MB + `request` 5.2 MB + 其他几 KB）
  和 7 张图，外加 `manifest.json`。
- 控制台汇总照常打印。
- 适用：日常跑一次、看 instance load / throughput / SCG。

### 3.2 完全关闭遥测：只留文本日志

```bash
EXTRA_OVERRIDES="telemetry.level=off" bash examples/simulate/verl_aligned.sh
```

- 产物：只有 `run.log`；没有 `logs/`、没有 `manifest.json`、没有 `plots/`。
- 控制台汇总仍然有（Consumed / Dropped / Throughput / staleness / SCG）。
- 适用：只关心数值结果的 sweep、回归对比、CI。

### 3.3 开逐请求明细：诊断 phase 时必须

```bash
EXTRA_OVERRIDES="telemetry.level=full" bash examples/simulate/verl_aligned.sh
```

- 产物：默认的 55 MB 之外再加 `logs/instance_detail/{0,1}.jsonl`、`request` 流里的
  `park`/`resume`/`hold` 行和 `route_decision` 流，合计约 2.2 GB。
- 适用：`srl/diagnosis/timeline.py` 的逐请求 phase 重建、`scripts/analysis/stall_attribution.py`、
  `examples/analysis/diff_backends.py` 的逐请求后端对比。
- 注意：不写这个流时，`request_phases()` 会显式抛错并提示 `telemetry.level=full`。

### 3.4 只排除大流：保留 request/train/gateway

```bash
EXTRA_OVERRIDES="telemetry.exclude=[instance,rollout_step]" bash examples/simulate/verl_aligned.sh
```

- 产物：只剩 `request`（5.2 MB）、`train`、`gateway`，合计约 5.3 MB。
- 图仍会画，但依赖被排除流的图会退化/占位（例如 `instance_load` 没有 instance 数据）。
- 适用：批量 sweep 里只要 staleness / throughput / 请求级统计。

单独排除某一个：

```bash
EXTRA_OVERRIDES="telemetry.exclude=[instance]"        # 省 19 MB
EXTRA_OVERRIDES="telemetry.exclude=[rollout_step]"    # 省 32 MB
```

### 3.5 Agent 流与 agentic 的 tool-call 等待

`telemetry.level=standard`（默认）起就会写 `agent.jsonl`：`n_in_tool`/`n_held`/`n_sessions`/
`returns`/`continues`/`hangs` 的汇总，一条代表一次状态变化。`instance_load.png` 现在只要有这条
流就会自动多画一行：`n_in_tool` 总是画，`n_held` 只有数据源填了才画（真实 psrl 转换时恒为
`null`，不画这条线）。

`request` 流里逐个 `park`/`resume`/`hold` 事件、以及 `agentic_timeline.png` 的内容，仍然要开满
级别：

```bash
EXTRA_OVERRIDES="telemetry.level=full" bash examples/simulate/verl_aligned.sh
```

- 在 `request` 流里多出 `park`/`resume`（session scheduler 扣住会话时还有 `hold`）事件；
  `agentic_timeline.png` 才有内容。
- `standard` 级别只有汇总的 `agent` 流，没有逐事件的 `park`/`resume`/`hold` 行。

### 3.6 从已有日志重新画图（不重跑仿真）

```bash
python -m srl.cli.plot outputs/simulate/verl_aligned
python -m srl.cli.plot outputs/simulate/verl_aligned --only instance_load
```

`--only` 可选：`instance_load`、`rollout_step`、`staleness_distribution`、
`request_timeline`、`throughput`、`scg_curve`、`agentic_timeline`。

### 3.7 仿真 vs 真实 run 对比

```bash
python -m srl.cli.compare outputs/simulate/verl_aligned <converted_real_run_dir>
```

`real` 一侧必须是已经转换成同一套流 schema 的真实 run 目录（`srl-psrl-plot` /
`srl-verl-plot` 做的就是这件事，转换器在 `srl/telemetry/psrl_log.py`、
`srl/telemetry/verl_log.py`，两者现在也各写一份 `manifest.json`，
`telemetry_level: null`、`origin` 指向原始日志目录）。真实 run 只写聚合 `instance/*`，没有
`instance_detail/*`，所以逐请求 phase 诊断只在仿真侧可用。

---

## 4. 这些产物被谁读取

| 消费者 | 读什么 | 用途 |
|---|---|---|
| `srl/visualizer/plots.py`（`srl-plot`） | `instance/*`、`train`、`offline`、`gateway`、`reshape`、`rollout_step`、`request`、`agent` | 7 张图 |
| `srl/cli/compare.py`（`srl-compare`） | `train`、`instance/*` | 量化 sim-vs-real 的训练/占用/KV/空转差异 |
| `srl/diagnosis/timeline.py` | `instance_detail/*`、`request`、`train` | 逐请求 phase 重建（无 detail 则报错） |
| `srl/diagnosis/staleness.py` | `request`、`train` | staleness 分布、消费集一致性 |
| `srl/diagnosis/fleet.py` | `rollout_step`、`request`、`gateway`、`buffer` | 空闲窗口、实例不均衡 |
| `srl/diagnosis/critical_path.py` | `request`、`train` | 每步是谁卡住了关键路径 |
| `srl/visualizer/diagnosis.py` | 上述 diagnosis 结果 + `buffer` | 诊断图 |
| `scripts/analysis/stall_attribution.py` | `instance_detail/*` | 把 span 归因到 running/waiting/absent |
| `examples/analysis/diff_backends.py` | 全部流（默认含 detail） | C++ 与 native 后端逐行对拍 |
| `workflow/analysis/scripts/diagnose.py` | 经 `request_phases` 读 detail | 分析工作流的 rerun→diagnose |
| `workflow/analysis/scripts/rerun.py` | 重跑时按 driver 配置写流 | 复现 sweep 某一行并 gate 一致性 |
| `tests/` | 各流 | 遥测契约测试 |

各图具体依赖：

| 图 | 依赖的流 |
|---|---|
| `instance_load.png` | `instance/*` + `train` + `offline`（colocate 时画覆盖）+ `gateway` + `reshape` + `agent`（有这条流才多画一行） |
| `rollout_step.png` | `rollout_step` + `train` |
| `staleness_distribution.png` | `request`（`consume`） |
| `request_timeline.png` | `request`（`consume`） |
| `throughput.png` | `request`（`consume`） |
| `scg_curve.png` | `request`（`consume`） |
| `agentic_timeline.png` | `request`（`park`/`resume`，需要 `telemetry.level=full`）+ `instance/*` + `train` |

---

## 5. 开销实测

环境：本机，`examples/simulate/verl_aligned.sh`（verl_v1/drop，batch 32 × group 8，
2 instances，5 个 version，Consumed 1280 / Dropped 1024，模拟跨度 6414.7 s）。
输出目录在 `/dev/shm`，单次采样，共享节点上 run-to-run 大约 ±5%。这组数字是在遥测开关从四个
独立布尔值改成 `telemetry.level`/`telemetry.exclude` 之前量的，但两次改名之间没有换底层机制，
数量级仍然成立；下表按新名字转写：

| 配置 | wall | 日志体积 | 说明 |
|---|---:|---:|---|
| `telemetry.level=off` | **10.80 s** | 0 | 纯仿真 + 文本日志 |
| `telemetry.exclude=[instance,rollout_step]` | 13.46 s | 5.3 MB | 剩 request/train/gateway |
| `telemetry.exclude=[instance]` | 14.19 s | 37 MB | 剩 rollout_step 等 |
| `telemetry.exclude=[rollout_step]` | 14.19 s | 24 MB | 剩 instance 等 |
| 默认（`standard`） | **17.7–18.5 s** | 55 MB | 全部聚合流 + 7 张图 |
| `telemetry.level=full` | **118.84 s** | 2.2 GB | 逐请求明细 |

默认各流体积：`instance/` 19 MB、`rollout_step` 32 MB、`request` 5.2 MB、
`gateway` 8 KB、`train` 4 KB。

### 拆分前后的对比

在 2026-11-05 的拆分之前，`instance/*` 每条记录都带逐请求的
`running_len`/`waiting_len`（16.3 KB/条，139k 条），同样的 workload：

| | 拆分前 | 拆分后默认 | 拆分后开 detail |
|---|---:|---:|---:|
| wall | 159–212 s | **17.7 s** | 118.8 s |
| 日志 | 2.2 GB | 55 MB | 2.2 GB |
| 峰值 RSS（整次 run） | 9.0 GB（绘图阶段） | ~0.5 GB | GB 级 |

拆分前慢的原因是 Python 侧逐事件重建并序列化整支舰队的快照：`py-spy` 采样里
`_to_jsonable` 47%、`_req_len_snapshot` 15%、`json` `iterencode` 12%，
真正的 `speculate/commit/peek` 只有约 5%。共享盘 I/O 只占约 20%。

### 读图/诊断的开销

- 7 张图在仿真结束后从日志重新解析数据，默认 55 MB 时约 1–2 s。
- 拆分前 2.2 GB 的单实例日志用 `list(store.iter(...))` 整体载入，单独画一张
  `instance_load` 就要 24.6 s / 8.9 GB；拆分后默认体积下不再是问题。
- `request_phases()` 现在用 `itertools.pairwise` 流式读 `instance_detail/*`，峰值内存与文件大小无关；但 detail 本身是 2.2 GB，解析仍需要时间。

### 选择建议

| 目的 | 建议 |
|---|---|
| 只要数值结果 / sweep / 回归 | `telemetry.level=off` |
| 要看 instance load、throughput、staleness | 默认（`standard`，55 MB / ~18 s） |
| 只要 request 级统计，不要逐事件流 | `telemetry.exclude=[instance,rollout_step]`（5 MB / ~13 s） |
| 要做逐请求 phase 诊断 / stall attribution / 后端对拍 | `telemetry.level=full`（2.2 GB / ~119 s），用完即删 |

---

## 6. 常见坑

1. **`telemetry.exclude=[instance]` 不会顺带关掉 `instance_detail`。** 两个流独立抑制；要关
   detail 必须单独把 `instance_detail` 也写进 `exclude`，或让 `telemetry.level` 保持
   `standard`（不升到 `full`）。
2. **`telemetry.exclude` 是列表语法。** `telemetry.exclude=[a,b]`，不是逗号分隔字符串。
3. **`telemetry.level=full` 不能写成 `+telemetry.level=full`。** 它已经在
   `simulate.yaml` 和 schema 里；加 `+` 会报重复 key。`telemetry.exclude` 同理。
4. **`telemetry.level=off` 不会画图。** 想事后画图必须重跑一次带遥测的（`standard` 或
   `full`），或直接用默认配置。
5. **旧日志不能做 phase 诊断。** 拆分前的 `instance/*` 里带着 `running_len`，新代码不读它，
   `request_phases()` 会报错要求重跑并开 `telemetry.level=full`。
6. **真实 run 没有逐请求明细。** `srl/telemetry/psrl_log.py` 和 `verl_log.py` 只写聚合
   `instance/*`（`manifest.json` 里 `telemetry_level` 恒为 `null`），所以 sim-vs-real 对比和
   phase 诊断能做的事情不对称。
7. **`agentic_timeline` 默认是占位图。** 没有 `telemetry.level=full` 就没有逐事件的
   `park`/`resume` 行，图会显示 "No agentic turn telemetry"。`standard` 级别的 `agent` 流只给
   `instance_load.png` 多画一行汇总，不够驱动 `agentic_timeline.png`。
8. **共享盘配额。** 默认 55 MB 还好，`full` 一次 2.2 GB；批量跑之前先确认
   `output_dir` 所在盘的空间，或放 `/dev/shm`。
9. **`log_level` 调 DEBUG 会让 `run.log` 变大，但不影响 JSONL 和性能。**
10. **每条记录写完就 flush。** 这是为了崩溃时保留尾部数据；吞吐主要花在记录组装和 JSON
    序列化上，不是 flush 本身。

---

## 7. 相关文件

- 开关定义：`srl/config/defaults/simulate.yaml`、`srl/config/schema.py`、`srl/simulator/config.py`
- 级别表：`srl/telemetry/levels.py`（`telemetry.level` 写哪些流）
- 写入器：`srl/telemetry/writer.py`（`SimTelemetry`）
- 存储：`srl/telemetry/store.py`（`JsonlStore`）
- 产物清单：`srl/telemetry/manifest.py`（`write_manifest`/`read_manifest`，`<dir>/manifest.json`）
- 入口：`srl/cli/main.py`
- 画图：`srl/visualizer/plots.py`、`srl/cli/plot.py`
- 对比：`srl/cli/compare.py`
- 诊断：`srl/diagnosis/`
- 真实 run 转换：`srl/telemetry/psrl_log.py`、`srl/telemetry/verl_log.py`
- 文档：`docs/pipeline/simulation/outputs.md`、`docs/reference/configuration.md`、
  `docs/reference/schemas.md`
