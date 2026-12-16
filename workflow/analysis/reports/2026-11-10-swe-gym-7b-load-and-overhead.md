# 报告：7B SWE-gym 基线 vs 最快臂的 instance load 与模拟器开销

对应 `workflow/validate/reports/2026-11-09-swe-gym-7b-factorial.md` 的 `kv0.60` 点。
基线 = `sticky_rnb`（1805.5 s），最快臂 = `sticky_rnb_thunder`（962.9 s，1.875x）。

## 1. 数据来源：两张图、一套开销，口径不同

| 用途 | 数据 | 仿真跨度 |
|---|---|---|
| 负载图 | 报告自己的 `logs/`（`kv0.60_sticky_rnb`、`kv0.60_sticky_rnb_thunder`） | 1805.5 / 962.9 s |
| 开销 | 2026-11-10 在当前 tree + 当前 artifact 上重跑 | 1743.5 / 896.0 s |

**必须先说清楚**：报告跑于 2026-11-09 01:38（git head `6fd9a4b`），而 rollout cost artifact
`outputs/cost/swe_agent_lm_7b/rollout_psrl_tp1.json` 的 `created_at` 是 2026-11-09T02:26Z
（本地 10:26），在报告之后。用当前 artifact 重跑，基线 span 1805.5 → 1743.5（−3.4%），
thunder 962.9 → 896.0（−7.0%），比值 1.875x → 1.946x。`srl/` 自 `6fd9a4b` 以来没有改动
psrl rollout cost、`srl/component`、`srl/simulator` 或 psrl policy；变动集中在 composed
rollout cost（本 run 用 `ROLLOUT_MODEL=psrl`，不走这条）、profiler 和 training FSDP graph。
引擎 `.so` md5 与报告一致（`a9d0e1ab…`）。所以：
**负载图是报告那一刻的运行，开销数字是今天的运行，两者不能混着引用 span。**

好的一面是：在今天的 artifact 上，detailed 和 coarse 两种日志模式的
**span / consumed / throughput 逐位相同**（1743.53 / 512 / 4557.2，896.0 / 512 / 8868.2），
所以下文的 wall-clock 对比不是"两种不同的仿真"。

## 2. Instance load 对比

图：

- `/apdcephfs_zwfy/share_303760348/lhy/SimRL/outputs/analysis/instance_load_compare/instance_load_compare.png`
- `/apdcephfs_zwfy/share_303760348/lhy/SimRL/outputs/analysis/instance_load_compare/fleet_load_compare.png`

左列基线、右列 thunder，每列 8 个实例；橙线 = total（running + waiting），绿线 = running，
浅蓝填充 = KV 利用率（右轴，0–1），橙色带 = 训练窗口，虚线 = 每实例 64 的并发上限。

| 指标（时间加权，均值 over 8 实例） | 基线 `sticky_rnb` | `sticky_rnb_thunder` |
|---|---:|---:|
| span | 1805.5 s | 962.9 s |
| 每实例 running 均值 | 19.4 | 8.3 |
| 每实例 KV 均值 | 48.7% | 18.4% |
| 每实例 KV ≥ 90% 的 span 占比 | **43.9%** | **3.9%** |
| fleet running 均值 | 155.0 | 66.3 |
| fleet running 峰值 | 512 | 512 |
| 8 实例中 KV 长期贴顶的个数（≥90% 时间 > 20%） | 6 | 0 |

读数：

1. **基线不是"忙"，是"卡在 KV 顶上"。** 8 个实例里有 6 个在 36%–71% 的 span 内 KV ≥ 0.9，
   实例 0/3/4/6/7 的曲线是一整块浅蓝贴住 1.0，running 在 30 上下、total 略高于 running
   （有等待）。这就是 prefill 929.2 s / 命中率 61.6% / 平均 KV 0.487 的来源。
2. **thunder 也碰到 64 和 KV 100%，但不驻留。** 前 100 s 的冷启动尖峰之后，fleet 在
   200–400 s 内排空到接近 0，训练后按批重新填充；KV ≥ 90% 的时间只有 3.9%。峰值一样，
   形状完全不同——这正是"hang 320 次 / continue 320 次"换来的。
3. **两条臂的 fleet 峰值都是 512（= 64 × 8）。** 这里取 `gateway.jsonl` 的
   `running_request_num`；图上按事件前向填充到 1 s 网格重建的曲线峰值是 456，差值是
   8 个实例的采样时刻不重合造成的，不是两条臂有区别。所以**峰值并发不能区分这两条臂**，
   区别在驻留时间（KV ≥ 90% 占 span 的 43.9% vs 3.9%）。
4. **fleet 图里基线在整个第 1 版本维持 ~300 running**，thunder 在 ~500 s 后归零再起。
   这是 1.875x 的直接视觉来源：基线用满缓存跑得更久，thunder 用更少的在途请求换更高的命中率。

## 3. 模拟器开销

### 3.1 两种日志模式

`detailed` = `log_telemetry=true`（默认全部 stream + 跑完画 7 张图）；`coarse` =
`log_telemetry=false`（不写 stream、不画图）。每臂 3 次交错重复，取中位数。

| 臂 | 模式 | wall (s) | user (s) | sys (s) | 峰值 RSS | 输出 | span (s) |
|---|---|---:|---:|---:|---:|---:|---:|
| 基线 | detailed | **63.6** [61.8–66.2] | 39.8 | 10.1 | 488 MB | 49.3 MB | 1743.5 |
| 基线 | coarse | **26.0** [25.7–26.6] | 24.6 | 5.7 | 169 MB | ~0 | 1743.5 |
| thunder | detailed | **64.8** [62.3–66.2] | 40.8 | 10.1 | 477 MB | 48.0 MB | 896.0 |
| thunder | coarse | **26.7** [26.6–27.0] | 25.4 | 5.7 | 169 MB | ~0 | 896.0 |

- detailed / coarse = **2.45x（基线）/ 2.43x（thunder）**。
- **两条臂的 wall 几乎一样**（63.6 vs 64.8），尽管 thunder 的仿真跨度只有一半。
  wall 跟"引擎事件数 / 写出的记录数"走，不跟 simulated span 走；两条臂的实例采样数
  （约 7 万条）和 rollout_step 行数（约 4.7 万）本来就接近。
- 纯绘图是 7.1 s（7 张图全部重画，单张 `instance_load` 3.4 s）。所以 detailed 的
  ~63.6 s 里约 56.5 s 是"仿真 + 遥测"，7.1 s 是画图。

### 3.2 分项 breakdown

图：`/apdcephfs_zwfy/share_303760348/lhy/SimRL/outputs/analysis/overhead_breakdown/overhead_breakdown.png`

| 分项（基线 detailed） | 秒 | 占比 |
|---|---:|---:|
| telemetry 序列化 + 文件写 | 19.5 | 30.6% |
| C++ engine（advance/prefill/decode/KV） | 17.7 | 27.8% |
| scheduler / policy / router / cost model | 9.3 | 14.6% |
| 绘图（直接测量） | 7.1 | 11.2% |
| simulator loop | 5.3 | 8.3% |
| startup（import / Hydra / artifact） | 4.1 | 6.4% |
| 其他（gc 等） | 0.7 | 1.1% |

coarse 的同一张图：engine 13.4 s、scheduler 5.1 s、loop 2.8 s、startup 3.9 s、telemetry 0.1 s。
也就是说 **detailed 多出来的 ~37.6 s 里，最大一块是遥测**（序列化 + 写盘），engine 本身只多
约 4 s（per-event loop 相比 batched loop 的记账）。

### 3.3 逐 stream 定价（基线，detailed 减去该 stream）

| 排除的 stream | wall (s) | 相对 detailed 省下 |
|---|---:|---:|
| `request` | 56.0 | 7.6 s |
| `rollout_step` | 59.8 | 3.8 s |
| `instance`（**同时切到 batched loop**） | 52.9 | 10.7 s |
| `gateway` | 59.3 | 4.3 s |
| `buffer` | 62.0 | 1.6 s |
| 全关（coarse） | 26.0 | 37.6 s |

- 五项相加 28.0 s < 37.6 s，**不可加**：写盘的 flush、JSON 编码器和 Python 记账有共享成本。
- `instance` 的 10.7 s 不能全算给 stream：排除它会让 `SimTelemetry.instance_stream_suppressed()`
  为真，`RolloutComponent` 切到 `batches_iterations=True`。这一格是"stream + loop 切换"的合计。
- `request` 是最贵的单流（18.4 MB / 3.4 万行），每行是一次完整的状态快照；如果只要画图，
  用 `+log_exclude=request,rollout_step,gateway,buffer` 可以省约 17 s（这是四项单次差值之和，
  因共享成本，实际会略少），而 `instance` + `train` 足以画 instance load。

### 3.4 采样 profile 的口径

分项秒数 = py-spy exclusive 采样份额 × 未开 profile 的 wall 中位数；`plotting` 份额被
profile 拖慢且不稳定（thunder 的 profiled run 比 baseline 慢很多），所以绘图用 3.3 节的
直接测量 **7.1 s** 替换，其余分项在去掉绘图后按比例归一到 `wall − 7.1 s`。profile 只用来
看"相对构成"，绝对值以第 3.1 节的 wall 和 3.3 节的 ablation 为准。

## 4. 复现

```bash
source /apdcephfs_zwfy/share_303760348/lhy/env/simrl.sh

# 两张负载图（读报告自己的 logs，不重跑）
python workflow/analysis/experiments/_instance_load_compare.py \
  --run "baseline (sticky_rnb)=outputs/simulate/swe_gym_7b_factorial/kv0.60_sticky_rnb" \
  --run "thunder_agent (sticky_rnb_thunder)=outputs/simulate/swe_gym_7b_factorial/kv0.60_sticky_rnb_thunder" \
  --out outputs/analysis/instance_load_compare

# 两模式 wall-clock（12 次 run）
python workflow/analysis/experiments/_sim_overhead.py --repeats 3 --only detailed,coarse --pyspy

# 逐 stream ablation
python workflow/analysis/experiments/_sim_overhead.py --repeats 1 --arms base \
  --only no-request,no-step,no-instance,no-gateway,no-buffer \
  --out outputs/simulate/_overhead_probe_ablation

# 分项图
python workflow/analysis/experiments/_overhead_figure.py
```

产物：`outputs/simulate/_overhead_probe/{overhead.json,breakdown.json,pyspy_shares.json}`、
`outputs/simulate/_overhead_probe_ablation/overhead.json`、
`outputs/analysis/{instance_load_compare,overhead_breakdown}/`。

## 5. 边界

1. 只测了一个部署（TP1、8 实例、block 16）、一份 trace、一个容量点（kv0.60）。
2. wall-clock 含共享盘 I/O；同一 run 在 tmpfs 上会明显更快。本文所有数字都在
   `outputs/` 的共享盘上测，与报告运行位置一致。
3. py-spy 采样单次、有扰动；逐 stream ablation 单次运行，±1–2 s 噪声，差值小于 2 s 的
   项目（`buffer`）只应当作量级。
4. 报告的数字（1805.5 / 962.9 / 1.875x）绑定 2026-11-09 上午的 artifact；用今天的 tree
   重跑会得到 1743.5 / 896.0 / 1.946x。这两个数不要交叉引用。

## 6. 追加：tool call 回来后的再路由、staleness 与 5 版本 kv0.3

### 6.1 baseline 下 tool call 回来怎么再 route

1. 一个 turn 结束时 `_retire` 释放该请求的 KV（保留 hash），`AgentProxy` 记下工具调用；
   `_resume_from_tool_call` 在工具调用到点后把请求重新 `router.enqueue`，**`req.instance_id`
   保留上一次放置的实例**。
2. `Router._candidates`（`srl/component/rollout/router/router.py:244`）：
   - 先用 `gate.reject_reason(view)` 过滤。baseline 的
     `reject_if_kv_full` / `reject_if_waiting` / `reject_if_running_full` 全是 `false`
     （`srl/config/defaults/simulate.yaml:120-126`），所以 8 个实例全部通过。
   - `narrow_candidates(request_num_balance, ...)`：该策略只实现 `select`，没有
     `narrow_candidates`，因此不缩候选。
   - `enable_trajectory_sticky=True` 且 `req.instance_id is not None` 时，只保留
     `instance_id` 相同的那个候选，**返回 1 个元素的列表**。
3. `RequestNumBalance.select` 在 1 个候选上取 `min(n_active)`，结果就是那个被钉住的实例。
4. `instance.add_request` 几乎不会拒绝：`max_running=1024`，三个 `reject_*` 全关，所以请求
   直接进该实例的 waiting 队列，即使它已经满了。只有“钉住的实例被路由 gate 拒掉/不在
   active 集合”时才会 fall through 到 8 候选；baseline 永远不触发。gateway 流里
   `n_cross_instance_reroutes=0`、`n_reroutes=1009` 全部是同实例重放，报告里的
   `route_decision` 也显示 15,480/16,248 次放置候选集大小是 1。

结论：baseline 的 `request_num_balance` 在 sticky 下是结构性空操作；唯一的可调点是
admission gate（v1 臂），这也是报告 4.3 里 sticky+v1 不叠加的原因。

### 6.2 为什么 2 个版本看不到 train/rollout overlap

staleness 确实是 1（`POLICY_STALENESS=1`，run.log `horizon=1`，true staleness 最大 1）。
但 PSRL preset 的 ingress 窗口是

```
ingress_window_groups = (staleness + 1) * batch_size = 2 * 32 = 64 groups
```

所以 t=0 一次就把 **两个版本（512 请求）全部 admit**，全部 `v_traj=0`。2 版本 run 的
请求时间线：v1 batch 在 [54.1, 1389.5] s 内完成，v2 batch 在 [65.4, 1540.9] s 内完成；
v1 训练在 1389.5 s 才开始。也就是说 **v2 的 rollout 在 v1 训练开始前已经基本跑完**，
两个训练步于是背靠背（kv0.6 基线：[1389.5,1597.5]、[1597.5,1805.5]）。

每个训练窗口内的 fleet running 均值：

| run | v1 train | v2 train |
|---|---:|---:|
| kv0.6 基线 | 5.5 | 54.0 |
| kv0.6 thunder | 5.1 | 2.9 |

v1 训练期间只有 5.5 个在途（v2 的尾巴），所以看起来"几乎不 overlap"。v2 训练期间的 54
是 v1 publish 时新 grant 的 32 组——**下一个永远不会被消费的版本**，不是有效流水线。

要看真正的 overlap，需要 `n_versions > staleness + 1`。

### 6.3 5 版本 + kv0.3（13,992 blocks/实例）

命令（两个 run 并行）：

```bash
KVOV="rollout.kv_cache_sizing.model_path=null rollout.kv_blocks=13992 rollout.block_size=16"
OUTPUT_DIR=outputs/simulate/kv0.3_5ver/base N_VERSIONS=5 EXTRA_OVERRIDES="$KVOV" \
  bash examples/simulate/swe_gym_7b.sh
OUTPUT_DIR=outputs/simulate/kv0.3_5ver/thunder N_VERSIONS=5 \
  EXTRA_OVERRIDES="$KVOV rollout.session_scheduler=thunder_agent \
  +rollout.session_scheduler_args.check_interval_in_ms=5000 \
  +rollout.session_scheduler_args.buffer_per_session=100" \
  bash examples/simulate/swe_gym_7b.sh
```

图：

- `/apdcephfs_zwfy/share_303760348/lhy/SimRL/outputs/analysis/instance_load_compare_kv0.3_5ver/instance_load_compare.png`
- `/apdcephfs_zwfy/share_303760348/lhy/SimRL/outputs/analysis/instance_load_compare_kv0.3_5ver/fleet_load_compare.png`

| 指标 | 基线 | thunder |
|---|---:|---:|
| span（1280 consumed，0 dropped） | 9124.6 s | **3004.6 s** |
| 加速比 | 1.000x | **3.04x** |
| throughput | 2739.1 tok/s | 8318.3 tok/s |
| prefill / 占比 | 7153.4 s / 89.9% | 904.7 s / 38.1% |
| prefill cache hit | **8.1%** | **88.2%** |
| 每实例 KV 均值 | 75.6% | 24.9% |
| 每实例 KV ≥ 90% 占 span | 36.4% | 3.7% |
| 每实例 running 均值 | 11.9 | 4.5 |
| 训练步数 / hang | 5 / 0 | 5 / 1913 |

训练步时刻（start, end）：

```
baseline: (2742,2950) (2950,3159)   (5734,5942) (5942,6151)   (8917,9125)
thunder:  (764,972) (1183,1391) (1808,2016) (2244,2452) (2797,3005)
```

- **thunder 是稳定流水线**：每 ~430 s 一个 208 s 训练步，训练期间下一批在跑（overlap 均值
  1.0–18.2 个在途）。
- **baseline 塌成"两个背靠背训练步 + 一段纯 rollout 空窗"**：v1/v2 背靠背（2742、2950），
  然后从 3159 等到 5734（约 2575 s）才等到 v3 的 batch；v3/v4 再背靠背；再等 2765 s 到 v5。
  训练窗口内的 fleet running 均值是 `[6.5, 128.8, 0.0, 134.1, 0.0]`——偶数步的 128/134
  是下一批在跑，奇数步的 0 是"下一批还没凑齐，训练只好干等"。
- 原因不是 staleness 参数，而是 kv0.3 下基线命中率掉到 8.1%，一个 cohort 要 ~2600 s 才能
  跑完；thunder 把命中率维持在 88.2%，cohort 只需 ~430 s，正好填满一个训练步。

注意：trace 只有 142 个 source group，5 × 32 = 160 个 group 里有 18 个从 trace 头部回绕
（`AgenticWorkload` 的索引会 wrap，模拟器自己的 `group_id` 仍是唯一的），所以第 5 个版本的
prompt 与第 1 个版本部分重合；这会改变尾部的绝对耗时，但不改变两条臂的相对结论。

## 7. 追加：4 实例 + 2× batch + 5 版本，同刻度对比图

### 7.1 配置

- `N_INSTANCES=4`，`BATCH_SIZE=64` groups（512 responses/版本，原来是 8 实例 × 32 groups），
  `N_VERSIONS=5`，group_size 8。
- KV 两种口径都跑了：
  - **kv1.00（实测容量 46,641 blocks）**，即“正常的 KV”；
  - kv0.60（27,985 blocks），报告原来的压力点，作为对照。
- 容器池 `max_active_trajectories=512` 现在成为约束：PSRL 的入场窗口是
  `(staleness+1)×64 = 128 groups = 1024 requests`，超过 512，所以同时最多只有 512 条
  轨迹（64 groups = 1 个版本）在跑。
- trace 只有 142 个 source group，5 × 64 = 320 个 group 里 178 个回绕。

### 7.2 结果

| 指标 | kv1.00 基线 | kv1.00 thunder | kv0.60 基线 | kv0.60 thunder |
|---|---:|---:|---:|---:|
| span（2560 consumed，0 dropped） | 25292.1 s | **8372.6 s** | 30345.5 s | **8764.0 s** |
| 加速比 | 1.000x | **3.02x** | 1.000x | **3.46x** |
| throughput | 1979.7 tok/s | 5980.1 tok/s | 1650.0 tok/s | 5713.1 tok/s |
| prefill cache hit | 15.2% | 82.7% | 7.1% | 82.4% |
| 每实例 KV 均值 | 91.3% | 58.4% | 93.8% | 52.2% |
| 每实例 KV ≥ 90% 占 span | 93.5% | 28.8% | 94.5% | 24.0% |
| 每实例 running 均值 | 47.6 | 32.1 | 28.4 | 18.5 |
| hang | — | 5451 | — | 6082 |

图（同刻度：左列宽度 ∝ 它的 span，两列的 x 刻度间隔相同，画布整体被拉长）：

- kv1.00：`/apdcephfs_zwfy/share_303760348/lhy/SimRL/outputs/analysis/instance_load_compare_4inst_b64_kv1.0/instance_load_compare.png`
- kv1.00 fleet：`.../instance_load_compare_4inst_b64_kv1.0/fleet_load_compare.png`
- kv0.60：`/apdcephfs_zwfy/share_303760348/lhy/SimRL/outputs/analysis/instance_load_compare_4inst_b64_kv0.6/instance_load_compare.png`

### 7.3 读数

1. **即使 KV 回到实测容量，baseline 还是贴顶。** 4 实例把每实例的在途请求从 64 推到 128
   （容器池 512 / 4），而 KV 容量只从 27,985 涨到 46,641（1.67×），每实例需求/容量比仍是
   8 实例 kv0.60 的约 1.2×；实测 mean KV 91.3%、KV≥90% 占 93.5%、命中率只有 15.2%。
   想看到“不贴顶”的 KV 曲线，必须把负载降回去（实例数或 batch 至少有一个回到原值）。
2. **thunder 的 KV 曲线是正常的**：mean KV 58.4%，KV≥90% 占 28.8%，命中率 82.7%。
   4 实例下它的吞吐没有随实例数下降而等比例下降（5980 tok/s vs 8 实例 kv0.6 的 896–4557
   区间），因为它把 KV 省下来换成了 reschedule。
3. **加速比 3.02x（kv1.00）/ 3.46x（kv0.60）**，比 8 实例的 1.946x 大得多——实例减半放大了
   baseline 的 re-prefill 风暴，thunder 的相对收益更大。这不代表“更少实例更好”，只代表
   这个拓扑对 KV 更敏感。
4. **cadence 变成“成对训练 + 长空窗”**：
   - kv1.00 基线训练步：(8745,8955) (14702,14910) (14910,15119) (24876,25084) (25084,25292)；
     第 2/3 和第 4/5 步背靠背，中间是 5,747 s / 9,757 s 的纯 rollout。
   - kv1.00 thunder：(2038,2247) (4743,4951) (4951,5159) (7956,8164) (8164,8373)；
     同样是“单步 + 一对背靠背”，但每个波次只要 ~2,700 s，不是 ~5,700–9,800 s。
   - 训练窗口内 fleet running 均值：kv1.00 基线 `[144.8, 2.0, 343.6, 0.4, 339.4]`、
     thunder `[67.4, 0.1, 303.7, 0.0, 265.8]`。成对里的第一步有大量 overlap，第二步几乎为 0
     ——因为容器池一次只放一个版本的量，下一波要等当前波次跑完。

## 8. 追加：2 实例 + 4 策略对照（sticky off / sticky / KV-full reject / thunder）

### 8.1 配置

- `N_INSTANCES=2`，`BATCH_SIZE=32` groups（256 responses/版本），`N_VERSIONS=5`，
  group_size 8，`kv_blocks=46,641`（实测容量 1.00），即“2 卡推理 + 2 卡训练”的拓扑。
- 容器池 512 = 入场窗口（2×32×8 = 512），恰好不截断；每实例 256 条在途。
- 4 个臂：
  1. `nosticky`：`enable_trajectory_sticky=false`（最差）
  2. `baseline`：sticky，默认 `request_num_balance`
  3. `kvreject`：sticky + `admission_control.reject_if_kv_full=true`
  4. `thunder`：sticky + `session_scheduler=thunder_agent`

全部 1280 consumed / 0 dropped / max staleness 1。

### 8.2 结果

| 臂 | span (s) | vs sticky | throughput | prefill 占比 | hit | mean KV | KV≥90% | running 均值 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| nosticky | 30554.7 | **0.93x** | 818.0 | 91.6% | 12.0% | 93.0% | 95.1% | 51.5 |
| baseline (sticky) | 28527.2 | 1.00x | 876.1 | 91.4% | 15.5% | 92.7% | 95.0% | 51.2 |
| sticky + KV-full reject | 11092.4 | **2.57x** | 2253.2 | 59.6% | 79.4% | 48.4% | 34.5% | 27.0 |
| sticky + thunder | **8891.0** | **3.21x** | 2811.1 | 68.1% | 81.8% | 62.3% | 33.9% | 36.6 |

图（4 个臂 × 2 个实例 = 8 行，上下排列，所有块共用同一时间刻度；块宽 ∝ 该臂的 span）：

- `/apdcephfs_zwfy/share_303760348/lhy/SimRL/outputs/analysis/instance_load_arms_2inst_b32_kv1.0/instance_load_stacked.png`
- fleet 叠加：`/apdcephfs_zwfy/share_303760348/lhy/SimRL/outputs/analysis/instance_load_arms_2inst_b32_kv1.0/fleet_load_compare.png`

### 8.3 读数

1. **`nosticky` 确实最差，但只差 7%。** 30554.7 vs 28527.2（0.93x），命中率 12.0% vs 15.5%。
   在这个拓扑下 sticky 几乎没用：每实例 256 条在途、KV 已经贴顶（92.7%），钉回原实例也保不住
   缓存，因为原实例本身就在驱逐。
2. **真正的杠杆是准入。** `reject_if_kv_full` 一条就把 span 砍到 11092.4 s（2.57x），命中率
   15.5% → 79.4%；thunder 再快一点（8891.0 s，3.21x），靠 hang/continue 2678 次。
3. **sticky 的收益依赖 KV 有余量。** 在 8 实例 kv0.60 上 sticky 把命中率从 18.7% 拉到 61.6%
   （报告 4.4 节）；在 2 实例 kv1.00 上只剩 3.5pp。同样的开关，KV 越紧越无效。
4. cadence：
   - baseline 是**均匀**的 5 步（10031, 14564, 19283, 23917, 28319，每 ~4500 s 一步），
     训练窗口内 overlap 均值稳定在 38–43；
   - nosticky / kvreject / thunder 都是“单步 + 一对背靠背 + 长空窗”，因为它们的 cohort
     完成时刻成簇；kv0.3 那节的“成对”现象在这里同样出现。
   - 训练窗口内 fleet running 均值：nosticky `[13.7,194.8,0,182.5,0]`、
     sticky `[28.2,43.1,38.4,41.3,40.4]`、kvreject `[65.4,1.0,113.4,2.2,113.4]`、
     thunder `[29.8,6.3,119.5,0,122.8]`。

### 8.4 边界

trace 只有 142 个 source group，5 × 32 = 160 个 group 里 18 个回绕；2 实例下每实例 256 条
在途，KV 仍然是第一约束，所以这组数字描述的是“KV 贴顶 + 2 卡推理”的部署，不是稳态生产。

## 9. 追加：batch 再减半（16 groups）+ 2 卡训练拓扑

### 9.1 配置

- 2 实例、`BATCH_SIZE=16` groups（128 responses/版本）、5 版本、`kv_blocks=46,641`，
  每实例 128 条在途（入场窗口 2×16×8 = 256 requests / 2）。
- 训练并行：`training_cost.parallelism.tp=1 pp=2 dp=1 cp=1`（world=2，2 卡）。
  **注意**：`conf/training.sh` 在 `TRAINING_BACKEND=fixed` 且无 artifact 时会提前 return，
  不传 `training_cost.parallelism.*`，所以之前 `train.jsonl` 记的是默认 1/1/1/1；现在显式传，
  记录为 1/2/1/1。`train_time` 仍是固定常数 208 s（24 卡那次测量），fixed 模型忽略拓扑，
  改并行度不会改步时；2 卡的步时没有拟合，若要改需要另给常数（线性粗估约 1,250 s）。

### 9.2 结果

| 臂 | span (s) | vs sticky | throughput | hit | mean KV | KV≥90% |
|---|---:|---:|---:|---:|---:|---:|
| nosticky | 13673.6 | **0.85x** | 909.7 | 25.5% | 86.2% | 84.5% |
| baseline (sticky) | 11652.7 | 1.00x | 1067.5 | 40.1% | 83.1% | 82.2% |
| sticky + KV-full reject | 3939.6 | **2.96x** | 3157.5 | 90.5% | 37.3% | 12.8% |
| sticky + thunder | **3444.7** | **3.38x** | 3611.1 | 91.3% | 44.2% | 6.4% |

图：`/apdcephfs_zwfy/share_303760348/lhy/SimRL/outputs/analysis/instance_load_arms_2inst_b16_kv1.0/instance_load_stacked.png`
（4 块 × 2 行，同一时间刻度，块宽 ∝ span；纵坐标由 matplotlib 自然取刻度）。

- 全部 640 consumed / 0 dropped / max staleness 1。
- batch 从 32 减到 16 后 sticky 的价值变大（nosticky 0.93x → **0.85x**），再次说明
  sticky 的收益随 KV 余量增加；准入 gate / thunder 仍稳定在 ~3x。
- 训练窗口内 fleet running 均值：nosticky `[4.0,67.8,0,75.8,0.2]`、
  sticky `[5.3,52.6,0,57.0,0]`、kvreject `[12.6,34.8,1.0,13.9,2.6]`、
  thunder `[7.0,52.5,1.6,57.0,0.7]`。

### 9.3 上一版 batch 32 里 kvreject 的 inst0 为什么空

batch 32（每实例 256 条在途）的 kvreject 臂在第一次 publish（3424–3633 s）之后，
inst0 的 running 掉到 0.3–3、KV 0.007–0.067，而 inst1 的 running 40–48、KV 0.94–0.96，
gateway 队列 285–309。机制：

1. 这段时间恢复的 turn 大多钉在 inst1（3,600–4,500 s 的 1,251 次 resume 里 764 次
   `instance_id=1`）。
2. `reject_if_kv_full` 在 `instance.add_request` 里判 KV，不是路由层的
   `AdmissionGate.reject_reason`；所以 inst1 虽然满了，`_candidates` 仍然只返回
   sticky 钉住的 inst1 这一个候选。
3. `add_request` 拒绝后 `_place` 返回 None，`Router.dispatch` **不会换下一个实例**，
   请求留在该 version 队列头重试；于是 inst0 空着也接不到这批工作。

也就是说这是 “硬 sticky pin + 实例级 KV gate” 的交互，不是绘图假象；batch 16 下
每实例只有 128 条在途，inst1 不再是持续满，现象消失（inst0/inst1 的 running 都在
20–42 区间）。

## 10. 追加：batch 8、线性训练成本（2 卡）、加速比相对 nosticky

### 10.1 配置与训练成本

- 2 实例、`BATCH_SIZE=8` groups（64 responses/版本）、5 版本、`kv_blocks=46,641`。
- 训练不再用 `fixed`：`training_cost=linear`，`time_per_token=5.947e-4`。
  这个系数由实测 208 s / 4,197,066 tokens（24 卡、batch 256）得到，再乘 24/2 = 12
  （训练只有 2 卡的同效率假设），所以步时随每个 batch 的真实 token 数变化：
  本组 run 的 `train_time` 是 595–659 s。
- 并行配置 `tp=1 pp=2 dp=1 cp=1`（world=2），记录在 `train.jsonl`。
- **没有 SWE-agent-LM-7B 的训练 artifact**：`outputs/cost/` 里的 hydraulis/fsdp 拟合只有
  Qwen3-8B、14B、35B-A3B、Qwen3.5-4B；系数不能跨架构迁移（见 **profile-a-new-model** 的教训）。
  所以“精确拟合”目前不存在，linear 是能锚定到实测 208 s 的最接近方案。
- 为让 harness 支持非 fixed 模型，给 `examples/simulate/conf/training.sh` 加了
  `TRAINING_COST_MODEL`（默认 `fixed`，行为不变），否则脚本总会先发
  `training_cost=fixed training_cost.latency_s=...`，切不到 linear。

### 10.2 结果（加速比相对 nosticky）

| 臂 | span (s) | vs nosticky | throughput | hit | mean KV | KV≥90% |
|---|---:|---:|---:|---:|---:|---:|
| nosticky | 4048.7 | 1.00x | 1580.9 | 84.0% | 16.7% | 0.7% |
| baseline (sticky) | 3516.9 | **1.15x** | 1820.0 | 95.2% | 6.9% | 0.0% |
| sticky + KV-full reject | 3516.9 | 1.15x | 1820.0 | 95.2% | 6.9% | 0.0% |
| sticky + thunder | 3517.0 | 1.15x | 1819.9 | 95.2% | 6.9% | 0.0% |

图：`/apdcephfs_zwfy/share_303760348/lhy/SimRL/outputs/analysis/instance_load_arms_2inst_b8_kv1.0/instance_load_stacked.png`

### 10.3 读数

1. **这一档已经变成训练瓶颈。** 2 卡训练的步时 ~630 s，5 步几乎背靠背
   （344→939→1582→2217→2858→3517，中间没有空窗），训练占 span 的 ~90%；
   rollout 在每个训练步里重叠跑。图里的橙色训练带因此覆盖了几乎整块。
2. **KV 根本不满**（mean 6.9%、KV≥90% 占 0%），所以 `reject_if_kv_full` 与 sticky
   **逐位相同**；thunder 只有 6 次 hang/continue，差别 0.09 s。
   准入 gate 和 session scheduler 在这个负载下没有可做的事。
3. **只有 sticky 有区别**：nosticky 的第一批要 876 s 才凑齐（sticky 是 344 s），
   命中率 84.0% vs 95.2%，整体 1.15x。batch 越小、KV 越松，sticky 的相对价值越明显，
   而 gate/scheduler 的价值越小——与 batch 32/16 的两组结果连起来看，是一条单调的趋势。

### 10.4 口径警告（并发编辑）

跑这一组时 `examples/simulate/swe_gym_7b.sh` 正被另一个 session 修改
（md5 `1f1258b4e4af9fc3451d6fac5fe3decc`）：它把 `job.max_model_len` 改成 32768、
`workload.trace.n_groups` 限制为 64，并把 rollout artifact 在 11:34 重新拟合
（md5 `73a24c84f68d905f4e6d4a94bd6e5113`）。第 8/9 节的 batch 32/16 结果用的是更早的
脚本/artifact 状态，所以**不要把第 10 节和它们逐位对比**；本节内部四臂是同一次状态。

## 11. 追加：6 卡训练、batch 8（脱离训练瓶颈）

### 11.1 训练配置的选择

选 **TP1/PP3/DP1/CP2 = 6 卡**。理由：实测的 24 卡部署是 TP1/PP3/DP4/CP2，
保持 TP/PP/CP 不变、只把 DP 从 4 收到 1，是同一 pipeline 形状的等比例缩小；
208 s 那次测量的每个 pipeline group 处理 4,197,066 / 4 ≈ 1.05M tokens，与现在
batch 8 的 ~1.05M 完全相同，所以步时直接是 ~208 s，不需要再猜缩放。

`training_cost=linear`，`time_per_token = 208 / 1,049,266 = 1.9823e-4`，
`parallelism tp=1 pp=3 dp=1 cp=2`。实测 `train_time` 197–220 s/步。

### 11.2 结果（加速比相对 nosticky）

| 臂 | span (s) | vs nosticky | throughput | hit | mean KV | KV≥90% |
|---|---:|---:|---:|---:|---:|---:|
| nosticky | 3210.8 | 1.00x | 1993.5 | 80.6% | 30.7% | 0.7% |
| baseline (sticky) | 2318.2 | **1.39x** | 2761.1 | 94.8% | 14.6% | 0.0% |
| sticky + KV-full reject | 2318.2 | 1.39x | 2761.1 | 94.8% | 14.6% | 0.0% |
| sticky + thunder | 2318.2 | 1.39x | 2761.1 | 94.8% | 14.6% | 0.0% |

图：`/apdcephfs_zwfy/share_303760348/lhy/SimRL/outputs/analysis/instance_load_arms_2inst_b8_kv1.0_train6gpu/instance_load_stacked.png`

### 11.3 读数

1. **训练不再是瓶颈**：5 步共 ~1,040 s，占 2,318 s 的 45%（2 卡训练那版是 90%）。
   sticky 的训练步时刻是 375、766、1287、1498、2099，中间是 rollout-only 空窗。
2. **但 gate/scheduler 仍然是空操作**：这个负载下 KV 根本没满（mean 14.6%、
   KV≥90% 占 0%），`reject_if_kv_full` 与 sticky 逐位相同，thunder 0 次 hang。
   只有 sticky 有区别，而且因为训练占比下降，它的相对收益比 2 卡训练那版更大
   （1.15x → 1.39x）。
3. 三档连起来：batch 32（KV 贴顶）→ gate/thunder ~3x、sticky 只值 7%；
   batch 16 → ~3x；batch 8（KV 14.6%）→ gate/thunder 0、sticky 1.39x。
   **要让 gate/scheduler 重新起作用，必须把 rollout 负载加回去（更大 batch 或更小 KV），
   换训练卡数不会改变这一点。**

## 12. 追加：5 臂对比（nosticky 为 baseline）+ prefix-aware routing

### 12.1 新增臂

在 nosticky 和 sticky 之间加一个 **`prefix_aware`**（sticky 关闭）：
它是仓库里“软缓存亲和”的路由——按 `prefix_hit_tokens` 选实例，只有当 fleet 已经
不平衡时回退到 `request_num_balance`。没有用 `kv_cache_aware`，因为那个策略选的是
“free_blocks − committed_blocks 最大”的实例，是 KV 余量均衡器，不看 prefix 命中，
和“介于 nosticky 与 sticky 之间”的假设不是一回事。

配置同第 11 节：2 实例、batch 16（128 responses/版本）、5 版本、kv1.00、
6 卡训练（TP1/PP3/DP1/CP2，linear，~416 s/步）。

### 12.2 结果（全部相对 nosticky）

| 臂 | span (s) | vs nosticky | throughput | hit | mean KV | KV≥90% | mean running |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1. nosticky (baseline) | 14060.9 | 1.00x | 884.7 | 29.1% | 81.4% | 77.8% | 45.5 |
| 2. prefix-aware (sticky off) | **7423.0** | **1.89x** | 1675.7 | 70.6% | 65.0% | 57.3% | 38.2 |
| 3. baseline (sticky) | 7547.9 | 1.86x | 1648.0 | 70.6% | 64.1% | 56.3% | 37.6 |
| 4. sticky + KV-full reject | 4689.9 | **3.00x** | 2652.3 | 90.6% | 33.4% | 10.7% | 19.6 |
| 5. sticky + thunder | **4561.9** | **3.08x** | 2726.7 | 90.9% | 34.9% | 11.7% | 20.1 |

图：`/apdcephfs_zwfy/share_303760348/lhy/SimRL/outputs/analysis/instance_load_arms_2inst_b16_kv1.0_train6gpu/instance_load_stacked.png`
（5 块 × 2 行，同一时间刻度，块宽 ∝ span，加速比全部相对 nosticky）。

### 12.3 读数

1. **prefix-aware 没有落在中间，而是贴到了 sticky 那一端，并且略快。**
   7423.0 vs 7547.9（快 1.7%），命中率相同（70.6%），mean KV 还略高（65.0% vs 64.1%）。
   也就是说：软缓存亲和能拿回 sticky 的全部收益，而且因为不硬钉、可以在另一个实例
   命中更长前缀时切过去，还多赚一点；它也不会像 sticky 那样被一个满实例卡住。
2. **真正的分层是“有没有缓存亲和”**：nosticky 1.00x → prefix/sticky ~1.87x →
   gate/thunder ~3x。prefix-aware 和 sticky 之间只差 1.7%，而它们和 nosticky 差 86%。
3. 第 8/9 节里“gate 与 sticky 是替代品”的结论在这里再次成立：准入 gate 和
   session scheduler 的 ~3x 不是靠亲和性拿到的，而是靠限制在途请求、把 KV 从
   81% 压到 33%。prefix-aware 只动路由，不动准入，所以到不了那一档。

### 12.4 口径

本组 5 个臂同一次脚本/artifact 状态：`examples/simulate/swe_gym_7b.sh`
md5 `e0942c2ee715ac53b71ecb8471f23f45`，`rollout_psrl_tp1.json`
md5 `0fd8352ef5616fa598f96febd73bc322`。第 10/11 节用的是更早的状态，不要逐位对比。

## 13. 追加：6 臂对比（prefix 系列 + sticky/KV-full reject 对照）

### 13.1 臂的顺序

1. nosticky（baseline）
2. sticky
3. prefix-aware（sticky off）
4. sticky + KV-full reject
5. prefix-aware + KV-full reject
6. prefix-aware + thunder

配置同第 12 节：2 实例、batch 16、5 版本、kv1.00、6 卡训练（~416 s/步）。

### 13.2 结果（全部相对 nosticky）

| 臂 | span (s) | vs nosticky | hit | mean KV | KV≥90% |
|---|---:|---:|---:|---:|---:|
| 1. nosticky | 14060.9 | 1.00x | 29.1% | 81.4% | 77.8% |
| 2. sticky | 7547.9 | 1.86x | 70.6% | 64.1% | 56.3% |
| 3. prefix-aware | **7423.0** | **1.89x** | 70.6% | 65.0% | 57.3% |
| 4. sticky + KV-full reject | 4689.9 | 3.00x | 90.6% | 33.4% | 10.7% |
| 5. prefix-aware + KV-full reject | **4480.4** | **3.14x** | 90.2% | 32.2% | 1.9% |
| 6. prefix-aware + thunder | **4099.9** | **3.43x** | 91.6% | 34.8% | 6.3% |

图：`/apdcephfs_zwfy/share_303760348/lhy/SimRL/outputs/analysis/instance_load_arms_2inst_b16_kv1.0_train6gpu_6arms/instance_load_stacked.png`

读数：

1. **prefix 基座在两种对照里都比 sticky 略快**：base 1.89x vs 1.86x；加 KV-full reject
   3.14x vs 3.00x，而且 KV≥90% 的时间从 10.7% 降到 **1.9%**——软亲和 + 准入把贴顶几乎消掉。
2. **最好的是 prefix-aware + thunder（3.43x）**，比 sticky + thunder 的 3.08x 高。
3. 排序仍是“有没有缓存亲和”决定第一层（1.0 → ~1.87），准入/调度决定第二层（→ 3.0–3.4）。

### 13.3 thunder 的加速比为什么看起来变低了

不是 thunder 退步，是两个 run 不可比：

| 量 | 旧 batch16（2 卡训练、旧脚本状态） | 新 batch16（6 卡训练、新状态） |
|---|---:|---:|
| thunder span | 3444.7 | 4561.9 |
| 5 步训练合计 | 1,040 | 2,073 |
| thunder 的 rollout 尾巴（span − 训练） | **2,404.7** | **2,488.9** |
| sticky span | 11652.7 | 7547.9 |
| sticky hit | 40.1% | 70.6% |
| thunder / sticky | **3.38x** | **1.65x** |

1. **thunder 本来就是训练瓶颈形状**：span ≈ 5×步时 + 约 2.4–2.5k 的 rollout 尾巴。
   训练步从 208 s 翻到 ~416 s，尾巴没变，span 就多了 ~1.1k，thunder 无法从更长的训练里
   再挤出相对收益。
2. **sticky 在新状态下快了很多**（11652.7 → 7547.9，命中率 40.1% → 70.6%），分母变小，
   比值自然下降。新状态是另一个 session 的并发改动：`max_model_len=32768`、
   `workload.trace.n_groups=64`、rollout artifact 重拟合；其中 5×16=80 个 group 撞上
   64 的上限，有 16 个回绕，会抬高所有臂的命中率。
3. 所以“thunder 变差”是**跨状态比较的假象**；同一状态下 thunder 的 rollout 尾巴没变。
   要比 thunder 的相对收益，必须在同一状态内比（本节第 4/5/6 行）。

## 14. 追加：batch 32、6 臂（高 KV 压力档）

### 14.1 配置

- 2 实例、`BATCH_SIZE=32`（256 responses/版本）、5 版本、kv1.00。
- `workload.trace.n_groups=142`：脚本默认的 64 会让 5×32=160 个 group 里 96 个回绕；
  用完整 trace 后只回绕 18 个，是当前 trace 下最少的重复。
- 6 卡训练（TP1/PP3/DP1/CP2，linear，~832 s/步）。
- 脚本/artifact 状态同第 13 节（`e0942c2e…` / `0fd8352e…`）。

### 14.2 结果（全部相对 nosticky）

| 臂 | span (s) | vs nosticky | throughput | hit | mean KV | KV≥90% |
|---|---:|---:|---:|---:|---:|---:|
| 1. nosticky (baseline) | 34370.2 | 1.00x | 763.5 | 10.8% | 88.1% | 90.2% |
| 2. sticky | 34421.0 | **1.00x** | 762.4 | 11.4% | 87.7% | 90.1% |
| 3. prefix-aware (sticky off) | 34130.2 | **1.01x** | 768.9 | 11.8% | 88.1% | 90.4% |
| 4. sticky + KV-full reject | 14856.4 | 2.31x | 1766.5 | 79.0% | 46.7% | 32.3% |
| 5. prefix-aware + KV-full reject | **9654.8** | **3.56x** | 2718.2 | 79.4% | 55.8% | **11.5%** |
| 6. prefix-aware + thunder | 17198.4 | 2.00x | 1525.9 | 63.4% | 76.2% | 61.0% |

图：`/apdcephfs_zwfy/share_303760348/lhy/SimRL/outputs/analysis/instance_load_arms_2inst_b32_kv1.0_train6gpu_6arms/instance_load_stacked.png`

### 14.3 读数

1. **这一档缓存亲和彻底失效**：nosticky 34370 / sticky 34421 / prefix 34130，三者相差 <1%，
   命中率 10.8–11.8%，mean KV 88%、KV≥90% 占 90%。KV 被 thrash 到没有可保的缓存，
   sticky 的硬钉和 prefix 的软亲和都无处发力。
2. **准入 gate 是唯一有效的杠杆，而且 prefix 基座把它放大**：sticky+kvreject 2.31x，
   prefix+kvreject **3.56x**（贴顶时间 32.3% → 11.5%）。prefix 路由在 gate 拒绝时
   可以落到另一个实例，而 sticky 的硬钉会把请求留在队列里（第 9 节的机制），
   这是两者 1.5x 差距的来源。
3. **thunder 这一档反而不如 gate**：prefix+thunder 2.00x，5,083 次 hang、命中率只有 63.4%。
   hang/continue 是事后回收，gate 是事前拒绝；KV 越紧，事前的优势越大。
4. 跨 batch 的总趋势：

   | batch | KV 贴顶 | affinity 相对 nosticky | gate / thunder |
   |---:|---:|---:|---:|
   | 8 | 0–15% | 1.15–1.39x（唯一有效） | 1.0x（无事可做） |
   | 16 | 56–78% | 1.86–1.89x | 3.0–3.4x |
   | 32 | 90% | **1.00–1.01x（失效）** | 2.3–3.6x |

   也就是说：**KV 有余量时买 affinity，KV 贴顶时买准入**；两者不是叠加关系，
   而是随负载互换主导权。

### 14.4 口径

本组 6 臂同一次状态；`n_groups=142` 与第 13 节（脚本默认 64）不同，且 160 个 group
里 18 个回绕，所以跨 batch 只比较趋势，不要逐位对比绝对 span。

## 15. 追加：cap=128 重跑 6 臂（batch 32）

### 15.1 配置

- 在 batch 32 的 6 臂基础上，把 `rollout.router.max_concurrent_seqs_per_instance`
  从 1024 改成 **128**，**6 个臂全部重跑（包括 nosticky baseline）**。
- 其余同第 14 节：2 实例、5 版本、kv1.00、`n_groups=142`、6 卡训练（~832 s/步）。

### 15.2 结果（cap 128，全部相对 capped nosticky）

| 臂 | span (s) | vs nosticky | hit | mean KV | KV≥90% | 对比 uncapped |
|---|---:|---:|---:|---:|---:|---:|
| 1. nosticky | 32525.0 | 1.00x | 14.2% | 89.5% | 90.8% | −5.4% |
| 2. sticky | 28162.4 | **1.15x** | 15.5% | 88.8% | 90.7% | **−18.2%** |
| 3. prefix-aware | 32258.0 | 1.01x | 15.2% | 89.7% | 91.6% | −5.5% |
| 4. sticky + KV-full reject | 13804.5 | 2.36x | 79.6% | 43.9% | 28.0% | −7.1% |
| 5. prefix-aware + KV-full reject | **10006.4** | **3.25x** | 79.4% | 52.5% | 8.9% | +3.6% |
| 6. prefix-aware + thunder | 18524.1 | 1.76x | 59.7% | 77.5% | 64.2% | +7.7% |

图：`/apdcephfs_zwfy/share_303760348/lhy/SimRL/outputs/analysis/instance_load_arms_2inst_b32_kv1.0_train6gpu_cap128_6arms/instance_load_stacked.png`

### 15.3 读数

1. **cap 128 帮到的是没有准入的臂**：sticky −18.2%（34421 → 28162），nosticky/prefix 只 −5%，
   但它们的 mean KV 仍是 88–90%、KV≥90% 占 90%+。原因是 cap 限的是**条数**不是 token：
   128 条长上下文（最高 32k）仍然塞爆 46,641 blocks。cap 不能替代 KV 准入。
2. **它反而拖慢了最好的两个臂**：prefix+kvreject +3.6%，prefix+thunder +7.7%。
   准入已经在控在途量，再叠一层条数上限是过度限制。
3. 排序没变：prefix+kvreject 仍是最好（capped 3.25x / uncapped 3.56x）。
   也就是说 cap=128 不是这一档的杠杆；KV 贴顶时真正有效的是 `reject_if_kv_full`
   （按 KV 判），不是按条数判。

## 16. 为什么 batch 32 下 thunder 比 KV-full reject 差：tick 粒度不是原因

### 16.1 问题

同一档（batch 32、kv1.00、2 实例、6 卡训练、prefix 基座）：
`prefix + KV-full reject` = 9654.8 s，`prefix + thunder(5 s tick)` = 17198.4 s。
thunder 理论上应该“严格更好”（hang/continue 比直接拒绝更灵活），为什么反而慢 78%？

### 16.2 tick 扫描（prefix + thunder，其余不变）

| tick | span (s) | hit | hangs | preemptions | aborts | re-prefill tokens |
|---:|---:|---:|---:|---:|---:|---:|
| 0.5 s | 20361.5 | 54.4% | 12,438 | 36 | 227 | 3.90 M |
| 1 s | 22371.7 | 48.1% | 12,247 | 32 | 299 | 4.20 M |
| 5 s（部署值） | 17198.4 | 63.4% | 5,083 | 28 | 216 | 3.66 M |
| **10 s** | **16772.1** | **64.8%** | 3,433 | 24 | 191 | 3.07 M |
| 20 s | 18386.2 | 59.6% | 2,592 | 21 | 316 | 4.35 M |
| **KV-full reject** | **9654.8** | **79.4%** | 0 | **0** | **87** | **1.70 M** |

**粒度不是原因，而且方向相反**：更细的 tick（0.5–1 s）明显更差，5 s 接近最优（10 s 略好）。
所以不是“tick 太粗”，而是 tick 越密、hang/continue 的 churn 越多、re-prefill 越多。

### 16.3 真正的原因

1. **thunder 是 token 预留的代理，不是精确的 block 账本。**
   `_remaining_capacity` 用 `total_tokens`（prompt+target）减 shared prefix credit，
   再加 `buffer_per_session × running`；而 `reject_if_kv_full` 用
   `blocks_for(committed + prompt_len) > kv_blocks` 的精确 block 算术。
   代理会漏判：thunder 仍有 24–36 次 preemption（gate 是 **0**），每次 preemption
   都按 vLLM 的规则驱逐 cached prefix。
2. **hang 本身是 churn。** 被 hang 的 session 在 continue 时要重新 prefill；
   5 s tick 下 5,083 次 hang，10 s 下 3,433 次；gate 从不 admit，所以没有 hang/continue 循环。
   re-prefill 3.07–4.20 M 对 gate 的 1.70 M，约为 1.8–2.5×。
3. **deferred hang 只能在 turn 边界生效。** `hang_generate_mode=deferred`（PSRL 的忠实端口）
   不会中断正在生成的 turn，只能等它自然结束；gate 在 placement 时刻就拒绝。
   所以 thunder 的保护总是晚一步，KV 已经先被占满。

### 16.4 但要注意：这是“精确 oracle vs 代理”的比较

gate 之所以能 0 preemption，是因为模拟器把引擎的精确 KV/block 状态直接暴露给路由
（`InstanceView.free_blocks / committed_blocks`）。真实系统里 router 未必知道这个数，
PSRL 用 token 预留正是因为没有精确 block 账本。所以
**“gate 严格更好”在本仿真里成立，但它吃的是信息优势**；换到真实 SMG，
thunder 的代理可能是唯一可用的信号。要判断算法本身，应该把 gate 也换成
同样的 token 预留，再比 hang/continue 与直接拒绝。

## 17. 修正第 16 节：thunder 输在 buffer_per_session=100，不是机制

### 17.1 问题

第 16 节把 `prefix + thunder` 输给 `prefix + KV-full reject` 归因于“token 代理 vs 精确
block、hang churn、deferred”。用户的直觉是：hang 本质上也是一种拒入，而且 thunder
把 tool-call 的 KV 也算进去，应该更强。这个直觉是对的；第 16 节的结论只对了一半，
主导因素是 **`buffer_per_session=100` 太小**。

### 17.2 机制诊断（batch 32、prefix 基座、其余不变）

| 变体 | span (s) | hit | mean KV | KV≥90% | hangs | preemptions | re-prefill |
|---|---:|---:|---:|---:|---:|---:|---:|
| thunder 默认（buffer 100, deferred, 5 s） | 17198.4 | 63.4% | 76.2% | 61.0% | 5,083 | 28 | 3.66 M |
| `hang_generate_mode=abort` | 15004.3 | 70.2% | 72.6% | 53.5% | 3,772 | 29 | 4.93 M |
| **`buffer_per_session=1000`** | **8981.8** | **88.6%** | 53.1% | 13.3% | 4,773 | **3** | **1.90 M** |
| `env_token_weight=0`（不计 tool-call） | 33313.6 | 13.8% | 88.2% | 90.2% | 8,472 | 67 | 7.03 M |
| **KV-full reject（对照）** | 9654.8 | 79.4% | 55.8% | 11.5% | 0 | **0** | 1.70 M |

### 17.3 结论

1. **tool-call 的 KV 计入是必要的，用户的判断正确**：`env_token_weight=0` 直接塌到
   33313.6 s、命中率 13.8%，比 nosticky 还差。thunder 的预留确实覆盖了 parked 的
   tool-call session（`held_session_infos` 以 STATUS_ENV 计入、权重 1.0）。
2. **输在 `buffer_per_session=100`。** 这个 buffer 是每个 active session 额外预留的
   token 数；本负载的上下文到 32k、每步增长远大于 100，所以预留严重不足——scheduler
   以为还有空间，engine 到下一 tick 前已经挤爆。调到 1000 后 preemption 从 28 降到 3，
   re-prefill 从 3.66 M 降到 1.90 M，**span 8981.8 s 反而比 KV-full reject 的 9654.8 s 快
   7%**，命中率 88.6% vs 79.4%。也就是说：**预留尺寸正确时，hang 确实比直接拒入更强**，
   因为它保留了 tool-call 期间的缓存、并让回流的 turn 在正确时机继续。
3. **KV-full reject 并不“保证” 0 preemption。** 它检查的是 `committed(ctx) + prompt_len`
   （`instance.add_request`），不预留新请求的 target 增长；这次 0 preemption 是它过度保守
   的结果（mean KV 55.8%、命中率只有 79.4%），不是定理。它的代价是拒掉了本可命中的
   turn。
4. `hang_generate_mode=abort`（立刻抢占而不是等 turn 边界）把 17198 → 15004，是一条
   次要的改进路径，但仍不如 buffer 1000。
5. tick 粒度仍不是问题：5–10 s 最优，更细更差（第 16.2 节）。

**第 16.3 节“真正的原因”应以此节为准。** 正确的一句话是：thunder 的机制在原理上更强，
但默认 `buffer_per_session=100` 是按短上下文部署选的，放到 32k agentic 负载上严重欠预留；
buffer 调到与每步增长同量级后，它恢复成最强的那一档。

## 18. 确认：buffer_per_session 是主因，但 gate 的优势随 KV 压力消失

### 18.1 设计

在第 17 节的结论上，把 KV 容量降到 0.6 / 0.3（27,985 / 13,992 blocks），
每个点跑三个臂：`prefix + KV-full reject`、`prefix + thunder(buffer=100)`、
`prefix + thunder(buffer=1000)`。其余同 batch 32 / 2 实例 / 6 卡训练。

图：`/apdcephfs_zwfy/share_303760348/lhy/SimRL/outputs/analysis/buffer_sweep/buffer_vs_kvreject.png`

### 18.2 结果

| KV | 臂 | span (s) | hit | preemptions | re-prefill (M) |
|---|---|---:|---:|---:|---:|
| 1.0（46,641） | KV-full reject | 9654.8 | 79.4% | 0 | 1.70 |
| 1.0 | thunder buffer=100 | 17198.4 | 63.4% | 28 | 3.66 |
| 1.0 | **thunder buffer=1000** | **8981.8** | **88.6%** | 3 | 1.90 |
| 0.6（27,985） | KV-full reject | 13469.1 | 68.8% | 1 | 2.60 |
| 0.6 | thunder buffer=100 | 15668.2 | 69.0% | 27 | 2.00 |
| 0.6 | **thunder buffer=1000** | **10696.8** | **84.8%** | 15 | 1.76 |
| 0.3（13,992） | KV-full reject | 18414.6 | **50.9%** | **25** | 2.22 |
| 0.3 | thunder buffer=100 | 15192.2 | 74.2% | 48 | 1.51 |
| 0.3 | **thunder buffer=1000** | **13059.3** | **82.7%** | 19 | 1.13 |

### 18.3 结论

1. **buffer 是主因，确认。** buffer=1000 在三个 KV 点都优于 buffer=100（span 快
   17–48%），也都在三个点优于 KV-full reject（快 7% / 21% / 29%）。
   默认的 100 是按短上下文选的；32k agentic 负载下它欠预留，scheduler 以为还有空间，
   两个 tick 之间 engine 已经挤爆。
2. **但“gate vs thunder”的比较本身依赖 KV 压力。** gate 在 kv1.0 很强（9655，hit 79%），
   到 kv0.3 掉到 18415（hit 51%）；thunder buffer=1000 则从 8982 平滑退化到 13059
   （hit 89% → 83%）。原因是 gate 的“当前 ctx + prompt”检查在紧容量下过度拒绝，
   把命中率压到 51%；thunder 按 session 的完整 token 预留 + tool-call 计入，
   保住了更多可命中的 turn。
3. **gate 的 0 preemption 不是保证。** kv1.0 是 0，kv0.6 是 1，kv0.3 是 **25**——
   它检查的是当前 context，不预留 target 增长，容量一紧就照样 preempt。上一节说的
   “0 preempt”是那个负载点上的经验结果，不是机制性质。
4. 所以第 16 节的“thunder 更差”完全由默认 buffer=100 造成；修正 buffer 后，thunder
   在所有三个 KV 点都是最强的。反过来，gate 只适合 KV 有余量的场景。

### 18.4 buffer=3000：继续变大仍然更好

| KV | 臂 | span (s) | hit | mean KV | preemptions | re-prefill (M) |
|---|---|---:|---:|---:|---:|---:|
| 1.0 | thunder buffer=3000 | **7377.7** | **93.2%** | 38.7% | **0** | **0.56** |
| 0.6 | thunder buffer=3000 | **8623.4** | **92.1%** | 36.9% | **0** | **1.19** |
| 0.3 | thunder buffer=3000 | **11378.9** | **90.1%** | 34.2% | **3** | **0.53** |

- 100 → 1000 → 3000 是单调改善：kv1.0 的 span 从 17198 → 8982 → **7378**，
  kv0.3 从 15192 → 13059 → **11379**。
- buffer=3000 时 thunder 在 gate 的“主场”也赢了：kv1.0/0.6 **0 preemption**，
  kv0.3 只有 3；而 gate 在 kv0.3 是 25。命中率 90–93% 对 gate 的 51–79%。
- 默认 100 相对一个 20k-token 的 session 只有 0.5%；3000 约 15%。正确的量级应该是
  “每步增长 / 一个 tick 内可能新增的 token”，而不是固定 100。
- 还没看到饱和：mean KV 在 buffer=3000 时还有 34–39%，继续加大（5000/10000）可能还会改善，
  但到某个点会因为过度保守而损失并发。本轮覆盖范围内，**buffer 越大越好**。

**最终结论**：第 16 节的“thunder 更差”是 `buffer_per_session=100` 的参数假象；
在 100/1000/3000 三个 buffer 和 1.0/0.6/0.3 三个 KV 点上，buffer 越大、thunder 越强，
buffer=3000 在 span、命中率、preemption、re-prefill 四项上全面优于 KV-full reject。

## 19. `thunder_agent_original`：论文原版调度器的对照

### 19.1 为什么需要它

现有的 `thunder_agent` 是 PSRL 在论文基础上的修正版，不能直接当作“原版算法”引用：
论文的 `MultiBackendRouter` 是**一个**组件，放置和 hang/continue 一起决定；本仓库把
两者拆成了 session scheduler 和 routing strategy。新加的 `thunder_agent_original`
（scheduler）+ 同名 strategy 让调度器也决定首次放置，strategy 只执行调度器写下的
一次性 pin，不自己做任何选择。

实现上的取舍（都是刻意的）：

- 容量用引擎真实 KV（`kv_blocks` / `blocks_used`），不复刻论文的 char-to-token 估算；
- 保留现有 `thunder_agent` 的 shared-prefix credit（论文里 `shared_tokens` 是恒为 0 的死代码）；
- 修掉论文“mark 待暂停时不扣容量、导致一次过度标记”的 bug；
- 候选两档：**新 trajectory 先于 hung 的 tool-call session**（论文的 `new_program_group` 在
  `acting_group` 前；我们没有 reasoning-pending 那档，因为只做 deferred）；
- `continue_scope` 固定 global、`hang_generate_mode` 固定 deferred。

### 19.2 配置

2 实例、batch 32（256 responses/版本）、5 版本、`workload.trace.n_groups=142`、
`max_concurrent_seqs_per_instance=0`、6 卡 linear 训练（TP1/PP3/DP1/CP2）、
`SIMRL_BACKEND=auto`（策略是 `python_engine_only`）。其余与第 14/18 节相同。
原版跑 `buffer_per_session=1000`，与第 18 节的 `thunder buffer=1000` 同参。

### 19.3 一个决定性的保真修正：ACTIVE program 的 tool return 不走 tick

第一版实现把每个 tool return 都留给下一次 tick 的全局 BFD 重新定位，kv1.0 得到
**22686.4 s / hit 47.9% / prefill computed 280.8M**——比 gate 慢 2.3 倍。

论文里未被暂停的 program 仍是 ACTIVE：tool return 后**立即**回到自己的 backend，
不等 tick、不查容量。现在的 `_resume_from_tool_call` 在 enqueue 之前
`set_pin(rid, instance_id)`，同一个 dispatch 就把它放回原实例。修正后同一配置是
**9154.5 s / 87.7% / 66.3M**。这一条差异值 2.5x，是“最还原”最容易漏掉的一点——
只照着论文的贪心 resume 写，会把最常见的 turn 边界也交给全局打包。

### 19.4 结果

| KV | 臂 | span (s) | hit | prefill computed (M) | preemptions |
|---|---|---:|---:|---:|---:|
| 1.0 | KV-full reject | 9654.8 | 79.4% | 101.0 | 0 |
| 1.0 | thunder buffer=1000 | 8981.8 | 88.6% | — | 3 |
| 1.0 | **thunder buffer=3000** | **7377.7** | **93.2%** | **36.3** | **0** |
| 1.0 | thunder_agent_original b=1000 | 9154.5 | 87.7% | 66.3 | 3 |
| 1.0 | **thunder_agent_original b=3000** | **7459.3** | **92.7%** | **39.0** | **0** |
| 0.6 | KV-full reject | 13469.1 | 68.8% | 162.0 | 1 |
| 0.6 | thunder buffer=1000 | 10696.8 | 84.8% | — | 15 |
| 0.6 | **thunder buffer=3000** | **8623.4** | **92.1%** | **42.2** | **0** |
| 0.6 | thunder_agent_original b=1000 | 10325.1 | 86.2% | 74.0 | 4 |
| 0.3 | KV-full reject | 18414.6 | 50.9% | 236.1 | 25 |
| 0.3 | thunder buffer=1000 | 13059.3 | 82.7% | — | 19 |
| 0.3 | **thunder buffer=3000** | **11378.9** | **90.1%** | **52.8** | **3** |
| 0.3 | thunder_agent_original b=1000 | 12610.0 | 84.6% | 82.6 | 19 |

图：`/apdcephfs_zwfy/share_303760348/lhy/SimRL/outputs/analysis/original_arm/original_vs_thunder.png`
（三个面板：span / 命中率 / prefill 计算量 / preemption；原版只画 buffer=1000 的三个点，
buffer=3000 只在 kv1.0 跑了一次做参数对齐。）

### 19.5 读数

1. **同 buffer 下，原版和 PSRL 变体基本持平。** buffer=1000 时 kv1.0 慢 1.9%
   （9154.5 vs 8981.8），kv0.6 快 3.5%（10325.1 vs 10696.8），kv0.3 快 3.4%
   （12610.0 vs 13059.3）；kv0.6 的 preemption 还更少（4 vs 15）。buffer=3000 时
   kv1.0 只差 1.1%（7459.3 vs 7377.7），preemption 都是 0。
   **算法的差异不是主要矛盾，buffer 才是。**
2. **原版在所有 KV 点都胜过纯 gate**：快 5.5% / 30.4% / 46.0%。hang 本质上是
   一种带 tool-call 预留的准入，容量越紧优势越大，这和 §17/§18 的机制解释一致。
3. **原版剩下的差距是 cache-blind 放置。** prefill 计算量：原版 66.3 / 74.0 / 82.6M，
   PSRL b3000 36.3 / 42.2 / 52.8M。原版的 BFD 在 resume 时忽略 origin（论文如此），
   PSRL 的 `bucketed` 回到原实例；差出来的就是冷 resume 的重算。
4. **路由策略不是混淆项。** 2 实例下 `prefix_aware` 与 `request_num_balance` 对新
   group 的选择逐字节相同（sticky 已处理回来路，全新 group 没有可亲和的缓存）：
   `thunder + global + buffer=1000` 的两个 run，`request.jsonl` md5 完全相同，
   都是 9997.6 s / 85.5%。
5. **全局 resume 只值 ~11%。** 同为 buffer=1000、`thunder_agent`：bucketed 8981.8 /
   88.6%，global 9997.6 / 85.5%。所以原版相对 b3000 的 11–24% 差距里，
   buffer 1000→3000 是主项，global 打包是次项。

### 19.6 结论

- 论文原版是一个**真实有效**的策略：在三个 KV 点上比 KV-full reject 快 5.5–46%，
  且它的 hang/continue 机制在紧容量下退化得更平滑（命中率 87.7 → 84.6，
  gate 是 79.4 → 50.9）。
- 它的短板是放置完全 cache-blind：resume 走全局 BFD、忽略 origin。在长上下文
  agentic 负载上，PSRL 变体的 `bucketed` 续跑 + prefix-aware 放置 + 更大的
  `buffer_per_session` 才把缓存命中率从 ~85% 推到 ~93%。
- **两次“结论反转”都来自实现细节，不是算法**：§16 是默认 buffer=100 太小；
  本节第一版是漏了 ACTIVE program 的 tool-return 快路径。任何“原版更差/更强”的
  结论都必须先把这两点对齐。

### 19.7 sticky 关闭后的对照：prefix-aware 到底值多少

第 19.4 节的 run 都带着 router 级默认的 `enable_trajectory_sticky=true`。这个默认值对**所有**
策略生效，会在策略之前把任何 `instance_id` 非空的请求钉回原实例，所以它同时捆住了
`prefix_aware` 的手脚——返回的 turn 根本轮不到策略来选。要测 prefix-aware 的作用，
必须把它关掉（对比命令里传 `rollout.router.enable_trajectory_sticky=false`；
`swe_gym_7b.sh` 的默认不动，否则会静默改写之前所有臂的语义）。

buffer=3000，其余同 19.2，三个臂都不开 sticky：

| KV | 臂 | span (s) | hit | prefill computed (M) | preemptions |
|---|---|---:|---:|---:|---:|
| 1.0 | thunder + prefix_aware | **7377.7** | 93.2% | 36.3 | 0 |
| 1.0 | thunder + request_num_balance | 16126.7 | 66.5% | 180.0 | 3 |
| 1.0 | thunder_agent_original | 7459.3 | 92.7% | 39.0 | 0 |
| 0.3 | thunder + prefix_aware | **11378.9** | 90.1% | 52.8 | 3 |
| 0.3 | thunder + request_num_balance | 19603.4 | 60.4% | 211.2 | 17 |
| 0.3 | thunder_agent_original | 11445.0 | 90.9% | 48.7 | **1** |

读数：

1. **prefix_aware 是 sticky 的替代品，不是叠加项。** sticky 关闭后，它的两个点分别是
   7377.7 / 11378.9，与 19.4 节 sticky 开着的 `thunder b=3000` **逐位相同**。
   它选到的实例和 sticky 钉的实例是同一个；上一节“prefix ≈ rnb、md5 相同”正是因为
   sticky 先一步把返回的 turn 固定住了。
2. **没有任何亲和时（rnb），span 翻倍**：kv1.0 2.19x（16127 → 7378），kv0.3 1.72x
   （19603 → 11379）；命中率掉到 66.5% / 60.4%，prefill 计算量 180M / 211M
   （对 prefix 的 36M / 53M）。这就是“缓存亲和”在这个负载上的价值。
3. **原版不开 router sticky 也能追平 prefix_aware**：kv1.0 慢 1.1%（7459.3 vs 7377.7），
   kv0.3 慢 0.6%（11445.0 vs 11378.9），命中率 92.7% / **90.9%**，kv0.3 的
   preemption 还更少（1 vs 3）、prefill 更少（48.7M vs 52.8M）。原因是论文的 ACTIVE
   规则本身就是“亲和”：未暂停的 program 在 tool 返回后回自己的 backend，只有被
   pause 过的才走全局 BFD。**它的 sticky 是算法的一部分，不来自 router 开关。**
4. **把 ACTIVE 规则也拿掉（完全非 sticky）就是 19.3 的修正前版本**：kv1.0
   22686.4 s / 47.9%，比 prefix_aware 慢 3.1x。所以原版能站住，靠的正是这条规则；
   “每个 turn 都全局重放”在长上下文里不可行。

结论：**在 buffer 和 sticky 两个条件对齐后，新老 thunder 基本是平手，差别在实现路径**——
老的是“prefix_aware + bucketed resume”，新的是“ACTIVE 回原实例 + paused 走全局 BFD”。
两者表达的是同一个要求：已经缓存的 turn 要回到它的前缀所在的实例。
