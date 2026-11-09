# 报告：7B SWE-gym 在 KV 贴顶点（kv0.6）的三策略 2×2×2 对照

## 1. 测的是什么

SWE-agent-LM-7B 部署（8 个 rollout 实例，TP1），在 **KV 贴顶** 这一个点上，把三个互相独立的开关做全因子对照：

| 轴 | 关 | 开 |
|---|---|---|
| `rollout.router.enable_trajectory_sticky` | 每次放置都交给路由策略 | 恢复的轮次钉回它上一次所在的实例 |
| `rollout.router.strategy` | `request_num_balance`（部署默认） | `cache_aware_v1`（PSRL 的两个准入 gate 全开，并开启决策诊断） |
| `rollout.session_scheduler` | `passthrough` | `thunder_agent`（tick 5000 ms，`buffer_per_session=100`） |

- 基线：`sticky_rnb`（sticky 开、request_num_balance、无 session scheduler）。
- KV 容量：46,641 blocks × 16 token 的探针容量 × 0.6 = **27,985 blocks/实例（448k token）**，直接钉 `rollout.kv_blocks`，不重新探针。
- 每个 run 2 个版本，32 组 × 8 响应 = 每版本 256 条轨迹。
- 全部走 `examples/simulate/swe_gym_7b.sh`，成本模型、workload trace、训练常数（208 s/步）、容器池上限（512）都是部署的。

## 2. 会话与门禁

- git head `6fd9a4b`，`srl/` 无未提交改动；引擎 `.so` md5 `a9d0e1abc1fcc6ca1c6ab5a8dea3269b`，跑前跑后一致。
- 环境：`env/simrl.sh`（`dryrun-rl`，`PYTHONHASHSEED=0`）。
- 消费集门禁：8 个臂全部 **512 请求 / 7,945,649 token / 0 dropped**，`tokens_per_group` 全是 124,151；2 个版本全部跑完，无 livelock。
- 确定性：基线臂重复跑一次，1805.5100 s vs 1805.5100 s，逐位相同。
- 本点 8 个臂全部通过 `run_completed` / `consumed_groups` / `tokens_per_group` / `treatment_differs`。

## 3. 结果

`vs base` = 基线 span / 本臂 span（>1 更快）。

| 臂 | span (s) | vs base | 命中率 | prefill (s) | prefill 占比 | KV 均值/p95/峰值 | 并发均值/峰值 | hang | continue |
|---|---|---|---|---|---|---|---|---|---|
| **sticky_rnb**（基线） | 1805.5 | 1.0000x | 61.6% | 929.2 | 68.6% | 0.487 / 0.861 / 1.000 | 19.4 / 64 | 0 | 0 |
| **sticky_rnb_thunder** | **962.9** | **1.8751x** | 89.8% | 252.6 | 39.5% | 0.184 / 0.686 / 1.000 | 8.3 / 64 | 320 | 320 |
| sticky_v1 | 1019.2 | 1.7716x | 92.7% | 185.3 | 26.8% | 0.093 / 0.317 / 0.791 | 3.6 / 31 | 0 | 0 |
| sticky_v1_thunder | 1021.8 | 1.7671x | 92.7% | 185.2 | 26.6% | 0.091 / 0.316 / 0.741 | 3.5 / 30 | 17 | 17 |
| nosticky_rnb | 1983.8 | 0.9101x | 18.7% | 1653.1 | 89.7% | 0.679 / 0.971 / 1.000 | 28.4 / 64 | 0 | 0 |
| nosticky_rnb_thunder | 1918.7 | 0.9410x | 22.1% | 1585.8 | 89.5% | 0.617 / 0.959 / 1.000 | 25.4 / 64 | 1074 | 1064 |
| nosticky_v1 | 2125.2 | 0.8496x | 36.5% | 1565.6 | 84.5% | 0.580 / 0.938 / 1.000 | 25.1 / 70 | 0 | 0 |
| nosticky_v1_thunder | 1757.8 | 1.0271x | 30.7% | 1401.4 | 87.6% | 0.641 / 0.939 / 1.000 | 27.8 / 68 | 1033 | 1033 |

## 4. 分析

### 4.1 sticky 决定一切，关掉之后没有任何组合能补回来

关掉 sticky 之后，唯一能压过基线的臂是 `nosticky_v1_thunder`（1.0271x，且只赢 2.7%），其余全部落在 0.85–0.94x。代价直接体现在命中率上：基线 61.6%，关 sticky 后 18.7%–36.5%，prefill 占比从 68.6% 冲到 84.5%–89.7%。换句话说，在贴顶状态下，KV 复用不是"优化项"，而是能不能跑得动的前提。

### 4.2 ThunderAgent 的价值：把 KV 风暴按回去

贴顶时 control 已经跌进 re-prefill 风暴：prefill 929.2 s（占 68.6%），命中率 61.6%，KV 均值 0.487 / p95 0.861。thunder 挂了 320 次、继续 320 次，把这些数字全部拉回来：

| 指标 | control | +thunder |
|---|---|---|
| span | 1805.5 s | **962.9 s（−46.7%）** |
| prefill 秒数 | 929.2 | 252.6 |
| 命中率 | 61.6% | 89.8% |
| KV 均值 / p95 | 0.487 / 0.861 | 0.184 / 0.686 |
| 并发均值 | 19.4 | 8.3 |

机制是它不再让新准入去挤掉 parked 轨迹仍然缓存的 block。收益主体是 prefill：引擎 prefill 时间 929.2 s → 252.6 s，占引擎时间 68.6% → 39.5%；decode 侧只是被更健康的批次顺带加速，不是收益来源。

### 4.3 v1 的准入 gate 与 thunder 是替代品，不是叠加项

- 只开 v1：1019.2 s（1.7716x），**0 次 hang**；
- 只开 thunder：962.9 s（1.8751x），320 次 hang；
- 两个一起：1021.8 s（1.7671x），hang 掉到 **17** 次。

v1 是靠准入 gate 提前把并发压到峰值 30–31（control 是 64），thunder 是靠 hang/continue 动态回收；两者保护的是同一件事（别让新请求驱逐仍被缓存的 prefix），所以一旦其中一个生效，另一个就无事可做。**想要第二笔收益是拿不到的**，叠加反而比单开 thunder 慢 6%。

### 4.4 关掉 sticky 后，v1 也救不回来

`nosticky_v1` 比 `nosticky_rnb` 好（0.8496x vs 0.9101x），但那是从"很差"到"没那么差"，仍比基线慢 17.7%（2125.2 s vs 1805.5 s）。关 sticky 时只有把 gate 和 scheduler 一起打开（`nosticky_v1_thunder`）才勉强追平基线（1.0271x），代价是 1033 次 hang。

### 4.5 新统计量：为什么 v1 选不回原实例

`route_decision` 流把"KV 感知应该回原实例"这个直觉拆成了输入和结果两件事。

**sticky 开着时，策略根本没得选。** `Router._candidates` 在策略之前就把候选缩到被钉住的那 1 个实例（15,480/16,248 次放置的候选集大小为 1，另 768 次是首轮放置、候选集 8）。`select()` 只能返回 0，于是"回到原实例"100% 成立、`best-hit` 与 `chosen` 恒等，两个 tokens-lost 列都是 ~0。这一臂里 v1 的放置规则是结构性空操作，全部效果来自准入 gate：它把峰值并发从 64 压到 31，从而避免 KV 风暴——和 thunder 保护的是同一件事，这也是 4.3 里两者不叠加的原因。

**关掉 sticky 后，v1 有 8 个候选，直觉成立但策略不照做：**

| 臂 | 恢复轮次 | best-hit 就是原实例 | 实际放回原实例 | 在 best 是原实例时仍选它 |
|---|---|---|---|---|
| nosticky_v1 | 15,476 | **80.9%** | **27.5%** | 30.9% |

原因有两个，都能从分支占比直接读出来：

| 臂 | 放置数 | imbalance 覆盖 | 打分通过 | 整支被 gate 拒 | 冷启动 | 被拒的 dispatch 次数 | imbalance 平均丢 token | gate 平均丢 token |
|---|---|---|---|---|---|---|---|---|
| nosticky_v1 | 16,244 | 16.5% | 61.7% | 19.2% | 2.6% | 16,719 | 6,194 | 6,031 |

1. **imbalance 覆盖先于打分。** 本点它占 16.5% 的放置，子条件全部是 `load_spread`（2,650 次；`usage_spread` 只有 25 次）——即**按请求数**的极差（max−min>16 且 max>1.5×min）触发，从来不是 KV usage。每次平均丢掉约 6.2k 个本可命中的 token。
2. **准入 gate 否掉最高分候选。** 整支被判掉的占 19.2%（每次 avg 6.0k token），另外还有相当一部分藏在 `scored` 分支里（argmax 被拒后顺延到次优候选，分支名不变，平均丢 2.4k），所以"gate 只损失 19.2%"是低估。

净效果：命中率 18.7%（nosticky_rnb）→ 36.5%（nosticky_v1），离 sticky 的 61.6% 还差得远。

## 5. 结论与边界

1. 贴顶时最该做的是 **sticky + thunder_agent**（1.875x）；不要同时叠 v1 的 gate，两者是替代关系。
2. v1 的放置规则只有在关掉 sticky 时才会真正运行，而那时它被 `load_spread` 主导，命中率只能追回一部分；想让 cache 打分生效，必须先把这条按请求数的覆盖关掉或抬高阈值。
3. **这 1.875x 里很大一部分是冷启动。** 同一部署同一 trace 在 31k blocks 上做过 4 版本分解：control 各批 [1124, 380, ≤208, 385] s vs thunder [341, 371, ≤208, 385] s——第一批差 −69.7%，第 2–4 批合计只差 −0.9%（训练 208 s/步成为关键路径）。本报告是 2 版本，所以数字反映的是"冷启动 + 第一批"的收益，生产稳态下的收益要小得多。
4. 只测了一个部署（TP1、8 实例、block 16）、一份 trace、一个容量点；没有 seed 抖动（run 是确定性的，重复跑逐位相同）。
5. 命中率与 tokens-lost 都是 placements-only 口径：`refused` 是 dispatch 尝试次数（重试计入、不参与任何百分比），与本报告的放置统计严格分开。

## 6. 产物与复现

- 驱动：`workflow/validate/experiments/swe_gym_7b_factorial.py`（跑分与解析，`--reparse` 可从已有目录重建 `results.json`）。
- 结果：`outputs/simulate/swe_gym_7b_factorial/kv0.60_*/`（每次 run 的 `run.log` + `logs/`，含 `route_decision.jsonl`）。
- 汇总：`outputs/simulate/swe_gym_7b_factorial/results.json`。
- 复现：`python workflow/validate/experiments/swe_gym_7b_factorial.py --points kv0.60 --versions 2 --repeat-baseline`。
