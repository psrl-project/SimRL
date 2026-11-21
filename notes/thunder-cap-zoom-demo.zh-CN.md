# analysis agent 完整链路实测：从 brief 到 zoom，和三个真实的环境坑（后续已解决）

这是一份按日期保存的实测记录，文中的 `zoom.py` 命令是照当时的写法裸跑的，原样照抄在今天会因为 `CodeMismatch`
失败，能跑通的写法是 `python workflow/_shared/scripts/workspace run <workspace> -- python
workflow/analysis/scripts/zoom.py ...`，`<workspace>` 是 bundle 的 `manifest.json` 里 `code.root` 指的那个 workspace，主 checkout 写 `root`。

Scope: 用 `workflow/analysis/` 这套 prepare → observer → hypotheses → zoom 流程，实测走一遍
"为什么 256 这个引擎上限会让 thunder 的相对表现提升这么多"这个问题。数据来自
`outputs/simulate/sky_swe_9b_sweep_kv/b64_thunder` 和 `outputs/simulate/sky_swe_9b_sweep_nocap/b64_thunder`
（真实 9B SWE-Gym 跑出来的日志），2026-11-17 在 `breakpoint-stage3` worktree 里实测。

---

## 0. 先说结论（最终版）

- **整条链路（prepare → observer → hypotheses → zoom → conclude → synthesize）最终在真实数据上走通了。**
- 第一轮：zoom 三次撞上"这个隔离 worktree 比主仓旧"的环境坑（见第 4 节），第四次用临时小 bundle
  证明了 zoom 机制本身是好的，但当时没能在真实 thunder bundle 上拿到证据，H1 只能诚实地停在
  inconclusive（置信度 0.5）。
- **之后把主仓新提交的 `thunder_agent_original` 实现合并进这个 worktree**（见第 5 节），第四次
  重试直接在真实 `b64_thunder` bundle 上 zoom 成功，拿到了 H1 预测的直接证据：running 卡在 256、
  同时引擎队列真的堆了起来（峰值 3072），thunder 自己的 hang 机制也在同一段时间里在动。
- 最终结论：**H1 的预测在子节点 H2 上被真实数据确认（置信度 0.85，未被下调）**，H1 本身作为
  "brief 层面数据不够、当时拿不到证据"的历史记录保留，不改写，用 `erratum` 指向 H2。

---

## 1. prepare：把两份几十万行的日志压成概况

```bash
python workflow/analysis/scripts/prepare.py \
  --bundle outputs/simulate/sky_swe_9b_sweep_kv/b64_thunder \
  --ref-bundle outputs/simulate/sky_swe_9b_sweep_nocap/b64_thunder \
  --out thunder_cap_demo
```

两个 bundle 各自生成了 `brief.json`（按 10 个训练窗口 × 4 台实例切好的统计）和
`plots/instance_load.png`，外加一份 `diff.json` 逐项对比两边的数字。这一步本身遇到了四层叠加的
性能 bug（已经在同一分支的另外三个 commit 里修完，不在这篇笔记范围内），修完之后两个 bundle 一起建完
只要 94 秒。

**整体负载曲线**（有 256 上限这一臂）：

![thunder 整体 instance load](file:///apdcephfs_zwfy/share_303760348/lhy/SimRL/outputs/simulate/sky_swe_9b_sweep_kv/b64_thunder/plots/instance_load.png)

## 2. observer：读 brief + 图，指出哪里值得深挖

写出 `observations.json`，10 条，每条都带真实可解析的指针。跟这次问题最相关的几条：

| id | 内容 |
|---|---|
| O1 | 有上限这一臂，instance 0 的 peak_running 卡在 256；无上限是 756 |
| O6 | 有上限这一臂，window 0 里 `queue>0` 这个状态占了 5625.1 秒；无上限只有 5.0 秒 |
| O9 | 有上限这一臂的图上，running 这条线贴着一个天花板走平，request_num 那条线在它上面继续往上冲；无上限的图上两条线全程重合 |
| O10 | 有上限这一臂，`queue>0` 这个带宽里的 reroute 次数是 49123 次；无上限只有 2 次 |

（完整 10 条见 `/tmp/simrl_analysis/thunder_cap_demo/observations.json`。）

## 3. hypotheses：提出一条可证伪的猜想（H1）

下面这条命令是当时用的旧版 CLI（`hypotheses.py add` 加 `--phenomenon`），后来被 `add-question` 和
`add-hypothesis` 取代，见 `workflow/analysis/hypothesis/AGENT.md`。

```bash
python workflow/analysis/scripts/hypotheses.py add \
  --phenomenon "engine admission queueing under the 256 cap vs no cap" \
  --claim "256 上限让 thunder 把运行中请求数卡在这个天花板，溢出的请求进引擎自己的队列，
           而不是全部放进来硬扛；去掉上限后，唯一管住"同时放多少人进来"的就只剩 thunder 自己的 hang 机制了。" \
  --prediction "zoom 进有上限那臂的 window 0，挂 capacity/hang 探针，应该能看到 running 长时间贴着 256，
                同时 queue_len 保持大于 0，探针自己的事件会直接点名 256 这个天花板。" \
  --refutes-if "探针显示 running 在 queue>0 那段时间里从未摸到 256，或者 queue_len 的涨跌跟 running
                贴不贴天花板没关系，或者排队跟别的东西（比如某个 KV 水位线）相关而不是跟请求数上限相关。" \
  --observation O6 --observations-file observations.json --file hypotheses.json
```

生成节点 `H1`，状态 `open`，预测在 add 的时候就冻结了（后面不能改）。

## 4. 第一轮 zoom：三次撞墙，第四次才通（环境坑，不是 zoom 的 bug）

```bash
python workflow/analysis/scripts/zoom.py \
  --bundle outputs/simulate/sky_swe_9b_sweep_kv/b64_thunder --window 0 \
  --probe session_capacity --probe session_hung --out thunder_cap_demo/zoom_w0
```

**第一次**：`KeyError: Unknown routing strategy 'thunder_agent_original'`。`breakpoint-stage3` 这个
worktree 是从主仓 stage 1 的早期提交分出来的，`thunder_agent_original` 是主仓后来才加的，这个分支
压根没注册它。

**第二次**：换成这个分支支持的 `request_num_balance` 策略（baseline 臂），快进阶段过了，真正跑这个
窗口时报错：`ValueError: Requested cp=2, but no cp > 1 training step has ever been measured`。这个
部署真实训练网格是 Megatron TP2/PP1/CP2，`srl/cli/main.py` 从没把 `allow_context_parallel` 从配置
接到训练成本模型的构造函数，这个坑**合并之后依然没解决**（见第 6 节），跟 thunder 无关，是另一个
独立缺口。

**第三次**：换了个更小的已有 bundle（`swe_gym_7b_run_20261114`），构造过了，`run_until` 在窗口终点
处超头：`got Pause(t=692.27..., train_version=1)`，这个 bundle 自己的窗口边界不是回合边界，原因没细查。

**第四次**：为了证明 zoom 这套机制本身是好的，用 `tests/test_e2e.py::_simulate_cli` 现造了一个小
bundle，一次就过，`fidelity: ok`。这证明前三次失败全部是"这个隔离 worktree 比主仓旧"，不是 zoom
功能的 bug。

## 5. 合并主仓：把 thunder_agent_original 真正接上

主仓那边 `thunder_agent_original` 的真实实现已经攒了一批提交（含 C++ 引擎的 `n_running_after`/
`n_waiting_after` 字段、`SimConfig.max_model_len`、prime_rl 策略等），一直没提交。流程：

1. 先把主仓那批待提交的改动整理成一个 commit（`ae3e768`），纯粹是把磁盘上已有的内容记进 git 历史，
   不改动任何文件内容，安全。
2. 把这个 commit 合并进 `breakpoint-stage3` worktree（`00d5750`）。唯一真冲突在
   `srl/component/rollout/engine_cpp/bindings.cc`：我这边加的是 `StepStat` 的 pickle 支持，主仓加的
   是 `n_running_after`/`n_waiting_after` 两个新字段，手动合并成同时保留两边（pickle tuple 从 12
   个元素扩到 14 个）。
3. 为这个 worktree 重新编译 C++ 引擎（`.so` 是 skip-worktree 标记的本地文件，每个 worktree 各自独立
   编译），确认 88/88 pickle 测试、89/89 zoom 测试全过，`thunder_agent_original` 能正常导入注册。
4. 这个分支反过来快进合并回主仓（`00d5750`，fast-forward，无冲突，因为分支历史里已经包含了主仓的
   最新提交），主仓也重新编译了一遍 `.so`（`8a9e69a`）。

合并前专门确认过：主仓工作目录里当时有一个跑了快两天的模拟进程（不是这次 session 起的），为避免
原地改写它正在用的 `.so` 出问题，先确认该进程可以被中断（用户确认），再执行合并。

## 6. 第二轮 zoom：真实 bundle，一次就过

```bash
python workflow/analysis/scripts/zoom.py \
  --bundle outputs/simulate/sky_swe_9b_sweep_kv/b64_thunder --window 0 \
  --probe session_capacity --probe session_hung --out thunder_cap_demo/zoom_real_w0
```

**合并之后，`thunder_agent_original` 不再报 `KeyError`，整段窗口（0 到 9038.6 秒）直接跑通，
`fidelity: ok`。** 这是本次调查第一次在真实 thunder bundle 上拿到 zoom+probe 级别的直接证据：

- `brief.json` 里，4 台实例的 `peak_running` **全部卡在 256**，窗口内每一段都是如此。
- `router` 这个 section 把窗口自动切成两段：`[0, 5625.1)` 是 `queue>0`（`mean_queue=964.3`，
  `peak_queue=3072`），`[5625.1, 9038.6)` 是 `queue=0`。running 贴着天花板，同一段时间里队列真的
  堆了起来，不是两件互不相关的事。
- `session_hung.jsonl` 显示 hang 机制在 `t=2388.2` 秒就开始动（恰好在 `queue>0` 这一段里），
  `n_hung` 很快涨到 4，说明引擎自己的 256 上限和 thunder 自己的 hang 机制**同时在起作用**，不是一个
  代替另一个。

放大这一个窗口（9038 秒）之后的负载图，跟上面整段 46037 秒的图对比，能直接看到被放大的那一小段：

![zoom 真实窗口 0 的 instance load](file:///tmp/simrl_analysis/thunder_cap_demo/zoom_real_w0/plots/instance_load.png)

## 7. 结论

```bash
# H1 本身保留为 inconclusive（0.5），用 erratum 指向 H2，不改写
python workflow/analysis/scripts/hypotheses.py erratum --id H1 \
  --text "真实证据后来在 H2 里拿到了，见 H2。" --file hypotheses.json

# H2：挂在 H1 下面的子节点，预测跟 H1 完全一致（冻结过的，不是看了数据之后现写的），
# 用真实 zoom+probe 数据确认
python workflow/analysis/scripts/hypotheses.py conclude --id H2 \
  --status confirmed --confidence 0.85 \
  --observed "peak_running 全部卡在 256；queue>0 段 mean_queue=964.3, peak_queue=3072；
              hang 在同一段时间内被触发" \
  --evidence "zoom_real_w0/brief.json#/windows/0/sections/rollout/segments::peak_running=256" \
  --evidence "zoom_real_w0/brief.json#/windows/0/sections/router/segments/0::queue>0 段的数字" \
  --evidence "zoom_real_w0/logs/probe/session_hung.jsonl#t=2388.19::第一次 hang" \
  --tool probe:session_capacity --tool probe:session_hung --file hypotheses.json

python workflow/analysis/scripts/hypotheses.py synthesize \
  --rests-on H2 --unresolved H1 --confidence 0.85 \
  --verdict "O1::explained" --verdict "O6::explained" ... \
  --file hypotheses.json
```

`synthesize` 返回置信度 **0.85，没有被下调**（`capped: false`），因为真正支撑这个结论的只有 H2，
H1 被明确列在 `unresolved` 里，不参与置信度计算。

**回到最初的问题**（"为什么 256 上限让 thunder 的相对表现提升这么多"）：256 上限给了引擎自己一个
明确的准入天花板（running 卡在 256，溢出的显式排队），thunder 的 hang 机制是在这个天花板**之上**再
管一层，不是替代它；去掉上限之后，hang 就成了唯一的控制手段，要做的工作陡增（对应 O1/O5/O9 里
hang 次数、`mean_held` 的巨大差异），这正是 thunder 相对优势在无上限场景下收窄的地方。这个解释现在
不只是 brief/diff 层面数字方向一致，而是有 zoom+probe 级别的直接证据支撑。

## 8. 这次顺带发现、值得记一笔的东西

- `breakpoint-stage3` 这个 worktree 分出来的时间点（stage 1 早期）比主仓当时的功能集旧，缺
  `thunder_agent_original` 的注册，合并主仓最新提交后已解决。
- `allow_context_parallel`（cp=2 训练）这个接线缺口**合并之后依然没解决**，不属于 thunder
  相关的工作，需要单独跟进。
- `swe_gym_7b_run_20261114` 这个 bundle 的窗口 0 边界不是一个 `run_until` 能精确停住的回合边界，
  值得之后单独查一下（这次没查，不在范围内）。
- 用 `tests/test_e2e.py::_simulate_cli` 现造一个小 bundle，是在环境缺功能时验证 zoom 机制本身好不好
  用的最快方法，不依赖任何外部真实数据。
- `hypotheses.py` 的 `erratum` 只能给已结论的节点追加说明文字，不能改写 `status`/`confidence`；
  "之前证据不够，后来真实数据确认了"这种情况，正确做法是在原节点下面挂一个子节点，用完全相同
  （冻结过的）预测去测，而不是改写原节点。
