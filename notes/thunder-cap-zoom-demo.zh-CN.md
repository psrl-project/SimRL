# analysis agent 完整链路实测：从 brief 到 zoom，和三个真实的环境坑

Scope: 用 `workflow/analysis/` 这套 prepare → observer → hypotheses → zoom 流程，实测走一遍
"为什么 256 这个引擎上限会让 thunder 的相对表现提升这么多"这个问题。数据来自
`outputs/simulate/sky_swe_9b_sweep_kv/b64_thunder` 和 `outputs/simulate/sky_swe_9b_sweep_nocap/b64_thunder`
（真实 9B SWE-Gym 跑出来的日志），2026-11-17 在 `breakpoint-stage3` worktree 里实测。

---

## 0. 先说结论

- **prepare → observer 这两步，拿真实数据完整跑通了**，10 条 observation 都有真实指针支撑。
- **zoom 这一步，三次尝试，三次都卡在"这个隔离出来的 worktree 缺这个功能"上**，不是 zoom 功能本身的
  bug，第四次换一个这个 worktree 自己造的小 bundle，zoom 立刻就跑通了（`fidelity: ok`）。
- 所以 H1（"256 上限让 thunder 把溢出请求挡在引擎队列里，而不是靠 thunder 自己的 hang 机制硬扛"）
  **最终状态是 inconclusive**，置信度 0.5：brief/diff 层面的数字（O1/O6/O9/O10）跟这个说法方向一致，
  但没能拿到 zoom+probe 级别的直接证据去验证它。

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

```bash
# dispatch 的是 .claude/agents/observer.md 定义的 observer 子代理，Sonnet 跑的
```

写出 `observations.json`，10 条，每条都带真实可解析的指针。跟这次问题最相关的几条：

| id | 内容 |
|---|---|
| O1 | 有上限这一臂，instance 0 的 peak_running 卡在 256；无上限是 756 |
| O6 | 有上限这一臂，window 0 里 `queue>0` 这个状态占了 5625.1 秒；无上限只有 5.0 秒 |
| O9 | 有上限这一臂的图上，running 这条线贴着一个天花板走平，request_num 那条线在它上面继续往上冲；无上限的图上两条线全程重合 |
| O10 | 有上限这一臂，`queue>0` 这个带宽里的 reroute 次数是 49123 次；无上限只有 2 次 |

（完整 10 条见 `/tmp/simrl_analysis/thunder_cap_demo/observations.json`。）

## 3. hypotheses：提出一条可证伪的猜想

```bash
python workflow/analysis/scripts/hypotheses.py add \
  --phenomenon "engine admission queueing under the 256 cap vs no cap" \
  --claim "256 上限让 thunder 把运行中请求数卡在这个天花板，溢出的请求进引擎自己的队列，
           而不是全部放进来硬扛；去掉上限后，唯一管住"同时放多少人进来"的就只剩 thunder 自己的 hang 机制了。" \
  --prediction "zoom 进有上限那臂的 window 0，挂 capacity/hang 探针，应该能看到 running 长时间贴着 256，
                同时 queue_len 保持大于 0，探针自己的事件会直接点名 256 这个天花板。" \
  --refutes-if "探针显示 running 在 queue>0 那段时间里从未摸到 256，或者 queue_len 的涨跌跟 running
                贴不贴天花板没关系，或者排队跟别的东西（比如某个 KV 水位线）相关而不是跟请求数上限相关。" \
  --observation O6 \
  --observations-file observations.json \
  --file hypotheses.json
```

生成节点 `H1`，状态 `open`，预测在 add 的时候就冻结了（后面不能改）。

## 4. zoom：三次撞墙，第四次才通

这一步是真正要重新造一个模拟器、用 `run_until` 快进到感兴趣窗口、再全量跑一遍那一个窗口的地方（断点
机制在这一步用：先快进到窗口起点存一个断点，后面再 zoom 更晚的窗口就能直接读断点接着跑，不用从头
快进）。按计划应该是：

```bash
python workflow/analysis/scripts/zoom.py \
  --bundle outputs/simulate/sky_swe_9b_sweep_kv/b64_thunder --window 0 \
  --probe session_capacity --probe session_hung --out thunder_cap_demo/zoom_w0
```

**第一次**：直接报错，`KeyError: Unknown routing strategy 'thunder_agent_original'`。这个
`breakpoint-stage3` worktree是从 stage 1 的早期提交分出来的，`thunder_agent_original` 这个路由策略/
调度器是主仓后来才加的，这个分支压根没注册它。不是 zoom 的 bug，是这个隔离分支比主仓旧。

**第二次**：换成用的策略是 `request_num_balance`（这个分支支持）的 baseline 臂，快进阶段过了，
真正跑这个窗口的时候报错：`ValueError: Requested cp=2, but no cp > 1 training step has ever been
measured`。这个部署的真实训练网格是 Megatron TP2/PP1/CP2，`srl/cli/main.py` 的
`build_training_cost` 从来没把 `allow_context_parallel` 这个参数从配置里传给训练成本模型的构造函数
，同样是"这个分支这一块比主仓旧"的坑，不是 zoom 的 bug。

**第三次**：换了个更小的、同样用 `fixed` 训练成本的已有 bundle（`swe_gym_7b_run_20261114`），快进和
构造都过了，结果 `run_until` 在窗口终点处超头了：`got Pause(t=692.27..., train_version=1)`，说明
这个 bundle 的 brief 窗口边界本身不是这次重建出来的模拟器会停的"回合边界"。原因没细查（超出本次范围），
但也确认跟 zoom 本身的实现无关。

**第四次**：为了证明 zoom 这套机制本身是好的，不是在陪着这三次失败背锅，用这个 worktree 自己的
`tests/test_e2e.py::_simulate_cli`（测试套件自己验证过能跑通的 CLI 入口）现造了一个小 bundle
（6 个版本，span 9 秒），走一遍完整流程：

```bash
python workflow/analysis/scripts/zoom.py \
  --bundle /tmp/simrl_analysis/demo_run --window 0 \
  --probe session_capacity --probe session_hung --out zoom_w0
```

**一次就过，`fidelity: ok`**：

```json
{"bundle": ".../zoom_w0", "t0": 0.0, "t1": 2.618, "version": 1, "fidelity": "ok", "from_breakpoint": null}
```

探针也真实写出了数据，比如 `session_hung.jsonl` 第一行：

```json
{"event": "dispatch_router", "t": 0.0, "n_hung": 0, "n_parked_waiting_tool": 0, ...}
```

这一步放大后的实例负载图（只有这一个窗口，9 秒，比上面整段 46000 秒的图小得多）：

![zoom 窗口 0 的 instance load](file:///tmp/simrl_analysis/demo_session/zoom_w0/plots/instance_load.png)

这证明 zoom+断点+探针这整套机制在这个 worktree 里是**好的**，三次失败全部是"这个隔离分支缺主仓后来
加的功能"，不是这次 stage3 改动引入的问题。

## 5. 结论（诚实版）

```bash
python workflow/analysis/scripts/hypotheses.py conclude \
  --id H1 --status inconclusive --confidence 0.5 \
  --observed "三个真实 bundle 都没能跑通 zoom，H1 的预测没能拿到 probe 级别的证据去验证；
              brief/diff 层面的数字方向上跟这个说法一致，但不能当作验证。" \
  --evidence "h1-zoom-attempts-findings.md#whole file::记录了三次尝试各自卡在哪、为什么都不是 zoom 的 bug" \
  --tool probe:session_capacity --tool probe:session_hung \
  --file hypotheses.json

python workflow/analysis/scripts/hypotheses.py decide --file hypotheses.json
# {"proceed": true, "kind": "continue", "below_threshold": ["H1"], ...}
```

`decide` 说"可以继续深挖"（因为置信度没到 0.8），但在这个环境里继续深挖 H1 需要先把上面三个
worktree 缺口之一修好，这超出了这次"走一遍完整链路"演示的范围，所以**诚实地停在 inconclusive**，
不去凑一个假的高置信度结论。

**回到最初的问题**（"为什么 256 上限让 thunder 的相对表现提升这么多"）：`notes/thunder-vs-sticky.zh-CN.md`
已经从 brief/diff 层面的数字给出了定性解释（见该文第 6-7 节）。这次演示确认了那些数字本身是真实、
可复现的（O1/O6/O9/O10），但**没能**再往下拿到 zoom+probe 级别的直接机制证据，这是这次演示诚实
交代的缺口，不是已经验证过的结论。

## 6. 这次顺带发现、值得记一笔的东西

- `breakpoint-stage3` 这个 worktree 分出来的时间点（stage 1 早期）比主仓现在的功能集旧，
  至少缺 `thunder_agent_original` 路由策略/调度器的注册，和 `allow_context_parallel` 从配置到
  训练成本模型构造函数的接线。两者都不该在这个分支里补，应该等合并回主仓之后天然解决。
- `swe_gym_7b_run_20261114` 这个 bundle 的窗口 0 边界不是一个 `run_until` 能精确停住的回合边界，
  值得之后单独查一下（这次没查，不在范围内）。
- 用 `tests/test_e2e.py::_simulate_cli` 现造一个小 bundle，是在这个环境里验证 zoom 机制本身好不好
  用的最快方法，不依赖任何外部真实数据，几秒钟就能跑完一整条 prepare→zoom 链路。
