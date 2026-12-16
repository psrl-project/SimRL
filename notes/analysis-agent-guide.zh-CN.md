# validate 与 analysis 两个 agent 是怎么搭的

这份文档写给第一次接触这套东西的人。读完你应该能回答四件事。两个 agent 各管什么，analysis 怎么做到可以自己加新功能，agent 加的东西放在哪，以及怎么亲手加一个并跑通。

所有数字和输出都来自 2026-11-09 在这台机器上的一次真实运行，不是推演。

如果你读完觉得 probe 和 reader 是怎么"插"进去的还是抽象，直接看 `notes/plugin-walkthrough.zh-CN.md`。那份只做一件事：用真实代码和真实输出，一步一步演示一个 probe 和一个 reader 怎么被登记、怎么介入运行。

---

## 0. 先说结论：搭到哪了

| 部分 | 状态 |
|---|---|
| validate 单元（跑实验，判断快不快，带门禁） | 可用 |
| analysis 单元（重放一次运行，解释时间花在哪） | 可用，已用真实数据端到端走通 |
| 三条扩展缝：reader（读日志）、probe（写日志）、figure（画图） | 可用，有测试，有示例 |
| 权限规范和机械检查（`tier_check.py`） | 可用 |
| 共享 lessons | 可用 |
| analysis 自己往下深挖的假设树（`hypotheses.py`） | 已改为问题/假设交替的树，由独立的 hypothesis subagent 提问和判结论。端到端验收见 thunder × cap 重跑 |
| 入口泛化（row/script/bundle）与观察步骤（observer、observations.json） | 可用，有测试；还没有用新协议在真实对拍场景上端到端重走 |

下面这些是**没做完**的，我不想让你以为做完了：

1. **新流程还没有真实跑过。** 主会话当调度者、`analysis-runner` 只跑机械步骤，这在设计上已经堵住了"一个 agent 一个上下文里把 observer 和 hypothesis 都演了"这个缺口，但按新流程从头到尾真实派发一次还没做。之前我跑的是 `examples/diagnosis/run_example.py`，它调用的就是子代理会调用的那组函数，但"子代理自己读 SKILL.md、自己决定写什么 reader"这一环没有实际跑过。
2. **往 `simulator.py` 里插一行（tier 1）的"无扰动证明"脚本没写。** `tier_check.py` 只会标出"这个改动需要证明"，证明本身要人手做。
3. **置信度是 agent 自报的。** 机械检查只保证有证据指针、预测先于结论，保证不了置信度本身准确，所以 `converged` 只有 hypothesis subagent 能宣布。

---

## 1. 为什么要两个 agent

SimRL 是一个仿真器，用来回答"换一种调度策略，强化学习训练会不会更快"。回答这类问题最容易犯两种错：

* **数字不可信。** 基线用的是旧结果，两次比较处理的数据不一样，运行提前停了但分母也跟着变小，开关根本没接上代码却被当成"没效果"。
* **只知道结果，不知道原因。** 快了 5%，但不知道是因为什么快的，下一步该改什么。

所以拆成两个角色，而且故意互相不知道对方：

| | validate | analysis |
|---|---|---|
| 回答 | 这个改动**是不是真的更快** | 一次运行里时间**花在哪、谁在等谁** |
| 产出 | 一张通过门禁的结果表 | 一份诊断（`diagnosis.json`、图、报告） |
| 绝对不做 | 解释原因 | 声称"变快了" |
| 能改代码吗 | **完全不能**，只写实验脚本 | 只能**新增文件**，不能改已有文件 |
| 日志 | 不写，为了快 | 全写，为了看清楚 |

两者之间只通过一个文件交接：

```
你/主会话
   │  "这个开关值不值得"
   ▼
validate ──跑真实仿真，过门禁──▶ outputs/simulate/<实验>/summary.json
                                        │  （每一行带着"怎么重放我"的信息）
   ┌────────────────────────────────────┘
   ▼
analysis ──重放那一行，打开全部日志，读日志──▶ outputs/analysis/<实验>/<行>/diagnosis.json
   │
   ▼
你/主会话读诊断，决定下一个改动，回到 validate
```

两个 agent 从不互相调用，由你（或主会话）来决定下一步。

---

## 2. 几个必须先懂的词

**telemetry（遥测日志）**：仿真器跑的时候可以往磁盘写日志。每一类记录写进一个独立的 `.jsonl` 文件，叫一个"流（stream）"。比如 `request` 流记录每个请求什么时候被准入、什么时候完成，`train` 流记录每个训练步什么时候开始结束，`instance/0` 流记录第 0 号推理实例的占用情况。

**sweep 与 rerun**：sweep 是 validate 一口气跑很多个点，不写日志，只要最终的时间和几个指标。rerun 是 analysis 把其中**一个点原样重新跑一遍**，这次写全部日志。仿真器是确定性的，所以重放必须得到和原来**逐位相同**的结果。

**fidelity（保真）门禁**：重放完立刻把九个关键数字（总时间、消费的 token 数、并发数等）和原来那一行逐个比较。有一个对不上就停下，因为那样诊断的就不是同一次运行了。这是整套设计里最重要的一道保险。

**span 与 idle**：span 是整个训练从头到尾的仿真时间。每个训练步开始前，训练要等 rollout 产出够一批数据，这段空等就是 idle。

**binding request（卡住的那个请求）**：一个训练步需要一批请求都完成才能开始，最后一个完成的请求决定了训练什么时候开始，它就是这一步的 binding request。

---

## 3. analysis 是怎么工作的

analysis 的一次工作是这样一条流水线：

（不管问题是"这一次跑和参照差多少"，还是"扫过的哪些行该深挖"，都要先用
workflow/analysis/scripts/prepare.py 的 --row/--script/--bundle 准备 bundle、跑 observer、写
observations.json，再进入下一步的假设树；单独一个 sweep 行也不例外，不带任何 --ref-*/--expect
地跑一次 prepare.py --row 即可）

```
summary.json
   │ ① pick_rows.pick    挑最多 6 行来诊断（每个点的最好对照，加最差、最好、最典型的处理）
   ▼
一行
   │ ② rerun.run         用这一行里记的脚本和参数重新跑，写全部日志，可选地挂上 probe
   ▼
重放结果 + /tmp/.../trace/ 下的日志
   │ ③ rerun.fidelity    和原来那一行比九个数字，不一致就停
   ▼
   │ ④ diagnose.write    依次运行一组 reader，各自往 diagnosis.json 里加一块，然后画图
   ▼
diagnosis.json + figures/
   │ ⑤ hypothesis subagent 先刨根写 dossier.md → 一轮 → 主会话跑测试 → 下一轮，每轮末尾 hypotheses.decide
   │ ⓘ observer 子代理      读 brief(s)、diff、instance_load 图，写 observations.json，
   │                        在任何假设之前
```

④ 里原来是写死的四五个计算，现在拆成了一个个 reader。默认有三个：

| reader | 产出 |
|---|---|
| `attribution` | 每个训练步等了多久，卡住它的请求是谁，这段等待按"请求自己在算、和别人抢、排队、重做预填充、加载权重"拆开占多少 |
| `headroom` | 三种"如果某些请求不受干扰会多快"的乐观上界，只说明潜力的天花板，不说明一定能达到 |
| `fleet_state` | 每次空等期间各推理实例有多忙，路由器排了多少队，整个运行里各实例负载是否均匀 |

reader 之外还有 probe（往日志里加新的观察）和 figure（画图），下一节讲。

### zoom：任意时间段单独重跑

当 `observations.json` 里某条观察指名了具体的 window，而下一步要写的假设需要在那几个 window 上挂
probe 或者看比 brief 更细的遥测时，先用 `workflow/analysis/scripts/zoom.py` 把那个 window 单独重
跑一遍：

```bash
python workflow/_shared/scripts/workspace run <workspace> -- \
    python workflow/analysis/scripts/zoom.py --bundle <session 里的 bundle> --window <观察给的 index> \
    --probe <假设需要的 probe 名字> [--reader <名字>] [--level standard|full] --out <目录>
```

`<workspace>` 是 bundle 的 `manifest.json` 里 `code.root` 指的那个 workspace（主 checkout 写 `root`）。bundle 记的 `code.fingerprint` 和当前这个 workspace 的指纹对不上时，zoom 会停下并把两个指纹都报出来。

想指定具体的时间段而不是 brief 里的 window 序号时，把 `--window <index>` 换成 `--t0 <秒>
--t1 <秒>`。

`zoom.py` 从 bundle 的 manifest 里记的那份 config 重建仿真器，悄悄快进到这个 window 的开头，打开
全量遥测再跑到结尾，写出来的 `train` 行必须和原 bundle 逐位相同，对不上就报 `ZoomDivergence`。读
zoom 结果的 `brief.json`，挂了 probe 的话再读 `<目录>/logs` 下的 `probe/<名字>` 流，把这些指针当
作假设的证据。

重建前缀这步会在 PARENT bundle 自己的目录下（不在 `outputs/analysis/` 底下，清理 analysis 输出时
不会连带删掉）留一个 `breakpoints/` 缓存目录，记这次重建到 window 开头的断点，给后面再 zoom 晚一点
的 window 时直接续着跑，不用重新从头重建。看哪一段、多长、看几次由 hypothesis subagent 在测试里写
明理由：段越长 log 越庞杂，越难读出东西，早期宽问题可以看整窗，假设越具体段越窄。`--level standard`
可以先用较少的行扫宽段，`--reader` 可以直接在这一段上跑 reader。

什么时候不要用它：`session.json` 里这个 bundle 的 `bundle_zoomable` 是 `false`，就说明它的
manifest 的 source 不是 `sim`（真实的 verl/psrl bundle），或者 source 是 `sim` 但没记 config，
没有东西可以重建，关于它的测试只能用 reader，由 hypothesis subagent 用 `--not-zoomable` 下结论。

---

## 4. reader、probe、figure 各是什么

三者都是"一个文件，一个注册"，对应三种需求。

| 你想要 | 用 | 它做什么 |
|---|---|---|
| 从**已经写出来的日志**里算出一块新结论 | **reader** | 只读，不碰仿真 |
| 日志里**没有**的东西，要在仿真跑的时候记下来 | **probe** | 在仿真某些时刻看一眼，写进自己的新日志流 `probe/<名字>` |
| 把已有结果画成图 | **figure** | 读结果，画一张 PNG |

agent 写出来的这些文件放在哪，见第 6 节。

判断用哪个很简单：想要的数据**已经在日志里**就用 reader，**不在**才用 probe。比如"训练在等哪些组"，请求流里本来就有，用 reader。"每次更新权重时有多少完成的请求在等同组的兄弟"，没有任何日志记过，用 probe。

### 为什么 `telemetry/` 下面也有一个 probe？

因为 probe 的本质是**写日志**，而写日志这件事属于 telemetry 这一层。分两处放是这样分工的：

* `srl/telemetry/probe.py`：probe 的**机制**。定义 probe 长什么样、怎么挂到一次仿真上、怎么写进 `probe/<名字>` 流、怎么保证它不碰仿真。这是固定的底座，agent 不能改。
* `srl/diagnosis/probes/`：**认定值得留下的**具体 probe。agent 自己写的先放在 `workflow/analysis/experiments/probes/`，认定重要了才搬过来，见第 6 节。

reader 在 `diagnosis/` 下，因为它是**读**日志，属于诊断这一层。读和写分在两层，正是你当时说的"读 log 和写 log 两种可插拔"。

---

## 5. 真的不需要改源代码吗？

**对于 reader 和 figure，完全不需要，这点毫无疑问。** 它们只读已经写出来的数据。

**对于 probe，在大多数情况下也不需要，但有边界，我说清楚。**

### 机制：不改源文件，运行时包一层

Python 允许在运行时把某一个对象上的方法换掉。`attach_probes` 就是这么做的：

```python
original = sim._publish_weights                 # 取出原来的方法
def hooked(*args, **kwargs):
    result = original(*args, **kwargs)          # 先让原来的方法完整地执行
    bus.fire("publish_weights")                 # 执行完了，再叫 probe 来看一眼
    return result                               # 原样把返回值交出去
sim._publish_weights = hooked                   # 只替换这一个仿真对象上的，源文件一个字没动
```

所以 probe **永远在原方法执行完之后才运行**，不会改变原方法做什么，也没有改 `simulator.py`。

### 边界：只能在 12 个固定时刻看

probe 只能订阅这 12 个事件：`run_engine`、`publish_weights`、`finish_training`、`collect`、`consume_batch`、`emit_inventory`、`admit_group`、`dispatch_router`、`stage`、`start_training`、`discard`、`result`。它们对应仿真器里 12 个方法"返回之后"的那一刻。

**故意没有**"决定放哪个请求""决定取哪一批"这类方法，因为包住一个会做决定的方法，就等于参与了决定，不再是单纯观察。

### 如果要看的时刻不在这 12 个里

那就要真的往 `srl/simulator/simulator.py` 里插一行（我们叫 tier 1）。规矩是：

* 只能**新增**一行，不能改、不能删已有的行。
* 这一行必须是 `self._probe("名字")` 这种单纯的观察调用。不能出现 `if`、赋值、`return` 这类会影响控制流的东西。
* 缩进必须和旁边已有的日志语句一致，保证它和日志语句在同一层。
* `tier_check.py` 会逐行检查，不符合就拒绝。
* 然后还需要做一次"装了这一行但不挂 probe，结果必须和装之前逐位相同"的证明。**这个证明的脚本我没写**，目前要人手做。

这条路是后备方案。能用 probe 就别插代码。

### probe 为什么不会悄悄改变仿真

三层保护：

1. probe 拿到的 `RunSnapshot` 是个句柄，调它的方法返回的是**冻结的副本**，拿不到仿真器自己的对象，改不了。
2. probe 只能通过 `emit` 写自己的 `probe/<名字>` 流，不能写别的流。
3. 重放时挂着 probe 跑完，还要过第 3 节的 fidelity 门禁。probe 一旦动了运行，九个数字对不上，立刻被抓住。

有一个口子要如实告诉你：`RunSnapshot.raw` 会直接把仿真器本身交给 probe，作为"副本不够用"时的后备。通过它是**能**写坏仿真的，没有任何东西阻止，唯一的防线就是上面第 3 条的 fidelity 门禁。我专门写了一个故意改时钟的 probe 做测试，确认门禁确实能抓到。

---

## 6. agent 自己写的东西放在哪

和 validate 的做法一样：**agent 生成的东西先当中间产物，放在 `workflow/` 下面，不进 `srl/`。** 其中有价值的，由人判断之后再沉淀进 `srl/diagnosis/`。

| 它是什么 | 放哪 | 在 git 里吗 |
|---|---|---|
| agent 写的 reader | `workflow/analysis/experiments/readers/<名字>.py` | 不在（被 gitignore） |
| agent 写的 probe | `workflow/analysis/experiments/probes/<名字>.py` | 不在 |
| agent 写的图 | `workflow/analysis/experiments/figures/<名字>.py` | 不在 |
| 重放用的驱动脚本、一次性分析脚本 | `workflow/analysis/experiments/<名字>.py` | 不在 |
| 诊断报告 | `workflow/analysis/reports/<日期>-<主题>.md` | 在 |
| 诊断结果和图 | `outputs/analysis/<实验>/<行>/` | 不在 |
| 重放写的原始日志 | `/tmp/simrl_analysis/<workspace>/<实验>/<行>/` | 不在，故意放本地盘 |
| 学到的坑 | 追加到两份 `lessons.md` | 在 |
| **沉淀下来的** reader | `srl/diagnosis/readers/` | 在 |
| **沉淀下来的** probe | `srl/diagnosis/probes/` | 在 |
| **沉淀下来的** figure | `srl/visualizer/figures/` | 在 |

重放日志路径里的 `<workspace>`，是命令所在的 dev workspace 的名字；用 `run root` 跑时，是主 checkout 的目录名（`identity.scratch_root()` 给出 `/tmp/simrl_analysis/<workspace>`）。所以两个 workspace 重放同一行，不会互相覆盖日志。`observe.py run` 会打印它写日志的目录，`observe.py read` 只在自己这个 workspace 的目录里找日志，所以要在同一个 workspace 里跑；换了别的 workspace，它会退出码 2 并且什么都不创建，尽管 `outputs/` 里的保真记录是共享的。

分析脚本在运行时会自动加载 `experiments/readers/`、`probes/`、`figures/` 里的所有文件（`rerun.py` 加载 probe，`diagnose.py` 加载 reader 和 figure），所以 agent 写好一个文件就能用，不用登记，也不用改别的文件。

### 报告怎么写

诊断报告是按 `workflow/analysis/reference/report.md` 的骨架写的，那份骨架是给人看的，不是给机器看的。几个硬规则：

- **开头一段就是答案**：不出现符号、路径、日志字段名，最多一个数字，而且要说成占比（"约三分之一"）。读不出声来给没跑过这个 run 的人听，就是没写完。
- **第 2 节是因果链**，不是发现清单。每一环都要有主语（trainer、rollout fleet、buffer、router）和支撑它的那一个事实。没有主语的"环"不是环。
- **第 3 节写"还考虑过什么、被什么否掉了"**，包括一开始最像的那个候选。看不到明显解释为什么错，读者不会相信对的那个。
- **符号统一在第 5 节按首次出现顺序定义**，正文能说大白话就用大白话。
- **一句最多两个数字**，三个以上进表格。`hypotheses.py render`、`observations.json` 这类原始视图只放附录第 13 节。
- 每条机制陈述都要标 measured / inferred / not tested；推断要写明它是从哪几条实测事实推出来的。

agent 交回来的东西就是开头一段加第 2 到第 4 节，其余在报告文件里。

### 什么时候沉淀进 `srl/diagnosis/`

这是一个**人的判断**，不是 agent 自己做的一步。agent 只负责在报告里写一句"这个 reader 在这几行上帮了忙"。满足下面几条再搬：

* 在不止一行真实数据上跑过，每次挂着它重放，保真门禁都过了。对 probe 来说，这就是它没扰动仿真的证据。
* 它的输出回答了某个有人关心的问题，不只是在描述某一次运行。
* 有一个测试在**真实仿真**上跑它，并且拿它**没读过的东西**来核对，像 `tests/test_diagnosis_examples.py` 对示例做的那样。只检查输出有没有这几个键不算数。
* 名字和已有的 reader、probe、figure 不冲突。

搬的时候：把文件移到 `srl/diagnosis/` 下对应目录，**删掉 scratch 里的那一份**（同一个名字只能存在一处，两份会冲突），连同测试一起提交。

### 什么能碰，什么不能碰

规则写在 `workflow/_shared/permissions.json`，由 `workflow/_shared/scripts/tier_check.py` 机械检查，不靠 agent 自觉。

| 档 | 是什么 | 谁可以 |
|---|---|---|
| 第 0 档 | 在 `workflow/analysis/experiments/`（含 `readers/`、`probes/`、`figures/`）和 `reports/` 下**新建**文件，或往 lessons 末尾追加 | analysis 可以，不需要说明 |
| 第 1 档 | 往 `simulator.py` 或 `writer.py` 里插一行单纯的观察调用 | analysis 可以，但要过检查和证明 |
| 第 2 档 | 其他一切：在 `srl/` 里新建文件、改已有的行、删除、碰调度/准入/成本模型 | **谁都不行** |

注意两点：

* **analysis 不再被允许往 `srl/` 里新建任何东西。** 想沉淀是人搬过去，不是 agent 写过去。
* validate 一档都没有，它**什么代码都不改**。

特别保护的是"缝本身"：`readers/base.py`、`probes/__init__.py`、`telemetry/probe.py`、`visualizer/diagnosis.py` 这些让扩展机制运转的文件，被明确列为禁止修改。已有的 reader 和 probe 也不能改，想改行为就新加一个。

用法：

```bash
python workflow/_shared/scripts/tier_check.py snapshot --state-dir /tmp/x     # 干活前拍照
# ... agent 干活 ...
python workflow/_shared/scripts/tier_check.py check --unit analysis --state-dir /tmp/x   # 干完检查
```

**检查器看不到被 gitignore 的文件。** 所以 scratch 里的 reader 和 probe 它根本看不见。它盯的是 `srl/`：只要 analysis 往 `srl/` 里写了任何东西，都会被报为第 2 档。scratch 插件会不会搞坏仿真，靠的是重放时的保真门禁。另外它是拿"现在的工作树"和"拍照时"比，所以**别的会话同时改的文件也会被算到这个单元头上**，这次我就遇到了。

---

## 7. 动手：加一个 reader 和一个 probe，并跑通

这里用的就是你最初想要的例子：**观察训练在等哪些组，它们什么时候被准入、在哪些实例上跑**，以及**如果那个最慢的请求单独跑会快多少**。

三个示例文件在 `examples/diagnosis/`。它们故意不放进 `srl/`，免得变成内置的。

### 第一步：准备一个真实的 validate 结果

```bash
export SIMRL_ENV_HOME=<放着 env/ 的那个目录>
source $SIMRL_ENV_HOME/env/simrl.sh
# 在主 checkout 里跑。run 会打印 "workspace: running on <fingerprint>"，这就是每一行 code 里记的 fingerprint
python workflow/_shared/scripts/workspace run root -- python workflow/validate/experiments/smoke.py
```

它会跑一个 control 和一个 treatment，各 12 个训练步。实际结果：

```
treatment: span=10192 speedup=1.0000 conc=25.5 groups=384
  [PASS] run_completed: versions_done=12 expected=12 livelocked=False
  [PASS] consumed_groups: consumed_groups=384 expected=384
  [PASS] tokens_per_group: ratio=1.0000 tolerance=0.01
  [FAIL] treatment_differs: identical_on=['span', 'consumed_tokens', 'mean_concurrency', 'peak_concurrency']
```

它**以退出码 1 结束，这是对的**。treatment 打开的 `kv_watermark=0.6` 在这个负载下 KV 内存从没用到过水位线，结果和 control 逐位相同，说明开关没起作用。这正是 `treatment_differs` 门禁要抓的。我们要诊断的是它写出来的 control 那一行，control 是完整的。

### 第二步：加 reader（"训练在等什么"）

核心就是下面这些，完整文件是 `examples/diagnosis/train_wait_reader.py`：

```python
from srl.diagnosis.readers import Reader, ReaderContext, register_reader

@register_reader("train_wait")              # ① 起一个名字注册
class TrainWait(Reader):
    keys = ("train_wait",)                  # ② 声明会往 diagnosis.json 加哪个键
    requires = ("request", "train")         # ③ 声明需要哪些日志流，缺了就跳过而不是崩溃

    def read(self, ctx: ReaderContext):     # ④ ctx.store 能读所有日志流
        ...                                 #    返回 {"train_wait": [...]}
```

把它**拷进** `workflow/analysis/experiments/readers/`，不需要改任何别的文件。`diagnose.py` 运行时会自动导入这个目录里的所有文件（`srl/_discovery.py` 里的 `import_plugin_files`），注册就发生在导入时。

```bash
mkdir -p workflow/analysis/experiments/readers workflow/analysis/experiments/probes
cp examples/diagnosis/train_wait_reader.py examples/diagnosis/solo_finish_reader.py workflow/analysis/experiments/readers/
```

### 第三步：加 probe（"完成了但还在等的组"）

完整文件是 `examples/diagnosis/ready_backlog_probe.py`：

```python
from srl.telemetry.probe import Probe, RunSnapshot, register_probe

@register_probe("ready_backlog")
class ReadyBacklog(Probe):
    events = ("consume_batch", "publish_weights")        # 只订阅这两个时刻

    def sample(self, event, snapshot: RunSnapshot, emit):
        pending = snapshot.pending()                          # 冻结的副本
        emit(train_version=snapshot.train_version,            # 写进 probe/ready_backlog 流
             groups_waiting_for_siblings=len(pending),
             requests_in_flight=len(snapshot.inflight()))
```

```bash
cp examples/diagnosis/ready_backlog_probe.py workflow/analysis/experiments/probes/
```

### 第四步：运行

```bash
python workflow/_shared/scripts/workspace run root -- python examples/diagnosis/run_example.py \
    --summary outputs/simulate/validate_smoke/summary.json \
    --out /tmp/diagnosis_example \
    --readers train_wait solo_finish --probes ready_backlog
```

实际输出：

```
row smoke_cv0.5_tau345/control: best control span at point smoke_cv0.5_tau345
fidelity: all gated fields match the row
readers ran: ['attribution', 'headroom', 'fleet_state', 'train_wait', 'solo_finish']
unexplained share 1.000: The first round has no earlier round to compare against. (continue)
diagnosis: /tmp/diagnosis_example/diagnosis.json
```

两行最重要：

* **`fidelity: all gated fields match the row`**。sweep 是不写日志跑的，重放是写全部日志、还挂着 probe 跑的，九个关键数字逐位相同。这说明打开日志和挂上 probe 都没有改变仿真。
* **`readers ran` 里有 `train_wait` 和 `solo_finish`**。你加的两个文件被自动发现并运行了，没有改任何已有的文件。

### 第五步：看结果

`train_wait` 对第 1 个训练步说：

```json
{"version": 1, "idle_s": 732.29, "groups_in_batch": 32,
 "latest": [
   {"group_id": 14, "admitted_at": 654.74, "finished_at": 732.28, "instances": [0, 1]},
   {"group_id": 12, "admitted_at": 670.50, "finished_at": 719.26, "instances": [0, 1]}]}
```

读法：训练空等了 732 秒，结束这次空等的是第 14 组，它在第 **654 秒才被准入**，第 732 秒完成，跑在两个实例上。也就是说卡住训练的那个组，是被很晚才放进去的，而不是跑得慢。第 12 组也类似。

`solo_finish` 对同一步说：

```
binding_rid=117  finished_at=732.28  finished_alone_at=686.69
lost_to_sharing_s=45.59  could_have_started_at=724.53  recoverable_s=7.76
```

读法：卡住训练的 117 号请求如果一个人独占实例，第 686.7 秒就能完成，实际 732.3 秒，被别人挤占损失了 45.6 秒。但就算它单独跑得更快，这一步也要等其他请求，最早 724.5 秒开始，只能提前 7.8 秒。

把 12 步加起来，**如果每一步卡住的请求都独占运行，6046 秒空等里最多只能省 42 秒，0.7%。** 再对照 `headroom` 给出的上界：只加速最慢请求的 `span_tail_only` 只有 1.001 倍，而让所有请求都不受干扰的 `span_solo_all` 是 1.63 倍。意思是慢不是某一个落单的请求造成的，是整个队伍都在互相挤占。`attribution` 也印证了这点，空等时间里 56.5% 花在"和别人抢"上。

probe 写出了 24 行（12 步各 2 个时刻），例如：

```json
{"event": "publish_weights", "t": 1077.79, "train_version": 1,
 "groups_waiting_for_siblings": 5, "requests_waiting_for_siblings": 30,
 "groups_ready": 3, "requests_in_flight": 50}
```

### 第六步：确认没碰仓库

```
git status:  没有任何新增（scratch 目录被 gitignore）
srl/diagnosis/readers/: 仍然只有 attribution.py base.py fleet_state.py headroom.py
srl/diagnosis/probes/:  仍然只有 __init__.py
```

整个过程 `srl/` 一个字节都没动，三个新文件只在 `workflow/analysis/experiments/` 下。

我还反过来验证了检查器：故意往 `srl/diagnosis/readers/` 里放一个文件，`tier_check.py` 立刻报 `tier 2: New file is outside every create glob`。

### 第七步：清理

示例是 scratch，用完删掉：

```bash
rm workflow/analysis/experiments/readers/train_wait_reader.py workflow/analysis/experiments/readers/solo_finish_reader.py \
   workflow/analysis/experiments/probes/ready_backlog_probe.py
```

如果你判断其中某个值得留下，就按第 6 节的标准搬进 `srl/diagnosis/`。

---

## 8. 一个 agent 加新观察时的完整流程

遇到"诊断里有一块解释不了"时（主会话和各 subagent 都一样），按这个顺序想：

```
数据已经在日志里？ ──是──▶ 在 experiments/readers/ 写 reader
        │否
        ▼
要看的时刻在那 12 个事件里？ ──是──▶ 在 experiments/probes/ 写 probe，重放时挂上，看 fidelity 过不过
        │否
        ▼
往 simulator.py 插一行（tier 1），过 tier_check，做无扰动证明（脚本未写）

以上都是 scratch。有价值的，报告里点名，由你判断后沉淀进 srl/diagnosis/。
```

深挖现在是问题节点和假设节点交替的一棵树，记在 `hypotheses.json`，由 `hypotheses.py` 驱动，主会话和 hypothesis subagent 一轮一轮地跑（见上面的流程图）。树之前先有刨根（见本节末尾），根节点是问题，必须引用 `observations.json` 里一条非 `source: figure` 的观察（`add-question --observation <id>`），还要引用 dossier 里一个 `U` 残差、至多 5 条已定的 `F` 事实，以及一条 `--tried` 或 `--absent` 指针。每个问题下至少有两个互相竞争的假设才允许判定其中任何一个，每个都得是有人真打算去验证的断言，不能是对另一个的单纯否定。去魅类的检查（效应是定义本身、测量 artifact、相关而非因果、配置 diff）在刨根阶段做完，记成 `F` 行。每个假设引用 `mechanisms.md` 里的一行（`--mechanism <dir>/mechanisms.md#<row id>`），带若干测试，每个测试要有 `evidence/<H>/<T>.md`，或者 `conclude` 时用 `--drop-test` 写明放弃理由。判完为证实或不确定的假设下面可以再挂更细的子问题，还开着的假设不能挂。根问题最多 10 个，问题最多 10 层，每个问题最多 6 个假设，测试、zoom、probe 和 reader 不设上限。节点写完结论后不改，只能用 `erratum` 追加勘误。

没有可判的测试之后，由 hypothesis subagent 跑 `synthesize` 写总的 conclusion，对每个根问题给一个 `--answer "Q1::..."`，把每个假设恰好归到某个答案的 `--rests-on` 或者 `--unresolved` 之一，不确定或置信度低于 0.8 的假设必须归为未解决，整体置信度不高于它所依据的最弱假设。`synthesize` 还要给 `observations.json` 里的每一条观察恰好一个 `--verdict`，这样没人去查的观察也不会被悄悄漏掉。树加了新节点之后，`decide` 会报 conclusion 已过期。

停止有三种，`invalid`（某个假设的重放或 zoom 没过保真比较）、`cap`（再也加不出新假设且没收敛）、`converged`（没有未判的节点，没有置信度低于 0.8 或不确定的假设，而且每个问题都已回答，只有 hypothesis subagent 能宣布）。置信度是对结论的把握，被证伪的假设置信度 0.9 也算搞清楚了。

已有的 reader 和 probe 列在 `srl/diagnosis/readers/README.md` 和 `srl/diagnosis/probes/README.md`，写新的之前先看，能用就直接按名字用。

模型分工：主会话是调度者。它跑 `prepare.py`，在各自独立的上下文里派 observer 和 hypothesis 两个 subagent，跑每一轮设计出来的每个测试，写证据文件。subagent 不能再派 subagent，所以把整个 analysis 单元丢给一个 agent，就会在同一个上下文里把 observer 和 hypothesis 两个角色演完，这正是树里全是薄节点的来源。刨根、提问、提假设、判结论、写 conclusion 都是 hypothesis subagent（`.claude/agents/hypothesis.md`）的工作，派它必须用 Sonnet 或更强，不能用更便宜的模型。Observing 属于 observer subagent，同一条规则。有明确对错的机械步骤可以交给 `analysis-runner` subagent 并显式传 `model: "haiku"`：预检、权限检查、`scripts/prepare.py`、`rerun.run` 和 `fidelity`、`diagnose.write`、`observe.py`、`zoom.py`、`observations.py check` 和 `check-evidence`、`dossier.py check`、`hypotheses.py decide`。Haiku 跑出来可以因为 `cap` 或 `invalid` 停下，但不能写 `dossier.md`，不能往树里加东西、下结论、改正或写总结，不能跑 `close-question` 或 `accept-unresolved`，不能给置信度，不能宣布 `converged`，也不能往任何 `lessons.md` 里追加。

### 刨根（先于提问）

hypothesis subagent 的第一次派发不是先提问，而是先把现有的产物读到底，写 `<dir>/dossier.md`。能读的有每个 bundle 的 `brief.json`、`diff.json`、各条 stream 和 `srl/` 里的源码，也可以在 `<dir>/excavation/` 下写只读的 scratch 脚本去读已有的 stream。它不能 zoom、挂 probe、跑 `observe.py`、`rerun.py`、`prepare.py`，也不能跑独立实验，这些是需要新观察时才有的事，由主会话去跑。

dossier 里每个读定的结论是一行 `F`（带指针，以及它让哪个问题不必再问），每个读不出来的是一行 `U`（带它被问过什么，或哪个量根本没人记，以及要补的观察是 probe、experiment 还是 full）。`dossier.py check` 检查格式和指针。刨根结束要满足三条：`observations.json` 的每条观察要么被某行 `F` 解释，要么进了某行 `U`；用户点名的每个候选都过了一遍；效应的大小按数字拆开，说清已定事实占多少、残差是多少。

一个问题只有在需要一个还不存在的观察时才进树，答案已经躺在现有产物里的问题是事实，不是节点。所以**没有残差本身就是合法的结局**：直接用 dossier 写报告，不建树。进树之后选工具按这个顺序：先在断点缩窄的窗口上挂 probe，用 `standard` 级别；问题取决于任何现有 bundle 都没有的配置字段时跑独立实验；只有某个量没有任何 `HOOKS` 事件看得见时才用 `--level full`。

---

## 9. 已知的问题和遗留

**1. 新流程还没有真实跑过。** 见第 0 节。"一个 agent 演全套"这个缺口已由主会话调度堵上，等一次真实派发来验证。

**2. tier 1 的无扰动证明脚本没写。** 见第 5 节。

**5. 这次真实运行暴露的、已经修掉的问题**（还没提交）：
* `smoke.py` 是 validate 唯一被跟踪的模板，它的 control 臂用 `cap=0`（不限并发），在这个负载上抢占风暴直到第 2 个版本就活锁。我把默认改成 `cap=24`。
* 模板从来不检查 control 自己跑没跑完，只给 treatment 打门禁。但 `AGENT.md` 写着"control 自己没过门禁就该停"。我补上了。
* 它依赖的 `forecast_accuracy.py` 里模型路径指向已被清空的旧目录，我改成了 `/apdcephfs_zwfy10/...`。

**6. 还有别的脚本指向同一个已清空的旧模型目录，我没动：** `examples/analysis/{diff_backends,psrl_headroom_sweep,sim_digest}.py`、`examples/analysis/vllm_vs_sim/` 下 5 个文件，以及 6 个测试文件（`test_forecast_drain.py` 等）。

**7. 全量测试里仍有 55 个失败**，是这次改动之前就有的（forecast 对引擎的数值偏差、`composed` 的 `_Database` 缺属性等），我没碰。

---

## 10. 速查

| 想做什么 | 看哪里 |
|---|---|
| 两个 agent 的规则 | `workflow/validate/SKILL.md`、`workflow/analysis/SKILL.md` |
| 各自的系统提示 | `workflow/*/AGENT.md` |
| 什么能碰什么不能碰 | `workflow/_shared/PERMISSIONS.md`，机器版是 `permissions.json` |
| 两个单元共用的坑 | `workflow/_shared/lessons.md` |
| reader、probe、figure 的协议 | `docs/development/diagnosis-extensions.md` |
| 可以抄的示例 | `examples/diagnosis/` |
| scratch 目录说明 | `workflow/analysis/experiments/README.md` |
| 重放与保真 | `workflow/analysis/scripts/rerun.py` |
| 机械检查权限 | `workflow/_shared/scripts/tier_check.py` |
| 提问、提假设、判结论、写结论 | `workflow/analysis/hypothesis/AGENT.md`（`.claude/agents/hypothesis.md`） |
| 假设树加节点、下结论、判停 | `workflow/analysis/scripts/hypotheses.py` |
| 通用入口（row/script/bundle）准备 bundle，和参照对拍 | `workflow/analysis/scripts/prepare.py` |
| 观察步骤：写 observations.json、和假设树的联系 | `workflow/analysis/scripts/observations.py`、`workflow/analysis/observer/AGENT.md` |
| 任意时间段单独重跑、挂 probe/reader、选遥测级别 | `workflow/analysis/scripts/zoom.py` |
