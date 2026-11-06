# 文档站重构：按七层讲法重排站点

## Context

`docs/` 有 40 个页面、约 3400 行，顶层分成四个分区：`getting-started/`、`pipeline/`、
`reference/`、`development/`。事实大体是新的，问题在结构。

**第一，`Analyze` 这一层没有页面。** 新架构图是 `Profile -> Model -> Simulate -> Analyze`
四层，而 README 正文写的还是 "Three concerns, three components"，`docs/index.md` 写的还是
"A run is three stages"。`srl/diagnosis/`、`srl/forecast/`、`srl/visualizer/`、`srl-compare`
在 README 里一次都没出现。

**第二，模拟器内部叙事住在错误的页面上。** `development/architecture.md` 有 509 行，同时持有
包树、依赖方向、事件循环、投机与撤销、多轮 agent 轨迹。而 `docs/development/docs.md` 自己的
"one owner per fact" 表把包树和依赖方向指派给了这一页。教学内容被塞进开发参考，后果是改代码的人
去改 `architecture.md`，不会去改 `pipeline/`，文档就慢慢和代码脱节。事实漂移只有 3 行
（旧文写着三个参与者共用 `advance_one_event` 那一套形状，而它其实只是引擎实例自己的方法，
`RolloutComponent` 在它之上包了 `speculate` / `commit` / `rollback`），但结构漂移
会让下一轮漂移继续发生。

**第三，讲法没有落到文字上。** 讲解 PPT 的第 6 章把模拟器拆成"单实例、多实例、训练、agent"
四段，每段一个 Goal、一张图、一段逐拍回放。这套讲法在站点里没有对应页面，`speculation`、
`event queue` 这些词散落在 `routing.md`、`backends.md`、`prefix-cache.md` 的脚注里。

**目标**：把站点重排成与 PPT 七层一致的结构，把模拟器机制从开发参考下放到 `pipeline/`，
补上 `Analyze` 与 `how-it-works` 两组新页面，并把全部插图纳入仓库脚本可重画的范围。

**非目标**：

- 不重写 `profiling/`、`workload/`、`cost-models/`、`reference/` 的内容，只修事实漂移
- 不改任何 `srl/` 代码
- 不把 PPT 的 Experiments 与 Future Work 搬进站点

## 站点结构

```text
docs/
├── index.md                      改  四层图 + 四段文案
├── getting-started/
│   ├── index.md                  改  导航卡片
│   ├── overview.md               新  这是什么、四层各做什么
│   ├── workflow.md               新  一个 run 从问题到答案
│   ├── concepts.md               留  词汇表
│   ├── installation.md           留
│   └── walkthrough/              留  00 -> 06
├── pipeline/
│   ├── index.md                  改  四个阶段 -> 五个阶段
│   ├── profiling/                留
│   ├── workload/                 留
│   ├── cost-models/              留
│   ├── simulation/
│   │   ├── index.md              改  只留"一轮 run 做什么"
│   │   ├── how-it-works/         新
│   │   │   ├── index.md
│   │   │   ├── single-instance.md
│   │   │   ├── fleet.md
│   │   │   ├── training.md
│   │   │   └── agent.md
│   │   ├── policies.md           留  修
│   │   ├── routing.md            留
│   │   ├── prefix-cache.md       留
│   │   ├── domain-gates.md       留
│   │   ├── backends.md           留  修
│   │   └── outputs.md            留
│   └── analyze/                  新
│       ├── index.md
│       ├── diagnosis.md
│       └── forecast.md
├── reference/                    留  修两处模块名
└── development/
    ├── architecture.md           改  只留包树 + 依赖方向
    ├── docs.md                   改  owner 表与图工具链
    ├── testing.md                留
    ├── kernel-ops.md             留
    ├── model-families.md         留
    └── adapters-and-cost-models.md 留
```

`pipeline/` 的五个阶段与 PPT 的对应关系：

| 站点 | PPT | 职责 |
|---|---|---|
| `profiling/` | 3. Profiler | 在真实系统上测，写下记录，不建模 |
| `workload/` | 4. Workload | 描述要跑什么，给请求长度 |
| `cost-models/` | 5. Cost Model | 把记录变成延迟与内存，不测量 |
| `simulation/` | 6. Simulator | 一个时钟一个队列回放，不接触 GPU |
| `analyze/` | 无独立章 | 从 telemetry 反推发生了什么 |

`policies.md` 继续住在 `simulation/` 下，因为 `StalenessPolicy` 是模拟器的一部分而不是一个独立
阶段。这一点在 `pipeline/index.md` 里用一句话说明，避免读者去找第六个阶段。

## 内容归属搬迁

| 现在住在 | 内容 | 搬到 |
|---|---|---|
| `development/architecture.md` | The event loop（`stage -> dispatch -> generate -> complete -> select batch -> train -> publish`） | `simulation/index.md`，与已有的五步说明合并去重 |
| `development/architecture.md` | The closed-form decode advance | `how-it-works/single-instance.md` |
| `development/architecture.md` | Speculative events and undo | `how-it-works/fleet.md` |
| `development/architecture.md` | Three kinds of component share the event queue | `how-it-works/index.md` |
| `development/architecture.md` | Multi-turn agentic trajectories | `how-it-works/agent.md` |
| `development/architecture.md` | 训练 deadline 与 publish 的段落 | `how-it-works/training.md` |
| 无 | diagnosis、forecast、visualizer、compare | `pipeline/analyze/`，新写 |

搬完之后 `development/architecture.md` 不再持有模拟器机制的正文，只留下四层概述、包树、依赖方向，
以及本来就属于开发参考的小节（C++ 引擎、动态并行、预测、守卫、编程接口）。它的开头要写明
这一页不解释模拟器怎么工作，并链接到 `how-it-works/index.md`。

`docs/development/docs.md` 的 owner 表新增两行：

| 事实种类 | owner |
|---|---|
| 模拟器的机制、不变量与端到端例子 | `pipeline/simulation/how-it-works/` |
| 诊断口径、预测口径、图与对比工具的产出 | `pipeline/analyze/` |

同时给 `development/architecture.md` 那一行加限定词，写明它只拥有包树与依赖方向。

## 新页面要求

所有新页遵守同一套骨架：

1. 开头一句 **Goal**：这一层只做什么，不做什么
2. 一张图，取自图工具链
3. 机制与不变量，按"先规范后例子"排列
4. 一个自带的 worked example
5. 结尾一张"常见误解"清单，每条一句

### `getting-started/overview.md`

一句话定位、s12 四层图、四层各一段。每段一句 Goal 加一句"它不做什么"（Profiler 不建模、
Cost model 不测量、Simulator 不接触 GPU、Analyze 不改写运行）。结尾链到 `workflow.md` 与
`pipeline/index.md`。

### `getting-started/workflow.md`

s13 系统图。讲清一次运行怎么走：workload 进来，router 分派，engine 生成，training 消费并
publish，telemetry 落盘，analyze 读回来。结尾说明三种产物（telemetry、plots、diagnosis）各自
回答什么问题，并分别链到 `simulation/outputs`、`analyze/`。

### `how-it-works/index.md`

- 一个时钟、一个优先队列，队列条目是 `(t, kind, id)`
- 三类参与者共用一个契约：`speculate` / `commit` / `rollback`，外加 `has_speculation`
- 为什么必须"试"而不是"算"：下一个事件的时刻无法计算，只能执行出来看
- "pending" 的含义是"尚未决定是否保留"，不是"尚未执行"
- 只有 rollout instance 有时钟，所以对齐是 fleet 操作

### `how-it-works/single-instance.md`

- waiting 非空与为空的两种 iteration
- 三种事件：`ITERATION_DONE`、`REQUEST_COMPLETE`、`PREEMPT`
- jump 与积分：在段起点按 0、1024、2048 采样，梯形平均作为区间速率，末段按线性处理
- 例子：一次 chunked prefill（预算 8 token，先给 r0 解 1 个，再用剩余 7 个 prefill r1 的 prompt）
  与一次 preempt（t=16 时 KV 池用尽，r2 回到 waiting 头部，释放的块保留 hash）

### `how-it-works/fleet.md`

- 多实例为什么不能各跑各的：router 的放置会改变别的实例的假设
- 三步循环：speculate、commit 最早的那个、rollback 其余并对齐
- 与 lock-step 的对比：每轮全部对齐的代价是 N，而队列只提交一个赌注
- 回滚的语义：撤销的是已执行的动作，不是"未执行"
- 例子：九步回放，从 t=1 两个实例都投机，到 r3 被 router 放到另一个实例重新 prefill

### `how-it-works/training.md`

- 训练 deadline 是一个队列条目，不是循环条件
- `TrainingStep` 持有 batch、deadline、estimate、工作量等字段，事件因此能自己完成工作
- 训练事件到达时做四件事：作废 rollout fleet、丢弃 agent proxy 的指针（这是簿记，不是作废）、
  commit 自身、写 telemetry 并 publish
- publish 的两种暂停模式：`abort` 与 `in_place`
- 例子：五步回放，从 t=13 消费 batch 到 t=17 publish 后重新 prefill

### `how-it-works/agent.md`

- `Trajectory`、`ToolTurn`、`PendingToolCall` 三者各持有什么
- park 时释放 KV 块但保留 hash，恢复时命中前缀
- `AgentProxy` 只贡献一个事件（最早到期的 tool call）
- 为什么 tool call 返回要作废 fleet，而 publish 不需要作废 proxy
- 例子：五步回放，r2 在 t=10 恢复，18 token 的上下文命中 12 个，只重算 6 个

### `pipeline/analyze/`

`index.md` 讲四件产出与它们的差别：telemetry 是原始事件流，plots 是它的可读投影，diagnosis 回答
"这一步的时间花在哪"，forecast 回答"照现在这样还要多久"。

`diagnosis.md` 与 `forecast.md` 的内容从 `srl/diagnosis/`、`srl/forecast/`、`srl/visualizer/`
和 `srl/cli/compare.py` 读出来，不凭印象写。每页必须能回答：输入是什么、输出文件的路径与字段、
一个可复现的命令、以及它不保证什么。

## 图工具链

```text
docs/figures/
├── README.md
├── style.json
├── fonts/Kalam-Regular.ttf
├── fonts/Kalam-Bold.ttf
├── fonts/WenKai-Arrow.ttf
├── fonts/OFL.txt
├── canvas.py
├── draw_capabilities.py
├── draw_layers.py
├── draw_system_map.py
└── replay/
    ├── common.py
    ├── anim_common.py
    ├── anim_fleet.py
    ├── anim_fleet_story.py
    ├── anim_stage1.py
    ├── replay_stages.py
    ├── render_demo.py
    ├── trace_query.py
    └── traces/stage-{1,2,3,4}.json
```

- `canvas.py` 是现有 `scripts/figure_canvas.py` 的完整版，额外提供 `rendered()` 与按名字保存
- 字体与样式收进仓库，`canvas.py` 不再读仓库外的目录。拉丁用幻灯片打过补丁的 Kalam，数字
  `1` 不会读成 `l`
- CJK 槽位放一份 ASCII 加右箭头的文楷子集。回放画布会把含数字的 token 交给这个族，所以子集
  必须覆盖 ASCII。文楷是 OFL 1.1 且带保留字体名，子集属于修改版，因此 family 改名为
  `SimRL Figure`，许可证随 `fonts/OFL.txt` 一起提交
- `scripts/draw_architecture.py` 移入 `docs/figures/` 后由 `draw_layers.py` 取代，旧的三段图
  在换图时删除
- `OUT_DIRS` 保持不变，同时写 `assets/` 与 `docs/_static/img/`，README 与站点拿同一份图
- `render_demo.py` 只读已提交的 trace，不跑仿真，所以重画是确定性的
- `replay_stages.py` 重录 trace，需要跑仿真，并拒绝画出未通过校验的帧
- `docs/Makefile` 增加 `figures` 目标，并加进 `.PHONY`，因为同名目录存在时 make 会认为目标
  已是最新
- `docs/conf.py` 的 `exclude_patterns` 增加 `figures`，否则 `docs/figures/README.md` 会成为
  孤儿页并让 strict build 失败

已提交的 trace 是存档，不是当前行为的断言。`docs/figures/README.md` 与用到回放帧的页面都要写明
这一点：这些帧描述的是某一次通过双后端校验的运行，不是当前默认参数下的结果。

## README

三处改动，总量控制在 230 行以内。

1. `How SimRL is built` 一节换成 s12 图，正文从三段改成四层，表格增加 Analyze 一行，列出
   `srl/telemetry/`、`srl/diagnosis/`、`srl/forecast/`、`srl/visualizer/`，与
   `docs/getting-started/overview.md` 的分层包表一致（`srl-compare` 是命令，不是包，不进这一行）
2. 新增 `How a run works` 一节，约 20 行，放 s13 图，讲一个时钟、一个事件队列、三类参与者，
   并链接到 `docs/getting-started/workflow.md`
3. 第三节的 `docs/pipeline/simulation/backends.md` 链接在页面移动后仍要有效

## 写作规则

- 遵守 `.claude/coding-style.md` §5.0.1：无分号、无 em dash 与 en dash、无双空格
- 交叉引用一律 `{doc}` 角色，不用裸 Markdown 链接
- 一个事实只有一个 owner，其余页面用一句话引用并链接
- 例子的数字标注为"某一次录制运行"，不写成当前默认值
- 新页不超过 200 行，超出就按任务拆分而不是按章节拆分

## 验收

- `make -C docs strict` 零 warning
- `make -C docs figures` 从干净 clone 可执行
- 符号审计：`docs/` 中不再出现 `_invalidate_fleet` 与 `_align_instances`。`advance_one_event`
  这类引擎实例方法可以保留，`backends.md` 讲 `test_engine_cpp_undo_invisible.py` 那一处是对的
- 模块路径审计：`srl.policy.registry` 改为真实路径，`parse_batch_rollout` 的引用改为真实符号
- 每个搬迁章节在站点里只有一个 owner，`architecture.md` 不再出现事件循环的正文
- README 行数不超过 250
- `docs/development/docs.md` 的 owner 表包含新增两行

## 风险

**回放帧与当前行为不一致。** 模拟器自 trace 录制后已有改动。缓解：帧只作视觉辅助，页面的规范性
内容是文字表格，且每页注明这是录制运行。

**搬迁造成跨页锚点失效。** 缓解：`{doc}` 角色在 strict build 下会报错，按构建结果逐个修。

**`docs/figures/` 被 Sphinx 当作源码。** 缓解：`exclude_patterns` 加 `figures`，并在
`development/docs.md` 记一笔。

## 实施顺序

1. 图工具链：搬 `canvas.py`、样式、字体，移两个 `draw_*` 脚本，加 `draw_system_map.py`，
   加 Makefile 目标与 `exclude_patterns`
2. `how-it-works/` 五页与 `architecture.md` 瘦身
3. `analyze/` 三页
4. `overview.md`、`workflow.md`、`pipeline/index.md`、`docs/index.md`
5. README
6. `development/docs.md` 与剩余漂移修复
7. `make -C docs strict` 与全部审计
