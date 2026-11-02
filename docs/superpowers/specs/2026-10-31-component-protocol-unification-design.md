# Component 协议统一与单一全局事件循环

## Context

`srl/simulator/simulator.py` 有 1549 行,其中事件循环只占约 300 行。其余是四份不属于驱动的职责:
ingress(staging 与配额,约 200 行)、group 生命周期(inflight / pending / ready / dropped /
trajectories / cancel,约 200 行)、训练编排(定价与 publish,约 180 行)、后端选择与构造
(约 260 行)。

共享事件队列里的三个参与者 —— `PythonRolloutInstance`、`TrainingSystem`、`AgentProxy` ——
今天是三个互不相关的类。"它们形状一样"这件事只写在注释里,没有代码表达。后果是
`_run_engine` 的函数体里长着四条手写的撤销规则,加第四种参与者(reward / ref / critic / 有限
容量的 verifier 池)就必须改驱动。

同一层还有三处具体问题:

- 引擎暴露三个推进入口(`advance_one_event` / `advance_one_event_committed` /
  `advance_iterations`),而选哪一个的逻辑(`_undoable_kinds` / `_iteration_speculative` /
  `_batches_iterations`)长在驱动里。
- `_undo_and_align` 里有一句 `queue.clear()`,把 training 和 agent proxy 的队列条目也一并销毁,
  再由 `_seed_events` 全量推回去。`_refresh_agent_proxy_event` 推新条目时删不掉旧的,只能靠
  pop 时比对时间丢弃陈旧重复条目。
- `undoable_events` 这个配置的名字描述的不是它做的事。集合里装的是"提交了哪些类型之后给下一个
  事件开 undo log",而不是"哪些事件可以被撤销"。`config.py` 里那句强制检查的报错说 completions
  "must be speculative",机制给不了这个保证。

**目标**:把"三者形状一样"变成代码,把不属于循环的职责搬出驱动,并把事件循环收成单层。

## 决策

### D1. `Component` 基类,6 个成员,不含 `advance_to`

```python
class Component(ABC):
    kind: ClassVar[ComponentKind]
    cid: int
    has_speculation: bool
    def peek(self) -> Event | None      # 幂等
    def commit(self)
    def rollback(self) -> None
```

**`advance_to` 刻意不在基类里。** 三类参与者里只有 rollout instance 的状态按时间索引:

| | 答案会变 | 需要 undo log | 需要 `advance_to` |
|---|---|---|---|
| rollout instance | 会 | 要 | 要 |
| agent proxy | 会 | 不要 | 不要 |
| training system | 不会 | 不要 | 不要 |

`AgentProxy` 的 `pending` 里存的是**绝对** `fire_time`(park 时按全局钟算死),把钟推到 t 不改变
其中任何一个,所以它没有钟可以对齐。`TrainingSystem` 的 deadline 取批时一次算死,之后不会被
任何人的事件改变。所以**对齐是舰队操作,不是通用操作**,`TrainingSystem.advance_to` 和
`AgentProxy.advance_to` 整个方法删掉。

这同时消掉一个尚未触发的 bug:`AgentProxy.advance_to` 的断言写的是 `fire_time > t` 严格大于,
一旦它真的参与对齐,training deadline 恰好撞上一个 tool call 的 `fire_time` 就会炸
(类别 tie-break 是 `TRAINING_SYSTEM < AGENT_PROXY`,所以可达)。它断言的是队列顺序本来就保证
的事,删掉比修掉对。

**`CppRolloutInstance` 是 pybind 类型,不能继承 Python 基类。** 所以继承基类的是一层适配器
`RolloutComponent`(纯 Python),裸引擎还是裸引擎。两个引擎共有的面用一个结构化 `Protocol`
(`RolloutBackend`)声明。这一层顺带让 `workflow/` 和 `examples/` 里直接驱动裸 instance 的代码
不受组件层影响。

基类有三条实现约束来自现有测试:**不能用 `__slots__`、不能 `@final`、不能把方法存成未绑定
引用**,因为 `tests/test_run_engine_components.py` 用属性赋值 monkeypatch 这些绑定方法。

### D2. `ComponentKind` 成员改名,整数值不变

```python
class ComponentKind(IntEnum):
    ROLLOUT_INSTANCE = 0
    TRAINING_SYSTEM  = 1
    AGENT_PROXY      = 2
```

成员名与实现它们的类名一致。整数值 0/1/2 和 tie-break 顺序**不变**,所以跨语言语义不变。
枚举**留在 `srl/component/rollout/engine/event.py`**:`component/base.py` 需要从 engine 引用
`Request` 和 `ComponentKind`,engine 再反向引用 base 就成环。engine 是最底层,其他都依赖它。

C++ 侧 `include/engine/instance.h` 的镜像枚举同步改名,值不变。

### D3. 引擎收成一个推进入口

```python
def advance(self, version: int, batch_until: tuple | None = None) -> IterationBatch
```

`advance_one_event` / `advance_one_event_committed` / `advance_iterations` 三者合一。
`batch_until=None` 就是"只产生一个事件,不批量";非空时把排在它之前的 `ITERATION_DONE` 顺路
提交掉。`IterationBatch` 这个返回类型名 C++ 侧已有,内容是
`(待定事件, 批量提交了几个, 停在哪一刻, 已提交的 step_stats 行数)`。

`advance_to(t_limit, version)` 和它的循环包装 `run_until(t_limit, version)` **保留**。它们不是
同一个操作的变体:`advance` 是投机推进(开 log、可撤销),`advance_to` 是已提交推进(不开 log、
推完不可撤销)。`run_until` 是 `workflow/` 和 `examples/` 里"把一个实例驱动到底"的正确入口 ——
那些 harness 今天用的是 `advance_one_event_committed`,语义上本来就该用 `run_until`。

`batch_until` 必须包含**所有**类别的最近待定项。只覆盖 rollout instance 会让批量解码对 tool
返回和 training deadline 失去约束,静默跑过头。

### D4. 删掉 `undoable_events`,log 永远开

这个配置让"开不开 log"依赖一个无因果关系的预测(刚提交事件的类型),代价是一组难以推理的
近似:fast 模式下有些实例退不回去,于是对齐里出现"没 log"分支和 `t_local > t` 分支,全局钟要被
反过来撑大,被丢弃事件里的完成件要单独收。

删掉之后,`peek()` 无条件开 log,于是两条性质变成**保证**而不是"默认配置下才成立":

- 被作废的实例一定都有 log,对齐永远不会遇到退不回去的实例
- `t_local` 永远不大于 t(事件时刻 >= t,rollback 把它拉回上一个已提交点 <= t)

对齐因此塌成一趟:

```
_undo_and_align(t, force)
├─ 从队列删掉所有 ROLLOUT_INSTANCE 条目
└─ 逐个实例:  rollback();  advance_to(t) 并收路上退役的请求;  force -> t_local = t
```

一趟安全,因为每个实例的 rollback 排在它自己的 `advance_to` 前面,而 `advance_to` 只碰这个实例
自己的状态和自己的 KV 池。

**不引入"哪些提交不触发全局重分配"的替代 knob。** 那个 knob 语义上更干净(它控制爆炸半径而非
log),但 `router.dispatch` 要求全队无未决事件,所以跳过对齐必然跳过 dispatch,释放的容量会闲置
到下一个广播事件。而它唯一有实际加速意义的设置是关掉 REQUEST_COMPLETE 的广播,那等于把瞬时响应
的 gateway 换成只在训练步边界重分配,是个大的语义变更。在量到对齐占多少 wall time 之前不加。

### D5. 删掉 `InstanceSnapshot`

它只有一个字段 `log: UndoLog`,`restore` 只有一行,`capture` 做的两件事(开 log、登记实例自己
拥有的东西)就是实例的一个普通私有方法。`_snapshot` 改名 `_log: UndoLog | None`,
`has_pending_event` 改名 `has_speculation`。

`_log` 和 `_recorder` **两个字段保留,不合成一个**:`_recorder` 要在热路径上被传给子系统,而
`UndoLog` 实现了 `__len__`,空 log 是 falsy,所以 `self._log or NULL_RECORDER` 会在 log 刚开
还没记东西的时候静默退化成黑洞。这是刻意的热路径反范式化。

### D6. 对齐与重新 seed 按类别限定,队列按类别过滤重建

`_align_instances` / `_undo_and_align` / `_seed_events` / `_refresh_agent_proxy_event` 四个半
重叠的函数收成两个:`_undo_and_align(t, force)` 和 `_seed_events(kinds)`。

队列维护从整体清空改成按类别过滤重建:

```python
self.queue = [e for e in self.queue if e[1] not in kinds]
heapq.heapify(self.queue)
```

不变量:每个参与者在队列里最多一条,所以长度不超过 `n_instances + 2`,过滤重建是常数级。
**这个不变量消掉一整类失效模式** —— 队列里永远不会有陈旧的重复条目,所以 pop 的时候不需要比对
时间来判断条目是否过期,`_refresh_agent_proxy_event` 那条注释描述的问题不再存在。

作废范围由**实际发生了什么**决定,而不是由事件类型查表决定。只有两件事会让别人的投机失效:

1. router 放下了东西 -> 所有 rollout instance 都可能收到活 -> 作废并对齐全部实例
2. 交接了一个 trajectory -> agent proxy 的"最近一个"变了 -> 只作废 agent proxy,**不对齐**

`TRAINING_SYSTEM` 和 `AGENT_PROXY` 永远不会因为别人的事件被作废。

**agent proxy 的重算必须排在对齐之后**:对齐自己会产出完成件(精确撞车时),而退役一个完成件
可能又交接一个 trajectory。

### D7. 单一全局循环

```python
def run(self) -> SimResult:
    self._seed_events(ALL_KINDS)
    while self.train_version < self.cfg.n_versions:
        if not self.queue:
            return self._result(livelocked=True)
        t, kind, cid = heapq.heappop(self.queue)
        self.components[kind, cid].handle(self)
    return self._result()
```

`run()` 的外层 while、`_train()`、`_run_engine(deadline=, stop_on_batch=)` 的两个参数和两个
调用点全部消失。`_next_batch` 的 peek / consume 分裂消失。

**活锁判定变成确定性的**:`_seed_events` 不给空闲实例推条目,所以队列为空就是活锁。
`cfg.livelock_rounds` 和 `idle_rounds` 启发式删掉。

**batch 变得可取只有两个来源**:一个 group 进 `ready`(完成事件),或者 training system 从忙变
空闲(deadline 事件)。所以 publish 之后必须再查一次,否则最后一批会卡在 `ready_groups` 里没人
取 —— 今天这件事由 `run()` 的外层 while 每轮重查承担。

有三条顺序约束是硬的,不能图省事调换:

- `maybe_reshape` 必须在 dispatch 之前,这样这次合并出来的槽位能接到马上要放的那批活
- `stage + dispatch` 必须在取批之前,因为放置会把 group 塞进 `inflight`,而取批时
  `policy.on_batch_attempt` 读的 `SimState` 里就有 `inflight`
- 取批必须在舰队已沉降、尚未重新投机的窗口里,因为它内部的 cancel 会调 `inst.cancel`

"必须在对齐之后才能做的后续"(跨实例抢占的 `reclaim_preempted`、训练 deadline 的 `publish`)
由组件的 `effect(...)` 承担,默认 no-op,只有这两个实现它。

### D8. router 拆成 `admit` 和 `place`

```python
router.admit(group, t)    # stage 过的 group 首次落地:查配额 + on_admit + ledger.begin
router.place(reqs, t)     # 已 admit 过的重新落地:只走 on_route
```

**admission 门只对"stage 过但从未落地过的 group"有意义。** 三条回环路径(权重更新 abort、抢占
溢出 reclaim、tool call 返回)的 group 早就 admit 过了,全是纯放置。今天两者走同一条通道,靠
`_can_place_from_router` 第一行的集合成员判断短路,所以这个性质看不出来。

### D9. `Trajectory` 自己回答"还有下一拍吗"

今天 `agent_proxy.add_call(traj, now)` 内部调 `traj.park_for_next_turn(now)`,看返回值决定收不
收 —— 该不该交接是 trajectory 的问题,方向是反的。拆成 `traj.has_next_turn`(查询)加
`traj.begin_tool_call(now)`(变更),`AgentProxy.accept` 无条件接手。

`begin_tool_call` 必须重置 `req.prefilled = 0`:`_retire` 不像 `_release` 会清它,而非零
`prefilled` 会让下次 `add_request` 的前缀命中查找直接早返回,跨拍 KV 复用就从另一个口子失效。

~~**drop 一个正在等 tool call 的 trajectory 时不碰 agent proxy 的 `pending`。** tool call 是独立
的东西,照样触发,触发时发现 trajectory 已死就空转。这让 inventory 不需要知道 agent proxy 的
内部结构,消掉 `_discard` 里那句 `self.agent_proxy.pending.pop(req.rid, None)`。~~

**这一段是错的,实施时实测纠正(见 `plans/2026-11-02-single-global-loop.md` 第 1 步)。**
那次移除是**承重的**:去掉之后 tool call 返回时 `commit()` 会 `traj.resume()`,然后把一个
状态已经是 `DROPPED`、已经躺在 `self.dropped` 里的 request 交回 router,router 会把它放出去
**再生成一遍 token**。spec 设想的"空转"要求 `commit` 里有一个活性检查,而那个检查不存在。

诉求("inventory 不该知道 agent proxy 的内部结构")是对的,**解法是给那次移除一个名字**:
`AgentProxy.discard(rid)`。移除行为一字不变,内部结构不再外泄,而且顺手清掉指向被移除
trajectory 的悬空 `_last_advanced`。已落地于 `ebad83a`,覆盖在
`tests/test_engine_queue_invariant.py::TestDiscardReachesTheAgentProxy`。

**顺带一个教训:这条路径在整个测试套件、两个对齐 run、两个 `diff_backends` mode 上被触发
0 次。** 它真实存在、是对的、而当时一个测试都没有 —— 所以照着这段 spec 改会删掉一个正确行为,
而没有任何闸门会报警。

### D10. `simulator.py` 拆成三块

```
srl/component/base.py                     Component(ABC)
srl/component/rollout/backend.py          RolloutBackend(Protocol) + RolloutComponent
                                          + build_rollout_fleet()。后端选择与批量开关全关在这里
srl/simulator/simulator.py                构造、单一循环、_undo_and_align、_seed_events、_result
srl/simulator/ingress.py                  stage、配额、workload 造请求
srl/simulator/inventory.py                inflight / pending / ready / ready_groups / consumed /
                                          dropped / trajectories,retire / discard / take_batch
```

完成事件的分叉落在三个地方,各有明确归属:

| 这段逻辑 | 在哪 | 理由 |
|---|---|---|
| 丢掉自己的 log,交出 `event.completed` | `RolloutComponent.commit()` | 引擎的职责到"这些请求生成完了"为止 |
| 逐个请求:交接还是退役,加 group 记账 | `inventory.retire()` | 跨三方,不属于任何单个参与者 |
| 两个布尔加有序后续 | `simulator.py` 的循环 | 驱动的职责 |

**新增第四种参与者**要做的事:新建一个包、实现 `Component`、在 `Simulator.__init__` 里注册进
`self.components`、给 `ComponentKind` 加一个值 >= 3 的成员(不碰 0/1/2,所以 C++ 镜像枚举和
`.so` 都不用动)。驱动一行不改。**这是这套设计的验收标准。**

### D11. C++ 后端的硬约束

- **不要给 request 加属性。** `CppRequest` 没有 `dynamic_attr`。
- **不要在每个事件上读 `waiting` / `running` / `completed` / `step_stats`。** 这四个属性在
  C++ 后端上每次读都新建一个 Python 列表。要用标量面。
- `PythonRolloutInstance` 缺 `n_running` / `n_waiting` / `n_step_stats` / `step_stats_since`,
  补齐之后 `srl/telemetry/writer.py` 里那句 `getattr(inst, "step_stats_since", None)` 特性探测
  可以删掉。`_is_cross_instance` 今天读的是 `len(instances[iid].waiting)`,改读 `n_waiting`。

## 分三个阶段

单个 spec 的改动面太大(C++ 签名变更加 `.so` 重编、控制流重写、模块拆分、配置删除),所以拆成
三个能各自落地、各自验证的阶段。架构决策在上面一次记完;实施分期。

| 阶段 | 内容 | 验收闸门 |
|---|---|---|
| **1. 引擎单入口** | D2、D3、D4、D5、D11,以及 D1 里删 `advance_to` 那两处 | 对齐脚本字节一致;`diff_backends.py` 两个 mode 不报 DIVERGED;`test_engine_cpp_*` 全绿 |
| **2. Component 协议** | D1 其余、D6 | 对齐脚本字节一致 |
| **3. 单一循环与拆模块** | D7、D8、D9、D10 | 非 agentic 对齐脚本字节一致;agentic 配置单独跑;D9 的两处行为变更单独量 diff |

**阶段 1 必须单独落地。** 它是唯一动 C++ 和 `.so` 的阶段,也是唯一一个在驱动控制流不变的前提下
就能用现有闸门完全验证的阶段。把它和控制流重写混在一个 commit 里,一旦对齐脚本出现 diff 就无法
判断是引擎改错了还是循环改错了。

阶段 2 和 3 的 plan 在阶段 1 的基线拿到之后再写。

## 已知会动的测试

| 测试 | 阶段 | 怎么动 |
|---|---|---|
| `tests/test_training_system.py` 里 `advance_to` 的两个测试 | 1 | 删掉。方法本身删了 |
| `tests/test_agent_proxy.py::TestAdvanceTo` | 1 | 删掉。同上 |
| `tests/test_training_system.py` 里 `undo_last_event` 的两个测试 | 1 | 保留。它继续抛异常,作为 tripwire |
| `tests/test_engine_cpp_*`(8 个文件) | 1 | 引擎入口改名,调用点跟着改。`.so` 重编后必须全部重跑 |
| `tests/test_forecast_plan.py` / `test_forecast_fleet.py` | 1 | 各有一个手写这套协议的私有 harness,跟着引擎入口走 |
| `tests/test_undo.py` / `test_kv_instance.py` | 1 | `InstanceSnapshot` 删了,改用新的私有方法名 |
| `tests/test_policy_contract.py` / `test_forecast_pipeline.py` / `test_simulator_runtime.py` | 3 | 钉死了 `_run_engine` 的两个调用点,随参数一起消失 |
| `tests/test_run_engine_components.py` | 2 | 断言内容不变。它的 monkeypatch 方式给基类定了三条实现约束(D1) |

`tests/test_instance_segment_dispatch.py` **不动** —— 它用的是 `run_until`,而 `run_until` 保留。

## 不改

- `ComponentKind` 的位置和整数值
- 引擎的算法:KV、抢占、驱逐、前缀缓存、闭式解码段。改的只是入口形状
- `commit_last_event` / `undo_last_event` / `advance_to` / `run_until` 这几个名字
- 完成事件的分叉判断本身(谁被作废、要不要对齐)。那是领域逻辑,搬位置但不改内容

## Out of scope

- ~~**性能项,进单独的测量驱动的改动**~~ **量了,不值得做。** 四条加起来是总墙钟时间的 1-3%。

  直接计时(agentic,4 实例、6 版本):`Router.dispatch` 占 **11.8%** 墙钟,引擎推进占 62.5%。
  深积压场景(峰值队列 **800**)下 dispatch 升到 **14.9%**,plain 负载 26.0%。四条优化各自瞄准
  的是这个比例里的零头 —— `committed_blocks()` 0.6-0.9%,`_next_from_version` 0.2%,
  `remove_one` 0.1%,`_view` 整条 2.1-4.5%(而惰性化只省掉其中的块计数部分)。

  而且**绝对时间不是瓶颈**:5.8 秒模拟时间跑完只要 267 毫秒。真要提速,目标是引擎 ——
  KV pool 和 undo log(`record` 一次 run 被调 19.4 万次),不是 router。

  原来那条"sticky 快路径不可证明等价"的顾虑仍然成立,只是现在没有理由去碰它了。
- ~~**`maybe_reshape` 的调用点**~~ **量了,不该加。** publish 会 abort 全部在飞的活,所以那一刻
  舰队必然是空的 —— 但那个空是 abort 自己造的。在 `abort` 模式下加一次 reshape:模拟耗时
  **4.015 → 37.723(9 倍)**,成功 reshape 从 0 次变成 7 次来回抖动(合并 → 积压放上去 → 又拆开)。
  在 `in_place` 模式下输出完全相同,只是多调 8 次 planner。一个模式变慢 9 倍,另一个什么也没变。
- **"哪些提交不触发全局重分配"的 knob**(见 D4 末)。
