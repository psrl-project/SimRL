# 阶段 2:Component 协议与按类别限定的作废

Spec: `docs/superpowers/specs/2026-10-31-component-protocol-unification-design.md`(D1 的其余部分、
D6)。阶段 1 见 `2026-10-31-engine-single-entry.md`。

这一阶段把"三者形状一样"变成代码,把作废范围从"写在循环函数体里的四条规则"变成"按类别限定、
从实际发生的事推导"。

**不引入没有调用者的东西。** 四步的切分就是为这条:协议和实现同一步落地,抽象和用它的循环同一步
落地,最后把风险最大的那一条单独隔出来,这样闸门才说明问题。

## 不需要新基线

阶段 1 已经证明了对齐脚本相对 `outputs/refactor-baseline/`(取自 `bb1cd77`)逐字节相同,所以
那份基线对这一阶段继续有效。闸门脚本照用:

```bash
bash outputs/refactor-baseline/gate.sh <step-name>
```

**通过数不再是判据。** 同一分支上的另一个会话也在加测试,所以计数是个会一直漂的参照(`33ed0fb`
就把它顶高了)。闸门改成比对 `pytest --collect-only` 的**节点名**:增了删了都带名字,别人的测试
一眼能认出是别人的。参照是 `outputs/refactor-baseline/nodes-ref.txt`,取自 `33ed0fb` 的固定
worktree。

**阶段 1 学到的两条,这一阶段同样适用。** 共享文件系统意味着闸门跑着的时候不能改源文件。
私有名字对测试不私有:改任何 `_` 前缀的名字都要全仓 grep,不能只扫 `srl/`。

---

## 第 1 步:`Component` 基类,让 training 和 agent 实现它 —— 完成(`c28cb2e`)

`srl/component/base.py`:`kind` / `cid` / `has_speculation` / `speculate()` / `commit()` /
`rollback()`,加一个结构化的 `QueuedEvent`(队列只读 `.t`)。

**动词是 `speculate` 而不是 `peek`。** `peek` 听起来是纯查询,而 rollout instance 的"下一个事件"
是真的执行出来的 —— 那是这个项目里代价最大的一次误读,不能用名字把它埋回去。
`has_speculation` / `speculate` / `commit` / `rollback` 是一套自洽的词汇。

**`has_speculation` 的统一含义是"我交出去的事件还没被裁决"**,不是"开了 undo log"。在 rollout
instance 上这两件事等价(阶段 1 删掉 `undoable_events` 之后成了保证);在 agent proxy 上不等价 ——
它什么都没改,但答案照样会过期。training 永远返回 `False`:已排定的 deadline 是已知事实而不是猜
测,所以 `if c.has_speculation: c.rollback()` 这样的循环**自动跳过 training**,不需要额外规则,
而 `rollback()` 抛异常就纯粹是条绊线了。

`commit()` 返回 `Request | None` —— "这次提交交还给 router 的 request"。只有 agent proxy 会返回
一个(tool call 回来了,它的 request 重新入场);rollout instance 的完成走事件自己带的 `completed`。
这是 `base.py` 需要从 engine import `Request` 的原因,也是 `ComponentKind` **不能**搬进 `base.py`
的原因 —— 否则 engine 反向引用 base 就成环,engine 是最底层。

**`advance_to` 不在基类里**,理由见 spec D1。

---

## 第 2 步:`RolloutBackend` 协议与舰队构造搬家 —— 完成(`130645f`)

**纯搬家 + 把一处撒谎的类型注解改成真话。** 这一步不新增抽象层。

1. 新建 `srl/component/rollout/backend.py`,装两样:

   - `RolloutBackend`:**结构化 `Protocol`**,`@runtime_checkable`。必须是 Protocol 而不是
     ABC —— `CppRolloutInstance` 是 pybind 类型,不能继承 Python 基类。按用途分组声明两个引擎
     共有的那约 28 个成员(队列推进 / 准入与放置 / 生命周期 / telemetry)。**这是"C++ 引擎必须
     实现什么"第一次被写下来** —— 今天这份契约只存在于 `diff_backends` 的行为比对里。
   - `build_rollout_fleet(cfg, rollout_cost, backend)`:从 `simulator.py` 搬过来的 `_BACKENDS` /
     `_python_engine_only_components` / `_cpp_request_class` / `_make_cpp_cost` /
     `_make_cpp_instance`,外加构造函数里 130-179 行那段 native/cpp 分叉。返回
     `(instances, request_class, resolved_backend)` —— `self._Request` 和 `auto` 的解析结果都由
     那段代码决定,所以三样一起出来。

2. 新增一个测试,断言**两个后端都满足 `RolloutBackend`**。`@runtime_checkable` 只查成员在不在、
   不查签名,但"某个方法只在一侧改了名"正是会咬人的那种失配 —— 阶段 1 的重命名漂移会被它**秒级**
   抓住,而不是等 13 分钟的 pytest。

3. `Router.instances` 的注解从 `list[PythonRolloutInstance]` 改成 `list[RolloutBackend]`。
   今天那个注解在跑 C++ 后端时是假的。`forecast/snapshot.py`、`telemetry/writer.py`、
   `strategies/slack_lane.py` 同样。零运行时变化。

4. `SlotFleet`(dynamic_parallel)继续自己建引擎并 rebind router,不动。

**闸门**:`gate.sh step2-2`。节点名只应多出第 2 点那一个测试。

---

## 第 3 步:`RolloutComponent` 与组件注册表 —— 完成(`123bc1c`)

抽象和用它的循环同一步落地。**行为不变**,`_run_engine` 的控制流结构保留。

1. `RolloutComponent(Component)` 进 `srl/component/rollout/backend.py`,包一个 `RolloutBackend`。
   裸引擎还是裸引擎,这一层只负责队列参与。

   - `cid` = `backend.instance_id`,`kind` = `ROLLOUT_INSTANCE`
   - `has_speculation` / `commit` / `rollback` 转发给引擎的同名三件事
   - **`speculate()` 必须把事件缓存起来**,因为引擎的 `advance_one_event` 不幂等(再调一次就
     再推进一次),而基类要求幂等。缓存一落地,`_run_engine` 里的 `events: dict[int, EngineEvent]`
     就成了冗余 —— 组件自己就是那个存储。这个 dict 在这一步删掉。

2. **`speculate()` 要带一个可选的边界参数**,基类一起加:

   ```python
   def speculate(self, bound: tuple[float, ComponentKind, int] | None = None)
   ```

   `bound` 是"别处最早会发生的事",它限制本组件可以不受打断地连续跑多远。事件是单个时刻的组件
   (training、agent)忽略它。**这是批量推进唯一的正确去处**:它是 `advance` 的边界,不是驱动
   该知道的事。

   `_iteration_batching` / `_batches_iterations` 跟着搬进 `RolloutComponent`,它是 `speculate()`
   的内部策略(per-instance telemetry 流被抑制时才批量)。搬完 `simulator.py` 不再有这个概念,
   `tests/test_run_engine_components.py::TestBatchedPathBoundsAgainstAgentProxy` 里那两句
   `assert sim._batches_iterations(i)` 要跟着改。

   `batch_until` 的三态照搬,**不能简化**:`None` 是"完全不批量",`_NO_BATCH_BOUND`
   (`(inf, ...)`)是"队列空、批量免费",中间值是真边界。`_queue_top` 一起搬进来。
   `tests/test_instance_advance_contract.py` 已经把三态钉死在两个后端上。

3. **router 和 forecast 要的是引擎面,不是组件面。** `Router._place` 调
   `self.instances[iid].add_request`,`Router._view` 读 8 个引擎成员,
   `SchedulingRuntime.instances` 和 `InstanceState.from_instance` 同样要引擎。
   **不要让 `RolloutComponent` 转发这一整片面** —— 那是把两个角色揉成一个类。

   决定:`Simulator.instances` **继续是引擎列表**,交给 router、forecast、telemetry;新增
   `Simulator.components` 作为队列参与者的注册表(fleet + training + agent)。不变量:
   **rollout 条目包的就是 `instances` 里的同一个对象,按下标对齐**,在 `Simulator` 的 docstring
   里写明。

4. `has_speculation` 的两个读者(`_undo_events`、`router.dispatch` 开头那句断言)保持读引擎,
   因为 router 持有的就是引擎。

**闸门**:`gate.sh step2-3`。telemetry 必须字节一致。

---

## 第 4 步:给每个作废命名范围,删掉 pop 时的陈旧判定 —— 完成(`10e76b8`)

**这一阶段唯一会悄悄出错的一步,所以单独一个 commit。**

1. `_align_instances` / `_undo_and_align` / `_seed_events` / `_refresh_agent_proxy_event` 收成:

   ```python
   _invalidate(t, kinds, force)   # 作废给定类别 + (若含 rollout)对齐舰队
   _seed(kinds)                   # 对给定类别重新问 speculate(),推回队列
   ```

   `_invalidate` 保留两趟(先全部 commit,再 advance_to),理由见
   `SimRL-demo/refactor-simulation.md` 的 2.4。

2. **队列从整体清空改成按类别过滤重建**:

   ```python
   self.queue = [e for e in self.queue if e[1] not in kinds]
   heapq.heapify(self.queue)
   ```

   不变量:每个参与者在队列里最多一条,所以长度不超过 `n_instances + 2`。

3. **删掉 pop 时的陈旧条目判定。** 今天 `_run_engine` 的 AGENT 分支有一段"重新问一次
   `speculate`,时间不匹配就 `continue`",因为 `_refresh_agent_proxy_event` 推新条目时删不掉旧的。
   过滤重建之后队列里永远不会有陈旧重复条目,那段判定就没有意义了。

   **如果过滤重建漏了某条路径,陈旧条目会被当成有效事件提交,而那段判定正是今天兜住它的东西。**
   所以要新增一个测试,断言"队列里每个 `(kind, cid)` 至多一条"在每次 pop 之前都成立。

4. **作废范围从实际发生的事推导,不要按事件类型查表。** 只有两件事会让别人的投机失效:

   - router 放下了东西 -> 所有 rollout instance
   - 交接了一个 trajectory -> 只有 agent proxy,**不对齐**

5. **一个必须查清再动的点:training 提交时要不要作废 agent proxy。**

   spec D6 说不要 —— abort 和改路由只改变 request 待在哪里,tool call 是独立的。但
   `_publish_weights` 里 `policy.on_publish` 返回的 cancel 会走 `_discard`,而 `_discard` 今天有
   一句 `self.agent_proxy.pending.pop(req.rid, None)`:**如果被砍的 group 里有正在等 tool call 的
   trajectory,agent 的答案就变了。**

   所以这一步要么让 `_discard` 把"我碰了 agent proxy"记下来、由推导得出作废集,要么保守地在
   training 提交时继续无条件作废 agent。**前者是 D6 的设计,后者是今天的行为。**

   `tests/test_run_engine_components.py::TestTrainingBroadcastsToAgentProxy` 现在断言
   `agent_proxy.rollback` **确实**被 training 的广播调用。改成推导之后,如果那个测试的 publish
   并没有砍掉任何 parked trajectory,它就会失败 —— 那是**预期的、正确的**失败。先读那个测试,
   再决定是改断言(断言"仅当真的砍了 parked trajectory 时才作废")还是补一个砍掉的场景。

**闸门**:`gate.sh step2-4`,外加那个"每个 `(kind, cid)` 至多一条"的新测试。

---

## 回滚

每步一个 commit。这一阶段不动 C++、不重编 `.so`,所以回滚就是 revert 对应那一个,没有阶段 1
第 5 步那种二进制产物的顾虑。

---

## 执行改掉了 plan 的三处

**一、没有 `kinds` 参数。** plan 写的是 `_invalidate(t, kinds, force)`。实际数了一遍:
五个 `_undo_and_align` 调用点,**每一个作废的都恰好是 rollout 舰队**。只有一个取值的参数不是参数。
改成把范围写进名字:`_invalidate_fleet` / `_invalidate_agent_proxy`。

**二、队列不做按类别过滤重建,只在 agent 那一处删超期条目。** `speculate` 幂等,所以
`queue.clear()` + 全量重新 seed 和过滤重建对那两个单例是等价的 —— 第 3 步让它等价了。真正需要
删条目的只有 `_invalidate_agent_proxy`,因为它在 seed-from-empty 的周期之外 push。

**三、"每个 `(kind, cid)` 至多一条"是测试,不是生产断言。** 它是 O(n) 的,而 pop 是热路径。
`tests/test_engine_queue_invariant.py` 在三个真实 run 的每次 pop 前检查,并做了变异验证:
把 `_drop_entries` 去掉,三个测试失败。

## D6 的答案:实测,不是论证

spec D6 问 training 提交要不要作废 agent proxy。那条路径真实存在 —— publish 砍 group、
`_discard` pop `agent_proxy.pending`、被砍的 parked trajectory 确实改变 proxy 的答案。

**但我在全量测试、两个对齐 run、两个 `diff_backends` mode 上探针了那个 pop:0 次。** 所以
"由实际发生的事推导作废集"在任何可测配置下都是 no-op,逐字节相同的闸门**证明不了它**。

而且它把问题问错了。训练步跑完不改变任何 tool call 什么时候返回。training 分支那句 `rollback`
是**退出清理**:循环要离开了,proxy 手里那个投机没人会 commit 也没人会 rollback,而紧接着跑的
`_publish_weights` 可能把它脚下的 trajectory 砍掉。现在它就叫这个,不再混在作废规则列表里。

探针还顺带发现那条路径**一个测试都没有**。这和重构无关,是个真实的覆盖洞,现在补了两个。

## 阶段 2 的账

| | 之前(`33ed0fb`) | 之后(`10e76b8`) |
|---|---|---|
| `simulator.py` | 1552 行 / 40 个方法 | 1450 行 / 39 个方法 |
| 新增 | | `component/base.py` 120 行、`rollout/backend.py` 349 行 |
| 测试 | | +45 个节点,全部可归属 |

四个闸门全项通过,12 个 telemetry 文件相对 `bb1cd77` 的基线始终逐字节相同。

**闸门自己修了两个洞。** 一个是重命名漂移:`test_router_integration.py` 的容量包装器桩在
`inst.advance_one_event` 上,搬家之后它**静默空过**(断言 `violations == []` 恒真)。另一个更严重:
`diff_backends.py` 用 `sim._batches_iterations = ...` 关批量,那个属性消失后赋值变成创建死属性,
于是 `--mode batching` 在**拿一个 run 和它自己比**。闸门的批量等价性那一臂已经空了一段时间。
两处现在都断言自己的桩真的生效了。

## 做完之后

阶段 3(单一全局循环、router 拆 admit/place、拆 ingress 与 inventory)的 plan 在这一阶段之后再写。
那时 `Component` 和命名了范围的作废已经在位,循环要调用的东西才是确定的。
