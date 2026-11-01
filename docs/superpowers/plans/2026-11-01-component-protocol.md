# 阶段 2:Component 协议与按类别限定的作废

Spec: `docs/superpowers/specs/2026-10-31-component-protocol-unification-design.md`(D1 的其余部分、
D6)。阶段 1 见 `2026-10-31-engine-single-entry.md`。

这一阶段**不动控制流**。`run()` / `_train()` / `_run_engine(deadline, stop_on_batch)` 的结构、
两个调用点、两个参数全部保留 —— 那些是阶段 3。这一阶段只做两件事:把"三者形状一样"变成代码,
以及把作废范围从"写在循环函数体里的四条规则"变成"按类别限定、从实际发生的事推导"。

## 不需要新基线

阶段 1 已经证明了对齐脚本相对 `outputs/refactor-baseline/`(取自 `bb1cd77`)逐字节相同,所以
那份基线对这一阶段继续有效。闸门脚本照用:

```bash
bash outputs/refactor-baseline/gate.sh <step-name>
```

它比对三样:`diff_backends` 两个 mode、pytest 的 FAILED/ERROR 节点集合与通过数、12 个 telemetry
文件的 md5。通过数的任何变化都必须能被这一步删/增的测试数精确解释。

**阶段 1 学到的两条,这一阶段同样适用。** 共享文件系统意味着闸门跑着的时候不能改源文件。
私有名字对测试不私有:改任何 `_` 前缀的名字都要全仓 grep,不能只扫 `srl/`。

---

## 第 1 步:`Component` 基类,让 training 和 agent 实现它

最小的一步,没有行为变化。

1. 新建 `srl/component/base.py`:

   ```python
   class Component(ABC):
       kind: ClassVar[ComponentKind]
       cid: int

       @property
       @abstractmethod
       def has_speculation(self) -> bool: ...
       @abstractmethod
       def peek(self): ...        # 幂等:返回缓存的待定事件
       @abstractmethod
       def commit(self): ...
       @abstractmethod
       def rollback(self) -> None: ...
   ```

   `ComponentKind` 从 `component/rollout/engine/event.py` import。**不要把它搬到 `base.py`**:
   `base.py` 还要从 engine 引用 `Request`,engine 再反向引用 base 就成环。engine 是最底层。

   **`advance_to` 不在基类里**,理由见 spec D1。

2. 基类有三条实现约束,来自 `tests/test_run_engine_components.py` 的 monkeypatch 方式:
   **不能用 `__slots__`、不能 `@final`、不能把方法存成未绑定引用**。先去读那四个测试再写基类。

3. `TrainingSystem` 和 `AgentProxy` 实现它。现有方法名保留,基类的抽象方法用新名字时加薄转发,
   或者直接改名加改调用点 —— 后者更干净,调用点只有 `simulator.py`,但要连 `tests/` 一起 grep。

   `peek()` 必须**幂等**。`AgentProxy.advance_one_event` 今天已经是(纯 `min`),
   `TrainingSystem.advance_one_event` 也是(固定返回 deadline)。所以这一步只是把这个已有性质
   写进协议,不改实现。

4. `rollback()` 的三个实现差别很大,这是对的:training 抛异常(它永远
   `has_speculation == False`,循环不会碰它,抛异常是 tripwire),agent 把缓存指针设回 None。

**闸门**:`gate.sh step2-1`。通过数应当不变。

---

## 第 2 步:`RolloutComponent` 与后端选择搬家

1. 新建 `srl/component/rollout/backend.py`,装三样:

   - `RolloutBackend`:**结构化 `Protocol`**,声明两个引擎共有的面。必须是 Protocol 而不是
     ABC —— `CppRolloutInstance` 是 pybind 类型,不能继承 Python 基类。
   - `RolloutComponent(Component)`:包一个 backend。它是继承基类的那一层,裸引擎还是裸引擎。
   - `build_rollout_fleet(cfg, rollout_cost, rollout_costs, backend)`:从 `simulator.py` 底部
     搬过来的 `_BACKENDS` / `_make_cpp_instance` / `_cpp_request_class` / `_make_cpp_cost` /
     `_python_engine_only_components`,外加构造函数里的 native/cpp 分叉。

2. **`_iteration_batching` / `_batches_iterations` 搬进 `RolloutComponent`。** 它是 `peek()` 的
   内部策略:per-instance telemetry 流被抑制时才批量。搬完 `simulator.py` 不再有这个概念。

3. `peek()` 里那个 `batch_until` 的三态要照搬,**不能简化**:

   ```python
   batch_until = _queue_top(queue) if self._batches_iterations else None
   ```

   `_queue_top` 在队列空时返回 `_NO_BATCH_BOUND`(而不是 `None`),理由见阶段 1 的 commit。
   `_queue_top` 也跟着搬进来 —— 它是 `advance` 的边界,不是驱动的事。

4. **这一步最需要先定的设计问题:router 和 forecast 要的是引擎面,不是组件面。**

   `Router._place` 调 `self.instances[iid].add_request(req, t)`,`Router._view` 读 `get_load` /
   `free_blocks` / `committed_blocks` / `peek_hit_tokens` / `step_time_delta` / `kv_blocks` /
   `block_size` / `tp`。`SchedulingRuntime.instances` 和 `InstanceState.from_instance` 同样要
   引擎。**不要让 `RolloutComponent` 转发这一整片面** —— 那是把两个角色揉成一个类。

   决定:`Simulator.instances` **继续是引擎列表**,交给 router、forecast、telemetry;新增
   `Simulator.components` 作为队列参与者的注册表,其 rollout 条目包的就是 `instances` 里的同一个
   对象。不变量:**同一批对象的两个角色,按下标对齐**,在 `Simulator` 的 docstring 里写明。

   `SlotFleet`(dynamic_parallel)继续建引擎并 rebind router,由 `Simulator` 在外面包一层组件。

5. `has_speculation` 的两个读者(`simulator.py` 的 `_undo_events`、`router.py` 里 `dispatch`
   开头那句断言)保持读引擎,因为 router 持有的就是引擎。

**闸门**:`gate.sh step2-2`。这一步只是搬家,telemetry 必须字节一致。

---

## 第 3 步:四个函数收成两个,队列按类别过滤重建

1. `_align_instances` / `_undo_and_align` / `_seed_events` / `_refresh_agent_proxy_event` 收成:

   ```python
   _undo_and_align(t, force)      # 作废 + 对齐 rollout 舰队。保留两趟(先全部 commit,再 advance_to)
   _seed_events(kinds)            # 对给定类别重新问 peek(),推回队列
   ```

2. **队列从整体清空改成按类别过滤重建**:

   ```python
   self.queue = [e for e in self.queue if e[1] not in kinds]
   heapq.heapify(self.queue)
   ```

   不变量:每个参与者在队列里最多一条,所以长度不超过 `n_instances + 2`。**要用断言把这个不变量
   钉住**,因为后面两条都依赖它。

3. **删掉 pop 时的陈旧条目判定。** 今天 `_run_engine` 的 AGENT 分支有一段"重新问一次
   `advance_one_event`,时间不匹配就 `continue`",因为 `_refresh_agent_proxy_event` 推新条目时
   删不掉旧的。过滤重建之后队列里永远不会有陈旧重复条目,那段判定就没有意义了。

   **这是这一步唯一会悄悄出错的地方**:如果过滤重建漏了某条路径,陈旧条目会被当成有效事件提交,
   而那段判定正是今天兜住它的东西。所以要新增一个测试,断言"队列里每个 `(kind, cid)` 至多一条"
   在每次 pop 之前都成立。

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
   `agent_proxy.undo_last_event` **确实**被 training 的广播调用。改成推导之后,如果那个测试的
   publish 并没有砍掉任何 parked trajectory,它就会失败 —— 那是**预期的、正确的**失败。先读那个
   测试,再决定是改断言(断言"仅当真的砍了 parked trajectory 时才作废")还是补一个砍掉的场景。

**闸门**:`gate.sh step2-3`,外加那个"每个 `(kind, cid)` 至多一条"的新测试。

---

## 回滚

每步一个 commit。这一阶段不动 C++、不重编 `.so`,所以回滚就是 revert 对应那一个,没有阶段 1
第 5 步那种二进制产物的顾虑。

## 做完之后

阶段 3(单一全局循环、router 拆 admit/place、拆 ingress 与 inventory)的 plan 在这一阶段之后再写。
那时 `Component` 和按类别限定的作废已经在位,循环要调用的东西才是确定的。
