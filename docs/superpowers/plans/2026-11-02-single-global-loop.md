# 阶段 3:单一全局循环

Spec: `docs/superpowers/specs/2026-10-31-component-protocol-unification-design.md`(D7-D10)。
阶段 1 见 `2026-10-31-engine-single-entry.md`,阶段 2 见 `2026-11-01-component-protocol.md`。

阶段 2 把三类参与者变成了 `Component`,作废范围写进了名字。**剩下的是控制流本身**:
`run()` 的外层 while、`_train()`、`_run_engine(deadline, stop_on_batch)` 的两个参数和两个调用点。

## 先说风险:这一阶段逐字节保真不再是免费的

前两阶段是搬家和改名,committed 状态的序列**按构造**不变,所以 12 个 telemetry 文件必然一致。
这一阶段不是:合并两个 `_run_engine` 模式会改变对齐、telemetry sync、以及 `_stage` 相对取批的
**先后顺序**。那些顺序是今天行为的一部分。

**你已经松了这个要求:"不用完全对齐,合理的改动就行"。** 但松的不是"随便改",松的是判据,
所以换一条判据:

- **逐字节一致从来不是目的,它只是"我没弄坏东西"最便宜的一个证明。** 松掉之后需要一个替代品:
  **闸门的每一处差异都要能说出原因,而且理由不能是"这样更好"** —— 要么是旧行为有 bug,要么
  是新顺序有一个说得出的理由。说不出原因的差异,按没通过处理。
- **两个对齐脚本是例外,它们要继续逐字节一致。** `psrl_aligned.sh` / `verl_aligned.sh` 不是普通
  回归用例,是**标定证据** —— 它们逐行转写真实 run 的配置,并且和真实 telemetry 对过
  (`verl_aligned.sh` 的头注释里记着"fraction simulated 0.261 vs real 0.015"这类诊断)。
  那些输出一漂,标定结论就跟着松动,而那个代价和这次重构无关。
  **所以:松下来的预算花在不碰这两个 run 的地方。**
- **不要为了"更对"去改变模拟的语义。** 比如改变 router 的放置顺序会改 KV 命中率,继而改一切 ——
  那不是重构,是换了一个模拟器,而且没有任何理由支持新的那个更对。
- 第 4 步风险集中,所以它自己再拆三小步,每小步一个 commit 一个闸门。

## 不需要新基线

`outputs/refactor-baseline/`(取自 `bb1cd77`)继续有效,四个闸门已经证明。照用:

```bash
bash outputs/refactor-baseline/gate.sh <step-name>
```

两条已经交过学费的纪律:**闸门跑着的时候不能改源文件**(共享文件系统);**改任何 `_` 前缀的名字
都要全仓 grep**,私有名字对测试不私有。再加阶段 2 自己学到的第三条:**任何测试或工具覆盖内部
实现时,要断言那个覆盖真的生效了** —— 阶段 2 抓到两处已经静默空过的验证。

---

## 第 1 步:`Trajectory` 自己回答"还有下一拍吗"(D9)

最小的一步,不动控制流。

1. 拆掉今天 `park_for_next_turn` 的"查 + 改 + 返回布尔"三合一,四个成员:

   ```python
   Trajectory.has_next_turn -> bool        # 查询,不改任何东西
   Trajectory.begin_tool_call(now)         # 变更,前置条件 has_next_turn
   AgentProxy.accept(traj)                 # 无条件接手,前置条件 traj.tool_wait is not None
   AgentProxy.discard(rid)                 # 这个 rid 被写掉了,别再等它
   ```

   调用点变成三步,决定权在该在的地方:

   ```python
   def _park_for_tool_call(self, req) -> bool:
       traj = self.trajectories.get(req.rid)
       if traj is None or not traj.has_next_turn:
           return False                    # 真完成,不是交接
       traj.begin_tool_call(self.t)
       self.agent_proxy.accept(traj)
       return True
   ```

   `accept` 要断言 `tool_wait is not None`:两步拆开之后,少调一步会让
   `speculate` 的 `min(key=...tool_wait.fire_time)` 炸在一个无关的地方。

   **`discard(rid)` 顺手把悬空指针也清掉** —— 如果 `_last_advanced` 指的正是被移除的那个
   trajectory,留着它就是个等着出事的悬空引用。今天不会出事只是因为下一次 `_run_engine` 重新
   seed 时 `speculate` 会覆盖它。阶段 2 那个断言 `KeyError` 的测试要跟着改成断言这个更好的性质。

2. `begin_tool_call` 必须重置 `req.prefilled = 0`。`_retire` 不像 `_release` 会清它,而非零
   `prefilled` 会让下次 `add_request` 的前缀命中查找直接早返回,跨拍 KV 复用从另一个口子失效。
   **这一条今天已经对,拆的时候不能丢。**

3. **D9 的第三段是错的,阶段 2 实测纠正。** spec 写的是"drop 一个正在等 tool call 的 trajectory
   时不碰 agent proxy 的 `pending`,调用照样触发、触发时发现 trajectory 已死就空转"。

   实际上 `_discard` 那句 `agent_proxy.pending.pop(req.rid, None)` 是**承重的**:没有它,
   tool call 返回时 `commit()` 会 `traj.resume()` 然后把一个状态已经是 `DROPPED`、已经在
   `self.dropped` 里的 request 交还给 router,router 会把它放出去再生成一遍 token。
   spec 设想的"空转"要求 `commit` 里有一个活性检查,而那个检查今天不存在。

   **D9 真正想解决的是"inventory 不该知道 agent proxy 的内部结构",这个诉求对。** 但解法不是
   去掉那次移除,而是给它一个名字:

   ```python
   AgentProxy.discard(rid)    # 这个 rid 被写掉了,不要再等它的 tool call
   ```

   inventory 调 `discard(rid)`,不再碰 `.pending`。移除行为一字不变,内部结构不再外泄。

   `tests/test_engine_queue_invariant.py::TestDiscardReachesTheAgentProxy` 覆盖这条路径
   (阶段 2 补的,之前一个测试都没有),这一步之后它必须继续过。

4. **publish 的 abort 对 agent proxy 没有影响,这件事已经查清并钉住了。** 实测:
   `abort_all` 是 per-instance 的,而 parked request 在那一拍结束时已经被 `_retire` 从实例上
   摘走了,所以 abort **摸不到它** —— 探针里 `aborted rids: []`,publish 前后 `pending` 一模一样。
   tool call 照自己的时刻触发,`_resume_from_tool_call` 把 request 交回 router。**不需要任何机制。**

   唯一和这个模型矛盾的地方方向正好相反:`on_interrupt` 收到的是 `list(self.inflight)`,
   里面**包括** parked trajectory 和还在 router 队列里排队的 request,两类都没有被中断。
   探针里有一次 `abort_all` 返回空、而 parked request 是 `on_interrupt` 列表里**唯一**的东西。
   已改成传真正被中断的那批(`aborted`),并补了三个测试
   (`TestPublishDoesNotReachAParkedTrajectory`)。两个 policy 的 `on_interrupt` 都是空实现,
   所以这是可观测地惰性的改动 —— 闸门会显示一致,而那是**真**的一致,不是空过。

**闸门**:`gate.sh step3-1`。

---

## 第 2 步:给 admission 的两半命名(D8)

1. **D8 的字面形式会改变放置顺序,不能那么做。** spec 写的是两个入口:
   `router.admit(group, t)` 和 `router.place(reqs, t)`。

   但今天 router 的队列里**同时**装着"stage 过但从未落地"和三条回环路径(权重更新 abort、抢占
   溢出 reclaim、tool call 返回)的 request,按 `sort_key` 和版本层统一排序,**一趟 dispatch
   走完**。拆成两个入口就得有两个队列或两趟,**那会改变谁先被放置** —— 继而改 KV 命中率,继而
   改一切。

   即使逐字节的要求松了,这条也不该做:**没有任何理由认为新的放置顺序比现在这个更对。**
   改了就是换了一个模拟器,而且换得没有依据。

2. **可以做的是给记账的两半命名。** 今天这两半是传给 `router.dispatch` 的两个回调,
   `_can_place_from_router` / `_commit_router_placement`,而后者第一行就是
   `if req.group_id not in self._admitted_group_ids:` —— 整段 group 记账藏在一个集合成员判断
   后面。拆成:

   ```python
   _admit_group(req)      # 首次落地:固定 v_traj、inflight、on_admit、ledger.begin、admit 行
   _record_placement(req, instance_id)   # 每次落地:on_route
   ```

   `dispatch` 仍然是一趟、一个队列、同一个排序。**被说出来的性质是"admission 是一个 group 首次
   落地的属性,从来不是重新落地的属性"** —— 这是 D8 真正的内容,今天是对的但看不出来。

3. router 侧唯一的实质变化:`dispatch` 的两个回调参数改名成说得出自己是什么的名字
   (`can_admit` / `on_placed` 今天的名字其实已经可以,确认后可以不动)。

**闸门**:`gate.sh step3-2`。纯命名与搬位置,telemetry 必须字节一致。

---

## 第 3 步:拆出 `ingress.py` 和 `inventory.py`(D10)

**纯搬家,零行为变化,diff 很大但风险最低。** 放在第 4 步之前,这样第 4 步的 diff 里剩下的
全是控制流。

1. `srl/simulator/ingress.py`:`_stage` / `_stage_one_group` / `_stage_one_agentic_group` /
   `_grant_ingress_credits` / `_default_ingress_groups` / `_next_request_shape` /
   `_next_agentic_request_shape` / `_grant_drop_replacements`,以及
   `_ingress_group_credits` / `_ingress_granted` / `_ingress_cap`。

2. `srl/simulator/inventory.py`:`inflight` / `pending` / `ready` / `ready_groups` /
   `consumed` / `dropped` / `dropped_reasons` / `trajectories` / `_staged_groups` /
   `_admitted_group_ids` / `_ledger`,行为是 `_collect` / `_retire` / `_discard` /
   `_expand_to_groups` / `take_batch` 的记账半边。

3. **两个硬约束。**

   - `_state()` 读遍 inventory 的每一个字段,而策略层拿到的 `SimState` 必须**和今天逐字段相同**。
     所以拆分后 `_state()` 要么留在 `Simulator` 里读 `self.inventory.*`,要么由 inventory 自己
     提供。前者改动小,先用前者。
   - `dropped_reasons` 与 `dropped` **平行**,因为原因存不到 `Request` 上(C++ 后端的 request
     不支持新属性)。`trajectories` 同理。拆的时候两个列表必须一起搬,不能只搬一个。

4. `_emit_inventory` / telemetry 调用点保持在原来的相对位置。**这一步任何 telemetry 行序的变化
   都是 bug,不是改进。**

**闸门**:`gate.sh step3-3`。

---

## 第 4 步:单一全局循环(D7)

风险集中在这里,所以再拆三小步。

### 4a. 事件分叉搬进组件

`_run_engine` 的循环体今天是三个 `if kind is ...` 分支加一长串布尔。搬成组件上的两个方法:

```python
Component.handle(sim)   # 我的事件提交了,接下来发生什么(第 5 节那张表的一行)
Component.effect(sim)   # 必须在对齐之后才能做的后续,默认 no-op
```

`effect` 只有两个实现:跨实例抢占的 `reclaim_preempted`、训练 deadline 的 `publish`。
`_run_engine` 的结构、两个参数、两个调用点**全部保留**,循环体变成一次 dispatch。

**这一步要先解决一个问题:`handle` 需要 `sim` 的哪些东西?** 如果答案是"几乎全部",那这个方法
只是把代码搬到另一个文件、参数叫 `sim` —— 那不是解耦,是换地方。做之前先把每个分支真正读写的
东西列出来;如果列表收不住,**这一步就不该做**,循环体留在驱动里反而更诚实。
这是头脑风暴阶段已经踩过一次的坑(7 个新动词换掉 7 个可读的直接调用)。

**闸门**:`gate.sh step3-4a`。

### 4b. 删掉 `stop_on_batch`

"批次凑齐了"从循环参数变成事件驱动的判断。

**这一步有一个必须保住的顺序细节。** 今天是:`stop_on_batch` 用 `_next_batch(consume=False)`
**peek**(不调 `on_batch_attempt`)→ break → `run()` 回到循环顶 → **`self._stage()`** →
`_next_batch(consume=True)`(调 `on_batch_attempt`)。

也就是说 **peek 和 consume 之间夹着一次 `_stage()`**。单循环里如果在完成事件那里直接 consume,
这次 stage 就没了。`_stage` 会 enqueue + dispatch,改变 `inflight` 和队列内容,而
`on_batch_attempt` 读的 `SimState` 里就有 `inflight`。**所以这不是可以顺手省掉的一步。**

peek/consume 分裂本身可以消失(D7 说得对),但 `on_batch_attempt` 的调用时机和它之前那次 stage
必须保住。做法:完成事件的 handler 里按今天的顺序走 `stage → consume`,而不是直接 consume。

**闸门**:`gate.sh step3-4b`。

### 4c. 删掉 `deadline`,把循环提到 `run()`

1. 训练条目自己的提交负责 publish 加 train 行 telemetry,`_train` 的"取批+定价"那一半搬到
   "批次变得可取"的那一刻。`_run_engine` 消失,循环在 `run()` 里。

2. **`_run_engine` 末尾那段 finalize 要找到新家。** 今天两个模式的收尾不同:
   `deadline` 模式是 `_align_instances(deadline, force_align_t_local=True)`,`stop_on_batch`
   模式是 `_align_instances(self.t, force_align_t_local=False)`。单循环里没有"嵌套调用返回"
   这个时刻,所以这段必须折进**真正需要它的那些 handler** —— 它存在的理由是嵌套循环返回后
   caller 要做跨实例的 committed 工作。折错地方会在 `t_local` 上出现差异,而那会直接体现在
   telemetry 里。

3. **活锁判定变成确定性的**:`_seed_events` 不给空闲实例推条目,所以队列为空就是活锁。
   `cfg.livelock_rounds` 和 `idle_rounds` 启发式删掉。

   **这是整个阶段唯一会改变 `SimResult` 的改动,而 `livelocked` 不是内部状态** ——
   `cli/main.py:687` 会打警告,`cli/staleness_plot.py` 和 `diagnosis/staleness.py` 都按它推理,
   三个测试断言它是 `False`。

   风险的具体形状:启发式要攒够 `livelock_rounds=50` 轮无进展才判,确定性判定**立刻**就判。
   那 50 轮里每轮都进一次 `_run_engine`,每次进入都 `telemetry.sync_all` —— **所以一个真的会
   活锁的配置,telemetry 会少 50 轮的行。**

   已查:闸门的五个配置(两个对齐脚本、两个 `diff_backends` mode)**都不走活锁分支**,所以这条
   改动在闸门上不可见。**这意味着闸门证明不了它** —— 和阶段 2 的 D6 一样的处境。所以它要么单独
   一个 commit 配一个直接构造活锁的测试,要么就不做,把启发式留着。**不要混在 4c 里。**

4. publish 之后必须再查一次批次可取性 —— 今天这件事由 `run()` 的外层 while 每轮重查承担,
   外层 while 删掉之后就没人做了,**最后一批会卡在 `ready_groups` 里**。

### 这三条顺序约束是硬的

spec D7 列了三条,这一阶段每一小步都要重新确认它们没被调换:

- `maybe_reshape` 必须在 dispatch **之前**,这次合并出来的槽位才能接到马上要放的那批活
- `stage + dispatch` 必须在取批**之前**,因为放置会把 group 塞进 `inflight`,而取批时
  `policy.on_batch_attempt` 读的 `SimState` 里就有 `inflight`
- 取批必须在**舰队已沉降、尚未重新投机**的窗口里,因为它内部的 cancel 会调 `inst.cancel`

---

## 回滚

每步一个 commit,这一阶段不动 C++、不重编 `.so`,所以回滚就是 revert 对应那一个。
第 4 步的三小步各自独立可 revert —— 这正是把它拆开的理由。

## 验收

四个闸门项之外,这一阶段额外要的:

- **agentic 配置单独跑一次。** 两个对齐脚本都不是 agentic,所以 E5 / E7(交接与 tool call
  返回)只有 agentic 配置覆盖,而第 1 步和第 4b 步正好动这两条路径。
- `tests/test_engine_queue_invariant.py` 全部继续过,包括那两个 discard 测试。
- 第 4c 步之后,**`SimResult.livelocked` 要和基线逐配置比对**,不只比 telemetry。

## 做完之后

spec 的 "Out of scope" 里还留着四处 router 热路径开销(`_candidates` 先建全部 `InstanceView`
再收窄、`committed_blocks()` 每次放置每个实例一次求和、`dispatch` 每放置一次重启版本扫描、
`RouterQueue.remove_one` 的 O(layer) + heapify)。那些要先测量再动,不属于这一阶段;唯一可证
等价的是把 `InstanceView` 的两个 block 计数改成惰性。
