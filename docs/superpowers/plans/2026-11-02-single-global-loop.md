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

## 第 1 步:`Trajectory` 自己回答"还有下一拍吗"(D9)—— 完成(`e2bb507` + `ebad83a`)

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

## 第 2 步:给 admission 的两半命名(D8)—— 完成(`d28b127`)

1. **D8 的字面形式会改变放置顺序,不能那么做。** spec 写的是两个入口:
   `router.admit(group, t)` 和 `router.place(reqs, t)`。

   但今天 router 的队列里**同时**装着"stage 过但从未落地"和三条回环路径(权重更新 abort、抢占
   溢出 reclaim、tool call 返回)的 request,按 `sort_key` 和版本层统一排序,**一趟 dispatch
   走完**。拆成两个入口就得有两个队列或两趟,**那会改变谁先被放置** —— 继而改 KV 命中率,继而
   改一切。

   即使逐字节的要求松了,这条也不该做:**没有任何理由认为新的放置顺序比现在这个更对。**
   改了就是换了一个模拟器,而且换得没有依据。

2. **可以做的是把"只在首次落地发生"的那一段提出来命名。** `_commit_router_placement` 第一行是
   `if req.group_id not in self._admitted_group_ids:`,整段 group 记账(固定 `v_traj`、rekey、
   `inflight`、`on_admit`、`ledger.begin`、admit 行)藏在那个集合成员判断后面。提成
   `_admit_group(group_id)`。

   `dispatch` 仍然是一趟、一个队列、同一个排序。**被说出来的性质是"admission 每个 group 发生
   一次、在它第一个成员落地的时候,而重新落地只是一次放置上报"** —— 这是 D8 真正的内容,
   今天是对的但看不出来。

3. **只提一个,不提两个。** plan 原来还要提一个 `_record_placement(req, instance_id)`,但那一半
   只有一行 `policy.on_route(...)`,已经足够清楚;为了对称再包一层是噪音。
   `dispatch` 的回调参数名(`can_admit` / `on_placed`)已经说得清自己是什么,不动。

**闸门**:`gate.sh step3-2`。纯命名与搬位置,telemetry 必须字节一致。

---

## 第 3 步:提出 `_consume_batch` —— 完成(`d28b127`);D10 后来也拆了(`6a8ae96`)

### 为什么推迟拆模块

量过了:11 个 inventory 字段在 `srl/` 里有 **106 个** `self.X` 引用,外加 5 个测试文件和
`runtime.py` 里 **26 处** `sim.X`。`AGENTS.md` 禁止兼容转发,所以 132 处全都要改。

**最强的理由不是churn,是时机:别沿着第 4 步马上要挪动的接缝去切文件。** 第 4 步要把
`run` / `_train` / `_run_engine` 的职责重新分配,现在定下的 `ingress` / `inventory` 边界很可能
正好切错位置,然后第 4 步还得再搬一次。拆模块的价值在循环变简单**之后**才兑现。

所以 D10 推迟到阶段 3 做完,届时按真实的接缝重新判断。

### 现在做的是其中真正有价值的那一块

第 3 步里**唯一**第 4 步会用到的东西,是把 `_train` 前半截的"取批记账"提成一个有名字的方法:

```python
_consume_batch(batch)   # 从 ready_groups / ready 摘掉、ledger.drop、释放 sticky pin、
                        # consume_version、consumed、n_consumed、consume 行、_emit_inventory
```

今天这约 20 行和定价、`_run_engine(deadline=)`、publish、train 行 telemetry 挤在同一个
`_train` 里。第 4b/4c 步要做的事就是**把这一段移到"批次变得可取"的那一刻**,所以它必须先是一个
可以整体搬动的单元。`_train` 剩下的部分变成定价 + 启动。

**闸门**:`gate.sh step3-3`。纯提取,telemetry 必须字节一致。

---

## 第 4 步:单一全局循环(D7)—— 训练那一半完成(`714d9be`),循环那一半不做

风险集中在这里,所以再拆三小步。

### 4a. ~~事件分叉搬进组件~~ —— **不做,已量过**

plan 原来要把循环体搬成组件上的 `handle(sim)` / `effect(sim)`(spec D7),并且写了一条自我否决
条件:"先把每个分支真正读写的东西列出来;如果列表收不住,这一步就不该做"。

**量了,收不住:**

| 分支 | 代码行 | 用到的 `self.` 成员数 |
|---|---|---|
| TRAINING_SYSTEM | 7 | 5 |
| AGENT_PROXY | 16 | 9 |
| ROLLOUT_INSTANCE | 62 | **19** |

rollout 那一支要的是:router、policy、ingress 配额、dynamic fleet、telemetry、全局钟、
inventory(经 `_collect`)、以及**另一个组件**的作废。搬成 `RolloutComponent.handle(sim)`
就是一个需要 `sim` 几乎全部的方法 —— 那不是解耦,是把驱动的函数体搬进组件、再把驱动叫 `sim`。
这正是头脑风暴阶段被否掉的那个东西。

**而且 spec 自己是矛盾的。** D10 的那张表已经把这段逻辑判给了驱动:

| 这段逻辑 | 在哪 |
|---|---|
| 丢掉自己的 log,交出 `event.completed` | `RolloutComponent.commit()` |
| 逐个请求:交接还是退役,加 group 记账 | inventory |
| **两个布尔加有序后续** | **`simulator.py` 的循环** |

D7 的 `handle` / `effect` 和 D10 的这一行说的是反的。**D10 那行是对的**:循环体不是"我的事件
触发后我做什么",而是"**模拟**接下来做什么" —— 一次完成会释放 KV(router 的事)、可能释放策略
容量(policy 的事)、可能凑齐批次(inventory + policy)、可能解锁 ingress(配额)、可能触发
reshape(dynamic fleet)。这些都不属于那个 rollout instance;它的职责在"这些请求生成完了"就结束了,
而那一句已经在 `commit()` 里。

所以第 4 步只剩 4b 和 4c:**删参数、提循环,不搬函数体。**

### 停在这里:4b / 4c 和策略层的两级取批协议不兼容(已量)

**这不是"有风险",是不兼容。** 量出来的:

`verl_aligned.sh`(verl_v1 策略)一次完整 run:

```
on_batch_attempt 调用        12 次,全部来自 run() 的外层 while
                              0 次来自引擎
其中返回了非空 cancel         6 次
累计取消                    128 个
训练步数                      5
```

`psrl_aligned.sh`(psrl 策略)的 `on_batch_unavailable`:外层 5 次、引擎 743 次,
但那个策略的副作用分支(`_maybe_proactive_filter` / `stuck_since`)**一次都没进** —— 所以
psrl 那边是惰性的,没问题。**问题全在 verl 那 128 个取消上。**

**为什么单循环重现不了 12。** `_next_batch` 自己的 docstring 把这套说清楚了:

> `peek_batch` alone (pre-eviction, a superset of what `take_batch` can select) never
> under-reports availability, so deferring costs at most one extra `_run_engine`
> round-trip, never a missed stop.

嵌套是**故意的两级协议**:

| 层 | 做什么 | 调 hook 吗 |
|---|---|---|
| 引擎内 `stop_on_batch` | `peek_batch`,"可能凑齐了" | **不调**(`consume=False`) |
| 驱动 `run` 外层 | `on_batch_attempt` + `take_batch`,权威判定 | **调**,而且会驱逐 |

5 次训练对应 12 次调用,差的 7 次正是 docstring 说的那种 round-trip:peek 说可能有,
驱逐把它拿掉了,于是这一轮不训练、重进引擎。**合并两级之后,这个 hook 要么每次完成都调
(743 次,驱逐量暴增),要么每次真取批才调(5 次,少 7 次驱逐)—— 都不是 12。**

而且这 128 个取消改动的是 `verl_v1._credit`,直接改变 verl 对齐 run 的输出,而那是**标定证据**。

**另一件事:单循环的"队列空 = 活锁"也是错的。** 今天 `_run_engine` 带着空队列返回是**正常**的 ——
所有实例都空转了,`run` 接着 stage 新活再进来。单循环会把第一次这种时刻判成活锁直接终止。
所以活锁判定也绑在这个两级结构上,不能单独删。

**结论:D7 的单一全局循环与策略层这套有文档、承重的两级取批协议不兼容。** 不该为了结构上的
统一去拆一个有意为之的协议。阶段 3 到第 3 步为止。

下面 4b / 4c 的原文保留,作为"查过、并且为什么不做"的记录。

### 4b. ~~删掉 `stop_on_batch`~~(不做,见上)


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

**agentic 的覆盖缺口已经补上了(`gate.sh` 现在跑事件 trace)。** 查过:
`diff_backends.py` 里 "agentic" 出现 **0** 次,两个对齐脚本也都 **0** 次 —— 也就是说
E5 / E7(交接与 tool call 返回)**从来没有进过逐字节闸门**,而阶段 3 第 1 步正好动这两条路径。

现在 `gate.sh` 跑 `outputs/trace_events.py` 的三个配置并和
`outputs/refactor-baseline/traces/` 逐行比对,其中 `agentic` 是**唯一**覆盖那两条路径的闸门项。
附带好处:trace 的差异指向第一个分叉的**事件**,而不只是"哪个文件不一样"。

其余:
- `tests/test_engine_queue_invariant.py` 全部继续过,包括那两个 discard 测试。
- 第 4c 步之后,**`SimResult.livelocked` 要和基线逐配置比对**,不只比 telemetry。

## 最终账

| Commit | 内容 |
|---|---|
| `0f9276b` | 这份 plan,并否掉 D8 字面形式与 D9 第三段 |
| `e2bb507` | `on_interrupt` 收到真正被中断的那批,不是整个 inflight |
| `ebad83a` | `has_next_turn` / `begin_tool_call` / `accept` / `discard(rid)` |
| `d28b127` | `_admit_group` 与 `_consume_batch` 提取 |
| `714d9be` | 训练事件自己 publish + 上报,`_run_engine` 零参数 |
| `2f6efce` | 划掉 spec D9 第三段,把 agentic 接进闸门 |
| `0e18650` | inventory 契约变成断言 |
| `6a8ae96` | `Inventory` 类,六个转移,零协作者 |

`simulator.py` 1552(阶段 2 起点)→ **1517**,其间还长出了 `component/base.py`、
`rollout/backend.py`、`simulator/inventory.py` 三个有单一职责的文件。

## 四处 plan/spec 被实测否决

每一处都是"先量再改"换来的,不是风格偏好:

| 原计划 | 实测 | 结论 |
|---|---|---|
| D7 单一全局循环(4b/4c) | verl 对齐 run 里 `on_batch_attempt` 12 次调用对 5 次取批,**全部**来自外层;那 7 次差额正是真实 verl "取出来→查→被驱逐→回去等"的来回 | **两级结构是建模的一部分**,不是实现噪音。不做 |
| D7 "队列空 = 活锁" | trace 里队列被取空是**常态**(所有实例都在等 tool call,时钟从 0.1355 跳到 0.4109) | 规则本身是错的 |
| D7 4a:循环体搬进组件 | rollout 分支 62 行要 **19** 个 `self.` 成员 | 需要 `sim` 几乎全部的 `handle(sim)` 不是解耦 |
| D8 两个放置入口 | router 队列里首次落地和三条回环路径统一排序、一趟走完 | 拆开会改放置顺序 → 改 KV 命中率 → 改一切,而且没有依据认为新顺序更对 |
| D9 第三段:不碰 `pending` | 去掉那次移除,`commit()` 会把 `DROPPED` 的 request 交回 router 再生成一遍 | 诉求对,解法是给它命名(`discard(rid)`) |
| D10 整体搬方法 | 7 个方法要 15 个外部成员;但对字段的写入只在 6 个方法里,且**转移本身零耦合** | 搬**转移**,不搬方法 |

## 三次"验证本身失效",都不是闸门自己发现的

1. `diff_backends` 的批量臂在拿一个 run 和它自己比(覆盖 `_batches_iterations` 的赋值变成了死属性)
2. 容量测试的桩不再被调用,断言恒真
3. 事件 trace 用 `%.9f` 打印,掩盖了一处真实的浮点结合律差异

**规则:任何测试或工具覆盖内部实现时,断言那个覆盖真的生效,并数一下观察到几次。**
数值比对一律 `repr`,不用固定精度。

另外:闸门对 agentic 的覆盖曾经是**零** —— `diff_backends.py` 和两个对齐脚本里 "agentic"
各出现 0 次,而 spec 的验收行明明写着要跑。现在 `gate.sh` 跑三个配置的事件 trace,`agentic`
是唯一覆盖 E5/E7 的闸门项。

## 还剩什么

按"先量再动"排序,最该先做的在最前面:

1. ~~**`ingress` 没有模块可拆,但 `_stage_one_group` 本身该拆。**~~ **做了,但做的不是拆分
   (`f08c859`)。**

   量出来真正的问题不是方法内部,是**两个方法之间 10 行照抄**:`_stage_one_group`(25 行)和
   `_stage_one_agentic_group`(30 行)只有 3 行不同 —— 取 shape 的函数、`target_len` 的来源、
   以及 trajectory 带不带 pending turns。其余全部相同:rid/group 计数器、注册 trajectory、
   `inv.staged`、`router.enqueue`、逐个成员的 telemetry 行。

   **谁往那 10 行里加一步,都要记着在两边都加,而没有任何东西会报警。** 这才是缺陷。现在两个
   caller 都委托给 `_stage_group(next_shape)`,剩下的唯一差异就是传哪个 shape 函数。

   把它拆成"造请求"+"注册"会得到两个各需 8 个协作者的类 —— 正是 4a 和 D10 被取消的那个形状。

2. ~~**"E7 不 stage"** 仍挂着。~~ **完成(`7a94a1c`)。** 量完发现那次 stage 是死代码:
   274 次调用、六个配置,手上有配额 0 次。模拟结果完全不变。

3. ~~**`maybe_reshape` 只在 E6 调用**,而 E8 的 publish 才是舰队最可能出现空闲实例的时刻。~~
   **量完了,不该加。** 观察是对的,结论反了。

   `abort` 模式下 publish 会 abort 掉所有请求,所以那一刻舰队**必然是空的** —— 但那个"空"是
   权重更新自己造出来的,不是低负载的信号。加一次 reshape 就会:

   | | 基线 | 加了 publish 时 reshape |
   |---|---|---|
   | 模拟耗时 t | **4.015** | **37.723**(9 倍) |
   | reshape 成功次数 | 0 | 7(来回抖动) |
   | 结束时 awake | 两个 TP1 槽 | 一个 TP2 槽 |

   机制很直接:**abort 排空 → reshape 看到 residents=0 → 合并成一半容量 → 紧接着整个被 abort 的
   积压被放到那一半容量上 → 负载回来后又拆开。** 这正是 planner 自己 docstring 里警告的那种抖动
   ("equal or lower thresholds thrash every reshape")。

   `in_place` 模式是另一回事:那里 publish 不 abort,量的结果是**完全相同的输出**
   (consumed=24 / t=9.871 / awake_end 一样),只是多调了 8 次 planner —— 一次无害的冗余。

   所以:不兼容 `abort` 这种主流配置,在 `in_place` 下没用。不加。

4. **agentic 没有标定锚点。** `extract_agentic_workload_trace` 没有生产调用者,所以 agentic 侧
   没有"模拟 vs 真实"的对照 —— psrl/verl 那两个标定 run 在 agentic 上是空缺的。注意那个文件
   属于另一个会话的在改范围。

5. **router 热路径四处**(spec Out of scope):`_candidates` 先建全部 `InstanceView` 再收窄、
   `committed_blocks()` 每次放置每个实例一次求和、`dispatch` 每放置一次重启版本扫描、
   `RouterQueue.remove_one` 的 O(layer) + heapify。**agentic 工作负载按 turn 数放大这些。**
   唯一可证等价的是把 `InstanceView` 的两个 block 计数改成惰性。

## 怎么继续用这套闸门

```bash
bash outputs/refactor-baseline/gate.sh <step-name>
```

比五样:`diff_backends` 两个 mode、pytest 的 FAILED/ERROR 集合、收集到的节点名、
12 个 telemetry 的 md5、三个配置的事件 trace。产物约 670 KB(跑完自动删掉 5.5 GB 的 telemetry)。

三条纪律,每一条都是交过学费的:

- **闸门跑着的时候不要改任何文件。** 共享文件系统。污染过的结果不管显示什么都没价值 ——
  该杀掉重跑,不要去解读。
- **参照会漂。** 另一个会话也在这个分支上提交。节点名的 diff 能把每一处变化归属到人,
  通过数不能。
- **参照在 gitignore 的 `outputs/` 下。** 备份在 repo 外的 `simrl-gate-backup/`,
  重新生成的命令写在 `traces/ORIGIN` 里。
