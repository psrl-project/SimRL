# ThunderAgent Original：实现、暂停/继续优先级，与 9B KV 饱和下的 buffer 扫描

**一句话**：原版 ThunderAgent 不做生成长度预测，只给每个 active program 固定留
`BUFFER_PER_PROGRAM=100` token；在 9B b64、KV 打满的 workload 上，把固定预留调到
3k（G3 通过）可把 span 从 57.6k 降到 32.2k（**1.79×**）；联合扫进一步找到
**`B=8192, tick=10000, w=1.0`**：span **29.8k**、相对同时刻对照 **1.945×**（相对旧默认
**1.934×**）、命中率 **94.2%**、G3 通过（+0.60%）。SimRL 的 `thunder_agent_original` 在
暂停/继续优先级上原本与上游不一致；8 臂 ablation 显示 upstream 顺序/pending filter 反而慢
2.7–4.1%，性能最优是 legacy + 不 filter。

日期：2026-11-21
代码：主表和 5 s 扫描是 SimRL `0874997`；联合扫是 `/tmp/simrl_joint`（`38d7e24` + patch，
五个 srl 文件与 `3aba823` 逐字节相同）。上游实现为
`/apdcephfs_zwfy/share_303760348/lhy/paper_reading/ThunderAgent`。
实验：`workflow/validate/experiments/thunder_buffer_sweep.py`、
`thunder_joint_sweep.py`；数据：`outputs/simulate/thunder_buffer_sweep/`、
`thunder_joint_sweep/`、`thunder_joint_extra/`、`thunder_joint_extra2/`。

**Pinning caveat.** `workflow/validate/scripts/preflight.py` 在这台机器上会 blocking，因为
conda env 的 editable install 把 `srl` 指到 `/tmp/simrl-breakpoint-s2/srl`，不在主树里。
5 s 主表是在主树 `0874997` 上直接跑 `sky_swe_9b.sh` 得到的（脚本把 `ROOT_DIR` 放在
`PYTHONPATH` 最前，已确认导入主树的 `srl`）；`1280/1408/4608/5632/7168/7680/9216/16384`
落在中途另一个 commit `2b25b96` 上，已按 G5 剔除。

联合扫时主仓正在被另一个 session 并发修改（`thunder_agent_original` 后来改名
`session_pinned`），所以联合扫固定在 `/tmp/simrl_joint`：`38d7e24` + 本 patch；该 worktree
的五个 srl 文件与 commit `3aba823` 逐字节相同，manifest 记录 `head=38d7e24, dirty=true`。
这是“同一 worktree + 同一份代码”，不是带 fingerprint 的 `workspace run`；
严格 G5 需要把所有臂放进同一个 dev workspace，用 `workspace run` 重跑，每一行才会记同一个 `code.fingerprint`。

---

## 0. 先给结论

1. **没有“生成长度预估”**。上游 ThunderAgent 只在每个请求到达时用字符数估一次**当前上下文**
   token（`len(json.dumps(payload)) / char_to_token_ratio`），请求结束后用 vLLM 返回的真实
   `total_tokens` 覆盖；容量公式里再给每个 active program 固定留 `BUFFER_PER_PROGRAM = 100`
   token。它不看 `max_tokens`，不看历史 completion 长度，也不看下一步 tool 输出会有多长。
   `backend/state.py` 里另有 `DECODE_BUFFER = 512`，但全仓库没有任何引用，是死代码。
2. **SimRL 的 `thunder_agent_original` 也没有预估**。`SessionInfo` 只暴露
   `total_tokens`（`prompt_len + generated` 的高水位）、status、hang_state、instance_id；
   workload 里的 `next_gen_len` / `tool_tokens` 对 scheduler 不可见。`buffer_per_session=100`
   是唯一的前瞻余量，而且它按**所有 active session** 乘上去，不是按“即将返回的那条会话”留。
3. **暂停/继续的优先级在上游和 SimRL port 之间原本不一致，现已修正。** 上游是
   `REASONING(step>1) > NEW(step=1) > ACTING`；修复前 port 是 `unplaced(new) > hung`，
   把“tool 已返回、只等 continue 的会话”放到新会话后面，并且用 `break` 停止选择。
   现在的 port 是 `ready-hung/preempted > new`，pending-hung 被过滤，选择用 `continue`；
   `thunder_agent` 和 `thunder_agent_original` 都改了。
4. **9B b64 / 无 256 cap 这一组确实把 KV 打满了**：time-mean KV ≈ 91.7%，81% 的时间
   ≥95%，61% 的时间 ≥99%，2,429 次 preemption（manifest）、106M token 的 reprefill。默认
   `buffer=100` 在整轮口径下只覆盖 5.7% 的“下一轮需要”（trace 中下一轮
   `next_gen_len + tool_tokens` 的中位数 547、p90 2,962）；按 tick 口径，它也只覆盖
   27.7% 的 tool 输出块。
5. **buffer 扫描 + 联合扫**：5 s 单 B 扫描的 gated 最优点是 `B=3072`（32,185 s，1.790×）；
   联合扫找到了更好的 gated 点：**`B=8192, tick=10000, w=1.0`**，span **29,787 s**，
   相对同时刻的 B=100 对照（57,949 s）是 **1.945×**（相对旧默认 100/5 s 是 **1.934×**），
   命中率 **94.2%**，`tokens_per_group` 漂移 **+0.60%**（G3 通过），preemption **0**。
   `B=12288/t10000/w1.0` 是 29,841 s（1.942×，+0.92%，也 G3 通过），两者基本并列。
   **5 s 下 B=8192 的 G3 失败（+2.05%）是 tick 选错造成的；10 s 的控制 mix 让它通过，
   但两者绝对 span 几乎一样（29,797 vs 29,787）——1.945× 是同时刻比值，1.934× 才是相对
   旧默认的绝对收益。** 默认 100 只比不调度快 3.4%，B=8192/10 s 快 **1.93×**。详见 6.16。
6. **已经先修了三处，并加了 B_gen/B_env knob；但 A/B 显示它们不是性能 win**：
   - continue 三层：ready-hung / preempted > new > pending-hung；pending-hung 不再进入候选；
   - `_continue_global` 的 `break` 改成 `continue`；
   - `ThunderAgentScheduler` 和 `ThunderAgentOriginalScheduler` 都支持
     `buffer_per_generate` / `buffer_per_env`，默认回退到 `buffer_per_session`。
   但 6.14/6.15 的 A/B + 8 臂 ablation：新代码 B=100 慢 0.64%、B=3072 慢 3.65%；
   性能最优是 **legacy + `filter_pending_hung=False`**（32,184.8，和旧代码逐位相同）。
   `pending-hung` filter 是最大单一回退（+4.08%）：那条 no-op continue 其实在为“tool 还没
   返回”的会话预留 BFD 容量，不能简单删掉；upstream tier order 本身也 +2.7%–3.8%。
   **性能路径用 legacy/false/false；upstream 留作 fidelity flag。`B_gen=128/B_env=3072`
   只等于 B=100；`B_gen=3072/B_env=6144` 是 31,792（+0.63%，1.812×），比单 B=3072
   好 1.2%，但仍不如 `8192/t10000` 的 29,787。** 联合扫已经跑完：最佳 gated 是
   `B=8192, tick=10000, w=1.0`（1.945×）；剩下值得做的是 per-session 预测和 KV 水位控制器。

---

## 1. 两个实现层：上游 vs SimRL port

### 1.1 上游 ThunderAgent（`paper_reading/ThunderAgent`）

上游把“会话”叫 program。`MultiBackendRouter` 同时负责三件事：

- 给每个 program 维护 `status`（`REASONING`：在 GPU 上生成或有一个待发请求；`ACTING`：在跑 tool）
  和 `state`（`ACTIVE` / `PAUSED` / `TERMINATED`）；
- 每 `scheduler_interval`（默认 5 s）做一次 `_scheduled_check()`：
  1. 拉每个 backend 的最新 metrics；
  2. `_greedy_resume()`：从全局 paused pool 里恢复 program；
  3. 对每个 `remaining_capacity() < 0` 的 backend 做 `_pause_until_safe()`。
- 新 program 的首次放置：如果全局 paused pool 为空，且某个 backend 的
  `remaining_capacity() >= estimated_tokens + BUFFER_PER_PROGRAM`，选
  `active_program_tokens` 最小的 backend；否则进全局队列等 resume。

容量公式（`backend/state.py:185-194`）：

```
used = (reasoning_tokens + acting_token_weight * acting_tokens)
       - shared_tokens
       + active_program_count * BUFFER_PER_PROGRAM
remaining = total_kv_tokens - used
```

其中 `shared_tokens = reasoning_program_tokens - vllm_actual_used_tokens`
（`backend/state.py` 的 `update_shared_tokens`），是 prefix-cache 的全局抵扣；
`BUFFER_PER_PROGRAM = 100`（`backend/state.py:23`）。

### 1.2 SimRL 的 `thunder_agent_original`

SimRL 把上游的一个 router 拆成两层：

- **session scheduler**：`srl/component/agent/session/thunder_agent_original.py`，
  继承 `ThunderAgentScheduler`（`thunder_agent.py`），只决定 hang/continue；
- **router strategy**：`srl/component/rollout/router/strategies/thunder_agent_original.py`，
  不自己做选择，只执行 scheduler 通过 `set_pin` 写下的目标实例；第一次放置例外。

`ThunderAgentOriginalScheduler` 固定了 `continue_scope="global"`、
`hang_generate_mode="deferred"`，并增加了 `peek_wants_tick`：只要有 unplaced session，
每个 tick 都要看一眼，否则 hard-pin 的 router 永远不会放置它。

`SessionInfo`（`srl/component/agent/session/base.py`）只有：

```python
session_id, instance_id, status, hang_state, total_tokens
```

`total_tokens` 是 `prompt_len + generated` 的高水位（`SessionState.total_tokens`，
`proxy.py` 的 `accept`/`commit` 里 `max(...)` 更新）。`generated` 包含模型生成和 tool 输出
（`Trajectory.resume()` 把 `tool_tokens` 加进 `generated`），但**不包含下一轮**的生成。

---

## 2. 到底有没有“预估生成长度然后留空位”？

### 2.1 上游：只有当前上下文的字符/token 估算

`router.py:371-458` 的 `update_program_before_request`：

```python
state.context_len = len(json.dumps(payload))
state.total_tokens = int(state.context_len / self.char_to_token_ratio)
```

`char_to_token_ratio` 初始 5.0（1 token ≈ 5 字符），每次请求结束后用实际
`prompt_tokens` 做 momentum 更新（`router.py:479-491`）：

```python
ratio = 0.2 * (context_len / prompt_tokens) + 0.8 * ratio
```

这只是**当前请求的 prompt** 的 token 估算；请求结束后 `state.total_tokens = total_tokens`
（真实 prompt + completion）。没有：

- 读请求里的 `max_tokens` / `max_completion_tokens` 做上界；
- 用历史 completion 长度预测下一轮；
- 用 tool 输出长度预测下一轮；
- 按会话长度缩放 buffer。

唯一的“空位”就是 `BUFFER_PER_PROGRAM = 100`，而且它不分 `REASONING` / `ACTING`，
对每个 active program 都乘一遍。`DECODE_BUFFER = 512` 虽然名字像 decode 预留，但从未被引用。

### 2.2 SimRL port：scheduler 看不到 next_gen_len

workload 的 `ToolTurn` 里有 `next_gen_len` 和 `tool_tokens`（`srl/workload/agentic.py`），
`Trajectory.pending_turns` 也保存着它们，但 `Simulator._session_snapshot()` 构造
`SessionInfo` 时只放 `total_tokens`。所以 scheduler 从接口上就不可能做 per-turn 预测。

`_remaining_capacity`（`thunder_agent.py:99-119`）是：

```python
generate_tokens_full = sum(s.total_tokens for s in running if s.status != ENV)
shared = max(0, generate_tokens_full - cap.used_tokens)
active_running = [s for s in running if s.session_id not in hung_now]
generate_tokens = sum(s.total_tokens for s in active_running if s.status != ENV)
env_tokens = sum(s.total_tokens for s in active_running if s.status == ENV)
active = generate_tokens + env_token_weight * env_tokens
buffer = buffer_per_session * len(active_running)
used = active - shared + buffer
return cap.total_kv_tokens - used
```

注意 `buffer` 乘的是 `len(active_running)`，也就是**所有没被 hang 的会话**（generating +
parked），不是“即将返回的会话数”。这带来两个后果：

- 对 generating 会话，100 token 是 5 s tick 内的 decode headroom（按 ~14 token/s/会话，
  5 s 约 70 token，100 勉强够）；
- 对 parked 会话，tool 返回时 `tool_tokens` 是一次性涌进来的；如果它发生在两个 tick 之间，
  100 token 连中位数附近的 tool 输出都盖不住（p50 130、p90 1,104），下一次 tick 之前就可能
  把 KV 顶到边缘。它不需要覆盖整轮 `next_gen_len`（因为 5 s 后会重新评估），但需要覆盖
  “tool 输出 + 一个 tick 的 decode”，这个量级是几百到一千，不是 100。

### 2.3 trace 给出的数量级

同一份 9B trace（`keepctx10_20261112_141654/agentic_trace/agentic.jsonl`，5,536 条
trajectory、111,594 个 turn）：

| 量 | p50 | p90 | p95 | p99 | mean |
|---|---:|---:|---:|---:|---:|
| `next_gen_len` | 171 | 2,155 | 3,612 | 6,967 | 716 |
| `tool_tokens` | 130 | 1,104 | 1,928 | 3,039 | 420 |
| `next_gen_len + tool_tokens` | **547** | **2,962** | **4,155** | **7,521** | **1,136** |
| 每条 trajectory 的 turn 均值 | 1,161 | 2,029 | 2,400 | 3,122 | 1,268 |
| `first_gen_len` | 183 | 261 | 297 | 717 | 218 |

固定 `B=100` 只覆盖 5.7% 的 turn；`B=1024` 覆盖 67.8%；`B=3072` 覆盖 90.7%；
`B=4096` 覆盖 94.9%。但这是“每条会话都留 B”的覆盖，实际聚合预留是
`B × 并发会话数`，所以不能直接拿覆盖率当最优值——这正是要扫描的原因。

还要注意一个容易说过头的点：scheduler 每 5 s 会重新评估，**不需要一次预留整轮**。
真正会在一个 tick 内突然涌进来的，是 tool 返回时的 `tool_tokens`（一次性的），以及这 5 s 内
的 decode 增长。按这个口径：

| B | 覆盖 `tool_tokens` | 覆盖整轮 `next_gen_len` |
|---:|---:|---:|
| 100 | 27.7% | 34.4% |
| 256 | 63.2% | 59.3% |
| 512 | 77.1% | 73.5% |
| 1024 | 88.5% | 83.1% |
| 2048 | 95.3% | 89.5% |
| 4096 | 99.9% | 96.0% |

所以默认 100 的合理批评不是“比 p90 小 30 倍”，而是：**它连中位数附近的 tool 输出都盖不住**
（tool 输出 p50 130、p90 1,104、p99 3,039），一次 tool 返回就能把预留吃穿；而留到
4,096 又会按所有 active session 乘一遍，代价太大。实测的最优区间是 **3k–12k**（见第 5 节），
正好对应 `next_gen_len + tool_tokens` 的 p90–p99（2,962–7,521）：**buffer 要按 tail 分位数定，
不是按中位数。**

---

## 3. 暂停/继续的具体机制

### 3.1 上游：HTTP 协程级暂停

- **PAUSE**（`router.py:631-658` 的 `_pause_program`）：
  - 只对 `ACTING` program 立即执行；
  - `backend.unregister_program(program_id)`，把它从 backend 的 token 统计里移除；
  - 放进全局 `global_waiting_queue`，记录 `total_tokens`、`paused_at`、`origin_backend`；
  - `state.backend_url = None`、`state.state = PAUSED`；
  - 创建/清除 `waiting_event`。该 program 的下一个 HTTP 请求在
    `update_program_before_request` 里 `await self._wait_for_resume(...)`，协程阻塞，**请求不会
    发到 vLLM**。
- **对 REASONING 的“延迟暂停”**（`router.py:660-690` 的 `_mark_program_for_pause`）：
  - 正在 GPU 上生成，不能立刻撤；只设 `marked_for_pause=True`，并把 token 加到
    `backend.future_paused_tokens`；
  - 等这次 response 结束、`update_program_after_request` 把它切成 `ACTING` 时，再调用
    `_clear_mark_and_pause` → `_pause_program`。这就是“turn 边界暂停”。
- **CONTINUE**（`router.py:692-730` 的 `_resume_program`）：
  - 从全局队列 claim 一条 program；
  - `backend.register_program(program_id, state)`，`state.backend_url = target`，
    `state.state = ACTIVE`；
  - `waiting_event.set()`，阻塞的 HTTP 协程醒来，把请求发到目标 backend。
- **超时**：`_wait_for_resume(timeout=1800)`，等 30 分钟还没被 resume 就强制恢复；
  新 program 强制分配到当前负载最小的 backend（`router.py:934-...`）。

### 3.2 SimRL port：AgentProxy 的 parked/hung 两容器

- 一个 turn 结束、要等 tool 时，`Simulator._park_for_tool_call` 调
  `agent_proxy.accept(traj)`：trajectory 进入 `pending`，`hang_state` 默认 `RUNNING`。
- **HANG**（`proxy.py:220-247`）：
  - 如果 session 在 `pending`（tool 还没返回）：立刻 `hang_state = HUNG`；tool 返回时
    `commit()` 看到 HUNG，就把它放进 `hung`，返回 `None`，不 enqueue。
  - 如果 session 正在生成（不在 `pending`/`hung`）：只设 `marked_for_hang=True`；
    turn 结束、`accept()` 时再转成 `HUNG`（`proxy.py:135-...`）。
  - 已经在 `hung` 或已经 HUNG 的：no-op/记为 hung。
- **CONTINUE**（`proxy.py:249-264`）：
  - 只从 `hung` 里 pop；`hung_state` 改回 `RUNNING`，`request.instance_id` 改成 scheduler
    选的目标实例；返回 request。
  - `Simulator._session_tick` 对返回的 request 调 `router.enqueue`，并给所有
    `to_continue` 的 pair 调 `strategy.set_pin`；`thunder_agent_original` 的 router 只放置
    被 pin 的请求。
- **没被 hang 的会话**：tool 返回时 `commit()` 直接返回 request，`_resume_from_tool_call`
  用 `set_pin` 把它钉回原实例并 enqueue——不经过 tick、不重新做容量检查。

### 3.3 优先级对照

| 维度 | 上游 `MultiBackendRouter` | SimRL `thunder_agent_original` |
|---|---|---|
| pause 先挂谁 | `ACTING` 优先，`total_tokens` 升序；不够再 `REASONING` 升序（只 mark） | `ENV` 优先（含 pending 和 hung），`total_tokens` 升序；再 `GENERATE` 升序。每挂一条重算 `remaining_capacity` |
| pause 是否立即释放 | `ACTING` 立即 unregister；`REASONING` 只 mark，turn 结束才 pause | `pending` 立即 `HUNG`；generating 只 mark，`accept` 时转 HUNG |
| continue 先恢复谁 | `REASONING(step>1)` > `NEW(step=1)` > `ACTING`；每组内 `total_tokens` 升序 | 现在是 `ready`（ready-hung 或 preempted unplaced）> `new`；pending-hung 被过滤。每组内 `total_tokens` 升序 |
| 候选放不下时 | 跳过它，继续看后面的小候选（`if fits: append`，不 `break`） | 已改成 `continue`，跳过放不下的大候选 |
| pending-hung 能否 continue | 不会出现这种状态；paused pool 里的 program 要么 ACTING、要么有 pending request 且是 REASONING | `SessionInfo.tool_returned` 区分 `pending`（False）和 `hung`（True）；`_continue_tier` 把 pending-hung 归 tier 2，`_resumable` 在进入 BFD 前过滤掉，**不再占预算** |
| 新 program 准入 | 全局 paused pool 非空时**不直接放置**，进队列等 resume | 没有这个 gate；`unplaced` 每个 tick 都作为最高优先级候选 |
| 30 分钟强制恢复 | 有 | 无 |
| acting token 衰减 | 可选 `remaining_capacity_with_decay()`（`2^-t`） | 无；`env_token_weight` 固定 1.0（可配，但没有衰减） |
| 容量估算 | `reasoning + w*acting - shared + n*100` | `generate + w*env - shared + n*B`（同构） |
| token 估算 | 字符/token ratio，EMA | simulator 直接给精确 `prompt_len + generated`，比真实系统更准 |

**结论**：port 在“挂谁”上与上游一致；在“恢复谁”上少了 `REASONING` 这一层，且把
pending-hung 混进了可恢复集合。上游的 `REASONING(step>1)` 正是“tool 已返回、下一个请求在等”
的会话——也就是 port 的 `hung`。port 却把它排在 `unplaced` 新会话之后。这在 KV 饱和、缓存
是稀缺资源时，等于让冷会话先占位，把热会话的 cache 挤掉。

---

## 4. 9B KV 打满的实验设置

- workload：`keepctx10_20261112_141654` 的 9B SWE-Gym agentic trace（5,536 条 trajectory，
  平均 21.2 turn）。
- 部署：4 个 vLLM replica，TP2，`max_model_len=262144`，KV pool
  `259,967 blocks × 16 = 4,159,472 tokens`（`outputs/probe/qwen35_9b/kv_capacity.json`）。
- 负载：`batch=64` groups × 16 = 1,024 responses/step，10 versions；**不设**
  `rollout.max_concurrency`（null）和 `max_active_trajectories`（0），让 KV 成为唯一限制。
- 调度：`session_scheduler=thunder_agent_original`、
  `router.strategy=thunder_agent_original`、`check_interval_in_ms=5000`，只变
  `buffer_per_session`。
- 对照组：`buffer=100`（上游默认）和 `buffer=0`（完全不预留）。

基线（`buffer=100` 这一臂，来自同一轮 sweep）的 KV 压力：

| 指标 | 值 |
|---|---:|
| time-mean KV | 91.7% |
| 时间占比 KV ≥ 95% | 81.1% |
| 时间占比 KV ≥ 99% | 60.6% |
| engine waiting 均值 / 峰值 | 22.4 / 768 |
| preemption 次数（manifest） | 2,429 |
| 被 preempt 的请求（request 行） | 2,184 / 11,224 |
| reprefill token 总量 | 106.1 M |
| held 会话均值 / 峰值 | 354.8 / 1,604 |

这组数字说明“KV 打满”不是一句形容词：60% 的时间池子在 99% 以上，preemption 和 reprefill
是常态。也说明默认 100 token 的预留相对 4.16 M 的池子只有 0.65%（按平均并发 ~270 算），
几乎可以忽略。

---

## 5. buffer 扫描结果

> 本节数字来自 `outputs/simulate/thunder_buffer_sweep/results.json` 和
> `analyze_thunder_buffer.py` 对每个 run 的 `logs/` 统计。扫描值：
> 0, 32, 64, 100, 128, 256, 512, 768, 1024, 1536, 2048, 3072, 4096, 6144,
> 8192, 12288, 16384。

主扫描（b64、10 versions、无 256 cap）已经跑完 0–12288；16384 和 4608–9216 的 peak 细扫也
跑完了，但它们落在另一个 commit（`2b25b96`）上，G5 不通过，已从表中剔除（见 5.2/9）。
先给同一 commit（`0874997`）的主扫描表。`span vs 100` 为负表示更快；`吞吐倍率` =
`span(100)/span(B)`。

关键行先放这里：

| 臂 | span (s) | vs B=100 | 命中率 | prefill (s) | KV≥99% 时间 |
|---|---:|---:|---:|---:|---:|
| passthrough (sticky) | 59,648 | 0.966×（慢 3.4%） | 61.1% | 26,580 | — |
| **B=100（默认）** | **57,607** | **1.000×** | **47.8%** | **33,082** | **60.6%** |
| **B=3072（gated 最优）** | **32,185** | **1.790×** | **92.0%** | **6,371** | **2.3%** |
| B=6144（方向性平台） | 29,779 | **1.934×** | 93.5% | 5,078 | 0.02% |
| B=12288（平台上沿） | 29,792 | **1.933×** | 94.4% | 4,480 | 0.00% |

| B | span (s) | span vs 100 | 吞吐倍率 | 命中率 | prefill (s) | decode (s) | hangs | continues | 平均并发 | preemptions | tokens/group 漂移 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 61,728 | +7.2% | 0.933× | 41.4% | 37,204 | 24,693 | 14,704 | 14,704 | 288.4 | 2,796 | +0.56% |
| 32 | 59,534 | +3.3% | 0.968× | 45.3% | 34,884 | 24,763 | 20,124 | 15,300 | 283.9 | 2,771 | +0.65% |
| 64 | 57,080 | -0.9% | 1.009× | 48.5% | 32,575 | 24,574 | 24,191 | 14,534 | 290.5 | 2,581 | **+1.32%（G3 失败）** |
| **100** | **57,607** | **0** | **1.000×** | **47.8%** | **33,082** | **24,610** | **25,551** | **14,965** | **274.2** | **2,429** | **0** |
| 128 | 62,752 | +8.9% | 0.918× | 43.6% | 37,213 | 25,614 | 28,390 | 16,293 | 253.3 | 2,526 | -0.27% |
| 256 | 54,069 | -6.1% | 1.065× | 52.5% | 29,820 | 24,330 | 29,130 | 14,263 | 285.2 | 2,274 | +0.95% |
| 512 | 54,115 | -6.1% | 1.064× | 53.5% | 29,558 | 24,556 | 37,649 | 15,686 | 275.1 | 2,210 | +0.54% |
| 768 | 50,974 | -11.5% | 1.130× | 59.3% | 26,318 | 24,794 | 35,699 | 15,603 | 271.1 | 2,030 | +0.78% |
| 1024 | 47,557 | -17.5% | 1.211× | 64.4% | 22,980 | 24,586 | 35,348 | 15,172 | 266.7 | 1,742 | +0.43% |
| 1536 | 40,411 | -29.9% | 1.426× | 76.4% | 15,695 | 24,690 | 30,008 | 14,762 | 262.6 | 1,084 | +0.00% |
| 2048 | 36,544 | -36.6% | 1.576× | 85.0% | 10,877 | 25,665 | 25,630 | 15,586 | 240.2 | 454 | -0.32% |
| **3072** | **32,185** | **-44.1%** | **1.790×** | **92.0%** | **6,371** | **25,638** | **32,037** | **15,153** | **240.3** | **50** | **+0.27%** |
| 4096 | 30,849 | -46.5% | 1.868× | 93.1% | 5,518 | 25,097 | 42,893 | 15,440 | 246.7 | 5 | **+1.09%（G3 失败）** |
| 6144 | 29,779 | -48.3% | 1.934× | 93.5% | 5,078 | 24,535 | 74,505 | 14,472 | 257.4 | 0 | **+1.62%（G3 失败）** |
| 8192 | 29,797 | -48.3% | 1.933× | 93.8% | 4,900 | 24,715 | 70,381 | 13,693 | 246.9 | 0 | **+2.05%（G3 失败）** |
| 12288 | 29,792 | -48.3% | 1.933× | 94.4% | 4,480 | 24,882 | 12,100 | 8,785 | 231.7 | 0 | **+2.07%（G3 失败）** |

细扫（shoulder，`outputs/simulate/thunder_buffer_sweep_fine/`）把 512–1536 之间补密：

| B | span (s) | 吞吐倍率 | 命中率 | tokens/group 漂移 |
|---:|---:|---:|---:|---:|
| 640 | 53,121 | 1.084× | 55.2% | +0.52% |
| 704 | 50,455 | 1.142× | 58.7% | +0.89% |
| 832 | 49,364 | 1.167× | 61.1% | **+1.10%（G3 失败）** |
| 896 | 48,699 | 1.183× | 62.1% | +0.64% |
| 960 | 48,028 | 1.199× | 64.1% | +0.36% |
| 1152 | 44,430 | 1.297× | 69.5% | +0.95% |

这一段整体是下降的，但 704 比 768（50,974）略快、832 又比 768/896 的组合更差，说明
1k 以下的相位噪声仍然存在；1152 是这一段最好的 gated 点，但仍明显不如 1536（40,411）
和 3072。`1280/1408` 也跑过（44,087/44,333），但它们和 16384 一样落在 `2b25b96` 上，
G5 不通过，已剔除。

peak 细扫（`outputs/simulate/thunder_buffer_sweep_peak/`）里只有 `B=5120` 和主表在同一个
commit（`0874997`）上：

| B | span (s) | 命中率 | tokens/group 漂移 |
|---:|---:|---:|---:|
| 5120 | 29,877 | 93.2% | +1.45% |

其余 peak 点（4608/5632/7168/7680/9216）和 16384 落在另一个 commit（`2b25b96`），G5 不通过，
已从比较中剔除；它们的方向一致（~30k、93%+），但不能和主表混在一起。仅凭主表的
4096/6144/8192/12288 和这个 5120，已经足以说明 4k–12k 是一个宽平台；5120 的 G3 漂移
+1.45%，仍然不能算 speedup。

**和 passthrough 的对照（同轮跑，`b64_passthrough/`）**：不开 session scheduler、只保留
trajectory sticky 的 span 是 **59,648 s**，命中率 61.1%，prefill 26,580 s，decode 28,534 s，
`tokens_per_group=337,735`（比 B=100 短 **2.85%**，所以不是严格同 mix）。在这个前提下：

| 臂 | span (s) | vs passthrough | 命中率 |
|---|---:|---:|---:|
| passthrough (sticky) | 59,648 | 1.000× | 61.1% |
| thunder B=100（默认） | 57,607 | 1.035× | 47.8% |
| thunder B=3072（gated 最优） | 32,185 | **1.853×** | 92.0% |
| thunder B=6144（方向性平台） | 29,779 | **2.003×** | 93.5% |

也就是说，**默认 buffer 只让 ThunderAgent 比“不调度”快 3.4%**；把 buffer 调到 3k–6k，
同一套 scheduler 才真正跑出 1.85–2.0×。这比“ThunderAgent 本身比 sticky 快多少”更能说明
buffer 是这套机制的关键参数。passthrough 的 mix 短 2.85%，所以这两行不能当成严格 speedup；
但 B=100 vs B=3072 是同一 policy、G3 通过的 1.79×，这个结论是干净的。

机制表（同一轮，来自 `analyze_thunder_buffer.py`）：

| B | held 均值 | held 峰值 | KV 均值 | KV≥95% 时间 | KV≥99% 时间 | engine wait 均值 | reprefill (M tok) | 有 reprefill 的请求 | 被 preempt 的请求 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 266 | 1,355 | 0.927 | 0.83 | 0.64 | 49.2 | 120.2 | 4,747 | 2,490 |
| 32 | 358 | 1,559 | 0.921 | 0.82 | 0.63 | 27.1 | 115.6 | 4,793 | 2,429 |
| 64 | 390 | 1,603 | 0.912 | 0.80 | 0.61 | 22.8 | 110.2 | 4,775 | 2,294 |
| 100 | 355 | 1,604 | 0.917 | 0.81 | 0.61 | 22.4 | 106.1 | 4,436 | 2,184 |
| 128 | 324 | 1,596 | 0.934 | 0.85 | 0.63 | 22.3 | 121.1 | 4,650 | 2,427 |
| 256 | 382 | 1,585 | 0.904 | 0.78 | 0.57 | 19.8 | 103.0 | 4,496 | 2,054 |
| 512 | 379 | 1,643 | 0.911 | 0.79 | 0.56 | 18.5 | 108.3 | 4,565 | 2,038 |
| 768 | 345 | 1,654 | 0.906 | 0.75 | 0.52 | 17.5 | 98.0 | 3,977 | 1,836 |
| 1024 | 340 | 1,698 | 0.897 | 0.72 | 0.46 | 15.9 | 98.4 | 3,825 | 1,614 |
| 1536 | 334 | 1,735 | 0.878 | 0.61 | 0.31 | 14.7 | 87.7 | 3,262 | 993 |
| 2048 | 311 | 1,790 | 0.876 | 0.42 | 0.16 | 15.7 | 80.9 | 2,850 | 418 |
| 3072 | 343 | 1,839 | 0.808 | 0.11 | 0.023 | 13.4 | 68.7 | 2,571 | 52 |
| 4096 | 384 | 1,923 | 0.766 | 0.018 | 0.001 | 12.2 | 68.6 | 2,544 | 5 |
| 6144 | 452 | 1,984 | 0.696 | 0.001 | 0.000 | 9.2 | 54.5 | 2,377 | 0 |
| 8192 | 473 | 1,787 | 0.651 | 0.000 | 0.000 | 6.5 | 54.8 | 2,379 | 0 |
| 12288 | 475 | 1,529 | 0.570 | 0.000 | 0.000 | 1.4 | 41.5 | 1,921 | 0 |

机制一句话：**大 buffer 不是在加速 decode，而是在消灭 prefill 重算。** 从 B=100 到 B=3072
再到 B=8192，prefill 引擎时间 33,082 → 6,371 → 4,900 s，计算出的 prefill token
2.10B → 331M → 242M，命中率 47.8% → 92.0% → 93.8%；decode 几乎不动（24,610 → 25,638 →
24,715 s）。span 的下降基本就是 prefill 的下降，decode 的波动在 ±4% 以内。代价是平均
running 并发从 274 降到 240–247（B=3072–8192），但换来的 prefill 节省远大于并发损失。

全表的直接结论：

1. **对照组是干净的。** `B=100` 这一臂的 span 是 57,607.05 s，和 2026-11-16 那次
   `sky_sweep_nocap/b64_thunder` 的 57,607.048 s 几乎逐位相同；同一份 trace、同一套
   cost model、同一个 commit 的 scheduler，确定性成立。
2. **默认 100 远不是最优；通过 G3 的最优点是 `B=3072`。** span 从 57,607 降到 32,185
   （**-44.1%，1.790×**），命中率 47.8% → **92.0%**，prefill 33,082 s → **6,371 s
   （-80.7%）**，计算出的 prefill token 2.10B → **331M（-84.3%）**，decode 基本不变
   （24,610 → 25,638，+4.2%）。preemption 2,429 → **50**，有 reprefill 的请求 4,436 →
   **2,571**，KV≥99% 的时间占比 61% → **2.3%**。收益几乎全部来自“少做 prefill”。
3. **更大的 4096–12288 方向更好，但没过 G3。** `B=4096` span 30,849（1.868×，tokens/group
   +1.09%）；`B=6144` 29,779（1.934×，+1.62%）；`B=8192` 29,797（1.933×，+2.05%）；
   `B=12288` 29,792（1.933×，+2.07%）。命中率 93.1%–94.4%，prefill 只剩 4.5–5.5k s，
   preemption 降到 0–5 次；如果只看 span/吞吐，最优点在 6k–12k 的宽平台。但消费的 group
   组合漂移超过 1%，按 validate 的 G3 不能算 speedup；需要一次“固定 consumed set”的复跑
   来确认。**保守的可部署结论是 3k；方向性结论是 4k–12k 的平台。** 注意：peak 细扫里的
   4608/5632/7168/7680/9216 和 16384 是在另一个 commit（`2b25b96`）上跑的，G5 不通过，
   已从比较中剔除；只有 5120（`0874997`）可以放进同一张表，它 G3 漂移 +1.45%。`B=12288`
   已经出现另一个瓶颈：KV 只剩 0.57、running 135/inst、router queue 均值 132——scheduler
   自己变成了队列；16384 在另一个 commit 上测得 31,248 s，方向上也支持“再大开始变慢”，
   但 G5 不允许把它和主表混在一起。
4. **完全不预留（B=0）和太小的 buffer 都更差。** `B=0` span 61,728（+7.2%），命中率 41.4%，
   KV 均值 0.927，engine wait 49.2 s，reprefill 120.2 M；`B=128` 更是 62,752（+8.9%），
   KV 均值 0.934。没有余量时，scheduler 把会话放回来时池子已经在边缘，preemption/reprefill
   把收益吃掉了。**“并发越高越好”在这里不成立。**
5. **knee 由 tail 决定。** `B=1024` 47,557（1.211×）、`B=1536` 40,411（1.426×）、
   `B=2048` 36,544（1.576×）、`B=3072` 32,185（1.790×）。trace 的 next-turn 需要
   p90 = 2,962、p99 = 7,521；B=2048 只覆盖 83%，剩下的 17% tail 仍然会造成一次大的
   prefill 风暴；B=3072 覆盖 90.7%，刚好跨过 knee；B=4096–12288 覆盖 94.9%–99.9%，进入平台。
   **buffer 的大小应该按 tail 分位数定，不是按中位数。**
6. **小 B 区间是非单调的。** `100 → 128` 会慢 8.9%，`128 → 256` 又快 13.8%；`512` 和
   `256` 几乎一样，`768 → 1024 → 1536` 才稳定下降。小 B 时 scheduler 在“hang 了又很快
   continue”的抖动相里，参数微调会改变相位；大 B 的 4k–12k 是一个宽平台，反而更稳。
7. **held 数量本身不是指标。** `B=128` 的 held 均值 324，比 `B=100` 的 355 还低，但更慢；
   `B=8192` 的 held 473，比 `B=100` 更高，但快 1.93×。真正和 span 同向的是
   **KV≥99% 的时间占比、prefill 计算量和 reprefill**：B=3072 的 0.023 / 331M / 68.7M
   对 B=100 的 0.606 / 2.10B / 106.1M。buffer 的作用不是“按住更多人”，而是“把 KV 从
   悬崖边拉下来”；按住了多少只是副产物。
8. **gate 失败要点名。** G3：`B=64`（+1.32%）、`B=4096`（+1.09%）、`B=5120`（+1.45%）、
   `B=6144`（+1.62%）、`B=8192`（+2.05%）、`B=12288`（+2.07%）的 `tokens_per_group` 漂移
   超过 1%，不能进 gated 表。方向都一致（更大的 B 消费了略长的 group，span 仍更低，所以真实
   收益只会更大，不会更小），但按 validate 的规则，它们只能作为“待复跑”的方向性证据。
   G5：`B=1280/1408/4608/5632/7168/7680/9216/16384` 是在另一个 commit（`2b25b96`）上跑的，
   即使 G3 通过（例如 5632 的 +0.38%）也不能和主表混在一起；这些点全部剔除。

这也解释了为什么“把 100 调大”不是线性收益：小 B 是相位跳变，大 B 是 tail 覆盖；3k–12k 是
平台。**一个固定常数在平台内是可部署的（例如 4096），但最佳值取决于 workload 的 tail
分位数；更稳的方案是 per-session 预测或水位控制器**，这也是第 6 节的动机。

按 version 看，`B=4096` 相对 `B=100` 的领先也不是一次性的：第 1 版领先 7,963 s，第 4 版
14,420 s，第 6 版 19,253 s，第 9 版 27,518 s。缓存收益会随 run 推进累积，**短跑（1–2 版）会
系统性低估 buffer 的价值**；7B 那个 2 版的 factorial 如果重跑，应该用更长的 run 再确认。

### 5.4 buffer 和 tick 的关系（一页看懂）

**每个 tick 到底算什么？** `_session_tick` 每 `check_interval_in_ms` 跑一次
`_remaining_capacity`：

```python
current   = Σ session.total_tokens          # 当前 prompt+generated 的高水位
shared    = prefix-cache 抵扣
reserve   = B * len(active_running)         # 或 B_gen*n_gen + B_env*n_env
remaining = kv_capacity - (current - shared + reserve)
```

所以 **不是**“物理上给每条会话留 B 个 token”，而是 scheduler 在算账时把
`current + B` 当作这条会话的占用估计。`B` 乘的是**当前没有被 hang 的会话数**，不是请求数，
也不是“下一个 tick 的预测长度”。

- `remaining < 0` → hang 会话（ENV 先、GENERATE 后，token 小的先），直到 `remaining >= 0`；
- continue 一个候选需要 `total_tokens + B <= remaining`；
- 两个 tick 之间 scheduler 不再看；如果这期间 tool 输出涌进来，`B` 是唯一的余量。

因此 **tick 决定“多久看一次”，buffer 决定“看的时候留多少余量”**。tick 越长，两次检查之间
可能增长越多；但 tick 越长也减少 fleet alignment 的开销。两者必须联合看。

**w=1.0 的 9×4 矩阵**（cell = span / 相对旧默认 100/5 s 的吞吐倍率 / G3 是否通过；
✅/❌ 是相对**同 tick、同 w 的 B=100 对照**）：

| B \ tick | 1000 ms | 2000 ms | 5000 ms | 10000 ms |
|---:|---|---|---|---|
| 100 | 57.4k / 1.00× ✅ | 58.5k / 0.99× ✅ | 57.6k / 1.00× ✅ | 57.9k / 0.99× ✅ |
| 512 | 53.5k / 1.08× ✅ | 53.4k / 1.08× ✅ | 54.1k / 1.06× ✅ | 53.2k / 1.08× ✅ |
| 1024 | 47.5k / 1.21× ✅ | 47.8k / 1.21× ✅ | 47.6k / 1.21× ✅ | 49.4k / 1.17× ❌ |
| 2048 | 36.8k / 1.57× ✅ | 39.2k / 1.47× ✅ | 36.5k / 1.58× ✅ | 35.3k / 1.63× ❌ |
| 3072 | 32.4k / 1.78× ✅ | 32.3k / 1.78× ✅ | 32.2k / 1.79× ✅ | 31.8k / 1.81× ✅ |
| 4096 | 30.7k / 1.88× ✅ | 32.7k / 1.76× ✅ | 30.8k / 1.87× ❌ | 32.3k / 1.79× ✅ |
| 6144 | 30.4k / 1.90× ✅ | 30.3k / 1.90× ❌ | 29.8k / 1.93× ❌ | 32.1k / 1.80× ✅ |
| 8192 | 30.9k / 1.87× ✅ | 30.5k / 1.89× ❌ | 29.8k / 1.93× ❌ | **29.8k / 1.93× ✅** |
| 12288 | 30.8k / 1.87× ✅ | 30.7k / 1.88× ❌ | 29.8k / 1.93× ❌ | 29.8k / 1.93× ✅ |

三句话：

1. **B 是一阶因素**：从 100 到 3072，span 从 57.6k 掉到 32.2k；到 8192/12288 进入 29.8k
   平台。tick 只是在同一行里移动 1–4%。
2. **tick 是二阶、非单调、和 B 有交互**：B=100 时 1 s/5 s 最好；B=3072 时 10 s 好 1.2%；
   B=4096 时 1 s/5 s 明显好于 10 s；B=8192/12288 时 5 s 和 10 s 的绝对 span 几乎一样
   （29.8k）。
3. **✅/❌ 会随 tick 翻转**：B=8192 在 5 s 是 ❌（+2.05%），10 s 是 ✅（+0.60%），但两列
   的 span 都是 29.8k。原因是 10 s 的 B=100 对照本身消费了不同的 group mix。**所以
   “1.945×”是相对同时刻对照的比值；“1.934×”才是相对旧默认 100/5 s 的绝对收益。**

---

## 6. 可以继续优化的点

### 6.1 用 per-session 预测替代全局常数（最直接）

当前 `buffer_per_session` 对所有会话一视同仁。trace 显示下一轮需要的分布很宽
（p50 547、p90 2,962、p99 7,521），而每条 trajectory 自己的 turn 均值分布相对窄
（p50 1,161、p90 2,029）。这说明“按会话历史估一个自己的 buffer”比“全局一个数”更合适。

可落地的做法（上游 router 已有 `completion_tokens` 和 `cached_tokens` 回调）：

```python
# Program 上新增
avg_turn_tokens: float = 0.0   # EWMA of (completion_tokens + tool_tokens)
# response 结束时
sample = completion_tokens + observed_tool_tokens
avg_turn_tokens = 0.7 * avg_turn_tokens + 0.3 * sample
# 容量检查时
reserve_i = clamp(avg_turn_tokens * 1.2, B_MIN, B_MAX)
```

SimRL port 里 workload 其实有 `next_gen_len`，可以做 **oracle** 实验：给 scheduler 一个
`predicted_next_need` 字段，比较 oracle / EWMA / 常数三者的上界。这能回答“预测本身值多少”。

### 6.2 把“generating 的 decode headroom”和“parked 的 next-turn reserve”分开

一个 `B` 同时承担两件事：

- generating 会话：在实例上逐 token decode，只需要覆盖一个 tick 内的增长（~70 token / 5 s）；
- parked 会话：tool 返回时 `tool_tokens` 是一次性涌进来的，需要覆盖 `tool_tokens` + 一个 tick
  的 decode（中位数 130 + ~70；p90 1,104 + ~70）。如果保守地按整轮上界，则是
  `tool_tokens + next_gen_len`（中位数 547，p90 2,962）。

**这两个量级差一个数量级，用一个 `B` 必然有一边过小、一边过大。** 现在已经把
`buffer_per_generate` / `buffer_per_env` 加进了 scheduler，默认都回退到
`buffer_per_session`，所以旧 arm 完全不变。

**改之前**（`_remaining_capacity`）：

```python
buffer = self.buffer_per_session * len(active_running)
```

**改之后**：

```python
n_generate = sum(1 for s in active_running if s.status != STATUS_ENV)
n_env = len(active_running) - n_generate
buffer = self.buffer_per_generate * n_generate + self.buffer_per_env * n_env
```

举个具体例子：一个实例上 10 条 generating + 20 条 parked。

- 旧的 `B=100`：`100 * 30 = 3,000` token 预留；
- 新的 `B_gen=128, B_env=1024`：`128*10 + 1024*20 = 21,760` token 预留。

generating 的 10 条只多留了 `28*10=280` token，decode 并发几乎不受影响；parked 的 20 条
多留了 `924*20=18,480` token，正好覆盖 tool 输出 tail。**这就是“把空位留给真正需要的人”。**

这两个变量在三个地方参与判断：

1. `_remaining_capacity`（`thunder_agent.py`）：按 status 计数，算实例的总预留，决定
   `remaining` 是否为负、要不要 hang。
2. `_continue_bucketed`：候选都是 parked（ENV），所以
   `need = s.total_tokens + self.buffer_per_env`，实例门槛也是 `remaining > buffer_per_env`。
3. `_continue_global`：每个候选按自己的 status 取 reserve：
   ```python
   def _reserve_for(self, session):
       return (self.buffer_per_env
               if session.status == STATUS_ENV
               else self.buffer_per_generate)
   ```
   - ready-hung / pending-hung（ENV）→ `B_env`；
   - unplaced 的新会话 / 被 preempt 的会话（GENERATE）→ `B_gen`；
   - backend 的候选门槛用 `min(B_gen, B_env)`，因为一个 backend 可能只放得下 generating；
     具体某个候选放不放得下，再用 `need = total_tokens + _reserve_for(s)` 判断。

配置方式（Hydra）：

```yaml
+rollout.session_scheduler_args.buffer_per_generate=128
+rollout.session_scheduler_args.buffer_per_env=1024
```

如果只写 `buffer_per_session`，两者都等于它；如果只写其中一个，另一个回退到
`buffer_per_session`。

**重要修正（来自 6.14 的 A/B）**：`B_gen=128, B_env=3072` 实测几乎等于 `B=100`，不是
`B=3072`。原因是 `active_running` 里绝大多数是 `STATUS_GENERATE`（running + waiting），
parked 且没被 hang 的 ENV 只有很少几条；B_gen 才是全局 headroom 的主要来源，B_env 只作用在
少数会话上。所以：

- 不要把 `B_gen=128` 当起点；
- 如果保留这个 split，B_gen 必须接近单 B 的量级（例如 `B_gen=3072, B_env=3072` 才等价于
  单 B=3072；`B_gen=2048, B_env=4096` 是一个可试的组合）；
- 更正确的抽象是“全局 headroom 目标”（`target_free = α × total_kv`）而不是 per-status 常数。这个 split 目前更适合作为**诊断工具**：它告诉我们大 B 的收益是全局节流，不是 parked 预留。

实测（6.16）：`B_gen=3072/B_env=6144` 是 31,792（+0.63%，1.812×），比单 B=3072 的
32,185 好 1.2%；`B_gen=3072/B_env=4096` 是 30,570（1.884×），但 +1.36% G3 失败。
`B_gen=2048/*` 都在 34–35k，因为 B_gen 本身不够。**split 的最好 gated 点仍不如
`B=8192/tick=10000/w=1.0` 的 29,787**，所以它是 1% 级别的微调，不是最大的收益。

### 6.3 只给“即将返回”的 parked 会话预留

`_remaining_capacity` 给所有 parked 会话乘 B，但真正需要空间的是“tool 快返回”的那部分。
真实系统知道 tool 已经跑了多久（`acting_since`），可以用历史 tool latency 的 hazard rate
估“未来一个 tick 内返回的概率”，只对高概率会话预留。SimRL 里 tool latency 在 workload
里已知（scheduler 看不到），可以做 oracle 对照。

### 6.4 修正 continue 的三层优先级（已实现）

`_continue_global` 的候选顺序现在是：

1. **ready tier**（tier 0）：`tool_returned=True` 的 hung 会话，或 `has_run=True` 的
   unplaced 会话（被引擎 preempt 回 router 的，有 cache）；
2. **new tier**（tier 1）：`has_run=False` 的 unplaced 会话（从未跑过）；
3. **pending-hung**（tier 2）：tool 还没返回，继续它是 no-op，所以**直接从候选里过滤掉**，
   不占 BFD 预算。

实现是 `_continue_tier(session, unplaced=...)` + `_resumable(...)`，同一 tier 内仍按
`total_tokens` 升序。`Simulator._unplaced_session_infos` 用 `req.instance_id is not None`
判断 `has_run`；`AgentProxy.held_session_infos` 用 `pending`/`hung` 容器判断
`tool_returned`。

### 6.5 把 `break` 改成“跳过放不下的大候选”（已实现）

`_continue_global` 的选择循环现在用 `continue` 而不是 `break`：第一个放不下的候选只跳过
自己，后面的小候选仍然有机会。

一个最小例子：`total_capacity=8k`，ready-hung 里有一个 9k 的大会话，new 里有一个 1k 的小会话。
旧代码在 9k 上 `break`，`selected` 为空；新代码跳过 9k，把 1k 的 new 会话放进来。这个场景
由 `test_global_continue_skips_a_large_ready_candidate` 覆盖。

### 6.6 不要对 pending-hung 发 continue（已实现）

`held_session_infos` 把 `pending` 里 `hang_state=HUNG` 的会话也报成 hung；
旧代码会把它选进 BFD 预算，但 `apply_continue` 只 pop `hung`，于是：

- 这条 continue 不会真的恢复；
- 它占用的 `need = total_tokens + B` 却从 `total_capacity` 里扣掉了；
- 同一轮里本来能恢复的 ready-hung 会话因此被挤掉。

现在的实现：`SessionInfo` 新增 `tool_returned` 字段，`AgentProxy.held_session_infos`
对 `pending` 设 False、对 `hung` 设 True；`_continue_tier` 把 `tool_returned=False` 归到
tier 2，`_resumable` 在进入候选列表前就把它过滤掉。pending-hung 仍然参与 `_hang_order`
（它是 parked，挂它是对的），只是不能 continue。

### 6.7 新会话准入 gate

上游在 paused pool 非空时不直接放置新 program；port 没有这个 gate，且把 `unplaced` 放在
最高优先级。KV 饱和时这会让新会话不断插队，挤掉热会话的 cache。可以：

- 当 `hung` 非空时，新会话只允许在“全局剩余容量 > 某个 watermark”时准入；
- 或者给 new / ready-hung 一个加权公平队列，而不是硬优先级。

注意 7B factorial 的结论：v1 的 admission gate 和 thunder 的 hang 是**替代品**，叠加不一定
更好。所以这个 gate 应该和 buffer 一起扫，而不是默认打开。

### 6.8 缓存感知的 BFD / 迁移惩罚

`_continue_global` 是全局 BFD，选“剩余容量最大的实例”，不看会话原来的实例。
这次 9B 运行里真正发生实例迁移的 trajectory 只有 284 / 12,306，但一旦迁移，reprefill
很贵（有 reprefill 的请求 p50 18.9k token）。可以：

- 原实例 `remaining` 足够时优先原实例；
- 或者给跨实例放置加一个 `migration_penalty ≈ predicted_reprefill_cost`；
- 或者只在原实例剩余容量低于 `B` 时才允许迁移。

### 6.9 用 KV 水位控制器替代固定 buffer

与其给每条会话留常数，不如把“目标 KV 水位”作为控制量：

```
if kv_usage > high_watermark: hang more (or lower admission)
if kv_usage < low_watermark: continue more
```

这样 buffer 自动跟随负载和模型/池子大小，不需要为每个部署重调 100/1024/4096。
代价是需要防抖（hang/continue 震荡），可以用最小 dwell time 或滞回区间。

### 6.10 其他小问题

- **`DECODE_BUFFER=512` 是死代码**：要么删掉，要么把它变成真正的 decode 预留。
- **`future_paused_tokens` 在上游没有被 `remaining_capacity()` 扣掉**：`_pause_until_safe`
  对 REASONING 是“标记”，但循环仍然用不含 `future_paused_tokens` 的 `remaining_capacity`，
  理论上会把所有 REASONING 都标一遍。port 的 `_hang` 用 `local_hung` 重算，反而修掉了这个
  问题；上游本身值得修。
- **`shared` 是全局 prefix-cache 抵扣，不是 per-session cache residency**：一个 parked
  会话的 cache 可能已经被逐出，但 `env_token_weight=1.0` 仍按全量算。可以引入 per-session
  的“最后已知 cache 命中/存活”估计，或把 `env_token_weight` 也纳入扫描。
- **token 估算精度**：port 用精确 `prompt_len + generated`，真实系统用字符/token EMA。
  真实系统的 buffer 结论会比仿真更噪声，仿真给出的是上界。
- **block 对齐**：KV 按 16-token block 分配，100 token 的 buffer 只有 6.25 个 block；
  跨 block 边界时实际占用会被向上取整。按 block 设 buffer 更自然。
- **B 不是独立的**：它和 `check_interval_in_ms`、`env_token_weight` 是一组。大 B + 5 s tick
  可能等价于小 B + 1 s tick；7B 的 tick 扫描是在 `B=100` 下做的，结论不能直接搬。下一步应该
  扫 `(B, tick)` 和 `(B, env_token_weight)` 的二维网格，而不是继续单独调 B。

### 6.11 优先级建议

如果只能做一件，先做 **6.4 + 6.5**（continue 优先级和 `break`），因为它们决定“缓存热的
会话能不能先回来”，而且是低风险的局部改动。第二件做 **6.2**（B_gen / B_env 分离），第三件
做 **6.1**（per-session EWMA）。**6.9** 的水位控制器是更长期、更稳的方案，但它需要防抖，
不适合在死线前临时上。

| 优化 | 预期收益 | 改动量 | 风险 |
|---|---|---|---|
| 6.4 continue 三层优先级 | 高（直接影响 cache 复用） | 小 | 中（改变调度顺序） |
| 6.5 `break` → `continue` | 中（减少容量碎片） | 很小 | 低 |
| 6.2 B_gen / B_env 分离 | 高（同时保 decode 和 cache） | 中 | 中（两个 knob 要调） |
| 6.1 per-session EWMA | 高（替代全局常数） | 中 | 中（预测误差） |
| 6.3 只给即将返回的会话预留 | 中 | 中 | 高（hazard 估计） |
| 6.6 pending-hung 不占预算 | 小到中（本 workload 的 pending 很少） | 很小 | 低 |
| 6.7 新会话准入 gate | 中（防插队） | 小 | 中（可能与 hang 重复） |
| 6.8 迁移惩罚 | 小（本次只有 284/12,306 次迁移） | 小 | 低 |
| 6.9 KV 水位控制器 | 高（长期、可移植） | 大 | 高（震荡） |

### 6.12 本次代码改动（已实现）

- `srl/component/agent/session/base.py`：`SessionInfo` 新增 `tool_returned` / `has_run`，
  默认 True，旧调用方不受影响。
- `srl/component/agent/proxy.py`：`held_session_infos` 分开遍历 `pending`（tool_returned=False）
  和 `hung`（True）。
- `srl/simulator/simulator.py`：`_generate_status_session_infos` 设 `tool_returned=True`；
  `_unplaced_session_infos` 用 `req.instance_id is not None` 设 `has_run`。
- `srl/component/agent/session/thunder_agent.py`：
  - 新增 `buffer_per_generate` / `buffer_per_env`（默认回退到 `buffer_per_session`）；
  - `_remaining_capacity` 按 status 分别乘 reserve；
  - 新增 `_reserve_for` / `_min_reserve`；
  - 新增 `_continue_tier` / `_resumable`，candidate 先按 tier 再按 token 排序；
  - `_continue_bucketed` / `_continue_global` 过滤 pending-hung，`break` → `continue`。
- `srl/component/agent/session/thunder_agent_original.py`：透传两个新 knob。
- 测试：`tests/test_session_schedulers.py` 33 passed；`test_agentic_session_scheduler.py`
  + `test_router_strategies.py` + `test_simulator_breakpoint_equivalence.py` 102 passed。
- 冒烟：b8 1 version 的 `thunder_agent_original`、`thunder_agent`、以及
  `B_gen=10/B_env=200` 都正常完成，无 livelock。

**注意**：主表第 5 节的 sweep 数据是在这次 priority fix **之前**跑的；修复后的 b64 A/B 见
6.14——新代码更忠实上游，但 B=100 慢 0.64%、B=3072 慢 3.65%，`B_gen=128/B_env=3072` 也
没有复现单 B=3072。代码目前保留在工作树里；ablation 已决定性能路径用
`legacy + filter_pending_hung=False`，upstream 留作 fidelity flag。

### 6.13 一个容易误解的点：KV 打满是负载条件，不是目标状态

这次实验的 workload 在默认 `B=100` 下确实是 KV 打满的（均值 91.7%、61% 时间 ≥99%），
但**最优 buffer 反而把实际 KV 降到 57%–81%**。这不是“浪费显存”，而是把 headroom 留给
tail 的 tool 输出：只要实际 KV 贴着 99%，一次长 tool 返回就会触发 preemption/reprefill，
把收益吃回去。调 buffer 的目标不是“让 KV 更满”，而是“让 KV 在 tail 到来时还有地方放”。

因此，评估 buffer 时不要只看 mean concurrency 或 mean KV；要看 **KV≥99% 的时间占比、
preemption/reprefill、以及 rollout 在训练前的等待时间**。这三者才和 span 同向。

### 6.14 修复后的 A/B：优先级 fix 没有变快，split 也没有

同一 workload（b64、10 versions、无 cap），旧代码（pre-fix）vs 新代码（post-fix）：

| 臂 | span (s) | vs 旧代码 | 命中率 | prefill (s) | hangs | continues |
|---|---:|---:|---:|---:|---:|---:|
| 旧 B=100 | 57,607 | 1.000× | 47.8% | 33,082 | 25,551 | 14,965 |
| 新 B=100 | 57,977 | **+0.64%** | 47.7% | 33,342 | 29,172 | 16,139 |
| 旧 B=3072 | 32,185 | 1.000× | 92.0% | 6,371 | 32,037 | 15,153 |
| 新 B=3072 | 33,360 | **+3.65%** | 91.0% | 7,074 | 38,886 | 16,990 |
| split `B_gen=128, B_env=3072` | 57,555 | **+78.8% vs 旧 B=3072** | 48.0% | 33,052 | 27,001 | 14,663 |

`tokens_per_group` 漂移：新 B=100 对旧 B=100 +0.10%，新 B=3072 对旧 B=3072 +0.02%，split 对
旧 B=100 +0.68%——三组都在 1% 以内，所以对比不是 mix 差异。

三个结论，都是反直觉的：

1. **优先级 fix 更“忠实上游”，但没有变快。** 新 B=3072 比旧 B=3072 慢 3.65%；新 B=100
   慢 0.64%。旧代码的 `NEW > HUNG` 对这个 workload 反而是更好的：先把新 group 放进来，
   训练 batch 能更快凑齐；ready-hung 的会话 `total_tokens` 大（20k–50k），先放它们会占掉
   容量，导致更多 hang/continue（38,886 / 16,990 vs 32,037 / 15,153），也就是更多抖动。
   **上游的 `REASONING > NEW` 是它自己的目标（公平/缓存），不一定是 batch span 的最优。**
2. **不是 `break → continue` 的锅。** `legacy_f_f`（break）32,184.8 vs `legacy_t_f`
   （continue）32,184.6，完全一样；在 legacy order 下 `continue_on_miss` 没有影响。
   真正的回退来自 **pending-hung filter** 和 **upstream tier order**，见 6.15 的 8 臂 ablation。
3. **B_gen/B_env 分离按 `B_gen=128, B_env=3072` 跑，结果几乎等于 B=100，不是 B=3072。**
   原因是 `active_running` 里绝大多数是 `STATUS_GENERATE`（running + waiting 的请求），
   parked 且没被 hang 的 ENV 只有很少几条。用 b3072 的 telemetry 估：
   - 每实例 `num_running_reqs` 均值 191.8、`num_waiting_reqs` 均值 17.1，合计 ~209 条
     GENERATE 状态；
   - `n_in_tool` 全 fleet 均值 12.5（每实例 ~3），所以 ENV 最多 ~3 条/实例。
   单 B=3072 的每实例 headroom ≈ `3072 × 212 ≈ 651k` token；split 的 headroom ≈
   `128 × 209 + 3072 × 3 ≈ 36k` token——**split 把 95% 的 headroom 拿掉了**，所以它表现得像
   B=100。单 B=3072 的收益主要是一个“全局准入节流”，不是“给 parked 会话留 tool 输出空位”。

这直接修正了 6.2 的建议：**不要用 `B_gen=128` 作为起点**。如果要做分离，B_gen 必须承担
主要 headroom（比如 B_gen 也接近 3k），B_env 只是额外的小项；更合理的抽象是
`target_free = α × total_kv` 的水位控制器，而不是 per-status 常数。

### 6.15 8 臂 ablation：pending-hung filter 和 upstream tier order 是回退来源

在 B=3072、tick=5000、w=1.0 上跑 2³=8 组（commit `de507cf`，8 组同一代码、同一
workload；`tokens_per_group` 差异 <0.7%）：

| priority | continue_on_miss | filter_pending_hung | span (s) | vs 最优 |
|---|---|---:|---:|---:|
| legacy | false | false | **32,184.8** | **1.000×** |
| legacy | true | false | **32,184.6** | **1.000×** |
| legacy | false | true | 33,498.1 | +4.08% |
| legacy | true | true | 33,498.1 | +4.08% |
| upstream | true | false | 33,060.9 | +2.72% |
| upstream | false | true | 33,066.9 | +2.74% |
| upstream | true | true | 33,359.7 | +3.65% |
| upstream | false | false | 33,396.2 | +3.76% |

四个结论：

1. **`legacy_f_f` 精确复现了旧代码的 32,184.8。** `legacy_t_f` 也是 32,184.6。这说明
   legacy 模式就是 pre-fix 行为，A/B 的 3.65% 不是环境噪声。
2. **`continue_on_miss` 在 legacy order 下完全没有影响**（32,184.8 vs 32,184.6）。它
   只有在跨 tier 时才有意义；legacy 没有 tier 边界，所以 break/continue 等价。
3. **pending-hung filter 是最大的单一回退**：legacy + filter 33,498（+4.08%）。
   “no-op continue” 并不是纯浪费——它把 pending-hung 会话的 `need` 计入了 BFD 预算，等价于
   **为 tool 还没返回的会话预留容量**，从而抑制了 ready/new 的过度准入。把它过滤掉，会多放
   会话进来，KV 压力上升，反而更慢。正确的修法不是删除这条 no-op，而是**显式保留这份预留**
   （例如在 `_remaining_capacity` 里给 pending-hung 加一个 reserve），但不发 no-op pin。
4. **upstream tier order 本身也是负收益**：在 filter 关闭时，upstream 33,061 vs legacy
   32,185（+2.72%）。这个 workload 的 batch span 更偏好 `NEW > HUNG`；上游的
   `REASONING > NEW` 是它自己的目标，不是这里的最优。

**性能路径应该用 `continue_priority="legacy"` + `filter_pending_hung=False`**；
`continue_on_miss` 可以保持 false（无影响）。如果论文要“忠实上游”，用 upstream + filter
关闭/打开并明确报告这 2.7–4.1% 的代价。联合扫用的就是 legacy/false/false（已跑完）。

### 6.16 联合扫 `(B, tick, env_token_weight)`（已完成）

代码固定在 `/tmp/simrl_joint`（commit `38d7e24` + 与 `3aba823` 逐字节相同的 srl patch），
所以主仓的并发提交不会改变 sweep 的代码。性能模式固定为
`continue_priority="legacy", filter_pending_hung=False`（6.15 的最优）。

**注意**：主仓在 00:36 之后把 `thunder_agent_original` 改名成了 `session_pinned`（另一个
session 的改动），而 worktree 仍是旧名。第一次优先网格因此报
`Unknown routing strategy 'session_pinned'`；重跑时用的是 `/tmp` 下固定策略名为
`thunder_agent_original` 的 driver 副本。这也是为什么长 sweep 必须 pin 代码。

主网格：`B ∈ {100, 512, 1024, 2048, 3072, 4096, 6144, 8192, 12288}` ×
`tick ∈ {1000, 2000, 5000, 10000}` × `w ∈ {0.3, 0.6, 1.0}` = 108 点；另加 8 个
split 点（`B_gen ∈ {2048,3072}` × `B_env ∈ {3072,4096,6144,8192}`，tick=5000，w=1.0）。
输出在 `outputs/simulate/thunder_joint_sweep/`；为尽早拿到关键点，另开了一个优先网格
`outputs/simulate/thunder_joint_priority/`，先跑 B=3072/4096/2048/6144/8192。

**已经回来的控制点（B=100，legacy/false/false）**：

| tick | w | span (s) | 命中率 |
|---:|---:|---:|---:|
| 5000 | 1.0 | **57,607.1** | 47.8% |
| 10000 | 1.0 | 57,949.4 | 47.1% |
| 5000 | 0.6 | 58,507.3 | 46.5% |
| 5000 | 0.3 | 60,266.7 | 43.5% |
| 10000 | 0.6 | 58,484.4 | 46.9% |
| 10000 | 0.3 | 61,417.7 | 41.5% |

`B=100/tick=5000/w=1.0` 精确复现 57,607.05，说明 worktree + legacy 模式就是旧代码。
在 B=100 下，`w=1.0` 明显好于 0.6/0.3——和 7B 的结论一致：parked 会话的 cache 是真实资产，
降低 `env_token_weight` 会过度准入。tick 的影响很小：1 s / 5 s / 10 s 都在 57.4k–58.0k，
2 s 反而最差（58.5k）。

**B=3072 的切片（优先网格，已经回来）**：

| tick | w=0.3 | w=0.6 | w=1.0 |
|---:|---:|---:|---:|
| 2000 | 32,507 | 32,759 | 32,304 |
| 5000 | 33,061 | 33,618 | **32,185** |
| 10000 | 32,222 | 32,813 | **31,790** |

`B=3072/tick=5000/w=1.0` 精确复现旧代码的 **32,184.77**；`B=3072/tick=10000/w=1.0`
是 **31,790.3**——比 5 s 快 1.2%，而且 `tokens_per_group` 是对照的 **-0.54%**（G3 通过），
相对同时刻的 B=100 对照（57,949.4）是 **1.823×**。这是目前最好的 gated 联合点。

这说明 **tick 和 B 有交互**：B=100 时 1 s/5 s 都在 57.4k–57.6k、10 s 反而 57.9k；
B=3072 时 10 s 比 5 s 好。大 buffer 已经用预留压住了 KV，长 tick 减少 fleet alignment
的开销，所以更快。继续往上的 B（4096/6144/8192/12288）在 10 s tick 下已经跑完
（`thunder_joint_extra/`），结果见下表。

**B=512 / B=1024 的早期切片**（主网格，已回来）：

| B | 最好 tick | 最好 w | span (s) | 同 B 的 5 s 旧点 | 相对 B=100（同时刻） |
|---:|---:|---:|---:|---:|---:|
| 512 | 10000 | 1.0 | 53,158 | 54,115 | 1.09× |
| 1024 | 1000 | 1.0 | 47,473 | 47,557 | 1.21× |

在这两个 B 上，`w=1.0` 仍然最好；`w=0.3` 明显更差（B=1024/t5000/w0.3 52,488 vs
w1.0 47,557）。tick 是二阶因素：B=512 偏好 10 s，B=1024 偏好 1 s/5 s，差别 1–2%。
**B 本身仍然是一阶因素**：57.6k → 53.2k → 47.5k → 31.8k。

**Upper-B × 10 s tick（`thunder_joint_extra/`，w=1.0，已跑完）**：

| B | span (s) | vs 同时刻 B=100 | 命中率 | tokens/group 漂移 | preemption |
|---:|---:|---:|---:|---:|---:|
| 4096 | 32,264 | 1.796× | 93.6% | -0.64% | 0 |
| 6144 | 32,082 | 1.806× | 93.9% | +0.11% | 0 |
| **8192** | **29,787** | **1.945×** | **94.2%** | **+0.60%** | **0** |
| 12288 | 29,841 | 1.942× | 94.7% | +0.92% | 0 |

这是本次最重要的联合结果：

- **`B=8192, tick=10000, w=1.0` 是目前最好的 gated 点**：span 29,787 s，相对同时刻
  B=100 对照 57,949 s 是 **1.945×**，命中率 94.2%，`tokens_per_group` **+0.60%**（G3 通过），
  preemption 0。
- `B=12288` 是 29,841 s（1.942×，+0.92%，也 G3 通过），和 8192 基本并列，但平均并发
  218 vs 238，余量更小。
- **5 s 下 B=8192 的 G3 失败（+2.05%）是 tick 选错造成的**：10 s 的控制组
  `tokens_per_group` 从 347,637 变到 351,129，B=8192 的漂移从 +2.05% 降到 +0.60%。
  同一个 B 在不同 tick 下不仅 span 不同，**gate 结论也会翻转**。
- 曲线在 6144→8192 有一个跳变（32.1k→29.8k），之后 12288 不再变好；**平台是 8k–12k，
  10 s tick**。w=1.0 在所有测试过的 B 上都最好。

**tick 的最优值随 B 移动**：B=100 时 1 s/5 s 最好（57.4k/57.6k）；B=512 时 10 s（53.2k）；
B=2048 时 `t10000/w1.0` 是 35,253 s，但它的 `tokens_per_group` 相对同时刻对照是
**-1.47%**，G3 失败，gated 点仍是 `t5000/w1.0` 的 36,544 s；B=3072 时 10 s 的 31,790 s
（-0.54%，通过）；B=8192 时 10 s 的 29,787 s（+0.60%，通过）。大 B 下 10 s 减少 fleet
alignment 的开销，所以更好；但每个点的 gate 必须单独核对，不能假设“tick 越大越好”。

**峰值的 weight 交互（`thunder_joint_extra2/`，tick=10000）**：

| B | w=0.3 | w=0.6 | w=1.0 |
|---:|---:|---:|---:|
| 8192 | 29,827（G3 +1.96%，fail） | 29,898（+1.44%，fail） | **29,787（+0.60%，pass）** |
| 12288 | 29,777（+1.75%，fail） | 29,564（+2.70%，fail） | 29,841（+0.92%，pass） |

注意：这里每个 w 的 drift 是相对**同 w 的 B=100 对照**算的（t10000：w1.0 的对照
`tokens_per_group=351,129`，w0.6 是 348,195，w0.3 是 348,358）。所以低 w 的 span 看起来
差不多（29.6k–29.8k），但它们的 mix 更短，drift 都超过 1%，**只有 w=1.0 通过 G3**。
峰值是一簇 ~29.6k–29.9k 的点；**最稳的 gated 选择是 `B=8192, tick=10000, w=1.0`**
（29,787，+0.60%），`B=12288, w=1.0` 是 29,841（+0.92%），基本并列。
`B=12288, w=0.6` 的 29,564 是全场最低，但 +2.70% G3 失败，不能算。

**最终 gated 排名**（主网格 116 点 + 10 s upper-B + weight 补点，共 124 个 run；对照是同
tick、同 w 的 B=100）：

| point | span (s) | vs 同时刻 B=100 | 命中率 | prefill (s) | drift |
|---|---:|---:|---:|---:|---:|
| `b8192_t10000_w1.0` | **29,787** | **1.945×** | 94.2% | 4,705 | +0.60% |
| `b12288_t10000_w1.0` | 29,841 | 1.942× | 94.7% | 4,343 | +0.92% |
| `b12288_t2000_w0.6` | 30,271 | **2.019×** | 93.7% | 4,910 | +0.79% |
| `b6144_t1000_w1.0` | 30,354 | 1.892× | 92.6% | 5,606 | +0.79% |
| `b6144_t1000_w0.6` | 30,671 | 1.926× | 92.1% | 5,927 | +0.85% |
| `b4096_t1000_w1.0` | 30,692 | 1.871× | 92.0% | 6,048 | +0.36% |
| `b12288_t1000_w0.6` | 30,769 | 1.920× | 93.4% | 5,137 | +0.74% |
| `b12288_t1000_w1.0` | 30,818 | 1.863× | 93.6% | 5,009 | +0.58% |
| `b8192_t1000_w0.6` | 30,820 | 1.917× | 92.5% | 5,729 | +0.80% |
| `b8192_t1000_w1.0` | 30,860 | 1.861× | 92.8% | 5,541 | +0.42% |
| `b12288_t1000_w0.3` | 31,015 | 1.871× | 92.6% | 5,522 | +0.91% |
| `b4096_t2000_w0.3` | 31,099 | 1.971× | 91.1% | 6,496 | +0.74% |
| `b6144_t1000_w0.3` | 31,321 | 1.852× | 91.1% | 6,513 | +0.55% |
| `b8192_t1000_w0.3` | 31,407 | 1.847× | 91.7% | 6,171 | +0.93% |
| `b4096_t1000_w0.3` | 31,566 | 1.838× | 90.0% | 7,103 | +0.39% |

**每个 `(tick, w)` 的最好 gated B**：

| tick | w | B | span (s) | vs 同时刻 B=100 | 命中率 | drift |
|---:|---:|---:|---:|---:|---:|---:|
| 1000 | 0.3 | 12288 | 31,015 | 1.871× | 92.6% | +0.91% |
| 1000 | 0.6 | 6144 | 30,671 | 1.926× | 92.1% | +0.85% |
| 1000 | 1.0 | 6144 | 30,354 | 1.892× | 92.6% | +0.79% |
| 2000 | 0.3 | 4096 | 31,099 | 1.971× | 91.1% | +0.74% |
| 2000 | 0.6 | 12288 | 30,271 | 2.019× | 93.7% | +0.79% |
| 2000 | 1.0 | 3072 | 32,304 | 1.810× | 90.9% | +0.11% |
| 5000 | 0.3 | 8192 | 32,013 | 1.883× | 93.4% | +0.74% |
| 5000 | 0.6 | 4096 | 32,762 | 1.786× | 92.8% | -0.44% |
| 5000 | 1.0 | 3072 | 32,185 | 1.790× | 92.0% | +0.27% |
| 10000 | 0.3 | 6144 | 31,633 | 1.942× | 93.4% | +0.94% |
| 10000 | 0.6 | 4096 | 32,000 | 1.828× | 93.4% | +0.46% |
| 10000 | 1.0 | 8192 | **29,787** | **1.945×** | 94.2% | +0.60% |

**读法很重要**：`B=8192` 在 5 s 和 10 s 的绝对 span 几乎一样（29,797 vs 29,787，差
0.03%）；10 s 的主要价值是**让 G3 通过**（5 s 的 drift +2.05%，10 s +0.60%，因为对照的
consumed mix 变了），不是 span 本身。相对**旧默认 100/5 s** 的绝对收益是
`57,607/29,787 = 1.934×`；`1.945×` 是相对**同时刻** B=100 的比值（57,949/29,787）。
两个数都对，但含义不同。

注意 `b12288_t2000_w0.6` 的 2.019× 是相对一个**很慢的对照**（B=100/t2000/w0.6 是
61,116 s），它的绝对 span 30,271 仍不如 8192/t10000 的 29,787。**绝对最优仍然是
`B=8192, tick=10000, w=1.0`；最好的相对 speedup 不一定是绝对最好的部署点。**

B=6144 的切片还暴露了 G3 的边界敏感性：`t5000/w0.3` 和 `t5000/w0.6` 的 span 是
29,825/29,830（和 8192/t10000 的 29,787 只差 0.13%），但 drift 是 **+1.14%/+1.19%**，
刚好超过 1%，只能算“方向性”；它的 gated 最好点是 `t1000/w1.0` 的 **30,354**
（+0.79%，1.892×）。**G3 会把离最优点 0.1–0.2% 的点刷掉，gated frontier 是保守的。**

**B_gen/B_env split（tick=5000, w=1.0）**：

| split point | span (s) | vs B=100 | vs 单 B_gen | drift |
|---|---:|---:|---:|---:|
| `bg3072_be4096` | 30,570 | 1.884× | 0.950× | **+1.36%（G3 失败）** |
| `bg3072_be6144` | 31,792 | 1.812× | 0.988× | +0.63% |
| `bg3072_be8192` | 31,816 | 1.811× | 0.989× | +1.24%（G3 失败） |
| `bg3072_be3072` | 32,185 | 1.790× | 1.000× | +0.27% |
| `bg2048_be4096` | 34,250 | 1.682× | 0.937× | +0.60% |
| `bg2048_be8192` | 34,396 | 1.675× | 0.941× | +0.05% |
| `bg2048_be6144` | 35,064 | 1.643× | 0.960× | +0.05% |
| `bg2048_be3072` | 35,221 | 1.636× | 0.964× | +0.44% |

结论：

- **split 有效，但只在 B_gen 接近单 B 时有效。** `bg3072/be6144` 31,792（+0.63%）
  比单 B=3072 的 32,185 好 1.2%；`bg3072/be4096` 的 30,570 更好，但 +1.36% G3 失败。
  `bg2048/*` 都只有 34–35k，因为 B_gen=2048 本身不够。
- 这修正了 6.2 的直觉：B_gen 是**全局准入节流**，必须接近单 B；B_env 是在此之上给 parked
  会话的额外 reserve。`B_gen=128/B_env=3072` 只有 B=100 的水平，就是因为 B_gen 太小。
- **split 的最好 gated 点（31,792）仍然不如单 B 的 `8192/t10000/w1.0`（29,787）。**
  所以“分离”是一个 1% 级别的微调，不是本次最大的收益；最大的收益来自 B 本身和 tick/B 的联合。

116 个主网格点 + 8 个 10 s upper-B + 4 个峰值 weight 补点全部跑完，无 failed。
结果文件：`outputs/simulate/thunder_joint_sweep/results.json`、
`thunder_joint_extra/`、`thunder_joint_extra2/`；合并版在
`outputs/simulate/thunder_joint_combined/`（`summary.md` 是同一个 summarizer 生成的表）。

---

## 7. 对系统/论文的含义

- **默认 100 不是普适值。** 如果论文或对比实验用 `BUFFER_PER_PROGRAM=100`，应该明确写出
  这个值没有针对 workload 调过；在 9B b64 上，它可能显著低估 program-aware scheduling 的
  收益。联合扫的 gated 最优点是 `B=8192, tick=10000, w=1.0`（1.945×），而默认 100/5 s 只比
  不调度快 3.4%。
- **tick 和 B 必须联合报告。** 5 s 下 B=8192 是 G3 失败（+2.05%），10 s 下是 +0.60% 通过；
  同一个 B 的 gate 结论会被 tick 翻转。只扫 B、固定 5 s 会漏掉 1.95× 的点。
- **port 的 continue 优先级已经修正，但性能更慢。** 修复前 SimRL port 是 `NEW > HUNG`，
  上游是 `REASONING > NEW > ACTING`；本次已改成 ready/preempted > new，并过滤 pending-hung。
  但 6.14 的 A/B 显示新顺序在 b64 上慢 3.65%。如果论文要“复现上游”，用 upstream order；
  如果论文要“端到端最快”，用 legacy order 或把它做成 flag，并说明两者的取舍。
- **上游的 `future_paused_tokens` 没有被容量公式使用。** “按代码复现”和“按意图复现”会得到
  不同的 pause 行为；论文应说明取哪一个。
- **agentic workload 是 tail-driven 的。** tool 输出和长生成的 p99 决定了 buffer 的量级，
  而不是中位数；一个 tail-aware 的 per-session reserve 是自然的后续工作，也是比“调一个全局
  常数”更可移植的设计。

---

## 8. 复现

```bash
cd /apdcephfs_zwfy/share_303760348/lhy/SimRL

# 全量扫描（17 个点，8 路并行；每个点 10 versions、batch 64）
python workflow/validate/experiments/thunder_buffer_sweep.py --jobs 8

# 单点分析
python workflow/validate/experiments/analyze_thunder_buffer.py \
  outputs/simulate/thunder_buffer_sweep/b64_b1024

# 结果
cat outputs/simulate/thunder_buffer_sweep/results.json
```

注意：`source env/simrl.sh` 的 `conda activate` 在这台机器上两个 worker 同时跑会互相等锁；
driver 直接设置 `PATH` 和 `LD_LIBRARY_PATH`，用
`anaconda3/envs/dryrun-rl/bin/python`，不经过 conda activate。

---

## 9. 这次没有证明的事

- 这是**仿真**，不是真实 vLLM 部署；buffer 的真实收益还要在 9B 部署上验证。
- 只扫了 **b64 / 无 256 cap / 10 versions** 一个 workload 点；b16/b32 和 `max_concurrency=256`
  的 regime 没有扫。256 cap 下 engine 自己会排队，buffer 的作用可能不同。
- 每组只跑了一次，workload 是确定性的，没有 seed variance；差异是确定性的，不是统计显著性的。
- `tokens_per_group` 的 1% gate 已经逐行检查：`B=64`、`B=4096`、`B=6144`、`B=8192`、
  `B=12288` 漂移超过 1%，不能算 speedup；`B=3072`（+0.27%）是 gated 最优点。4096–12288 的
  span 更低，但需要一次“固定 consumed set”的复跑才能确认，不能直接当成可报告的 speedup。
- 没有验证 per-session 预测 / 三层优先级 / 迁移惩罚的实际收益；这些是第 6 节的建议，需要
  单独实现和跑实验。
- 16384 和 4608–9216 的 peak 细扫已经跑完，但它们是 `2b25b96`（另一个 session 在 sweep
  期间提交的 commit），G5 不通过，已从所有比较中剔除；只有 5120 和主表同为 `0874997`，
  但 G3 漂移 +1.45%。如果要报告这些点，需要在 `0874997` 上重跑。
