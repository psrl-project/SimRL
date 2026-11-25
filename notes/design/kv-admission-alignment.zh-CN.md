# KV 准入：真实 vLLM 怎么收费，SimRL 之前怎么收费

这份文档假设你完全不了解 vLLM 引擎，从零讲起：一次"引擎迭代"在做什么、KV 满
了会怎样、真实引擎按什么规则决定"放一个请求进来要收多少显存"，以及 SimRL 之前
算错了哪一步、错在哪里、已经怎么改。

---

## 一页速览

真实 vLLM 在准入一个请求时，向显存池收取的块数是

```
需要预留的块 = 整个序列的块数 − prefix cache 已经覆盖的块数
```

SimRL 之前收的是"整个序列的块数"，**没有减掉前缀缓存那部分**。后果是它把一个
本来可以立刻回到队列的请求挡在门外 —— 因为要求它一次拿出整段上下文的空闲块。

在 KV 容量固定的条件下实测（同一条 trace、同样的训练时长钉死）：

| | 修复前 | 修复后 |
|---|---|---|
| 仿真 span | 3837.66 s | 3766.60 s（−1.85%） |
| 抢占次数（instance 0） | 1000 | 808（−19%） |
| prefill 总量 | 7.29M token | 7.39M token |

---

# 第一部分：引擎基础

## 1. 一次"调度迭代"到底在做什么

大模型推理引擎是一个循环。每一圈做三件事：

1. **让所有正在跑的请求各生成 1 个新 token**（这叫 decode）
2. **把剩下的算力预算，用来把新请求的提示词读进来**（这叫 prefill）
3. **决定还要不要放更多新请求进来**（这叫准入，admission）

这个循环的每一圈，就叫一次**调度迭代**。这次对齐工作里新加的 hook，每次迭代
都会写一行日志：

```json
{"ts": 1794718848.603, "n_sched_tokens": 168, "n_running": 1,   "n_waiting": 0, "n_preempted": 0, "n_new_admitted": 1}
{"ts": 1794718848.613, "n_sched_tokens": 8859,"n_running": 256, "n_waiting": 0, "n_preempted": 0, "n_new_admitted": 255}
{"ts": 1794718848.712, "n_sched_tokens": 256, "n_running": 256, "n_waiting": 0, "n_preempted": 0, "n_new_admitted": 0}
```

- `n_running`：正在跑（正在生成）的请求数
- `n_waiting`：排队等着进来、但还没被放行的请求数
- `n_new_admitted`：这一圈新放进来几个
- `n_sched_tokens`：这一圈实际算了多少个 token
- `n_preempted`：这一圈踢掉了几个

相邻两行的 `ts` 之差，就是这一圈实际花了多久。上面三行分别是 10 ms、98 ms。

## 2. KV cache 是什么，为什么它会满

模型生成每个 token 时，要和之前所有 token 做注意力计算。为了不重复算，引擎会把
每个 token 的中间结果（Key / Value）存下来，这就是 **KV cache**。

它占的是显存，而且**随序列长度线性增长**。你让 256 个请求同时生成，每个请求都
在变长，KV 占用就一路往上涨，直到显存放不下。

显存是按 **block（块）** 管理的，一块存固定数量的 token（这里是 `block_size=16`）。
所以"这段序列要多少显存"就是"要多少块"：

```
块数(n) = ceil(n / 16)
```

注意一个容易搞混的点：**token 数和块数不是一回事**。6800 个 token 要
`ceil(6800/16) = 425` 块。这个换算在后面的准入闸门里是核心。

## 3. prefill、decode、和"重算"

- **prefill**：把用户给的提示词（prompt）一次性读进来，算好它的 KV。第一次读很贵。
- **decode**：之后每生成 1 个 token，只需要算这 1 个 token 的 KV，便宜但慢。
- **重算（recompute）**：一个请求如果被踢出去，它已经算好的 KV 会被释放。等它
  重新进来时，得把 `prompt + 已生成的部分` 重新 prefill 一遍 —— 这部分工作白做了
  一次。

## 4. 为什么会有 preemption（抢占）

显存满了，但还有请求要生成下一个 token（每生成一个 token 可能要多占一块）。这时候
引擎只有两条路：

1. 新请求一直等着（吞吐下降）
2. **踢掉一些正在跑的请求**，腾出块给剩下的人

vLLM 选第 2 条。被踢的请求状态变成 `PREEMPTED`，它的 KV 全部释放，自己被塞回
**等待队列的最前面**，等有空间了再重新进来（然后重算，见上）。

---

# 第二部分：真实 vLLM 的准入是怎么算的

## 5. 一圈迭代里的预算

源码：`vllm/v1/core/sched/scheduler.py`

```python
token_budget = self.max_num_scheduled_tokens      # 本次迭代的 token 预算，这里是 12800
...
num_new_tokens = request.num_tokens - num_computed_tokens   # 这个请求还差多少 token
num_new_tokens = min(num_new_tokens, token_budget)          # 但不能超过剩余预算
...
token_budget -= num_new_tokens                              # 扣掉
```

`request.num_tokens` 是"prompt + 已经生成的字数"。所以对 decode 中的请求，它每圈
只差 1 个 token；对刚进来的请求，它差一整个 prompt。

## 6. 准入闸门：要多少块才放行

真正决定"放不放行"的是这一句：

```python
new_blocks = self.kv_cache_manager.allocate_slots(
    request,
    num_new_tokens,
    num_lookahead_tokens=self.num_lookahead_tokens,
    full_sequence_must_fit=self.scheduler_reserve_full_isl,   # 默认 True
)
if new_blocks is not None:
    break        # 放行成功
# 否则往下走去抢占
```

`full_sequence_must_fit` 默认是 **True**（`vllm/config/scheduler.py:140`,
`scheduler_reserve_full_isl: bool = True`）。它的含义是：**不是"这一步要的那点块
装得下就行"，而是"整个序列都要装得下"**。这是为了防止过度准入。

关键在 `allocate_slots` 内部怎么算这个"要多少块"
（`vllm/v1/core/kv_cache_manager.py`）：

```python
if full_sequence_must_fit:
    full_num_tokens = min(request.num_tokens, self.max_model_len)

    num_blocks_to_allocate = self.coordinator.get_num_blocks_to_allocate(
        request_id=request.request_id,
        num_tokens=full_num_tokens,
        new_computed_blocks=new_computed_block_list,   # ← 前缀缓存已经有的块
        num_encoder_tokens=num_encoder_tokens,
        total_computed_tokens=total_computed_tokens,
        num_tokens_main_model=full_num_tokens,
        apply_admission_cap=True,
    )
    if num_blocks_to_allocate > self.block_pool.get_num_free_blocks():
        return None                                    # 装不下，不放行
```

**这里就是全部要害**：`new_computed_blocks` 是"这段序列里，前缀缓存已经存着、
可以直接复用的块"。它们**不被计入**这一请求要新占的块数。

换句话说，真实引擎问的问题是：

> 这个人需要的新块 = 他整段序列的块 − 缓存里已经有他的块。
> 这个差额装得下吗？

而不是"他整段序列的块装得下吗"。

## 7. prefix cache 为什么会有他的块

GRPO 采样是"一个 prompt 采 8 个回答"。这 8 个回答共享完全相同的 prompt，所以第
2 到第 8 个请求在 prefill 时，prompt 那段 KV 可以直接从缓存里拿。

被抢占的请求也一样：它刚被踢出去时，它的块虽然释放了，但**哈希还留着**，内容还在
缓存索引里。如果它能马上回来，这些块可以直接复用。

## 8. 抢占发生在哪

```python
if self.policy == SchedulingPolicy.PRIORITY:
    preempted_req = max(self.running, key=lambda r: (r.priority, r.arrival_time))
else:
    preempted_req = self.running.pop()      # 我们这条 run 走这里（FCFS）
...
self._preempt_request(preempted_req, scheduled_timestamp)
```

`_preempt_request` 里做三件重要的事：

```python
request.num_computed_tokens = 0        # 进度清零 → 之后要重算
request.num_preemptions += 1           # 这个请求被踢了几次（真值在这里）
self.waiting.prepend_request(request)  # 塞回等待队列最前面 → 下一圈就可能回来
```

---

# 第三部分：SimRL 之前算错了什么

## 9. SimRL 的准入闸门

源码：`srl/component/rollout/engine/instance.py`，`_engine_step()`

```python
if self.running or admitted_blocks:
    want = req.prompt_len + req.generated                 # 整段序列
    if blocks_for(want, self.block_size) > self.free_blocks() - admitted_blocks:
        break                                             # 装不下就不放行
    admitted_blocks += blocks_for(want, self.block_size)
n_in_batch += 1
prefill_hit += self._apply_prefix_hit(req)                 # ← 命中在这里才算
```

两个问题叠在一起：

1. `blocks_for(want)` 收的是**整段序列的全额**，没有减掉 `new_computed_blocks`；
2. `_apply_prefix_hit`（真正去查缓存、并把命中的块占下来的那一步）在闸门**之后**
   才执行 —— 也就是说，命中信息对"放不放行"这个决定完全不起作用。

要注意：**"整段装得下才放行"这个原则本身是对的**，因为 `reserve_full_isl=True`。
错的只是没做减法。

## 10. 后果

一个被抢占的、上下文 6800 token 的请求要重新进来，SimRL 要求池子里一次出现
425 个空闲块。在一池子都占满的情况下，这要等很久 —— 实测**中位 96–106 秒**。
等它终于进来时，它的缓存块早就被别人领走了，于是**命中率 0%，整段重算**。

这就是为什么仿真里 `re-prefill` 的缓存命中率是 0%。

（真实侧"被抢占的请求很快回到队列"目前是**推断**，不是直接测到的：真实 run 的
prefill 计算量精确等于 493 次客户端重启的上下文之和，说明引擎层那些重算没有
产生可观测的 prefill 成本。逐请求的抢占事件要等附录 C 的遥测修好后才能直接验证。）

---

# 第四部分：修复

## 11. 修法：一次查询，两处复用

vLLM 的做法是**查一次、用两次**：等待循环里调 `get_computed_blocks` 拿到命中，
这个结果既喂给闸门（做减法），也喂给后面的分配（直接把块占下来）。

SimRL 也照这个改成一次查询、两处复用：

```python
def _prefix_hit_lookup(self, req: Request) -> tuple[list[KvBlock], int]:
    """这个请求现在能复用的缓存前缀；没有就返回空。"""
    if not self.enable_prefix_caching or req.prefilled > 0:
        return [], 0
    hit_blocks, hit_tokens = self.kv.computed_blocks(req, recorder=self._recorder)
    if hit_tokens <= 0:
        return [], 0
    if not self.kv.can_allocate(req, n_tokens=1, hit_blocks=hit_blocks):
        return [], 0
    return hit_blocks, hit_tokens
```

闸门改成净额：

```python
lookup = self._prefix_hit_lookup(req)
if self.running or admitted_blocks:
    want = req.prompt_len + req.generated
    served = blocks_for(lookup[1], self.block_size)          # 缓存会给我的块
    need_blocks = blocks_for(want, self.block_size) - served # ← 只收差额
    if need_blocks > self.free_blocks() - admitted_blocks:
        break
    admitted_blocks += need_blocks
n_in_batch += 1
prefill_hit += self._apply_prefix_hit(req, lookup)            # 复用查好的结果
```

`_apply_prefix_hit` 多了一个可选参数 `lookup`，传进来就直接用，不再自己查第二遍
（否则 `queries` / `hits` 这两个前缀缓存统计会被重复累加）。

## 12. 为什么那个 `can_allocate` 守卫必须有

第一版实现**没有**这个守卫，只用 `peek_hit_tokens` 做减法。结果：显存很紧时，
peek 说有命中、真正分配却失败，请求被放进了 running 但一个 token 也算不动 ——
仿真在 0/5 版本上卡住 12 分钟。

所以守卫必须和 `_apply_prefix_hit` 内部拒绝的条件完全一致：**如果这次命中拿不到，
就当作 0 命中，退回全额闸门**。

## 13. 计时孪生也要同步改

`_engine_step` 有一个只算不执行的孪生 `_step_time_estimate`，用来预估这一步要多久。
它也必须用同样的净额逻辑，否则会"估一个实际不会发生的步骤"，导致时钟推进错误。
改法是把 `peek_hit_tokens` 挪到闸门之前，闸门用净额，通过之后再把命中占的块从
`free` 里扣掉。

## 14. C++ 后端（已同步）

**默认跑的是 C++ 引擎（`CppRolloutInstance`），不是上面这段 Python**，所以同样的
逻辑搬进了：

- `include/engine/instance.h`：新增 `prefix_hit_lookup()`，`apply_prefix_hit()`
  多一个可选的预计算结果参数
- `src/instance.cc`
  - `prefix_hit_lookup()` 的实现（带 `can_allocate` 守卫）
  - `engine_step()` 的准入段改成净额，并把 lookup 传给 `apply_prefix_hit`
  - 计时孪生段：`peek_hit_tokens` 挪到闸门之前，净额通过后再扣掉命中占的块

重编方式（先删旧 build，CMakeCache 指向会过期，并且要手给 `pybind11_DIR`）：

```bash
cd srl/component/rollout/engine_cpp
rm -rf build
cmake -S . -B build \
  -Dpybind11_DIR=<env>/lib/python3.12/site-packages/pybind11/share/cmake/pybind11 \
  -DCMAKE_BUILD_TYPE=Release
cmake --build build -j 8
cp build/_engine_cpp*.so ../../../_engine_cpp.cpython-312-x86_64-linux-gnu.so
```

验证两个后端逐位一致（本机实跑结果）：

```
Python 后端：3766.602208724595
C++ 后端：   3766.602208724595
基线（两者）：3837.6629536595074
```

外加 `examples/analysis/diff_backends.py --mode batching` 报 0 failing case。

---

# 第五部分：怎么验证

## 15. 单元测试

```bash
pytest -m "" tests/test_eviction_strategies.py tests/test_kv_scenarios.py -q
```

`-m ""` 取消默认的 `core` 选择，否则未标记的 `test_eviction_strategies.py` 会被静默跳过。

C++ 与 Python 两个后端必须产出逐位相同的结果，这是既有约定
（`tests/test_engine_cpp_eviction.py`、`examples/analysis/diff_backends.py`）。

## 16. 对照实验：必须钉住 KV 容量

用同一条 trace、钉死训练时长，只改准入逻辑，比三个数：

| 指标 | 修复前 | 修复后 |
|---|---|---|
| span | 3837.66 s | 3766.60 s |
| 抢占（instance 0） | 1000 | 808 |
| prefill 总量 | 7.29M | 7.39M |
| decode 总量 | 12.69M | 12.54M |

**跑之前一定要显式钉 `rollout.kv_blocks`**，理由见附录 A。

## 17. 和真实 run 对比时看什么

- 引擎级抢占次数（`num_preemptions` 计数器）
- 逐请求的抢占事件（`preempt_trace_pid*.jsonl`，见附录 C；写入侧已实现，尚未被一次
  真实 run 产生过数据）
- 每次驱逐丢掉的 `num_computed_tokens`，和仿真的 `reprefill_tokens` 同口径

---

# 附录：这一轮踩过的三个测量陷阱

## A. KV 容量会在你没改任何配置的情况下自己变

`rollout.kv_cache_sizing.probe` 会真起一个 vLLM 来量 KV 容量，结果按
`vllm_version / block_size / max_model_len / ...` 缓存。**`vllm_version` 是从
当前进程 `import vllm` 取的**，所以环境里 vLLM 解析到的树一变，缓存键就变，探针
就重新量出一个不一样的数。

同一天里实测到：同一份配置先后得到 **31262** 块和 **30466** 块（−2.5%），对应
span 从 **3837.66 s** 变成 **3757.33 s（−2.1%）** —— 比这一轮要验证的效应还大。

**做法**：跨天或者跨环境的 A/B，一律显式钉：

```bash
rollout.kv_blocks=31262
rollout.kv_cache_sizing.model_path=
```

## B. 两边采样密度不同时，不能用"占比"比较

真实侧 `stats_r*.jsonl` 是每 2 秒轮询一次，仿真侧 `instance/*.jsonl` 是每个事件
写一行。同一条 run 里两边样本数能差 18 倍。所以"KV 打满的时间占比"这种指标必须
**按时间加权**，否则结论会完全反过来。

## C. 真实侧 `num_preempted` 一直是空值

vLLM 的 `CompletionOutput` **没有** `num_preempted` 这个字段，所以
`vllm_async_server` 里的 `hasattr` 判断永远是假，逐请求的抢占数据从来没被写出来。

真值在 `Request.num_preemptions`（在 `_preempt_request` 里自增），但那个对象不会
流出引擎。修法是在 `_preempt_request` 里直接写一条事件
（`preempt_trace_pid{pid}.jsonl`），字段是 `request_id / num_tokens /
num_prompt_tokens / num_computed_tokens / num_preemptions`，其中
`num_computed_tokens` 是**清零前**的值，正好等于这次驱逐丢掉、之后要重算的工作量。
