# SimRL KV Cache 模拟详解

> 本文面向第一次接触推理引擎 KV cache 的读者，从 Transformer 推理的基本概念开始，
> 逐层解释 SimRL 如何模拟 KV block、prefix cache、申请与释放、抢占、跨轮 Agentic
> 跳变，以及事件级 undo。本文以当前工作区实现为准；已有的精简用户文档见
> [`docs/pipeline/simulation/prefix-cache.md`](../../docs/pipeline/simulation/prefix-cache.md)。

## 0. 先给结论：SimRL 到底模拟了什么？

真实推理引擎会在 GPU 上保存每一层 attention 的 Key/Value 张量。SimRL **不保存这些张量，
也不逐 token 计算 attention**。它模拟的是会改变系统行为的那部分机制：

1. 每个 rollout instance 有多少个固定大小的 KV block；
2. 一个请求当前持有哪些 block，多个请求能否共享同一个 block；
3. 某段上下文能否通过 prefix cache 找回；
4. 新 token 到来时是否需要新 block，容量不足时谁会被抢占；
5. 请求完成后 block 如何释放，旧内容何时仍可命中、何时被真正驱逐；
6. weight update、跨 instance 重路由、Agentic tool call 对 KV 的影响；
7. 仿真器“先试跑一个事件，再决定提交或回滚”时，所有 KV 变化如何精确 undo。

可以把它理解成：

> SimRL 模拟的是 KV cache 的“内存管理器、索引和调度后果”，不是 KV 张量本身。

这一区分很重要。例如，SimRL 能回答“这个请求会不会因为 KV 不够而被 preempt”“第二个
GRPO sibling 能命中多少 prefix”“Agent tool 返回后需要重新 prefill 多少上下文”，但它
不会回答“某一层某个 head 的 K 张量具体是什么值”。

---

## 1. 从零理解真实推理中的 KV cache

### 1.1 Prefill 与 decode

一个自回归模型收到 prompt 后，大体经历两个阶段：

- **Prefill**：一次处理 prompt 中的大量 token，为每层 attention 计算并保存 K/V；
- **Decode**：每次生成一个新 token。新 token 的 query 要看此前所有 token 的 K/V。

如果完全不缓存，那么生成第 1000 个 token 时，就要重新计算前 999 个 token 的 K/V；
生成第 1001 个 token 又要再算一遍。KV cache 的意义是：

- 旧 token 的 K/V 只计算一次；
- decode 时只为新 token 追加 K/V；
- attention 仍然读取整个历史 KV，但不重新生成旧 KV。

这里有三个容易混淆的“长度”：

| 名称 | 含义 | SimRL 中的对应 |
|---|---|---|
| prompt 长度 | 用户输入等初始上下文 | `Request.prompt_len` |
| 已生成长度 | 模型输出，以及 Agentic 中已经返回的 tool token | `Request.generated` |
| 当前上下文长度 | prompt + 已生成 | `Request.ctx = prompt_len + generated` |

### 1.2 为什么按 block 管理，而不是按 token 管理？

真实引擎通常不会为每个 token 单独执行一次 GPU 内存分配。以 vLLM 的 paged attention 为例，
KV cache 被切成固定大小的 block/page，例如每块 16 个 token：

```text
token 位置:  0 ........ 15 | 16 ....... 31 | 32 ....... 47 | ...
KV block:        block 0    |     block 1    |     block 2
```

一个 33-token 上下文需要：

```text
ceil(33 / 16) = 3 blocks
```

最后一个 block 即使只用了 1 个 token，也已经占据一个完整 slot。这个取整会直接影响：

- 一个请求能否被准入；
- decode 到 block 边界时是否突然需要新 block；
- 多请求共享 prefix 后到底节省多少物理 block；
- pool 满时是否需要 preempt。

因此 SimRL 不能只维护一个“总 token 数”。它移植了 vLLM v1 风格的 block pool。

### 1.3 “Prefix cache”与“请求正在持有 KV”不是一回事

请先区分两个概念：

1. **占用（held/resident）**：当前有活跃请求正在使用这个 block，`ref_cnt > 0`；
2. **可寻址（cached/addressable）**：hash 表还记得这个 block 装的是什么内容。

一个请求结束后，物理 block 可以回到 free list，但 hash 仍保留。此时它：

- 没有人持有，可以被重新分配；
- 在真正被新内容覆盖前，仍可被相同 prefix 找回。

这是全文最核心的不变量：

> **一个 block 可以同时在 free list 中，又在 prefix hash map 中。**

“free”表示当前无人持有，不表示内容立即抹除；真正拿它装新内容时才发生 eviction。

---

## 2. SimRL 的分层结构

每个 rollout instance 拥有一套独立 KV pool。不同 instance 之间没有共享 KV：

```mermaid
flowchart TD
    Simulator["Simulator：全局事件与路由"]
    InstanceA["Rollout instance A"]
    InstanceB["Rollout instance B"]
    ManagerA["KvCacheManager A"]
    ManagerB["KvCacheManager B"]
    PoolA["BlockPool A"]
    PoolB["BlockPool B"]
    FreeA["FreeBlockList A"]
    FreeB["FreeBlockList B"]

    Simulator --> InstanceA
    Simulator --> InstanceB
    InstanceA --> ManagerA
    InstanceB --> ManagerB
    ManagerA --> PoolA
    ManagerB --> PoolB
    PoolA --> FreeA
    PoolB --> FreeB
```

这意味着请求从 A 切到 B 时，不能直接使用 A 上的私有 KV。即使两个 pool 容量相同，它们也是
两个物理上独立的缓存。

### 2.1 代码分层

| 层 | Python 实现 | 职责 |
|---|---|---|
| 单个 slot | `srl/component/rollout/engine/kv/block.py` | block id、refcount、内容 hash、free-list 链接 |
| 空闲 LRU | `.../kv/free_list.py` | 按释放时间维护可用 block，支持头部取块和中间摘除 |
| Block pool | `.../kv/pool.py` | 分配、touch、free、hash 登记、eviction、reset |
| 请求视角 | `.../kv/manager.py` | prefix 查询、每请求持有列表、容量判断、申请和释放 |
| 内容身份 | `.../kv/lineage.py` | 根据 workload provenance 构造 block hash |
| 引擎调度 | `.../engine/instance.py` | prefill/decode/preempt/retire/abort 时调用 manager |
| 容量估算 | `srl/cost/rollout/kv_cache.py` | 把模型/GPU 配置换算成 `kv_blocks` |
| C++ 后端 | `srl/component/rollout/engine_cpp/` | 上述状态机的 C++ port |

默认高性能路径可使用 C++ 后端，但 Python 实现是最容易阅读的语义参考。两边使用相同的
block/hash/LRU/allocate/free 规则；undo journal 的具体数据结构略有不同，后文单独说明。

### 2.2 一条请求涉及的几类状态

请求本身、manager 和 pool 分别保存不同层面的事实：

```mermaid
flowchart LR
    Request["Request\nprompt_len/generated/prefilled"]
    Held["_held[rid]\n该请求持有的有序 block"]
    Blocks["KvBlock\nref_cnt/block_hash"]
    HashMap["_hash_to_block\n内容身份到物理 block"]
    FreeList["FreeBlockList\nref_cnt 为 0 的 block"]

    Request --> Held
    Held --> Blocks
    HashMap --> Blocks
    FreeList --> Blocks
```

这些结构不能互相替代：

- `Request.prefilled` 表示引擎已经为多少上下文建立了 KV；
- `_held[rid]` 表示这些 KV 具体占哪些物理 block；
- `ref_cnt` 表示 block 有多少个活跃持有者；
- `_hash_to_block` 表示以后能否按 prefix 找回来；
- free list 表示哪些 block 当前可以分给新 owner。

---

## 3. 核心数据结构

### 3.1 `KvBlock`：一个物理 slot

`KvBlock` 只保存管理元数据，不保存 token 或张量：

| 字段 | 含义 |
|---|---|
| `block_id` | 在固定 pool 数组中的位置 |
| `ref_cnt` | 当前有多少请求持有此 block |
| `block_hash` | 此 block 当前代表的 prefix 身份；可为空 |
| `prev_free` / `next_free` | 它在空闲双向链表中的邻居 |

典型状态如下：

| `ref_cnt` | 有 hash | 在 free list | 含义 |
|---:|---:|---:|---|
| 0 | 否 | 是 | 从未使用或旧 hash 已被驱逐 |
| 0 | 是 | 是 | 无人持有，但 prefix 仍可命中 |
| 1 | 是/否 | 否 | 一个请求正在使用 |
| >1 | 是 | 否 | 多个 sibling 共享同一 prefix block |

给一个已经有 hash 的 block 直接赋另一个 hash 会抛错。正确流程必须先在 eviction/reset 中清除
旧 hash，避免一个物理 slot 同时代表两种内容。

### 3.2 `FreeBlockList`：可逆的 LRU 双向链表

所有 `ref_cnt == 0` 的 block 按“最近一次释放时间”排队：

```text
head -> 最早释放 -> ... -> 最近释放 -> tail
          ^ 分配时优先拿这里
```

- `popleft()`：拿走最早释放的 block；
- `append()`：最后一个 holder 离开时，追加到尾部；
- `remove(block)`：prefix hit 命中一个 free block 时，从链表中间摘除。

这里使用侵入式双向链表，而不是 `OrderedDict`，主要因为 undo。一个 block 从链表中间被摘掉后，
回滚必须把它放回**原来的两个邻居之间**；`prev_free/next_free` 正好记录了这个位置。

### 3.3 `BlockPool`：物理 pool 与 prefix 索引

`BlockPool` 拥有：

```text
blocks:          固定长度的 KvBlock 数组
_free:           空闲 LRU 链表
_hash_to_block:  block_hash -> KvBlock
eviction_count:  被新 owner 覆盖的带 hash block 数
```

它提供的核心操作是：

- `new_blocks(n)`：从 free-list 头部取 n 个 block，必要时驱逐旧 hash；
- `touch(blocks)`：prefix hit 后重新持有命中的 block；
- `free_blocks(blocks)`：降低 refcount，归零时追加到 free-list 尾部；
- `cache_full_blocks(...)`：刚填满的 block 获得内容 hash；
- `reset_hashes()`：清空可寻址内容，但不改变谁正在持有 block。

### 3.4 `KvCacheManager`：以请求为中心的管理器

引擎不会直接操作 `BlockPool`，而是通过 `KvCacheManager`。它额外维护：

```text
_held[rid]      -> 该请求按上下文顺序持有的 block 列表
_n_cached[rid]  -> 该请求已有多少个 full block 登记过 hash
queries         -> 发起 lookup 时当前 context 的 full-block 总数
hits            -> 实际命中多少个 block
```

`_held` 与 `ref_cnt` 的关系是：

- 一个请求的 `_held[rid]` 中每出现一个 block，该 block 就有一份引用；
- 多个请求的 `_held` 可以指向同一个共享 block；
- 当所有 holder 都 `free` 后，`ref_cnt` 才降为 0。

`_n_cached` 是增量 hash 的优化。decode 每次只增加一个 token，如果每一步都从头生成一个
30k-token 上下文的全部 hash，复杂度会变成每 token `O(context)`。因此 manager 只为刚刚
变成 full 的区间生成 hash。

### 3.5 Request 中与 KV 有关的字段

| 字段 | 含义 | 是否在 Agentic turn 间变化 |
|---|---|---|
| `prompt_len` | 最初 prompt 长度，也是共享/私有 block 的分界 | **冻结不变** |
| `generated` | 已生成 token；Agentic 中包含已返回 tool token | 累加 |
| `target_len` | 整条 Request 当前需要达到的 generated 总量 | resume 时增加 |
| `prefilled` | 当前 instance 已经为多少上下文建立 KV | preempt/release 或 `begin_tool_call` 时归零；`_retire` 本身不清 |
| `source_group_id` | 原始 workload prompt 身份 | 不变 |
| `rid` | 一条 response/trajectory 的身份 | 不变 |
| `prefix_hit_tokens` | 累计通过 prefix cache 跳过的 token | 累加 |
| `reprefill_tokens` | abort/preempt 后需要重新 prefill 的上下文量 | 累加 |
| `instance_id` | 最近一次服务它的 instance | 重路由时可能变化 |

一个很重要的区分是：

```text
ctx = prompt_len + generated       # 逻辑上下文
prefilled                          # 当前物理 KV 已覆盖到哪里
```

abort-mode weight update 或 preemption 后，`ctx` 可以保持 10k，但 `prefilled` 被清为 0。
这表示“文本仍然存在，请求没有重头生成；只是旧权重/旧 instance 的 KV 不能直接用，需要重新
prefill”。`pause_mode=in_place` 不执行这一清理，见 §9.5。

---

## 4. Block 的内容身份：lineage hash

### 4.1 为什么 SimRL 不能直接照搬 vLLM 的 token hash？

vLLM 知道真实 token id，因此可以把一个 block 的身份写成类似：

```text
hash(parent_block_hash, block_token_ids)
```

把 parent hash 链进去后，“block j 相同”隐含“从 token 0 到 block j 末尾的整个 prefix 相同”。

SimRL 的 workload 通常只有长度和来源，没有完整 token 序列。它用**来源关系（provenance）**
代替 token 内容。对 block size `B`、block index `j`：

```text
如果 block j 完全位于初始 prompt 内：
    ("p", source_group_id, j)
否则：
    ("r", rid, j)
```

- `"p"` 表示 prompt block，同组的多个 response 可共享；
- `"r"` 表示 response/private block，只属于同一个 `rid`；
- `j` 是上下文中的 block 位置。

### 4.2 为什么 prompt 尾部的半块是 private？

只有 full block 才会登记 hash。设：

```text
block_size = 16
prompt_len = 34
```

则 block 划分是：

```text
block 0: token  0..15   完全在 prompt 内 -> ("p", group, 0)
block 1: token 16..31   完全在 prompt 内 -> ("p", group, 1)
block 2: token 32..47   prompt 只占 32..33，后面会接各 response -> ("r", rid, 2)
```

即使 block 2 的大部分开头来自共享 prompt，只要它跨过 prompt/response 分界，不同 sibling 后续
写入的内容就会不同，所以整个 block 必须私有。

共享 block 数因此是：

```text
shared_blocks = prompt_len // block_size
```

### 4.3 为什么用 `source_group_id`，不用 `group_id`？

`group_id` 是运行期间单调增长的调度身份。workload 较短、循环使用时，同一来源 prompt 会得到
新的运行时 group id，导致本可复用的 prefix 被误判为不同。

`source_group_id` 表示长度/样本来自 workload 的哪一组，更接近“prompt 内容身份”，因此用于
`("p", source_group_id, j)`。

### 4.4 为什么 Agentic 必须冻结 `prompt_len`？

同一个 Agentic trajectory 的首轮输出已经被标成：

```text
("r", rid, j)
```

如果下一轮把“旧 prompt + 旧输出”整体改写成更长的 `prompt_len`，同一个 block j 会被重新分类为：

```text
("p", source_group_id, j)
```

旧 hash 就再也找不到了。正确做法是：

- `prompt_len` 永远是初始 prompt；
- 模型输出和 tool 输出都推进 `generated`；
- 同一个 trajectory 始终复用同一个 `rid`。

这样跨 turn 的私有上下文始终保持 `("r", rid, j)` 身份。

### 4.5 与真实 vLLM 的已知偏差

provenance hash 不知道真实 token。两个不同 prompt 如果恰好共享开头几个完整 token block：

- vLLM 的链式 token hash 可以命中；
- SimRL 因 `source_group_id` 不同而 miss。

因此该近似只会**低估**这类跨 prompt 命中，不会把不同来源误报成相同。在当前 RL workload 中，
不同题目通常从第一个 token 就不同；而当前 simulator 在有 inflight work 的 abort-mode weight
update 中会清 prefix map，所以仓库把它作为已知的二阶偏差记录在
`docs/reference/limitations.md`。

---

## 5. Prefix cache lookup 如何发生

### 5.1 `computed_blocks`：寻找最长连续 prefix

`KvCacheManager.computed_blocks(req)` 的逻辑是：

1. 根据当前 `prompt_len + generated` 生成所有 full-block hash；
2. 从 block 0 开始查 `_hash_to_block`；
3. 遇到第一个 miss 立即停止；
4. 返回连续命中的 block 和覆盖 token 数；
5. 更新 block 粒度的 `queries` / `hits`：`queries` 加当前 context 的全部 full-block 数，
   `hits` 加连续命中数。

“第一个 miss 后停止”不是优化，而是正确性要求。prefix cache 要求整个前缀连续一致，不能出现：

```text
block 0 hit, block 1 miss, block 2 恰好 hash 相同 -> 复用 block 2
```

block 1 已经分叉后，block 2 即使键碰巧存在也不能单独接上。

`peek_hit_tokens(req)` 执行相同查询，但不更新 counter，也不 touch block。router 和 step-time
预测可用它做只读估计；这个返回值本身不代表实际 adoption 一定成功，真正的
`can_allocate + allocate(hit_blocks)` 仍要检查当时容量并改变 occupancy。

### 5.2 为什么“全命中”还要退回最后一个 block？

如果一个请求的整个当前 context 都命中，理论上待 prefill token 是 0。但模型要产生下一个
logit，至少还要执行一次 forward。SimRL 沿用 vLLM 的规则：

> 全命中时交还最后一个命中 block，让至少一个 block 留作计算工作。

例如 `prompt_len=2048, block_size=16`，共有 128 个完整 block。一个 sibling 最多按 127 个
block、2032 token 计为 prefix hit，最后 16 token 仍重算。

对组大小为 8 的 workload，七个后续 sibling 可以复用首个 sibling 的大部分 prompt；
按仓库 `kv.hits / kv.queries` 的精确定义，测试期望约为 0.868。该值的分母不是“实际 walk
到 miss 前的 probe 数”，完整口径见 §5.4。

### 5.3 `_apply_prefix_hit`：命中不等于已经持有

hash lookup 只回答“哪些物理 block 装着正确内容”。要真正使用它们，引擎还要：

1. 确认至少还能容纳后续 1 token；
2. 调用 `allocate(req, n_tokens=0, hit_blocks=...)`；
3. `touch` 命中 block，使 request 成为 holder；
4. 设置 `req.prefilled = hit_tokens`；
5. 累加 `req.prefix_hit_tokens`。

```mermaid
sequenceDiagram
    participant Inst as RolloutInstance
    participant Manager as KvCacheManager
    participant Pool as BlockPool
    participant Req as Request

    Inst->>Manager: computed_blocks(req)
    Manager-->>Inst: hit_blocks, hit_tokens
    Inst->>Manager: can_allocate(req, 1, hit_blocks)
    Inst->>Manager: allocate(req, 0, hit_blocks)
    Manager->>Pool: touch(hit_blocks)
    Pool->>Pool: free-list remove if ref_cnt is 0
    Pool->>Pool: increment ref_cnt
    Inst->>Req: prefilled = hit_tokens
    Inst->>Req: prefix_hit_tokens += hit_tokens
```

之后 prefill 剩余工作自然变成：

```text
need = prompt_len + generated - prefilled
```

所以 prefix hit 不需要另一套 prefill 调度路径；它只是把 `prefilled` 向前推进。

### 5.4 Counter 的单位

`queries` / `hits` 按 **block** 计数，不按 token 计数：

```text
prefix hit rate = hits / queries
```

每次 `computed_blocks` 调用，`queries` 增加当前 context 的**全部 full block 数**，即使实际
hash walk 在第一个 miss 就停止；`hits` 才只统计从 block 0 开始连续命中的数量。全命中交还
最后一块时，`hits` 还会减 1。first-miss 规则限制“能复用什么”，不缩短 metric 的 query
分母，这与仓库用来对齐的 vLLM counter 口径一致。

而 `Request.prefix_hit_tokens` 是 token 数。比较 SimRL 与真实 vLLM metric 时必须确认真实指标的
版本和单位，不应把 block counter 与 token counter 直接相除。

---

## 6. 五条必须记住的不变量

后续所有 allocate/free/undo 都围绕这些不变量展开：

1. **在稳定状态/事件边界上，`ref_cnt == 0` 当且仅当 block 在 free list 中。**
2. **free block 可以仍有 hash；释放不等于 eviction。**
3. **一个 request 的 `_held[rid]` 按上下文 block 顺序排列。**
4. **hash lookup 只复用从 block 0 开始的最长连续命中。**
5. **每个 speculative event 的所有 KV 修改必须能按相反顺序完整恢复。**

前四条描述 KV 状态机，第五条是 SimRL 事件驱动架构额外施加的要求。

---

## 7. 申请 block：`can_allocate` 与 `allocate`

### 7.1 最基本的容量公式

容纳 `n_tokens` 需要的 block 数为：

```text
blocks_for(n_tokens) = ceil(n_tokens / block_size)
```

manager 在一次申请中同时考虑三类 block：

1. request 之前已经持有的 `held`；
2. 此次 prefix lookup 找到、准备 adopt 的 `hit_blocks`；
3. 还要从 free list 新拿的 `fresh blocks`。

代码中的核心量可以写成：

```text
computed = req.prefilled + len(hit_blocks) * block_size
required = blocks_for(computed + n_tokens)
needed = required - blocks_held(req) - len(hit_blocks)
```

其中 `n_tokens` 是“这一步即将计算并写入 KV 的 token”，不是整个上下文长度。

### 7.2 为什么还要计算 `revivable`？

命中的 block 有两种可能：

- `ref_cnt > 0`：正在被其他 sibling 持有，不在 free list；
- `ref_cnt == 0`：虽可命中，但同时还算作一个 free block。

后一种 block 在 `touch` 时会从 free list 摘掉，因此不能既当作 hit 免费获得，又继续算在可分配
free 容量中。manager 计算：

```text
revivable = count(hit block whose ref_cnt == 0)
can_allocate iff needed <= num_free_blocks - revivable
```

这不是给 hit 多收费，而是避免把同一物理 slot 计算两次。

### 7.3 `allocate` 的完整顺序

容量允许后，`allocate(req, n_tokens, hit_blocks)` 执行：

```mermaid
flowchart TD
    Start["记录 held 与 n_cached 的旧状态"]
    Touch["touch 命中 block"]
    Adopt["把 hit_blocks 追加到 held[rid]"]
    Compute["计算仍需多少 fresh block"]
    Take["从 free-list 头部 new_blocks"]
    Append["把 fresh block 追加到 held[rid]"]
    Hash["为本次刚填满的 block 登记 hash"]
    Finish["更新 n_cached[rid]"]

    Start --> Touch --> Adopt --> Compute --> Take --> Append --> Hash --> Finish
```

注意，`allocate` 是“先保留空间”，调用者之后才更新 `generated` 或 `prefilled`。这样 pool 才是
容量的最终裁判，不能出现 token 已经前进、物理 KV 却没有 slot 的状态。

### 7.4 首次 prefill

请求刚进入 instance 时通常有：

```text
generated = 0
prefilled = 0
need = prompt_len
```

引擎先尝试 `_apply_prefix_hit`。若没有命中，则按 token budget 和 chunk cap 选一个 prefill
chunk，再调用：

```text
kv.allocate(req, n_tokens=chunk, hit_blocks=[])
req.prefilled += chunk
```

若一个请求当前完全未开始 prefill，准入按 vLLM waiting queue 语义是 all-or-nothing：队首请求
在当前 admission 条件下放不下时，不让它先占一小部分 block 再永久堵住 pool。已经处于
mid-prefill 的请求例外，因为它已持有 block；不继续推进反而会把 pool 永久钉住。

### 7.5 Decode 时的“边界跳变”

decode 每生成一个 token，通常只做：

```text
allocate(n_tokens=1)
add_tokens(1)
prefilled += 1
```

但物理 block 不是每 token 都增长。设 `block_size=16`：

| 当前已覆盖 token | 再生成 1 token | 是否新增 block |
|---:|---:|---:|
| 33 | 到 34 | 否，仍在第 3 个 block |
| 47 | 到 48 | 否，第 3 个 block 刚填满 |
| 48 | 到 49 | **是**，开始第 4 个 block |

代码用：

```text
grows = (req.prefilled % block_size) == 0
```

判断下一 token 是否跨入新 block。关键顺序是**先申请，再推进 request**：

```mermaid
sequenceDiagram
    participant Inst as RolloutInstance
    participant KV as KvCacheManager
    participant Req as Request

    Inst->>KV: allocate(req, n_tokens=1)
    alt pool grants
        Inst->>Req: add_tokens(version, 1)
        Inst->>Req: prefilled += 1
    else pool refuses
        Inst->>Inst: mark decode blocked
    end
```

### 7.6 为什么 `block_hashes` 允许“向当前状态前面看”？

`allocate` 调用发生在 `generated/prefilled` 更新之前，但它可能让一个 block 在这一步结束时刚好
变成 full。manager 计算：

```text
n_full = floor((computed + n_tokens) / block_size)
```

然后只请求：

```text
block_hashes(req, start=n_cached, stop=n_full)
```

显式 `stop` 有时会超过 `block_hashes` 从“当前、尚未更新的 request”自行推导出的 full-block
数量。这是合法且必要的：调用者明确告诉 lineage，“本次申请成功后这些 block 会填满”。

例如：

```text
block_size = 16
当前 context/prefilled = 15
本次 prefill chunk = 1
```

调用前 request 只显示 15 token，没有 full block；但本次结束后 token 0..15 会形成第一个
full block，所以 `stop=1` 必须提前生成 block 0 的 hash。

这也解释了为什么 hash 必须只依赖 `j`、`source_group_id/rid` 这些稳定身份，而不能依赖
“请求 hash 时的 context 长度”：向前计算的 hash 必须与稍后从完整状态重算完全相同。

### 7.7 增量 hash 登记

申请 block 不代表它立刻可被 prefix cache 命中。只有 block 变成 full 后，才通过
`cache_full_blocks` 登记 hash：

```text
需要登记的范围 = [n_cached, n_full)
```

这一范围化操作让 decode 每步的 hash 工作量为 `O(本步新填满的 block 数)`，而不是
`O(整个 context)`。

---

## 8. 释放、复用与真正的 eviction

### 8.1 `free(req)` 做什么？

manager 的 `free`：

1. 取出并删除 `_held[rid]`；
2. 逆序遍历 held block；
3. 每个 block `ref_cnt -= 1`；
4. 降到 0 的 block 追加到 free-list 尾部；
5. 删除 `_n_cached[rid]`；
6. **不清 hash map**。

为什么逆序释放？`held` 的开头通常是 prompt 的早期 block。逆序释放使后面的 response block
先进入 free list，早期 prompt block 最后进入尾部，从而更晚被 LRU 选中，更利于 prefix reuse。

### 8.2 `free`、`evict`、`reset_hashes` 的区别

| 操作 | refcount/占用 | free list | hash 可寻址性 | 典型场景 |
|---|---|---|---|---|
| `free(req)` | holder 离开，可能降到 0 | 归零后入队 | **保留** | 完成、preempt、Agentic turn 结束 |
| `_maybe_evict(block)` | block 正要交给新 owner | 已从 free list 取出 | **删除旧 hash** | pool 复用旧 slot |
| `reset_hashes()` | 不改变 | 不改变 | **清空 prefix 索引** | 满足触发条件的 abort-mode publish |

因此“请求结束后 blocks_used 变成 0”与“prefix cache 为空”可以同时不成立：占用为 0，但 hash
map 仍能指向所有刚释放的 block。

### 8.3 `new_blocks` 如何触发 LRU eviction

申请 fresh block 时，pool 对每个 slot：

1. 从 free-list 头部 `popleft`；
2. 若 block 有旧 hash，调用 `_maybe_evict`：
   - 从 hash map 删除仍指向该 block 的旧键；
   - 清 block 自身 hash；
   - `eviction_count += 1`；
3. 无论原 block 是否带 hash，都执行 `ref_cnt += 1`，交给新 owner。

```mermaid
stateDiagram-v2
    [*] --> FreeBlank: pool 初始化
    FreeBlank --> Held: new_blocks without old hash
    Held --> FreeCached: 最后一个 holder free
    FreeCached --> Held: prefix hit touch
    FreeCached --> HeldNewContent: LRU new_blocks
    HeldNewContent --> FreeCached: 新内容填满并最终 free
    Held --> FreeBlank: caching 关闭且 free
```

图中的 `FreeCached` 正是“free 但仍可寻址”的核心状态。`HeldNewContent` 之前的
`FreeCached -> HeldNewContent` 转移才是真正 eviction。

### 8.4 同一个 hash 暂时对应多个 block 的边界情况

多个 sibling 可能同时为同一个 prompt block 建立内容。每个物理 block 自身都可以记着相同
hash，但 `_hash_to_block[hash]` 只能指向其中一个 winner。

因此驱逐某 block 时要分两种情况：

- map 当前正指向它：删除 map entry，并记录完整 `hash -> block` 对用于 undo；
- map 已指向另一个 block：只清当前 block 自身 hash，不能删除或恢复别人的 map entry。

这一分支看似细节，却直接决定 undo 会不会凭空制造一个之前不存在的可寻址 prefix。

### 8.5 Prefix caching 关闭时

`enable_prefix_caching=false` 并不关闭 KV 容量模拟：

- block 仍然申请、持有、释放；
- preemption 和 pool pressure 仍存在；
- 只是不记录 hash，`computed_blocks` 永远返回空；
- Agentic 每一轮都需要按当前 context 重新 prefill。

也就是说，prefix caching 是 pool 的一种数据状态，不是另一套内存管理实现。

---

## 9. 引擎在什么时机操作 KV？

下面是 Python `PythonRolloutInstance` 的主要入口；C++ `RolloutInstance` 执行等价流程。

| 引擎动作 | KV 调用 | Request 变化 |
|---|---|---|
| `add_request` | 不立即分配；只检查“空 pool 时是否永远放不下” | 进入 waiting |
| 首次/重新 prefill | `computed_blocks` → `allocate(hit)` → `allocate(chunk)` | `prefilled` 前进 |
| decode 1 token | `allocate(n_tokens=1)` | `generated += 1`, `prefilled += 1` |
| 正常完成 `_retire` | `kv.free` | status=DONE，hash 保留 |
| KV 抢占 `_preempt_one` | `kv.free` | `prefilled=0`，回 waiting 头 |
| router reclaim/cancel | `kv.free` | 可保留 generated，选择本地 requeue 或交回 router |
| abort-mode weight update | 当权重变化且 inventory 有 inflight work 时，`abort_all`：resident `free`，再 `reset_hashes` | `prefilled=0`，不能命中旧权重 KV |
| in-place weight update | 不调用 `abort_all/reset_hashes` | resident 与 hash 保留，继续生成 |
| 只读路由/forecast | `peek_hit_tokens`、`blocks_used` | 不修改 pool/counter |

### 9.1 为什么 decode 优先于新 prefill？

每个 engine iteration 先服务 running 请求的 decode，再把剩余 token budget 给 waiting prefill。
如果反过来，新 admission 会先占走 decode 马上需要的 block，导致刚准入又立刻 preempt，并在
一个 block 的进度上振荡。

decode-first 的效果是：pool 满时先停止新 admission，保护已经在跑的 batch。

### 9.2 何时判定 KV deadlock？

pool 没有 free block 不一定立刻 deadlock：

- 某些 running request 仍在当前 block 中间，可以继续生成 token；
- 只有处在 block 边界、确实向 pool 申请新 block 而被拒绝的 request 才是 blocked。

引擎根据真实的 allocate 结果设置 `_last_decode_blocked`。如果 waiting prefill 也无法推进，
或多个 running 无法获得下一 block，才通过 preemption 释放空间。

### 9.3 Preemption

`_preempt_one` 的语义是：

```text
从 running 删除 victim
status = PREEMPTED
reprefill_tokens += ctx
kv.free(victim)        # hash 保留
prefilled = 0
插回 waiting 头部
```

generated token 不丢。恢复时它会重新查询 prefix：

- block 尚未被新 owner 覆盖：可命中自己的旧 `("r", rid, j)`；
- block 已在压力下被 LRU 驱逐：相应后缀需要重新 prefill。

引擎默认保护最早 dispatch 的 request，不把它当 victim，避免总是驱逐最接近完成的请求而活锁。

### 9.4 Cross-instance reclaim

本地 preempt 后，request 通常先在同一 instance 的 waiting 头重试。只有显式配置了
`max_waiting_after_preempt`，且 waiting 深度超过该阈值时，router 才：

```text
cancel(victim, keep_tokens=True, requeue=False)
-> 保留 generated，释放本地 KV
-> 交回全局 router
-> 可能放到另一 instance
```

若仍回原 instance，只要旧 block 尚未被覆盖就可能 hit；若转到另一 instance，原 pool 的私有
hash 对新 instance 不可见，通常需要重新 prefill。该配置为 `None` 时不发生这类
cross-instance reclaim。

### 9.5 Weight update：abort 与 in-place 是两种不同策略

在 **abort 模式**中，旧 KV 张量由旧模型权重产生。即使 token 序列完全相同，更新权重后也
不能把旧 K/V 与新模型 decode 混用。当前 simulator 在 `weights_changed`、
`pause_mode == "abort"` 且 inventory 中仍有 inflight work 三个条件同时满足时，执行两个
独立动作：

1. `free` 所有请求的 block，并把 `prefilled` 归零；
2. `reset_hashes` 清空 prefix address map。

请求保留 `generated` 和分段版本信息，随后重新 prefill 累积上下文。第一批 request 重建 hash
后，同一新权重版本下的 sibling 仍可再次共享；但不能命中 weight update 之前的旧内容。

这与 Agentic turn 边界形成关键对照：

```text
abort-mode weight update:  free + reset_hashes
Agentic turn boundary:      free + keep hashes
```

`pause_mode=in_place` 则是另一种系统语义：publish 后不调用 `abort_all`，resident 请求、held
block 和 prefix hash 都保留，request 可以跨版本继续生成。SimRL 按 policy 的 pause mode
建模这两种行为，因此不能把“任何 weight update 都清 cache”当作普遍规则。

实现上还有一个需要按事实理解的边界：即使权重变化且 pause mode 为 abort，如果
`inventory.inflight` 为空，也不会进入 `abort_all`，因此 pool 中已 free 但仍可寻址的 hash
不会在该次 publish 被主动清除。

---

## 10. KV 容量从哪里来？

运行时的 `rollout.kv_blocks` 是每个 instance 的 pool 大小，也是 `kv_cache_usage` 的分母。
默认值 100000 只是 placeholder；如果要与真实系统比较，应通过 KV sizing 得到容量。

真实 KV page 的字节数大体取决于：

```text
2 (K 和 V)
× block_size
× KV heads
× head_dim
× dtype bytes
× layers
```

SimRL 提供两类容量来源：

- **probe**：启动真实 vLLM，让它报告在指定 GPU、TP、memory utilization、max model length 等
  条件下实际分配的 KV capacity，并缓存结果；
- **arithmetic**：根据模型配置、权重占用和预算做静态估算，适合无 GPU 环境，但对 hybrid/MoE
  及启动时临时内存不如 probe 可靠。

一旦换算为 `kv_blocks`，运行期 pool 只处理整数 block，不再关心每个 block 的字节数。

### 10.1 永远放不下的请求

`add_request` 会先检查：

```text
blocks_for(prompt_len + target_len) > kv_blocks
```

若成立，即使 pool 完全为空，该请求也不可能跑完。引擎直接抛错，而不是让它永远排队。

### 10.2 Decode segment 的 closed-form KV exhaustion

为加速长 decode，实例可以一次推进多个 decode step，但必须提前知道何时会撞上 KV 上限。
`_kv_exhaustion_steps` 利用 block 增长的周期性：

- 每隔 `block_size` 步，每个 running request 恰好多占一个 block；
- 一个周期内，谁先跨边界只由 `prefilled % block_size` 决定；
- 因而只需检查 `block_size` 个 phase，不必逐 token 搜索。

这里的初始占用必须读取真实 `blocks_used()`，不能把每个 request 的
`blocks_for(prefilled)` 相加。后者会把 sibling 共享 prompt 重复计数，误判 pool 已满并造成
不必要 preemption。

---

## 11. 为什么 KV 操作需要 Undo？

### 11.1 SimRL 的 speculative event

多个 rollout instance、training deadline 和 Agent tool return 共用全局事件队列。为了找出
“谁最先发生”，每个 instance 会先实际推进到自己的下一个事件：

- request、时钟和 KV pool 已经发生变化；
- 但这个事件尚未被全局 simulator 接受；
- 若另一个 component 的事件更早，当前推进必须撤销。

因此一次 rollout event 的生命周期是：

```mermaid
flowchart LR
    Open["open log"]
    Mutate["推进事件\n修改 request 与 KV"]
    Decide{"全局事件排序"}
    Commit["commit\n丢弃 journal"]
    Rollback["rollback\n逆序 restore"]

    Open --> Mutate --> Decide
    Decide -->|事件被接受| Commit
    Decide -->|推测失效| Rollback
```

这里的“speculate”不是只计算一个预测值；rollout instance 真正执行了 prefill/decode/free 等
操作，只是同时记录了足够的反向操作。

### 11.2 一个事件开始时记录什么？

Python `_open_log` 先记录：

- `t_local`、preemption 计数、decode-blocked 标记；
- waiting/running 列表的浅拷贝；
- completed 和 step stats 的旧长度；
- 所有 resident request 的可变字段；
- request segments 的旧长度与尾 segment token 数。

随后各子系统在被修改时自己向同一个 `UndoLog` 登记。KV 不需要复制整个 pool，只记录本事件
触碰的 block、map key 和 list link。

### 11.3 KV journal 记录哪些东西？

| 变化 | Python undo entry/技术 | 回滚效果 |
|---|---|---|
| `ref_cnt += 1` | `_RefIncremented` | `ref_cnt -= 1` |
| `ref_cnt -= 1` | `_RefDecremented` | `ref_cnt += 1` |
| free-list 中间摘除 | `_Unlinked` | 放回原邻居之间 |
| free-list 尾部追加 | `_Appended` | 从链表摘掉 |
| block 获得 hash | `_HashAssigned` | 清 block hash |
| 带 hash block 被驱逐 | `_HashMapEntry` / `_HashCleared` | 按驱逐前 map 归属恢复 |
| hash map 写入/覆盖 | `MappingKeysChanged` | 删除新键或恢复 displaced value |
| held 与 n_cached | `_HeldBlocks` | 恢复该 rid 的旧列表与计数 |
| prefix counter | attribute snapshot | 恢复 `queries/hits` |
| `reset_hashes` | `_HashMapRestore` + `_CachedCounts` | 恢复 map、block hash 和计数 |

### 11.4 为什么必须 newest-first 回滚？

一个事件可能按如下顺序改变同一 block：

```text
从 free list 取出
-> 驱逐旧 hash
-> ref_cnt + 1
-> 写入新 hash
```

正确回滚必须反过来：

```text
清新 hash
-> ref_cnt - 1
-> 恢复旧 hash
-> 放回 free list 原位置
```

`UndoLog.rollback()` 因此逆序执行 entry。正序“恢复旧值”会在 block 仍持有新 hash 时发生冲突，
也可能让 free-list 和 refcount 暂时处于不可能状态。

### 11.5 `record_once` 为什么只保留第一次 capture？

一个事件内同一 request 或 counter 可能被多次修改。真正要恢复的是**事件开始前**的值，不是
中间值。因此相同 journal key 第一次出现时 capture，后续重复修改不再覆盖它。

但 refcount 这类可叠加操作不是 snapshot，而是一增一减的独立 inverse，每次变化都要记录。

### 11.6 Hash map undo 的两个经典陷阱

**陷阱一：只记“新增了哪些 key”。**

若本事件把已有 `hash -> block A` 改成 `hash -> block B`，rollback 不能简单 pop；必须恢复 A。
`MappingKeysChanged.note(key)` 在写入前记录 displaced value。

**陷阱二：驱逐时无条件恢复 `hash -> 当前 block`。**

在 sibling 竞争场景中，当前 block 自身可能还带 hash，但 map 已指向另一个 winner。驱逐它时
本来没有删除 map pair，rollback 也只能恢复 block 自身 hash，不能凭空把 map 改指回来。

`tests/test_undo_full_state.py` 专门验证：

- undo 不会制造此前不存在的可寻址 hash；
- undo 不会删掉仍由 live block 持有的 hash；
- free-list 顺序、refcount、held、counter 等全状态逐事件 round-trip。

### 11.7 Commit 与 rollback

- `commit_last_event()`：清掉 log，不恢复任何值；当前 pool 状态正式生效；
- `undo_last_event()`：newest-first restore，然后清掉 log；
- 空 log 重复 rollback 会报错，避免旧 journal 二次写回活状态。

`advance_to` 用于实例时钟对齐，是明确的 committed advance，不留下待决定 speculation。

---

## 12. Undo 的作用域：单实例、全 fleet 与不可回滚边界

### 12.1 普通 completion

最早发生的 instance event 被 commit。若它没有产生可重新 dispatch 的工作，其他 instance 的
speculation 可以保持，不必全体 rollback。

### 12.2 Rollout fleet broadcast undo

当 router/fleet 的输入发生变化时，其他 instance 先前基于旧 batch 推出的“下一个事件”已经
失效。`_rollback_rollout_fleet_and_align` 会：

1. 对每个有 speculation 的 rollout component 调用 rollback；
2. 清全局 event queue；
3. 把各 instance 对齐到共同时间。

它不做重新 seed：清空后的队列由调用方用 `_seed_events` 重建，或者循环直接离开
（训练 deadline 的 `return` / 取到批次的 `break`）。

典型触发包括：

- 一个完成事件产生可 dispatch 请求；
- Agent tool call 真正返回并重新进入 router；
- training deadline 到达；
- simulator 发现 batch 已值得提交给 trainer。

### 12.3 Targeted undo：park 只影响 AgentProxy

Agentic 请求刚 park 时没有回 router，只是 AgentProxy 多了一个 absolute fire time。因此：

- rollout instance 的已有 speculation 不会因 park 而失效；
- 只需要让 AgentProxy 丢掉旧的“最近 tool return”指针并重新扫描 pending。

这是 targeted invalidation，而非 fleet broadcast。AgentProxy 的 speculate 本身不修改状态，
所以它的 rollback 只是清一个指针，不涉及 KV journal。

### 12.4 Cross-instance reclaim 的提交边界

跨 instance preemption/reclaim 的时序是：

1. owning instance 先完成 preempt event，其中 `kv.free(victim)` 已记入自己的 journal；
2. simulator **commit owning event**；
3. rollback 其他 instance 的过期 speculation；
4. router 从拥堵 instance `cancel(..., requeue=False)` 并重新入队。

第 2 步后，victim 在原 instance 的 free 已正式生效，后续 router cancel/reclaim 属于 committed
路径，不会被 fleet rollback 撤销。

### 12.5 Publish/weight update 的提交边界

training deadline 到达时，simulator 先让 rollout fleet rollback/align，并清掉 AgentProxy
的 speculative 指针（不改变其 pending trajectory，也不碰 KV），再进入已提交的 publish。
若权重确实变化、policy 选择 abort mode，且 inventory 仍有 inflight work，publish 中执行：

```text
free all requests + reset_hashes
```

不会再被之前的 rollout speculation 撤销。

单元测试可以手工 `_open_log()` 后调用 `abort_all()` 来验证它本身是可 journal 的；这说明
KV mutator 支持 undo，不表示生产 publish 会把 weight update 当作未决定事件。
`pause_mode=in_place` 的 publish 不执行上述 `abort_all/reset_hashes`。

---

## 13. Python 与 C++ 后端如何保持一致

两套实现使用相同的：

- lineage hash；
- full-block 规则和 full-hit 退一块；
- held/refcount/free-list 状态机；
- allocate/can_allocate/free/reset；
- LRU eviction；
- event speculation、commit 和 rollback 语义。

主要实现差异在 journal 的存储优化：

| 操作 | Python | C++ |
|---|---|---|
| allocate 前的 held | `_HeldBlocks` 捕获该 rid 的完整旧列表 | `HeldBlocksTruncate` 只记旧长度 |
| free 前的 held | `record_once` 捕获旧列表 | 每次 `record_lazy` 完整捕获 |
| undo entry 表示 | Python 小对象/attribute tuple | `std::variant<UndoEntry...>` |
| journal key | Python tuple | `JournalKey(owner, part, rid)` |
| 深状态调试 | 测试直接读 Python 内部结构 | bindings 的 `debug_kv_state()` |

C++ allocate 只会向 held 尾部 append，因此旧长度足以回滚；free 会删掉整条 held，必须完整保存。
如果一次事件先 allocate 再 free，newest-first rollback 会先恢复 free 前的完整列表，再由较早的
truncate entry 截回事件开始长度。

代表性验证包括：

- `tests/test_engine_cpp_instance.py`：Python/C++ event-by-event 行为；
- `tests/test_engine_cpp_undo_invisible.py`：C++ undo 后重放与 reference 的 block 级状态一致；
- `tests/test_undo_full_state.py`：Python 全 pool 状态逐事件恢复；
- `examples/analysis/diff_backends.py`：多场景 telemetry 对比。

---

## 14. 未加入 Agentic 时：一条普通请求的完整 KV 生命周期

先看最简单的单轮路径。一个普通 request 从创建到完成只经过一次 instance residency：

```mermaid
flowchart TD
    Stage["创建 Request\nprompt_len + target_len"]
    Route["Router 选择 instance"]
    Wait["add_request 进入 waiting"]
    Lookup["prefilled 为 0\n查询 prefix"]
    Prefill["申请 block 并 prefill"]
    Decode["逐 token decode\n跨边界时申请新 block"]
    Retire["达到 target_len"]
    Free["kv.free\n占用归还，hash 保留"]
    Complete["进入完成/训练策略流程"]

    Stage --> Route --> Wait --> Lookup --> Prefill --> Decode
    Decode --> Decode
    Decode --> Retire --> Free --> Complete
```

在没有 preempt、abort 的情况下：

- `prompt_len`、`source_group_id` 和 `rid` 全程不变；
- `generated` 从 0 增长到 `target_len`；
- `prefilled` 从 prefix hit 覆盖长度增长到 `prompt_len + generated`；
- 完成时 `_retire` 释放 held block；
- request 不再回到 rollout engine，因此自己留下的 private hash 通常只对诊断、重复 workload
  或后续同 rid 场景有意义；
- 同组后来的 sibling 仍能利用共享 `"p"` block。

### 14.1 同组 sibling 的共享例子

假设：

```text
block_size = 16
prompt_len = 150
group_size = 8
```

完整共享 prompt block 数是：

```text
150 // 16 = 9 blocks = 144 tokens
```

prompt 的最后 6 token 位于跨越 prompt/response 分界的私有 block。第一个 sibling 建立共享
hash；其余 sibling 最多跳过 144-token prefix，但 full-hit 规则和尾块布局会保留必要计算。
物理 occupancy 不是 `8 × ceil(150/16)`：共享的前 9 块只计一次，各 sibling 再持有自己的
私有尾块。

---

## 15. Agentic 为系统增加了什么？

Agentic 没有发明第二套 KV manager。它复用同一个 `Request`、同一个 pool API，只是在一条
trajectory 中多次经历：

```text
rollout -> free -> tool wait -> router -> prefix lookup -> rollout
```

新增的主要对象是：

| 对象 | 作用 |
|---|---|
| `AgenticTrajectory` | workload 中的静态计划：首轮生成和后续 tool turn |
| `Trajectory` | 运行期容器：一个 Request + 尚未执行的 turn + 当前 tool wait |
| `PendingToolCall` | tool 返回的绝对时间、tool token 数和下一轮生成预算 |
| `AgentProxy` | 管理所有 parked trajectory，并向全局事件队列贡献最近的 tool-return event |

最重要的设计选择是：

> 多轮 trajectory 从头到尾只有一个 `Request` 和一个 `rid`，不是每轮新建 Request。

这使旧 response block 的 `"r", rid, j` 身份在后续 turn 仍然稳定。

### 15.1 Agentic workload 如何描述 turn？

一条计划由：

```text
first_gen_len
turns = [
    (tool_tokens, tool_latency, next_gen_len),
    ...
]
```

组成。tool token 会加入上下文，tool latency 只推进模拟时间，不占 GPU KV。

`clip_agentic_trajectory` 按逐 turn context budget 截断：

1. 先限制首轮生成；
2. 每次先把 tool token 加入 context；
3. 若剩余 budget 连 1 个生成 token 都放不下，就结束 trajectory；
4. 否则裁剪下一轮生成长度。

因此被裁掉后没有 pending turn 的 trajectory 会自然退化成单轮请求。

---

## 16. Agentic park/resume 的 KV 全链路

### 16.1 第一轮与普通请求相同

首轮进入 router、prefix lookup、prefill 和 decode 的流程没有区别。初始：

```text
target_len = first_gen_len
generated = 0
prefilled = 0
```

### 16.2 Turn 完成：先 `_retire`，再 park

当第一轮达到当前 `target_len`：

1. instance 的 `_retire` 调用 `kv.free(req)`；
2. held block 的引用释放，hash 保留；
3. request 暂时被标为 DONE 并作为 completion 交给 simulator；
4. simulator 发现 `Trajectory.has_next_turn`；
5. `begin_tool_call` 把它转换为 parked 状态。

`begin_tool_call` 做：

```text
status = WAITING
complete_time = None
prefilled = 0
tool_wait = PendingToolCall(
    fire_time = now + tool_latency,
    tool_tokens = ...,
    next_gen_len = ...,
)
```

这里 `prefilled = 0` 是 load-bearing。若忘记清零，下一次 `_apply_prefix_hit` 会因
`req.prefilled > 0` 直接返回，跨 turn cache 复用静默失效。

### 16.3 Tool wait 期间不占 KV

park 后：

- request 仍属于 simulator 的 inflight inventory；
- 但它不在任何 instance 的 waiting/running；
- `_retire` 已经释放全部 block，所以 tool latency 期间 `blocks_used` 不包含它；
- 旧 hash 在之前的 instance 上仍可寻址，除非期间发生 reset 或 eviction；
- AgentProxy 只保存一个绝对 `fire_time`，不模拟 tool 服务自己的 KV。

因此 Agentic 的 KV occupancy 时间线往往是多峰，而不是一条请求从开始到结束始终常驻。

### 16.4 Tool 返回：上下文长度瞬间跳变

AgentProxy 的事件到时后，`Trajectory.resume()` 执行：

```text
generated += tool_tokens
target_len += tool_tokens + next_gen_len
tool_wait = None
```

注意：

- tool token 直接进入逻辑 context，但不是 rollout engine decode 出来的；
- `prompt_len` 不变；
- `generated` 一次跳过 `tool_tokens`；
- `target_len` 同时扩展，使 `remaining = target_len - generated` 恰好等于下一轮生成预算。

随后 request 重新进入 router，而不是直接塞回原 instance。

### 16.5 Resume 为什么会先 prefix hit，再补 tool 段？

request 此时：

```text
ctx = prompt_len + generated       # 已包含 tool token
prefilled = 0                      # 当前没有持有 KV
```

新 instance 的第一步会：

1. `computed_blocks` 查找从 block 0 开始的旧上下文；
2. 命中此前完整的 prompt/response block；
3. `touch` 并 adopt 命中 block；
4. 对“旧 turn 尾部 + 新 tool token”形成的未命中区间重新 prefill；
5. 再开始下一轮 decode。

这就是 Agentic 的“上下文跳变申请”：逻辑长度先因 tool token 瞬间增长，物理 KV 在下一次
engine prefill 中按 block 边界补齐。

```mermaid
sequenceDiagram
    participant InstA as PreviousInstance
    participant Sim as Simulator
    participant Proxy as AgentProxy
    participant Router as Router
    participant InstB as SelectedInstance

    InstA->>InstA: retire and kv.free, keep hashes
    InstA-->>Sim: REQUEST_COMPLETE
    Sim->>Proxy: begin_tool_call and accept
    Note over Proxy: tool wait, no KV held
    Proxy-->>Sim: AGENT_PROXY event at fire_time
    Sim->>Proxy: commit and resume
    Proxy->>Proxy: generated += tool_tokens
    Proxy->>Proxy: target_len += tool_tokens + next_gen_len
    Sim->>Router: enqueue same Request
    Router->>InstB: add_request
    InstB->>InstB: lookup prefix, touch hits, prefill miss
    InstB->>InstB: decode next turn
```

---

## 17. Agentic 数值推演：32 / 40 / 8 / 30

使用计划中的具体例子：

```text
block_size = 16
prompt_len = 32
first_gen_len = 40
tool_tokens = 8
next_gen_len = 30
```

### 17.1 Turn 1 开始

```text
generated = 0
target_len = 40
ctx = 32
```

初始 prompt 的两个完整 block：

```text
j=0: token  0..15 -> ("p", source_group_id, 0)
j=1: token 16..31 -> ("p", source_group_id, 1)
```

### 17.2 Turn 1 生成完成

生成 40 token 后：

```text
generated = 40
ctx = 32 + 40 = 72
物理占用 = ceil(72 / 16) = 5 blocks
完整 block = floor(72 / 16) = 4 blocks
```

布局是：

| block | token 范围 | 身份 | 是否 full/hashable |
|---:|---|---|---|
| 0 | 0..15 | `("p", gid, 0)` | 是 |
| 1 | 16..31 | `("p", gid, 1)` | 是 |
| 2 | 32..47 | `("r", rid, 2)` | 是 |
| 3 | 48..63 | `("r", rid, 3)` | 是 |
| 4 | 64..71 已使用 | 私有尾块 | 否 |

turn 结束 `_retire` 后：

```text
blocks_used = 0
block 0..3 的 hash 仍可查
block 4 回到 free list，但没有 full-block hash
prefilled 随后由 begin_tool_call 清为 0
```

### 17.3 Tool 返回后的逻辑跳变

tool 返回 8 token：

```text
generated = 40 + 8 = 48
target_len = 40 + 8 + 30 = 78
remaining = 78 - 48 = 30
ctx = 32 + 48 = 80
```

80 token 恰好是 5 个完整 block。prefix lookup 查 j=0..4：

- j=0..3 命中 turn 1 留下的 hash，共 64 token；
- j=4 没有 hash，因为 turn 1 结束时它只填了 8 token；
- lookup 在 j=4 首次 miss 后停止。

### 17.4 Resume prefill 的实际申请

第一步 adopt 4 个 hit block：

```text
prefilled: 0 -> 64
held:      0 -> 4 blocks
```

剩余：

```text
need = ctx - prefilled = 80 - 64 = 16 tokens
```

引擎申请 1 个 fresh block，对 token 64..79 重新 prefill。这个 chunk 包含：

- turn 1 最后 8 个模型输出 token；
- 新注入的 8 个 tool token。

完成后 j=4 获得稳定的 `("r", rid, 4)` hash。然后再 decode 30 个下一轮 token。

这个例子说明：tool token 的注入不是“凭空拥有 GPU KV”。它只先改变逻辑上下文；下一轮
prefill 会利用旧 full block 的命中，并对跨边界的尾部/tool 区间补算 KV。

### 17.5 如果没有 prefix caching

同样的 resume 状态下，`computed_blocks` 返回 0：

```text
prefilled = 0
need = 80
```

整个 80-token context 都要重新 prefill。多轮越多，关闭 prefix caching 的额外代价越明显。

---

## 18. Agentic 的路由、weight sync 与异常路径

### 18.1 Trajectory sticky

router 默认 `enable_trajectory_sticky=True`。一个已经 placement 过的 request 会优先回到
`req.instance_id` 指向的旧 instance，因为自己的 private prefix hash 只存在那里。

这是 soft pin：

- 旧 instance 仍符合 gate/策略条件时，只在它上面选；
- 旧 instance 不可用时，候选集退回其他 instance，不会为了 cache 永久阻塞。

若 resume 落到别的 instance：

- 原 instance 的 `"r", rid, j` 不可见；
- 新 instance 可能碰巧有同组 `"p"` prompt block；
- 私有 turn 输出通常需要重算；
- `num_reroutes` 与 `n_cross_instance_reroutes` 记录迁移。

### 18.2 Group sticky 与 trajectory sticky 的区别

- **group sticky**：让同一个 prompt 的多个 sibling 尽量落在同一 instance，提升 `"p"` 命中；
- **trajectory sticky**：让同一个 rid 的 resume 回原 instance，提升 `"r"` 命中。

首次 placement 时 `req.instance_id is None`，trajectory sticky 不起作用，可以再由 group sticky
或 routing strategy 决定；resume 时 trajectory sticky 更具体，优先级更高。

### 18.3 Tool wait 期间发生 weight update

parked request 不驻留在任何 rollout instance，因此：

- `abort_all` 返回的“实际被中断请求”不包含它；
- policy 的 `on_interrupt` 不应把它算作被 abort；
- tool call 自身继续按原 `fire_time` 运行。

但若该 publish 路径对 fleet 执行 `abort_all/reset_hashes`，之前 instance 上为该 trajectory
保留的 prefix 索引也会被清理。tool 返回后它仍保留文本和 generated，只是需要在新权重下
重新 prefill，不能复用旧权重产生的 KV。

所以应区分：

```text
请求是否被 rollout abort：parked request 否
旧权重 KV 是否还能 prefix hit：
  - abort-mode publish 实际执行 reset_hashes 后：否
  - in_place 或未触发 reset_hashes：map 可保留，仍可能命中旧 hash
```

### 18.4 Parked trajectory 被 drop

parked request 已经不持有 KV，但还在 AgentProxy 的 pending 表中。drop 必须同时：

- 从 inventory 的 trajectory map 移除；
- `agent_proxy.discard(rid)`，取消未来 tool-return event；
- 清理 router/instance 中可能存在的引用。

否则 tool 到时后会把一个已经 DROPPED 的 request 重新交回 router，形成“请求复活”。

### 18.5 最后一轮完成

当 `pending_turns` 为空，`_park_for_tool_call` 返回 false。request 不再进入 AgentProxy，而是按
普通 completion 进入 group ready、policy consume/drop 和 training 流程。KV 已由 `_retire`
释放。

---

## 19. 加入 Agentic 前后，KV 模拟有什么区别？

先说最重要的结论：

> Agentic 没有改变底层 block pool API；它改变的是同一个 Request 进入、离开和再次进入
> rollout instance 的次数，以及每次再进入时的逻辑 context。

| 维度 | 非 Agentic 单轮 | Agentic 多轮 |
|---|---|---|
| Request 身份 | 一次生成一个 rid | 整条 trajectory 复用同一 rid |
| `prompt_len` | 固定 | 固定，绝不能扩成累计上下文 |
| `generated` | 仅模型 decode 累加 | 模型 token + tool token 累加 |
| instance residency | 通常一次 | 每个生成 turn 一次 |
| KV 占用时间线 | 一次 prefill/decode 峰值 | 多峰；tool wait 期间为 0 |
| prefix lookup | 初次 admission、preempt/abort 后 | 上述全部 + 每次 tool resume |
| 私有 prefix 复用 | 主要用于 preempt/continued context | 正常跨 turn 路径，依赖同 rid |
| 路由 | 主要是首次 placement | 每次 resume 都重新 dispatch |
| sticky 目标 | group prompt sharing | group sharing + trajectory private sharing |
| abort-mode weight update | resident 请求 abort 并 reset | parked 不算 interrupted，但 fleet reset 会清旧 hash |
| in-place weight update | resident 与 hash 保留 | parked tool wait 继续，hash 也不因 publish 被清 |
| prefix caching 关闭 | 一次完整 prefill | 每个 turn 都对累计 context 完整 prefill |
| undo | rollout event 的 KV 改动可逆 | 相同；另有无 KV 状态的 AgentProxy speculation |

### 19.1 占用曲线

非 Agentic：

```text
blocks
  ^
  |       / decode growth
  |  ____/
  | /
  +--------------------> time
    prefill       free
```

Agentic：

```text
blocks
  ^
  |   turn1        turn2          turn3
  |  /----\       /-----\        /-----\
  | /      \_____/       \______/       \__
  +------------------------------------------> time
           tool wait     tool wait
```

图中 tool wait 的 0 占用不代表缓存内容已不可寻址；free block 的 hash 可能仍在，直到 eviction
或 abort-mode weight reset。

### 19.2 计算量

即使总 token 数相同，Agentic 也不等价于一次长 decode：

- 每个 turn 都可能重新做 prefix lookup；
- 非 full 的 turn 尾 block 与新 tool token 组成的区间要重新 prefill；
- 跨 instance 或 abort-mode weight reset 会扩大 reprefill；
- tool latency 会拉长端到端时间，但不占 rollout KV；
- 多次 release 使其他请求在工具等待期间可以使用这些 block。

因此比较“加 Agent 前后”时，应至少保持：

- 相同 `block_size`、`kv_blocks`、prefix-caching 配置；
- 对齐总模型生成 token 与 tool token 的统计口径；
- 对齐 prompt group/source identity；
- 明确 trajectory/group sticky 是否开启；
- 分别报告 prefix hit、prefill token、peak KV、preemption、cross-instance reroute 和模拟时间。

### 19.3 常见错误理解

**错误一：Agentic 下一轮是一个新 Request。**

这会换 rid，使上一轮的 private `"r"` block 全部不可命中。

**错误二：把旧输出和 tool token 都并入新的 `prompt_len`。**

这会把旧 private block 重分类成 shared prompt block，破坏 lineage 稳定性。

**错误三：tool wait 期间仍把整条 context 算作 KV resident。**

当前实现 turn 结束已 `_retire/free`，等待期间不占 pool。

**错误四：free 后认为 prefix 一定消失。**

free 只归还 ownership；hash 在 slot 被新 owner 复用前仍可命中。

**错误五：prefix hit 意味着后续没有计算。**

全命中会交还最后一个 block；Agentic tool 段和未满尾块也需要补 prefill。

---

## 20. Rollout 成本模型与 KV 状态机的边界

当前工作区的 `prefill_attention: fold|work` 会改变 prefill step 的**时间定价**：

- `fold` 用聚合后的 extent 近似；
- `work` 使用 chunk 与已有 prefix 对应的实际 attention work。

它读取 prefix hit 后的 `req.prefilled`、`prefill_work` 和 request 数，因此长 prefix 命中会影响
估算的 wall time。但它**不改变**：

- block 是否命中；
- allocate/free/evict 的结果；
- `blocks_used`；
- KV capacity；
- preemption 的物理判定。

在相同调度轨迹下，切换 prefill attention pricing 应改变时间而不改变 KV 状态机。若
`kv_cache_usage` 因纯定价模式直接变化，需要检查是否是时间变化进一步改变了全局事件交错，
而不是 pool 算法本身改变。

---

## 21. 如何观测和验证 KV 行为

### 21.1 常用观测量

| 指标/字段 | 含义 |
|---|---|
| `kv_cache_usage` | 当前 held block / pool capacity |
| `prefix_hit_tokens` | 某 request 累计跳过的 prefix token |
| `n_prefill_hit` | 一个 rollout step 命中的 token |
| `n_prefill_computed` | 一个 rollout step 实际 prefill 的 token |
| `reprefill_tokens` | preempt/abort 后需要重建 KV 的 context |
| `num_preemptions` | KV 压力导致的实例内抢占次数 |
| `num_reroutes` | request 再次被 router placement 的次数 |
| `n_cross_instance_reroutes` | 重新 placement 到不同 instance 的次数 |
| `kv.queries/hits` | block 粒度 prefix lookup 计数 |
| `pool.eviction_count` | 带 hash slot 被新内容覆盖的次数 |

只看 occupancy 不足以证明 KV 正确。两个实现即使 `blocks_used` 一样，也可能在：

- free-list 顺序；
- hash map 指向；
- refcount；
- held 列表；
- prefix counters；

上已经分叉，并在很久以后表现为不同 hit 或 eviction。

### 21.2 代表性测试

| 测试 | 覆盖内容 |
|---|---|
| `tests/test_kv_pool.py` | block、free list、lineage、部分块、首 miss、LRU、manager 单元行为 |
| `tests/test_kv_instance.py` | instance 集成、prefix reuse、occupancy、abort/cancel、undo |
| `tests/test_kv_scenarios.py` | 组内共享、continued context、Agentic turn、reset、LRU 压力 |
| `tests/test_agentic_simulator.py` | 多轮 park/resume、总 token、Python/C++ 一致性 |
| `tests/test_undo_full_state.py` | Python pool 全状态逐事件 undo |
| `tests/test_engine_cpp_undo_invisible.py` | C++ undo 后 replay 不可见 |
| `tests/test_engine_cpp_instance.py` | Python/C++ event-level parity |
| `tests/test_kv_cache.py` | 从模型/GPU 预算换算 KV block 容量 |
| `tests/test_prefix_probe.py` | 真实 vLLM prefix metric 探针 |

### 21.3 四个建议的手工排错问题

1. **占用不对**：检查 `_held[rid]`、`ref_cnt` 与 free-list 是否一致；
2. **命中率不对**：检查 `source_group_id/rid`、full block 边界和第一个 miss；
3. **undo 后才分叉**：比较 free-list 顺序、hash map displaced value 和 held/n_cached；
4. **Agentic 第二轮全 miss**：检查 `prompt_len` 是否被修改、`prefilled` 是否在 park 时清零、
   resume 是否回到原 instance，以及期间是否发生 reset/eviction。

---

## 22. 已知不建模或近似的部分

1. 不保存 token id 或真实 K/V，因此 lineage 使用 provenance，可能低估不同 prompt 的共同前缀。
2. instance 之间不共享 cache；没有 disaggregated/shared prefix-cache 服务。
3. 不模拟 GPU allocator 的字节级碎片，只模拟固定 block slot。仓库有独立 fragmentation probe，
   但其结论不等于所有模型/引擎版本都无碎片影响。
4. KV capacity 若未 probe/sizing，默认 placeholder 不具有真实硬件可比性。
5. prefix hit 的 block 状态机与 prefill latency 定价是两层模型；后者仍把复杂 mixed batch
   约化为成本模型支持的形状。
6. AgentProxy 模拟 tool latency 和返回 token 数，不模拟 tool 服务本身的显存/cache。
7. `pause_mode=in_place` 按目标系统语义保留跨版本 resident KV；它与 abort mode 的
   “free + reset + reprefill”是两种显式建模选择，不能混用结论。
8. 当前 abort publish 仅在 inventory 有 inflight work 时调用 `abort_all/reset_hashes`；
   无 inflight 时，pool 中 free-but-addressable 的旧 hash 不会被该次 publish 主动清除。

---

## 23. 核心文件索引

### KV 数据结构

- `srl/component/rollout/engine/kv/block.py`
- `srl/component/rollout/engine/kv/free_list.py`
- `srl/component/rollout/engine/kv/pool.py`
- `srl/component/rollout/engine/kv/manager.py`
- `srl/component/rollout/engine/kv/lineage.py`

### 引擎与路由

- `srl/component/rollout/engine/instance.py`
- `srl/component/rollout/engine/request.py`
- `srl/component/rollout/backend.py`
- `srl/component/rollout/router/router.py`
- `srl/simulator/simulator.py`

### Agentic

- `srl/component/agent/trajectory.py`
- `srl/component/agent/proxy.py`
- `srl/workload/agentic.py`
- `srl/simulator/config.py::clip_agentic_trajectory`

### Undo 与 C++ port

- `srl/component/rollout/engine/undo/`
- `srl/component/rollout/engine/snapshot.py`
- `srl/component/rollout/engine_cpp/include/engine/undo.h`
- `srl/component/rollout/engine_cpp/src/{kv_manager,pool,free_list,instance,undo}.cc`

### 配置、容量与文档

- `srl/cost/rollout/kv_cache.py`
- `docs/pipeline/simulation/prefix-cache.md`
- `docs/pipeline/simulation/backends.md`
- `docs/pipeline/simulation/routing.md`
- `docs/reference/limitations.md`

---

## 24. 最后用一句话串起整套机制

SimRL 为每个 rollout instance 建立一个 vLLM 风格的固定 block pool，用 provenance hash 标识
完整 prefix block，用 refcount 和每请求 held 列表表示当前 ownership，用可逆 LRU free list
决定 slot 复用；请求先按 prefix touch 旧 block，再为 prefill/decode 的新 token 申请 slot，
完成或 preempt 时 free 但保留 hash，只有 slot 换 owner 或显式 `reset_hashes` 才失去旧
prefix；Agentic 则让同一 rid 在每个 turn 间释放 KV、等待工具、推进 generated、重新路由并
命中此前完整 block；所有未提交 rollout event 对 pool 的引用、链表、hash 和 ownership 变化
都写入 journal，以 newest-first undo 保证全局事件排序可以安全回滚。
