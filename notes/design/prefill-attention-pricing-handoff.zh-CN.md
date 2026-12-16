# Prefill attention 定价：现状与精确化方案

> 日期：2026-11-03
>
> 交接文档，供下一个 session 实现。结论先行：当前 `ComposedRollout` 把一个 iteration 里所有 prefill 请求折成**一次**等效等长的 context attention 查表，并且把已命中前缀对应的因果注意力三角形也计入。无前缀命中时误差有限，有长前缀命中时 attention 项估计被高估 2 倍以上。目标是加一个开关，提供三档精度，默认保持现有行为逐字节不变。

## 1. 现状

### 1.1 数据流

一个 iteration 的 prefill 部分在两份引擎里各累加一次，口径相同：

| 位置 | 作用 |
|---|---|
| `srl/component/rollout/engine/instance.py` `_engine_step`（约 415 到 501 行） | 真正推进的一步 |
| `srl/component/rollout/engine/instance.py` `_step_time_estimate`（约 620 到 698 行） | 只估时间不推进 |
| `srl/component/rollout/engine_cpp/src/instance.cc`（约 236 到 316、378 到 445 行） | C++ 引擎镜像 |
| `srl/forecast/drain.py`（约 379 到 418 行） | forecast 的另一份拷贝 |
| `srl/diagnosis/pricer.py`（约 69 行） | 诊断定价，单请求 |

对每个被推进的 prefill 请求：

```
extent       = req.prefilled + chunk        # 已写入的 KV 加本步新算的 chunk
prefill_ctx += extent
t2          += extent * extent
n_tokens    += chunk                        # 只含新算的 token
```

前缀命中通过 `_apply_prefix_hit` 把 `req.prefilled` 直接推进到命中位置实现：命中的 token 因此自动从 `n_tokens` 消失，但仍留在 `extent` 里。

汇总后调用 `cost.step_time(n_tokens, t2, ctxsum, n_reqs, prefill_ctx)`，其中 `RolloutWorkload.sum_l2 = t2`（`srl/cost/rollout/base.py`）。

### 1.2 ComposedRollout 怎么用这些量

`srl/cost/rollout/composed.py`：

- GEMM、集合通信、MoE：只看总 token 数 `n_tokens`（加请求数）。这是对的，整个 batch 拼成一个矩阵算，命中的前缀不在里面。
- prefill attention（`_attention_key` / `_attention_from_key` / `_attention_seconds`）只查**一次** context attention 表：
  ```
  seq_len     = sum_l2 // prefill_ctx                 # 加权平均 extent
  batch_size  = round(prefill_ctx**2 / sum_l2)        # 等效请求数
  ```
  这个折算保持 `Σextent` 与 `Σextent²`（取整前）。表中 context attention 只在等长 `(batch_size, seq_len)` 网格上测过（`srl/profiler/kernel/runner/attention.py`），所以多请求只能折成一次查询。
- decode attention 单独查一次 generation attention，`step = ctxsum // request_count`，混合步两部分相加。
- 内存化 key 是 `(context, generation, request_count)`，C++ 在 `bindings.cc`（约 180 到 190 行）镜像了同一个 key，改 Python 必须同步。
- `sum_l2` 还被拟合型模型直接使用：`psrl.py`（`prefill_attn_k * sum_l2`）、`roofline.py`、`distserve.py`、`_fit.py`、`plot.py`。**不要改变 `sum_l2` 的语义**，新信息用新字段携带。

历史：折算方式是为了修掉更早的写法（用 `n_tokens / request_count` 折算，会把一个长 prefill 当成上百个短 prompt，`composed.py` 里的注释记录了 1612 ms 被算成 1290 ms）。git 历史里除了重命名提交没有更早的设计记录。

### 1.3 验证覆盖

`docs/reference/validation.md` 里的 Composed 对真实 vLLM 迭代的误差（prefill 3.8%、decode 3.0 到 4.0%、混合 0.6 到 4.5%）。我没有找到覆盖"多个 prefill 请求同时带长前缀命中"的验证。注释里的专门校验是"一个 prefill 请求加大量 decode"。

## 2. 问题（用 Qwen3-8B、H20、TP1 的真实 kernel 表算的）

复现脚本思路：构造 `ComposedRollout(KernelDatabase.from_root("outputs/profile/qwen3_8b/kernel_tp1/kernel", gpu="h20"), ModelOps.from_checkpoint(<Qwen3-8B>, tensor_parallel=1), tensor_parallel=1)`，用 `ops.attention_query("context", batch_size, seq_len, backend=...)` 和 `database.query_attention` 对比不同折算。下面是所有层加总的 attention 时间。

### 2.1 混合长度（折算误差）

| 一个 iteration 的 prefill extent | 折算（现用） | 逐请求单独查再求和 | 取平均长度 × n 个 |
|---|---|---|---|
| 4×2048（等长） | 43.3 ms | 44.7 | 43.3 |
| 1000 + 7000 | 86.7 | 111.2 | 74.3 |
| 512 + 8192 + 2048 | 193.9 | 161.2 | 89.0 |
| 8×512 + 8000 | 136.7 | 161.4 | 49.0 |

折算比"取平均"好很多，但和逐请求求和差 −22% 到 +20%。逐请求求和也不是真值：它重复计 kernel 启动下限、漏掉 batch 并行收益，**没有混合长度的实测可以判定谁更准**。

### 2.2 前缀命中（三角形被整个算上）

`extent = prefilled + chunk` 当 `seq_len` 去查"query 长度等于 key 长度"的表，等于把命中部分对应的因果三角形也算了一遍：

| 场景 | 现有整步 | 其中 attention | 按计算量估计的 attention 偏差 |
|---|---|---|---|
| 单请求 8000 token，无命中 | 947 ms | 141 ms（15%） | 无 |
| extent 8000，新算 2000（命中 6000） | 343 ms | 141 ms（41%） | 真实占三角形约 44%，高估约 2.3 倍，整步约 +30% |
| extent 16000，新算 2000（命中 14000） | 746 ms | 543 ms（73%） | 真实占三角形约 23%，高估约 2.2 倍，整步约 +125% |

"按计算量估计"指：新算的 `chunk` 行对 `prefilled + chunk` 个 key 做因果注意力，计算量正比于 `chunk * (prefilled + chunk/2)`，对完整三角形 `extent²/2` 的比例为 `2*chunk*(prefilled+chunk/2)/extent²`。**这是估计，不是实测**，kernel 时间未必严格正比于计算量，需要实测确认。

RL 场景里这类步很多：GRPO 同一 prompt 的多个采样共享前缀、抢占后恢复、agentic 多轮复用上下文。

## 3. 目标设计

新增配置 `RolloutCostConfig.prefill_attention`（`srl/config/schema.py`，同步 `srl/config/defaults/` 与 CLI），三档：

| 档位 | 值 | 做法 | 开销 |
|---|---|---|---|
| 保留现状 | `fold` | 现有折算，**默认，输出必须与改动前逐字节一致** | 一次查表 |
| 较精细 | `per_request` | 每个 prefill 请求按自己的 `(prefilled, chunk)` 单独定价再求和 | 每个 prefill 请求最多两次查表，可内存化 |
| 最精细 | `profiled` | 用新测的 `(chunk, prefix)` 两轴 attention 表加批级修正，逐请求求和 | 同上，外加需要 GPU 重测 |

### 3.1 `per_request`（只用现有表）

对请求 i，因果 attention 的开销取两次完整 prefill 查表之差：

```
cost_i = T(prefilled_i + chunk_i) - T(prefilled_i)     # T(L) = 单请求长度 L 的 context attention
attention = Σ_i cost_i                                  # 内存化 key 为 (prefilled, extent)
```

- `prefilled = 0` 时退化为 `T(extent)`，与无前缀的现状一致。
- 注意 `T` 在表内用 PCHIP 插值，差分要保证非负，必要时 clamp。
- 求和重复计启动下限的问题：`floor` 只应计一次。建议实现为 `Σ_i [T_nofloor(e_i) - T_nofloor(p_i)] + floor`，这需要确认 `KernelDatabase` 能否分离 floor（`srl/cost/kernel/floor.py`、`sol.py`）。若不好分离，先接受重复计 floor 并在验证里量化。
- 一个 iteration 里 prefill 请求数受 token 预算约束，通常很少，查表次数可控。

### 3.2 `profiled`（需要 GPU）

- 在 `srl/profiler/kernel/runner/_vllm_attn.py` / `attention.py` 里加一类 varlen 混合 batch 的测量：每个请求有自己的 `num_computed_tokens`（前缀）和 `query_len`（chunk），覆盖：单请求 `(chunk, prefix)` 网格，以及 2 到 8 个请求的混合长度组合。
- 拟合：单请求 `(chunk, prefix)` 表，加一个批级修正（多请求并行效率、floor 只计一次）。修正形式从实测里选，不要先验假设。
- 这一档同时回答 2.1 里"折算和逐请求求和哪个更接近真实"。

### 3.3 接口改动

- `RolloutWorkload`（`srl/cost/rollout/base.py`）：保留现有字段，增加携带每个请求 `(prefilled, chunk)` 的字段。`sum_l2` 语义不变，拟合型模型继续用它。
- 引擎的累加处（1.1 表里的 Python 与 C++ 各处，以及 `drain.py`）：在 `fold` 以外的档位下收集每请求 `(prefilled, chunk)`。`fold` 档不要增加额外开销。
- C++ 侧：`cost_model.h/.cc` 和 `bindings.cc` 的 `step_time` 要能接收每请求数据（或在 Python 侧预先算好 attention 项再传标量），并镜像 `per_request` 的内存化 key。先看 `fold` 现在是怎样在 C++ 里组装 term 的（`cpp_term_spec`），保持"memo 命中时不回调 Python"的性质。
- `composed.py`：`_attention_seconds`、`_attention_key`、`_attention_from_key`、`_predict_cache`、`_attention_memo` 都要按档位分支，key 里要包含档位相关的字段。

## 4. 验证

1. **默认档不变**：`fold` 下，现有测试全绿（`tests/test_composed_term_memo.py`、`test_engine_cpp_cost_dispatch.py`、`test_engine_cpp_instance.py`、`test_kv_instance.py`），并且 Python/native/cpp 三个后端的逐字节指纹不变。注意 `examples/analysis/diff_backends.py` 默认模式测不到 batched `advance_iterations`，必须加 `--mode batching`。
2. **新档位的单元不变量**：
   - 无前缀、等长请求时，`per_request` 与 `fold` 在容差内一致；
   - 单请求无前缀时三档相同；
   - 命中越长（chunk 固定），attention 项单调变小；
   - 内存化与不内存化结果相同（参照 `_predict_uncached` 的做法）；
   - Python 与 C++ 在新档位下一致。
3. **微基准（GPU）**：构造 2.1 和 2.2 的场景在真实 vLLM attention 上实测，对比三档预测误差。这是回答"折算与逐请求求和哪个更准"、"前缀命中到底高估多少"的唯一依据。
4. **端到端**：用真实 vLLM 的迭代记录，选前缀命中多的负载（GRPO 组采样、抢占恢复、agentic 多轮）按迭代对比预测与实测，指标参照 `docs/reference/validation.md`。验收：现有验证集上不劣于 `fold`，前缀命中重的负载上明显更好。
5. **成本**：测 `per_request` 在 DAPO 轨迹上的端到端仿真耗时相对 `fold` 的增幅，记录进文档。

## 5. 注意事项

- 项目约定：不保留兼容层。开关是需求本身，不是兼容手段，但不要再额外留旧路径。
- 可推导的量必须从 artifact 读，不要做成环境变量默认值。
- 修改引擎的任何累加处时，Python 与 C++ 必须同时改，否则静默分歧（之前出现过 C++ 的 segment 方法非虚、静默差 4% 的事故）。
- 不要依赖 `t2` 的新语义去喂拟合型模型（psrl、roofline、distserve），它们是按现有 `sum_l2` 拟合的。
- 验证和对比结果出来之前，本文里 2.2 的偏差都是估计。

## 6. 相关的 PPT 改动

第 18 页（Cost Model Module，kernel 查询键那一页）的图已把 attention 的键改成 `ctx` 与 `requests`，并加了 "ctx = context tokens per request"。其中 prefill 的 `ctx` 指已写入前缀加本步新 token。精确化完成后，该页应同步更新说明。
