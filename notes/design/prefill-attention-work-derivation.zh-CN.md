# Prefill attention 计算量推导：为什么是 `chunk × (prefix + chunk/2)`

> 配套文档：`notes/design/prefill-attention-pricing-handoff.zh-CN.md`（问题与方案）、
> `docs/superpowers/specs/2026-11-03-prefill-attention-work-tier-design.md`（设计）。
> 配置项 `rollout_cost.prefill_attention` 的取值是 `mean_extent`（旧）和 `chunk_work`（默认）。

## 1. 场景

一个调度迭代里，vLLM 把若干条请求的 prefill 打包成一个 varlen attention kernel。对第 i 条请求：

| 符号 | 代码中的名字 | 含义 |
|---|---|---|
| `p_i` | `req.prefilled` | 已经写进 KV cache 的 key 数 |
| `c_i` | `chunk` | 本步新算的 token 数 |
| `e_i = p_i + c_i` | `extent` | 本步结束后这条请求的 KV 总长，即新 query 能看到的 key 数 |
| `B` | `n_prefill_reqs` | 本步真正跑了 context kernel 的请求数 |

`p_i` 有两个来源：前缀缓存命中，以及之前分块 prefill 已经算过的部分。两者对后续 chunk 来说都是
“已经在 KV cache 里的 key”，不需要区分。

一条请求的目标长度是 `ctx_i = prompt_len_i + generated_i`。本步能算的是 `ctx_i - p_i`，再被
token 预算、KV 块数和 `chunk_cap` 切成本步的 `c_i`。

### `chunk` 是什么

`chunk` 是**这一步这条请求新算的 token 数**，不是 prompt 总长，也不是 KV block 的 16。三种来源：

1. 首次 prefill 且预算够：`c = prompt_len`，`p = 0`。
2. 分块 prefill（prompt 大于 `max_num_batched_tokens`）：`c = 预算`，`p = 之前算过的部分`。
3. 前缀命中、抢占恢复、agentic 下一轮：`p = 命中或已有的前缀`，`c = 剩下要补的 token`，可能很短。

## 2. 单条请求的推导

因果注意力里，每个新算的 token 是一个 query。它要对自己之前的全部 key 做 QKᵀ，再对同一批 key 做 PV。

第 `j` 个新 token（`j = 1..c`）能看到的 key 是：

```
p 个已缓存的 key  +  它自己以及它前面的 (j-1) 个新 key  =  p + j
```

所以本层要算的 (query, key) 对数是：

```
W_i = Σ_{j=1..c} (p + j)
    = c·p + c(c+1)/2
    ≈ c·p + c²/2
    = c · (p + c/2)
```

`c/2` 的来历：新算的 `c` 行看到的“新 key”数量从 1 涨到 c，平均是 `(c+1)/2 ≈ c/2`。而 `p` 个缓存
key 是每一行都要看的，所以是 `c·p`。

实现里用 `c·(p + c/2)`，把精确式的 `c(c+1)/2` 舍成 `c²/2`，差 `c/2` 个对。相对 `c²/2` 是
`O(1/c)`，`c=1024` 时约 0.1%，由拟合或插值吸收。

每一对 key 的浮点代价是固定的：每个 query head 做 `2D` 次乘加（QKᵀ）再做 `2D` 次（PV），合计
`4·H·D` FLOPs。`H` 是 query head 数，`D` 是 head_dim。GQA 减少的是 KV head 数，不改变 query
侧的 `H`。因此

```
本层 FLOPs_i ∝ W_i
```

同一个模型里 `H`、`D`、层数都是常数，所以 `W` 就足以作为计算量代理。KV 读取量是 `O(c·p)`，与第一
项同阶，实测 kernel 表已经同时包含计算和读写。

## 3. 一批请求

vLLM 把这些请求的 query 行打包成一个 ragged 张量（`cu_seqlens` 分段），每条请求只在自己的段内做
因果注意力，段与段之间互不可见。因此总对数是逐请求相加：

```
W = Σ_i c_i · (p_i + c_i / 2)
```

这就是引擎里的累加：

```python
prefill_work += chunk * (req.prefilled + chunk / 2)
```

`req.prefilled` 是前缀命中已经应用、`chunk` 还没加进去的值，正好是 `p_i`。

Python 引擎的两处（`_engine_step`、`_step_time_estimate`）、C++ 的两处
（`engine_step`、`step_time_estimate`）和 forecast 的 `drain.py::_iterate` 都按同一顺序累加，
否则两侧的 workload 不一致，`_predict_cache` 会失去去重。

## 4. 从对数到时间

### `composed`：折成一个均匀批次

kernel 表只在等长、批量的 `(batch, seq_len)` 上测过，所以要把这批 ragged 请求折成一个等价形状：

- 保留真实请求数 `B`（真实并发度）。
- 保留总工作量 `W`。等长方形的三角形工作量是 `B·L²/2`，令它等于 `W`：

```
L_eff = sqrt(2W / B)
```

然后查 `T(B, L_eff)`。

### 拟合模型：换特征，不换系数

`roofline`、`psrl`、`distserve` 的二次 prefill 项分别乘 `A_p`、`prefill_attn_k`。把特征从
`Σe_i²` 换成 `2W`：

```
feature = 2W = Σ_i 2·c_i·(p_i + c_i/2)
```

乘 2 是为了在 `p = 0` 时与旧特征逐位相等：

```
2W = 2 · Σ c_i²/2 = Σ c_i² = Σ e_i² = sum_l2
```

三份 artifact 都拟合自 vLLM baseline，而那份数据每个请求都是 `p = 0`，所以 `chunk_work` 在训练
分布上是恒等变换，已记录的 MRE 不变，只在真正发生前缀命中的步上改变预测。这也是不需要重新拟合的
原因。

## 5. 旧模型在算什么

旧模型把每条请求都当成“从头算整个 extent”：

```
p = 0, c = e  ⇒  W = e·(0 + e/2) = e²/2
```

它用的特征 `Σe²` 是 `2 ×` 这个完整三角形。对真的没有缓存的请求，这正是对的。一旦 `p > 0`，真实
计算量占完整三角形的比例是：

```
2·c·(p + c/2) / (p + c)²
```

`p` 越大、`c` 越小，比例越低。`p = 15360, c = 1024` 时为 12.1%，旧模型多收约 8 倍。

## 6. 多请求数值例子

一个 step 里三条请求：

| 请求 | `p` | `c` | `e` | `W_i = c(p+c/2)` | `e_i²` | 真实 / 完整三角形 |
|---|---|---|---|---|---|---|
| R1 | 0 | 8192 | 8192 | 33.55M | 67.11M | 100% |
| R2 | 6144 | 2048 | 8192 | 14.68M | 67.11M | 43.8% |
| R3（resume） | 9216 | 784 | 10000 | 7.53M | 100.00M | 15.1% |

```
W     = 55.77M
2W    = 111.53M
Σe²   = 234.22M      # 旧特征，是 2W 的 2.10 倍
B     = 3
L_eff = sqrt(2W/B) = sqrt(37.18M) ≈ 6097
```

旧模型的折算是平均 extent `= 234.22M / 26384 ≈ 8877`、等效请求数
`= 26384² / 234.22M ≈ 2.97`。于是同一步：

```
mean_extent: T(2.97, 8877)
chunk_work : T(3, 6097)
```

## 7. 真实 vLLM 上的对照

`L = 16384`、前缀 `p = 15360`、`c = 1024`，单请求：

| | 二次量 | 预测命中步 | 实测 |
|---|---|---|---|
| `mean_extent` | `e² = 268.4M` | 673.6 ms | 173.6 ms |
| `chunk_work` | `2W = 32.5M` | 177.6 ms | 173.6 ms |

`chunk_work` 的二次量恰好是旧模型的 12.1%。完整测量矩阵和统计口径见
`docs/reference/validation.md` 的 “Prefill attention under prefix hits”。

## 8. 仍然不精确的地方

1. **长度分布被抹平**。`L_eff` 保住总工作量，但一条长 chunk 混在若干短请求里会被折成一批等长请求。
   kernel 的 tiling 和 occupancy 对最长那条敏感，这部分没有建模。
2. **`+1` 项**。精确是 `c(c+1)/2`，实现用 `c²/2`。
3. **表本身**。`T` 是实测 kernel 的 PCHIP 插值，有拟合误差。
4. **CPU 侧开销**。prefix cache 的 block hash 要对整条 prompt 做，时间不随 `c` 缩小。模型不含这一
   项，实测里它是 `chunk_work` 残余 `+2% ~ +8%` 的主要来源。

`chunk_work` 去掉的是“把缓存前缀当成已计算”这个结构性偏差，不是所有误差。剩余误差与模型自身的
prefill 误差同量级。

## 9. 代码位置

| 内容 | 位置 |
|---|---|
| 引擎累加 `prefill_work` | `srl/component/rollout/engine/instance.py` 的 `_engine_step`、`_step_time_estimate` |
| C++ 镜像 | `srl/component/rollout/engine_cpp/src/instance.cc` |
| forecast 重放 | `srl/forecast/drain.py::_iterate` |
| 特征选择 | `srl/cost/rollout/base.py::RolloutCostModel.prefill_attention_feature` |
| composed 折算 | `srl/cost/rollout/composed.py::_context_extent` |
| 拟合模型接入 | `srl/cost/rollout/psrl.py`、`roofline.py`、`distserve.py` |
| 真实 vLLM 测量 | `examples/analysis/vllm_prefix_bench.py`、`score_prefill_prefix.py` |
