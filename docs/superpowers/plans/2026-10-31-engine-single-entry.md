# 阶段 1:引擎单入口

Spec: `docs/superpowers/specs/2026-10-31-component-protocol-unification-design.md`(决策 D2、D3、
D4、D5、D11,以及 D1 里删 `advance_to` 那两处)。

这一阶段**不动驱动的控制流**。它是唯一动 C++ 和 `.so` 的阶段,所以单独落地:把它和控制流重写
混在一个 commit 里,一旦对齐脚本出现 diff 就无法判断是引擎改错了还是循环改错了。

每一步做完树都是能跑的。每一步都有自己的闸门,上一步的闸门不过就不要进下一步。

---

## 第 0 步:基线

在动任何代码之前把对照物存下来。后面每一步都和它比。

```bash
mkdir -p /tmp/refactor-baseline
```

```bash
git rev-parse HEAD > /tmp/refactor-baseline/head.txt
```

```bash
bash examples/simulate/psrl_aligned.sh 2>&1 | tee /tmp/refactor-baseline/psrl.log
```

```bash
bash examples/simulate/verl_aligned.sh 2>&1 | tee /tmp/refactor-baseline/verl.log
```

```bash
python examples/analysis/diff_backends.py 2>&1 | tee /tmp/refactor-baseline/diff_default.log
```

```bash
python examples/analysis/diff_backends.py --mode batching 2>&1 | tee /tmp/refactor-baseline/diff_batching.log
```

```bash
python -m pytest -q 2>&1 | tee /tmp/refactor-baseline/pytest.log
```

把失败节点集合单独存一份,后面逐个比对而不是只比数量:

```bash
grep -E "^(FAILED|ERROR)" /tmp/refactor-baseline/pytest.log | sort > /tmp/refactor-baseline/pytest-nodes.txt
```

对齐脚本写出的 telemetry 目录也要存 md5,因为"字节一致"指的是这些文件:

```bash
find outputs -newer /tmp/refactor-baseline/head.txt -name '*.jsonl' | sort | xargs md5sum > /tmp/refactor-baseline/telemetry.md5
```

**闸门**:`diff_default.log` 和 `diff_batching.log` 都不含 `DIVERGED`。如果基线本身就 DIVERGED,
先停下来报告 —— 那是一个已存在的问题,不该混进这次重构。

---

## 第 1 步:补齐 Python 引擎缺的标量(D11)

纯增量加一处删除,只碰 Python,不用重编 `.so`。最小、最安全,先做它把流程跑通。

1. 给 `PythonRolloutInstance` 加四个成员,语义与 `CppRolloutInstance` 的同名成员一致:
   `n_running`、`n_waiting`、`n_step_stats`、`step_stats_since(start)`。前三个是 property。
2. 删掉 `srl/telemetry/writer.py` 里那句 `getattr(inst, "step_stats_since", None)` 特性探测,
   直接调方法。
3. `Simulator._is_cross_instance` 把 `len(self.instances[event.instance_id].waiting)` 改成读
   `n_waiting`。这一条有实际必要:在 C++ 后端上读 `waiting` 每次都新建一个 Python 列表,所以
   今天每个抢占事件都要付一次 O(n) 列表构造。

**闸门**

```bash
python -m pytest -q 2>&1 | grep -E "^(FAILED|ERROR)" | sort | diff - /tmp/refactor-baseline/pytest-nodes.txt
```

```bash
bash examples/simulate/psrl_aligned.sh && bash examples/simulate/verl_aligned.sh
```

对齐脚本的 telemetry 必须和 `/tmp/refactor-baseline/telemetry.md5` 逐行一致。

---

## 第 2 步:删掉两个 `advance_to`(D1 的一部分)

只碰 Python。

1. 删 `TrainingSystem.advance_to`。
2. 删 `AgentProxy.advance_to`。
3. 删 `tests/test_training_system.py` 里 `advance_to` 的两个测试、
   `tests/test_agent_proxy.py::TestAdvanceTo`。
4. `tests/test_training_system.py` 里 `undo_last_event` 的两个测试**保留**。它继续抛异常,作为
   tripwire:这个参与者永远 `has_speculation == False`,循环不会碰它。

删之前先确认没有调用点:

```bash
grep -rn "advance_to" srl/ tests/ examples/ workflow/ --include=*.py
```

除了 `engine/instance.py` 的定义,应该只剩 `simulator.py` 里对 rollout instance 的调用。

**闸门**:pytest 的失败节点集合等于基线减去被删的三处,其他一条不变。对齐脚本 telemetry 一致。

---

## 第 3 步:删掉 `undoable_events`(D4)

只碰 Python。做完之后 log 永远开,`advance_one_event_committed` 在驱动里没有调用者了。

1. `srl/simulator/config.py`:删 `undoable_events` 字段和 `__post_init__` 里那句
   `request_complete` 的强制检查。
2. `srl/cli/main.py`:删 `SIMRL_UNDOABLE_EVENTS` 的读取。
3. `srl/simulator/simulator.py`:删 `_undoable_kinds` 和 `_iteration_speculative`。
   `_run_engine` 尾部的三选一变成二选一(批量 / 不批量),两条都走投机路径。
   `advance_iterations` 的两个 speculative 参数暂时传 `True, True`(第 5 步会把它们删掉)。
4. 调用方同步。`FAST_UNDO` 这个常量在四个文件里各自独立定义了一份,而
   `heterogeneous_tp_tier.py` 是 `import` 另一个文件的那份(`rdt.FAST_UNDO`),所以删常量会连带
   断掉它的 import,两边要一起改:

   | 文件 | 改什么 |
   |---|---|
   | `workflow/validate/experiments/real_dapo_tail.py` | 删常量定义和一处调用 |
   | `workflow/validate/experiments/cadence_lanes.py` | 删常量定义和一处调用 |
   | `workflow/validate/experiments/shape_replanner_tail_v2.py` | 删常量定义和**两处**调用 |
   | `workflow/analysis/experiments/long_tail_baseline.py` | 删常量定义和一处调用 |
   | `workflow/validate/experiments/heterogeneous_tp_tier.py` | 删那处 `rdt.FAST_UNDO`,顺带检查 `rdt` 这个 import 是否还有别的用途 |
   | `workflow/validate/experiments/backend_undo_compare.py` | **整个删掉**。它的问题("undoable_events 的选择会不会改变正确性或速度")随配置一起消失 |
   | `examples/analysis/diff_backends.py` | 删 `--undoable` 参数和它的两处使用 |
   | `examples/analysis/bench_backends.sh` | 四个 arm 删掉两个 fast 的,剩 `native_exact` / `cpp_exact`。脚本变成纯 native-vs-cpp 的 wall time 对比,仍然有用 |
   | `examples/analysis/launch_pyspy_cpp.sh` | 删 `SIMRL_UNDOABLE_EVENTS` |
   | `examples/analysis/sim_digest.py` | 删那句 `env.pop("SIMRL_UNDOABLE_EVENTS", None)` |

```bash
grep -rn "undoable\|UNDOABLE\|FAST_UNDO" srl/ tests/ examples/ workflow/ docs/
```

做完应该没有命中。

**闸门**:对齐脚本 telemetry 一致。这两个配置用的是默认值(三种类型全可撤销),所以行为本来就
不该变 —— 有 diff 就是改错了。

**需要在报告里说明的事**:上面那五个 workflow 实验原先跑在 fast-undo 下,而 spec D4 说明了那是
近似而非等价。它们已记录的结果是在近似下测的,删掉之后数值可能变。这不是这次改动引入的错误,
是把一个既有的近似去掉之后暴露出来的。要不要重跑那几个实验、它们的结论是否受影响,单独判断,
不在这一阶段的闸门里。

---

## 第 4 步:`ComponentKind` 成员改名(D2,Python 侧)

纯机械改名。整数值 0/1/2 和 tie-break 顺序不变。

```
INSTANCE -> ROLLOUT_INSTANCE
TRAINING -> TRAINING_SYSTEM
AGENT    -> AGENT_PROXY
```

改 `srl/component/rollout/engine/event.py` 的定义,以及 `simulator.py` 和 `engine/instance.py`
里的引用。C++ 侧的镜像枚举放到第 5 步一起改,这样只重编一次 `.so` —— 两边名字暂时不一致是安全
的,因为只有整数跨语言边界。

```bash
grep -rn "ComponentKind" srl/ tests/ examples/ workflow/ --include=*.py
```

**闸门**:pytest 失败节点集合不变,对齐脚本 telemetry 一致。

---

## 第 5 步:引擎单入口,删 `InstanceSnapshot`,重编 `.so`(D3、D5)

这一步最大,两边一起改。

### Python 侧

1. `srl/component/rollout/engine/instance.py`:
   - 三个方法合成 `advance(self, version: int, batch_until: tuple | None = None) -> IterationBatch`
   - 删 `advance_one_event`、`advance_one_event_committed`、`advance_iterations`
   - **保留** `advance_to` 和 `run_until`。它们不是 `advance` 的变体:`advance` 是投机推进
     (开 log、可撤销),`advance_to` 是已提交推进(不开 log)
   - `_snapshot` 改名 `_log: UndoLog | None`;`has_pending_event` 改名 `has_speculation`;
     `_save_snapshot` 改名 `_open_log`。注意 C++ 侧那个字段**本来就叫 `log_`**
     (`has_pending_event()` 的实现是 `log_ != nullptr`),所以这不是另起一个名字,是和 C++ 对齐
   - `_log` 和 `_recorder` **保持两个字段**。不要写 `self._log or NULL_RECORDER`:`UndoLog`
     实现了 `__len__`,空 log 是 falsy,那样写会在 log 刚开还没记东西的时候静默退化成黑洞
   - 在 `advance` 的 docstring 里写下那条顺序性质:`_promote_ready()` 跑在开 log 之前,所以它的
     改动不在 log 里;这是安全的因为它幂等(撤销后再跑一次,那个请求已不在 `waiting` 里了)

**`batch_until` 有三个状态,不是两个。** 这是读 C++ 源码时发现的语义漏洞:今天
`advance_iterations` 的 `top is None` 意思是"**无上界,自由批量**",而合并后 `batch_until=None`
要表示"**不批量**"。两者不同,加上"批量到某个上界"一共三个状态:

| `batch_until` | 含义 | 谁用 |
|---|---|---|
| `None` | 只产生一个事件,不批量 | per-instance telemetry 流未被抑制时;外部 harness |
| `(t, kind, cid)` | 批量提交排在这个上界之前的 `ITERATION_DONE` | 批量开着且队列里还有别人 |
| `(inf, 0, 0)` | 无上界,自由批量 | 批量开着但队列里没有别人了 |

所以驱动侧是:

```python
if not self._batches_iterations:
    batch_until = None
else:
    batch_until = _queue_top(self._queue) or (math.inf, 0, 0)
```

第三行那个 `or` 是必需的:`_queue_top` 在队列空时返回 `None`,而队列空意味着**没有任何别人有
待定事件**,此时自由批量既正确又是想要的。把它写成 `None` 会退化成"不批量",白丢掉那条快路径。
2. `srl/component/rollout/engine/snapshot.py`:删 `InstanceSnapshot` 类。`record_request` 和
   `_REQUEST_FIELDS` 保留,它们是实例开 log 时要用的。
3. `srl/simulator/simulator.py`:调用点改成 `advance(...)`;`has_pending_event` 的两个读者
   (`_undo_events` 和 `router.py` 里 `dispatch` 开头那句断言)跟着改名。
4. 外部调用点(五处),按语义选正确的入口而不是机械替换:
   - `workflow/validate/experiments/hetero_tp_dynamic_reshape.py` 和 `hetero_tp_makespan.py` 里
     `while inst.n_active: advance_one_event_committed(0)` 那两处改成 `run_until`。那本来就是
     "把一个实例驱动到底",`run_until` 是它的正确入口
   - `hetero_tp_dynamic_reshape.py` 里那处 `advance_to` 不动
   - `examples/analysis/vllm_vs_sim/run_sim.py` 改成 `advance(version)`。它需要"单步"而不是
     "推到底",所以要付 log 的成本。这是个分析脚本,正确性不变,只是慢一点
   - `examples/analysis/debug_undo.py` 的 advance / undo / advance / commit 序列跟着改名
   - `examples/analysis/pyspy_breakdown.py` 里那个匹配
     `PythonRolloutInstance::advance_one_event` 的正则改成匹配新名字,否则它会静默停止命中

### C++ 侧

5. `include/engine/instance.h` 和 `src/instance.cc`:
   - 镜像枚举改名 `kRolloutInstance` / `kTrainingSystem` / `kAgentProxy`,值不变
   - 三个方法合成 `IterationBatch advance(int version, bool has_batch_until, double t_top,
     ComponentKind kind_top, int id_top)`
   - 删 `advance_one_event`、`advance_one_event_committed`、`advance_iterations`
   - **保留** `advance_to` 和 `run_until`(`run_until` 本来就没绑定到 Python,保持不绑)
6. `bindings.cc`:只暴露 `advance`,trampoline 把 `batch_until` 的 3-tuple 拆成
   `(has, t, kind_int, id)`。`py::arg` 的名字要和 Python 侧一致。

### 测试

7. 这些文件的调用点跟着改名:`tests/test_engine_cpp_*`(8 个)、`tests/test_undo.py`、
   `tests/test_kv_instance.py`、`tests/test_kv_scenarios.py`、`tests/test_sim_telemetry.py`、
   `tests/test_router.py`、`tests/test_forecast_plan.py`、`tests/test_forecast_fleet.py`。
   `tests/test_instance_segment_dispatch.py` 用的是 `run_until`,**不用动**。
8. 新增一个测试:`advance(version, batch_until=None)` 与 `advance(version, batch_until=<很大>)`
   在同一个初始状态上产生同一个第一事件。这钉住"不批量"是"批量上界为空"的退化情形,而不是另一
   条代码路径。

### 重编 `.so`

照 `docs/pipeline/simulation/backends.md` 的既定流程。三条规则是硬的:

- **out-of-tree 构建**。`CMakeCache.txt` 记的是绝对源码路径,陈旧的 cache 会拒绝复用
- **安装用 rename,不要覆盖写**。跑着的 sim 把 `.so` 映射着,原地覆盖会让它崩
- **不要在 sweep 跑着的时候重编**

```bash
cmake -S srl/component/rollout/engine_cpp -B /tmp/engine_cpp_build -DCMAKE_BUILD_TYPE=Release -Dpybind11_DIR="$(python -m pybind11 --cmakedir)"
```

```bash
cmake --build /tmp/engine_cpp_build -j4
```

```bash
cp /tmp/engine_cpp_build/_engine_cpp.cpython-312-x86_64-linux-gnu.so srl/_engine_cpp.cpython-312-x86_64-linux-gnu.so.tmp
```

```bash
mv srl/_engine_cpp.cpython-312-x86_64-linux-gnu.so.tmp srl/_engine_cpp.cpython-312-x86_64-linux-gnu.so
```

被导入的是包内那一份 `srl/_engine_cpp*.so`。仓库根目录下如果还有一份同名文件,那是 untracked
的陈旧残留,不是契约。

### 闸门

```bash
python -m pytest -q tests/test_engine_cpp_smoke.py tests/test_engine_cpp_request.py tests/test_engine_cpp_undo.py tests/test_engine_cpp_undo_invisible.py tests/test_engine_cpp_instance.py tests/test_engine_cpp_integration.py tests/test_engine_cpp_eviction.py tests/test_engine_cpp_cost_dispatch.py
```

```bash
python examples/analysis/diff_backends.py
```

```bash
python examples/analysis/diff_backends.py --mode batching
```

两个 mode 都不能出现 `DIVERGED`。这是原生与 C++ 漂移的既定闸门,也是这一步唯一能发现"两个引擎
被改成了不一样"的手段。

```bash
python -m pytest -q 2>&1 | grep -E "^(FAILED|ERROR)" | sort
```

和基线逐个比对,差集只能是第 2 步删掉的那三处。

```bash
bash examples/simulate/psrl_aligned.sh && bash examples/simulate/verl_aligned.sh
```

telemetry 必须和基线 md5 一致。

```bash
python -m pytest -q tests/test_agentic_simulator.py
```

最后这条单列是因为 `batch_until` 必须覆盖 agent proxy 这条性质只有 agentic 配置能验 —— 这两个
对齐脚本都不是 agentic。

---

## 回滚

每一步一个 commit,所以回滚就是 revert 对应那一个。

第 5 步额外注意:`.so` 是 tracked 的,revert 会把旧的那份恢复回来、和被恢复的 C++ 源码一致,所以
不需要手工重编。但**不要在 sweep 跑着的时候 revert** —— 同样是原地替换一个被映射着的文件。

第 3 步如果要回滚,那五个 workflow 实验的 `FAST_UNDO` 要一起恢复,否则它们会引用一个不存在的
常量。

## 做完之后

阶段 2(`Component` 基类、按类别限定对齐)的 plan 在这一阶段的基线拿到之后再写。那时
`has_speculation` 和单入口的 `advance` 已经在位,基类要声明的东西才是确定的。
