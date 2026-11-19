# 一个 probe 和一个 reader 是怎么"插"进去的

上一份文档讲了有哪些概念。这一份只做一件事：**用真实代码和真实输出，让你亲眼看到插拔在代码里是怎么发生的。**

所有输出都是我运行下面这条命令得到的，你也可以自己跑：

```bash
source $SIMRL_ENV_HOME/env/simrl.sh
python workflow/_shared/scripts/workspace.py run root -- python examples/diagnosis/how_it_plugs_in.py
```

这个脚本会建一个很小的真实仿真，把一个 probe 文件和两个 reader 文件写进一个临时目录，每做一步就打印程序里发生了什么变化。它有一个测试盯着（`tests/test_diagnosis_examples.py`），文档和代码对不上时测试会失败。

---

## 0. 先搞清楚"插拔"到底是几件事

不管是 probe 还是 reader，要让程序用上你写的文件，都要做两件事：

1. **让程序认识它。** 你的文件是一个普通的 `.py` 文件，程序一开始并不知道它存在。要把它读进来，让它在一张"名单"上登记自己的名字。
2. **让程序在合适的时候用它。** 两种插件用的方式不同：
   * **reader**：名单上有它，诊断的时候点名，就叫它出来干活。
   * **probe**：要让它在仿真运行的某个时刻"看一眼"，所以需要有人把仿真的某个步骤改造成"做完这一步，顺手叫探针"。

下面分别演示。先从最容易让人觉得神奇的 probe 开始。

---

## 1. 先看一个 6 行的玩具，理解"不改源文件怎么介入"

很多人第一反应是：不改仿真器的代码，怎么能让它做额外的事？答案是 Python 的一个特性：**一个对象上的方法名，只是一个可以重新指向的名字。**

```python
class Kitchen:
    def cook(self):
        print("  cooking...")
        return "soup"

def make_hooked(original):
    def hooked(*args, **kwargs):
        result = original(*args, **kwargs)          # 先让原来的方法完整做完
        print("  [watcher] cooking just finished")  # 做完了，再多看一眼
        return result                               # 原样把结果交出去
    return hooked

a = Kitchen()
b = Kitchen()
a.cook = make_hooked(a.cook)      # 只让对象 a 的 cook 指向新函数
```

运行的结果：

```
before: soup
  cooking...
  [watcher] cooking just finished
after, a: soup                       <- a 的 cook 多了一次"看一眼"，结果还是 soup
  cooking...
after, b (never touched): soup       <- 没碰过的 b，和以前一模一样
class unchanged: True                <- Kitchen 这个类本身一个字都没动
```

三个要点，后面全部会原样出现在仿真器里：

* **原来的方法照常完整执行**，结果原样返回。
* **新增的动作永远发生在原方法做完之后。**
* **只改了 `a` 这一个对象**，类没动，别的对象也没动。

仿真器里的 probe，做的就是这件事。把 `Kitchen` 换成 `Simulator`，把 `cook` 换成 `_publish_weights`（发布新权重），把 `[watcher]` 换成你的 probe。

---

## 2. Probe：一步一步

### 第一步：写一个文件

这是脚本里写进临时目录的 probe 文件，一共 10 行：

```python
from srl.telemetry.probe import Probe, register_probe

@register_probe("demo_probe")                 # (1) 登记自己的名字
class DemoProbe(Probe):
    events = ("publish_weights",)             # (2) 声明在哪个时刻被叫到

    def sample(self, event, snapshot, emit):      # (3) 被叫到时做什么
        in_flight = len(snapshot.inflight())
        print(f"  [probe]    sees train_version={snapshot.train_version}, requests in flight={in_flight}")
        emit(train_version=snapshot.train_version, in_flight=in_flight)   # (4) 写一条记录
```

* (1) `@register_probe("demo_probe")` 是一个"装饰器"，意思是：这个类定义好之后，立刻把它放进一张名单（一个 Python 字典）里，名字是 `demo_probe`。
* (2) 说明它想在 `publish_weights`（发布新权重）这一刻被叫到。
* (3) 被叫到时，程序会递给它一个 `snapshot`（`RunSnapshot`，只能看）和一个 `emit`（写记录的口）。注意 `snapshot` 本身是个句柄，每次调 `snapshot.inflight()` 才去读当时的仿真状态，并返回冻结的副本。所以要留着数据就留副本，别留句柄，否则晚点再读会读到更晚的状态。
* (4) `emit(...)` 把一条记录写进它自己的日志文件 `probe/demo_probe.jsonl`。

### 第二步：让程序认识它（登记）

脚本里这样做：

```python
loaded = import_plugin_files(scratch / "probes", "demo.probes")
```

输出：

```
Registered probes: []                  <- 加载之前，名单是空的
Files imported: ['demo_probe']
Registered probes: ['demo_probe']      <- 加载之后，名单上多了一项
```

`import_plugin_files` 做的事情非常朴素，核心就是这几行（来自 `srl/_discovery.py`）：

```python
for path in sorted(Path(directory).glob("*.py")):     # 找到目录里所有 .py 文件
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)                   # 把这个文件当 Python 脚本执行一遍
```

关键是最后一行。**"执行一遍"这个文件的时候，文件里的 `@register_probe(...)` 就跟着执行了，于是名字就进了名单。** 不需要任何地方写"我有一个叫 demo_probe 的文件"，只要文件在那个目录里就行。这就是为什么说"加一个文件就生效"。

### 第三步：挂到仿真上

```python
attach_probes(sim, [build_probe("demo_probe")])
```

`attach_probes` 做的事，就是第 1 节玩具的放大版。核心只有这几行（来自 `srl/telemetry/probe.py`）：

```python
bus = ProbeBus(sim, probes)
for event in bus.events():
    setattr(sim, HOOKS[event], _hook(getattr(sim, HOOKS[event]), event, bus))
```

```python
def _hook(original, event, bus):
    def hooked(*args, **kwargs):
        result = original(*args, **kwargs)    # 先让原来的方法完整做完
        bus.fire(event)                       # 再叫订阅了这个事件的探针
        return result                         # 原样把结果交出去
    return hooked
```

对照玩具：`HOOKS["publish_weights"]` 就是字符串 `"_publish_weights"`（仿真器里发布权重的那个方法名），`setattr(sim, 名字, 新函数)` 就是玩具里的 `a.cook = make_hooked(a.cook)`。

挂接前后程序里的变化，脚本打印了出来：

```
Does this one simulation object carry its own _publish_weights? False        <- 挂之前
Does this one simulation object carry its own _publish_weights now? True     <- 挂之后，这个对象有了自己的
Is the Simulator class itself unchanged? True                                <- 类一个字没动
Does a second, unprobed simulation still use the original? True              <- 别的仿真对象不受影响
```

和玩具的三个要点一一对应。**这就是"不需要改源码"的全部含义：没有修改 `simulator.py` 里的任何一行，只是运行时让某一个仿真对象上的一个名字指向了新函数。**

### 第四步：运行，看顺序

为了让你亲眼看到顺序，脚本在挂探针之前，先给 `_publish_weights` 包了一层会打印的东西，这样原方法什么时候开始、什么时候结束都看得见：

```
  [original] _publish_weights starts, train_version=0
  [original] _publish_weights ends,   train_version=1
  [probe]    sees train_version=1, requests in flight=4
  [original] _publish_weights starts, train_version=1
  [original] _publish_weights ends,   train_version=2
  [probe]    sees train_version=2, requests in flight=4
```

读法：

* 每次发布权重，**先**是原方法从开始到结束（`train_version` 从 0 变成 1），**然后**才轮到探针。
* 探针看到的 `train_version=1`，是原方法**做完之后**的值。这就是前面说的"探针永远在原方法做完之后才看一眼"。
* 一共两个训练步，所以出现了两组。

探针写进文件的记录：

```
{'event': 'publish_weights', 't': 1.5256, 'train_version': 1, 'in_flight': 4}
{'event': 'publish_weights', 't': 2.0256, 'train_version': 2, 'in_flight': 4}
```

`event` 和 `t`（仿真时间）是系统自动加的，`train_version` 和 `in_flight` 是 probe 自己 `emit` 的。

### 自己改一处试试

把 probe 文件里的 `events = ("publish_weights",)` 改成 `events = ("start_training",)`，其余不变。我运行的真实输出变成：

```
  [probe]    sees train_version=0, requests in flight=0
  [original] _publish_weights starts, train_version=0
  [original] _publish_weights ends,   train_version=1
  [probe]    sees train_version=1, requests in flight=4
  [original] _publish_weights starts, train_version=1
  [original] _publish_weights ends,   train_version=2
```

```
{'event': 'start_training', 't': 1.0256, 'train_version': 0, 'in_flight': 0}
{'event': 'start_training', 't': 1.5256, 'train_version': 1, 'in_flight': 4}
```

只改了一个字符串，探针就换了介入的时刻：现在它在"训练开始"时被叫到，而这一刻在同一步的发布权重**之前**。所以第一条记录里 `train_version` 还是 0。这说明 12 个"插入点"的区别就是：同一个探针，挂在不同的步骤后面，看到的是不同时刻的快照。

---

## 3. Reader：一步一步

reader 不需要"包一层"，因为它读的是**已经写好的日志文件**，不在仿真运行的过程中。它只是一张名单上的一项，诊断的时候被点名。

### 第一步：写文件

脚本写了两个 reader 文件。第一个：

```python
from srl.diagnosis.readers import Reader, register_reader

@register_reader("demo_reader")               # 登记名字
class DemoReader(Reader):
    keys = ("finished_per_instance",)         # 声明会往诊断结果里加哪个键
    requires = ("request",)                   # 声明需要 request 这个日志流

    def read(self, ctx):                      # ctx.store 能读所有日志流
        counts = {}
        for record in ctx.store.iter("request"):
            if record["event"] == "complete":
                counts[record["instance_id"]] = counts.get(record["instance_id"], 0) + 1
        return {"finished_per_instance": counts}
```

第二个故意要一个不存在的日志流：

```python
@register_reader("demo_needs_missing")
class DemoNeedsMissing(Reader):
    keys = ("never_produced",)
    requires = ("no_such_stream",)            # 这个流不存在
    ...
```

### 第二步：登记

和 probe 完全一样的机制，`import_plugin_files` 把目录里的文件逐个执行一遍：

```
Registered readers: ['attribution', 'fleet_state', 'headroom']       <- 加载前，只有三个内置的
Files imported: ['demo_needs_missing', 'demo_reader']
Registered readers: ['attribution', 'demo_needs_missing', 'demo_reader', 'fleet_state', 'headroom']
```

### 第三步：点名运行

```python
run = run_readers(ctx, ["demo_reader", "demo_needs_missing"])
```

`run_readers` 核心就是一个循环（来自 `srl/diagnosis/readers/base.py`）：

```python
for name in names:
    reader = build_reader(name)                       # 从名单里按名字取出来
    reason = reader.unavailable_reason(ctx)           # 它要的日志流都有吗？
    if reason is not None:
        skipped[name] = reason                        # 缺了，跳过并记下原因，不崩溃
        continue
    section = reader.read(ctx)                        # 有，就让它干活
    sections.update(section)                          # 它返回的东西并进诊断结果
    ran.append(name)
```

输出：

```
Ran:     ['demo_reader']
Skipped: {'demo_needs_missing': "streams not written: ['no_such_stream']"}
What demo_reader added to the diagnosis: {'finished_per_instance': {0: 4, 1: 4}}
```

读法：

* `demo_reader` 跑了，往诊断里加了一块：两个实例各完成了 4 个请求。
* `demo_needs_missing` 因为要的日志流不存在，被**跳过并说明了原因**，没有让整个诊断崩溃。

---

## 4. 在真实流水线里，谁来做这些事

上面的脚本是手动一步步做的，真实的 analysis 流水线里这些调用是自动发生的，你写好文件就行。

**probe 的两步（登记、挂接）在 `workflow/analysis/scripts/replay.py` 里：**

```python
scratch = plugin_dir or root / "workflow" / "analysis" / "experiments"
import_plugin_files(scratch / "probes", "analysis_scratch.probes")     # 登记
bus = attach_probes(sim, [build_probe(name) for name in probes])       # 挂接
result = sim.run()
```

你只需要在调用 `replay.run(..., probes=["demo_probe"])` 时说出名字。

**reader 的两步（登记、点名）在 `workflow/analysis/scripts/diagnose.py` 里：**

```python
def load_scratch(plugin_dir=None):
    base = plugin_dir or SCRATCH            # SCRATCH 就是 workflow/analysis/experiments
    import_plugin_files(base / "readers", "analysis_scratch.readers")
    import_plugin_files(base / "figures", "analysis_scratch.figures")
```

`assemble` 开头调用 `load_scratch(plugin_dir)`，然后 `run_readers` 点名。你只需要在调用 `diagnose.write(..., readers=["demo_reader"])` 时说出名字。

所以 agent 要加一个新观察，实际上只做一件事：**在对应目录写一个文件，然后在调用时说出它的名字。** 登记、挂接、点名都由脚本完成。

---

## 5. 两种插件对比

| | reader | probe |
|---|---|---|
| 解决的问题 | 日志里已经有，算一块新结论 | 日志里没有，要在运行时记下来 |
| 什么时候登记 | 诊断开始时（`load_scratch`） | 重放开始时（`replay.run`） |
| 怎么被用上 | 在名单上，被 `run_readers` 点名 | 仿真的某个方法被包一层，做完后叫它 |
| 什么时候运行 | 仿真已经结束，读日志文件 | 仿真运行过程中，每到订阅的时刻 |
| 能看到什么 | 所有已写出的日志流 | 那个时刻仿真的冻结快照 |
| 会写什么 | 返回一块并进 `diagnosis.json` | `emit` 写进自己的 `probe/<名字>.jsonl` |
| 会不会影响仿真 | 不会，仿真早就结束了 | 不应该，靠"重放保真门禁"检查 |
| 要不要改源文件 | 不要 | 不要 |

---

## 6. 几个小白常问的问题

**探针里写错了、抛了异常会怎样？**
从代码看，`ProbeBus.fire` 里没有 `try/except`，所以探针里的异常会一路冒出去，让整个仿真中断。我读过代码，**没有专门写测试验证过这件事**。这是个事实上的行为，不是被设计过的保护。

**能同时挂多个 probe 吗？**
`attach_probes` 接受一个列表，`ProbeBus` 的代码里每个事件对应一个探针列表，所以设计上支持。**但我的测试里一次只挂过一个**，多个同时挂的情况没有验证过。

**两个 probe 起了同一个名字呢？**
登记时会报 `Probe 'xxx' is already registered`，不会悄悄覆盖。这点有测试。reader 同理，而且 reader 声明的 `keys` 也不能重复，也有测试。

**为什么 reader 不需要像 probe 那样包一层？**
因为 reader 读的是已经落盘的日志。仿真早已结束，不存在"在运行过程中介入"的问题。

**probe 到底能在哪些时刻被叫到？**
12 个，在 `srl/telemetry/probe.py` 的 `HOOKS` 字典里。这个字典的每一项就是"事件名 → 仿真器里的方法名"。想知道每个时刻对应仿真里的什么，见 `notes/analysis-agent-guide.zh-CN.md` 第 5 节。

**我想看的时刻不在这 12 个里怎么办？**
先想想能不能用 reader 从已有日志里算出来。实在不行，才需要往 `simulator.py` 里插一行，这条路规矩多，见 `workflow/_shared/PERMISSIONS.md`。

---

## 7. 速查：这份文档里提到的代码在哪

| 想看什么 | 在哪 |
|---|---|
| 可运行的演示脚本 | `examples/diagnosis/how_it_plugs_in.py` |
| 把文件读进来并登记 | `srl/_discovery.py` 的 `import_plugin_files` |
| probe 的登记、挂接、触发 | `srl/telemetry/probe.py` 的 `register_probe`、`attach_probes`、`_hook`、`ProbeBus.fire` |
| reader 的登记、点名 | `srl/diagnosis/readers/base.py` 的 `register_reader`、`run_readers` |
| 流水线里自动做这些事的地方 | `workflow/analysis/scripts/replay.py`、`workflow/analysis/scripts/diagnose.py` |
| 可以抄的真实插件示例 | `examples/diagnosis/train_wait_reader.py` 等 |
