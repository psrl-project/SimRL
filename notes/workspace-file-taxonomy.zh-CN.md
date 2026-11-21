# workspace 与各类文件的关系：一次系统性梳理

这份笔记回答一个问题：**workspace 这套设计，对仓库里每一种文件，采取的是哪种策略，这套策略是否自洽。**

结论先放前面：**被 git 忽略的东西只有两种处置，复制和链接，分类干净，没有例外。** 被 git 管的源文件由 git 自带，不需要任何处置。一件事要知道：被忽略的东西都不在代码指纹里，所以改了它们，指纹不变（见第五节）。

---

## 一、三类文件，两种处置

workspace 面对的文件，按"是否被 git 管"和"是否被 git 忽略"分类，被忽略的那部分每类有且只有一种处置方式。这张表是整个设计的地基：

| 文件类别 | git 状态 | 处置 | 落在哪个目录 | 是否进入代码指纹 |
|---|---|---|---|---|
| **源文件** | 被跟踪（以及没被忽略的未跟踪文件） | 由 git 在 worktree 时自带 | 工作区原位 | 是 |
| **实验脚本** | 被忽略 | `copy_ignored` **复制，只在 `new` 时一次** | `workflow/validate/experiments/**/*.py`、`workflow/analysis/experiments/**/*.py`（任意深度，含 `probes/`、`readers/`、`figures/`、`standalone/`） | **否** |
| **共享数据** | 被忽略 | `link_shared` 建**符号链接**，永不复制 | `outputs`、`third_party/*`、`examples/workload/*.jsonl` | 否 |

这张表后两条，在代码里直接对应两个常量（`workflow/_shared/scripts/workspace/placement.py`）：

```python
COPY  = ("workflow/validate/experiments/**/*.py",
         "workflow/analysis/experiments/**/*.py")        # 要复制的，一次
LINKS = ("outputs", "third_party/*", "examples/workload/*.jsonl")  # 要链接的
```

代码指纹本身（`workspace/identity.py`）是被跟踪文件加没被忽略的未跟踪文件，再去掉 `docs/`、`notes/`、`tests/` 和所有 `*.md`。这是**第四种**状态，不是第四种处置：它说的是哪些文件算"代码"，不是怎么把文件放进 workspace。

---

## 二、为什么实验脚本不分 driver 和 plugin

实验脚本（驱动一次 sweep 的 driver，以及 probe、reader、figure、standalone 脚本）有一个共同点：每次实验临时写，所以不进版本库，也就没有任何东西记录它们的版本。

既然没有东西记录，就没有"正确的那一版"可以刷新成，也就没有必要区分谁是"实验的定义"、谁是"观察的工具"。它们走同一条路：

- `new` 那一刻，从父亲**复制**一次，保留文件权限，复制过程原子（先写成 `.carry-` 前缀的暂存文件再改名），中途失败不留残骸；
- 之后各管各的：在哪个 workspace 里写的脚本，就在哪个 workspace 里用，工具不会再把它搬到别处；
- 只复制普通文件，不复制符号链接，也不覆盖目标已经跟踪的文件。

---

## 三、整条链路

```mermaid
flowchart TB
    subgraph main["main checkout（root）"]
        direction TB
        M1["源文件<br/>被 git 跟踪"]
        M2["实验脚本<br/>ignored · 不进指纹"]
        M3["共享数据<br/>outputs / third_party<br/>examples/workload/*.jsonl"]
    end

    subgraph dev["dev workspace（ws/&lt;name&gt;，有人写代码）"]
        D1["源文件<br/>来自 git worktree"]
        D2["实验脚本<br/>new 时复制一次"]
        D3["共享数据<br/>符号链接 → main"]
    end

    M2 -->|"copy_ignored · 仅创建时"| D2
    M3 -->|"link_shared · 创建时和每次 run"| D3

    D1 -.->|"run：运行前后各算一次指纹"| RUN["命令在 dev 目录里直接跑<br/>PYTHONPATH 指向 dev 目录"]
    D2 -.-> RUN
    M1 -.->|"run root：同样原地"| RUN
```

关键一点：**不管是 dev workspace 还是 root，都不换目录执行。** `run._run_in_place`（`workspace/run.py`）调用 `identity.launch(tree, before, argv)`，`tree` 就是 dev 目录本身，只是把它放到 `PYTHONPATH` 最前面。运行前后两次指纹纯粹是记账：第一次记录"本次运行被钉在哪份代码上"，第二次检测运行期间代码有没有变动（`after != before` 就 `git diff` 出变动文件，退出码 70）。`run root` 同理，对主 checkout 原地算指纹、原地跑。

---

## 四、两个函数的判定规则

`placement.py` 里只有两个函数，规则都很短，值得单独说：

1. **`copy_ignored`**：一个文件只有同时满足"匹配 `COPY` 的 glob、是普通文件、不是符号链接、目标目录没有跟踪它"才会被复制；目标已经有一份内容和权限都相同的，就跳过；
2. **`link_shared`**：源（主 checkout）**跟踪**的路径永远不链接，因为另一个 commit 的目录自己从 git 拿到那份；目标已经存在的路径不动，所以重复调用是幂等的；链接指向被链接对象解析后的绝对路径。

第 1 条里"目标跟踪了就不复制"最重要：它保证"放了脚本"不会盖掉"改了源码"，两件事不会互相伪装。

---

## 五、三个要知道的事

### 5.1 被忽略的东西不在指纹里（有意，需知悉）

指纹是 `git add -A` 之后再去掉排除项的那棵树，所以被 `.gitignore` 忽略的实验脚本不在里面。改了 driver，指纹不变，两个臂用两版 driver 也会报同一个指纹，运行后检查也看不到这类改动。后果是：改了 driver，对比的每一个臂都要重跑；结果行里的 `rerun.script` 记着用的是哪个 driver，要把它的内容和结果放在一起保存。

### 5.2 脚本不刷新（有意，需知悉）

今天你在 main 写一个 probe，它进不了已经存在的 dev workspace，因为复制只发生在 `new` 的那一刻。想在某个 workspace 里用它，就在那个 workspace 里写。这是"workspace 自成一体"的代价，换来的是不会出现"悄悄用了别处新写的脚本"。

### 5.3 `outputs` 是符号链接，所有 workspace 共写一份（设计代价，需知悉）

`LINKS` 把 `outputs` 链到 main。这是有意的——共享数据只该有一份。但它意味着：

- dev workspace 里跑出来的产物，**实际写进了 main 的 `outputs/`**；
- 两个 workspace 同时跑，产物会落在同一个命名空间里，可能互相覆盖；
- 删掉一个 workspace 不会带走它产生的产物。

这不是 bug，但它意味着"workspace 隔离"只隔离**代码**，不隔离**产物**。如果将来要并行跑多个 workspace 做对比，这一点必须先想清楚目录约定。

---

## 六、结论：这套设计是否合理

**合理的部分**（建议保留）：

1. **复制 vs 链接的区分正确。** 脚本要独立（可能各自演化），数据要共享（体积大、只读）。用 `copy_ignored` 复制、`link_shared` 建链，方向对。
2. **不区分 driver 和 plugin。** 没有任何东西记录它们，区分就没有依据，一条规则比两条规则少一处出错的地方。
3. **"目标跟踪了就不复制"这条判定规则很扎实。** 它保证放置的脚本不会盖掉源码。
4. **dev 就地运行加前后两次指纹**是聪明的：既避免了切换目录的开销，又拿到了身份记录和漂移检测。

**需要知悉的部分**：

1. **被忽略的脚本改了，指纹不变。** 这是"指纹只覆盖 git 看得见的东西"的直接后果（5.1）。
2. **`LINKS` 的 glob 偏窄。** `examples/workload/*.jsonl` 只覆盖一层，`third_party/*` 同理。如果将来数据放进子目录，会静默地不共享——而失败表现是"文件不存在"，不是"共享没生效"，很难诊断。

---

## 附：一句话速查

| 问题 | 答案 |
|---|---|
| 我在 main 写的 probe，已经存在的 dev workspace 能用吗？ | **不能**，只在 `new` 时复制一次（5.2） |
| 我在 dev workspace 写的 probe，会污染身份吗？ | 不会，被忽略的文件不在指纹里 |
| 我改了 driver，指纹会变吗？ | **不会**，driver 被忽略（5.1），改了要重跑所有臂 |
| 我改了 `docs/`、`notes/`、`tests/` 或某个 `.md`，指纹会变吗？ | 不会，它们被排除在指纹之外 |
| workspace 里跑出的产物在哪？ | **在 main 的 `outputs/`**（5.3） |
| `standalone/` 的脚本会被提交吗？ | 不会，`experiments/**/*.py` 在任意深度都被忽略，也会随 `new` 复制 |
