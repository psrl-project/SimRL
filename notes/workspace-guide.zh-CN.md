# workspace 指南：从为什么需要它，到 git 底层怎么实现

这份文档面向"会用 git 提交，但对 worktree、checkout 不熟"的读者，从动机讲起，一直讲到每条命令在 git 里到底做了什么。文中所有命令输出都是在一个一次性仓库里真实运行得到的（仓库路径用 `<repo>` 代替），不是编的。

代码在 `workflow/_shared/scripts/workspace/`，命令入口是 `python workflow/_shared/scripts/workspace`（一个目录，不带 `.py`）。下文把 `workspace <子命令>` 当作 `python workflow/_shared/scripts/workspace --root <repo> <子命令>` 的简写。权威的、逐条的约定写在 `workflow/README.md` 的 "Code identity" 一节，这份文档负责把它讲明白。

---

## 1. 动机：一个数字，是哪份代码跑出来的？

做仿真实验，你会得到一个数，比如"这个调度策略比基线快 6%"。一周后有人问：**这个数是哪份代码跑的？** 如果答不上来，这个数就不可信：可能是你改到一半的代码，可能是别人刚好在同一个目录里改了别的东西，也可能根本不是你以为的那份。

为什么这个问题在这个仓库里特别难回答？有三个事实叠在一起。

**事实一：Python 的包被"钉死"在一个目录。** conda 环境里用 editable install 安装了 `srl`，它把 `srl` 这个包名固定映射到一个目录。看真实输出：

```
$ python -c "import srl; print(srl.__file__)"        # 在 alpha 目录里
<repo>/workflow/_shared/workspaces/alpha/srl/__init__.py

$ cd /tmp && python -c "import srl; print(srl.__file__)"   # 换个目录
/tmp/simrl-breakpoint-s2/srl/__init__.py
```

第一条之所以拿到当前目录的代码，是因为 `python -c` 会把当前目录放进搜索路径。**换到别处，`import srl` 拿到的是那个固定目录里的代码，和你当前在哪个文件夹无关。** 如果你在 A 目录改了代码，却在 B 目录启动脚本，跑的是哪份？没法保证。

**事实二：长任务一跑几个小时，期间别人（或另一个 session）改了 `srl/`，这个任务读到的代码就变了。** 仓库的 `lessons.md` 里记着一次真实事故：一个没提交的 `simulator.py` 改动在 sweep 跑到一半时落盘，后来重放这批结果时保真检验过不了。

**事实三：实验脚本被 `.gitignore` 忽略了，所以不在任何 commit 里。** 每个实验都有一个一次性的入口脚本（我们叫 **driver**），写在 `workflow/validate/experiments/*.py` 和 `workflow/analysis/experiments/*.py`。它们几百行、一直在改，如果全提交进历史，`main` 会被淹没，所以默认忽略。代价是：一个 commit 里**没有**当时用的那个 driver。

三件事合起来，得出需求：

> 每次运行，需要一个**只含有某一个确定状态的代码**的目录，运行在里面，并把"这是哪份代码"记进结果。

这个目录，我们叫 **workspace**（或者主 checkout 本身，叫 **root**）。"这是哪份代码"的答案叫**指纹**（fingerprint）。整套工具就是围绕它们做的。

---

## 2. 先把 git 的几个词讲清楚（小白向）

后面所有设计都建立在这几个词上，请先看懂。

| 词 | 一句话 | 类比 |
|---|---|---|
| **commit** | 项目在某一刻的完整快照，加上"谁、何时、为什么"。创建后不可修改，有唯一编号（sha，一串 40 位十六进制） | 存档点 |
| **branch（分支）** | 一个可以移动的名字，指向某个 commit。你提交时它会往前走 | 书签 |
| **checkout（名词）** | 磁盘上一个能打开、能改的文件夹，里面是某个 commit 的文件 | 摆在桌上的那摞纸 |
| **checkout（动词）** | `git checkout 某分支`：把这个文件夹里的内容换成那个分支的 | 从档案柜换一摞纸到桌上 |
| **worktree** | git 的一项功能：**同一个仓库可以同时有多个文件夹，各自检出不同的分支**，共用一份 `.git` 数据 | 同一本书同时摊开好几页 |

### 2.1 一个仓库里其实有两类文件

用真实的例子看。仓库里只有三个被跟踪的文件：

```
$ git ls-files
.gitignore
srl/__init__.py
workflow/validate/experiments/smoke.py
```

现在在磁盘上放一个 driver：

```
$ printf 'print("one-off experiment driver")\n' > workflow/validate/experiments/my_exp.py
$ git status --short | wc -l
0                                      ← git 说"没有任何改动"
$ git check-ignore -v workflow/validate/experiments/my_exp.py
.gitignore:6:workflow/validate/experiments/**/*.py	workflow/validate/experiments/my_exp.py
```

**文件明明在磁盘上，`git status` 却说干净。** 因为它命中了 `.gitignore` 第 6 行（真实仓库里是另一个行号），git 对它"视而不见"：不算改动、`git add -A` 也加不进去、不会进任何 commit。

所以仓库里有两类文件：

- **被 git 管的**：代码、测试、文档。随 commit 走。
- **被 git 忽略的**：实验 driver、`outputs/`（结果，几十 GB）、`third_party/`（外部库）。不随 commit 走。

**workspace 的核心难点就在这里：被 git 管的代码，可以用指纹钉住；被 git 忽略的东西，只能要么复制、要么链接，而且不进指纹。** 后面会看到工具怎么做。

### 2.2 worktree 到底是什么

```
$ git worktree list
<repo>                                    da39a5c [main]
<repo>/workflow/_shared/workspaces/alpha  da39a5c [ws/alpha]
```

两个文件夹，各自在各自的分支上。看看第二个文件夹里的 `.git`：

```
$ cat <repo>/workflow/_shared/workspaces/alpha/.git
gitdir: <repo>/.git/worktrees/alpha
```

**它不是一个目录，而是一个只有一行的文本文件**，告诉 git"真正的仓库数据在那边"。所以：

- 所有 worktree **共用同一份对象库**（commit、文件内容），不重复占空间；
- 每个 worktree 有自己的工作文件、自己的当前分支；
- **同一个分支同一时间只能在一个 worktree 里被检出**。

这就是 workspace 的底层：**一个 workspace 就是一个 git worktree，外加一些约定**。

---

## 3. 设计：两个概念，一套规则

只有两个词需要你记住：

- **workspace**：一个目录，里面是某个 commit 的代码，加上它自己的被忽略脚本，加上指向共享数据的链接。
- **指纹**：这个目录里代码的哈希。相同内容，相同指纹。

workspace 只有一类，**dev workspace**：你"开发"用的，要在里面反复改代码、提交；有分支，叫 `ws/<名字>`；只有人同意了才删。

另外还有 **root**，就是你平时的主 checkout（仓库本身）。它是所有 dev workspace 的根，也可以直接在里面跑命令。

### 3.1 为什么对比实验不该直接在 root 里跑？

因为 root 是"活的"：你、别的 session、自动脚本随时在改它。**无法保证一次运行期间它不变。** 所以：

- `run root` 在 root 里原地跑，跑之前算一次指纹，跑完再算一次；两次不一样，就说明代码在命令运行期间被人改了，结果不能认。
- `run <名字>` 在 dev workspace 里原地跑，做法一样。dev workspace 是你专门开的，约定"跑的时候不去改它"，所以几乎不会被打扰。

两种都是**原地跑**，不拍快照，不复制。区别只在谁有可能改动目录。一组对比实验用 dev workspace，一次性的小命令用 root。

---

## 4. 逐个概念看 git 在底层做了什么

### 4.1 指纹：一棵"当前工作状态"的树

目的：得到一个值，**内容相同就值相同，内容不同就值不同**，而且不留下任何东西。

```
$ cd workflow/_shared/scripts && python -m workspace.identity --root <repo> fingerprint
370e85ab39a66e5240cccd26640cad6f695efaa7
$ （再算一次，内容没变）
370e85ab39a66e5240cccd26640cad6f695efaa7        ← 一模一样

$ echo 'a draft' > <repo>/notes/draft.md; echo 'doc' > <repo>/docs/note.md   # 改文档和笔记
370e85ab39a66e5240cccd26640cad6f695efaa7        ← 没变

$ echo '# edit' >> <repo>/workflow/validate/experiments/my_exp.py            # 改被忽略的 driver
370e85ab39a66e5240cccd26640cad6f695efaa7        ← 也没变

$ echo 'EXTRA = 1' >> <repo>/srl/__init__.py                                 # 改源码
8c56f3d5fa28b60311472caea9192b538d56936f        ← 变了

$ git ls-tree -r --name-only 8c56f3d5fa28b60311472caea9192b538d56936f
.gitignore
srl/__init__.py
workflow/validate/experiments/smoke.py
```

指纹就是一棵 git **树对象**的哈希：被跟踪的文件，加上没被忽略的未跟踪文件，但**不含** `docs/`、`notes/`、`tests/` 和所有 `*.md`。上面最后一条能看到：`notes/draft.md`、`docs/note.md` 不在里面，被忽略的 `my_exp.py` 也不在里面。

为什么要排除那几类？它们改了不会改变一次运行做什么；而 root 是共享的，别的 session 在运行期间写一篇笔记，不应该让你的运行作废。

git 层面它做了这几步（见 `identity.py` 的 `working_tree` 和 `fingerprint`）：

1. 用一个**临时的 index 文件**（不动你真正的暂存区）：`git read-tree HEAD` 先把 HEAD 的内容读进去；
2. `git add -A`：把所有"没被忽略"的改动和新文件加进去；
3. `git rm --cached -r --ignore-unmatch -- docs notes tests '*.md'`：把排除的路径从这份临时 index 里去掉（放在 `add -A` 之后，所以不管它来自 HEAD 还是工作目录都会去掉）；
4. `git write-tree` 得到一棵树，它的哈希就是指纹。

注意：**不做 commit，不写 ref，不移动你的任何分支，不改你的暂存区。** 所以没有任何东西"保管"这个指纹。它只回答两个问题："这两个结果是不是同一份代码跑的"和"这条命令运行期间代码有没有动过"。一个大于 20MB 的未跟踪、未忽略文件会让它直接报错（否则每次运行都很慢），挪走或加进 `.gitignore` 即可。

> 因为指纹是一棵树，两个指纹可以直接交给 `git diff` 列出"哪些文件变了"。运行后检查报出的路径就是这么来的。

### 4.2 dev workspace 的创建（`new`）

```
$ workspace new alpha --from root --why "try a bigger gate"
<repo>/workflow/_shared/workspaces/alpha
```

底层依次做了：

1. 在注册表锁里检查：名字合法（小写字母、数字、连字符，不是 `root`）、没用过（关掉的也算）、没超过 `max_live`（默认 8）；父亲是 workspace 的话，它必须在自己的分支上、没有未提交的改动；
2. `git branch ws/alpha <父亲的HEAD>`：先建分支。`git branch` 对已存在的分支会**原子地拒绝**，所以"调用成功了"就等于"这个分支是我刚建的"；
3. `git worktree add -f -f -q <路径> ws/alpha`：把这个分支检出到新目录；
4. **link（链接）**：把 `outputs/`、`third_party/*`、`examples/workload/*.jsonl` 做成**符号链接**指向主 checkout（它们几十 GB，只链不拷）；
5. **copy（复制）**：把父亲那里被忽略的实验脚本（`workflow/{validate,analysis}/experiments/**/*.py`）**复制**过来，**只复制这一次**；
6. 写注册表 `WORKSPACES.md`。

做完后它长这样：

```
$ ls -A workspaces/alpha
.git
.gitignore
outputs
srl
workflow
$ ls workspaces/alpha/workflow/validate/experiments/
my_exp.py
smoke.py                     ← 被忽略的 my_exp.py 被复制过来了
$ ls -l workspaces/alpha/outputs
lrwxrwxrwx 1 root root 20 ... workspaces/alpha/outputs -> <repo>/outputs
```

注册表是一个**给人读的、也能被程序严格解析的 markdown**，在主 checkout 里（被 `.gitignore` 忽略，所有 worktree 共用一份）：

```
$ cat workflow/_shared/WORKSPACES.md
# Workspaces
max_live: 8

## alpha
- parent: root
- branch: ws/alpha
- path: workflow/_shared/workspaces/alpha
- status: active
- created: 2026-11-21T17:15:35+00:00
- last_used: 2026-11-21T17:15:35+00:00
- forked_at: 9ad6ea113cc5b410d3919ebdf6ba12a91fc80faa     ← 从哪个 commit 分出来的
- frozen_head:
- closed_at:
- result:
- why: try a bigger gate                                    ← 为什么开它

### Notes
- 2026-11-21T17:15:35+00:00 raised the gate cap to 96       ← note 追加的一行
```

**为什么要有这个注册表？** git 自己不记"这个分支是从哪个 worktree 派生的"，`git worktree list` 也不记"为什么开它"。注册表补上这两件事：父子关系、每个 workspace 的开启理由和你随手记下的笔记（用 `note` 追加，写在 `### Notes` 下面）。它不存"改了哪些 commit、哪些文件"这类能从 git 算出来的东西：`ls` 和 `merge` 的计划每次都现算。

**失败了怎么办？** `new` 在创建中途失败（比如磁盘配额满），会把已建的 worktree 和分支撤回，注册表保持原样。（`git worktree add -b` 在检出失败时会把分支留下，所以这里改成"先 `git branch`、再 `git worktree add`"，让工具清楚"哪个分支是我建的"。）

### 4.3 从 workspace 再派生一个子 workspace

```
$ workspace new beta --from alpha --why "continue from alpha"
$ workspace ls
name   kind  parent  status  frozen  clean  ahead  idle_days  why                  problem
root   root  -       -       -       -      -      -          -                    -
alpha  dev   root    active  yes     yes    1      0.0        try a bigger gate    -
beta   dev   alpha   active  no      yes    0      0.0        continue from alpha  -
```

（先在 alpha 里提交了一个 commit，所以 `ahead` 是 1。）

规则：

- 要从 alpha 派生，**alpha 必须没有未提交的改动**（子 workspace 从它的 HEAD 分出去，未提交的东西带不过去）；
- 有活着的孩子的 workspace 就被**冻结**（`frozen yes`）：约定不再往它上面提交，因为孩子是从它的某个 commit 分出来的，它再往前走，孩子的"父亲是谁"就说不清了；
- 一个父亲可以有多个孩子。

> 注意"冻结"是**靠检测，不是靠阻止**：git 做不到"禁止某个 worktree 提交"。下面是在有孩子的 `delta` 里手动提交之后 `check` 的真实输出，它能发现，但拦不住你：
>
> ```
> $ workspace check
> 'delta' is frozen at da39a5c5ff6f but its head is 97bbd48620b2.
> 0 other worktrees of the repository are not workspaces and were not touched.
> ```

### 4.4 运行（`run`）：只有一种形式

```
$ workspace run alpha -- python workflow/validate/experiments/smoke.py
workspace: running on 4b11dc6b6096ac3cc1a2bd6b3f308a35e26dbafc
driver sees srl.WHO = alpha edit       ← 看到的是 alpha 里改过的代码

$ workspace run root -- python workflow/validate/experiments/smoke.py
workspace: running on 370e85ab39a66e5240cccd26640cad6f695efaa7
driver sees srl.WHO = v1               ← root 没动，看到的是原来的
```

| 命令 | 在哪跑 | 身份 |
|---|---|---|
| `run root -- <命令>` | 主 checkout，原地 | 命令启动前对它算的指纹 |
| `run <名字> -- <命令>` | dev workspace 本身，原地 | 命令启动前对它算的指纹 |

只有这一种写法：目标要么是 `root`，要么是一个活着的 dev workspace 的名字，命令写在 `--` 后面。

`run` 在启动命令前做了这些事（`run.py`、`identity.launch`）：

1. 对 dev workspace，先把它缺的共享链接补上（比如主 checkout 后来才有的 `outputs/`）；
2. 对目标算指纹 → `F0`（打印 `workspace: running on F0`）。dev workspace 此时还写一个记着 `F0` 的运行标记；
3. 把命令的**工作目录设成这个目录**，把它放在 `PYTHONPATH` **最前面**（压住 editable install 的固定映射）；
4. 设两个环境变量：`SIMRL_CODE_FINGERPRINT=F0`、`SIMRL_CODE_ROOT=<目录>`；
5. 启动命令。结果里记的 `code.fingerprint` 就是 `F0`，`code.root` 就是这个目录。

**这就是第 1 节"事实一"的解法**：bare 地跑脚本，`import srl` 不保证是哪份；经过 `run`，`PYTHONPATH` 把目录放最前，`import srl` 一定拿到里面的代码。看看不经过 `run` 会怎样：

```
$ python workflow/validate/experiments/smoke.py      # 在 alpha 里，bare
AttributeError: module 'srl' has no attribute 'WHO'
```

（它加载到了别处的 `srl`，所以报错。）这就是为什么写进文档的命令**必须**是 `workspace run ... -- <命令>` 这种形式。

### 4.4.1 命令跑完之后：检查"代码有没有保持不变"

命令跑完，`run` 再算一次指纹 `F1`：这个目录在命令运行期间有没有被改动？如果改了，结果就**不能**说是"F0 那份代码"产出的。

```
$ workspace run alpha -- bash -c 'echo hi > stray.txt'
workspace: running on 4b11dc6b6096ac3cc1a2bd6b3f308a35e26dbafc
The code changed while the command ran: stray.txt. The results are not tied to 4b11dc6b6096ac3cc1a2bd6b3f308a35e26dbafc. Write results under outputs/.
exit=70
```

**退出码 70** 表示"这次运行期间代码变了"，无论命令自己退出码是什么。比较 `F0` 和 `F1`，不同就用 `git diff --name-only F0 F1` 列出变了的路径（最多报 5 个）。

比较的是**内容**，不是 HEAD：命令只是把工作区里本来就有的东西提交了，内容没变，不算改动。

> **重要**：这个检查**只发现，不阻止**。它看不到"改了又改回去"，看不到被 git 忽略的文件（比如 `.log`、`.jsonl`、实验脚本），也看不到 `docs/`、`notes/`、`tests/`、`*.md`。要把结果写到 `outputs/` 或绝对路径，不要写进 workspace。

### 4.5 实验脚本：新建时复制一次，之后谁也不刷新

```
$ echo 'print("late driver")' > <repo>/workflow/validate/experiments/late.py   # alpha 建好之后，才写进 root
$ ls workspaces/alpha/workflow/validate/experiments/
my_exp.py
smoke.py                               ← 没有 late.py

$ workspace run alpha -- python workflow/validate/experiments/late.py
workspace: running on 4b11dc6b6096ac3cc1a2bd6b3f308a35e26dbafc
python: can't open file '<repo>/workflow/_shared/workspaces/alpha/workflow/validate/experiments/late.py': [Errno 2] No such file or directory
exit=2
```

`late.py` 是 alpha **建好之后**才写进 root 的、被忽略的 driver。alpha 里没有它，这是对的：一个 workspace 是自成一体的，不会再从别处补东西进来。想让 alpha 有它，就在 alpha 里写。

规则很简单：

- **被忽略的实验脚本**（`workflow/{validate,analysis}/experiments/**/*.py`，包括 `probes/`、`readers/`、`figures/`、`standalone/`）：`new` 的那一刻从父亲**复制**，之后各管各的。工具不区分 driver 和 plugin，因为没有任何东西记录它们，也就不需要区分；
- **被忽略的共享大数据**（`outputs/`、`third_party/*`、`examples/workload/*.jsonl`）：**链接**到主 checkout，从不复制；
- 探针、reader、figure 和 standalone 脚本，都是从**命令所在的 workspace** 里加载的。

一个后果要知道：这些脚本被忽略，所以**不在指纹里**。

```
$ workspace run alpha -- bash -c 'echo "# edit in alpha" >> workflow/validate/experiments/my_exp.py'
workspace: running on 4b11dc6b6096ac3cc1a2bd6b3f308a35e26dbafc
exit=0                                 ← 改了 driver，指纹没变，也不报 70
```

所以改了 driver 之后，对比实验的每一个臂都要重跑；同一个指纹并不保证 driver 是同一版。结果行里的 `rerun.script` 记着用的是哪个 driver，把它的内容和结果放在一起保存。

### 4.6 一份旧结果还能不能再看：指纹对得上才行

`rerun`（重新跑一条 validate 结果行）和 `zoom`（重新跑一段 bundle）都会先拿结果里记的 `code.fingerprint` 和当前进程被钉到的指纹比。下面是在 alpha 里改了一行源码（未提交）之后的真实输出：

```
$ workspace run alpha -- python check_row.py     # check_row.py 只做一件事：调 identity.same_code({"fingerprint": <改之前的指纹>}, "Row smoke/base") 并打印报错
workspace: running on 35d0a6d4ce183459f8f966ec4a06572f234425f4
Row smoke/base was produced on code 4b11dc6b6096 but this process is pinned to 35d0a6d4ce18. The code of this workspace changed after that output was produced, so a diagnosis built on it would describe other code. Produce the output again on the current code.
```

结论：**一份输出只有在它的 workspace 还保持着产出它的那份代码时，才能再被检查。** 代码一变，`rerun` 和 `zoom` 就停下，答案是在当前代码上把输出重新产出一遍。没有"凭 commit 重放旧结果"这回事：指纹不是 commit，没有任何东西替你保管旧代码。workspace 被 `merge` 或 `discard` 之后目录就没了，里面记的结果行只能在指纹相同的另一个 workspace 里再被检查。

### 4.7 关闭：`merge` 和 `discard`

dev workspace 的结局只有两种。两个命令都**先出计划，不加 `--yes` 什么都不改**；用户看过计划并同意，才加 `--yes` 再跑一次。

```
$ workspace merge beta
Merge 'ws/beta' into 'alpha' ('ws/alpha'), which moved 0 commits since the fork at e1202f4. What 'beta' would bring in:
1 commit since the fork at e1202f4, last at 2026-11-21T12:24:41+08:00
  5aecc29 beta edit
M srl/__init__.py
Siblings of 'beta' that stay frozen: none. 0 bytes of local trace data at /tmp/simrl_analysis/beta will be removed.

$ workspace merge beta --yes          # 做完之后再打印同一份计划
$ workspace ls
name   kind  parent  status  frozen  clean  ahead  idle_days  why                  problem
root   root  -       -       -       -      -      -          -                    -
alpha  dev   root    active  no      yes    3      0.0        try a bigger gate    -
beta   dev   alpha   merged  no      -      -      -          continue from alpha  -
```

`merge` 把一个干净的叶子合进它的**直接父亲**，用 `git merge --no-ff`，一条能用一个命令撤销的合并提交；成功后删它的 worktree、分支和本机上的 trace 目录，注册表里这个条目标成 `merged`，并在父亲的笔记里记一行。会冲突的合并在计划阶段就被拒绝，并告诉你在别的 session 里怎么解决。

```
$ workspace discard alpha
No uncommitted changes.
3 commits exist only on 'ws/alpha':
  a072825 Merge ws/beta: continue from alpha
  5aecc29 beta edit
  e1202f4 alpha edit
They become unreachable once the branch is removed.
0 bytes of local trace data at /tmp/simrl_analysis/alpha will be removed.

$ workspace discard alpha --yes       # 做完之后再打印同一份计划
$ workspace ls
name   kind  parent  status     frozen  clean  ahead  idle_days  why                  problem
root   root  -       -          -       -      -      -          -                    -
alpha  dev   root    discarded  no      -      -      -          try a bigger gate    -
beta   dev   alpha   merged     no      -      -      -          continue from alpha  -
$ git worktree list && git branch
<repo>  da39a5c [main]
* main
```

`discard` 要的条件比 `merge` 少：workspace 里可以有未提交的改动，也不必在自己的分支上；但必须是叶子，且没有命令在里面运行。计划会逐条列出"只存在于这个分支上的 commit"和"会丢掉的未提交路径"，因为分支一删它们就不可达了。**没有任何东西保管被丢掉的代码**，所以必须用户先看计划、点头。

### 4.8 `allows`：一个 agent 在这个目录里能写哪些路径

```
$ workspace allows --cwd <repo>/workflow/_shared/workspaces/beta srl/__init__.py
（无输出，退出码 0：可以写）
$ workspace allows --cwd <repo>/workflow/_shared/workspaces/beta outputs/x.json
The path outputs/x.json resolves to <repo>/outputs/x.json, outside the workspace 'beta' at <repo>/workflow/_shared/workspaces/beta.
（退出码 2）
$ workspace allows --cwd <repo> srl/__init__.py
The directory <repo> is in the main checkout, root, where no agent writes. Work in a dev workspace.
（退出码 2）
```

只有活着的、是叶子、没有命令在里面运行的 dev workspace 内部的路径才返回 0。通过 `outputs` 链接写出去，解析后落在主 checkout 里，所以被拒。`allows` 只是对"此刻"做一次判断，不加锁，也看不到命令实际写了什么。

---

## 5. 各种操作速查

| 我想… | 命令 |
|---|---|
| 在 root 当前状态上跑一个一次性命令 | `workspace run root -- <命令>` |
| 一组对比实验（要用**同一份**代码） | 开一个 dev workspace，每个臂都 `workspace run <名字> -- <命令>`，最好放进同一次 `run` |
| 开一个开发分支反复改 | `workspace new <名字> --from root --why "<一句话>"` |
| 从某个 dev workspace 再派生 | `workspace new <名字> --from <父亲> --why "..."` |
| 在 dev workspace 里跑 | `workspace run <名字> -- <命令>` |
| 看现在有哪些 workspace | `workspace ls`（加 `--json` 给程序读） |
| 看哪些叶子可以合并或丢弃 | `workspace candidates`（闲置最久的在前） |
| 给这个 workspace 记一条笔记 | `workspace note <名字> "<文本>"` |
| 检查注册表和 git、磁盘是否一致 | `workspace check`（有问题退出码 1，并给出怎么清） |
| 合并一个叶子到它的父亲 | `workspace merge <名字>` 看计划，用户同意后 `--yes` |
| 丢弃一个叶子 | `workspace discard <名字>` 看计划，用户同意后 `--yes` |
| 问某个 agent 能不能写这些路径 | `workspace allows --cwd <目录> <路径> ...` |
| 只想看一个目录的指纹 | `cd workflow/_shared/scripts && python -m workspace.identity --root <目录> fingerprint` |
| 指定别的仓库 | 在子命令**前**加 `--root <某个 checkout>` |

### 一组对比实验为什么要放在同一个 workspace 里

指纹是**每次运行**算的。同一个 workspace 里的两条命令，中间没人改代码，指纹就相同，gate G5（"同一组对比必须同一份代码"）检查的正是这一点。如果几条命令分散在 root 里跑，只要中间 root 里有任何改动（别人的一次提交、一份新写的源码），它们就会拿到**不同的指纹**，G5 在算力花完之后才失败。所以：**一组对比的所有臂，在同一个 workspace 里跑，中间不改源码；能放进同一次 `run` 最好，这样运行后的检查会把中途的改动报成退出码 70。** 改 `docs/`、`notes/`、`tests/` 和 `*.md` 不算。

### 退出码

| 码 | 含义 |
|---|---|
| 0 | 成功（`run`：命令成功，且代码保持不变） |
| 1 | workspace、注册表或 git 出错；`check` 发现问题；`merge` 或 `discard` 被拒绝（`merge` 遇到冲突也是 1） |
| 2 | 命令行用法错误；`allows` 拒绝，或者出了错没法判断 |
| 3 | `new` 时活着的 workspace 已达 `max_live` |
| 70 | `run`：运行期间代码变了（结果不能认作那个指纹的） |
| 126 / 127 | 命令不能执行 / 找不到 |
| 128+n | 命令被信号 n 杀死 |

### 环境变量

`SIMRL_ENV_HOME`：放 `env/simrl.sh` 的那个目录（在仓库上一层）。preflight 和 `run_sim.py` 用它来 source 环境。**没设或设错是报错，没有默认值。**

`SIMRL_CODE_FINGERPRINT`、`SIMRL_CODE_ROOT`：`run` 替命令设的，分别是指纹和目录。命令不需要自己设。

---

## 6. 可能出问题的场景，和怎么办

### 6.1 `check` 报"某某 workspace 的目录丢了"

```
$ workspace check
'delta' is frozen at da39a5c5ff6f but its head is 97bbd48620b2.
The directory of 'gamma' is missing or is not a worktree: <repo>/workflow/_shared/workspaces/gamma.
0 other worktrees of the repository are not workspaces and were not touched.
```

（这是我把 `gamma` 的目录手动挪走后的真实输出，第一行是上面 4.3 里手动提交造成的冻结偏离。）`check` **只报告，从不自动修复**。

### 6.2 想删掉一个 dev workspace

用 `workspace discard <名字>`（见 4.7）：**先出计划给用户看，用户同意后再加 `--yes`**。如果 `discard` 被 `kill -9` 在"删完 worktree 和分支"与"关掉注册表条目"之间打断，条目还是 active，目录和分支已经没了，`check` 会点名这种残留；再跑一次 `discard <名字> --yes` 就能把条目关掉。

**绝对不要用 `git worktree prune`。** 它会删掉"本机上目录不存在"的**所有** worktree 登记，包括别的机器上还活着的（这个仓库的 `.git` 在共享盘上，十几台机器/session 共用）。工具里的代码有一个自动化测试保证它永远不会调用 prune。

### 6.3 `new` 报"路径已存在"

工具会告诉你怎么清。如果那个路径是**符号链接**，只会让你 `rm` 那个链接本身，不会给 `git worktree remove`（因为 git 会顺着链接去删它指向的那个目录，可能是另一个 workspace，这个在审查里真实复现过）。

### 6.4 一个运行标记被留下了

`run <名字>` 在命令运行期间在 `workflow/_shared/workspaces/.runs/` 里放一个标记，让 `merge`、`discard` 和派生子 workspace 在命令还在跑时拒绝。命令被 `kill -9` 杀掉，标记就留在盘上。下面是我这样杀掉一个 `run gamma -- sleep 300` 之后 `check` 的真实输出：

```
$ workspace check
'delta' is frozen at da39a5c5ff6f but its head is 97bbd48620b2.
A run marker no longer describes a running command: <repo>/workflow/_shared/workspaces/.runs/gamma.612739.0a771b03.json (The process 612739 of this host is gone). Remove it with rm <repo>/workflow/_shared/workspaces/.runs/gamma.612739.0a771b03.json when no command is running there.
0 other worktrees of the repository are not workspaces and were not touched.
```

它只报告，不删。确认没有命令在那里运行，再照它给的 `rm` 命令删掉。另一台机器上留下的标记，工具没法查进程，超过 48 小时才会被报成陈旧。`run root` 不放标记。

---

## 7. 已知限制（诚实清单）

- **运行后检查只发现，不阻止。** 命令运行期间你手动编辑 workspace，工具拦不住，只会在退出时发现并报 70（代价是这次结果作废）。
- **"改了又改回去"看不到。** 一次运行里改某个文件、又改回来，两次指纹一样。
- **被忽略的文件不在指纹里，包括实验脚本。** 改了 driver，指纹不变。`docs/`、`notes/`、`tests/` 和 `*.md` 也不在。
- **`__pycache__` 不在指纹里。** 一个伪造的 `.pyc` 能让 Python 执行与源码不符的代码。正常运行不会产生这种文件。
- **注册表不在 git 里。** 丢了的话父子关系没法从 git 恢复，靠 `WORKSPACES.md.bak` 和 `check`。
- **跨机器的文件锁没验证。** 不要从两台机器同时操作注册表。
- **`kill -9` 落在"建好 worktree"和"写进注册表"之间**，会留下一个没人登记的 worktree 和分支。`check` 会点名并给出清理命令，`new` 在清掉之前不会重用这个名字。
- **运行标记只是建议，不是锁。** 它只让 `merge`、`discard` 和派生子 workspace 拒绝，不阻止任何写入。
- **`/tmp/simrl_analysis/` 下的 trace 只增不删。** `merge` 或 `discard` 只删这台机器上那个 workspace 的 trace 目录。
- **一个主脚本如果不在这个仓库的任何 checkout 里，会被身份检查接受**（为了让安装在系统里的 `pytest` 能用，身份检查只看 `srl` 和它的引擎从哪来）。`SIMRL_CODE_FINGERPRINT` 如果有人手设，没人检查它是不是真指纹。
- **一次指纹拒绝大于 20MB 的未跟踪、未忽略文件。**
- **`git gc` 会在三个月后自己清理"目录缺失"的 worktree 登记。** 这个共享仓库里必须设置 `git config gc.worktreePruneExpire never`（这一步已经做了）。
- **`allows` 只判断"此刻"的一次调用。** 两个 agent 被派到同一个 workspace，各自单独问都会得到"可以"。它也看不到命令实际写了什么。
- **仓库里如果留着早期版本产生的引用或目录**（`refs/` 下的一批旧引用，以及 `workflow/_shared/workspaces/` 下旧的子目录），现在的工具既不读取它们也不会删除它们，可以由人手动删除。

---

## 8. 代码地图（想读代码从哪开始）

在 `workflow/_shared/scripts/workspace/`（一个包，`python workflow/_shared/scripts/workspace` 运行 `__main__.py`）：

| 文件 | 做什么 | 依赖 |
|---|---|---|
| `git.py` | 纯 git 机制：`run_git`、`file_lock`、`list_worktrees`、`create_branch`、`add_worktree`、`remove_worktree`、`merge_no_ff`。**没有任何 prune** | 无 |
| `registry.py` | 只负责注册表文件的解析、渲染、检查不变量。**不碰 git**，所以能脱离 git 单测 | 无 |
| `identity.py` | 指纹 `fingerprint`、`launch`（设 `PYTHONPATH` 和环境变量）、代码身份 `launched_identity`、`same_code`、`scratch_root` | `git`、`registry` |
| `store.py` | workspace 住哪、注册表怎么读写（加锁、`.bak`、原子替换） | `git`、`registry` |
| `summary.py` | 一个 workspace 相对某个 commit 改了什么，**现算**，从不存 | `git` |
| `placement.py` | `copy_ignored`（复制被忽略脚本，只在新建时）、`link_shared`（做符号链接） | `git`、`identity` |
| `run.py` | `run`：算指纹、启动、运行标记、运行后比较、退出码 70 | `git`、`identity`、`placement`、`registry`、`store` |
| `guard.py` | 为什么不能派生、为什么不能合并、一个 agent 能写哪里（只读） | `git`、`registry`、`run`、`store` |
| `dev.py` | `new`、`ls`、`candidates`、`check`、`note` | `git`、`guard`、`placement`、`registry`、`run`、`store`、`summary` |
| `close.py` | `merge` 和 `discard`：先计划，`--yes` 才做 | `git`、`guard`、`identity`、`registry`、`run`、`store`、`summary` |
| `__main__.py` | **只有命令行**（argparse） | `close`、`dev`、`git`、`guard`、`identity`、`registry`、`run`、`store` |

**为什么拆这么多文件？** 原来是一个 1100 行的文件，职责混杂。拆开后每个文件一个责任，依赖方向单向、无环。`git.py` 特意设计成"只有机制，没有策略"：它知道怎么建、删 worktree，但**从不决定能不能删**，这个决定属于调用者。

---

## 9. 设计背后的几个取舍（为什么是这样）

**为什么 workspace 不直接用 git 分支加 `cp -r`？** 复制整个仓库太慢太占空间。worktree 共用对象库，建一个只需检出文件，几秒。

**为什么身份是一个指纹，不是一个 commit？** commit 要写进历史、要有人保管，被忽略的 driver 又进不去。指纹只是一棵树的哈希，不留任何东西，只回答"是不是同一份"。代价是：没有什么东西替你保管旧代码，旧结果只能在代码还没变的 workspace 里再被检查；代码变了，就重新产出。

**为什么被忽略的脚本只在 `new` 时复制一次？** 这些脚本是一次性的实验夹具，没有任何东西记录它们的版本，所以没有"正确的那一版"可以刷新成。复制一次让 workspace 自成一体，谁写的谁负责；不复制第二次，就不会出现"悄悄用了别处新写的脚本"。代价：它们不在指纹里，改了要重跑所有臂。

**为什么 `outputs/` 是符号链接，不是复制？** 它几十 GB。链接让所有 workspace 共享结果目录。代价是：两个 workspace 写同一个实验名会互相覆盖，要靠实验名区分结果。

**为什么注册表是 markdown 而不是数据库？** 要给人读，要能直接编辑，要能在任意机器上用文本工具看。代价是它不在 git 里，所以要 `.bak` 和 `check`。它只存 git 算不出来的东西（父子关系、为什么开它、笔记），能算出来的（改了哪些 commit、哪些文件）每次现算，不存，就不会过期。

**为什么 `merge` 和 `discard` 先出计划、`--yes` 才做？** 合并和删除都不能反悔：被丢掉的 commit 一旦分支删掉就不可达。让计划先给用户看，同意后才执行，是这两个命令唯一的安全阀。

**为什么检查靠"拒绝加事后检测"，不是真的锁住 workspace？** git 没法按 worktree 禁止写入。能做到的是：工具自己的路径不去改，跑完比较，变了就把结果标成不可信。
