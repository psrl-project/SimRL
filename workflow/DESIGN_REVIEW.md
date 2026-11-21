# `workflow/validate` 与 `workflow/analysis`：设计解读

这是一份面向人读的解读笔记，不是框架本身的规范（规范在各自的 `SKILL.md`/`AGENT.md` 里）。目的是把现有设计讲清楚，并在最后给出完善建议。本文不修改任何代码或文档。

---

## 1. 这套系统在解决什么问题

SimRL 的核心产出是「某个调度/路由改动是否真的提升了端到端性能」这类判断。这类判断最容易出的错不是"仿真跑不动"，而是**悄悄作弊的对比**：基线用的是上一次的旧结果、处理的 workload 其实不一样、跑到一半就停了但分母也跟着变小了、新开关压根没接上代码路径却被当成"没有效果"的证据。

`workflow/` 下建了两个独立单元来堵这些漏洞，并把"判断是否变快"和"解释为什么变快/变慢"显式拆成两个不同的职责：

| 单元 | 回答的问题 | 绝对不做的事 |
|---|---|---|
| `validate` | 这个改动是否让端到端变快了？ | 不解释机制，只给通过门禁的数字 |
| `analysis` | 某一次真实运行里，时间都花在哪？是谁在等谁？ | 不声称任何"变快了"的结论 |

这是一个很克制的分工：`validate` 产出可信的速度数字，`analysis` 产出这个数字背后的机制解释，`validate` 永远不懂机制、`analysis` 永远不懂"这算不算赢"。这个边界在两份 `SKILL.md` 的"Non-negotiable"第一条里都写死了。

---

## 2. 目录结构与"四件套"

```
workflow/
├── README.md                  ← 全局约定（只有这一份，对两个单元都生效）
├── validate/
│   ├── SKILL.md                ← 入口：非负规则 + 六步工作流 + 红旗清单
│   ├── AGENT.md                ← 子代理 system prompt：输入契约/输出契约/停止条件/记忆规则
│   ├── CHECKLIST.md            ← 把 SKILL.md 的规则拆成可勾选的执行清单
│   ├── reference/               ← 事实表，SKILL.md 引用但不复述
│   │   ├── gates.md             ← 5 个硬门禁 + baseline discipline，每条写明"为什么"
│   │   ├── simulate.md          ← simulate.sh 的环境变量表、输出目录布局、已知缺口
│   │   ├── reading-results.md   ← SimResult 字段、可复用分析脚本一览
│   │   └── report.md            ← 报告模板（5 节固定结构）
│   ├── scripts/                 ← 确定性代码：preflight / run_sim / gates / collect / replayspec
│   ├── experiments/              ← 每次任务生成的实验脚本（gitignored，smoke.py 是种子模板）
│   ├── memory/lessons.md         ← 跨任务记忆，只记"坑"，不记结果数字
│   └── reports/                  ← 产出的报告（这个在 git 里能看到，不是 gitignored）
└── analysis/                    ← 结构完全对称，内容换成诊断相关的四件：
    ├── SKILL.md / AGENT.md / CHECKLIST.md
    ├── reference/metrics.md, report.md
    ├── scripts/preflight/pick_rows/rerun/diagnose.py
    ├── experiments/、memory/lessons.md、reports/
```

两个单元结构完全对称，这是故意的——`workflow/README.md` 的"Adding a unit"章节把这套四件套（SKILL/AGENT/CHECKLIST/reference + scripts + memory）定义成了新建任何单元时都要照搬的模板，不是 `validate`/`analysis` 各自演化出来的偶然结果。

### `.claude/` 里只放"指针"

```
.claude/agents/validate.md   →  frontmatter + 一行："Read workflow/validate/AGENT.md and follow it."
.claude/skills/validate/     →  同样只是指针
```

这是整个设计里我认为最值得注意的一个工程决定：**Claude Code 只在 `.claude/agents/*.md` 和 `.claude/skills/*/SKILL.md` 这两个固定路径下自动发现子代理和技能**,但真正的内容——规则、流程、模板——全部放在 `workflow/` 下用普通文件管理。`.claude/` 下的文件永远只有 frontmatter 加一行指针，不重复内容。好处是显而易见的：

- 规则的 diff 都发生在 `workflow/`，`.claude/` 几乎不用改,减少了"两份文档改了一份忘了另一份"的漂移风险。
- `workflow/` 下的文档是纯 Markdown + Python,可以独立被人读、被测试引用、被其他工具处理,不依赖 Claude Code 的发现机制。
- 子代理的 frontmatter 里 `skills: [validate]` 会预加载指针技能,指针技能又指回 `AGENT.md`,构成双重加载保证(作为独立 Task 被调用时读 `AGENT.md`,作为 Skill 被直接调用时读 `SKILL.md`,两条路径最终汇聚到同一份真实内容)。

---

## 3. `validate`：如何决定一个改动是否真的更快

### 3.1 五条不可谈判的基础规则

`SKILL.md` 开篇即规定(这是唯一固定的部分,其余"怎么切实验"都留给执行者自由发挥):

1. **必须是真实仿真器跑出来的数字**——不能用解析估计、微基准、单实例计时、部分重放代替。
2. **基线必须在同一个 session 里重新跑**,不能读旧结果文件当基线。
3. **消费集必须相同**——`consumed_groups == batch_size * n_versions`,且 `tokens_per_group` 在 1% 以内,否则这次比较是在跑不同的数据,速度数字没有意义。
4. **逐位相同 = 没接上**——处理臂如果和对照臂字节级相同,这是接线 bug,不是"改动没效果"。
5. **只报告通过门禁的结果**——门禁没过的点直接丢弃,不写进均值,也不"解释一下留着"。

这五条背后都是真实踩过的坑(`reference/gates.md` 每条门禁都配了"为什么存在"的说明,`SKILL.md` 末尾还专门列了一个"实践中出现过的失败模式"表,记录了一个只给出"这个开关是否提升性能"指令的 agent 真实犯过的四个错误,逐条对应到上面的规则)。

### 3.2 五个硬门禁(`reference/gates.md`)

| 门禁 | 检查什么 | 挡住的典型错误 |
|---|---|---|
| G1 运行完整 | `versions_done == n_versions`,无 livelock | 提前停止的分母缩小,速度可以无限好看 |
| G2 消费组数 | `consumed_groups == batch_size * n_versions` | 调度器卡住/舰队排空,不是真的快 |
| G3 单组 token 数 | 与对照臂同一点的 `tokens_per_group` 在 1% 内 | 调度器换了消费顺序,跑了更短的 mix |
| G4 处理臂不同于对照臂 | 不能逐位相同 | 开关没接上代码路径 |
| G5 代码一致 | `gate_same_code`:每一行都带 `code.fingerprint`,且全部相同 | 另一个 session 在 sweep 进行中改了 `srl/` 或原地重编了扩展,模型被偷换 |

另有一组"baseline discipline"(不是单点门禁,是对结果集合的约束):对照组必须同 session/同 workload/同 TP/同代码产出;静态上限(cap)必须在每个点重新扫一遍,不能借用别处调出来的最优值当基线;可部署基线(单一固定配置)和 oracle(逐点最优)要分开报告;在报告的这些点上调出来的旋钮值不能当作"泛化"证据。

### 3.3 六步工作流

```
0 Preflight → 1 把改动做成默认复现基线的开关 → 2 写实验脚本(声明臂/点/门禁)
→ 3 冒烟测试(1 个点,确认对照臂=基线、处理臂≠基线) → 4 跑完整 sweep
→ 5 跑 gates.py,修或丢掉没过的点 → 6 填报告模板,领头数字是门禁通过点的几何均值
```

`experiments/<name>.py` 是执行单元,约定暴露 `build(spec, output_dir=None) -> (Simulator, n_instances)`;每个 `summary.json` 行必须通过 `scripts/replayspec.attach` 带上 `row_id`、`rerun` 和 `code` 字段——这是和 `analysis` 单元对接的唯一契约,下面第 5 节细讲。

### 3.4 成本控制上的模型分工

`SKILL.md` 明确区分了哪些步骤需要判断力、哪些是机械劳动:

- **需要判断力,必须用调用者自己的模型(Sonnet 及以上)**:写实验脚本(选哪些臂、workload 形状怎么定)、读门禁结果写报告(哪个失败是真门禁没过、哪个是接线 bug、"Not established" 该写什么)。
- **机械中段,可以委托给 `validate` 子代理并显式 `model: "haiku"`**:冒烟测试、跑 sweep、跑 `gates.py`、写 `results.json` 和画图(第 3-5 步)。

这个分工本身也写在 memory 索引里(`validate-subagent-model-split`):写脚本/写报告用 Sonnet,跑 sweep/smoke/gate 交给 Haiku 4.5。

---

## 4. `analysis`:一次真实运行的时间都花在哪

### 4.1 五条非负规则

1. **只诊断,不声称速度提升**——速度结论是 `validate` 的产出,这个单元只解释一次运行,如果诊断暗示了某个机制,说清楚"用什么实验能证伪它",到此为止。
2. **每个数字都来自通过保真度门禁的真实重放**——重放如果和被诊断的那一行在任何一个被门禁的字段上不一致,停下来报告不一致,不能诊断一个"不是原来那次运行"的运行。
3. **每个跨数据源校验都必须通过**——重建结果要用它没读过的数据流去反查;校验失败说明仿真器缺了某个同步点,要去修仿真器,不能放宽容差。
4. **每个上界都要带着它的假设**——比如 `span_solo_all` 完全忽略舰队容量限制,headroom 很大只是某个机制"值得做"的必要条件,不是充分条件。
5. **按占总空闲时间的份额给假设排序**——每条假设都要配上支持它的测量,以及能证伪它的 `validate` 实验。

### 4.2 指标定义是单独一份文件(`reference/metrics.md`),且与代码强绑定

这份文件开头就写"下面每个量都在 `srl/diagnosis/` 里实现,这份文件是定义,代码是实现,两者必须一致"。关键定义:

- **阶段(phase)切分**:一个请求从 `admit_time` 到 `complete_time` 被无缝无重叠地切成 `prefill`/`reprefill`/`decode`/`engine_wait`/`router_queue`/`weight_load`。
- **分解**:`interference = max(0, 观测时长 - solo 价格)`,`queue = router_queue + engine_wait`,`solo = observed - interference - queue - reprefill - weight_load`。
- **关键路径**:每一步的"binding request"是该步消费批次里 `complete_time` 最大的那个;`idle = start_k - end_(k-1)`;`wait_cause` 只有三种取值,`unexplained` 的情况**明确要求只报告不归因**,这是个很克制的设计——不确定的时候不编一个解释。
- **两种上界**:`span_solo_all`(每个请求都单独跑,串联)和 `span_tail_only`(只有每一步的 binding request 单独跑),都忽略舰队容量,`headroom = observed / bound`,封顶了某个调度改动理论上能赢多少,但不保证这个改动存在。

### 4.3 六步工作流

```
1 Preflight → 2 从给定 summary.json 选行(没指定就用 pick_rows.py::pick,最多 6 行,每行记录选择理由)
→ 3 对每行:rerun.py::run 重跑到 /tmp,再 rerun.py::fidelity 校验 → 4 diagnose.py::write 写诊断
→ 5 如果某点同时有对照臂和处理臂,diff 两者的诊断,这个 diff 才是真正解释"赢在哪/输在哪"的东西
→ 6 填报告模板,把机制性发现追加进 memory/lessons.md
```

重放落盘特意要求在本地磁盘(`/tmp/simrl_analysis/...`),不是共享文件系统——这是对 memory 里记录过的"共享盘配额/IO 卡顿"问题的直接呼应。

---

## 5. 两个单元之间怎么交互

`workflow/README.md` 把交互契约写得非常明确,核心是一句话:**两个单元互不调用,只通过文件交换数据**。

```
main ──(change, control, points)──▶ validate ──▶ outputs/simulate/<exp>/summary.json
main ──(summary.json [+ row ids])──▶ analysis ──▶ outputs/analysis/<exp>/<row>/{diagnosis.json, figures/, report.md}
main 读诊断结果,设计下一个改动,回到 validate
```

- `validate` 完全不知道 `analysis` 存在;`analysis` 也从不重跑 sweep,只重放被给定的行。
- 唯一的数据契约是 `summary.json` 里每一行必须带 `row_id`、`rerun` 和 `code`(由 `validate/scripts/replayspec.attach` 生成)。没有这三个字段,这一行就是"死链接",`analysis` 没法诊断它——这条规则在 `validate/AGENT.md` 的 Output 部分被反复强调("a row without it is a dead end")。
- 调度这个循环的是**主会话(main)**,不是某个单元自己决定要不要调另一个。换句话说,"要不要诊断、诊断完要不要再验证一次"这个决策权被有意保留在人(或驱动整个研究的那个顶层 agent)手里,两个子代理都不被允许互相触发。

这个设计的核心权衡是:**牺牲自动化程度,换取每一步都可审查、可停止**。如果 `validate` 跑完直接自动触发 `analysis`,再自动触发下一轮 `validate`,会更"自动化",但也会让"为什么选这几行诊断""诊断完给出的下一个改动是不是真的对题"这些判断力密集的决策消失在后台。当前设计选择把这些决策强制交回主会话。

---

## 6. 记忆机制:两份 `lessons.md` 在防止什么

两个单元各自维护一份 `memory/lessons.md`,规则相同:一条一个坑,最新的放最后,**绝不记结果数字**,过时就删除。这和仓库顶层的 `MEMORY.md`(本仓库范围更广的跨会话记忆)是两层不同粒度的记忆——`workflow/*/memory/lessons.md` 只服务于这两个子代理自己在执行时会踩的坑(环境、API 契约、已知失效的旋钮),顶层 `MEMORY.md` 服务于整个研究项目的进展和结论。

翻了一下两份 lessons.md 的实际内容,能看出几类真实踩过的坑:

- **环境/工具坑**:`sys.path` 被自己的脚本目录污染导致 stdlib `select` 被遮蔽;Bash 工具 120s 默认超时杀掉长 `sleep`;conda 环境没在同一次工具调用里生效。
- **API 契约漂移坑**:`undoable_events` 这个旋钮后来被整个移除了,旧 lesson 被保留作为"这些旧测量是在什么假设下做的"的记录,而不是被删掉——这是个很好的习惯,说明记忆不是"过时就物理删除",而是标注清楚"这条结论现在不可复现了"。
- **方法论坑**:`span_tail_only`/`span_solo_all` 在某些情况下会钳到观测值本身,看起来像"没有 headroom"但其实是上界公式的人工产物,必须手动按步重算才能分辨。
- **一次重放和原 sweep 不一致的根因排查**:这条 lesson 写得特别细——同一份代码在"sweep 进程长驻导入的旧模块默认值"和"重放进程重新 import 到的新默认值"之间产生分歧,排查顺序是先查其他 session 有没有在 sweep 运行窗口内往同一个被导入模块加了带新默认值的字段。这是典型的"需要被记下来,否则下次至少要烧半天去重新发现"的坑。

从内容质量看,这两份 lessons.md 被维护得相当认真,确实在执行规则("只记坑,不记数字")。

---

## 7. 一个真实报告长什么样

看了 `workflow/validate/reports/` 下最新的一份(`2026-11-09-swe-gym-7b-factorial.md`),报告结构严格对上 `reference/report.md` 的模板:问题与改动一句话summary → session信息(git head、二进制md5、`SIMRL_KV_CACHE`,二进制md5是早期设计,现在的模板记录固定的 commit)→ 门禁结果表(8 个臂的消费集门禁全部列出,并标注"全部通过")→ 结果表(span、vs base、命中率、prefill 占比等)→ 分析。报告里甚至把"确定性复现"也作为门禁的一部分验证了(基线臂重复跑一次,逐位相同)。这说明 CHECKLIST.md 里的勾选项不是摆设,确实被执行到了。

---

## 8. 设计上的几个亮点(值得保留的部分)

1. **职责边界用"能不能说某句话"来强制**,不是靠建议——`validate` 结构上不允许输出机制解释,`analysis` 结构上不允许输出速度结论。这比"请不要越界"这种软约束有效得多。
2. **门禁的"为什么"都写在文档里,不只是阈值**——每条规则配一个真实翻车案例,这让规则有可信度,也方便以后有人想放宽某条规则时,知道放宽的代价是什么。
3. **只读指针 + 真实内容分离**(`.claude/` vs `workflow/`)是个很干净的工程决定,避免了自动发现机制和内容维护耦合在一起。
4. **模型分工写进了流程本身**(哪步用 Sonnet、哪步可以委托 Haiku),把成本控制当成设计的一部分,而不是事后补丁。
5. **记忆只记"坑"不记"数字"**,且要求过时即删——这避免了记忆文件变成一堆逐渐失真的历史结果归档,保持它是"操作性知识",不是"结果档案"。

---

## 9. 完善这套 auto-research 流程的建议

以下是我基于读到的设计提出的建议,不是已经验证过的方案,供你判断取舍:

### 9.1 补一个"假设生成"的显式环节

当前链路是 `main 设计改动 → validate 验证 → analysis 诊断 → main 读诊断再设计下一个改动`。这个循环里,"诊断完了,下一个改动具体测什么"这一步目前完全依赖主会话(人或顶层 agent)的判断,没有任何结构化支持。`analysis` 的报告模板第 9 节"ranked hypotheses"已经把假设按空闲时间份额排了序,并且每条假设配了"用什么 validate 实验能证伪它"——这其实已经是一个半成品的"下一步实验设计"。可以考虑让 `analysis` 的输出里这部分更结构化(比如一个单独的 `next_experiments.json`,每条假设直接带上一个可以喂给 `validate` 的实验骨架:改哪个 flag、对照是什么、在哪些点上测),而不是停在自然语言描述。这样能把"诊断 → 下一个实验"的转译损耗降到最小,同时**仍然保留 main 作为最终决策者**(只是给它一个更可执行的起点,不是自动触发)。

### 9.2 `validate` 和 `analysis` 之间目前没有"诊断发现了接线问题,打回 validate"的反馈路径

`analysis` 的门禁描述里提到"重放和原始 sweep 行不一致就停下报告",但目前的交互契约里没有写清楚:如果诊断发现某个"胜出"的处理臂其实赢在一个和假设机制无关的旁路上,或者推翻了 validate 报告隐含的预期(比如 analysis 的 lessons.md 里 2026-10-24 那条:压低 `kv_scale` 加压后,LPT 准入加保护长请求淘汰的优势没有放大反而缩小,因为 LPT 把深上下文集中进了驻留池,总体 re-prefill 抖动涨得比逐事件的淘汰选择能挽回的更快),这个发现应该怎么反向标记对应的 `validate` 报告。目前这完全靠 main 手动去关联两份报告。可以考虑在 `analysis` 报告模板里加一节"这份诊断是否推翻了对应 validate 报告的某个结论",作为显式的双向校验,而不只是单向的"validate 产出 → analysis 消费"。

### 9.3 memory/lessons.md 目前没有机制防止"同一个坑被两个单元各记一份"

翻两份 lessons.md 时能看到一些环境类的坑(`sys.path` 遮蔽、Bash 120s 超时)本质上和"在这个仓库跑 Python 脚本"相关,不是 `validate`/`analysis` 专属的。目前两份文件完全独立维护,如果这类通用坑以后又在另一个单元(或者将来新增的第三个单元)踩一次,没有共享机制能避免重复踩坑、重复记录。`workflow/README.md` 的"Adding a unit"一节已经预告了会有更多单元出现,值得现在就考虑拆出一份 `workflow/_shared/lessons.md`(或者类似机制),放环境/工具层面和具体研究问题无关的坑,两个单元的 `AGENT.md` 都在"读 lessons.md"那一步多读一份。

**已落地(2026-11-09)。** `workflow/_shared/lessons.md` 已建,判据和 17 条条目都在里面;两个 `AGENT.md` 已接线。拆分时还发现一对真重复(两个单元各记了一份"长驻 sweep 进程冻结导入、新开重放进程没有"),已合并。

### 9.4 "多少次 validate→analysis 循环才算把一个研究问题问透"没有停止准则

当前两份 `SKILL.md` 都把"什么时候算完成一次任务"定义得很清楚(门禁通过/诊断写完),但没有定义"这个研究方向什么时候该放弃或者该定论"的准则——这完全交给了 main。如果目标是让这套流程更接近"auto research"(更少人工介入),这是目前最大的缺口:没有它,循环要么永远不停(每次诊断都能生出下一个假设),要么完全依赖 main 的主观判断"够了"。可以考虑引入一个轻量的准则,比如:连续 N 次 `validate` 循环里,headroom(来自 analysis 的上界)相对上一轮的降幅小于某个阈值,就认为这条路径的边际收益已经耗尽,报告"收敛"而不是继续生成新假设。这需要先攒够实际运行的历史才能校准阈值,不建议现在就想当然定一个数,但值得现在开始收集这个信号(比如在 `validate/reports/` 里顺带记录每份报告引用的上一份 headroom 数字,方便之后做这个判断)。

### 9.5 `experiments/` 目录被 gitignore,意味着"怎么把一个问题切成实验矩阵"这个判断力沉淀不下来

`SKILL.md` 里把"写实验脚本"列为需要判断力、不能委托给 Haiku 的一步,这个判断是对的——但产出的 `experiments/<name>.py` 本身是 gitignored 的,只有最终的 `reports/*.md` 进了 git。如果下次要验证一个相似但不完全相同的改动,新会话除了读旧报告的文字描述,没法直接看到"当时具体是怎么把 workload 点、臂、门禁组织成一个脚本的"。可以考虑把"确实跑出过报告"的实验脚本(不是探索过程中的废稿)挑选性地保留进版本控制(比如 `workflow/validate/experiments/_archive/` 不 gitignore),作为后续研究的脚手架参考,而不是每次都从 `smoke.py` 重新搭建矩阵结构。

### 9.6 两个单元目前都是"单会话内运行完就结束",没有长期运行状态的概念

当前的 `preflight.py`/门禁都是针对"这一次任务"设计的(session 内的 git head,以及每一行必须带同一个代码指纹(fingerprint)的检查,早期设计里这一项是二进制 md5 一致性检查)。如果要把这套流程推向更自动化的长期运行(比如用 `/loop` 或 cron 定期跑),需要补一层"跨会话一致性"的概念——比如一个长期运行的自动研究循环,怎么保证它第 10 次迭代用的 KV 容量缓存、仿真器二进制、workload trace 和第 1 次是同一批(除非是故意升级)。目前的门禁设计是为单次人工驱动的任务写的,移植到自动循环之前,这一层需要先想清楚。

---

## 10. 小结

这套设计的核心思想是:**把"要不要信这个结果"这件事从作者的自觉,变成结构上被强制检查的东西**——门禁挂在 workflow 里而不是靠人记得去查,职责边界挂在"能写什么/不能写什么"的规则里而不是靠角色自觉,指针和内容分离让规则改动不必同步两个地方。这是一套相当成熟、经过真实踩坑迭代出来的"防止自己骗自己"的框架。

它目前最大的空白不在"单次验证是否可信"(这部分做得很扎实),而在"多轮验证-诊断循环本身要往哪走、什么时候停"——这部分完全依赖主会话的判断力,没有结构化支持。如果你的目标是让这套流程更接近无人值守的 auto research,第 9.1 和 9.4 两条(假设生成结构化、引入收敛准则)是优先级最高的两处。
