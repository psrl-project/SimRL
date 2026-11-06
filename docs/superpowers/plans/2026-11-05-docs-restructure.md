# 文档站重构 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 按七层讲法重排 `docs/`，把模拟器机制从开发参考下放到 `pipeline/`，补上 `Analyze` 与 `how-it-works` 两组页面，并把所有插图脚本收进 `docs/figures/`。

**Architecture:** 站点保持四个顶层分区（getting-started / pipeline / reference / development），`pipeline/` 内部改成五个阶段。模拟器的教学叙事从 `development/architecture.md` 搬到 `pipeline/simulation/how-it-works/`，`architecture.md` 只留包树与依赖方向。图脚本全部住在 `docs/figures/`，样式与字体随仓库提交，`make -C docs figures` 可从干净 clone 重画。

**Tech Stack:** Sphinx 9 + MyST Markdown + pydata 主题，PIL 绘图，`make -C docs strict` 做验收。

**Spec:** `docs/superpowers/specs/2026-11-05-docs-restructure-design.md`

## Global Constraints

- 无分号。无 em dash 与 en dash（U+2014 与 U+2013）。无双空格。代码注释与文档正文都适用。
- 交叉引用一律 `{doc}` 角色，不用裸 Markdown 链接。
- 每个新页不超过 200 行。
- 一个事实只有一个 owner，其余页面一句话引用并链接。
- 例子里的数字必须标注为某一次录制运行，不写成当前默认值。
- 每步结束后 `make -C docs strict` 必须零 warning。
- 图脚本只写 `assets/` 与 `docs/_static/img/`，不写别处。
- 迁移步骤里的 `$SIMRL_BLOG` 是讲解 PPT 所在博客目录，只在搭建时使用，不要写进任何
  提交的文件。开始前在 shell 里 `export SIMRL_BLOG=<该目录>`。

---

### Task 1: 图工具链搬进 `docs/figures/`，现有两张图从仓库内重画

**Files:**
- Create: `docs/figures/style.json`
- Create: `docs/figures/fonts/Kalam-Regular.ttf`
- Create: `docs/figures/fonts/Kalam-Bold.ttf`
- Create: `docs/figures/canvas.py`
- Create: `docs/figures/README.md`
- Move: `scripts/draw_architecture.py` → `docs/figures/draw_architecture.py`
- Move: `scripts/draw_capabilities.py` → `docs/figures/draw_capabilities.py`
- Delete: `scripts/figure_canvas.py`
- Modify: `docs/Makefile`
- Modify: `docs/conf.py` (`exclude_patterns`)
- Modify: `.gitignore`

**Interfaces:**
- Produces: `docs/figures/canvas.py` 导出 `Canvas`、`OUT_DIRS`（`[assets, docs/_static/img]`）、
  `ASSETS`、`DOCS_IMG`，以及全部颜色常量（`BLUE`、`GOLD`、`INK`、`MUTED`、`PALE_BLUE`、
  `PALE_GOLD`、`PALE_TEAL`、`PALE_GRAY`、`PALE_RED`、`TEAL`、`RED`、`WHITE`、`LINE`）。
- Produces: `Canvas(name, w, h, title, out_dir)`，方法 `save()`、
  `save_plain(crop_top, suffix="-plain")`、`rendered()`、`_checked_runs(s, bold, cjk)`。
  背景固定取 `BG`，没有 `bg` 或 `only` 参数，分层脚手架不搬进来。
- Produces: `make -C docs figures` 重画全部图。

- [ ] **Step 1: 复制样式与字体**

```bash
mkdir -p docs/figures/fonts
cp $SIMRL_BLOG/SimRL_blog/figure-style/style.json docs/figures/style.json
cp $SIMRL_BLOG/SimRL_ppt/scripts/fonts/Kalam-Regular.ttf docs/figures/fonts/
cp $SIMRL_BLOG/SimRL_ppt/scripts/fonts/Kalam-Bold.ttf docs/figures/fonts/
```

字体必须取幻灯片目录那一份，不是 `SimRL_blog/figure-style/fonts` 那一份。前者是
`make_fonts.py` 打过补丁的副本，数字 `1` 画得像文楷，不会读成 `l`。整套幻灯片图都用
它渲染。`sha256sum` 两份会不同，用幻灯片那份。

上面四条 `cp` 的源路径只在搭建这一步使用，不写进任何提交的文件。

- [ ] **Step 2: 把 `style.json` 的 CJK 字体指向 Kalam**

仓库只带 Kalam，因为全部图都是英文。把 `docs/figures/style.json` 的 `fonts` 块改成：

```json
  "fonts": {
    "latin": {"family": "Kalam", "regular": "Kalam-Regular.ttf", "bold": "Kalam-Bold.ttf"},
    "cjk": {"family": "Kalam", "regular": "Kalam-Regular.ttf", "bold": "Kalam-Bold.ttf"}
  },
```

- [ ] **Step 3: 以幻灯片 canvas 为底本建立 `docs/figures/canvas.py`**

```bash
cp $SIMRL_BLOG/SimRL_ppt/scripts/canvas.py docs/figures/canvas.py
```

复制之后，把文件头 docstring 与注释里提到幻灯片、博客目录、"ported from" 这类历史来源的
句子改写成仓库视角：这个模块只负责用 `docs/figures/style.json` 与 `docs/figures/fonts/`
画出 `assets/` 和 `docs/_static/img/` 下的图。不要写它来自哪里。

- [ ] **Step 4: 改掉仓库外的路径**

把文件开头的路径块替换为：

```python
FIGURES = Path(__file__).resolve().parent
REPO = FIGURES.parents[1]
STYLE_PATH = FIGURES / "style.json"
FONT_DIR = FIGURES / "fonts"
ASSETS = REPO / "assets"
DOCS_IMG = REPO / "docs" / "_static" / "img"
OUT_DIRS = [ASSETS, DOCS_IMG]
```

把读取样式的两行改成一行：

```python
STYLE = json.loads(STYLE_PATH.read_text(encoding="utf-8"))
```

把 `FONT_RELATIVE = "../scripts/fonts"` 替换为：

```python
# The SVG names the font by a relative URL, so the string depends on how deep
# the published copy sits. Every directory this repository writes to is listed,
# and an unlisted one is an error rather than a guessed path.
FONT_RELATIVE = {
    ASSETS: "../docs/figures/fonts",
    DOCS_IMG: "../../figures/fonts",
    DOCS_IMG / "replay": "../../../figures/fonts",
}
```

把 `__init__` 里 `src:url("{FONT_RELATIVE}/{face}")` 改成
`src:url("{FONT_RELATIVE[out_dir]}/{face}")`。查不到就抛 `KeyError`，不要给默认值。

- [ ] **Step 4b: 修掉 `FACES` 的键冲突**

两张图的金色粗体标题会变回常规字重，原因是 Step 2 把 CJK 的 family 也设成了 `Kalam`，
于是 `FACES` 里 `(Kalam, True)` 先写入拉丁粗体，又被 CJK 条目覆盖成 `BOLD_CJK`，而
`BOLD_CJK = FONT_CJK`。

把 `BOLD_CJK = FONT_CJK` 改成：

```python
BOLD_CJK = FONT_DIR / CJK["bold"]
```

改完 `(Kalam, True)` 仍然指向 `Kalam-Bold.ttf`，粗体恢复。

- [ ] **Step 5: 保持现有 PNG 的像素尺寸**

`canvas.py` 里把 `PNG_SCALE = 2` 改成 `PNG_SCALE = 3`。现有两张图是按 3 倍导出的，
改成 2 会让它们缩小。回放帧在 Task 3 里单独覆盖回 2。

- [ ] **Step 6: 补回 `save_plain`**

在 `Canvas` 类里 `save()` 之后加入：

```python
    def save_plain(self, crop_top, suffix="-plain"):
        """Save a variant with the in-figure title band cropped off.

        Pans the SVG viewBox and crops the PNG instead of redrawing, so the
        titled and plain variants cannot drift apart.
        """
        name = f"{self.name}{suffix}"
        new_h = self.h - crop_top
        s = self.SUPERSAMPLE
        cropped = self.im.crop((0, crop_top * s, self.w * s, self.h * s))
        cropped.resize(
            (self.w * self.PNG_SCALE, new_h * self.PNG_SCALE), Image.LANCZOS
        ).save(self.out_dir / f"{name}.png", optimize=True)
        head = (
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{self.w}" height="{new_h}" '
            f'viewBox="0 {crop_top} {self.w} {new_h}" role="img">'
            f"<title>{_escape(self.title)}</title>"
        )
        svg = [head, *self.svg[1:], "</svg>"]
        (self.out_dir / f"{name}.svg").write_text("\n".join(svg), encoding="utf-8")
```

- [ ] **Step 7: 搬两个绘图脚本**

```bash
git mv scripts/draw_architecture.py docs/figures/draw_architecture.py
git mv scripts/draw_capabilities.py docs/figures/draw_capabilities.py
git rm scripts/figure_canvas.py
sed -i 's/^from figure_canvas import/from canvas import/' docs/figures/draw_architecture.py docs/figures/draw_capabilities.py
```

- [ ] **Step 8: 确认重画结果**

```bash
cd docs/figures && python draw_architecture.py && python draw_capabilities.py
cd ../..
git checkout -- assets/simrl-architecture.png assets/simrl-architecture.svg \
    assets/simrl-architecture-plain.png assets/simrl-architecture-plain.svg \
    docs/_static/img/simrl-architecture.png docs/_static/img/simrl-architecture.svg \
    docs/_static/img/simrl-architecture-plain.png docs/_static/img/simrl-architecture-plain.svg
git status --short assets docs/_static/img
```

架构图这一段被 `git checkout` 还原，因为它在 Task 2 里会被四层图替换，不值得为它多留一次
改动。这一步真正要证明的是绘图工具链能从仓库内跑起来。

期望 `git status` 只列出 `simrl-capabilities` 的 PNG 与 SVG。它们的差异是预期的，原因两条：

- 字体换成幻灯片那套打过补丁的 Kalam，数字 `1` 不再读成 `l`，所以含 `L1` 与 `10+` 的
  图会变
- `dashes()` 用的是幻灯片的直虚线版本，虚线端点抗锯齿与旧图不同。这一版必须保留，因为
  Task 3 的回放帧就是用它画的

SVG 还会出现格式差异：坐标从 `410` 写成 `410.0`，`stroke-width` 从 `1.8` 写成 `2`。
这些接受，连同 PNG 一起提交。

如果 `simrl-capabilities` 的尺寸变了，停下并报告，说明 `PNG_SCALE` 或 `SUPERSAMPLE`
没有保持 `3` 与 `4`。

- [ ] **Step 9: 写 `docs/figures/README.md`**

````markdown
# Figures

Every figure in the README and the docs site is drawn by a script here.

```bash
make -C docs figures
```

Outputs go to `assets/` for the README and `docs/_static/img/` for the site, so
an embed and its source cannot drift apart.

| Script | Draws |
|---|---|
| `draw_architecture.py` | the three-stage pipeline |
| `draw_capabilities.py` | the four things you can do with SimRL |

## Style

`style.json` and the two Kalam faces are vendored here, so a clean clone can
redraw everything. The CJK entry in `style.json` points at the Latin face
because every figure in this repository is set in English.
````

- [ ] **Step 10: 加 Makefile 目标与 Sphinx 排除**

`docs/Makefile` 把 `figures` 加进 `.PHONY`，并在通配规则之前加入目标：

```make
.PHONY: help Makefile figures

# Redraw every committed figure from its script. Each figure task appends its
# own script here.
figures:
	cd figures && python draw_capabilities.py
```

不加 `.PHONY` 的话，`docs/figures/` 存在时 make 会认为目标已是最新，直接打印
`'figures' is up to date.` 而什么都不做，后续任何以 `make figures` 为前置的检查都会变成
空跑。

`docs/conf.py` 的 `exclude_patterns` 列表加入 `"figures"`。

`.gitignore` 末尾追加：

```gitignore
# Re-recording traces exports a pinned checkout of srl/ here.
docs/figures/.pinned/
```

- [ ] **Step 11: 构建并提交**

```bash
make -C docs strict
git add docs/figures docs/Makefile docs/conf.py .gitignore assets docs/_static/img
git commit -m "docs(figures): move the drawing toolchain into docs/figures"
```

期望：strict build 零 warning。

---

### Task 2: 四层结构图与系统图

**Files:**
- Create: `docs/figures/draw_layers.py`
- Create: `docs/figures/draw_system_map.py`
- Create: `assets/simrl-layers.png` 与 `.svg`，`docs/_static/img/` 下同名两份
- Create: `assets/simrl-system-map.png` 与 `.svg`，`docs/_static/img/` 下同名两份
- Delete: `docs/figures/draw_architecture.py`
- Delete: `assets/simrl-architecture.png|svg` 与 `assets/simrl-architecture-plain.png|svg`
- Delete: `docs/_static/img/simrl-architecture.png|svg` 与 `simrl-architecture-plain.png|svg`
- Modify: `README.md:39`
- Modify: `docs/index.md:57`
- Modify: `docs/development/architecture.md:27`
- Modify: `docs/Makefile`（`figures` 目标）

**Interfaces:**
- Consumes: `Canvas`、`OUT_DIRS` 与颜色常量 from `docs/figures/canvas.py`。
- Produces: 图名 `simrl-layers` 与 `simrl-system-map`，各一份 PNG 与 SVG，写成两份到
  `assets/` 与 `docs/_static/img/`。

- [ ] **Step 1: 复制两个源脚本**

```bash
cp $SIMRL_BLOG/SimRL_ppt/scripts/fig_s12_architecture.py docs/figures/draw_layers.py
cp $SIMRL_BLOG/SimRL_ppt/scripts/fig_s13_system_map.py docs/figures/draw_system_map.py
```

- [ ] **Step 2: 让 `draw_layers.py` 写两个目录**

文件头的导入块

```python
import sys

sys.dont_write_bytecode = True

from canvas import (BLUE, GOLD, INK, MUTED, PALE_BLUE, PALE_GOLD, PALE_GRAY,
                    PALE_TEAL, TEAL, Canvas)
import layers
```

换成

```python
from canvas import (BLUE, GOLD, INK, MUTED, PALE_BLUE, PALE_GOLD, PALE_GRAY,
                    PALE_TEAL, TEAL, Canvas, OUT_DIRS)
```

`draw` 的签名与画布构造

```python
def draw(only=None, bg="#ffffff"):
    c = Canvas("s12_architecture", W, H, "SimRL layers", bg=bg, only=only)
```

换成

```python
def draw(out_dir):
    c = Canvas("simrl-layers", W, H, "How SimRL is built", out_dir=out_dir)
    ...
```

另外把脚本里每个 `c.layer(...)` 调用和 `# 0:` 到 `# 11:` 这类分层编号注释删掉。这套逐击脚手架
的消费者 `layers.save_stack` 没有搬进来，留着就是空操作。

文件末尾

```python
if __name__ == "__main__":
    layers.save_stack(draw, 5)
    print("wrote s12_architecture + 5 layers")
```

换成

```python
def build(out_dirs=None):
    for out_dir in out_dirs or OUT_DIRS:
        draw(out_dir).save()


if __name__ == "__main__":
    build()
```

- [ ] **Step 3: 让 `draw_system_map.py` 写两个目录**

同样的三处替换。导入块换掉 `import layers` 并加 `OUT_DIRS`。签名与画布构造

```python
def draw(only=None, bg="#ffffff"):
    c = Canvas("s13_system_map", W, H, "SimRL workflow", bg=bg, only=only)
```

换成

```python
def draw(out_dir):
    c = Canvas("simrl-system-map", W, H, "The SimRL system map", out_dir=out_dir)
    ...
```

同样删掉每个 `c.layer(...)` 调用和分层编号注释。

文件末尾换成与 Step 2 相同的 `build` 结构，`print` 一行可以删掉。

- [ ] **Step 4: 跑两个脚本**

```bash
cd docs/figures && python draw_layers.py && python draw_system_map.py
cd ../.. && ls -l assets/simrl-layers.* assets/simrl-system-map.* docs/_static/img/simrl-layers.* docs/_static/img/simrl-system-map.*
```

期望：八个文件存在。`simrl-layers.png` 是 4500x2100，`simrl-system-map.png` 也是
4500x2100（两张画布都是 1500x700，按 3 倍导出）。

- [ ] **Step 5: 打开两张图确认**

```bash
python -c "
from PIL import Image
for n in ('simrl-layers', 'simrl-system-map'):
    im = Image.open(f'assets/{n}.png')
    im.resize((im.width // 3, im.height // 3)).save(f'/tmp/{n}-check.png')
    print(n, im.size)
"
```

用 Read 工具打开 `/tmp/simrl-layers-check.png` 与 `/tmp/simrl-system-map-check.png`。
确认四层横幅或系统图的文字没有重叠，箭头都指向正确的方块。

- [ ] **Step 6: 切换三处引用并删除旧图**

```bash
sed -i 's|assets/simrl-architecture-plain.png|assets/simrl-layers.png|' README.md
sed -i 's|/_static/img/simrl-architecture-plain.png|/_static/img/simrl-layers.png|' docs/index.md docs/development/architecture.md
git rm docs/figures/draw_architecture.py
git rm assets/simrl-architecture.png assets/simrl-architecture.svg
git rm assets/simrl-architecture-plain.png assets/simrl-architecture-plain.svg
git rm docs/_static/img/simrl-architecture.png docs/_static/img/simrl-architecture.svg
git rm docs/_static/img/simrl-architecture-plain.png docs/_static/img/simrl-architecture-plain.svg
```

`draw_architecture.py` 在 Task 1 里已被 `git mv` 到 `docs/figures/`，所以删的是新路径。

- [ ] **Step 7: 更新 `docs/figures/README.md` 的脚本表**

把 `draw_architecture.py` 那一行换成两行：

```markdown
| `draw_layers.py` | the four-layer pipeline |
| `draw_system_map.py` | one clock, one queue, three kinds of participant |
```

- [ ] **Step 8: 更新 Makefile 的 `figures` 目标**

```make
# Redraw every committed figure from its script. Each figure task appends its
# own script here.
figures:
	cd figures && python draw_capabilities.py && python draw_layers.py \
	    && python draw_system_map.py
```

- [ ] **Step 9: 构建并提交**

```bash
make -C docs strict
git add docs/figures assets docs/_static/img README.md docs/index.md docs/development/architecture.md docs/Makefile
git commit -m "docs(figures): draw the four layers and the system map"
```

期望：strict build 零 warning。

### Task 3: 回放渲染器搬迁与关键帧生成

**Files:**
- Create: `docs/figures/replay/common.py`
- Create: `docs/figures/replay/anim_common.py`
- Create: `docs/figures/replay/anim_fleet.py`
- Create: `docs/figures/replay/anim_fleet_story.py`
- Create: `docs/figures/replay/anim_stage1.py`
- Create: `docs/figures/replay/replay_stages.py`
- Create: `docs/figures/replay/render_demo.py`
- Create: `docs/figures/replay/trace_query.py`
- Create: `docs/figures/replay/traces/stage-{1,2,3,4}.json`
- Create: `docs/_static/img/replay/` 下的 22 张 PNG 与 22 个 SVG，以及 `manifest.json`

**Interfaces:**
- Consumes: `Canvas` from `docs/figures/canvas.py`。
- Produces: `render_demo.py` 写出 `engine-k1..k3`、`fleet-k1..k9`、`training-k1..k5`、
  `agent-k1..k5`，外加 `manifest.json`。`manifest.json` 的 `stages` 字典按 stage 编号
  存 `keyframes`，每项有 `file`、`caption`、`clock`、`trace_index`。

- [ ] **Step 1: 复制渲染器与 trace**

```bash
mkdir -p docs/figures/replay/traces
SRC=$SIMRL_BLOG/SimRL_ppt/scripts/replay
cp "$SRC"/common.py "$SRC"/anim_common.py "$SRC"/anim_fleet.py "$SRC"/anim_fleet_story.py \
   "$SRC"/anim_stage1.py "$SRC"/replay_stages.py "$SRC"/render_demo.py "$SRC"/trace_query.py \
   docs/figures/replay/
cp "$SRC"/traces/stage-1.json "$SRC"/traces/stage-2.json "$SRC"/traces/stage-3.json \
   "$SRC"/traces/stage-4.json docs/figures/replay/traces/
```

- [ ] **Step 2: 重写 `common.py` 的路径块**

把这一段

```python
PPT = Path(__file__).resolve().parents[2]
SCRIPTS = PPT / "scripts"
SIMRL = Path("<the deck machine's hardcoded checkout>")
COMMIT = "d28b127"
PINNED_ROOT = PPT / ".pinned"
TRACES = Path(__file__).resolve().parent / "traces"
DEMO = PPT / "figures" / "demo"
```

替换为

```python
REPLAY = Path(__file__).resolve().parent
FIGURES = REPLAY.parent
REPO = FIGURES.parents[1]
SCRIPTS = FIGURES
SIMRL = REPO
COMMIT = "d28b127"
PINNED_ROOT = FIGURES / ".pinned"
TRACES = REPLAY / "traces"
DEMO = REPO / "docs" / "_static" / "img" / "replay"
```

`COMMIT` 保持原值。它是 trace 里记录的 commit，不是当前 HEAD。

`_install_extension` 里那行 `"source": str(BUILT_EXTENSION)` 改成
`"source": str(BUILT_EXTENSION.relative_to(SIMRL))`，并把四份 trace 里已经写进去的绝对路径
换成同一个相对路径。仓库是公开的，四份 trace 会随文档一起提交，本机路径不能留在里面。

- [ ] **Step 3: 让回放帧用 2 倍导出，并让子类也走字形检查**

`canvas.py` 的默认 `PNG_SCALE` 是 3，回放帧是 2 倍导出的。在
`docs/figures/replay/anim_common.py` 的 `class SlideCanvas(Canvas):` 里加一行：

```python
    PNG_SCALE = 2
```

`SlideCanvas` 重写了 `text()`，用来把含数字的 token 交给 CJK 字体族。它绕过了基类的字形
覆盖检查，而 CJK 槽位只是一个 ASCII 加箭头的子集，缺字时会静默画成空白。把重写后的
`text()` 开头那句 `runs = self._runs(s, cjk)` 换成：

```python
        runs = self._checked_runs(s, bold, cjk)
```

`_checked_runs` 是 Task 1 在 `Canvas` 上加的方法，签名 `(self, s, bold, cjk)`，对每个 run
逐个字符查 cmap，缺失就抛 `ValueError` 并指出字符、码位与字体文件。

- [ ] **Step 4: 去掉 `frames.json`**

`frames.json` 是幻灯片构建器用来数帧数的，仓库里没有消费者。删除
`docs/figures/replay/render_demo.py` 里的 `write_frame_count` 函数，以及调用它的两处
`write_frame_count(...)`。

- [ ] **Step 5: 先提交参照帧，并用完整字体证明搬运忠实**

```bash
mkdir -p docs/_static/img/replay
cp $SIMRL_BLOG/SimRL_ppt/figures/demo/*.png \
   $SIMRL_BLOG/SimRL_ppt/figures/demo/*.svg docs/_static/img/replay/
git add docs/figures/replay docs/_static/img/replay
git commit -m "docs(figures): vendor the replay renderer and its traces"
```

先确认这些 PNG 真的被跟踪了。`.gitignore` 里的 `**/*.png` 会把 `docs/_static/img/replay/`
一起忽略，已有的 `!assets/*.png` 只匹配直接子文件。没有例外规则时 `git add` 会静默跳过全部
22 张 PNG，后面每一步 `git status` 检查都会空跑。在 `.gitignore` 里加：

```gitignore
!docs/_static/img/replay/*.png
```

参照帧是幻灯片目录里那一份。把完整文楷临时换进字体目录，重画一次。渲染器本身搬得忠实的标志
是 22 张 PNG 逐像素一致：

```bash
cp docs/figures/fonts/WenKai-Arrow.ttf /tmp/WenKai-Arrow.keep
cp $SIMRL_BLOG/SimRL_ppt/scripts/fonts/LXGWWenKai-Regular.ttf docs/figures/fonts/WenKai-Arrow.ttf
cd docs/figures/replay && python render_demo.py && cd ../../..
git status --short docs/_static/img/replay
```

期望：PNG 一张都不在列表里。SVG 会全部出现，因为字体 family 名和相对路径都变了，这是预期的。

若有 PNG 出现，说明渲染器没搬对，停下报告，不要继续。

恢复子集：

```bash
cp /tmp/WenKai-Arrow.keep docs/figures/fonts/WenKai-Arrow.ttf
```

- [ ] **Step 6: 用子集重画，接受箭头处的抗锯齿差异**

```bash
cd docs/figures/replay && python render_demo.py && cd ../../..
git status --short docs/_static/img/replay
```

期望：14 张含箭头的 PNG 出现。原因是 FreeType 会给完整字体里的 `←↑→↓` 自动 hint，而对任何
子集都不做。这四种字形之外，其余 94 个 ASCII 字形逐像素一致。这个差异无法靠调整字符集消除，
换了 14 种子集都一样。

确认差异只落在箭头处：

```bash
python - <<'EOF'
import subprocess, io, numpy as np
from PIL import Image
files = subprocess.run(["git", "status", "--porcelain", "--", "docs/_static/img/replay"],
                       capture_output=True, text=True).stdout.split()
for f in [x for x in files if x.endswith(".png")]:
    old = Image.open(io.BytesIO(subprocess.run(["git", "show", f"HEAD:{f}"],
                                               capture_output=True).stdout)).convert("RGB")
    new = Image.open(f).convert("RGB")
    if old.size != new.size:
        print(f, "SIZE", old.size, new.size)
        continue
    a, b = np.asarray(old).astype(int), np.asarray(new).astype(int)
    d = np.abs(a - b).max(axis=2)
    print(f, "diff_px", int((d > 0).sum()), "max_delta", int(d.max()))
EOF
```

期望每行 `diff_px` 只有几千以内、`max_delta` 不超过 100 左右。出现整块或大面积的差异说明不是
字体问题，停下报告。

确认之后把重画结果提交为新基准。仓库里提交的帧必须等于仓库自己的渲染器加仓库自己的字体，
幻灯片目录里那一份只是搬运时的参照。

- [ ] **Step 7: 修正 `manifest.json` 的 `trace` 字段**

`render_demo.py` 的 `stage_summary` 里 `"trace": f"scripts/replay/traces/stage-{...}.json"`
改成 `f"docs/figures/replay/traces/stage-{meta['stage']}.json"`，再跑一次
`python render_demo.py`。

- [ ] **Step 8: 加进 Makefile 并提交**

在 `docs/figures/README.md` 的脚本表末尾加一行：

```markdown
| `replay/render_demo.py` | the keyframe sequences used by the simulator pages |
```

把 `docs/Makefile` 的 `figures` 目标改成

```make
# Redraw every committed figure from its script. Each figure task appends its
# own script here.
figures:
	cd figures && python draw_capabilities.py && python draw_layers.py \
	    && python draw_system_map.py && python replay/render_demo.py
```

```bash
rm docs/_static/img/replay/engine-k1.png
make -C docs figures
test -f docs/_static/img/replay/engine-k1.png
git status --short docs/_static/img/replay
git add docs/figures/replay docs/_static/img/replay docs/Makefile
git commit -m "docs(figures): redraw the replay frames from the vendored traces"
```

先删一帧再跑，这样 make 目标空跑时会立刻露馅。`figures` 已在 Task 1 加进 `.PHONY`，
改这个目标时不要把它删掉。

---

### Task 4: `how-it-works/index.md`，并把契约内容从 `architecture.md` 搬走

**Files:**
- Create: `docs/pipeline/simulation/how-it-works/index.md`
- Modify: `docs/pipeline/simulation/index.md`（toctree 增加 `how-it-works/index`，并入事件循环的两条细节）
- Modify: `docs/development/architecture.md`（删掉 `## The event loop` 与
  `### Three kinds of component share the event queue` 两节，并把开头的 "three stages" 与
  `## The three layers` 标题改成四层，否则和 Task 2 换上的四层图对不上）

**Interfaces:**
- Produces: `how-it-works/index.md` 的 toctree 目前只含自身，后续四个页面各自追加。

- [ ] **Step 1: 写 `index.md`**

标题 `# How the simulator works`。正文按以下顺序，每条一段：

1. Goal 一句：`This section explains one clock and one priority queue, and the three kinds of
   participant that share it.`
2. 队列条目是 `(t, kind, id)`。`kind` 决定问谁，`id` 决定问哪一个成员。
3. 三类参与者：每个 `RolloutInstance`、唯一的 `TrainingSystem`、唯一的 `AgentProxy`。
   引用 `srl/component/base.py` 的 `Component`。
4. 契约：`speculate()` 产出下一个事件并返回它，`commit()` 接受它，`rollback()` 收回它。
   `has_speculation` 表示"我交出去的事件还没被决定"，不是"我开了 undo log"。
5. 为什么必须试：下一个事件的时刻算不出来，只能执行出来看。这就是动词叫 `speculate`
   而不是 `peek` 的原因。
6. "Pending" 的含义是尚未决定是否保留，不是尚未执行。
7. 只有 rollout instance 有时钟。另外两个存的是绝对时刻，所以对齐是 fleet 操作，
   `advance_to` 故意不在契约里。
8. 一张图：`/pipeline/simulation/how-it-works/` 这一页用 `s13` 系统图
   （`/_static/img/simrl-system-map.png`），图注写明这是同一个队列的三种参与者。

- [ ] **Step 2: 把事件循环的正文搬到 `simulation/index.md`**

`docs/development/architecture.md` 里的 `## The event loop` 一节和
`docs/pipeline/simulation/index.md` 已有的六步列表讲的是同一轮运行。删掉前者，换成一句：

```markdown
What one iteration does, and why the router only runs after a committed capacity
release, is described in {doc}`/pipeline/simulation/index`.
```

在 `simulation/index.md` 的六步列表里补两条只在前者出现过的细节：

- 入口流量由 `ingress_window_groups` 限制，每次权重发布再放行 `batch_size` 个组
- router 只在一次已提交的容量释放之后放置请求，也就是完成、抢占或发布之后，绝不在 decode
  段中间

然后删除 `### Three kinds of component share the event queue` 整节，换成一句：

```markdown
The three kinds of participant that share the event queue, and the contract they
implement, are described in {doc}`/pipeline/simulation/how-it-works/index`.
```

- [ ] **Step 3: 接进 toctree**

`docs/pipeline/simulation/index.md` 末尾的 toctree 加第一项 `how-it-works/index`。

- [ ] **Step 4: 构建**

```bash
make -C docs strict
```

期望：零 warning。

- [ ] **Step 5: 提交**

```bash
git add docs/pipeline/simulation docs/development/architecture.md
git commit -m "docs(simulation): add the how-it-works overview"
```

---

### Task 5: `single-instance.md`

**Files:**
- Create: `docs/pipeline/simulation/how-it-works/single-instance.md`
- Modify: `docs/pipeline/simulation/how-it-works/index.md`（toctree 加本页）
- Modify: `docs/development/architecture.md`（删掉 "The closed-form decode advance" 一节）

**Interfaces:**
- Consumes: 本页链接到 `docs/pipeline/cost-models/rollout.md` 讲模型，不重复模型细节。

- [ ] **Step 1: 写页面**

标题 `# One rollout instance`。结构：

1. Goal：`Price one engine iteration without simulating a single token.`
2. 两种 iteration：waiting 队列非空时先 decode 再 chunked prefill，waiting 为空时整段
   decode 到完成或 KV 溢出前一步。
3. 三种事件：`ITERATION_DONE`、`REQUEST_COMPLETE`、`PREEMPT`。
4. jump 与积分：在段起点按 0、1024、2048 采样，梯形平均作为区间速率，末段按线性处理。
   点名 `srl/cost/rollout/advance.py` 的 `elapsed`、`steps_within`、`crossing_step`。
5. 溢出的那一步用除法算，jump 停在溢出前一步，然后抢占最新的那个请求，释放它的块但保留
   哈希。
6. 例子（标注为一次录制运行，来自 `engine` 关键帧）：
   - t=3，每 iteration 预算 8 token。先给 r0 解 1 个 token，剩下的 7 个用于 r1 的
     prompt，r1 到 11 of 12 token，说明长于预算的 prompt 会被切成多段 prefill。
   - t=16，解码耗尽池子的 10 个 KV 块，r2 被抢占，回到 waiting 队首，释放的块里有 3 个
     保留哈希。
7. 两张图：`/_static/img/replay/engine-k1.png` 与 `engine-k2.png`，图注用 manifest 里的
   caption 原句。
8. 常见误解：一条，`A jump is not an approximation of the same steps. It is the same steps,
   integrated.`

- [ ] **Step 2: 追加 toctree 并构建**

`how-it-works/index.md` 的 toctree 追加 `single-instance`。运行 `make -C docs strict`。
期望零 warning。

- [ ] **Step 3: 提交**

```bash
git add docs/pipeline/simulation/how-it-works docs/development/architecture.md
git commit -m "docs(simulation): document one rollout instance"
```

---

### Task 6: `fleet.md`

**Files:**
- Create: `docs/pipeline/simulation/how-it-works/fleet.md`
- Modify: `docs/pipeline/simulation/how-it-works/index.md`（toctree 加本页）
- Modify: `docs/development/architecture.md`（删掉 "Speculative events and undo" 一节）

- [ ] **Step 1: 写页面**

标题 `# A fleet on one clock`。结构：

1. Goal：`Let every instance run ahead, and take back whatever the next committed event
   contradicts.`
2. 为什么不能各跑各的：router 把请求放到某个实例上，会改变别的实例刚做过的假设。
3. 三步循环：`speculate` 各自跑出一个事件，`commit` 最早的那个，其余 `rollback` 并对齐到
   这个时刻。
4. 与 lock-step 的对比：每轮全部对齐，代价随实例数线性增长。队列只提交一个赌注，通常只
   作废那些确实被影响的实例。
5. 回滚的语义：撤销的是已经执行的动作。`undo` 记录旧值，重放日志从新到旧。
6. 对齐只对 rollout instance 有意义，因为只有它把状态索引在时间上。
7. 九步回放（标注为一次录制运行）：
   1. t=1，两个实例都投机过。实例 0 跑到 t=6，那里 r0 与 r2 完成。实例 1 跑到 t=9，
      那里池子满、r3 被抢占。
   2. t=6 的条目弹出并提交，r0 与 r2 完成，释放 7 个块。
   3. router 现在可以放置请求，于是实例 1 到 t=9 的投机被回滚，对齐到 t=6，握着 8 个块里
      的 7 个。
   4. router 把 r4 放到实例 0，这是实例 1 被回滚掉的那次投机无从知道的。
   5. 两边重新投机。实例 0 在 t=7 提交 r4 的 prefill iteration，再投机到 t=10 的 r4 完成。
      实例 1 投机到 t=9 的 r3 抢占。
   6. t=9 的抢占弹出并提交，r3 失去 4 个块，保留 8 个已生成 token。
   7. 抢占可能把工作交给另一个实例，于是实例 0 到 t=10 的投机被回滚，fleet 对齐到 t=9。
   8. router 从实例 1 收回 r3，可以放到别处，因为回放把 `max_waiting_after_preempt`
      设成 0 并关掉了轨迹粘性。
   9. router 把 r3 放到实例 0，它必须重新 prefill 那 14 个 token。
8. 图：`/_static/img/replay/fleet-k3.png`（t=6，实例 0 提交、实例 1 回滚到 t=6）与
   `fleet-k9.png`（r3 换了实例）。图注用 manifest caption。
9. 常见误解：一条，`A rolled back event is not an event that did not happen. It happened,
   and then it was undone.`

- [ ] **Step 2: 追加 toctree 并构建**

`how-it-works/index.md` toctree 追加 `fleet`。运行 `make -C docs strict`。

- [ ] **Step 3: 提交**

```bash
git add docs/pipeline/simulation/how-it-works docs/development/architecture.md
git commit -m "docs(simulation): document the fleet event queue"
```

---

### Task 7: `training.md`

**Files:**
- Create: `docs/pipeline/simulation/how-it-works/training.md`
- Modify: `docs/pipeline/simulation/how-it-works/index.md`（toctree 加本页）
- Modify: `docs/development/architecture.md`（删掉 `generate` 与 `recompute + train + sync`
  两条里关于 deadline 的段落，保留其它）

- [ ] **Step 1: 写页面**

标题 `# The training step`。结构：

1. Goal：`Put the training step in the same queue as everything else, so the loop has one
   kind of entry.`
2. `TrainingStep` 持有 batch、deadline、开始时刻、estimate、工作量、train/sync/recompute
   时长与总 token 数。点名 `srl/component/training/system.py`。
3. 训练事件的时刻是 deadline，不是循环条件。理由：一个事件循环只该有一个停止条件，就是
   队列空。
4. 训练事件到达时依次做四件事：作废 rollout fleet 并对齐、丢弃 agent proxy 的指针、提交
   自身、写 telemetry 并 publish。
   顺带补一句 `_train_cycle` 做的事：整个 batch 只定价一次，用 batch 的序列长度构造
   `TrainingWorkload`，再向 `TrainingCostModel` 要延迟与峰值内存，recompute 与 sync 各自由
   自己的成本模型给出。这句原来住在 `architecture.md` 的事件循环一节，Task 4 已经删掉那一节，
   现在没有别处讲它。
5. 点明第二步不是作废。publish 不改变任何 tool call 的返回时刻，所以 proxy 只是丢掉一个
   指针，它持有的绝对时刻不需要重算。
6. publish 的两种暂停模式：`abort` 让在途请求丢掉 KV 并重新入队，`in_place` 让它们继续。
7. 五步回放（标注为一次录制运行）：
   1. t=13，三个请求的 batch（r0、r2、r4）被消费，训练开始，deadline 以 `t=17 training`
      进入队列。到 t=14，两个实例分别投机到 t=16 与 t=18。
   2. t=16 训练仍在进行，实例继续生成。r3 完成，r8 在实例 1 上跑，队列里下一个是
      t=17 的 training。
   3. t=17 的条目弹出，实例 0 到 t=18 与实例 1 到 t=22 的投机都被回滚，fleet 对齐到 t=17。
   4. 权重从 v0 发布到 v1，暂停模式是 abort，于是 r5、r6、r7、r8 丢掉 KV 但保留 token
      并被重新放置，r9、r10、r11 在 router 队列里等待。
   5. 下一轮在 t=17 播种队列，两个实例重新 prefill 被中断的请求，到 t=17 分别投机到 t=19
      与 t=23，此时还没有训练条目入队。
8. 图：`/_static/img/replay/training-k1.png` 与 `training-k4.png`。
9. 常见误解：一条，`The training deadline is an entry in the queue, not a comparison the
   loop makes after every pop.`

- [ ] **Step 2: 追加 toctree 并构建**

`how-it-works/index.md` toctree 追加 `training`。运行 `make -C docs strict`。

- [ ] **Step 3: 提交**

```bash
git add docs/pipeline/simulation/how-it-works docs/development/architecture.md
git commit -m "docs(simulation): document the training step"
```

---

### Task 8: `agent.md`

**Files:**
- Create: `docs/pipeline/simulation/how-it-works/agent.md`
- Modify: `docs/pipeline/simulation/how-it-works/index.md`（toctree 加本页）
- Modify: `docs/development/architecture.md`（删掉 `## Multi-turn agentic trajectories` 整节，
  换成一句指向新页）

- [ ] **Step 1: 写页面**

标题 `# Tool calls and multiple turns`。结构：

1. Goal：`Let a response stop mid-generation for a tool call and resume with more context.`
2. 三个数据结构：`Trajectory` 包一个 `Request`，加 `pending_turns` 与 `tool_wait`。
   `ToolTurn` 描述一轮工具的三个数：注入的 token、模拟延迟、下一轮生成长度。
   `PendingToolCall` 记录绝对返回时刻。点名 `srl/component/agent/trajectory.py`。
3. `AgentProxy` 只贡献一个事件，就是最早到期的那个 tool call。点名
   `srl/component/agent/proxy.py`。
4. park 时释放 KV 块但保留哈希，恢复时命中前缀。`prompt_len` 跨轮不变，这是块哈希稳定的
   前提。
5. 为什么 tool call 返回要作废整个 fleet，而 publish 不需要作废 proxy：前者会到达 router，
   改变放置，后者不改任何时刻。
6. 五步回放（数字取自 `traces/stage-4.json`，不是幻灯片字幕）：
   1. t=5 实例 0 跑完 r0 与 r2 的第一轮，两者为一次 t=8 返回的 tool call 挂起，块被释放
      但保留哈希，队列里只多了一条 `t=8 agent proxy`。
   2. 实例 1 的 t=8 条目排在 proxy 之前弹出并原样提交，r1 与 r3 完成，proxy 条目被丢掉
      重推，内容不变。
   3. t=8 有两次返回。r0 先回来，放到实例 0 并投机到 t=9。r2 后回来，那次投机被回滚，
      fleet 对齐到 t=8。
   4. r2 被放到实例 0，尽管实例 1 此刻空闲。两个请求 14 token 的上下文都命中 12 个，
      只重算 2 个。实例 0 投机到 t=11。
   5. t=11 两者完成，`ready=4`。
7. 图：`/_static/img/replay/agent-k1.png` 与 `agent-k4.png`。
8. 常见误解：一条，`Parking a trajectory does not invalidate the fleet. The tool call has
   not returned yet, so nothing can be placed.`

- [ ] **Step 2: 改掉四处指向旧位置的链接**

`docs/pipeline/workload/index.md:63`、`docs/pipeline/simulation/backends.md:66`、
`docs/pipeline/simulation/prefix-cache.md:91`、`docs/pipeline/simulation/routing.md:209` 都用
`{doc}` 指向 `/development/architecture` 讲多轮轨迹。这些链接不会断，所以 strict build 发现不了，
但它们指的内容已经搬走，改成指向本页。

- [ ] **Step 3: 追加 toctree 并构建**

`how-it-works/index.md` toctree 追加 `agent`。运行 `make -C docs strict`。

- [ ] **Step 3: 提交**

```bash
git add docs/pipeline/simulation/how-it-works docs/development/architecture.md
git commit -m "docs(simulation): document tool calls and multiple turns"
```

---

### Task 9: `pipeline/analyze/` 三页

**Files:**
- Create: `docs/pipeline/analyze/index.md`
- Create: `docs/pipeline/analyze/diagnosis.md`
- Create: `docs/pipeline/analyze/forecast.md`
- Modify: `docs/pipeline/index.md`（toctree 加 `analyze/index`）

**Interfaces:**
- Consumes: `srl/diagnosis/__init__.py` 的公开入口、`srl/forecast/__init__.py` 的公开入口、
  `srl/cli/compare.py`、`srl/cli/plot.py`、`srl/visualizer/plots.py`。

- [ ] **Step 1: 写 `index.md`**

标题 `# Analyze`。结构：

1. Goal：`Turn what a run wrote down into an answer about where its time went.`
2. 四类产出与差别：telemetry 是原始事件流，plots 是它的可读投影，diagnosis 回答"这一步的
   时间花在哪"，forecast 回答"照现在这样还要多久"。
3. 一句实话：`srl-plot` 与 `srl-compare` 是命令行工具，diagnosis 与 forecast 目前是库
   接口，没有独立命令。
4. 表：四类产出、入口、输入、输出。

- [ ] **Step 2: 写 `diagnosis.md`**

标题 `# Diagnosis`。必须覆盖：

1. 只读已写出的 JSONL，不重跑仿真。
2. 五个入口与各自回答的问题，逐条：
   - `request_phases`：每个请求的时间线。
   - `steps`：每个训练步被哪个请求卡住。
   - `staleness_breakdown`：整轮运行的 staleness 组成。
   - `consumed_by_step`：每个训练 batch 的同一组成。
   - `bounds`：`span_solo_all` 与 `span_tail_only` 两个乐观上界。
3. `idle_windows` 与 `instance_imbalance`：训练等待时 fleet 在做什么。全部实例都忙说明
   fleet 饱和，实例空闲且 router 队列为空说明工作还不存在，两者对应完全不同的结论。
4. 上界的性质：两个 bound 都固定消费集合与训练时长，只去掉竞争，所以忽略容量。大 headroom
   是机制取胜的必要条件，不是充分条件。
5. 一个可复现命令：用 `srl-staleness-plot`，因为它就是 `staleness_breakdown` 的消费者。
   命令用仓库相对路径与 `output_dir` 占位符，不写绝对路径。
6. 不保证什么：它不预测改动的收益，只说明时间花在哪。

- [ ] **Step 3: 写 `forecast.md`**

标题 `# Forecast`。必须覆盖：

1. `DrainResult` 与 `InstanceForecast`：一个实例上每个请求何时完成。空队列时按 decode
   段推进，有队列时先 decode 一轮再按先来先服务填 prefill 块。
2. KV 是上界，抢占不建模。`kv_overflow` 为真时完成时刻作废。
3. `Interrupt`：把一次计划中的 publish 叠加到回放上，驻留请求在 publish 时被中断。
4. `PipelineForecast`：按 psrl 自己的 reserve/occupy 规则算出每个 buffer 的 READY 时刻
   `F_k`，再串成 `E_k = max(F_k, E_{k-1}) + tau`。
5. `length` 模块：`OracleLength` 与 `NoisyOracleLength`，后者用确定性的 lognormal 误差
   问策略能承受多大的预测误差。
6. 消费者：`inventory_deadline` 路由策略在实际路径上走 `PlanSession` 比较候选放置。`evaluate_placement`
   只有一个离线计时脚本在用，别写成策略的入口。
7. 不保证什么：预测只在该策略自己的模型内自洽，不保证和真实系统一致。

- [ ] **Step 4: 接进 toctree 并构建**

`docs/pipeline/index.md` 的 toctree 在 `simulation/index` 之后加 `analyze/index`。
`analyze/index.md` 的 toctree 列出 `diagnosis` 与 `forecast`。运行 `make -C docs strict`。

- [ ] **Step 5: 提交**

```bash
git add docs/pipeline/analyze docs/pipeline/index.md
git commit -m "docs(analyze): document diagnosis and forecast"
```

---

### Task 10: `overview.md`、`workflow.md`、`pipeline/index.md`、`docs/index.md`

**Files:**
- Create: `docs/getting-started/overview.md`
- Create: `docs/getting-started/workflow.md`
- Modify: `docs/getting-started/index.md`（toctree 加两页）
- Modify: `docs/pipeline/index.md`（四段改五段）
- Modify: `docs/index.md`（换图，改文案）

- [ ] **Step 1: 写 `overview.md`**

标题 `# Overview`。结构：

1. 一段定位：SimRL 在 CPU 上回放一次异步 RL 训练，回答"这个配置会怎样"。
2. 四层图 `/_static/img/simrl-layers.png`。
3. 四段，每段一句 Goal 加一句它不做什么：
   - Profile：`A few cheap measurements, taken once, so we can predict large runs we never
     execute.` 它不建模。
   - Model：`For any state, how long the next step takes and whether it fits.` 它不测量。
   - Simulate：`One clock and one queue replay the rollout and training loop.` 它不接触 GPU。
   - Analyze：`Turn what the run wrote down into an answer about where its time went.`
     它不改写运行。
4. 一张表：四层对应的包路径。
5. 结尾两条链接：`{doc}`/getting-started/workflow`` 与 `{doc}`/pipeline/index``。

- [ ] **Step 2: 写 `workflow.md`**

标题 `# How a run goes`。结构：

1. 系统图 `/_static/img/simrl-system-map.png`。
2. 五步走完一次运行：workload 进来、router 分派、engine 生成、training 消费并 publish、
   telemetry 落盘、analyze 读回来。用编号列表。
3. 三种产物各自回答什么：telemetry 回答"发生了什么"，plots 回答"看起来像什么"，
   diagnosis 回答"时间花在哪"。
4. 链接到 `{doc}`/pipeline/simulation/outputs`` 与 `{doc}`/pipeline/analyze/index``。

- [ ] **Step 3: 改 `pipeline/index.md`**

把开头 `SimRL is one pipeline with four stages` 改成五个阶段，并在表格里加一行 Analyze，
指向 `pipeline/analyze/index`。把那里的 mermaid 图补一个 Analyze 节点。

- [ ] **Step 4: 改 `docs/index.md`**

`Architecture` 一节换成四层图（路径已在 Task 2 改成 `/_static/img/simrl-layers.png`），
正文从三段改成四层，并加一句指向 `{doc}`/getting-started/overview``。

- [ ] **Step 5: 接进 toctree 并构建**

`docs/getting-started/index.md` 的 toctree 在 `concepts` 之前加 `overview` 与 `workflow`。
运行 `make -C docs strict`。

- [ ] **Step 6: 提交**

```bash
git add docs/getting-started docs/pipeline/index.md docs/index.md
git commit -m "docs: add the overview and workflow pages"
```

---

### Task 11: README

**Files:**
- Modify: `README.md`（结构图路径已在 Task 2 换好，这一步只改文字）

- [ ] **Step 1: 改正文**

把 `Three concerns, three components, one documented seam between each pair:` 改成

```markdown
Four layers, each with one job, and a documented seam between each pair:
```

表格加第四行：

```markdown
| Analyze | `srl/telemetry/`, `srl/diagnosis/`, `srl/forecast/`, `srl/visualizer/` | Turns what a run wrote down into plots and a diagnosis, and predicts a live run's near future. Forecast reads the simulator's state, not its logs. Analysis never rewrites what a run recorded. |
```

- [ ] **Step 2: 加 workflow 小节**

在 `How SimRL is built` 之后插入：

```markdown
## 🔁 How a run works

![The SimRL system map](assets/simrl-system-map.png)

One clock, one priority queue, three kinds of participant. Each rollout instance
finds its next event by really executing it, tentatively, while the training
system and the agent proxy report a time they already hold. The earliest event is
committed. When it may give the router work to place, every instance's run-ahead
is taken back and the fleet is aligned to that instant. Otherwise the other
entries stay queued. Durations come from cost models and the workload, and a run
needs no GPU except when a KV-capacity probe has to happen.

The mechanism, with a worked example, is in
[docs/pipeline/simulation/how-it-works/index.md](docs/pipeline/simulation/how-it-works/index.md).
A five-step tour of a run is in
[docs/getting-started/workflow.md](docs/getting-started/workflow.md).
```

- [ ] **Step 3: 检查行数并构建**

```bash
wc -l README.md
```

期望不超过 250 行。运行 `make -C docs strict` 确认文档站没有因为 README 的链接改动而报错。

- [ ] **Step 4: 提交**

```bash
git add README.md
git commit -m "docs(readme): four layers and the system map"
```

---

### Task 12: `development/docs.md`、漂移修复、最终验收

**Files:**
- Modify: `docs/development/docs.md`（owner 表、图工具链、site layout 区块）
- Modify: `docs/development/index.md`（"three layers" 与 "the event loop" 两处导航文案）
- Modify: `docs/development/architecture.md`（确认剩下的引擎方法名是对的，那一段讲的是引擎实例自己的方法）
- Modify: `docs/pipeline/simulation/backends.md`（去掉旧名）
- Modify: `docs/pipeline/simulation/routing.md`（补全 dispatch 的触发点）
- Modify: `docs/reference/limitations.md`（`srl.policy.registry` 改成真实路径）
- Modify: `docs/pipeline/workload/index.md`（`parse_batch_rollout` 改成真实符号）

- [ ] **Step 1: 更新 owner 表**

`docs/development/docs.md` 的 "One owner per fact" 表加两行：

```markdown
| Simulator mechanics, invariants and worked examples | `pipeline/simulation/how-it-works/` |
| Diagnosis, forecast and comparison outputs | `pipeline/analyze/` |
```

把 `Package tree and dependency direction` 那一行的 owner 加一句限定：
`development/architecture.md` owns only the package tree and the dependency direction.

- [ ] **Step 2: 修掉旧符号**

```bash
grep -rn "_invalidate_fleet\|_align_instances" docs --include='*.md' | grep -v superpowers
```

`docs/development/architecture.md` 与 `docs/pipeline/simulation/backends.md` 里的旧名改成
`speculate`、`commit`、`rollback`。改完再跑一次上面的 grep，非 `superpowers/` 的结果必须为零。

只有 `_invalidate_fleet` 与 `_align_instances` 是过期名字，改成带 `rollout` 的现名。
`advance_one_event`、`commit_last_event`、`undo_last_event` 是引擎实例自己的方法，仍然存在，
`backends.md` 用它们描述 `test_engine_cpp_undo_invisible.py` 是对的，不要改。

顺手把两处还没有 owner 的导航文案改成现状：`docs/development/index.md` 里说这一节讲
"three layers" 与 "the event loop"，而现在事件循环已经搬到 `pipeline/simulation/how-it-works/`。
`docs/development/docs.md` 的 site layout 代码块也要补上 `pipeline/simulation/how-it-works/`
与 `pipeline/analyze/`。

- [ ] **Step 3: 修模块路径**

```bash
grep -rn "srl.policy.registry\|parse_batch_rollout" docs --include='*.md' | grep -v superpowers
```

`docs/reference/limitations.md` 的 `srl.policy.registry` 改成实际存在的模块，用
`python -c "print(__import__('srl.policy').__file__)"` 确认后再写。
`docs/pipeline/workload/index.md` 的 `parse_batch_rollout` 改成 `srl/workload/agentic_trace.py`
里真实存在的函数名，先 `grep -n "^def " srl/workload/agentic_trace.py` 确认。

- [ ] **Step 2b: 收尾 `how-it-works` 三页的小口径**

Task 5 与 Task 6 复审留下的措辞问题，一次改完：

- `fleet.md` 的 Goal 句说"收回下一个已提交事件所矛盾的东西"，两头都不够准。收回是**有条件的**：
  一次普通完成如果不给 router 任何可放的东西，就谁都不碰（`_run_engine` docstring 的 cheap path）。
  而一旦收回，收回的是**每一个**开放的投机，不只是被矛盾的那些。改成"当一次提交可能给 router
  工作可放时，收回 fleet 上每一次抢跑"，把条件和范围都写进去。
- `fleet.md` 的 lock-step 一段只说每轮对齐的代价随实例数线性增长，却没说自己一次收回也是逐实例
  的。补一句：队列省的是付这个代价的**频率**，不是单次代价。
- `fleet.md:70-72` 重复了 `index.md` 关于"产出事件就是执行事件"的论述，改成一句指回 index。
- `fleet.md:72-74` 说每个改动都当场记下旧值，实际 `_open_log` 在开头就把实例标量、`waiting` 与
  `running` 的副本、列表长度和每个存活请求的字段全部快照，只有 KV 池是惰性登记。
- `fleet.md:42` 的"其余条目留在队列里"只对 rollout 条目成立，完成之后 agent proxy 的条目会被
  丢掉重推。
- `fleet.md` 与 `architecture.md` 里的训练段落加一句指向 `training.md`，这一页在它们写完之后才出现。
- `training.md` 引用 `training-k1` 时留意：那张图的队列面板画在实例 1 投机之后、推入之前，所以没有
  t=16 那条，并把 t=17 的训练条目标成 "next"。图本身的问题归 `docs/figures/replay`，页面不要复述
  面板内容。
- `how-it-works/index.md`、`fleet.md`、`training.md` 里提到 agent proxy 与 tool call 的地方，加一句
  指向 `agent.md`，这一页最后才出现。
- `.claude/codebase-map.md:30` 说 agentic 运行会强制走 native 引擎。实测 cpp 跑同样的配置结果一致，
  这句要改。
- `docs/pipeline/simulation/backends.md:52-55` 说 `inventory_deadline` 与 `slack_lane` 共用
  `srl/forecast/lanes.py`。实际只有 `slack_lane` 用它。
- `docs/development/architecture.md:126-129` 与 `:244-246` 只把 `length_aware` 与
  `inventory_deadline` 列为 `srl.forecast` 的使用者。实际有五个策略导入它，两个绑定 runtime。
- `docs/development/architecture.md:23` 说 Analyze 层"never changes the run"，与事实不符：两个路由策略
  在运行中用 forecast 做放置决策。改成"不改写运行记录下来的东西"。
- 同一页的包映射漏了 `srl/telemetry/`，而四层图与 `analyze/index.md` 都把它算进 Analyze。
- `docs/development/architecture.md:28-30` 把 telemetry 流说成模拟器与 Analyze 之间唯一的接缝。forecast
  读的是活的 runtime，不是日志，这一句要收窄。
- `docs/development/docs.md` 的 site layout 描述里还写着 "The four stages"，改成五个。
- `docs/index.md:11-14` 的 hero 说 "replay any configuration on CPU ... without a GPU"，但 KV 容量探测
  在缓存未命中时会起一个真的 vLLM。补一句限定，和正文那句一致。
- `docs/pipeline/simulation/domain-gates.md:48` 把 `profiled_dp` 列为会被检查的特征，而
  `training_cost/hydraulis.yaml:74-76` 说没有任何地方拿查询去比它。
- `docs/pipeline/simulation/index.md:130` 与 `docs/pipeline/cost-models/index.md:90` 把"成本模型拒绝
  越界查询"写成普适规则。只有训练模型会这么做，rollout 模型在预测时不读 `feature_ranges`。把两处
  限定到训练侧。
- `docs/pipeline/index.md:3-7` 现在只覆盖 profile / fit / simulate 三段，simulate 到 analyze 的
  telemetry 这条文件交接没人认领。补一句。
- README 的 `How SimRL is built` 表格表头还是 `Stage`、首行还叫 `Measure`，与四层叙事里的
  `Profile` 不一致；`Simulate` 行也漏了 `srl/workload/`。三处对齐到 `overview.md`。
- 设计文档 `2026-11-05-docs-restructure-design.md:238` 的 Analyze 行还写着 `srl-compare` 而漏了
  `srl/telemetry/`，与 `overview.md` 和 README 对齐。
- `docs/pipeline/simulation/prefix-cache.md:84-91` 把 agentic 轮次边界的三个 KV 事实整段写了一遍，
  与 `agent.md` 的 KV 一节重复。缩成一句加链接，事实留给 `agent.md`。
- `docs/development/architecture.md:48` 的包树那一行以 "see below" 结尾，而下面只剩一句指针。改成
  直接写出 `pipeline/simulation/how-it-works/agent.md`。
- `docs/pipeline/simulation/routing.md:205` 说 pin 覆盖 "every loopback path"，随后只列了三处，
  而动态并行的 reshape 也是一处。把 "every" 去掉。
- `docs/pipeline/workload/index.md:62` 有一个遗留的 ` -- `。
- 旧的一节里说过 `write_agentic_trace` 与 `read_agentic_trace` 在
  `srl/workload/agentic/trace.py`，现在站点里没有别处提它们。在 `agent.md` 的 workload 小节补一句。

- [ ] **Step 3a: 修掉搬移后仍指向旧位置的句子**

`docs/development/adapters-and-cost-models.md:160` 让读者去 `/development/architecture` 找
"闭式积分"，而那一节已经搬到 `how-it-works/single-instance`。改成指向新页。

顺带修三处对积分方式的误述，它们不会让构建失败，但会让读者以为所有 decode 段都是精确闭式：

- `docs/pipeline/simulation/backends.md:119` 说 `ComposedRollout` "integrates exactly"，
  实际它用的是格点数值积分
- `docs/pipeline/simulation/outputs.md:149` 把每一行 `decode` 都叫 "closed-form"
- `docs/pipeline/cost-models/composed-rollout.md:179` 把格点误差的数字指向
  `validation.md`，那里并没有
- `docs/pipeline/simulation/backends.md` 的 "Selective undo" 说队列"commits the earliest, and
  rolls back the rest"，而 `_run_engine` 要么收回整个 rollout fleet，要么一个都不收回

- [ ] **Step 3b: 补全 `routing.md` 的 dispatch 触发点**

`docs/pipeline/simulation/routing.md` 的 "When dispatch runs" 列了四个触发点，漏了
tool call 返回之后那一次。`srl/simulator/simulator.py` 有六处 `_dispatch_router()` 调用，
`_resume_from_tool_call()` 之后的那一处就是漏掉的。补上它，否则 `simulation/index.md` 那句
"每一个触发点都在 routing 里有列表"就是假的。

- [ ] **Step 4: 全量验收**

```bash
make -C docs strict
make -C docs figures
git status --short
grep -rn "_invalidate_fleet\|_align_instances" docs --include='*.md' | grep -v superpowers
wc -l README.md
```

期望：strict 零 warning，`make figures` 之后 `git status` 无输出，grep 无输出，
README 不超过 250 行。

- [ ] **Step 5: 提交**

```bash
git add docs/development/docs.md docs/development/architecture.md \
        docs/pipeline/simulation/backends.md docs/reference/limitations.md \
        docs/pipeline/workload/index.md
git commit -m "docs: update the ownership table and fix stale symbols"
```

---

## Self-Review

**Spec coverage:**

| Spec 要求 | 任务 |
|---|---|
| 站点结构五阶段 | Task 10 |
| `how-it-works` 五页 | Task 4 到 Task 8 |
| `analyze/` 三页 | Task 9 |
| `architecture.md` 瘦身 | Task 4 到 Task 8 每步删一节 |
| 图工具链收进 `docs/figures` | Task 1 |
| s13 系统图 | Task 2 |
| 回放帧可重画 | Task 3 |
| README 三处改动 | Task 11 |
| owner 表 | Task 12 |
| 漂移修复 | Task 12 |
| 验收 | Task 12 |

**占位符扫描：** 无 TBD、无 "similar to Task N"、无未定义的符号。Task 12 Step 3 要求先
grep 再改，是因为真实符号名要以代码为准，改法已给出。

**类型一致性：** `OUT_DIRS`、`save_plain`、`slide canvas.PNG_SCALE` 在 Task 1 定义，
Task 2 与 Task 3 直接使用，签名一致。
