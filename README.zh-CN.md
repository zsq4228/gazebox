<!-- 中文。英文版是 README.md：两边一起改，tests/test_readme.py 会比对。图片由 scripts/make_readme_assets.py 生成。 -->
<div align="center">
  <img src="docs/assets/logo.svg" width="96" alt="gazebox 的标志">
  <h1>gazebox</h1>
  <p><b>用 Mac 自带的摄像头，靠目光指出屏幕上的东西，让 Skydive、Codex 和 Claude Code 知道你说的“这个”是哪个。</b></p>
  <p><a href="README.md">English</a> · 简体中文</p>
  <p>
    <a href="https://github.com/zsq4228/gazebox/actions/workflows/ci.yml"><img src="https://img.shields.io/github/actions/workflow/status/zsq4228/gazebox/ci.yml?branch=main&label=tests" alt="测试"></a>
    <img src="https://img.shields.io/badge/platform-macOS-black?logo=apple" alt="平台：macOS">
    <img src="https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white" alt="Python 3.10 或更高">
    <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-green" alt="许可：MIT"></a>
  </p>
</div>

<!-- demo: 有了 Mac 上的真实录屏以后，用它替换 hero.svg（docs/assets/demo.gif，宽约 800 px，小于 1 MB）。要录什么见 docs/assets/README.md。 -->
<p align="center">
  <img src="docs/assets/hero.svg" width="840" alt="示意图：在一块画出来的屏幕上，灰色圆盘表示眼睛停在哪里。按住右 Option 时，有个蓝色的框跟着它走，稍微偏在一边。松开后，这块区域留下一个洋红色的框，标签写着 gazebox: this，然后对 Skydive 说 click this。">
</p>
<p align="center"><sub>这是示意图，不是录屏。框和标记是按 gazebox 实际的画法画的。屏幕是画出来的；灰色圆盘表示你在看哪里，gazebox 并不画它。</sub></p>

gazebox 用 Mac 自带的摄像头追踪视线。摄像头的误差有几厘米，所以 gazebox 选的是一块区域，不是一个像素：按住 <kbd>右 Option</kbd>，看着目标，松开。这块区域的截图进剪贴板，同时存下来，并附一段文字，说明里面有什么。Skydive 在运行的时候，gazebox 还会把这块区域在屏幕上标出来，让 Skydive 看得见。

## 快速开始

需要一台 Apple 芯片的 Mac，macOS 13 或更高版本，带摄像头。[uv](https://docs.astral.sh/uv/) 会把 gazebox 和它要用的 Python 一起装好。

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

新开一个终端窗口，然后：

```bash
uv tool install --python 3.12 "gazebox[all] @ https://github.com/zsq4228/gazebox/archive/refs/heads/main.zip"
gazebox
```

第一次运行 `gazebox`，它会带你把缺的东西补齐：给终端 App 的三项 macOS 权限（摄像头、输入监控、屏幕录制），一个 3.8 MB 的人脸模型，大约 30 秒的校准，最后试一下右 Option 这个键。以后再运行就直接启动。细节见[第一次运行](#第一次运行)。

按住这个键的时候，有一个蓝色的框，表示 gazebox 认为你在看哪里。一松开，框里的内容就截下来了。每次启动，屏幕中央还会出现一个圆点。看着它，短按一下 <kbd>右 Option</kbd>，gazebox 就按你今天的坐姿重新对准。

## 配合 Skydive

Skydive 是 ChatGPT 桌面 App 里的一个模式：你说话，它看着你的屏幕。

> [!NOTE]
> Skydive 不加载插件，也不接 MCP 服务器。这一点在 2026-12-31 对照 OpenAI 的文档和正式发布的 App 核实过。gazebox 只能把东西显示在屏幕上给它看，而且这个版本的标记还没有和 Skydive 一起试过。

不过 Skydive 一直在看你的屏幕，设置里还有一栏 Custom instructions。gazebox 用的就是这两样。

1. 运行一次 `gazebox skydive`，把它打印的那段文字粘贴到 ChatGPT 桌面 App 的 Settings > Integrations > Skydive > Custom instructions。这段文字是英文的，告诉 Skydive 标记是什么意思，里面举的指代词是 this、that、here 和 it。对 Skydive 说中文的“这个”管不管用，还没有试过。
2. 启动 `gazebox`。只要 Skydive 在运行，每次选中的地方都会留下一个洋红色的框，标签写着 `gazebox: this`。Skydive 什么时候启动、什么时候退出，gazebox 自己会发现。
3. 看着目标，按住 <kbd>右 Option</kbd>，松开。然后告诉 Skydive 做什么：“点这个”“这是什么”。

<p align="center">
  <img src="docs/assets/marker.png" width="720" alt="两幅图。左边是白色页面：一个洋红色的框围住一块区域，里面有几行文字、一张图和一个按钮，标签写着 gazebox: this。右边是深色页面：同样的框只围住那个按钮，标签写着 gazebox: this = Export。">
</p>
<p align="center"><sub>gazebox 自己的悬浮层，画在一张示意页面上。左：标记框住一块区域。右：标记缩到一个控件上。要开了辅助功能权限才会这样，这项权限是可选的。</sub></p>

- 标记会一直留着，直到你下一次选中、短按一下这个键，或者满 60 秒。框住的内容滚走了或者变了，它会提前消失。它不挡鼠标点击。
- 先选，再说话。Skydive 常常不等你说完就开始动手，而且把移动鼠标和打字当作你要接手。按这个键可能也算打字。
- 如果 Skydive 没有按框来理解，就把标记直接说出来：“点洋红色框里的那个东西”。`--marker-scale 1.5` 会把标记画大一些。如果 Skydive 还是不理它，请提 issue。
- gazebox 只能判断 Skydive 这个 App 是不是在运行，而装了以后它可能一直在运行。不想要标记，可以在菜单栏的 gazebox 菜单里取消勾选 Skydive mode，或者用 `--mode plain` 启动。

## 配合 Codex、ChatGPT 和 Claude Code

这个仓库同时是 Codex 和 ChatGPT 桌面 App 的插件。插件装进 ChatGPT 桌面 App，也就是 Skydive 所在的那个 App，但 Skydive 从不调用它。调用它的是 Codex 和 ChatGPT 的任务，任务里的语音对话也算。一共四个 MCP 工具，只读取 gazebox 存下的内容，不改任何东西。

```bash
codex plugin marketplace add zsq4228/gazebox
codex plugin add gazebox@gazebox
```

也可以只运行第一行，然后重启 ChatGPT 桌面 App，在它的插件列表里安装 gazebox。装好以后选中一个东西，说“修一下这个”。

| 工具 | agent 拿到什么 |
|---|---|
| `get_gaze_selection` | 你最近一次选中的内容：先是 gazebox 在那里读到的文字描述，再是截图 |
| `wait_for_gaze_selection` | 你下一次选中的内容，用在它请你选一下之后 |
| `get_gaze_context` | 那一刻的整个屏幕，选区用框标出 |
| `list_gaze_selections` | 最近几次选中的内容，用于“把这个改得和那个一样” |

插件里不含 gazebox 本身。它启动的是你装好的那一个，插件自带的 setup skill 可以让 agent 带你装好。Claude Code 用的是同一个服务器：

```bash
claude mcp add gazebox -- "$(command -v gazebox)" mcp
```

## 一次选择里有什么

| 部分 | 内容 | 需要 |
|---|---|---|
| 截图 | 选区的 PNG，同时在剪贴板里 | 屏幕录制 |
| 屏幕 | 那一刻整个屏幕的缩小图 | 屏幕录制 |
| 位置 | App、窗口标题，以及窗口里打开的网址或文件 | 网址和文件需要辅助功能 |
| 控件 | 视线下的控件和它在界面层级里的位置，前提是能确定是哪一个。确定不了就给出几个候选。 | 辅助功能 |
| 文字 | 框里的文字，离视线近的排在前面 | Apple 的 Vision 绑定，`[all]` 会装上 |

这些文字描述都在你的 Mac 本机生成：名称来自 macOS 的辅助功能接口，文字由 Apple 的 Vision 框架识别。

如果能确定你指的是哪个控件，选中的就是这个控件，不再是整块区域。框会缩到它上面；假如控件叫 Export，标签就写成 `gazebox: this = Export`。`--no-snap-elements` 保留原来的框，`--no-context` 只保留截图。

加上 `--snap`，gazebox 自己认不出控件时会请 Claude 来认。它把截图发给 Claude API，Claude 给出最多 3 个候选，第一个直接选中。再短按一下这个键换下一个，按 <kbd>Esc</kbd> 回到整块区域。要先设置 `ANTHROPIC_API_KEY`。模型是 `claude-opus-5-5`，可以用 `--model` 换成别的。

## 为什么是框，不是光标

<p align="center">
  <img src="docs/assets/box-scale.svg" width="720" alt="同一小块屏幕按同一比例画了三遍，每幅下面有一把以度为单位的尺子。A：中央凹，直径 1 到 2 度。B：它周围 2 到 5 度的一圈，圈上有一次视线估计。C：以这次估计为中心的洋红色框，仍然包住中央凹；另有 40 个小点，其中 38 个在框内。">
</p>
<p align="center"><sub>按比例画的，用的是一份示例校准。尺子的单位是视角的度。</sub></p>

- A：眼睛看得清楚的部分只有 1 到 2 度。
- B：摄像头估计的注视位置通常偏 2 到 5 度，在笔记本屏幕上就是几厘米。图中的点就是一次这样的估计。这个范围来自已发表的摄像头眼动追踪研究。gazebox 自己的误差还没有在很多人身上测过；你的误差是多少，校准完会告诉你。
- C：以这次估计为中心画的框，仍然包住了你看的地方。估计落在这里时，你真正看的地方可能是小点标出的 40 个位置：38 个在框内，2 个在框外。
- 框的大小按校准时在你身上测到的误差来定。宽和高的取法，是让框有大约 95% 的机会包住你看的地方。这是算出来的，不是数出来的命中率，而且前提是你的坐姿和校准时一样。每条边最短 160 px，最长是屏幕高度的 0.6 倍。校准误差太大时会碰到这个上限，这时 gazebox 会告诉你大概能包住几成。
- 框会等视线停稳了再跳过去，这样眼睛不会反过来追着框跑。松开时，取的是 80 毫秒前屏幕上的那个框，因为眼睛常常在松手的一瞬间就移开了。
- 连按两下这个键，启动时的那个圆点会再出来。头的位置和校准时不一样了，下一个框会放大到 1.5 倍，并且提示你。

## 第一次运行

直接运行 `gazebox`（不带子命令），它会先检查一遍已经有什么，再从缺的第一步做起。每次等待时都可以跳过这一步或者退出，下次运行 `gazebox` 会从停下的地方继续。`gazebox setup` 还会列出哪些已经就绪，并且试一下这个键。`gazebox doctor` 只报告：不申请权限，也不下载东西，不过会把摄像头打开一下。

macOS 的权限是给启动 gazebox 的那个 App 的，比如终端或 iTerm，不是给 gazebox 的。gazebox 会告诉你是哪个 App；输入监控和屏幕录制这两项，它还会打开系统设置里对应的页面。摄像头那一项，macOS 自己会弹窗询问。

| 权限 | gazebox 用它做什么 | 必需 |
|---|---|---|
| 摄像头 | 追踪视线 | 是 |
| 输入监控 | 别的 App 在前台时也能知道你按了这个键。不记录任何按键。 | 是 |
| 屏幕录制 | 截取你选中的区域 | 是 |
| 辅助功能 | 认出你看的是哪个控件，以及所在的网页或文件 | 否，第一次运行也不会要 |

想要控件名称，就在“系统设置 > 隐私与安全性 > 辅助功能”里给同一个 App 打开开关，然后重新启动 gazebox。

<p align="center">
  <img src="docs/assets/calibration.svg" width="480" alt="校准画面：深色屏幕上分布着 17 个带编号的圆点。">
</p>
<p align="center"><sub>17 个校准点的真实位置，按出现的顺序编号。实际校准时一次只显示一个点，而且更小。</sub></p>

每个点都参与拟合，也都用来检验：它的误差是用另外 16 个点拟合出的模型测的。屏幕、光线或座位变了，就重新校准：运行 `gazebox calibrate`，或者点菜单栏里的 gazebox 图标，选 Recalibrate。在这个菜单里还可以暂停追踪，暂停时摄像头会关掉。

## 原理

```mermaid
flowchart TD
    lm["MediaPipe face landmarks from the webcam<br/>478 points, irises included"]
    lm --> feat["Iris offsets, face position,<br/>head yaw and pitch"]
    feat --> reg["Ridge regression fitted in calibration,<br/>plus today's re-centre offset"]
    reg --> live["Box on the median of 0.35 s,<br/>with a dead zone"]
    live --> shot["On release: screenshot of the box<br/>shown 80 ms earlier"]
    shot --> clip["Clipboard and marker"]
    shot --> read["Place and control, then text,<br/>kept for the MCP tools"]
```

图里从上到下：摄像头画面里的人脸关键点，虹膜偏移和头部姿态，校准时拟合的岭回归加上当天的对准偏移，停稳后的框，松开时的截图，最后是剪贴板和标记，以及留给 MCP 工具的文字描述。

松开后，截图马上保存、复制并做上标记，然后才去读内容：辅助功能查询有 0.25 秒的时限，文字识别同时进行，时限是 2 秒。

## 选项

`gazebox config` 列出配置文件里能设的每一项，以及它现在的值和来源。`gazebox config --edit` 会创建 `~/.gazebox/config.toml`，里面每项设置都有说明，默认全部注释掉。命令行参数只管这一次运行，优先于配置文件，直接写在 `gazebox` 后面，比如 `gazebox --snap`。

| 配置项 | 命令行参数 | 作用 | 默认 |
|---|---|---|---|
| `hotkey` | `--key` | 要按住的键：`right_option`、`right_command`、`f13`，或者单个字符 | `right_option`，列出来是 `alt_r` |
| `mode` | `--mode` | 什么时候为 Skydive 做标记：`auto` 是它运行时才做，`skydive` 是一直做，`plain` 是不做 | `auto` |
| `pin_seconds` | `--pin` | 标记最多保留多少秒，任何看屏幕的 agent 都能用。0 表示不留标记。 | 为 Skydive 做标记时是 60 |
| `marker_scale` | `--marker-scale` | 标记的缩放倍数。取 1 时，在笔记本屏幕上是 6 px 的线和 20 pt 的标签。 | 1 |
| `snap_elements` | `--no-snap-elements` | 选中你看的那个控件，而不是整块区域 | 开 |
| `context` | `--no-context` | 每次选中都保留屏幕图和文字描述 | 开 |
| `snap` | `--snap` | 让 Claude 在框里挑出目标 | 关 |
| `warp` | `--warp` | 每次选完把鼠标指针移过去，给按指针位置工作的工具用。为 Skydive 做标记时不移动。 | 关 |
| `box_coverage` | `--box-coverage` | 框应该有多大机会包住你看的地方 | 0.95 |

其余参数见 `gazebox run --help`。

## 隐私

| 内容 | 去向 | 什么时候 |
|---|---|---|
| 摄像头画面 | MediaPipe 在你的 Mac 上、在内存里处理。不保存，不上传。 | gazebox 追踪期间 |
| 每次选中的内容：截图、屏幕图、文字描述 | `~/.gazebox/selections`，只留最近 50 条。截图同时进剪贴板。 | 每次选中 |
| 标记下面的屏幕内容 | 大约每秒看两次，只在内存里 | 标记显示期间 |
| 视线坐标、头的位置和转角、按键时间，还有框。没有像素，没有键名。 | `~/.gazebox/traces`，只留最新 200 条 | 只在用 `--trace` 时 |
| 视线特征、人脸关键点和头部姿态。没有图像。 | `~/.gazebox/recordings` | 只在用 `gazebox calibrate --record` 时 |
| 截图 | Anthropic API | 只在用 `--snap` 时 |
| 选中的内容；agent 要的时候再加上屏幕图 | 调用 MCP 工具的那个 agent | 只在它调用时 |

gazebox 不向 Skydive 发送任何东西：Skydive 看到的是它自己拍到的屏幕，上面有标记。辅助功能权限关着时，gazebox 不向任何 App 发辅助功能消息。开着时，它读取视线下的控件，不改动其他 App 里的任何东西，也从不读取密码框里的内容。它唯一的一次下载是人脸模型。

## 现状和已知限制

macOS 相关的代码，CI 里是在真实的 macOS 15 和 macOS 26 上跑的：悬浮层是否出现在屏幕截图里，按键监听，读取控件和文字，还有用模拟摄像头从按下到留下标记完整选一次。CI 没有摄像头，答不了权限弹窗，也没有 Skydive。这几样由作者在 Mac 上手动测试，这个版本还没有测过。

<p align="center">
  <img src="docs/screenshots/ci-macos26-marker.png" width="480" alt="一个 macOS 窗口，里面有一个写着 Export report 的按钮。按钮外面是一圈粗的洋红色框，标签是“gazebox: this = Export report”。">
</p>
<p align="center"><sub>CI 在 macOS 26 上跑出来的真实截图。模拟摄像头看向按钮旁边 40 px 的位置，标记贴到了按钮上。</sub></p>

- 只支持主显示器。一份校准只对应一种屏幕尺寸。
- 全屏 App 独占一个空间（Space），悬浮层可能显示不到它上面。
- <kbd>Esc</kbd> 也会传给你正在用的 App。gazebox 不拦截按键。
- 标记会出现在你自己的截图和录屏里。
- 背后有光源、眼镜反光，都会让追踪差很多。
- 工具栏很密时，往往确定不了是哪个控件，拿到的是整个框和几个候选。
- 框里的内容大部分没变时，标记不会消失。标记下面是视频时，它也一直不会消失。

## 常见问题

<details>
<summary>框离我看的地方很远</summary>

连按两下 <kbd>右 Option</kbd>，看着圆点。还不行的话，把头放在平时工作的位置，运行 `gazebox calibrate`。
</details>

<details>
<summary>按住右 Option 没有反应</summary>

运行 `gazebox doctor`。多数情况是终端 App 的输入监控没开，或者打开以后还没有退出重开过。“安全键盘输入”（Secure Keyboard Entry）开着时也会挡住这个键。在“终端”里，它在“终端”菜单下。
</details>

<details>
<summary>截图里只有桌面壁纸</summary>

启动 gazebox 的那个 App 没有屏幕录制权限。到“系统设置 > 隐私与安全性 > 录屏与系统录音”（较早的 macOS 上叫“屏幕录制”）把这个 App 的开关打开，然后退出它再重新打开。
</details>

## 相关项目

截至 2026-12-31：

- [Fovea](https://hellofovea.com/) 是一款商业 Mac App。你看着目标说“this”，agent 就拿到一张标出注视位置的截图。
- [gaze-bridge](https://github.com/youfoundbruno/gaze-bridge) 是开源项目：摄像头眼动追踪，按住一个键同时说话，吸附到控件，还有一个带历史记录工具的 MCP 服务器。
- [GazeLab](https://github.com/jocelynjia0201/GazeLab) 是开源的 Swift App，为 Skydive 画出视线圆环和框，并记录了它和 Skydive 一起测试的结果。它也有一个 MCP 服务器。
- [GazeMirror](https://github.com/jscholler/GazeMirror) 给 Skydive 看一张悬浮的小地图，上面有一个点表示你在看哪里。
- [Pinpoint](https://github.com/Ayush0054/pinpoint) 在原位为 Skydive 画一个圆环，并把它暴露成辅助功能元素。

gazebox 不一样的地方在选区的大小：框按校准时在你身上测到的误差来定。和 GazeLab 一样，它是开源的，既有给看屏幕的 agent 的标记，也有给会调用工具的 agent 的 MCP 服务器。

## 路线图

- 多显示器。
- 编辑器插件，把选区对应到文件和行号。
- 两步放大，用于控件很密的界面：看一眼，区域放大，再看一眼。
- 如果 Skydive 以后支持插件，把选中的内容直接传给它。

## 开发

```bash
git clone https://github.com/zsq4228/gazebox.git && cd gazebox
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest
```

跑测试不用摄像头、屏幕，也不用 Mac。[CONTRIBUTING.md](CONTRIBUTING.md) 讲了怎么重新生成图片，以及提交问题时要附上什么。[CHANGELOG.md](CHANGELOG.md) 列出每个版本的变化。

## 致谢

gazebox 用了 [MediaPipe](https://ai.google.dev/edge/mediapipe)（Apache-2.0）和 [Qt for Python](https://doc.qt.io/qtforpython-6/)（LGPL）。“视线负责指到附近，剩下的交给别的办法”这个思路来自 MAGIC pointing（Zhai、Morimoto 和 Ihde，1999）和 Bubble Cursor（Grossman 和 Balakrishnan，2005）。另外用到了 One Euro 滤波器（Casiez、Roussel 和 Vogel，2012）。

## 许可

MIT，见 [LICENSE](LICENSE)。
