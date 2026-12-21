# gazebox

**用眼睛选中屏幕上的东西，交给 AI。**
**Look at something on your screen, hold a key, and hand *that* to AI.**

[中文](#中文) · [English](#english)

```
按住 ⌥ / hold ⌥            框跟着你的目光走 / a box follows your gaze
松开 / release             截下这块区域 → 剪贴板 + ~/.gazebox / region captured → clipboard
  --snap                   AI 在框里高亮最可能的目标 / AI highlights the likely target
  --freefall               鼠标移到目标上，⌃Space 说 "click" / pointer moves there; ⌃Space + "click"
gazebox ask "解释这个"      把选中的东西交给 Freefall（任意模型）/ hand it to Freefall (any model)
```

Webcam only · macOS · MIT · works with [Freefall](https://github.com/walidboulanouar/freefall) (any model) and Claude Code / Codex (MCP)

---

## 中文

### 这是什么

gazebox 用 Mac 自带的摄像头追踪你的视线。它不去猜你看的是哪个像素，摄像头做不到这一点，人的目光本来也是一小块区域，而不是一个点。它只在你看的地方画一个框：

- 松开按键，框住的区域就截下来复制到剪贴板。
- 加 `--snap`：AI 在框里挑出你最可能指的东西（一个函数、一个按钮、一段话）。轻点按键换下一个，停 2 秒就算确认。
- 和 [Freefall](https://github.com/walidboulanouar/freefall) 配合：鼠标会移到你看的东西上，按住 Freefall 的说话键说 "click" 就能点下去。`gazebox ask "解释这个"` 则把你看的东西交给 Freefall，用你在 Freefall 里选的任意模型去处理。
- 通过 MCP，Claude Code 或 Codex 能直接拿到你刚才看的东西，你只要说"改一下这里"。

### 为什么是框，不是光标

- **目光本来就是一块。** 视网膜中央凹大约覆盖 1–2 度视角，注视时眼球也在微微漂移。
- **摄像头追踪更粗。** 误差通常有 2–5 度，在笔记本屏幕上就是好几厘米。gazebox 会在校准时测出你自己的误差，再按这个误差决定框的大小。
- **最后一点精度靠语义，不靠手。** 这借鉴了 MAGIC pointing（Zhai 等，1999）：视线负责粗定位，手负责精调。也借鉴了 Bubble Cursor（Grossman & Balakrishnan，2005）：选中离光标最近的目标，而不是精确的那个像素。在 gazebox 里，精调交给 AI，由它选出语义上最近的东西。
- **框不追眼睛。** 视线只有离开中心一段距离后，框才会移动，这样眼睛不会反过来去追框。
- **取的是你刚才在看的位置。** 松开按键时，gazebox 取之前约 0.35 秒视线的中位数，并跳过最后约 80 毫秒，因为眼睛常常在松手那一刻就移开了。

### 安装（macOS）

需要 Python 3.10 或更高版本。

```bash
git clone https://github.com/zsq4228/gazebox.git && cd gazebox
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[all]"        # 核心功能 + Claude 收拢 + MCP
gazebox doctor                 # 下载人脸模型，检查权限
```

在「系统设置 → 隐私与安全性」里，给**你用的终端 App** 打开以下权限，然后重启终端：

| 权限 | 用途 |
|---|---|
| 摄像头 | 追踪视线 |
| 屏幕录制 | 截取选中的区域 |
| 辅助功能 + 输入监控 | 全局按键，以及移动鼠标（`--warp`、`--freefall`） |

### 使用

```bash
gazebox calibrate              # 看 17 个圆点（约 30 秒），最后报告你的误差
gazebox run                    # 按住右 Option，看，松开
gazebox run --snap             # 再让 Claude 在框里挑出目标
gazebox run --warp             # 每次选完都把鼠标移过去
gazebox run --key f13          # 换按键：任意 pynput 键名，或单个字符
```

光线、座位或屏幕变了，就重新校准一次。用的时候，头尽量保持在校准时的位置附近。

`--snap` **只把选中的那一小块截图**发给 Claude API（需要设置 `ANTHROPIC_API_KEY`，或运行过 `ant auth login`）。默认用 `claude-opus-5-5`、`--effort low`。想更快，可以换成 `--model claude-haiku-5-5`。

### 和 Freefall 一起用（任意模型）

[Freefall](https://github.com/walidboulanouar/freefall) 是开源的语音 + 屏幕 Agent，支持 OpenAI、Anthropic、Gemini、OpenRouter、DeepSeek，以及本地的 Ollama、LM Studio 等任意模型。两边各管一件事：gazebox 负责"哪里"，Freefall 和你在里面选的模型负责"做什么"。

**方式一：用眼睛点（只需要 Freefall App）**

```bash
gazebox run --freefall
```

看着目标，按住 ⌥，松开，鼠标会移到目标中心。然后按住 Freefall 的说话键（默认 ⌃Space），说 "click""double click""right click" 或 "scroll down"。Freefall App 会把这些即时指令直接作用在鼠标所在的位置，不调用模型，所以很快，也不需要额外配置。

**方式二：让模型处理你看的东西（需要 Freefall 的命令行工具）**

像"这是什么""往这里输入 hello"这种需要模型理解的请求，要用 `gazebox ask`。Freefall App 的规划器不会读鼠标位置，所以 gazebox 会把"你看的是什么、在屏幕哪里"写进任务文字里交给它。

```bash
gazebox ask "点一下它"                                    # 用 Freefall 当前的模型
gazebox ask "解释这个报错" --mode guide --wait             # Guide 模式：只讲解、只指，不动手
gazebox ask "click it" --provider ollama:qwen3-vl:4b      # 指定模型（必须是 Freefall 里已经配置好的）
```

`ask` 会先把鼠标移到你最近一次选中的东西上，再通过 MCP（`freefall mcp`）给 Freefall 下一个任务，任务文字里会写明你选的是什么、在屏幕的哪个位置。你可以用 Raycast 或「快捷指令」把常用的指令绑到快捷键上。如果 `freefall` 命令不在 PATH 里，用 `GAZEBOX_FREEFALL_CMD` 环境变量指定它的路径。

**注意：** 在 Freefall 的 Drive 和 Dry-run 模式下，移动鼠标会让正在执行的任务停下来，所以要先选、再说话。如果你一直开着 gazebox，可以在 Freefall 的 Settings > Safety > Pointer tolerance 里选 Assistive。

### Claude Code / Codex（MCP）

```bash
claude mcp add gazebox -- "$(pwd)/.venv/bin/gazebox" mcp
claude mcp add freefall -- freefall mcp        # 可选：让 Claude Code 也能操作屏幕
```

Codex 的写法是在 `~/.codex/config.toml` 里加一段 `[mcp_servers.gazebox]`，`command` 填 gazebox 的路径，`args = ["mcp"]`。

配好之后，选中目标，再说"重构这个"或"这个报错什么意思"。Agent 会调用 `get_gaze_selection`，拿到截图、AI 给的标签、屏幕坐标和周围的区域。

### 隐私

- 摄像头画面只在本机用 MediaPipe 处理，不保存，也不上传。
- 选中的内容保存在 `~/.gazebox/selections`（只留最近 50 条），同时复制到剪贴板。
- 只有开了 `--snap`，选中的那块截图才会发给 Anthropic API。用 Freefall 时，屏幕发给谁，由你在 Freefall 里的设置决定。

### 原理

```
摄像头 ─► MediaPipe 人脸关键点（478 个点，含虹膜）
       ─► 特征：两只眼睛的虹膜偏移、脸的位置、头部偏转和俯仰
       ─► 校准时拟合的岭回归（对头部的项加重惩罚）
       ─► One Euro 滤波 ─► 带死区的框 ─► 松开时取中位数
       ─► 截图 ─► [Claude：最多 3 个候选框] ─► 确认 ─► 剪贴板 / MCP / 移动鼠标 → Freefall
```

### 已知限制

- 只支持主显示器，校准结果和屏幕分辨率绑定。
- 全屏 App 在独立的桌面空间里时，悬浮框可能不显示。
- Esc 也会传给你当前正在用的 App（gazebox 不拦截按键）。
- 摄像头的精度受光线和眼镜影响很大。能指到一块区域，指不到一个像素。

### 路线图

- 先用 macOS 辅助功能树拿到精确的控件框，再交给 AI。
- 按住按键的同时说话（"这个""解释一下"）。
- 编辑器插件：把框换算成 `文件:行号`。
- 两步放大（看 → 区域放大 → 再看一次），适合控件很密的界面。
- 多显示器。
- 把视线做成 Freefall 的正式输入（向上游提 PR）。

### 开发

```bash
pip install -e ".[dev]"
pytest
```

测试可以在无界面的环境下跑（`QT_QPA_PLATFORM=offscreen`），用的是模拟的视线特征、假摄像头、假按键、模拟的 Claude API 和一个假的 Freefall。设置 `GAZEBOX_TEST_FREEFALL_BIN=/path/to/freefall`，还会额外对真实的 `freefall mcp` 跑一次握手测试。

---

## English

### What it is

gazebox turns your Mac's built-in webcam into a rough gaze pointer. It does not try
to find the exact pixel you are looking at, because webcams can't, and human gaze
is a patch rather than a point. It draws a box around where you are looking:

- **Release the key** and the region is copied to the clipboard.
- **`--snap`**: AI picks the thing inside the box you most likely meant (a function,
  a button, a paragraph). Tap to cycle, wait to accept.
- **With [Freefall](https://github.com/walidboulanouar/freefall)**: the pointer moves
  to what you looked at, so holding Freefall's talk key and saying "click" clicks it.
  `gazebox ask "explain this"` hands what you looked at to Freefall, which handles it
  with whatever model you picked there.
- **MCP**: Claude Code or Codex can fetch what you just looked at, so "fix *this*" works.

### Why a box (and not a cursor)

- **Gaze is a patch, not a point.** The fovea covers about 1–2° of visual angle,
  and the eyes drift even during a fixation.
- **Webcam gaze is worse still.** It is typically off by 2–5°, a few centimetres on
  a laptop screen. gazebox measures your own error during calibration and sizes the
  box from it.
- **The last bit of precision comes from meaning, not motor control.** This follows
  MAGIC pointing (Zhai et al., 1999), where gaze gets you near and the hand finishes,
  and the Bubble Cursor (Grossman & Balakrishnan, 2005), where the target is the
  nearest one rather than the exact pixel. Here AI finishes the job by picking the
  *semantically* nearest thing.
- **The box doesn't chase your eyes.** The box only moves when your gaze leaves a
  dead zone, so it does not pull your eyes after it.
- **Selection uses where you were looking, not where you look at release.** On
  release, gazebox takes the median gaze over the preceding ~0.35 s and ignores the
  last ~80 ms, when the eyes often move away.

### Install (macOS)

Requires Python 3.10+.

```bash
git clone https://github.com/zsq4228/gazebox.git && cd gazebox
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[all]"        # core + Claude snap + MCP
gazebox doctor                 # downloads the face model and checks permissions
```

Grant these to **your terminal app** in *System Settings → Privacy & Security*,
then restart the terminal:

| Permission | Why |
|---|---|
| Camera | gaze tracking |
| Screen Recording | capturing the selected region |
| Accessibility + Input Monitoring | the global key, and moving the pointer (`--warp`, `--freefall`) |

### Use

```bash
gazebox calibrate              # follow 17 dots (~30 s); prints your accuracy
gazebox run                    # hold right Option, look, release
gazebox run --snap             # + Claude picks the target inside the box
gazebox run --warp             # move the pointer to each selection
gazebox run --key f13          # any pynput key name, or a single character
```

Recalibrate when the lighting, your seat or the screen setup changes. Keep your
head roughly where it was during calibration.

`--snap` sends **only the selected crop** to the Claude API (`ANTHROPIC_API_KEY`
or `ant auth login`). The default model is `claude-opus-5-5` at `--effort low`.
For lower latency, use `--model claude-haiku-5-5`.

### With Freefall (any model)

[Freefall](https://github.com/walidboulanouar/freefall) is an open-source voice-and-screen
agent that works with any model: OpenAI, Anthropic, Gemini, OpenRouter, DeepSeek,
or local Ollama and LM Studio. gazebox supplies the *where*; Freefall and the model
you chose in it do the *what*.

**1. Click with your eyes (needs only the Freefall app)**

```bash
gazebox run --freefall
```

Look, hold ⌥, release, and the pointer jumps to the target. Then hold Freefall's talk
shortcut (⌃Space by default) and say "click", "double click", "right click" or
"scroll down". The Freefall app runs these instant commands at the pointer without
calling a model, so they are fast and need no setup.

**2. Let the model handle what you looked at (needs Freefall's `freefall` CLI)**

Requests the model has to understand, such as "what is this" or "type hello here",
go through `gazebox ask`. The Freefall app's planner is not told the pointer position,
so gazebox writes what you looked at, and where, into the task text.

```bash
gazebox ask "click it"                                   # Freefall's current model
gazebox ask "explain this error" --mode guide --wait     # guide: explain and point, never act
gazebox ask "click it" --provider ollama:qwen3-vl:4b     # pick a model you configured in Freefall
```

`ask` moves the pointer to your latest selection and starts a Freefall task over
MCP (`freefall mcp`). The task text says what you looked at and where. Bind your
favourite instructions to hotkeys with Raycast or Shortcuts. If `freefall` isn't on
your PATH, set `GAZEBOX_FREEFALL_CMD`.

**Note:** in Freefall's Drive and Dry-run modes, moving the pointer stops a running
task, so select first, then speak. If you keep gazebox running all day, set Freefall's
*Settings > Safety > Pointer tolerance* to *Assistive*.

### Claude Code / Codex (MCP)

```bash
claude mcp add gazebox -- "$(pwd)/.venv/bin/gazebox" mcp
claude mcp add freefall -- freefall mcp        # optional: let Claude Code act on the screen too
```

For Codex, add a `[mcp_servers.gazebox]` block to `~/.codex/config.toml`, with
`command` set to the gazebox path and `args = ["mcp"]`.

Then select something and say "refactor this" or "what does this error mean". The
agent calls `get_gaze_selection` and receives the crop, the AI label, the screen
rectangle and the wider region.

### Privacy

- Camera frames are processed locally with MediaPipe and never stored or sent.
- Selections are saved under `~/.gazebox/selections` (the last 50) and copied to the
  clipboard.
- With `--snap`, the selected crop goes to the Anthropic API. With Freefall, your
  Freefall settings decide where the screen goes.

### How it works

```
webcam ─► MediaPipe Face Landmarker (478 points incl. irises)
       ─► features: iris offset in each eye, face position, head yaw/pitch proxies
       ─► ridge regression fitted during calibration (head terms damped)
       ─► One Euro filter ─► sticky box ─► median at release
       ─► screenshot crop ─► [Claude: up to 3 candidate boxes] ─► review
       ─► clipboard / MCP / pointer → Freefall
```

### Known limitations

- Primary display only, and calibration is per screen resolution.
- The overlay may not appear over full-screen apps in their own Space.
- Esc also reaches the app you are using (gazebox doesn't swallow keys).
- Webcam accuracy depends heavily on lighting and glasses. Expect a box, not a cursor.

### Roadmap

- Use the macOS Accessibility tree for exact element boxes before asking AI.
- Voice while holding the key ("this", "explain this").
- An editor plugin that maps the box to `file:line`.
- Two-step zoom (look → region enlarges → look again) for dense UIs.
- Multi-monitor support.
- Gaze as a first-class Freefall input (upstream PR).

### Development

```bash
pip install -e ".[dev]"
pytest
```

The tests run headless (`QT_QPA_PLATFORM=offscreen`) with synthetic gaze features, a
fake camera, fake keys, a mocked Claude API and a fake Freefall. Set
`GAZEBOX_TEST_FREEFALL_BIN=/path/to/freefall` to also run a handshake test against the
real `freefall mcp`.

---

## License / 许可

MIT. Built on [MediaPipe](https://ai.google.dev/edge/mediapipe) (Apache-2.0) and
[PySide6](https://doc.qt.io/qtforpython-6/) (LGPL). Works with
[Freefall](https://github.com/walidboulanouar/freefall) (MIT).
