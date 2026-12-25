# gazebox

用眼睛选中屏幕上的东西，交给 AI。

Look at something on your screen, hold a key, and hand it to AI.

[中文](#中文) | [English](#english)

---

## 中文

### 这是什么

gazebox 用 Mac 自带的摄像头追踪视线。它不去猜你看的是哪个像素，摄像头做不到这一点，人的目光本来也是一小块区域，而不是一个点。它只在你看的地方画一个框。

```bash
gazebox calibrate          # 看 17 个圆点，约 30 秒
gazebox run                # 按住右 Option，看着目标，松开
```

松开按键，框住的区域就截下来，复制到剪贴板。接下来可以这样用：

- 配合 OpenAI Skydive：选中的地方会留一个标记，Skydive 看得见。你说"点这个"，它就知道"这个"是哪个。
- 配合 Codex、ChatGPT、Claude Code：装上插件或 MCP 后，你说"改一下这里"，它们会自己去取你刚才看的区域。
- 加 `--snap`：让 Claude 在框里挑出你最可能指的东西，比如一个函数、一个按钮。轻点按键换下一个，停 2 秒算确认。

### 为什么是框，不是光标

- 目光本来就是一块。视网膜中央凹大约覆盖 1 到 2 度视角，注视时眼球也在微微漂移。
- 摄像头追踪更粗，误差通常有 2 到 5 度，在笔记本屏幕上就是好几厘米。gazebox 在校准时测出你自己的误差，再按这个误差决定框的大小。
- 最后一点精度靠语义，不靠手。这个思路来自 MAGIC pointing（Zhai 等，1999）和 Bubble Cursor（Grossman 和 Balakrishnan，2005）：视线负责指到附近，剩下的交给别的办法。在这里，剩下的交给 AI。
- 框不追眼睛。视线离开中心一段距离后，框才会移动，这样眼睛不会反过来去追框。
- 取的是你刚才在看的位置。松开按键时，gazebox 取之前约 0.35 秒视线的中位数，跳过最后约 80 毫秒，因为眼睛常常在松手那一刻就移开了。

### 安装

需要 macOS 和 Python 3.10 以上。

```bash
git clone https://github.com/zsq4228/gazebox.git && cd gazebox
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[all]"
gazebox doctor             # 下载人脸模型，检查权限
```

在「系统设置 → 隐私与安全性」里，给你用的终端 App 打开下面这些权限，然后重启终端：

| 权限 | 用途 |
|---|---|
| 摄像头 | 追踪视线 |
| 屏幕录制 | 截取选中的区域 |
| 辅助功能、输入监控 | 全局按键，以及 `--warp` 移动鼠标 |

### 使用

```bash
gazebox calibrate          # 校准，最后会报告你的误差
gazebox run                # 按住右 Option，看，松开
gazebox run --skydive      # 配合 Skydive，见下一节
gazebox run --snap         # 让 Claude 在框里挑出目标
gazebox run --warp         # 每次选完把鼠标移过去
gazebox run --key f13      # 换按键
```

光线、座位或屏幕变了，就重新校准一次。用的时候，头尽量保持在校准时的位置附近。

`--snap` 只把选中的那一小块截图发给 Claude API，需要 `ANTHROPIC_API_KEY`。默认用 `claude-opus-5-5`，想更快可以加 `--model claude-haiku-5-5`。

### 配合 Skydive

Skydive 是 ChatGPT 桌面 App 里的语音加屏幕模式。它目前不加载插件，也不接 MCP，所以没有接口能把"我在看哪里"直接传给它。不过它一直在看你的屏幕，设置里还有一栏自定义指令。gazebox 用的就是这两样。

1. 运行 `gazebox skydive`。它会打印一段说明，在 Mac 上同时复制到剪贴板。把它粘贴到 ChatGPT 桌面 App 的 Settings → Integrations → Skydive → Custom instructions。只用做一次。
2. 运行 `gazebox run --skydive`。
3. 看着目标，按住右 Option，松开。目标会被一个洋红色的框标出来，框上有个小标签写着 `gazebox: this`，保留 20 秒。
4. 对 Skydive 说"点这个""这是什么""把这个改个名字"。

几点说明：

- 框只是画在屏幕最上层，点击会穿过去，不挡 Skydive 操作。
- 轻点一下右 Option 或按 Esc，可以提前清掉框。`--pin 秒数` 可以改保留时间。
- 先选，再说话。Skydive 把鼠标和键盘输入当作你要接手，所以这个模式下 gazebox 不移动鼠标。
- 不需要 `--snap`。框是粗的，具体指哪个控件，Skydive 会结合你说的话判断。

Skydive 模式是 0.3 新加的。标记的样子和保留时间如果不合适，欢迎提 issue。

### Codex 和 ChatGPT 插件

仓库里带了一个插件，在 `plugins/gazebox`，给 Codex 和 ChatGPT 桌面 App 用。装上以后，先用眼睛选中，再说"修一下这个"，它会自己取回你刚才看的区域。

```bash
codex plugin marketplace add zsq4228/gazebox
codex plugin add gazebox@gazebox
```

也可以加完 marketplace 后重启 ChatGPT 桌面 App，在插件目录里安装。

插件靠 gazebox 最近一次运行时记下的 Python 路径找到它。所以 gazebox 装在虚拟环境里也没关系，先跑过一次 `gazebox doctor` 就行。

Skydive 本身用不了这个插件，它走的是上一节的标记方式。

### Claude Code

```bash
claude mcp add gazebox -- "$(pwd)/.venv/bin/gazebox" mcp
```

选中目标后说"重构这个"或"这个报错什么意思"。它会调用 `get_gaze_selection`，拿到截图、屏幕坐标和周围的区域。

### 隐私

- 摄像头画面只在本机用 MediaPipe 处理，不保存，不上传。
- 选中的内容保存在 `~/.gazebox/selections`，只留最近 50 条，同时复制到剪贴板。
- 开了 `--snap`，选中的那块截图会发给 Anthropic API。
- 用插件或 MCP 时，选中的那块截图会交给调用它的那个 AI。
- gazebox 不向 Skydive 发送任何东西。Skydive 看到的是它自己录的屏幕。

### 原理

```
摄像头 → MediaPipe 人脸关键点（478 个点，含虹膜）
       → 特征：两只眼睛的虹膜偏移、脸的位置、头部偏转和俯仰
       → 校准时拟合的岭回归，对头部的项加重惩罚
       → One Euro 滤波 → 带死区的框 → 松开时取中位数
       → 截图 → 剪贴板、MCP、屏幕上的标记
```

### 已知限制

- 只支持主显示器，校准结果和屏幕分辨率绑定。
- 全屏 App 在独立的桌面空间里时，悬浮框可能不显示。
- Esc 也会传给你正在用的 App，gazebox 不拦截按键。
- 标记框会出现在你自己的截图和录屏里。
- 摄像头的精度受光线和眼镜影响很大。它能指到一块区域，指不到一个像素。

### 路线图

- 用 macOS 辅助功能树拿到精确的控件框。
- 编辑器插件，把框换算成文件和行号。
- 两步放大：看一眼，区域放大，再看一眼。适合控件很密的界面。
- 多显示器。
- Skydive 支持插件以后，把选区直接传给它。

### 开发

```bash
pip install -e ".[dev]"
pytest
```

测试不需要摄像头和屏幕，用的是模拟的视线数据、假按键和模拟的 Claude API。

---

## English

### What it is

gazebox tracks your gaze with the Mac's built-in webcam. It does not try to find the exact pixel you are looking at. A webcam can't do that, and human gaze is a small patch rather than a point. It draws a box around where you are looking.

```bash
gazebox calibrate          # follow 17 dots, about 30 seconds
gazebox run                # hold right Option, look at the target, release
```

When you release the key, the region in the box is captured and copied to the clipboard. From there:

- With OpenAI Skydive: the selection stays marked on screen, where Skydive can see it. Say "click this" and it knows which thing you mean.
- With Codex, ChatGPT or Claude Code: install the plugin or the MCP server, say "fix this", and the agent fetches the region you just looked at.
- With `--snap`: Claude picks the thing inside the box you most likely meant, such as a function or a button. Tap the key for the next candidate, or wait 2 seconds to accept.

### Why a box and not a cursor

- Gaze is a patch. The fovea covers about 1 to 2 degrees of visual angle, and the eyes drift even while you fixate.
- Webcam tracking is coarser still. It is typically off by 2 to 5 degrees, which is a few centimetres on a laptop screen. gazebox measures your own error during calibration and sizes the box from it.
- The last bit of precision comes from meaning, not from the hand. The idea follows MAGIC pointing (Zhai et al., 1999) and the Bubble Cursor (Grossman and Balakrishnan, 2005): gaze gets you near, and something else finishes. Here AI finishes.
- The box does not chase your eyes. It moves only after your gaze leaves a dead zone, so your eyes don't end up following the box.
- The selection is where you were looking. On release, gazebox takes the median gaze over the previous 0.35 seconds and skips the last 80 milliseconds, because the eyes often leave just as the key comes up.

### Install

Requires macOS and Python 3.10 or later.

```bash
git clone https://github.com/zsq4228/gazebox.git && cd gazebox
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[all]"
gazebox doctor             # downloads the face model and checks permissions
```

In System Settings → Privacy & Security, give your terminal app these permissions, then restart it:

| Permission | Used for |
|---|---|
| Camera | gaze tracking |
| Screen Recording | capturing the selected region |
| Accessibility, Input Monitoring | the global key, and moving the pointer with `--warp` |

### Use

```bash
gazebox calibrate          # calibrate; reports your error at the end
gazebox run                # hold right Option, look, release
gazebox run --skydive      # work with Skydive, see the next section
gazebox run --snap         # let Claude pick the target inside the box
gazebox run --warp         # move the pointer to each selection
gazebox run --key f13      # use another key
```

Calibrate again when the lighting, your seat or the screen changes. Keep your head roughly where it was during calibration.

`--snap` sends only the selected crop to the Claude API and needs `ANTHROPIC_API_KEY`. The default model is `claude-opus-5-5`. Add `--model claude-haiku-5-5` for a faster answer.

### With Skydive

Skydive is the voice-and-screen mode of the ChatGPT desktop app. It does not load plugins or MCP servers at the moment, so there is no interface for telling it where you are looking. It does watch your screen, and its settings have a Custom instructions field. gazebox uses those two things.

1. Run `gazebox skydive`. It prints a short text and, on a Mac, copies it to the clipboard. Paste it into the ChatGPT desktop app under Settings → Integrations → Skydive → Custom instructions. You do this once.
2. Run `gazebox run --skydive`.
3. Look at the target, hold right Option, release. A magenta frame with a small tag reading `gazebox: this` marks it for 20 seconds.
4. Tell Skydive "click this", "what is this" or "rename this".

Notes:

- The frame is only drawn on top of the screen. Clicks pass through it, so it does not get in Skydive's way.
- Tap right Option or press Esc to clear the frame early. `--pin SECONDS` changes how long it stays.
- Select first, then speak. Skydive treats mouse and keyboard input as you taking over, so gazebox leaves the pointer alone in this mode.
- You don't need `--snap`. The frame is approximate, and Skydive works out the exact element from what you say.

Skydive mode is new in 0.3. If the marker's look or timing doesn't work for you, please open an issue.

### Codex and ChatGPT plugin

The repository includes a plugin in `plugins/gazebox` for Codex and the ChatGPT desktop app. With it installed, select something with your eyes, say "fix this", and the agent fetches the region you looked at.

```bash
codex plugin marketplace add zsq4228/gazebox
codex plugin add gazebox@gazebox
```

You can also add the marketplace, restart the ChatGPT desktop app and install it from the plugin directory.

The plugin finds gazebox through the Python path that gazebox records each time it runs. A virtualenv install works, as long as you have run `gazebox doctor` once.

Skydive itself cannot use this plugin. It works through the marker described above.

### Claude Code

```bash
claude mcp add gazebox -- "$(pwd)/.venv/bin/gazebox" mcp
```

Select something and say "refactor this" or "what does this error mean". The agent calls `get_gaze_selection` and gets the crop, its screen position and the area around it.

### Privacy

- Camera frames are processed on your Mac with MediaPipe. They are not stored or sent anywhere.
- Selections are saved in `~/.gazebox/selections` (the last 50) and copied to the clipboard.
- With `--snap`, the selected crop is sent to the Anthropic API.
- With the plugin or the MCP server, the selected crop goes to the AI that asks for it.
- gazebox sends nothing to Skydive. Skydive sees its own recording of your screen.

### How it works

```
webcam → MediaPipe face landmarks (478 points, irises included)
       → features: iris offset in each eye, face position, head yaw and pitch
       → ridge regression fitted during calibration, with the head terms damped
       → One Euro filter → box with a dead zone → median at release
       → screenshot → clipboard, MCP, marker on screen
```

### Known limitations

- Primary display only. A calibration is tied to the screen resolution.
- The overlay may not show over full-screen apps in their own Space.
- Esc also reaches the app you are using. gazebox does not intercept keys.
- The marker shows up in your own screenshots and screen recordings.
- Webcam accuracy depends heavily on lighting and glasses. It can point at a region, not at a pixel.

### Roadmap

- Exact element boxes from the macOS Accessibility tree.
- An editor plugin that turns the box into a file and line.
- Two-step zoom: look, the region enlarges, look again. For dense interfaces.
- More than one display.
- Passing the selection to Skydive directly, once it supports plugins.

### Development

```bash
pip install -e ".[dev]"
pytest
```

The tests need no camera or screen. They use synthetic gaze data, fake keys and a mocked Claude API.

---

## License

MIT. Built on [MediaPipe](https://ai.google.dev/edge/mediapipe) (Apache-2.0) and [PySide6](https://doc.qt.io/qtforpython-6/) (LGPL).
