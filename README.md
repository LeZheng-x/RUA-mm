# RUA

Robot-use Agent for Mobile Manipulation & Dexterous Manipulation

## 快速开始与任务切换

在仓库根目录的 [config.py](config.py) 中，通过 `TASK` 一键切换当前执行的任务（无需切换分支）：

```python
TASK = "mobile"          # "mobile" = 移动操作（Z1 Tracer 导航 + 抓取入篮）；"dexterous" = 灵巧手抓取（Marvin M6 双臂 + 双 Wuji Hand 2）
OBS_MODE = "camera"      # "camera" = 纯相机拼接图（推荐，去网页 UI 噪声）；"console" = 完整网页截图 1280×800
ACTIVE_PROFILE = "vllm"  # 可选 vllm、qwen4、kimi、minicpm、gpt、deepseek、deepseek_relay
MOBILE_SCENE_ID = 18     # 移动操作场景（1 至 20）
DEXTEROUS_SCENE_ID = 1   # 灵巧手抓取场景（1 至 6）
SHOW_BROWSER = False
```

统一启动命令（自动按 `config.TASK` 分发；也可用 `RUA_TASK` 环境变量或 `--task mobile|dexterous` 单次覆盖）：

```bash
# 启动网页控制台 + 第三视角 MuJoCo 窗口
rl/.venv/bin/python -m grasp

# 自动启动仿真、控制台和视觉智能体（后台录屏）
rl/.venv/bin/python -m grasp --agent_auto

# 单次覆盖任务（不改 config.py）
rl/.venv/bin/python -m grasp --task dexterous --agent_auto
rl/.venv/bin/python -m grasp --task mobile --agent_auto

# 原生 MuJoCo 键盘演示（同样读取 config.TASK，支持 --task 覆盖）
rl/.venv/bin/python simulate.py
```

- **移动操作（`TASK = "mobile"`）**：内置已训练好的 S0 视觉伺服抓取模型 [checkpoints/s0/servo.pt](checkpoints/s0/servo.pt)（验证集 30/30 成功），`AGENT_GRASP_MODE = "s0"` 开箱即用，无需重新训练。
- **灵巧手抓取（`TASK = "dexterous"`）**：Marvin M6 7-DoF 双臂 + 官方双 Wuji Hand 2 五指灵巧手（含五指 + 手掌触觉传感、头部全景与双掌侧腕部相机、6 个桌面抓取入篮场景），由视觉大模型以纯原子动作闭环操控。也可直接运行 `rl/.venv/bin/python -m dexterous [--agent_auto]`。

## 灵巧手桌面抓取（Marvin M6 + 双 Wuji Hand 2）

将 [config.py](config.py) 的 `TASK` 设为 `"dexterous"`，或运行时传 `--task dexterous`：

```bash
rl/.venv/bin/python -m grasp --task dexterous --scene 1 --agent_auto
# 原生 MuJoCo 窗口键盘演示
rl/.venv/bin/python simulate.py --task dexterous --scene 1
```

内置 6 个桌面小方块抓取入篮场景（`DEXTEROUS_SCENE_ID = 1..6`）：
`1` 单物入篮·橙色方块、`2` 单物入篮·蓝色方块、`3` 左手入篮·绿色方块、`4` 多物分拣入篮·红色方块、`5` 多物分拣入篮·蓝色方块、`6` 远距入篮·橙色方块。

灵巧手控制台快捷键：`Tab` 切换左/右臂，`E/C/A/D/Q/Z` 末端三轴平移，`T/Y/U/I/O/P` 末端三轴旋转，`F/G` 灵巧手完全张开/合拢抓取，`空格` 急停保持，`Home` 重置场景。

## S0 端到端视觉伺服抓取

仓库已内置预训练权重 [checkpoints/s0/servo.pt](checkpoints/s0/servo.pt)（`config.py` 中 `S0_CHECKPOINT` 默认指向该文件，无需重新训练即可直接运行移动操作 S0 模式）。如需自行采集数据、训练或评测：

机器人从抓取桌前开始，底盘保持停靠。上层只传 `{"color":"blue","shape":"cylinder"}`。训练、验证和回放均使用本地 MuJoCo，无需网页、模型 API 或导航。新环境先在仓库根目录执行 `uv sync --project rl --locked`。

```bash
# 采集示范、训练和闭环验证
rl/.venv/bin/python train_grasp.py

# 用最新 servo.pt 分别抓取同一初始布局里的三个目标
rl/.venv/bin/python -m rl.grasp

# 只抓蓝色圆柱体
rl/.venv/bin/python -m rl.grasp --color blue --shape cylinder
```

回放默认种子为 43，桌上是绿色圆柱体、绿色长方体和蓝色圆柱体。用 `--seed` 换布局。视频保存在 `output/grasp/<时间戳>/grasp.mp4`，右侧同步显示策略本次决策使用的两张 RGB 图像和连续动作值。第三视角只用于回放。

### 输入与输出

[接口约定](rl/grasp/skill.py) 随权重保存，加载时检查词表顺序、图像格式、更新周期和动作定义。旧版 `policy.pt` 与新架构不兼容。

| 数据 | 格式 |
|---|---|
| 实时 RGB | 每 100 ms 同步采集底盘前视 `front_rgb`、腕部 `wrist_rgb` 两路画面，依次堆叠成 `uint8[2,96,128,3]` |
| 颜色 token | `orange=0`、`blue=1`、`green=2` |
| 形状 token | `cylinder=0`（圆柱体）、`box=1`（长方体） |
| 动作输出 | 连续浮点向量 `[vx, vy, vz, opening]`，前三维在 [-1, 1]，末维在 [0, 1] |

[策略网络](rl/grasp/policy.py) 用共享 CNN 编码底盘前视与腕部视角，两个独立的词嵌入调制视觉特征。GRU 记录本次抓取的视觉历史，每次开始新任务时清零。网络直接预测四维动作。输入中没有相机标定、目标坐标、关节状态、夹爪开度、接触信号或动作阶段。底层沿用项目的逆运动学，每条动作在 50 Hz 下执行 5 次。速度以底盘坐标系为准，各轴最大 0.12 m/s。开度从完全闭合到 110 mm 连续变化，受执行器速度限制。

```python
from rl.grasp.policy import GraspPolicy
from rl.grasp.skill import Target

policy = GraspPolicy.load(checkpoint)
goal = Target(color="blue", shape="cylinder")
act = policy.start(goal)       # 每次抓取创建一次
action = act(rgb_pair, goal)   # 每个控制周期传入最新两帧
```

### 训练与验证

[训练脚本](train_grasp.py) 默认从 192 个布局中采集成功轨迹，按整段轨迹进行 75 轮行为克隆。每个布局包含三个唯一目标，分别有同色不同形、同形不同色的干扰物。示范控制器使用仿真真值生成动作监督，部分轨迹在执行时加入横向扰动，让策略学会纠偏。缺失组合用初始画面配静止动作训练。可在训练命令末尾加 `--dataset runs/grasp/demos.npz` 缓存样本，复用时保持相同的种子、布局数量和接口约定。

训练结果保存到 `runs/grasp/<时间戳>/`，包含 `servo.pt`、`config.json`、`train.jsonl` 和 `eval.json`。两个入口都可用 `--checkpoint` 指定权重。训练脚本传入该参数后只验证，用 `--seed` 加一作为验证种子。S0 输入改为机器人底盘前视与腕部视角后，需要重新生成示范并训练。输入契约版本已更新，旧 checkpoint 会被拒绝加载。

```bash
checkpoint=$(ls -1t runs/grasp/*/servo.pt | head -n 1)
rl/.venv/bin/python train_grasp.py --checkpoint "$checkpoint" --seed 2038 --eval-scenes 40 --recovery
```

[验证](rl/grasp/evaluation.py) 对同一布局的每个目标分别重置环境和策略记忆。开启 `--recovery` 后还会从相同初始状态做两次扰动实验，均在第 0.5 至 0.8 秒覆盖横向速度。一次重放原始动作序列，另一次根据实时画面重新推理。真值用于布置环境、施加扰动、判定结果，不进入策略。

单次上限 8 秒。双指同时接触指定物体、抬高超过 5 厘米且物体平移速度低于 2.5 厘米/秒，持续 0.5 秒才算成功。夹住其他物体立即判错。若首个输出的各轴速度绝对值均小于 0.20 且开度大于 0.95，执行器判定保持原位并结束回合（`abstain`）。缺失目标的验证只统计这一初始判定，仍可能误启动。

当前只训练固定相机、固定桌高和有限摆放范围。物体直立，高 16 厘米、宽 6 厘米，同一布局内每种组合至多一个。在线抓取入篮可在逐步控制与 S2→S0 两种方式间切换，S0 控制器共享这里的 RGB 视觉伺服策略。

## 移动操作：抓取入篮

在仓库根目录的 [config.py](config.py) 将 `TASK` 设为 `"mobile"`，选择模型配置和启动场景：

```python
TASK = "mobile"
ACTIVE_PROFILE = "vllm"   # 可选 vllm、qwen4、kimi、minicpm、gpt、deepseek、deepseek_relay
AGENT_GRASP_MODE = "s0"   # 可选 direct、s0（默认使用内置 checkpoints/s0/servo.pt）
S0_TARGET = {"color": "orange", "shape": "cylinder"}
MOBILE_SCENE_ID = 18      # 1 至 20，编号和名称见 config.py
SHOW_BROWSER = False      # 改为 True 可在桌面显示智能体浏览器
```

修改后重新启动。网页、MuJoCo 第三视角和智能体从同一场景开始，`simulate.py --grasp` 也读取该编号。网页切换场景只影响当前运行。

在仓库根目录启动本地控制台。新环境先执行 `uv sync --project rl --locked`，已安装训练环境可直接启动。

```bash
rl/.venv/bin/python -m grasp
```

已配置好视觉模型时，直接用下面一条命令启动仿真、控制台和智能体。

```bash
rl/.venv/bin/python -m grasp --agent_auto
```

控制台就绪后，智能体自动连接同一端口，使用 A* 导航并在后台截图和录屏。默认不弹出浏览器窗口。可随时在浏览器中打开 [本机控制台](http://127.0.0.1:8765) 查看进度或按空格接管。需要启动时显示智能体浏览器，可在 `config.py` 中设置 `SHOW_BROWSER = True`。可追加 `--port 8766` 更换端口，或追加 `--no-viewer` 关闭独立的 MuJoCo 窗口。智能体结束后仿真继续运行，终端按 Ctrl+C 关闭。

在 Linux 桌面上启动时，会同时打开独立的 MuJoCo 第三视角窗口。窗口实时显示网页控制的同一场仿真。左键拖动旋转，右键拖动平移，滚轮缩放。默认跟随底盘平移，按 F8 可固定观察位置，再按 F8 回到底盘并恢复跟随。关闭窗口后网页仍可继续操作。

传入 `--no-viewer` 可只启动网页。没有图形桌面时默认只启动网页。需要显式打开第三视角时使用 `--viewer`。请勿同时运行 `simulate.py --grasp` 来观察网页操作，该命令启动的是另一场仿真。

浏览器打开 [http://127.0.0.1:8765](http://127.0.0.1:8765)。可传 `--port 8766` 或 `--checkpoint runs/navigation/field-20261216-112656/latest.pt`。默认按修改时间加载 `runs/navigation/*/latest.pt` 中最新的权重。没有权重时自动使用 A* 导航，双相机和手动控制照常使用。多个页面共用同一场仿真，终端按 Ctrl+C 退出。

顶部「场景」可选择 20 种固定布局，每个布局有七个障碍物。切换布局会停止导航、清空待执行动作并重置当前回合，所有已连接的页面和第三视角共用同一场景。右侧抓取桌高 50 厘米，物体高 16 厘米、宽 6 厘米、质量 75 克。逐步控制模式下桌上是橙色圆柱。S0 模式下根据 `S0_TARGET` 生成目标物体及两个颜色或形状相近的干扰物。地图左端的放置台高 34 厘米，上面固定着一个蓝色敞口篮，内尺寸为 44 × 40 厘米，深 18 厘米。机器人从左侧停靠点出发，面向右侧抓取桌。目标与篮心相距约 5.56 米，两个底盘停靠点相距 4.20 米。点击任一相机画面可放大，再次点击或按 Esc 还原。

右侧「动作控制」可按按钮切换「逐步控制」与「S0 闭环抓取」界面。切换只改变显示内容，不停止正在执行的动作。逐步控制页提供原有离散末端、夹爪和停止操作。S0 页显示当前颜色与形状目标、四个任务阶段和抓取按钮。S0 按钮只在底盘到达抓取停靠点、机械臂回到训练初姿且夹爪张开后启用。选择逐步控制模式时，S0 页会说明当前会话未加载 S0。

「当前状态」显示 Pick（抓取）、Place（搬运与放置）、Success（入篮成功）、Collision（碰撞停止）或 Failed（掉落、篮外放置或导航失败）。发生碰撞或失败后可手动调整并重试，成功状态保留到重置。

1. **到抓取桌**。点选导航提供「抓取停靠点」和「放置停靠点」两个按钮。选择抓取停靠点后点击「开始导航」。空载到达后机械臂会回到准备姿态并张开夹爪，夹爪在底盘前方约 45.8 厘米、离地约 73 厘米。
2. **夹起目标**。逐步模式下根据相机画面调整夹爪。S2→S0 模式下，大模型先导航到抓取停靠点。桌面放置三个物体（两个同色且分属两种形状，一个异色作为分拣目标，完全符合 S0 训练分布）。大模型根据底盘前视和腕部画面识别颜色唯一不同的物体，在 S0 词表（`orange`/`blue`/`green` × `cylinder`/`box`）中自行组合颜色与形状并调用 S0。进入「S0 闭环抓取」页后，S0 根据该语义目标和两路实时 RGB 闭环输出连续末端速度和夹爪开度。检测到双指夹持并稳定抬升后，底盘先直线稍微后退（约 25 cm）离开桌面物体并保持夹爪开度，再交还控制权。
3. **搬运到放置篮**。大模型随后导航至放置停靠点。放置导航开始后的前 2.4 秒，机械臂关节以平滑插值回到默认角度，夹爪持续保持。底盘从后退后的安全位置转向并规划返回路线，避免转向和收臂时与桌面干扰物碰撞。实际碰撞、物体掉落或 A* 超时会停止导航。也可以在地图选择空地，车头目标朝向所选工作台上的操作位置。
4. **放置入篮**。停靠后若物体投影完整落在篮口安全范围内，可直接张开夹爪。否则根据画面微调到篮口内再张开。物体须脱离机器人、完整位于篮内、接触篮底并稳定至少 0.5 秒才算成功。成功状态保持到重置。空格停止并清空待执行动作，Home 重置机器人、物体和任务进度。

### --agent_auto 抓取方式

`config.py` 的 `AGENT_GRASP_MODE` 选择智能体的抓取工作流。当前默认设为 `"s0"`，直接控制方式仍可切回 `"direct"`。

| 配置 | 大模型负责 | S0 负责 |
| --- | --- | --- |
| `"direct"` | 导航、对准、夹爪、搬运和放置等逐步离散动作 | 不启用 |
| `"s0"` | 导航到抓取桌、指定配置的颜色形状目标、搬运和放置 | 桌前实时视觉伺服、夹紧和稳定抬起 |

S0 使用独立 checkpoint。`S0_CHECKPOINT` 必须指向权重文件，留为 `None` 会在启动时直接报错。相对路径按仓库根目录解析，绝对路径也可使用。`S0_TARGET` 限定为颜色 `orange`、`blue` 或 `green`，形状 `cylinder` 或 `box`，用于配置场景中颜色唯一的分拣目标；桌面另有两个同色干扰物（分别与目标同形和异形，与 S0 训练分布一致），位置随目标语义和场景编号变化，不提前泄露给大模型，由大模型到达桌前后看图组合目标描述。`S0_TIMEOUT` 设置一次闭环抓取的仿真时限。配置后运行同一条命令，`rl/.venv/bin/python -m grasp --agent_auto`，自动模式会使用对应的工作流。`--grasp-mode direct|s0` 可单次覆盖配置。

启动 S0 模式后，浏览器右侧两个按钮可切换逐步控制界面和 S0 界面。切换不会重启智能体、改变策略或中断动作。模型生成 S0 抓取时录屏页会切换到 S0 界面并播放对应按钮动画。仿真只在点击回放完成后接受抓取命令。抓取完成后，模型重新获得控制权，后续导航和入篮步骤仍按离散动作执行。

### 导航与 A* 兜底

默认选择「A*」，直接使用栅格规划。手动选择「自动」后，系统优先使用 Nav。若目标误差连续 3 秒未改善至少 0.025（位置距离加 0.2 倍航向误差），或 Nav 达到 20 秒时限、搬运前转向超时、预判底盘将靠障碍过近，系统会从当前位置切换到 A*。选择「Nav」仅运行模型，模型超时会报 Failed。未加载权重时无法选择 Nav。界面会显示接管原因，地图用虚线标出剩余路线。按空格或点击手动动作可中止两种导航。

[A*](grasp/astar.py) 使用仿真静态地图，在 5 厘米栅格上按八个方向搜索，沿无障碍直线合并路段。底盘中心与桌子和障碍物的规划间距为 45 厘米。夹取后若底盘已靠近桌沿，允许短距离退出。规划优先按末端伸出距离增加障碍物间距，无路时按底盘间距重试。伸出的机械臂与圆柱仍可能碰撞。无可用路径时会停止并提示重新选点。

[轨迹优化](grasp/trajectory.py) 默认对 A* 路线生效，包括自动模式下由 A* 接管的路段。底盘平缓起步，入弯前减速，沿曲线连续转向，出弯后加速，停靠时对准所选工作台。控制频率为 50 Hz，目标巡航速度为 0.45 米/秒。平滑后的轨迹会重新检查障碍物间距和地图边界，无法安全过弯时沿原折线逐段停车转向。单次 A* 最长执行 45 秒。

### GPT 视觉控制

[grasp_agent](grasp_agent/__main__.py) 用 Playwright 打开本机控制台，每次只截取 1280 × 800 的网页。模型收到 PNG、当前任务状态、夹持情况、末端高度、夹爪开口、网页提示、最近五条已完成动作及其结果，以及当前可用动作。历史从旧到新排列，启动时为空。模型返回一个离散动作，例如 `{"action":"lower","fine":true}` 表示降低 5 mm。[动作表和提示词](grasp_agent/relay.py) 可以独立调整。

日常使用 `rl/.venv/bin/python -m grasp --agent_auto` 即可。若需先检查截图和请求内容，可用 `rl/.venv/bin/python -m grasp` 仅启动控制台，再在另一个终端运行下面的命令。此步骤不调用模型，也不操作机器人。

```bash
uv run --no-project --with playwright python -m grasp_agent --snapshot
```

程序优先使用本机 Google Chrome 或 Chromium。首次录屏前运行 `uv run --no-project --with playwright playwright install ffmpeg`。机器上没有浏览器时可改用 `uv run --no-project --with playwright playwright install chromium ffmpeg`。每次运行的文件保存在 `output/grasp_agent/<模型名>/<时间戳>/`，例如 `output/grasp_agent/MiniCPM-V-4.7-1B/20261218-160548-714653/`。模型名里的斜杠等特殊字符会替换成下划线。独立中转未返回模型名时使用 `unknown`。预览模式只生成 `preview.png` 和 `request.json`。

智能体和独立中转按根目录 `config.py` 的 `ACTIVE_PROFILE` 选择服务，从本机的 `grasp_agent/local_config.py` 读取地址、模型名和密钥。该本地文件由 Git 忽略。修改后重启智能体，使用独立中转时重启中转进程。终端会显示实际请求的模型名。

| ACTIVE_PROFILE | 调用方式 | 配置项 |
| --- | --- | --- |
| `"vllm"` | 本地 vLLM 服务 | `VLLM_BASE_URL`、`VLLM_MODEL`（`VLLM_API_KEY` 可留空，`VLLM_ENABLE_THINKING` 默认 `"auto"`：移动操作仅在 `grasp_ready` 异色识别步自动开启思考，其余步及灵巧手关闭） |
| `"qwen4"` | QwenCloud 国际站（ap-southeast-1） | 填写 `DASHSCOPE_API_KEY`，默认 `DASHSCOPE_BASE_URL = "https://ap-southeast-1.maas.qwencloudapi.com/compatible-mode/v1"`、`DASHSCOPE_MODEL = "qwen4-max"`（`DASHSCOPE_ENABLE_THINKING` 默认 `False`） |
| `"kimi"` | [Kimi 官方直连](https://platform.kimi.com/docs/api/overview) | 填写 `MOONSHOT_API_KEY`，默认 `MOONSHOT_BASE_URL = "https://api.moonshot.cn/v1"`、`MOONSHOT_MODEL = "kimi-k3.1-pro"` |
| `"minicpm"` | ModelBest 直连 | 填写 `MODELBEST_API_KEY`，默认 `MODELBEST_BASE_URL = "https://api.modelbest.cn/v1"`、`MODELBEST_MODEL = "MiniCPM-V-4.7-1B"` |
| `"gpt"` | 当前 OpenAI 兼容服务 | `OPENAI_BASE_URL`、`OPENAI_MODEL`、`OPENAI_API_KEY` |
| `"deepseek"` | DeepSeek 官方直连 | 填写 `DEEPSEEK_API_KEY`，默认地址为 `https://api.deepseek.com`，默认 `DEEPSEEK_MODEL = "deepseek-flash"` |
| `"deepseek_relay"` | 通过当前中转站调用 Flash | 沿用 `OPENAI_BASE_URL` 和 `OPENAI_API_KEY`，将 `DEEPSEEK_RELAY_MODEL` 设为中转站提供的视觉模型 ID |

临时切换可运行 `RUA_PROFILE=deepseek rl/.venv/bin/python -m grasp --agent_auto`。同名环境变量优先，切换到其他地址时需提供对应密钥。[DeepSeek Flash 支持 PNG 截图](https://api-docs.deepseek.com/zh-cn/guides/vision/)，经第三方调用时还需确认中转站开放了该模型和图片输入。

使用 Kimi 时，将 [Kimi 开放平台密钥](https://platform.kimi.com/console/api-keys) 填到 `grasp_agent/local_config.py` 的 `MOONSHOT_API_KEY`，或设置同名环境变量。将 `config.py` 中的 `ACTIVE_PROFILE` 设为 `"kimi"`，或只在本次运行时切换模型。

```bash
RUA_PROFILE=kimi rl/.venv/bin/python -m grasp --agent_auto
```

RUA 为 `kimi-k3.1-pro` 默认设置 `MOONSHOT_REASONING_EFFORT = "low"`，优先缩短单步决策时间。可在本地配置或环境变量中改用 `high` 或 `max`。参见 [Kimi 推理强度说明](https://platform.kimi.com/docs/guide/use-reasoning-effort)。

也可以按下方示例设置支持图片输入的 OpenAI 兼容中转地址和模型名。程序会在地址后追加 `/chat/completions`。如需认证，在终端设置 `OPENAI_API_KEY`。中转服务不支持 `response_format` 时可设置 `RUA_JSON_MODE=0`，本地仍严格校验返回值。

```bash
export OPENAI_BASE_URL='http://127.0.0.1:8000/v1'
export OPENAI_MODEL='替换为你的视觉模型名'
RUA_PROFILE=gpt uv run --no-project --with playwright python -m grasp_agent --show --ask-key
```

启动后在本机终端粘贴中转站签发的 API Key 并回车，输入时不回显。已在同一终端导出 `OPENAI_API_KEY` 或服务允许匿名访问时可去掉 `--ask-key`。HTTP 401 提示“没有携带密钥”时请检查启动模型请求的终端。若提示“已带 Bearer 密钥”，请确认密钥与 `OPENAI_BASE_URL` 属于同一家中转站。

默认使用 `--planner astar`。`auto` 优先使用 Nav 并允许 A* 接管，`nav` 要求有模型权重。无桌面时去掉 `--show`。单步等待仿真完成上限为 150 秒，可用 `--timeout` 调整。

每个任务默认最多执行 50 步。自动启动和独立智能体都读取根目录 `config.py` 的 `AGENT_MAX_STEPS`，单独运行 `grasp_agent` 时可用 `--max-steps` 临时覆盖。一次导航计一步，模型重试不计步。最后一步完成后若仍未成功、失败或碰撞，智能体停止决策，并在 `summary.json` 中记录 `StepLimit`。

也可在配置好地址和模型的终端执行 `python3 -m grasp_agent.relay --ask-key`，单独启动本地中转接口。密钥由这个进程读取，更新后需重启该进程。另一个终端运行以下命令即可通过 HTTP 使用相同的决策逻辑。

```bash
uv run --no-project --with playwright python -m grasp_agent --relay http://127.0.0.1:8766/decide
```

`POST /decide` 接受 JSON，`image` 为 PNG 的纯 Base64 字符串，`state` 为当前状态对象，`history` 为历史动作数组。可直接使用预览生成的 `request.json` 调试。接口返回 `action` 和布尔值 `fine`。导航用 `nav_pick` 或 `nav_place`，选点与出发合为一次动作。无效回复仅重试一次。模型无法发起检查、等待、重置或多步指令。

执行器通过现有 `POST /command` 提交动作，携带截图对应的 `expected_id`。仿真线程核对编号后返回新的 `command_id`。仅在 `/frame` 的编号匹配且 `ready=true` 时开始下一轮。导航、转向、切换规划器和调整初姿共享一次回执。手动动作要等队列清空、底盘和关节连续 5 个控制周期低速后才算完成。抬起后松爪会额外等待落点判定，最长 2 秒。成功、碰撞或失败时结束循环。

按网页空格可停止并保持。手动操作、停止、重置或换场景会使旧决策失效，已发出的模型请求即使随后返回也无法接管。终端 Ctrl+C 仅退出智能体，已提交的动作仍由仿真执行。成功时另存 `success.png`。

### 录屏与用量统计

每步从点击预览开始录制。控制台先按顺序显示鼠标点击，例如先选停靠点，再点「开始导航」。录屏页播完最后一次点击后，智能体才提交动作。点击期间手动接管、重置或切换场景会使原决策失效。两路回放都保留点击时段，MuJoCo 视角在此期间显示动作前的姿态。等待模型回复和重试的时间仍从两路视频中去除。

- `console.mp4` 以 1280 × 800 保存控制台回放，包含模型名称和点击动画。转码成功后自动清理临时片段，失败时终端会显示片段所在的临时目录。
- `observations/0001.png` 等文件保存每次决策前的原始模型输入图。
- `prompts.jsonl` 每次模型请求一行。按 `step` 对照动作和截图，按 `attempt` 区分首次请求和重试。`messages` 按发送顺序保存系统提示词、当前状态、最近五个动作、可选动作和附加提示。图片位置用 `{"type":"image"}` 标记，`image` 指向本次运行目录下的原图。使用 `--relay` 时需重启已更新的中转进程以回传提示词。
- `mujoco.mp4` 以 1280 × 720、25 帧/秒录制同一场仿真的第三视角。镜头随底盘平移，使用和 MuJoCo 窗口启动时相同的斜俯视角。手动调整或关闭窗口不影响录屏，使用 `--no-viewer` 也会生成视频。
- `actions.jsonl` 每步一行，记录步号、动作、微调档、任务状态、阶段、夹持情况和推理耗时。该步所有请求都返回用量时记录 `total_tokens`，含重试。失败或碰撞时附上原因。
- `summary.json` 汇总模型、场景、结果、步数、请求数、总耗时、推理耗时、Token 和费用。总耗时包含模型等待与重试。缺失的用量和费用字段会省略，只有部分请求提供数据时才标注覆盖次数。
- 程序读取模型返回的 `usage`，优先采用 `usage.cost` 或顶层 `cost`。独立中转通过 `X-RUA-Usage` 响应头转交各次请求的统计，更新代码后请重启中转进程。币种不同的费用不合计。

若服务仅返回 token 数，可在启动智能体的终端设置 `RUA_INPUT_PER_MILLION` 和 `RUA_OUTPUT_PER_MILLION`，分别填写每百万输入和输出 token 的价格。`RUA_CURRENCY` 为估算币种，默认 USD。估算按输入和输出总量计价，不区分缓存折扣、分层定价或额外收费，结果会标注为估算。

### 本机控制接口

- `POST /preview` 用于展示智能体准备点击的按钮，带上动作参数和 `expected_id`，返回 `preview_id`。预览不会移动机器人或增加步数。录屏页完成点击后，智能体向 `/command` 提交相同的动作和这两个编号。预览在接管、重置、被新预览替换或等待超过 10 秒后失效。
- `GET /scene` 返回可选布局列表 `scenes`、当前编号 `scene_id`、障碍物、地图边界、抓取桌 `table`、放置台 `place_table`、高度 `table_height` 和 `place_height`、两处停靠点 `docks.pick` 与 `docks.place`、篮子 `basket`。其中 `floor` 是篮底内表面中心，`inner` 是内长宽，`depth` 是内深，长度均以米计。原字段 `dock` 仍指抓取桌停靠点。
- `POST /command` 使用 JSON。`{"action":"scene","scene_id":13}` 切换到第 13 个场景并重置回合，编号从 1 到 20。发送 `{"action":"nav","station":"pick"}` 或 `{"action":"nav","station":"place"}` 可前往对应停靠点。可选的 `planner` 默认为 `astar`，传 `nav` 仅运行模型，传 `auto` 使用 Nav 并允许 A* 接管。可选的 `point` 为底盘目标平面坐标，覆盖默认停靠点。手动指令可以接管导航，`{"action":"reset"}` 重置场景。
- `GET /frame` 返回双相机画面、场景编号 `scene_id`、任务状态 `task_status` 与仿真状态。`planner` 为最近使用的导航器（`nav` 或 `astar`），`fallback_reason` 记录最近一次导航的接管原因，`path` 返回 A* 剩余轨迹的平面采样点，退回原折线时返回剩余路点。`station` 为最近一次导航指定的工作台，`phase` 为 `pick`、`lift`、`carry`、`settling` 或 `success`。`held` 表示双指正在接触圆柱，`lifted` 表示本回合已夹起过，`in_basket` 表示当前圆柱完整位于篮内，`success` 表示本回合已成功。

| 每次点击的目标增量 | 标准 | 微调 |
| --- | --- | --- |
| 底盘前后 / 转向 | 10 cm / 10° | 2 cm / 2° |
| 末端平移 / 转腕 | 2 cm / 5° | 5 mm / 1° |
| 夹爪开口变化 | 1 cm | 2 mm |

按键与下方原生窗口对应，网页每次按键只走一步，F、G 分别完全张开和合拢。末端运动以底盘为参考，接近关节限位时实际增量会变小。网页的 Nav 使用 CPU 加载策略，按权重配置处理雷达、生成动作和执行差速 PID。为便于抓取，交互停车容差设为 4.5 cm，训练配置仍为 12 cm。策略执行限时 20 秒，搬运前的原地转向另计，限时 5 秒。

- [模型加载](model.py) 将[平行夹爪 URDF](robot/z1_tracer/urdf/parallel_gripper.urdf) 安装到 `link06`，替换原固定工具。两指各有 55 mm 行程，`gripper` 坐标系与原模型重合。Nav 训练仍使用原有九关节模型，推理仅使用这九个关节的状态和控制量。
- 两个 MuJoCo RGB 相机分别为 `front_rgb`（`cube_link` 前侧偏右，避开雷达）与 `wrist_rgb`（`link06` 上方俯视夹爪）。网页从同一仿真时刻渲染两张 640×480 图，最高 12.5 Hz。近桌时底盘视线受桌沿遮挡，可从腕部观察抓取。相机外参可从 `data.cam(name).xpos` 和 `xmat` 读取。
- [场景尺寸](grasp/scene.py)、[点选导航](grasp/nav.py)、[离散控制](grasp/control.py) 和[网页](grasp/web/index.html) 分开维护。只用原生窗口和连续键盘控制时，运行 `.venv/bin/python simulate.py --grasp`。

## 终点导航训练

[导航 PPO 说明](rl/README.md) 包含 mjlab 独立环境、差速 PID、碰撞体、外部目标格式和 GPU 验证命令。运行 `./train.py -- configs/navigation.yaml` 开始正式训练，或用 `./train.py --smoke configs/navigation.yaml` 快速检查。

## 雷达演示

用 [MuJoCo-LiDAR](https://github.com/discoverse-dev/MuJoCo-LiDAR) 的 CPU 后端在 Z1 Tracer 上仿真 Livox MID-360。默认场景包含地面和三个不同方位的长方体，便于核对点云坐标。

## 启动仿真

本机已安装好项目环境。直接运行以下命令打开 MuJoCo 窗口。原来的 `--viewer` 参数也可继续使用。

```bash
cd /home/moqi/mycodes/RUA
.venv/bin/python simulate.py
```

在新环境下，先运行 `uv sync --locked` 安装 Python 3.12 和锁定版本的依赖。第一次加载会将 DAE 网格转成 OBJ，缓存在 `build/`。删除缓存后，下次运行会重新生成。

## 键盘控制

每次启动时终端会打印中文教程，窗口左上角也有按键提示。点击仿真画面后，短按微调，长按连续移动，松开保持最后的目标。试试按住 ↑ 再按 ←，让底盘向左转弯。松开后按 Q 抬高机械臂末端。

| 按键 | 操作 |
| --- | --- |
| ↑ / ↓ | 沿车头方向前进 / 后退 |
| ← / → | 底盘左转 / 右转 |
| E / C | 末端向前 / 向后 |
| A / D | 末端向左 / 向右 |
| Q / Z | 末端向上 / 向下 |
| T / Y | 末端绕 X 轴正转 / 反转（滚转） |
| U / I | 末端绕 Y 轴正转 / 反转（俯仰） |
| O / P | 末端绕 Z 轴正转 / 反转（偏航） |
| F / G | 张开 / 合拢夹爪 |
| 空格 | 用当前关节位置作为保持目标。松开运动键再按可重新移动 |
| Home | 底盘和机械臂回到初始姿态，仿真时间继续累计 |
| F8 | 隐藏或显示窗口里的按键提示 |

[键盘控制](controls.py) 以底盘为参考，X 向前、Y 向左、Z 向上。控制频率为 50 Hz，底盘目标速度为 0.45 米/秒，转速为 1 弧度/秒。视角随底盘平移，可以用鼠标调整。右侧 **Control** 面板仍可手动设置关节目标。青绿色点表示当前帧雷达回波，关闭窗口退出。

机械臂通过阻尼最小二乘逆运动学控制 `gripper` 坐标系，平移和旋转目标速度分别为 0.12 米/秒和 0.6 弧度/秒。接近奇异位形时实际运动可能变慢，达到关节限位时可反向调整或按 Home 复位。夹爪由两个方向相反的移动关节控制。

## 导出点云

使用 `--headless` 关闭窗口和键盘控制，默认采集一帧。可用 `--frames 10` 连续采集十帧，`--output` 只保存最后一帧，也可配合 `--viewer` 使用。

```bash
.venv/bin/python simulate.py --headless --output output/mid360.npz
rl/.venv/bin/python -m unittest discover -s tests -v
```

每帧按上游 `LivoxGenerator("mid360")` 的扫描顺序发射 24,000 条射线，连续帧依次取样。演示设为仿真时间 10 Hz，每帧采用一个雷达位姿。窗口最多显示 1,600 个采样点，导出时保留全部有效点。

| NPZ 字段 | 含义 |
| --- | --- |
| `time_s` | 仿真时间，单位为秒 |
| `ranges`、`valid` | 原始射线顺序的距离和有效掩码，各长 24,000。未命中或超出上游 0.1–200 米范围时，距离为 NaN |
| `xyz_lidar`、`xyz_world` | 按 `valid` 筛选的 N×3 点坐标，单位为米，分别在雷达系和世界系中表示 |
| `world_from_lidar` | 4×4 齐次变换，满足 `xyz_world = xyz_lidar @ T[:3, :3].T + T[:3, 3]`，其中 T 为此矩阵 |

## 模型与范围

- 原始模型来自 `/home/moqi/mycodes/PIDD-main/sim/robot`，原项目许可见 [LICENSE-PIDD](LICENSE-PIDD)。[model.py](model.py) 在内存中解析 [组合 URDF](robot/z1_tracer/urdf/z1_tracer.urdf)，从 [z1_tracer.yml](robot/z1_tracer/z1_tracer.yml) 读取初始姿态。运行时无需访问原目录或启动 ROS。
- 雷达站点 `mid360` 与 `mid360_link` 重合。相对 `base_link_z` 的平移为 (0.21, 0, 0.03) 米，RPY 为 (0, 3.14, 0) 弧度。初始世界位置为 (0.21, 0, 0.17) 米。按此倒装方向，地面回波较多。
- [simulate.py](simulate.py) 只扫描第 0 组环境几何体，忽略机器人本体及其遮挡。新增环境物体请沿用 `ENV_GROUP`。仿真使用理想测距，未模拟反射强度、测距噪声或帧内运动畸变。
- 原 URDF 的底盘缺少惯性和碰撞参数。为支持位置控制演示，导入时设置质量和惯量下限并启用重力补偿。适合验证扫描和坐标变换，底盘碰撞与动力学尚未标定。
- 依赖锁定为 `mujoco-lidar==0.3.5`，已核对其源码和扫描文件与 [上游提交 e6b879d](https://github.com/discoverse-dev/MuJoCo-LiDAR/tree/e6b879df4b96daaed30ef10fe02650d29048fa9b/src/mujoco_lidar) 一致。
