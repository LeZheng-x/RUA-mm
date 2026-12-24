# RUA 开发者与 AI 交接指南（DEV_GUIDE）

本文档面向二次开发者与 AI 代码代理，完整说明 RUA 仓库的目录结构、配置体系、模型密钥配置（`grasp_agent/local_config.py`）、两套 S2→S0 视觉伺服架构（移动操作 & 双臂灵巧手）、训练评测流程以及本地控制台 HTTP/Playwright 协议。

---

## 1. 仓库结构与模块路由

```text
.
├── config.py                    # 全局启动配置：TASK / OBS_MODE / ACTIVE_PROFILE / S0 开关与默认场景
├── model.py / controls.py       # 移动操作：Z1 Tracer + 平行夹爪 MuJoCo 模型与逆运动学
├── viewer.py                    # 共用 MuJoCo 第三视角窗口（default_camera / dexterous_camera）
├── simulate.py                  # 原生 MuJoCo 键盘演示入口（按 config.TASK 或 --task 分发）
├── grasp/                       # 移动操作控制台与仿真（A*/Nav 导航、S0 接入、Web UI）
├── grasp_agent/                 # 视觉智能体入口、移动操作 Relay、纯相机拼接 camera_obs.py、统计/录屏
│   └── local_config.py          # [Git 忽略] 各 VLM 服务地址、模型名与 API Key（见第 3 节）
├── dexterous/                   # 灵巧手抓取包：Marvin M6 双臂 + 双 Wuji Hand 2、S0 接入、Web UI、Agent/Relay
├── rl/
│   ├── grasp/                   # 移动操作 S0（GraspPolicy + 示范采集 + 评测）
│   ├── dexterous/               # 灵巧手 S0（DexterousGraspPolicy + 多进程示范采集 + 评测）
│   └── ...                      # mjlab PPO 导航训练（configs/navigation.yaml）
├── train_grasp.py               # 移动操作 S0 训练/评测脚本
├── train_dexterous.py           # 灵巧手 S0 训练/评测脚本
├── train.py                     # 移动底盘 PPO 导航训练脚本
├── checkpoints/
│   ├── s0/servo.pt              # 内置预训练移动操作 S0 权重（1.5 MB，验证 30/30）
│   └── dexterous_s0/servo.pt    # 内置预训练灵巧手 S0 权重（2.2 MB，6/6 官方场景 + 22/24 随机）
├── scripts/
│   └── eval_camera_thinking.py  # 纯相机拼接与 thinking 开关无头 A/B 评测脚本
└── tests/                       # 全量 unittest 套件
```

统一入口会自动读取 `config.py` 中的 `TASK`（也可由环境变量 `RUA_TASK` 或命令行 `--task mobile|dexterous` 覆盖）：

- 网页控制台 + 仿真：`rl/.venv/bin/python -m grasp [--task mobile|dexterous] [--agent_auto] [--grasp-mode s0|direct]`
- 独立视觉智能体：`uv run --no-project --with playwright python -m grasp_agent [--task mobile|dexterous]`
- 独立本地决策中转：`python3 -m grasp_agent.relay [--task mobile|dexterous]`
- 原生 MuJoCo 键盘演示：`rl/.venv/bin/python simulate.py [--task mobile|dexterous]`

---

## 2. `config.py` 核心配置项

| 配置项 | 默认值 | 说明 |
| --- | --- | --- |
| `TASK` | `"dexterous"` / `"mobile"` | 切换当前任务：`mobile`（Z1 Tracer 移动操作）或 `dexterous`（Marvin M6 + 双 Wuji Hand 2 灵巧手）。环境变量 `RUA_TASK` 优先。 |
| `OBS_MODE` | `"camera"` | VLM 视觉输入模式：`"camera"` 为纯多路相机水平拼接图（移动 `1280×480`，灵巧手 `1440×360`，无网页 UI 噪声）；`"console"` 为 `1280×800` 完整网页截图。环境变量 `RUA_OBS_MODE` 优先。 |
| `ACTIVE_PROFILE` | `"deepseek"` / `"vllm"` | 选择 VLM 服务商，对应 `grasp_agent/local_config.py` 中的配置组。环境变量 `RUA_PROFILE` 优先。 |
| `AGENT_MAX_STEPS` | `50` | 智能体单回合步数上限（模型重试不计步）。 |
| `SHOW_BROWSER` | `False` | `True` 时在前台弹出 Playwright 浏览器窗口。 |
| `AGENT_GRASP_MODE` | `"s0"` | 移动操作抓取模式：`"s0"`（S2 识别异色目标 + S0 视觉伺服）或 `"direct"`（原子动作逐步控制）。 |
| `S0_CHECKPOINT` | `"checkpoints/s0/servo.pt"` | 移动操作 S0 权重路径（相对仓库根目录解析）。 |
| `S0_TARGET` | `{"color": "orange", "shape": "cylinder"}` | 移动操作 S0 场景中唯一异色目标（`orange/blue/green` × `cylinder/box`）。 |
| `S0_TIMEOUT` | `8.0` | 移动操作 S0 单次抓取超时（仿真秒）。 |
| `MOBILE_SCENE_ID` | `18` | 移动操作默认场景编号（1–20）。 |
| `DEXTEROUS_GRASP_MODE` | `"s0"` | 灵巧手抓取模式：`"s0"`（S2 识别左右手与目标方块描述 + S0 50 Hz 高频抓放入篮）或 `"direct"`（原子动作）。 |
| `DEXTEROUS_S0_CHECKPOINT` | `"checkpoints/dexterous_s0/servo.pt"` | 灵巧手 S0 权重路径（相对仓库根目录解析）。 |
| `DEXTEROUS_S0_TIMEOUT` | `14.0` | 灵巧手 S0 单次抓取入篮超时（仿真秒）。 |
| `DEXTEROUS_SCENE_ID` | `1` | 灵巧手默认场景编号（1–6）。 |

---

## 3. `grasp_agent/local_config.py` 配置指南

> **重要**：`/grasp_agent/local_config.py` 已被 `.gitignore` 忽略，**不会随 Git 提交或克隆**。新环境克隆仓库后，请手动创建该文件，或在终端导出同名环境变量。

### 3.1 读取优先级与隔离规则

`grasp_agent/relay.py` 与 `dexterous/relay.py` 共用同一份 `grasp_agent/local_config.py`：
1. 若 `grasp_agent/local_config.py` 不存在，程序会自动回退到空命名空间并读取环境变量与内置默认值；
2. 优先级：`--ask-key` 终端输入 > 同名环境变量 > `grasp_agent/local_config.py` > 代码内置默认地址/模型；
3. 若通过环境变量覆盖了 `*_BASE_URL` 指向其他地址，程序**不会**沿用 `local_config.py` 里旧地址的 `*_API_KEY`（防止密钥误发）；
4. `OPENAI` 与 `VLLM` 允许 `*_API_KEY` 为空（适用于本地无鉴权服务）；其余官方直连服务必须填写对应密钥。

### 3.2 支持的 Profile 对照表

| `ACTIVE_PROFILE` | Provider 前缀 | 默认 Base URL | 默认模型 | 思考/推理控制项 |
| --- | --- | --- | --- | --- |
| `"vllm"` | `VLLM` | 需在 `local_config.py` 或环境变量填写 | 需填写（如 `Qwen/Qwen4-35B-A3B-FP8`） | `VLLM_ENABLE_THINKING`：默认 `"auto"`（仅在 `grasp` 目标识别步自动开启思考，其余原子步关闭）；可设为 `True` / `False` |
| `"qwen4"` | `DASHSCOPE` | `https://ap-southeast-1.maas.qwencloudapi.com/compatible-mode/v1` | `qwen4-max` | `DASHSCOPE_ENABLE_THINKING`（默认 `False`，`True` 时自动走 SSE 流式聚合） |
| `"kimi"` | `MOONSHOT` | `https://api.moonshot.cn/v1` | `kimi-k3.1-pro` | `MOONSHOT_REASONING_EFFORT`（`none` / `low` / `high` / `max`） |
| `"minicpm"` | `MODELBEST` | `https://api.modelbest.cn/v1` | `MiniCPM-V-4.7-1B` | `temperature=0` |
| `"deepseek"` | `DEEPSEEK` | `https://api.deepseek.com` | `deepseek-flash` | `DEEPSEEK_THINKING`（`disabled` / `enabled`） |
| `"deepseek_relay"` | `OPENAI` | 复用 `OPENAI_BASE_URL` | `DEEPSEEK_RELAY_MODEL`（默认 `deepseek-flash`） | `DEEPSEEK_THINKING`（`disabled` / `enabled`） |
| `"gpt"` | `OPENAI` | 需填写 `OPENAI_BASE_URL` | 需填写 `OPENAI_MODEL` | 支持 `RUA_JSON_MODE=0` 关闭 `response_format` |

### 3.3 `grasp_agent/local_config.py` 完整模板

在新机器上直接新建 `grasp_agent/local_config.py`，按需填写要使用的服务即可：

```python
# 模型选择（ACTIVE_PROFILE）与任务选择（TASK）位于仓库根目录 config.py。

# 1. 本地 vLLM 服务（ACTIVE_PROFILE = "vllm"）
VLLM_BASE_URL = "http://127.0.0.1:8000/v1"
VLLM_MODEL = "Qwen/Qwen4-35B-A3B-FP8"
VLLM_API_KEY = ""  # 本地无鉴权留空即可
VLLM_ENABLE_THINKING = "auto"  # "auto"（仅在 S0 目标识别步开启思考）| True | False

# 2. Qwen4-Max 国际站直连（ACTIVE_PROFILE = "qwen4"）
DASHSCOPE_BASE_URL = "https://ap-southeast-1.maas.qwencloudapi.com/compatible-mode/v1"
DASHSCOPE_MODEL = "qwen4-max"
DASHSCOPE_API_KEY = ""
DASHSCOPE_ENABLE_THINKING = False

# 3. Kimi 官方直连（ACTIVE_PROFILE = "kimi"）
MOONSHOT_BASE_URL = "https://api.moonshot.cn/v1"
MOONSHOT_MODEL = "kimi-k3.1-pro"
MOONSHOT_API_KEY = ""
MOONSHOT_REASONING_EFFORT = "none"  # 可选 none / low / high / max

# 4. ModelBest 直连（ACTIVE_PROFILE = "minicpm"）
MODELBEST_BASE_URL = "https://api.modelbest.cn/v1"
MODELBEST_MODEL = "MiniCPM-V-4.7-35B-A3B"
MODELBEST_API_KEY = ""

# 5. DeepSeek 官方直连（ACTIVE_PROFILE = "deepseek"）
DEEPSEEK_BASE_URL = "https://api.deepseek.com"
DEEPSEEK_MODEL = "deepseek-flash"
DEEPSEEK_API_KEY = ""
DEEPSEEK_THINKING = "disabled"  # disabled | enabled

# 6. OpenAI 兼容中转站（ACTIVE_PROFILE = "gpt" 或 "deepseek_relay"）
OPENAI_BASE_URL = "https://your-relay.example/v1"
OPENAI_MODEL = "gpt-6.3-astra"
OPENAI_API_KEY = ""
DEEPSEEK_RELAY_MODEL = "deepseek-flash"
```

---

## 4. 灵巧手 S2→S0 架构（Marvin M6 + 双 Wuji Hand 2）

### 4.1 角色分工
- **S2（VLM）**：读取 `OBS_MODE="camera"` 拼接的三路相机图（`head_rgb` + `left_wrist_rgb` + `right_wrist_rgb`，`1440×360`）与任务指令 `instruction`，仅输出高层目标描述 JSON：
  ```json
  {"action": "grasp", "arm": "right", "target": {"color": "red", "shape": "cube"}}
  ```
- **S0（`DexterousGraspPolicy`，[rl/dexterous/policy.py](rl/dexterous/policy.py)）**：纯 RGB 视觉伺服小模型，每 **100 ms（10 Hz）** 推理一次，底层以 **50 Hz** 阻尼最小二乘 IK + Wuji Hand 2 20-DoF 协同开合闭环完成「对准 → 下降 → 五指合拢抓稳 → 抬升过篮沿 → 搬运至蓝色篮口 → 张开释放入篮」。

### 4.2 灵巧手 S0 输入输出契约（[rl/dexterous/skill.py](rl/dexterous/skill.py)）

| 字段 | 规格 |
| --- | --- |
| 实时 RGB | `uint8[2, 96, 128, 3]`，依次堆叠 `head_rgb` 与当前活动手臂的 `{arm}_wrist_rgb` |
| 语义条件 | `arm ∈ {left, right}`、`color ∈ {orange, blue, green, red, yellow}`、`shape ∈ {cube}` |
| 动作输出 | 连续 4 维向量 `[vx, vy, vz, closure]`：`vx, vy, vz ∈ [-1, 1]`（最大 0.14 m/s），`closure ∈ [0, 1]`（0=完全张开，1=完全合拢，速率 1.4 /s） |
| 缺席目标拒识 | 初始帧若输出速度接近 0 且手张开（`max(|v|) < 0.18` 且 `closure < 0.08`），判定 `abstain` 保持原位 |

### 4.3 灵巧手 S0 训练、评测与直接调用

仓库已内置预训练权重 [checkpoints/dexterous_s0/servo.pt](checkpoints/dexterous_s0/servo.pt)（6/6 官方场景、22/24 随机布局、0 碰撞、0 误抓）。如需重新采集与训练：

```bash
# 采集 300 条带扰动恢复的多进程示范 + 训练 85 轮 + 闭环验证
rl/.venv/bin/python train_dexterous.py --episodes 300 --workers 8 --epochs 85 --eval-scenes 24 --dataset runs/dexterous_grasp/demos_300.npz

# 仅评测已有权重
rl/.venv/bin/python train_dexterous.py --checkpoint checkpoints/dexterous_s0/servo.pt --eval-scenes 24
```

6 个内置桌面场景（`DEXTEROUS_SCENE_ID = 1..6`）：
`1` 单物入篮·橙色方块、`2` 单物入篮·蓝色方块、`3` 左手入篮·绿色方块、`4` 多物分拣入篮·红色方块、`5` 多物分拣入篮·蓝色方块、`6` 远距入篮·橙色方块。

灵巧手快捷键：`Tab` 切换左/右臂，`E/C/A/D/Q/Z` 末端三轴平移，`T/Y/U/I/O/P` 末端三轴旋转，`F/G` 灵巧手全开/全合，`空格` 急停保持，`Home` 重置场景，`F8` 复位视角。

---

## 5. 移动操作 S2→S0 架构（Z1 Tracer + 平行夹爪）

### 5.1 角色分工
- **S2（VLM）**：读取两路相机水平拼接图（`front_rgb` + `wrist_rgb`，`1280×480`），负责：
  1. `{"action": "nav_pick", "fine": false}` 导航至抓取停靠点；
  2. `grasp_ready=True` 时识别桌上三个物体中唯一异色的目标并调用 S0：`{"action": "grasp", "target": {"color": "...", "shape": "..."}}`（`VLLM_ENABLE_THINKING="auto"` 时该步自动开启思考）；
  3. `{"action": "nav_place", "fine": false}` 搬运至放置停靠点（前 2.4 秒平滑收回机械臂）；
  4. 对准篮口后 `{"action": "open", "fine": false}` 放入蓝色篮子。
- **S0（`GraspPolicy`，[rl/grasp/policy.py](rl/grasp/policy.py)）**：输入 `uint8[2, 96, 128, 3]`（`front_rgb`, `wrist_rgb`）+ `(color, shape)`，10 Hz 推理 / 50 Hz IK 输出 `[vx, vy, vz, opening]`。

### 5.2 移动操作 S0 训练与回放

仓库已内置 [checkpoints/s0/servo.pt](checkpoints/s0/servo.pt)（验证集 30/30 成功）。重新训练与回放命令：

```bash
# 采集示范、训练和闭环验证
rl/.venv/bin/python train_grasp.py

# 仅评测（含横向扰动恢复实验）
rl/.venv/bin/python train_grasp.py --checkpoint checkpoints/s0/servo.pt --seed 2038 --eval-scenes 40 --recovery

# 单独回放 S0 抓取并录制视频（保存到 output/grasp/<时间戳>/grasp.mp4）
rl/.venv/bin/python -m rl.grasp --color blue --shape cylinder
```

### 5.3 终点导航 PPO 与雷达演示
- 导航 PPO 训练说明见 [rl/README.md](rl/README.md)：
  `./train.py -- configs/navigation.yaml`（快速冒烟：`./train.py --smoke configs/navigation.yaml`）。
- 原生 MuJoCo + Livox MID-360 雷达与键盘演示：
  `rl/.venv/bin/python simulate.py --task mobile [--grasp] [--headless]`。
  键盘：`↑/↓` 前进后退，`←/→` 转向，`E/C/A/D/Q/Z` 末端平移，`T/Y/U/I/O/P` 姿态旋转，`F/G` 夹爪开合，`空格` 停止，`Home` 重置。

---

## 6. 本地控制台协议与录屏归档

移动操作（`grasp/__main__.py`）与灵巧手（`dexterous/console.py`）使用同一套本地 HTTP 协议（默认端口 `8765`）：
- `GET /scene`：场景列表、当前 `scene_id`、桌面/篮子几何与工作区边界。
- `GET /frame`：实时相机 JPEG（base64）、`command_id`、`ready`、`task_status`、`grasp_mode`、`s0_ready` / `grasp_ready` 及传感状态。
- `POST /preview` & `POST /command`：带 `expected_id` 乐观锁与 `preview_id` 点击动画回执；支持 `action="grasp"` + `target` 调用 S0，或发送原子动作、`scene`、`reset`、`stop`。
- `POST /record/start|pause|stop`：同步录制无模型等待时间的 MuJoCo 第三视角视频（`mujoco.mp4`）与浏览器操作视频（`browser.mp4`）。
- 每次自动运行的观测图、动作轨迹、逐次 Prompt 与 Token/耗时汇总保存在 `output/grasp_agent/<模型名>/<时间戳>/`。

---

## 7. 测试与无头评测

```bash
# 运行全量单元测试（移动操作 + 灵巧手 + 双套 S0 + 任务切换 + 纯相机观测）
rl/.venv/bin/python -m unittest discover -s tests -v

# 运行纯相机输入 & thinking 开关 A/B 评测
rl/.venv/bin/python scripts/eval_camera_thinking.py
```
