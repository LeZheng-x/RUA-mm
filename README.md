# RUA

**Robot-use Agent** — 面向 **移动操作（Mobile Manipulation）** 与 **双臂灵巧手操作（Dexterous Manipulation）** 的 **S2（VLM 高层语义决策）→ S0（50 Hz 端到端视觉伺服）** 闭环具身仿真平台。

## 效果演示

### 第三视角 MuJoCo 仿真（S2 → S0 闭环执行）

| 移动操作（Z1 Tracer · A\* 导航 + S0 视觉伺服分拣入篮） | 双臂灵巧手（Marvin M6 + 双 Wuji Hand 2 · S0 高频抓放入篮） |
| :---: | :---: |
| ![Mobile Manipulation S2->S0 Demo](assets/demo_mobile_s0.gif) | ![Dexterous Manipulation S2->S0 Demo](assets/demo_dexterous_s0.gif) |

### 网页控制面板（实时多路相机 · 俯视图 · 传感遥测 · S0 控制）

| 移动操作控制台（双相机 + 障碍地图 + S0 闭环抓取） | 双臂灵巧手控制台（三相机 + 五指触觉 + S0 高频抓取） |
| :---: | :---: |
| ![Mobile Web Console Demo](assets/console_mobile_s0.gif) | ![Dexterous Web Console Demo](assets/console_dexterous_s0.gif) |

## 核心特性

- **双任务统一配置切换**：在 [config.py](config.py) 中修改 `TASK = "mobile"` 或 `TASK = "dexterous"`（或传 `--task`）即可一键切换，无需切分支。
- **开箱即用的双套 S0 视觉伺服小模型**：
  - 移动操作内置 [checkpoints/s0/servo.pt](checkpoints/s0/servo.pt)（验证集 30/30 成功）；
  - 双臂灵巧手内置 [checkpoints/dexterous_s0/servo.pt](checkpoints/dexterous_s0/servo.pt)（6/6 官方场景、22/24 随机布局，左右手 + 多物分拣均支持）；
  - 两套任务均支持随时在 `"s0"` 视觉伺服与 `"direct"` 纯原子动作间切换。
- **纯相机拼接 VLM 输入 + 按需思考**：默认 `OBS_MODE = "camera"` 直接拼接原始多路相机画面输入 VLM（去除网页 UI 噪声），本地 vLLM 默认 `VLLM_ENABLE_THINKING = "auto"` 仅在目标识别步开启思考。
- **多 VLM 接入 & 同步录屏**：支持本地 vLLM、DeepSeek、Qwen4-Max、Kimi、MiniCPM-V 及 OpenAI 兼容接口；自动归档动作轨迹、Prompt 与同步第三视角/控制台视频。

## 快速开始

### 1. 安装依赖

```bash
uv sync --project rl --locked
# 首次自动录屏时安装 Playwright 依赖（若本机已有 Chrome/Chromium 可仅装 ffmpeg）
uv run --no-project --with playwright playwright install ffmpeg
```

### 2. 配置模型与任务

1. 新建被 Git 忽略的 `grasp_agent/local_config.py`（完整配置项与复制模板见 [DEV_GUIDE.md · local_config.py 配置指南](DEV_GUIDE.md#3-grasp_agentlocal_configpy-配置指南)），填入所选服务的地址、模型名或 API Key（也可直接通过环境变量配置）。
2. 在 [config.py](config.py) 中选择任务与模型：

```python
TASK = "dexterous"          # "mobile"（移动操作）或 "dexterous"（灵巧手抓取）
OBS_MODE = "camera"         # "camera"（纯相机拼接，推荐）或 "console"（完整网页截图）
ACTIVE_PROFILE = "vllm"     # vllm / qwen4 / kimi / minicpm / deepseek / gpt / deepseek_relay
DEXTEROUS_GRASP_MODE = "s0" # "s0"（VLM 输出目标描述 + S0 高频执行）或 "direct"
AGENT_GRASP_MODE = "s0"     # 移动操作同样支持 "s0" / "direct"
```

### 3. 启动仿真与智能体

```bash
# 启动网页控制台 + 第三视角 MuJoCo 窗口（按 config.TASK 自动启动）
rl/.venv/bin/python -m grasp

# 自动启动仿真、控制台与 VLM 智能体（后台运行并录屏）
rl/.venv/bin/python -m grasp --agent_auto

# 命令行临时覆盖任务或模式（不修改 config.py）
rl/.venv/bin/python -m grasp --task dexterous --scene 4 --agent_auto
rl/.venv/bin/python -m grasp --task mobile --scene 18 --agent_auto

# 原生 MuJoCo 键盘演示
rl/.venv/bin/python simulate.py
```

## 文档与测试

- 详细架构、二次开发 / AI 交接文档、`local_config.py` 模板、S0 训练命令及 HTTP 协议请阅读 **[DEV_GUIDE.md](DEV_GUIDE.md)**。
- 导航 PPO 训练说明见 **[rl/README.md](rl/README.md)**。
- 运行全量测试：
  ```bash
  rl/.venv/bin/python -m unittest discover -s tests -v
  ```
