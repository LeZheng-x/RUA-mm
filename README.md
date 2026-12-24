# RUA · Dexterous Hand (`dexterous-hand`)

Marvin M6 人形双臂 + 双 Wuji 2 代五指灵巧手（20-DoF × 2）桌面物体抓取仿真与原子动作控制平台。

## 核心特性

- **机器人本体**：本地内置 [Marvin M6 双臂 URDF 与网格](robot/marvin_m6/urdf/Stand-m6-zero-down.urdf)（左/右各 7-DoF），双腕挂载官方 [wuji-description Wuji Hand 2](robot/wuji_hand2/mjcf/right_with_cover.xml) 五指灵巧手（带软胶包覆外壳与真实 CAD 碰撞网格，各 20-DoF，共 54 路执行器），默认手掌朝向桌面悬停，全部资产均实体拷贝在仓库内并采用相对路径。
- **多路传感器**：
  - 3 路实时 RGB 相机：`head_rgb`（头部全景）、`left_wrist_rgb` / `right_wrist_rgb`（掌侧下置腕部相机，画面上方为手掌与五指、下方为桌面与方块）。
  - 12 路实时触觉力传感（左右手各 5 指 + 手掌实时接触法向力）。
  - 双臂末端 6D 位姿（XYZ + RPY 姿态角）、五指张开度、桌面 2D 工作区俯视地图。
- **桌面小方块抓取入篮 Benchmark 场景（1–6，方块边长 4.8 cm，均需抓起并稳妥放入桌面蓝色篮子内才算成功）**：
  1. `单物入篮 · 橙色方块`
  2. `单物入篮 · 蓝色方块`
  3. `左手入篮 · 绿色方块`
  4. `多物分拣入篮 · 红色方块`
  5. `多物分拣入篮 · 蓝色方块`
  6. `远距入篮 · 橙色方块`
- **纯原子动作接口（无 S0 模型）**：仅暴露双臂末端执行器 6 方向位移（`forward` / `back` / `left` / `right` / `up` / `down`）、三轴旋转（`roll_left` / `roll_right` / `pitch_up` / `pitch_down` / `yaw_left` / `yaw_right`）与灵巧手开合（`open` / `close` / `widen` / `narrow`），格式统一为：
  ```json
  {"arm": "right", "action": "forward", "fine": false}
  ```
- **Qwen4-Max 国际站 API 适配**：支持 [QwenCloud `qwen4-max`（ap-southeast-1）](https://www.qwencloud.com/models/qwen4-max?region=ap-southeast-1&service-site=international#scenarios) 直连，兼容非思考结构化 JSON 模式与 `enable_thinking=True` 流式 SSE 思考模式。

## 快速开始

### 1. 启动网页控制台与仿真

```bash
rl/.venv/bin/python -m grasp
```

浏览器打开 `http://127.0.0.1:8765` 即可操控。常用参数：

- `--scene 4`：指定启动场景（1–6）
- `--port 8766`：更换端口
- `--no-viewer`：仅启动网页控制台，不打开独立 MuJoCo 窗口
- `--agent_auto`：自动启动 Playwright 视觉智能体执行桌面抓取并录屏

原生 MuJoCo 窗口键盘演示：

```bash
rl/.venv/bin/python simulate.py --scene 1
```

### 2. 配置 Qwen4-Max（或其他视觉模型）

在仓库根目录 [config.py](config.py) 中选择模型配置：

```python
ACTIVE_PROFILE = "qwen4"  # 可选 qwen4、kimi、minicpm、gpt、deepseek、deepseek_relay、vllm
SCENE_ID = 1
AGENT_MAX_STEPS = 40
SHOW_BROWSER = False
```

在被 Git 忽略的 `grasp_agent/local_config.py` 中或终端环境变量中填写 `DASHSCOPE_API_KEY`：

```bash
export DASHSCOPE_API_KEY="sk-your-key"
# 可选：开启 Qwen4-Max 深度思考（自动走 SSE 流式聚合）
# export DASHSCOPE_ENABLE_THINKING=true
RUA_PROFILE=qwen4 rl/.venv/bin/python -m grasp --agent_auto
```

| `ACTIVE_PROFILE` | 接入服务 | 默认地址与模型 |
| --- | --- | --- |
| `"qwen4"` | QwenCloud 国际站（ap-southeast-1） | `https://ap-southeast-1.maas.qwencloudapi.com/compatible-mode/v1` · `qwen4-max`（`DASHSCOPE_API_KEY`） |
| `"kimi"` | Kimi 官方直连 | `https://api.moonshot.cn/v1` · `kimi-k3.1-pro`（`MOONSHOT_API_KEY`） |
| `"minicpm"` | ModelBest 直连 | `https://api.modelbest.cn/v1` · `MiniCPM-V-4.7-1B`（`MODELBEST_API_KEY`） |
| `"deepseek"` | DeepSeek 官方直连 | `https://api.deepseek.com` · `deepseek-flash`（`DEEPSEEK_API_KEY`） |
| `"gpt"` | OpenAI 兼容中转站 | `OPENAI_BASE_URL` · `OPENAI_MODEL` · `OPENAI_API_KEY` |
| `"vllm"` | 本地 vLLM 服务 | `VLLM_BASE_URL` · `VLLM_MODEL`（`VLLM_API_KEY` 可留空，`VLLM_ENABLE_THINKING` 默认 `False`） |

## 控制台快捷键

| 按键 | 功能 |
| --- | --- |
| `Tab` | 切换左臂 (L) / 右臂 (R) |
| `E` / `C` | 末端前移 (+X) / 后移 (-X) |
| `A` / `D` | 末端左移 (+Y) / 右移 (-Y) |
| `Q` / `Z` | 末端上移 (+Z) / 下移 (-Z) |
| `T` / `Y` | 末端右翻腕 (+X) / 左翻腕 (-X) |
| `U` / `I` | 末端俯下 (+Y) / 仰起 (-Y) |
| `O` / `P` | 末端左摆 (+Z) / 右摆 (-Z) |
| `F` / `G` | Wuji 2 代灵巧手完全张开 / 合拢抓取 |
| `空格` | 停止并保持当前位姿 |
| `Home` | 重置场景 |

## 运行测试

```bash
rl/.venv/bin/python -m unittest discover -s tests -v
```
