"""RUA 启动配置：支持通过 TASK 切换移动操作（mobile）与灵巧手抓取（dexterous）。修改后重新启动仿真和智能体。"""

import os

# TASK 选择当前执行的任务（也可用环境变量 RUA_TASK 或命令行 --task 临时覆盖）：
# "mobile"     移动操作 · Z1 Tracer 轮式机械臂，导航 + 抓取入篮（支持 direct 与 S0 视觉伺服）
# "dexterous"  灵巧手抓取 · Marvin M6 双臂 + 双 Wuji Hand 2，桌面精细抓取入篮
TASK = "mobile"

# OBS_MODE 选择传给 VLM 的图像输入形式（也可用环境变量 RUA_OBS_MODE 临时覆盖）：
# "camera"   纯相机拼接图（无网页按钮与 UI 噪声：移动操作为 2 路相机 1280×480，灵巧手为 3 路相机 1440×360）
# "console"  完整控制台网页截图（1280×800）
OBS_MODE = "camera"

# ACTIVE_PROFILE 填写左侧配置名，右侧为本地配置的模型名和调用方式（也可用 RUA_PROFILE 覆盖）。
# "vllm"             Qwen/Qwen4-35B-A3B-FP8  本地 vLLM 服务
# "qwen4"            qwen4-max               QwenCloud 国际站（ap-southeast-1）直连
# "kimi"             kimi-k3.1-pro           Kimi 官方直连
# "minicpm"          MiniCPM-V-4.7-35B       ModelBest 直连
# "gpt"              gpt-6.3-astra           OpenAI 兼容中转站
# "deepseek"         deepseek-flash          DeepSeek 官方直连
# "deepseek_relay"   deepseek-flash          中转站
# 各服务的地址、模型名和密钥保存在 grasp_agent/local_config.py（Git 忽略）。
ACTIVE_PROFILE = "deepseek"

# 每个任务最多执行的智能体动作数。模型重试不计步。
AGENT_MAX_STEPS = 50

# 默认在后台截图和录屏。需要在桌面上看到智能体操作时改为 True。
SHOW_BROWSER = False

# ================= 移动操作任务配置（TASK = "mobile"） =================
# --agent_auto 抓取方式：
# "direct" 由大模型逐步控制对准、夹紧和搬运。
# "s0"     由大模型负责导航、指定目标颜色与形状、搬运和放置，S0 闭环完成桌前抓取。
AGENT_GRASP_MODE = "s0"

# 以下配置仅用于 S0。S0_CHECKPOINT 默认指向仓库自带的预训练权重，无需重新训练。
# 相对路径从仓库根目录解析，也可填写自定义路径。
# S0_TARGET 决定场景中唯一异色的分拣目标；另两个干扰物共享另一种颜色并覆盖两种形状，与 S0 训练分布一致。
# 初始物体位置由 MOBILE_SCENE_ID 和目标 token 决定；大模型到达桌前后自行看图识别异色目标并组合颜色与形状。
S0_CHECKPOINT = "checkpoints/s0/servo.pt"
S0_TARGET = {"color": "orange", "shape": "cylinder"}  # orange / blue / green，cylinder / box
S0_TIMEOUT = 8.0  # 单次抓取上限，单位为仿真秒

# 移动操作场景编号填 1 到 20 的整数，与网页顶部「场景」下拉框对应。
MOBILE_SCENE_ID = 18
#  1 中央直道    2 双排货架    3 双门通道    4 偏置门廊    5 中央方柱
#  6 西侧绕行    7 东侧绕行    8 横向货架    9 双柱绕行   10 南侧隔断
# 11 错位入口   12 中间低台   13 折线通道   14 斜列箱组   15 中岛通道
# 16 三列门廊   17 北侧隔断   18 反向折线   19 反斜列箱组 20 北侧中岛

# ================= 灵巧手抓取任务配置（TASK = "dexterous"） =================
# 灵巧手抓取方式（可用命令行 --grasp-mode direct|s0 临时覆盖）：
# "s0"     由 VLM 识别目标物体的颜色、形状与左右手，交由灵巧手 S0 视觉伺服高频执行抓放入篮
# "direct" 由 VLM 逐步输出原子动作控制末端位姿与灵巧手开合
DEXTEROUS_GRASP_MODE = "s0"

# 灵巧手 S0 权重路径（相对路径从仓库根目录解析，仓库内置预训练权重，无需重训）。
DEXTEROUS_S0_CHECKPOINT = "checkpoints/dexterous_s0/servo.pt"
DEXTEROUS_S0_TIMEOUT = 14.0  # 单次 S0 抓取入篮上限，单位为仿真秒

# 灵巧手桌面抓取场景编号填 1 到 6 的整数，与网页顶部「场景」下拉框对应。
DEXTEROUS_SCENE_ID = 1
# 1 单物入篮 · 橙色方块    2 单物入篮 · 蓝色方块    3 左手入篮 · 绿色方块
# 4 多物分拣入篮 · 红色方块  5 多物分拣入篮 · 蓝色方块  6 远距入篮 · 橙色方块

TASKS = ("mobile", "dexterous")
OBS_MODES = ("camera", "console")


def active_task(override=None):
    """Return the active task name ('mobile' or 'dexterous')."""
    task = override if override is not None else os.getenv("RUA_TASK", TASK)
    if task not in TASKS:
        raise ValueError(f'TASK 或 RUA_TASK 必须为 "mobile" 或 "dexterous"，当前为 {task!r}')
    return task


def active_obs_mode(override=None):
    """Return the active VLM observation mode ('camera' or 'console')."""
    mode = override if override is not None else os.getenv("RUA_OBS_MODE", OBS_MODE)
    if mode not in OBS_MODES:
        raise ValueError(f'OBS_MODE 或 RUA_OBS_MODE 必须为 "camera" 或 "console"，当前为 {mode!r}')
    return mode


def active_scene_id(task=None):
    """Return the default scene ID for the active (or specified) task."""
    selected = active_task(task)
    return MOBILE_SCENE_ID if selected == "mobile" else DEXTEROUS_SCENE_ID


# 兼容旧配置名，反映当前 TASK 对应的默认场景编号。
SCENE_ID = active_scene_id(TASK)
