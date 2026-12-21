"""GeoPT 抓取入篮启动配置。修改后重新启动仿真和智能体。"""

# ACTIVE_PROFILE 填写左侧配置名，右侧为本地配置的模型名和调用方式。
# "kimi"             kimi-k3.1-pro      Kimi 官方直连
# "minicpm"          MiniCPM-V-4.7-35B  ModelBest 直连
# "gpt"              gpt-6.3-astra     中转站
# "deepseek"         deepseek-flash    DeepSeek 官方直连
# "deepseek_relay"   deepseek-flash    中转站
# 各服务的地址、模型名和密钥保存在 grasp_agent/local_config.py。
ACTIVE_PROFILE = "kimi"

# --agent_auto 抓取方式。
# "direct" 由大模型逐步控制对准、夹紧和搬运。
# "s0" 由大模型负责导航、指定目标颜色与形状、搬运和放置，S0 闭环完成桌前抓取。
AGENT_GRASP_MODE = "s0"

# 以下配置仅用于 S0。S0_CHECKPOINT 必须填写权重路径，相对路径从仓库根目录解析。
# S0_TARGET 决定场景中唯一异色的分拣目标；另两个干扰物共享另一种颜色并覆盖两种形状，与 S0 训练分布一致。
# 初始物体位置由 SCENE_ID 和目标 token 决定；大模型到达桌前后自行看图识别异色目标并组合颜色与形状。
S0_CHECKPOINT = "runs/grasp/20261221-203109-575130/servo.pt"
S0_TARGET = {"color": "orange", "shape": "cylinder"}  # orange / blue / green，cylinder / box
S0_TIMEOUT = 8.0  # 单次抓取上限，单位为仿真秒

# 每个任务最多执行的智能体动作数。一次导航或一次 S0 抓取计一步，模型重试不计步。
AGENT_MAX_STEPS = 50

# 场景编号填 1 到 20 的整数，与网页「场景」下拉框对应。
SCENE_ID = 18

# 默认在后台截图和录屏。需要在桌面上看到智能体操作时改为 True。
SHOW_BROWSER = False

#  1 中央直道    2 双排货架    3 双门通道    4 偏置门廊    5 中央方柱
#  6 西侧绕行    7 东侧绕行    8 横向货架    9 双柱绕行   10 南侧隔断
# 11 错位入口   12 中间低台   13 折线通道   14 斜列箱组   15 中岛通道
# 16 三列门廊   17 北侧隔断   18 反向折线   19 反斜列箱组 20 北侧中岛
