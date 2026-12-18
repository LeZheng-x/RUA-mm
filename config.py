"""GeoPT 抓取入篮启动配置。修改后重新启动仿真和智能体。"""

# ACTIVE_PROFILE 填写左侧配置名，右侧为本地配置的模型名和调用方式。
# "kimi"             kimi-k3.1-pro      Kimi 官方直连
# "minicpm"          MiniCPM-V-4.7-35B  ModelBest 直连
# "gpt"              gpt-6.3-astra     中转站
# "deepseek"         deepseek-flash    DeepSeek 官方直连
# "deepseek_relay"   deepseek-flash    中转站
# 各服务的地址、模型名和密钥保存在 grasp_agent/local_config.py。
ACTIVE_PROFILE = "gpt"

# 每个任务最多执行的智能体动作数。一次导航计一步，模型重试不计步。
AGENT_MAX_STEPS = 80

# 场景编号填 1 到 20 的整数，与网页「场景」下拉框对应。
SCENE_ID = 18

# 默认在后台截图和录屏。需要在桌面上看到智能体操作时改为 True。
SHOW_BROWSER = False

#  1 中央直道    2 双排货架    3 双门通道    4 偏置门廊    5 中央方柱
#  6 西侧绕行    7 东侧绕行    8 横向货架    9 双柱绕行   10 南侧隔断
# 11 错位入口   12 中间低台   13 折线通道   14 斜列箱组   15 中岛通道
# 16 三列门廊   17 北侧隔断   18 反向折线   19 反斜列箱组 20 北侧中岛
