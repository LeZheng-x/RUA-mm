"""RUA 双臂灵巧手（Marvin M6 + Wuji Hand 2）桌面抓取启动配置。修改后重新启动仿真和智能体。"""

# ACTIVE_PROFILE 填写左侧配置名，右侧为本地配置的模型名和调用方式。
# "qwen4"            qwen4-max          QwenCloud 国际站（ap-southeast-1）直连
# "kimi"             kimi-k3.1-pro      Kimi 官方直连
# "minicpm"          MiniCPM-V-4.7-35B  ModelBest 直连
# "gpt"              gpt-6.3-astra      OpenAI 兼容中转站
# "deepseek"         deepseek-flash     DeepSeek 官方直连
# "deepseek_relay"   deepseek-flash     中转站
# "vllm"             Qwen/Qwen4-35B-A3B-FP8  本地 vLLM 服务
# 各服务的地址、模型名和密钥保存在 grasp_agent/local_config.py（Git 忽略）。
ACTIVE_PROFILE = "vllm"

# 每个任务最多执行的智能体原子动作数（末端位移或灵巧手开合）。模型重试不计步。
AGENT_MAX_STEPS = 40

# 桌面抓取场景编号（1 至 6），与网页顶部「场景」下拉框对应。
SCENE_ID = 1

# 默认在后台截图和录屏。需要在桌面上看到智能体操作时改为 True。
SHOW_BROWSER = False

# 1 单物入篮 · 橙色方块    2 单物入篮 · 蓝色方块    3 左手入篮 · 绿色方块
# 4 多物分拣入篮 · 红色方块  5 多物分拣入篮 · 蓝色方块  6 远距入篮 · 橙色方块
