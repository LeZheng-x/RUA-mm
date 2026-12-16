# GeoPT 全身控制与导航

在项目根目录运行。交互演示沿用根目录的 `.venv`。强化学习使用独立的 `rl/.venv`，锁定 mjlab 1.6.1、MuJoCo 和 MuJoCo-Warp 3.11.0、CUDA 13.0 版 PyTorch 2.11。首次启动 Warp 会缓存编译后的内核。

直接用 YAML 启动。项目根目录里的 `train.py` 会通过 uv 选择训练环境。两条任务命令任选一条即可。

```bash
cd /home/moqi/mycodes/GeoPT
./train.py -- configs/tracking.yaml
./train.py -- configs/navigation.yaml
```

已经激活 `rl/.venv` 时也可执行 `python train.py -- configs/tracking.yaml`。两份 YAML 默认启动正式训练，使用 2048 个并行环境、5000 次 PPO 更新。每次更新收集 32 个决策段，共 65536 个样本，按 256 的小批量最多训练 3 轮。追踪学习率为 `2e-6`，导航为 `5e-6`。这些是训练起始参数，实际吞吐量和显存占用取决于训练卡。显存不足时可调小 `envs`、`batch` 和 `eval_envs`。相对路径从启动目录解析。程序会校验字段名和参数类型。旧版命令行参数仍然可用。

每次运行默认在 `runs/<任务>/<时间戳>/` 下保存配置快照 `config.yaml`、训练日志 `metrics.jsonl`、评测日志 `eval.jsonl`、模型和优化器 `latest.pt`、TensorBoard 事件文件以及 `videos/*.mp4`。只评测时不写新权重。

另开终端查看 [TensorBoard](http://localhost:6006)。

```bash
cd /home/moqi/mycodes/GeoPT
rl/.venv/bin/tensorboard --logdir runs --port 6006
```

| YAML 设置 | 含义 |
| --- | --- |
| `tensorboard: true` | 每次更新记录总奖励、分项奖励、损失、KL、熵、梯度范数、裁剪比例、学习率、吞吐量、PyTorch 显存与位姿误差。训练成功率与碰撞率只在有完成回合时写入 |
| `eval_interval: 50` | 每 50 次更新和最后一次更新执行独立评测。设为 0 关闭训练中的评测和录像 |
| `eval_envs: 32` | 每轮评测固定 32 个回合，field 下每个穿越方向 8 个，mixed 下每种布局 8 个。策略取高斯均值，记录总体及按布局拆分的成功率和碰撞率 |
| `video: true` | 开启录像，每段录一个回合，含起始和终止画面。1280×720 H.264 MP4 存在 videos 目录，首帧显示在 TensorBoard 的 Images 页 |
| `video_interval: 200` | 导航每累计 200 次更新录制一次，须为评测间隔的正整数倍。省略时每次评测都录制。单独评测时忽略间隔 |
| `video_env: null` | 导航依次轮换固定评测集中的样本，遍历后循环。也可指定录制的环境编号，从 0 开始。field 模式下依次为西向东、南向北、东向西、北向南。mixed 模式下 0、1、2、3 依次为门洞、左绕、右绕和错位通道 |
| `video_fps: 10` | 每秒采集帧数，可选 1、2、5、10、25、50。雷达保持 10 Hz，渲染帧之间沿用最近一次扫描 |
| `save_interval: 50` | 每 50 次更新及最后一次更新保存最新权重 |
| `out: null` | 自动按时间建目录。显式指定同一个目录时会追加日志，并替换同名视频和最新权重 |

视频中蓝色为实际位置，橙色为目标，绿色为雷达回波。追踪显示完整参考路径，导航仅显示终点。俯视图的障碍物轮廓用于评测可视化。Linux 默认用 EGL 离屏渲染，无需打开图形窗口。

只测试 GPU 时可以用以下命令。第一条用 4 个环境、每布局最多 4 条参考、5 步执行长度检查动作头更新和感知梯度，跳过日志、权重和视频。第二条保留 YAML 的采样配置和执行长度，用 4 个环境做一次更新、写日志和权重、评测并录制视频。两条命令均可替换为另一任务的 YAML。命令行覆盖选项要放在路径前面。仓库没有附带训练好的策略。

```bash
./train.py --smoke configs/tracking.yaml
./train.py --eval-interval 1 --video-interval 1 --envs 4 --eval-envs 4 --updates 1 --rollout 2 --epochs 1 --batch 8 configs/navigation.yaml
```

**起点与目标采样**

导航默认使用 `scene: field`。[sampling.py](sampling.py) 在启动时生成 1024 个通过碰撞检查的随机场景。每个回合抽取一个场景，选择从西向东、南向北、东向西或北向南穿越。训练和评测使用不同种子，评测固定样本，按穿越方向统计结果。

- `field_size: 5.6` 指定正方形采样区边长（允许 5 至 6 米）。边缘没有实体围墙，策略可以离开采样区。
- `edge_width: 0.30` 表示底盘中心距边缘 0.12 至 0.42 米。起点和终点在对边分别沿边采样（`lateral: 2.25` 米），朝向相对穿越方向偏转最多 `heading: 0.90` 弧度。
- [scenes.py](scenes.py) 的 `FIELD_BOXES` 列出 12 个长方体的长、宽、高（米）。各场景共用尺寸组合，位置和朝向随机。先生成候选路线，再按外接圆从大到小放置障碍物，避开路线并留出至少 8 cm 的障碍物间距。
- `paths_per_scene` 控制样本库大小。`arm_scale` 控制相对 home 的机械臂起止角采样范围。增大样本库会增加启动时间和内存占用。

追踪默认使用 `mixed`，每种布局生成 128 条参考。双障碍场景使用 `min_distance`、`max_distance` 限制距离，`obstacle_jitter`、`obstacle_yaw` 控制障碍物位置和旋转扰动，`world_shift`、`world_yaw` 控制整体平移和旋转。这些参数不用于 field。

底盘朝向沿路径切线，机械臂以平滑插值过渡，通过 MuJoCo 正运动学计算末端位姿。每条候选参考检查关节范围、速度、轮加速度，并在 50 Hz 下检查全部 601 帧的机器人与障碍物接触及末端高度（至少 0.24 米）。检查使用训练碰撞体，未验证自碰撞或闭环 PID 的实际跟踪误差。若某种布局连续 256 次采样失败，程序会报出布局名以便调整范围。

在双障碍布局下，将 `sampling` 整段替换为 `sampling: null` 可恢复 home 起点和每种布局的固定示例。提供 `target` 路径时优先使用外部目标，按原始坐标从 home 开始，field 自动切换为 mixed。

**任务与场景**

- `tracking` 从初始姿态出发，按 50 Hz 播放底盘和末端参考。策略接收本次执行段结束时的目标误差。奖励在每个控制周期与对应时刻的参考比较，鼓励同时跟踪底盘平移、航向、末端位置和姿态。末帧达标且至少 80% 的时刻达标判成功。内置轨迹长 12 秒，用机械臂正运动学生成末端目标。
- `navigation` 只接收终点误差，整段没有参考路径或中间路标。奖励按与目标的距离和角度误差减少量计算，附加时间代价，最长 20 秒。生成局部参考只用于筛选起点与终点，环境仅保留起始关节状态和终点目标。
- 达标要求底盘位置误差小于 12 cm、偏航误差小于 0.18 rad、末端位置误差小于 10 cm、三维姿态角误差小于 `eef_rot_tol`（导航配置 0.12 rad，省略时 0.25 rad）。两个任务都惩罚近障和大动作，碰撞扣 8 分并终止，成功加 8 分。超时作为有限时域终止，状态含时间进度。
- `--scene mixed` 首次按编号分配四种布局，重置时随机选择。可指定 `gate`（通过门洞）、`left`（向左绕行）、`right`（向右绕行）、`corridor`（错位通道）。[scenes.py](scenes.py) 定义了两个长方体的位置和尺寸。内置路径已做几何碰撞检查，策略仍需学习如何跟踪。

**外部运动与终点**

`--target` 接受 NumPy NPZ。世界坐标用米，角度用弧度。两个数组长度一致，底盘 `base[T,3]` 按 x、y、yaw 排列，末端 `eef[T,7]` 按 x、y、z、qw、qx、qy、qz 排列，对应 URDF 的 `gripper` 原点。追踪要求至少两帧，第一帧对应 0 秒，每帧间隔 0.02 秒。导航要求恰好一帧。初始关节状态来自机器人 YAML 的 home，请将外部轨迹对齐到该起点。外部目标不自动检查可达性，建议指定匹配的场景。

```bash
rl/.venv/bin/python -m rl.reference --scene left --out output/examples
rl/.venv/bin/python train.py --task tracking --scene left --target output/examples/track.npz --smoke
rl/.venv/bin/python train.py --task navigation --scene left --target output/examples/goal.npz --smoke
```

**策略与控制**

[student.py](student.py) 移植自 PIDD 的 `train/IL/models/{pid2,states_encoder,points_encoder,attention}.py`，许可见 [LICENSE-PIDD](../LICENSE-PIDD)。默认按 `ddpm_distill.yaml` 和 `ddpm.yaml` 组装 MM_Gaussian、ResidualGaussianPolicy、CrossModalFusion、StateEncoder 和环形卷积 RaycastingEncoder。保留了备选 BEVResNetBackbone 类。训练管线采用 PIDD 默认的 Raycasting 路径。点云按底盘平面坐标、离地高度 0.1 到 1.6 米分成 30 层，每层 180 个角度格，保留最近水平距离并按 5 米归一化。空格填 1。策略不接收场景编号和障碍物坐标。

[policy.py](policy.py) 增加速度、末端姿态、轮速与时间信息和共享特征的价值头。为保证同一状态下的 PPO 概率可比，冻结批归一化统计并禁用 dropout，卷积权重继续更新。原学生的 dt 头保留用于兼容，执行采用固定 20 ms。可用 `--student PATH` 加载匹配的 Gaussian state_dict 或带 `model_state_dict` 的权重。原模仿学习的目标编码、归一化和输出语义与这里不同，权重仅作初始化，需重新训练和评估。

每次预测 `[并行数, 50, 9]` 的高斯动作。采样后经 tanh 和按时间增长的位移范围，从段首姿态解码为世界系 x、y、yaw 以及六个关节角。目标限制在 URDF 范围内。追踪执行全部 50 步，每 1 秒重新规划。导航执行前 15 步，每 0.3 秒重新规划。执行长度应为 5 的倍数且不超过 `--chunk`。始终只训练实际执行的前缀，若长期执行 15 步，则后 35 步未受策略损失直接监督。PPO 对执行前缀的原始高斯样本求联合对数概率，按控制周期折扣并在段间计算 GAE。终止后屏蔽剩余步，在段尾重置相应环境。

[drive.py](drive.py) 从车体系位置与角度误差计算 PID 输出，变换成受限左右轮角速度，再用差速运动学积分生成平面关节伺服目标。轮距 0.343 m、轮半径 0.16 m、轮速上限 10 rad/s 和轮加速度上限 20 rad/s 来自 PIDD 的 `remani_planner/plan_manage/config/mm_param.yaml`。PID 增益是仿真初值。当前模型保留原平面关节和重力补偿，尚未模拟轮胎接触、打滑或真实底盘惯性。交互窗口的手动控制仍沿用原来的调试方式。

训练时自动对各视觉网格生成局部包围盒，保留网格安装旋转。只启用机器人与场景障碍物接触，按物理步检查，不做自碰撞或地面碰撞判定。包围盒在凹面处偏保守。雷达复用 MuJoCo-LiDAR 的 MID-360 角度表，mjlab 仅扫描环境组，忽略机器人自身遮挡。默认 `--stride 8` 每帧 3000 条射线，设为 1 可恢复 24000 条。物理 500 Hz、控制 50 Hz、雷达 10 Hz。雷达安装方向沿用原始倒装模型，较高或悬空障碍可能进入盲区。

**恢复与单独评测**

复制训练时保存的 `config.yaml`，在副本中把 `evaluate` 改为要评测的 `latest.pt` 路径，设置 `video: true`，并将 `out` 设为 null。执行 `./train.py -- 你的配置.yaml` 即可单独评测并录制。续训时将 `ckpt_path` 设为已有的 `latest.pt` 路径（兼容旧字段 `resume`），恢复策略、优化器（含学习率）和更新计数，从新回合开始。`updates` 指定额外更新次数。`student`、`ckpt_path`、`resume`、`evaluate` 最多设置一项，其余设为 null。

恢复从初始环境重新采样，学习率来自保存的优化器。训练与评测保持相同的任务、动作段长度、执行长度与雷达采样设置。续训沿用原参考库种子，按已完成更新数调整回合抽样种子。单次评测使用每个世界的第一回合，各误差为决策段末的平均值，角度记录为弧度，视频中换算为度。
