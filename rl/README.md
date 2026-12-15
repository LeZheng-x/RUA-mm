# GeoPT 全身控制与导航

在项目根目录运行。交互演示沿用根目录的 `.venv`。强化学习使用独立的 `rl/.venv`，锁定 mjlab 1.6.1、MuJoCo 和 MuJoCo-Warp 3.11.0、CUDA 13.0 版 PyTorch 2.11。首次启动 Warp 会缓存编译后的内核。

直接用 YAML 启动。项目根目录里的 `train.py` 会通过 uv 选择训练环境。两条任务命令任选一条即可。

```bash
cd /home/moqi/mycodes/GeoPT
./train.py -- configs/tracking.yaml
./train.py -- configs/navigation.yaml
```

已经激活 `rl/.venv` 时也可执行 `python train.py -- configs/tracking.yaml`。两份配置均为小规模验证，使用 4 个并行环境、一次更新，并完整评测四个场景。正式训练时修改 YAML 中的 `updates`、`envs`、`rollout` 和 `batch`。相对路径从启动目录解析。程序会校验字段名和参数类型。旧版命令行参数仍然可用。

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
| `eval_envs: 4` | 每个独立环境统计首个回合。策略取高斯均值，记录总体及按布局拆分的成功率和碰撞率 |
| `video: true` | 每次评测录一个回合，含起始和终止画面。1280×720 H.264 MP4 存在 videos 目录，首帧显示在 TensorBoard 的 Images 页 |
| `video_env: 1` | 录制的环境编号，从 0 开始。mixed 模式下 0、1、2、3 依次为门洞、左绕、右绕和错位通道 |
| `video_fps: 10` | 每秒采集帧数，可选 1、2、5、10、25、50。雷达保持 10 Hz，渲染帧之间沿用最近一次扫描 |
| `save_interval: 10` | 每 10 次更新及最后一次更新保存最新权重 |
| `out: null` | 自动按时间建目录。显式指定同一个目录时会追加日志，并替换同名视频和最新权重 |

视频中蓝色为实际位置，橙色为目标，绿色为雷达回波。追踪显示完整参考路径，导航仅显示终点。俯视图的障碍物轮廓用于评测可视化。Linux 默认用 EGL 离屏渲染，无需打开图形窗口。

`--smoke` 只检查动作头参数变化与感知梯度，跳过日志、权重和视频。要验证完整输出，请直接使用上面的 YAML 启动命令。仓库没有附带训练好的策略。

**任务与场景**

- `tracking` 从初始姿态出发，按 50 Hz 播放底盘和末端参考。策略接收本次执行段结束时的目标误差。奖励在每个控制周期与对应时刻的参考比较，鼓励同时跟踪底盘平移、航向、末端位置和姿态。末帧达标且至少 80% 的时刻达标判成功。内置轨迹长 12 秒，用机械臂正运动学生成末端目标。
- `navigation` 只接收终点误差，整段没有参考路径或中间路标。奖励按与目标的距离和角度误差减少量计算，附加时间代价，最长 20 秒。默认终点在起点前方 3.2 米，末端目标由终点关节姿态计算。
- 达标要求底盘位置误差小于 12 cm、偏航误差小于 0.18 rad、末端位置误差小于 10 cm、姿态角误差小于 0.25 rad。两个任务都惩罚近障和大动作，碰撞扣 8 分并终止，成功加 8 分。超时作为有限时域终止，状态含时间进度。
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

每次预测 `[并行数, 50, 9]` 的高斯动作。采样后经 tanh 和按时间增长的位移范围，从段首姿态解码为世界系 x、y、yaw 以及六个关节角。目标限制在 URDF 范围内。默认完整执行 50 步，耗时 1 秒仿真时间。可设 `--execute 5` 每 100 ms 重新规划，减少避障延迟。执行长度应为 5 的倍数且不超过 `--chunk`。始终只训练实际执行的前缀，若长期执行 5 步，则后 45 步未受策略损失直接监督。PPO 对执行前缀的原始高斯样本求联合对数概率，按控制周期折扣并在段间计算 GAE。终止后屏蔽剩余步，在段尾重置相应环境。

[drive.py](drive.py) 从车体系位置与角度误差计算 PID 输出，变换成受限左右轮角速度，再用差速运动学积分生成平面关节伺服目标。轮距 0.343 m、轮半径 0.16 m、轮速上限 10 rad/s 和轮加速度上限 20 rad/s 来自 PIDD 的 `remani_planner/plan_manage/config/mm_param.yaml`。PID 增益是仿真初值。当前模型保留原平面关节和重力补偿，尚未模拟轮胎接触、打滑或真实底盘惯性。交互窗口的手动控制仍沿用原来的调试方式。

训练时自动对各视觉网格生成局部包围盒，保留网格安装旋转。只启用机器人与场景障碍物接触，按物理步检查，不做自碰撞或地面碰撞判定。包围盒在凹面处偏保守。雷达复用 MuJoCo-LiDAR 的 MID-360 角度表，mjlab 仅扫描环境组，忽略机器人自身遮挡。默认 `--stride 8` 每帧 3000 条射线，设为 1 可恢复 24000 条。物理 500 Hz、控制 50 Hz、雷达 10 Hz。雷达安装方向沿用原始倒装模型，较高或悬空障碍可能进入盲区。

**恢复与单独评测**

复制训练时保存的 `config.yaml`，在副本中把 `evaluate` 改为要评测的 `latest.pt` 路径，设置 `video: true`，并将 `out` 设为 null。执行 `./train.py -- 你的配置.yaml` 即可单独评测并录制。续训时填写 `resume`，用 `updates` 指定额外更新次数。三个入口 `student`、`resume`、`evaluate` 最多设置一项。

恢复从初始环境重新采样，学习率来自保存的优化器。训练与评测保持相同的任务、动作段长度、执行长度与雷达采样设置。追踪配置默认执行 50 步，导航配置默认执行 5 步。单次评测使用每个世界的第一回合，各误差为决策段末的平均值，角度记录为弧度，视频中换算为度。
