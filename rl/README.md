# GeoPT 全身控制与导航

在项目根目录运行。交互演示沿用根目录的 `.venv`。强化学习使用独立的 `rl/.venv`，锁定 mjlab 1.6.1、MuJoCo 和 MuJoCo-Warp 3.11.0、CUDA 13.0 版 PyTorch 2.11。首次启动 Warp 会缓存编译后的内核。

```bash
cd /home/moqi/mycodes/GeoPT
uv sync --project rl --locked
rl/.venv/bin/python -m unittest rl.checks -v
rl/.venv/bin/python train.py --task tracking --smoke
rl/.venv/bin/python train.py --task navigation --smoke
```

`--smoke` 使用 4 个并行环境，每次决策执行前 5 个目标，每个环境采样两次决策，检查一次 PPO 更新后的动作头参数和感知梯度，不保存权重。它无法衡量完整任务成功率。项目没有附带训练好的策略。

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

**训练与评估**

以下命令用于正式训练机器，示例规模需根据显存和任务调整。可以用 `--updates` 控制更新次数。每 10 次更新和最后一次更新保存权重和优化器，并写入 `metrics.jsonl`。恢复时从初始环境重新采样，指定原有任务和动作段长度。

```bash
rl/.venv/bin/python train.py --task tracking --envs 64 --updates 1000 --rollout 16 --batch 128 --out runs/track
rl/.venv/bin/python train.py --task navigation --envs 64 --updates 1000 --rollout 16 --batch 128 --execute 5 --out runs/nav
rl/.venv/bin/python train.py --task navigation --resume runs/nav/latest.pt --execute 5 --updates 100 --out runs/nav
rl/.venv/bin/python train.py --task navigation --evaluate runs/nav/latest.pt --execute 5 --scene mixed
```

评估使用高斯均值，每个并行环境统计第一回合，报告成功次数、碰撞次数和各决策段末平均误差。评估需沿用训练时的 `--chunk`、`--execute` 和感知采样设置。建议另行测试未见过的布局，记录成功率、碰撞率和跟踪误差，确认泛化能力。
