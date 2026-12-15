# GeoPT

[全身追踪和终点导航 PPO 训练说明](rl/README.md) 包含 mjlab 独立环境、差速 PID、碰撞体、外部目标格式和小规模 GPU 验证命令。

在仓库根目录运行 `./train.py -- configs/tracking.yaml` 或 `./train.py -- configs/navigation.yaml`。两份 YAML 都启用随机起点、目标和障碍物，默认以 2048 个环境训练 5000 次更新，TensorBoard 日志和评测视频保存在 `runs/` 下。快速检查可用 `./train.py --smoke configs/tracking.yaml`。

用 [MuJoCo-LiDAR](https://github.com/discoverse-dev/MuJoCo-LiDAR) 的 CPU 后端在 Z1 Tracer 上仿真 Livox MID-360。默认场景包含地面和三个不同方位的长方体，便于核对点云坐标。

## 启动仿真

本机已安装好项目环境。直接运行以下命令打开 MuJoCo 窗口。原来的 `--viewer` 参数也可继续使用。

```bash
cd /home/moqi/mycodes/GeoPT
.venv/bin/python simulate.py
```

在新环境下，先运行 `uv sync --locked` 安装 Python 3.12 和锁定版本的依赖。第一次加载会将 DAE 网格转成 OBJ，缓存在 `build/`。删除缓存后，下次运行会重新生成。

## 键盘控制

每次启动时终端会打印中文教程，窗口左上角也有按键提示。点击仿真画面后，短按微调，长按连续移动，松开保持最后的目标。试试按住 ↑ 再按 ←，让底盘向左转弯。松开后按 Q 抬高机械臂末端。

| 按键 | 操作 |
| --- | --- |
| ↑ / ↓ | 沿车头方向前进 / 后退 |
| ← / → | 底盘左转 / 右转 |
| E / C | 末端向前 / 向后 |
| A / D | 末端向左 / 向右 |
| Q / Z | 末端向上 / 向下 |
| T / Y | 末端绕 X 轴正转 / 反转（滚转） |
| U / I | 末端绕 Y 轴正转 / 反转（俯仰） |
| O / P | 末端绕 Z 轴正转 / 反转（偏航） |
| 空格 | 用当前关节位置作为保持目标。松开运动键再按可重新移动 |
| Home | 底盘和机械臂回到初始姿态，仿真时间继续累计 |
| F8 | 隐藏或显示窗口里的按键提示 |

[键盘控制](controls.py) 以底盘为参考，X 向前、Y 向左、Z 向上。控制频率为 50 Hz，底盘目标速度为 0.45 米/秒，转速为 1 弧度/秒。视角随底盘平移，可以用鼠标调整。右侧 **Control** 面板仍可手动设置关节目标。青绿色点表示当前帧雷达回波，关闭窗口退出。

机械臂通过阻尼最小二乘逆运动学控制 `gripper` 坐标系，平移和旋转目标速度分别为 0.12 米/秒和 0.6 弧度/秒。接近奇异位形时实际运动可能变慢，达到关节限位时可反向调整或按 Home 复位。原 URDF 中夹爪关节固定，无法开合。

## 导出点云

使用 `--headless` 关闭窗口和键盘控制，默认采集一帧。可用 `--frames 10` 连续采集十帧，`--output` 只保存最后一帧，也可配合 `--viewer` 使用。

```bash
.venv/bin/python simulate.py --headless --output output/mid360.npz
.venv/bin/python -m unittest -v
```

每帧按上游 `LivoxGenerator("mid360")` 的扫描顺序发射 24,000 条射线，连续帧依次取样。演示设为仿真时间 10 Hz，每帧采用一个雷达位姿。窗口最多显示 1,600 个采样点，导出时保留全部有效点。

| NPZ 字段 | 含义 |
| --- | --- |
| `time_s` | 仿真时间，单位为秒 |
| `ranges`、`valid` | 原始射线顺序的距离和有效掩码，各长 24,000。未命中或超出上游 0.1–200 米范围时，距离为 NaN |
| `xyz_lidar`、`xyz_world` | 按 `valid` 筛选的 N×3 点坐标，单位为米，分别在雷达系和世界系中表示 |
| `world_from_lidar` | 4×4 齐次变换，满足 `xyz_world = xyz_lidar @ T[:3, :3].T + T[:3, 3]`，其中 T 为此矩阵 |

## 模型与范围

- `robot/` 完整复制自 `/home/moqi/mycodes/PIDD-main/sim/robot`，原项目许可见 [LICENSE-PIDD](LICENSE-PIDD)。[model.py](model.py) 在内存中解析 [组合 URDF](robot/z1_tracer/urdf/z1_tracer.urdf)，从 [z1_tracer.yml](robot/z1_tracer/z1_tracer.yml) 读取初始姿态。运行时无需访问原目录或启动 ROS。
- 雷达站点 `mid360` 与 `mid360_link` 重合。相对 `base_link_z` 的平移为 (0.21, 0, 0.03) 米，RPY 为 (0, 3.14, 0) 弧度。初始世界位置为 (0.21, 0, 0.17) 米。按此倒装方向，地面回波较多。
- [simulate.py](simulate.py) 只扫描第 0 组环境几何体，忽略机器人本体及其遮挡。新增环境物体请沿用 `ENV_GROUP`。仿真使用理想测距，未模拟反射强度、测距噪声或帧内运动畸变。
- 原 URDF 的底盘缺少惯性和碰撞参数。为支持位置控制演示，导入时设置质量和惯量下限并启用重力补偿。适合验证扫描和坐标变换，底盘碰撞与动力学尚未标定。
- 依赖锁定为 `mujoco-lidar==0.3.5`，已核对其源码和扫描文件与 [上游提交 e6b879d](https://github.com/discoverse-dev/MuJoCo-LiDAR/tree/e6b879df4b96daaed30ef10fe02650d29048fa9b/src/mujoco_lidar) 一致。
