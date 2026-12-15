# GeoPT

用 [MuJoCo-LiDAR](https://github.com/discoverse-dev/MuJoCo-LiDAR) 的 CPU 后端在 Z1 Tracer 上仿真 Livox MID-360。默认场景包含地面和三个不同方位的长方体，便于核对点云坐标。

## 启动仿真

本机已安装好项目环境。进入仓库后启动 MuJoCo 窗口，右侧展开 **Control**，用 `base_x`、`base_y` 平移底盘，用 `base_z` 调整偏航角，用 `joint1` 到 `joint6` 调整机械臂。青绿色点表示当前帧回波。关闭窗口结束运行。

```bash
cd /home/moqi/mycodes/GeoPT
.venv/bin/python simulate.py --viewer
```

在新环境下，先运行 `uv sync --locked` 安装 Python 3.12 和锁定版本的依赖。第一次加载会将 DAE 网格转成 OBJ，缓存在 `build/`。删除缓存后，下次运行会重新生成。

## 导出点云

无界面模式默认采集一帧。可用 `--frames 10` 连续采集十帧，`--output` 只保存最后一帧，也可配合 `--viewer` 使用。

```bash
.venv/bin/python simulate.py --output output/mid360.npz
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
