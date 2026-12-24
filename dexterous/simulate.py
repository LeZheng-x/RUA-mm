"""Run Marvin M6 dual-arm + Dual Wuji Hand 2 tabletop grasping in the native MuJoCo viewer."""

import argparse
import time
from contextlib import nullcontext

import mujoco

import config
from dexterous.controls import GUIDE, OVERLAY, DualArmTeleop, Keyboard
from dexterous.scene import SCENES, get_scene, set_layout
from dexterous.task import TabletopGrasp
from dexterous.model import build_model
from viewer import dexterous_camera, open_viewer


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--task", choices=config.TASKS, default="dexterous",
        help="切换任务（mobile=移动操作，dexterous=灵巧手抓取），默认读取 config.TASK / RUA_TASK",
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--viewer", dest="viewer", action="store_true", help="Open MuJoCo viewer (default)")
    mode.add_argument("--headless", dest="viewer", action="store_false", help="Run headless smoke steps")
    parser.add_argument(
        "--scene", type=int, default=config.DEXTEROUS_SCENE_ID, help=f"Scene ID (1..{len(SCENES)})"
    )
    parser.add_argument("--steps", type=int, default=50, help="Control ticks in --headless mode")
    parser.set_defaults(viewer=True)
    args = parser.parse_args(argv)

    spec = get_scene(args.scene)
    print(GUIDE, flush=True)
    print(f"当前场景 {spec.id:02} · {spec.name} · {spec.instruction}", flush=True)
    if args.viewer:
        import glfw

        if not glfw.init():
            parser.error("无法打开图形窗口。无界面运行请添加 --headless。")

    model = build_model()
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, model.key("home").id)
    set_layout(model, data, spec.id)
    mujoco.mj_forward(model, data)

    task = TabletopGrasp(model, spec)
    keyboard = Keyboard()
    keyboard.active_arm = spec.preferred_arm if spec.preferred_arm in ("left", "right") else "right"
    controller = DualArmTeleop(model)
    context = (
        open_viewer(
            model, data, key_callback=keyboard.on_key, show_controls=True, camera_fn=dexterous_camera
        )
        if args.viewer
        else nullcontext()
    )

    tick_steps = round(0.02 / model.opt.timestep)
    dt = tick_steps * model.opt.timestep
    guide_visible = None
    ticks = 0
    with context as viewer:
        keyboard.viewer = viewer
        while not viewer or viewer.is_running():
            start = time.monotonic()
            if viewer:
                import glfw

                with viewer.lock():
                    if not viewer.is_running():
                        break
                    keys, action = keyboard.read()
                    show = keyboard.show_guide
                    arm = keyboard.active_arm
                controller.update(data, keys, action, dt, arm=arm)
                if action == glfw.KEY_HOME:
                    set_layout(model, data, spec.id)
                    mujoco.mj_forward(model, data)
                    task.reset()
                if guide_visible != show:
                    if show:
                        viewer.set_texts(OVERLAY)
                    else:
                        viewer.clear_texts()
                    guide_visible = show
                viewer.sync()
            mujoco.mj_step(model, data, nstep=tick_steps)
            mujoco.mj_forward(model, data)
            if not task.success:
                task.update(data)
                if task.success:
                    print(f"任务成功 · {spec.target.label}已完成抓取目标。", flush=True)
            ticks += 1
            if not viewer and ticks >= args.steps:
                print(
                    f"Headless OK · t={data.time:.2f}s · "
                    f"L={data.site('left_grasp').xpos.round(3).tolist()} · "
                    f"R={data.site('right_grasp').xpos.round(3).tolist()}"
                )
                break
            if viewer:
                time.sleep(max(0.0, dt - (time.monotonic() - start)))

    keyboard.viewer = None


if __name__ == "__main__":
    main()
