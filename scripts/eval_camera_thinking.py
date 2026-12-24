"""Benchmark pure-camera stitched VLM input with thinking=False vs thinking=True."""

import argparse
import base64
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

if sys.platform.startswith("linux"):
    os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco
import numpy as np

from dexterous import relay as dex_relay
from dexterous.control import Session as DexSession
from dexterous.model import build_model as build_dex_model
from grasp.scene import DOCK, set_layout as set_mobile_layout
from grasp_agent import relay as mobile_relay
from grasp_agent.camera_obs import render_dexterous_camera_png, render_mobile_camera_png
from grasp_agent.stats import summarize
from model import build_model as build_mobile_model
from rl.grasp.skill import TARGETS


def _mobile_docked_state(scene_id: int) -> dict:
    return {
        "scene_id": scene_id,
        "task_status": "Pick",
        "phase": "pick",
        "held": False,
        "lifted": False,
        "in_basket": False,
        "mode": "manual",
        "message": "已到达，S0 抓取已就绪",
        "count": 1,
        "station": "pick",
        "planner": "astar",
        "height_cm": 73.0,
        "gap_cm": 11.0,
        "hint": "调用 S0 抓取异色物体",
        "grasp_mode": "s0",
        "grasp_ready": True,
        "release_aligned": False,
        "arm_recovery_pending": False,
        "arm_recovering": False,
    }


def eval_mobile(out_dir: Path, seeds: list[int], thinking_modes: list[bool]) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    cases = []
    for seed in seeds:
        for target in TARGETS:
            model = build_mobile_model(grasp=True, grasp_target=target, grasp_seed=seed)
            data = mujoco.MjData(model)
            mujoco.mj_resetDataKeyframe(model, data, model.key("home").id)
            set_mobile_layout(data, seed)
            data.qpos[0], data.qpos[1], data.qpos[2] = DOCK[0], DOCK[1], 0.0
            data.ctrl[0], data.ctrl[1], data.ctrl[2] = DOCK[0], DOCK[1], 0.0
            data.ctrl[9:11] = 0.055
            data.qpos[9:11] = 0.055
            mujoco.mj_forward(model, data)
            with mujoco.Renderer(model, height=480, width=640) as renderer:
                img_b64 = render_mobile_camera_png(renderer, data)
            case_id = f"s{seed}_{target.color}_{target.shape}"
            (out_dir / f"mobile_{case_id}.png").write_bytes(base64.b64decode(img_b64))
            cases.append((case_id, seed, target, img_b64))

    results = {}
    for thinking in thinking_modes:
        label = f"camera_thinking_{str(thinking).lower()}"
        os.environ["RUA_PROFILE"] = "vllm"
        os.environ["VLLM_ENABLE_THINKING"] = "true" if thinking else "false"
        records = []
        color_ok = shape_ok = exact_ok = 0
        calls = []
        total_sec = 0.0
        for case_id, seed, target, img_b64 in cases:
            obs = {
                "image": img_b64,
                "obs_mode": "camera",
                "state": _mobile_docked_state(seed),
                "history": [{"step": 1, "action": "nav_pick", "fine": False, "status": "Pick"}],
            }
            step_calls = []
            t0 = time.monotonic()
            err = None
            pred = None
            try:
                decision = mobile_relay.decide(obs, step_calls)
                pred = decision.get("target")
            except Exception as exc:
                err = str(exc)
            dt = time.monotonic() - t0
            total_sec += dt
            calls.extend(step_calls)
            c_match = isinstance(pred, dict) and pred.get("color") == target.color
            s_match = isinstance(pred, dict) and pred.get("shape") == target.shape
            e_match = c_match and s_match
            color_ok += int(c_match)
            shape_ok += int(s_match)
            exact_ok += int(e_match)
            rec = {
                "case": case_id,
                "gt": {"color": target.color, "shape": target.shape},
                "pred": pred,
                "color_ok": c_match,
                "shape_ok": s_match,
                "exact_ok": e_match,
                "seconds": round(dt, 3),
                "error": err,
            }
            records.append(rec)
            mark = "OK" if e_match else "MISS"
            print(
                f"[mobile/{label}] {case_id:24s} pred={pred} -> {mark} ({dt:.2f}s)",
                flush=True,
            )
        n = len(cases)
        summary = {
            "cases": n,
            "exact_acc": round(exact_ok / n, 4),
            "color_acc": round(color_ok / n, 4),
            "shape_acc": round(shape_ok / n, 4),
            "exact_ok": exact_ok,
            "color_ok": color_ok,
            "shape_ok": shape_ok,
            "avg_seconds": round(total_sec / n, 3),
            "usage": summarize(calls),
            "records": records,
        }
        results[label] = summary
        print(
            f"==> [mobile/{label}] exact={exact_ok}/{n} ({summary['exact_acc']*100:.1f}%) "
            f"color={color_ok}/{n} shape={shape_ok}/{n} avg={summary['avg_seconds']:.2f}s "
            f"tokens={summary['usage'].get('total_tokens')}",
            flush=True,
        )
    return results


def _dex_summary(frame: dict) -> dict:
    return {
        "scene_id": frame["scene_id"],
        "scene_name": frame.get("scene_name"),
        "instruction": frame.get("instruction"),
        "target_label": frame.get("target_label"),
        "task_status": frame["task_status"],
        "phase": frame["phase"],
        "active_arm": frame.get("active_arm"),
        "ee_cm": {
            side: [round(v * 100.0, 1) for v in frame["ee"][side]]
            for side in ("left", "right")
        },
        "ee_rpy_deg": frame.get("ee_rpy_deg"),
        "basket_cm": (
            [round(v * 100.0, 1) for v in frame["basket_pos"]]
            if frame.get("basket_pos")
            else None
        ),
        "hand": frame["hand"],
        "tactile": frame["tactile"],
        "lift_cm": frame.get("lift_cm", 0.0),
        "lift_goal_cm": frame.get("lift_goal_cm", 6.0),
        "held": frame["held"],
        "held_by": frame.get("held_by"),
        "lifted": frame["lifted"],
        "in_basket": frame.get("in_basket", False),
        "message": frame["message"],
        "count": frame["count"],
        "hint": frame.get("instruction", ""),
    }


def eval_dexterous(out_dir: Path, scene_id: int, max_steps: int, thinking_modes: list[bool]) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    model = build_dex_model()
    results = {}
    for thinking in thinking_modes:
        label = f"camera_thinking_{str(thinking).lower()}"
        run_dir = out_dir / f"dex_s{scene_id}_{label}"
        run_dir.mkdir(parents=True, exist_ok=True)
        os.environ["RUA_PROFILE"] = "vllm"
        os.environ["VLLM_ENABLE_THINKING"] = "true" if thinking else "false"
        session = DexSession(model, scene_id=scene_id)
        for _ in range(50):
            if session.state()["ready"]:
                break
            session.tick()
        history = []
        calls = []
        steps_log = []
        min_xy_cm = 999.0
        ever_held = False
        ever_lifted = False
        total_infer = 0.0

        with mujoco.Renderer(model, height=480, width=640) as renderer:
            for step in range(1, max_steps + 1):
                frame = session.state()
                if frame["task_status"] in ("Success", "Failed", "Collision"):
                    break
                img_b64 = render_dexterous_camera_png(renderer, session.data)
                if step in (1, 5, 10, 15, 20, max_steps):
                    (run_dir / f"step_{step:02d}.png").write_bytes(base64.b64decode(img_b64))
                obs = {
                    "image": img_b64,
                    "obs_mode": "camera",
                    "state": _dex_summary(frame),
                    "history": list(history),
                }
                step_calls = []
                t0 = time.monotonic()
                decision = dex_relay.decide(obs, step_calls)
                dt = time.monotonic() - t0
                total_infer += dt
                calls.extend(step_calls)

                session.command(
                    action=decision["action"],
                    fine=decision["fine"],
                    arm=decision["arm"],
                    expected_id=frame["command_id"],
                )
                for _ in range(400):
                    session.tick()
                    st = session.state()
                    if st["ready"] or st["task_status"] in ("Success", "Failed", "Collision"):
                        break

                after = session.state()
                target_pos = session.data.geom(session.task.target).xpos
                ee_pos = np.array(after["ee"][decision["arm"]])
                xy_cm = float(np.linalg.norm(ee_pos[:2] - target_pos[:2]) * 100.0)
                min_xy_cm = min(min_xy_cm, xy_cm)
                ever_held = ever_held or bool(after["held"])
                ever_lifted = ever_lifted or bool(after["lifted"])
                entry = {
                    "step": step,
                    "arm": decision["arm"],
                    "action": decision["action"],
                    "fine": decision["fine"],
                    "xy_err_cm": round(xy_cm, 1),
                    "ee_cm": [round(v * 100.0, 1) for v in ee_pos],
                    "held": after["held"],
                    "lifted": after["lifted"],
                    "in_basket": after["in_basket"],
                    "lift_cm": after["lift_cm"],
                    "status": after["task_status"],
                    "seconds": round(dt, 2),
                }
                steps_log.append(entry)
                history.append({
                    "step": step,
                    "arm": decision["arm"],
                    "action": decision["action"],
                    "fine": decision["fine"],
                    "status": after["task_status"],
                    "phase": after["phase"],
                    "held": after["held"],
                    "lift_cm": after["lift_cm"],
                })
                print(
                    f"[dex/{label}] #{step:02d} {decision['arm']:5s} {decision['action']:10s} "
                    f"fine={str(decision['fine']):5s} xy_err={xy_cm:4.1f}cm "
                    f"ee={entry['ee_cm']} held={after['held']} lift={after['lift_cm']}cm ({dt:.2f}s)",
                    flush=True,
                )
                if after["task_status"] in ("Success", "Failed", "Collision"):
                    (run_dir / f"final_step_{step:02d}.png").write_bytes(
                        base64.b64decode(render_dexterous_camera_png(renderer, session.data))
                    )
                    break

        final_state = session.state()
        status = (
            final_state["task_status"]
            if final_state["task_status"] in ("Success", "Failed", "Collision")
            else "StepLimit"
        )
        summary = {
            "scene_id": scene_id,
            "status": status,
            "steps": len(steps_log),
            "ever_held": ever_held,
            "ever_lifted": ever_lifted,
            "in_basket": final_state["in_basket"],
            "min_xy_err_cm": round(min_xy_cm, 1),
            "total_infer_seconds": round(total_infer, 2),
            "avg_infer_seconds": round(total_infer / max(1, len(steps_log)), 2),
            "usage": summarize(calls),
            "trace": steps_log,
        }
        results[label] = summary
        print(
            f"==> [dex/{label}] status={status} steps={len(steps_log)} "
            f"ever_held={ever_held} ever_lifted={ever_lifted} min_xy_err={min_xy_cm:.1f}cm "
            f"avg={summary['avg_infer_seconds']:.2f}s/step tokens={summary['usage'].get('total_tokens')}",
            flush=True,
        )
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mobile", action="store_true", help="Run mobile S0 odd-color recognition benchmark")
    parser.add_argument("--dexterous", action="store_true", help="Run dexterous hand closed-loop rollout")
    parser.add_argument("--seeds", type=int, nargs="+", default=[18, 1])
    parser.add_argument("--dex-scene", type=int, default=1)
    parser.add_argument("--dex-steps", type=int, default=25)
    parser.add_argument("--out", type=Path, default=Path("output/exp_camera_thinking"))
    args = parser.parse_args()
    if not args.mobile and not args.dexterous:
        args.mobile = args.dexterous = True

    report = {}
    if args.mobile:
        report["mobile"] = eval_mobile(args.out, args.seeds, [False, True])
    if args.dexterous:
        report["dexterous"] = eval_dexterous(args.out, args.dex_scene, args.dex_steps, [False, True])
    args.out.mkdir(parents=True, exist_ok=True)
    report_path = args.out / "report.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Saved report -> {report_path}", flush=True)


if __name__ == "__main__":
    main()
