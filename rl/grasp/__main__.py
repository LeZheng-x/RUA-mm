"""Replay a continuous visual servo with its two live inputs and normalized commands."""

import argparse
import os
import sys
from datetime import datetime
from pathlib import Path

if sys.platform.startswith("linux"):
    os.environ.setdefault("MUJOCO_GL", "egl")

import imageio_ffmpeg
import mujoco
import numpy as np
import torch
from PIL import Image, ImageDraw

from rl.grasp.policy import GraspPolicy
from rl.grasp.simulation import Table, rollout, sample_layout
from rl.grasp.skill import COLORS, SHAPES, Target
from rl.video import font


def record(table, layout, policy, goals, path):
    view = mujoco.MjvCamera()
    view.distance, view.azimuth, view.elevation = 0.87, 153, -27
    view.lookat[:] = [2.58, 0, 0.645]
    small, bold = font(17), font(25, bold=True)
    writer = imageio_ffmpeg.write_frames(str(path), (1184, 600), fps=25, macro_block_size=8)
    panel = Image.new("RGB", (1184, 600), "#10202d")
    draw = ImageDraw.Draw(panel)
    tick = 0

    def frame(data, rgb, action):
        nonlocal tick
        tick += 1
        if tick % 2 == 0:
            return
        renderer.update_scene(data, camera=view)
        panel.paste(Image.fromarray(renderer.render()))
        for y, image in zip((100, 307), rgb, strict=True):
            panel.paste(Image.fromarray(image).resize((240, 180)), (872, y))
        draw.rectangle((810, 495, 1183, 599), fill="#10202d")
        for i, (name, value) in enumerate(zip(("vx", "vy", "vz", "open"), action, strict=True)):
            x = 830 + i * 90
            draw.text((x, 499), name, "#a2bccb", font=small)
            draw.text((x, 522), f"{value:+.2f}", "#ffe782", font=small)
        writer.send(panel.tobytes())

    writer.send(None)
    try:
        with (
            table.renderer() as inputs,
            mujoco.Renderer(table.model, height=600, width=800) as renderer,
        ):
            for n, goal in enumerate(goals, 1):
                tick = 0
                table.reset(layout)
                draw.rectangle((800, 0, 1183, 599), fill="#10202d")
                draw.text(
                    (824, 12), f"S0    /    {n} of {len(goals)}   ·   10 Hz", "#76e0bc", font=small
                )
                draw.text((824, 37), f"{goal.color} {goal.shape}", "white", font=bold)
                draw.text((872, 76), "Overhead RGB", "#a2bccb", font=small)
                draw.text((872, 284), "Front RGB", "#a2bccb", font=small)
                index = layout.targets.index(goal) if goal in layout.targets else None
                result = rollout(table, inputs, index, goal, policy.start(goal), frame=frame)
                print(f"{goal.color} {goal.shape} -> {result}")
                color = "#76e0bc" if result == "success" else "#ff9f88"
                draw.text((824, 552), result.upper(), color, font=bold)
                for _ in range(16):
                    writer.send(panel.tobytes())
    finally:
        writer.close()
    if not path.is_file() or not path.stat().st_size:
        raise RuntimeError("Video encoder failed to write frames")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, help="defaults to the latest runs/grasp policy")
    parser.add_argument("--seed", type=int, default=43)
    parser.add_argument("--color", choices=COLORS)
    parser.add_argument("--shape", choices=SHAPES)
    args = parser.parse_args()
    if bool(args.color) != bool(args.shape):
        parser.error("provide both --color and --shape, or omit both to try all three targets")
    checkpoint = args.checkpoint or max(Path("runs/grasp").glob("*/servo.pt"), default=None)
    if not checkpoint:
        parser.error("train a policy with train_grasp.py first")
    torch.set_num_threads(2)
    policy = GraspPolicy.load(checkpoint)
    table = Table(SHAPES[(args.seed + 1) % 2])
    layout = sample_layout(np.random.default_rng(args.seed), table.shape)
    goals = [Target(args.color, args.shape)] if args.color else layout.targets
    out = Path("output/grasp") / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    out.mkdir(parents=True)
    print(f"Policy {checkpoint}")
    print("Table contains " + ", ".join(f"{g.color} {g.shape}" for g in layout.targets))
    record(table, layout, policy, goals, out / "grasp.mp4")
    print(out / "grasp.mp4")


if __name__ == "__main__":
    main()
