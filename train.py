#!/usr/bin/env -S uv run --project rl --locked python
"""Train or evaluate the GeoPT Gaussian student with mjlab."""

import json
import os
import sys
import time
from contextlib import nullcontext
from dataclasses import asdict, replace
from datetime import datetime
from pathlib import Path

if sys.platform.startswith("linux"):
    os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("MJLAB_WARP_QUIET", "1")

import torch
import warp as wp
from torch.utils.tensorboard import SummaryWriter

from rl.environment import WholeBody
from rl.policy import Policy
from rl.ppo import collect, update
from rl.settings import arguments
from rl.video import record


def log(out, writer, section, step, stats):
    row = json.dumps(dict(update=step, **stats), allow_nan=False)
    print(section, row, flush=True)
    filename = "metrics.jsonl" if section == "train" else "eval.jsonl"
    with (out / filename).open("a", encoding="utf-8") as f:
        print(row, file=f)
    if writer:
        for key, value in stats.items():
            if isinstance(value, (float, int)):
                writer.add_scalar(f"{section}/{key}", value, step)
        writer.flush()


@torch.no_grad()
def evaluate(env, net, args, out, writer, step):
    # Replay the same initial layouts and scan phase at each checkpoint.
    env.reset(env.ids, initial=True)
    env.lidar.pattern.start = 0
    env.image = env.lidar.scan(env.sim)
    layouts = env.layout.clone()
    active = torch.ones_like(env.ticks, dtype=torch.bool)
    wins = torch.zeros_like(active)
    hits = torch.zeros_like(active)
    errors = torch.zeros(4, device=env.cfg.device)
    count = 0
    index = args.video_index(step)
    path = out / "videos" / f"{args.task}_{step:06d}_env{index}.mp4"
    context = (
        record(env, replace(args, video_env=index), step, path)
        if index is not None else nullcontext()
    )
    with context as movie:
        for _ in range(0, env.horizon, env.cfg.execute):
            dist, _ = net(*env.observe())
            _, _, _, info = env.step(dist.mean, on_tick=movie.tick if movie else None)
            wins |= active & info["success"]
            hits |= active & info["collision"]
            errors += info["errors"][active].sum(0)
            count += active.sum()
            active &= ~info["done"]
            if not active.any():
                break
    stats = {
        "episodes": len(active),
        "successes": wins.sum().item(),
        "collisions": hits.sum().item(),
        "success_rate": wins.float().mean().item(),
        "collision_rate": hits.float().mean().item(),
    }
    stats.update(
        dict(zip(("base_m", "yaw_rad", "eef_m", "eef_rad"), (errors / count).tolist(), strict=True))
    )
    for i, name in enumerate(env.layout_names):
        mask = layouts == i
        if mask.any():
            stats[f"{name}/success_rate"] = wins[mask].float().mean().item()
            stats[f"{name}/collision_rate"] = hits[mask].float().mean().item()
    if movie:
        stats.update(video=str(path), video_frames=movie.frames, video_scene=movie.scene)
        if writer:
            writer.add_image("eval/rollout_start", movie.preview, step, dataformats="HWC")
    log(out, writer, "eval", step, stats)


def train(args, net, opt, start, out, writer):
    cfg = args.environment()
    env = WholeBody(cfg)
    if start:
        # Resume from new episodes, without replaying the initial rollout.
        env.rng.manual_seed(cfg.seed + start)
        torch.manual_seed(cfg.seed + start)
        env.reset(env.ids)
        env.image = env.lidar.scan(env.sim)
    evaluation = None
    for k in range(start + 1, start + args.updates + 1):
        begin = time.perf_counter()
        batch, stats = collect(env, net, args.rollout)
        if args.smoke:
            before = net.student.gaussian_action_net.mean_head.weight.detach().clone()
        stats.update(update(net, opt, batch, args.epochs, args.batch))
        stats["lr"] = opt.param_groups[0]["lr"]
        stats["control_steps_per_s"] = stats["control_steps"] / (time.perf_counter() - begin)
        if cfg.device.startswith("cuda"):
            stats["torch_memory_mib"] = torch.cuda.memory_allocated(cfg.device) / 2**20
        if args.smoke:
            assert not torch.equal(before, net.student.gaussian_action_net.mean_head.weight)
            assert net.student.obs_encoder.token_proj.weight.grad.norm() > 0
            print("PPO smoke passed", stats)
            continue
        log(out, writer, "train", k, stats)
        final = k == start + args.updates
        if k % args.save_interval == 0 or final:
            torch.save(
                {
                    "policy": net.state_dict(),
                    "optimizer": opt.state_dict(),
                    "config": asdict(cfg),
                    "update": k,
                },
                out / "pending.pt",
            )
            (out / "pending.pt").replace(out / "latest.pt")
        if args.eval_interval and (k % args.eval_interval == 0 or final):
            # Evaluation resets consume random numbers. Keep the PPO stream independent.
            devices = [torch.device(cfg.device)] if cfg.device.startswith("cuda") else []
            with torch.random.fork_rng(devices=devices):
                if evaluation is None:
                    evaluation = WholeBody(args.environment(evaluation=True))
                evaluate(evaluation, net, args, out, writer, k)


def main():
    args = arguments()
    torch.manual_seed(args.seed)
    wp.config.quiet = True
    net = Policy(args.chunk).to(args.device)
    opt = torch.optim.Adam(net.parameters(), lr=args.lr)
    start = 0
    if args.student:
        net.import_student(args.student)
    resume = args.ckpt_path or args.resume
    if resume or args.evaluate:
        ckpt = torch.load(resume or args.evaluate, map_location="cpu", weights_only=True)
        if ckpt["config"]["task"] != args.task or ckpt["config"]["chunk"] != args.chunk:
            raise ValueError("checkpoint task or chunk differs from run settings")
        net.load_state_dict(ckpt["policy"])
        start = ckpt["update"]
        if resume:
            opt.load_state_dict(ckpt["optimizer"])
        del ckpt
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    out = Path(args.out) if args.out else Path("runs") / args.task / stamp
    if not args.smoke:
        out.mkdir(parents=True, exist_ok=True)
        snapshot = out / "config.yaml"
        if snapshot.exists():
            snapshot = out / f"config-{stamp}.yaml"
        snapshot.write_text(args.yaml(), encoding="utf-8")
        print(f"Run directory: {out}", flush=True)
    tb = (
        SummaryWriter(str(out / "tensorboard"))
        if args.tensorboard and not args.smoke
        else nullcontext()
    )
    with tb as writer:
        if writer:
            writer.add_text(
                "run/config", "\n".join("    " + row for row in args.yaml().splitlines()), start
            )
        if args.evaluate:
            evaluate(WholeBody(args.environment(evaluation=True)), net, args, out, writer, start)
        else:
            train(args, net, opt, start, out, writer)


if __name__ == "__main__":
    main()
