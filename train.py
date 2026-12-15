"""Train or evaluate the GeoPT Gaussian student with mjlab."""

import argparse
import json
import time
from dataclasses import asdict
from pathlib import Path

import torch
import warp as wp

from rl.environment import Config, WholeBody
from rl.policy import Policy
from rl.ppo import collect, update
from rl.scenes import LAYOUTS


def arguments():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--task", required=True, choices=["tracking", "navigation"])
    p.add_argument("--scene", choices=["mixed", *LAYOUTS], default="mixed")
    p.add_argument("--target", help="NPZ containing base[T,3] and eef[T,7] in world frame")
    p.add_argument("--envs", type=int, default=4)
    p.add_argument("--chunk", type=int, default=50)
    p.add_argument("--execute", type=int, help="Prefix length, default full chunk, multiple of 5")
    p.add_argument("--stride", type=int, default=8, help="Sample every Nth MID-360 ray")
    p.add_argument("--updates", type=int, default=1)
    p.add_argument("--rollout", type=int, default=4)
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-5)
    p.add_argument("--out", type=Path)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--seed", type=int, default=42)
    init = p.add_mutually_exclusive_group()
    init.add_argument("--student", type=Path, help="PIDD Gaussian state_dict")
    init.add_argument("--resume", type=Path)
    init.add_argument("--evaluate", type=Path, help="GeoPT checkpoint for deterministic evaluation")
    p.add_argument("--smoke", action="store_true", help="One short gradient check without saving")
    args = p.parse_args()
    if args.smoke:
        if args.evaluate:
            p.error("--smoke and --evaluate are exclusive")
        args.updates, args.rollout, args.envs = 1, 2, 4
        args.execute = 5
    if min(args.updates, args.rollout, args.epochs, args.batch) < 1 or args.lr <= 0:
        p.error("positive counts and learning rate required")
    if args.envs * args.rollout < 2 and not args.evaluate:
        p.error("PPO needs at least two samples")
    return args


@torch.no_grad()
def evaluate(env, net):
    # Report the first episode of each parallel world exactly once.
    active = torch.ones_like(env.ticks, dtype=torch.bool)
    wins = hits = 0
    errors = torch.zeros(4, device=env.cfg.device)
    count = 0
    for _ in range(0, env.horizon, env.cfg.execute):
        dist, _ = net(*env.observe())
        _, _, _, info = env.step(dist.mean)
        wins += (active & info["success"]).sum().item()
        hits += (active & info["collision"]).sum().item()
        errors += info["errors"][active].sum(0)
        count += active.sum()
        active &= ~info["done"]
        if not active.any():
            break
    print(
        json.dumps(
            {
                "episodes": len(active),
                "successes": wins,
                "collisions": hits,
                "mean_errors_xy_yaw_xyz_angle": (errors / count).tolist(),
            }
        )
    )


def main():
    args = arguments()
    torch.manual_seed(args.seed)
    wp.config.quiet = True
    cfg = Config(
        task=args.task,
        num_envs=args.envs,
        device=args.device,
        scene=args.scene,
        target=args.target,
        stride=args.stride,
        chunk=args.chunk,
        execute=args.chunk if args.execute is None else args.execute,
    )
    net = Policy(cfg.chunk).to(cfg.device)
    opt = torch.optim.Adam(net.parameters(), lr=args.lr)
    start = 0
    if args.student:
        net.import_student(args.student)
    if args.resume or args.evaluate:
        ckpt = torch.load(args.resume or args.evaluate, map_location="cpu", weights_only=True)
        if ckpt["config"]["task"] != args.task:
            raise ValueError("checkpoint and task differ")
        net.load_state_dict(ckpt["policy"])
        if args.resume:
            opt.load_state_dict(ckpt["optimizer"])
            start = ckpt["update"]
    env = WholeBody(cfg)
    print(asdict(cfg), flush=True)
    if args.evaluate:
        return evaluate(env, net)
    out = args.out or Path("runs") / args.task / time.strftime("%Y%m%d-%H%M%S")
    if not args.smoke:
        out.mkdir(parents=True, exist_ok=True)
    for k in range(start + 1, start + args.updates + 1):
        batch, stats = collect(env, net, args.rollout)
        if args.smoke:
            before = net.student.gaussian_action_net.mean_head.weight.detach().clone()
        policy, value, kl = update(net, opt, batch, args.epochs, args.batch)
        stats.update(update=k, policy_loss=policy, value_loss=value, kl=kl)
        print(json.dumps(stats, allow_nan=False), flush=True)
        if args.smoke:
            assert not torch.equal(before, net.student.gaussian_action_net.mean_head.weight)
            assert net.student.obs_encoder.token_proj.weight.grad.norm() > 0
            print("PPO smoke passed")
            continue
        with (out / "metrics.jsonl").open("a") as f:
            print(json.dumps(stats), file=f)
        if k % 10 == 0 or k == start + args.updates:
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
            print(out / "latest.pt")


if __name__ == "__main__":
    main()
