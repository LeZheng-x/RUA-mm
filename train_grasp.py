#!/usr/bin/env -S uv run --project rl --locked python
"""Train a continuous RGB-to-action grasp policy by trajectory imitation."""

import argparse
import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path

if sys.platform.startswith("linux"):
    os.environ.setdefault("MUJOCO_GL", "egl")

import numpy as np
import torch

from rl.grasp.demos import collect
from rl.grasp.evaluation import evaluate
from rl.grasp.policy import GraspPolicy
from rl.grasp.skill import CONTRACT


def train(policy, demos, args, out):
    starts = demos["starts"]
    lengths = np.diff(np.r_[starts, len(demos["actions"])])
    print(f"Training on {len(starts)} grasps, {lengths.sum()} RGB pairs", flush=True)
    frames, actions, tokens, missing = [
        torch.as_tensor(demos[k], device=args.device)
        for k in ("rgb", "actions", "tokens", "missing")
    ]
    rest = actions.new_tensor([0, 0, 0, 1])
    policy.train().to(args.device)
    optimizer = torch.optim.AdamW(policy.parameters(), lr=0.002, weight_decay=0.001)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs, eta_min=0.0001)
    rng = np.random.default_rng(args.seed)
    for epoch in range(1, args.epochs + 1):
        losses = []
        order = rng.permutation(len(starts))
        for begin in range(0, len(order), args.batch):
            batch = order[begin : begin + args.batch]
            time_index = np.arange(max(lengths[batch]))
            valid = time_index < lengths[batch, None]
            ids = starts[batch, None] + np.minimum(time_index, lengths[batch, None] - 1)
            ids = torch.as_tensor(ids, device=args.device)
            mask = torch.as_tensor(valid, device=args.device)
            labels = actions[ids]
            # A stationary episode for a missing target. Mix these into
            # the same batch as positive trajectories for normalization.
            negatives = missing[batch[:2], epoch % 3]
            rgb_ids = torch.cat([ids, ids[:2, :1].expand(-1, ids.shape[1])])
            commands = torch.cat([tokens[ids[:, 0]], negatives])
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=args.device == "cuda"):
                output, _ = policy(frames[rgb_ids], commands)
            pred, hold = output[: len(batch)], output[len(batch) :]
            error = (pred.float() - labels).square()
            # Weight the ambiguous approach, when the same scene is paired
            # with three different commands and the goal determines direction.
            loss = (
                error[mask].mean()
                + error[:, :6].mean()
                + 0.25 * (hold.float() - rest).square().mean()
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
            optimizer.step()
            losses.append(loss.detach())
        schedule.step()
        row = {"epoch": epoch, "loss": torch.stack(losses).mean().item()}
        with (out / "train.jsonl").open("a") as f:
            print(json.dumps(row), file=f)
        if epoch == 1 or epoch % 5 == 0 or epoch == args.epochs:
            print(row, flush=True)
            policy.save(out / "servo.pt")
    policy.cpu().eval()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, help="only evaluate a saved servo")
    parser.add_argument("--dataset", type=Path, help="cache or reuse demonstrated trajectories")
    parser.add_argument(
        "--recovery",
        action="store_true",
        help="compare replay and visual feedback under perturbation",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--scenes", type=int, default=192)
    parser.add_argument("--epochs", type=int, default=75)
    parser.add_argument("--batch", type=int, default=12)
    parser.add_argument("--eval-scenes", type=int, default=10)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    if any(n < 2 or n % 2 for n in (args.scenes, args.eval_scenes)):
        parser.error("scene counts must be positive even numbers")
    if args.epochs < 1 or args.batch < 1:
        parser.error("epochs and batch must be positive")
    if args.dataset and args.dataset.suffix != ".npz":
        parser.error("--dataset must be a .npz file")
    start = time.monotonic()
    out = Path("runs/grasp") / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    out.mkdir(parents=True)
    print(out, flush=True)
    (out / "config.json").write_text(
        json.dumps({**vars(args), "contract": CONTRACT}, default=str, indent=2) + "\n"
    )
    torch.set_num_threads(3)
    torch.manual_seed(args.seed)
    if args.checkpoint:
        policy = GraspPolicy.load(args.checkpoint)
    else:
        if args.dataset and args.dataset.exists():
            with np.load(args.dataset, allow_pickle=False) as data:
                if "contract" not in data or json.loads(str(data["contract"])) != CONTRACT:
                    parser.error("incompatible demonstration cache, supply a new .npz path")
                if (int(data["seed"]), int(data["scenes"])) != (args.seed, args.scenes):
                    parser.error("cached --seed/--scenes differ, supply a new .npz path")
                dataset = dict(data)
        else:
            dataset = collect(args.scenes, args.seed)
            if args.dataset:
                args.dataset.parent.mkdir(parents=True, exist_ok=True)
                np.savez(
                    args.dataset,
                    **dataset,
                    contract=json.dumps(CONTRACT),
                    seed=args.seed,
                    scenes=args.scenes,
                )
        policy = GraspPolicy()
        train(policy, dataset, args, out)
    evaluate(policy, args.seed + 1, args.eval_scenes, out, args.recovery)
    print(f"Finished in {time.monotonic() - start:.1f}s")


if __name__ == "__main__":
    main()
