#!/usr/bin/env -S uv run --project rl --locked python
"""Train a continuous RGB-to-action dexterous pick-and-place S0 policy by trajectory imitation."""

import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import sys
import time

if sys.platform.startswith("linux"):
    os.environ.setdefault("MUJOCO_GL", "egl")

import numpy as np
import torch

from rl.dexterous.demos import collect
from rl.dexterous.evaluation import evaluate
from rl.dexterous.policy import DexterousGraspPolicy
from rl.dexterous.skill import CONTRACT


def train(policy: DexterousGraspPolicy, demos: dict, args, out: Path) -> None:
    starts = demos["starts"]
    lengths = np.diff(np.r_[starts, len(demos["actions"])])
    print(f"Training on {len(starts)} dexterous grasps, {lengths.sum()} RGB pairs", flush=True)
    frames, actions, tokens, missing = [
        torch.as_tensor(demos[k], device=args.device)
        for k in ("rgb", "actions", "tokens", "missing")
    ]
    # Stationary open-hand rest action [vx=0, vy=0, vz=0, closure=0] for absent targets.
    rest = actions.new_tensor([0.0, 0.0, 0.0, 0.0])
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

            neg_n = min(2, len(batch))
            negatives = missing[batch[:neg_n], epoch % missing.shape[1]]
            rgb_ids = torch.cat([ids, ids[:neg_n, :1].expand(-1, ids.shape[1])])
            commands = torch.cat([tokens[ids[:, 0]], negatives])

            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=args.device == "cuda"):
                output, _ = policy(frames[rgb_ids], commands)
            pred, hold = output[: len(batch)], output[len(batch) :]
            error = (pred.float() - labels).square()
            loss = (
                error[mask].mean()
                + error[:, :8].mean()
                + 0.25 * (hold.float() - rest).square().mean()
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
            optimizer.step()
            losses.append(loss.detach())
        schedule.step()
        row = {"epoch": epoch, "loss": torch.stack(losses).mean().item()}
        with (out / "train.jsonl").open("a", encoding="utf-8") as f:
            print(json.dumps(row), file=f)
        if epoch == 1 or epoch % 5 == 0 or epoch == args.epochs:
            print(row, flush=True)
            policy.save(out / "servo.pt")
    policy.cpu().eval()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, help="only evaluate a saved dexterous S0")
    parser.add_argument("--dataset", type=Path, help="cache or reuse demonstrated trajectories (.npz)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--episodes", type=int, default=240)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--batch", type=int, default=12)
    parser.add_argument("--eval-scenes", type=int, default=20)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    if args.episodes < 2 or args.eval_scenes < 2:
        parser.error("episode and eval scene counts must be >= 2")
    if args.epochs < 1 or args.batch < 1:
        parser.error("epochs and batch must be positive")
    if args.dataset and args.dataset.suffix != ".npz":
        parser.error("--dataset must be a .npz file")

    start = time.monotonic()
    out = Path("runs/dexterous_grasp") / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    out.mkdir(parents=True)
    print(out, flush=True)
    (out / "config.json").write_text(
        json.dumps({**vars(args), "contract": CONTRACT}, default=str, indent=2) + "\n",
        encoding="utf-8",
    )
    torch.set_num_threads(4)
    torch.manual_seed(args.seed)

    if args.checkpoint:
        policy = DexterousGraspPolicy.load(args.checkpoint)
    else:
        if args.dataset and args.dataset.exists():
            with np.load(args.dataset, allow_pickle=False) as data:
                if "contract" not in data or json.loads(str(data["contract"])) != CONTRACT:
                    parser.error("incompatible demonstration cache, supply a new .npz path")
                if (int(data["seed"]), int(data["episodes"])) != (args.seed, args.episodes):
                    parser.error("cached --seed/--episodes differ, supply a new .npz path")
                dataset = dict(data)
        else:
            dataset = collect(args.episodes, args.seed, workers=args.workers)
            if args.dataset:
                args.dataset.parent.mkdir(parents=True, exist_ok=True)
                np.savez(
                    args.dataset,
                    **dataset,
                    contract=json.dumps(CONTRACT),
                    seed=args.seed,
                    episodes=args.episodes,
                )
        policy = DexterousGraspPolicy()
        train(policy, dataset, args, out)
    evaluate(policy, args.seed + 1, args.eval_scenes, out)
    print(f"Finished in {time.monotonic() - start:.1f}s", flush=True)


if __name__ == "__main__":
    main()
