"""Load a single YAML run specification, with compatibility for the original CLI."""

import argparse
import math
from dataclasses import asdict, dataclass, fields
from pathlib import Path

import yaml

from rl.environment import Config
from rl.sampling import Sampling


@dataclass
class Run:
    task: str
    scene: str = "mixed"
    target: str | None = None
    envs: int = 4
    chunk: int = 50
    execute: int | None = None
    stride: int = 8
    updates: int = 1
    rollout: int = 4
    epochs: int = 2
    batch: int = 32
    lr: float = 1e-5
    gamma: float = 0.998
    out: str | None = None
    device: str = "cuda:0"
    seed: int = 42
    eval_seed: int = 104729
    sampling: dict | None = None
    student: str | None = None
    ckpt_path: str | None = None
    resume: str | None = None
    evaluate: str | None = None
    smoke: bool = False
    tensorboard: bool = True
    save_interval: int = 10
    eval_interval: int = 0
    eval_envs: int | None = None
    video: bool = False
    video_interval: int | None = None
    video_env: int | None = 0
    eef_rot_tol: float = 0.25
    video_fps: int = 10

    def __post_init__(self):
        for field in fields(self):
            v = getattr(self, field.name)
            if v is None and field.default is None:
                continue
            if field.type is float and type(v) in (int, float) and math.isfinite(v):
                continue
            if not isinstance(v, field.type) or (isinstance(v, bool) and field.type is not bool):
                raise ValueError(f"invalid {field.name}={v!r}, expected {field.type}")
            if isinstance(v, str) and not v.strip():
                raise ValueError(f"{field.name} cannot be empty")
        if self.seed < 0 or self.eval_seed < 0:
            raise ValueError("seeds must be non-negative")
        if self.sampling is not None:
            self.sampling = asdict(Sampling(**self.sampling))
            if not self.target and self.seed == self.eval_seed:
                raise ValueError("use different training and evaluation seeds")
        if sum(bool(v) for v in (self.student, self.ckpt_path, self.resume, self.evaluate)) > 1:
            raise ValueError("choose only one of student, ckpt_path, resume and evaluate")
        if self.smoke:
            if self.evaluate:
                raise ValueError("smoke and evaluate are exclusive")
            self.updates, self.rollout, self.envs, self.execute = 1, 2, 4, 5
            if self.sampling:
                self.sampling["paths_per_scene"] = min(self.sampling["paths_per_scene"], 4)
        if self.execute is None:
            self.execute = self.chunk
        if self.eval_envs is None:
            self.eval_envs = self.envs
        if (
            min(
                self.updates,
                self.rollout,
                self.epochs,
                self.batch,
                self.save_interval,
                self.eval_envs,
            )
            < 1
        ):
            raise ValueError("training counts, save_interval and eval_envs must be positive")
        if not self.lr > 0 or not 0 < self.gamma <= 1 or self.eval_interval < 0:
            raise ValueError("check lr, gamma and eval_interval")
        if self.envs * self.rollout < 2 and not self.evaluate:
            raise ValueError("PPO needs at least two samples")
        if self.video_interval is not None and (
            self.video_interval < 1 or (self.eval_interval and self.video_interval % self.eval_interval)
        ):
            raise ValueError("video_interval must be a positive multiple of eval_interval")
        if self.video and self.video_env is not None and not 0 <= self.video_env < self.eval_envs:
            raise ValueError("video_env must be in [0, eval_envs)")
        if self.video_fps not in (1, 2, 5, 10, 25, 50):
            raise ValueError("video_fps must divide the 50 Hz control rate")
        self.environment()

    def video_index(self, step):
        """Called on evaluation steps, including standalone evaluation."""
        if not self.video or (not self.evaluate and self.video_interval and step % self.video_interval):
            return None
        if self.video_env is not None:
            return self.video_env
        interval = self.video_interval or self.eval_interval or 1
        return max(0, step // interval - 1) % self.eval_envs

    def environment(self, evaluation=False):
        return Config(
            task=self.task,
            num_envs=self.eval_envs if evaluation else self.envs,
            device=self.device,
            scene="mixed" if self.target and self.scene == "field" else self.scene,
            target=self.target,
            stride=self.stride,
            chunk=self.chunk,
            execute=self.execute,
            gamma=self.gamma,
            eef_rot_tol=self.eef_rot_tol,
            seed=self.eval_seed if evaluation else self.seed,
            sampling=Sampling(**self.sampling)
            if self.sampling is not None and not self.target
            else None,
        )

    def yaml(self):
        return yaml.safe_dump(asdict(self), sort_keys=False, allow_unicode=True)


def arguments(argv=None):
    p = argparse.ArgumentParser(
        description="GeoPT PPO. Example: python train.py -- configs/navigation.yaml"
    )
    p.add_argument("config", nargs="?", type=Path, help="YAML run settings")
    for field in fields(Run):
        if field.name == "sampling":
            continue  # nested mapping is supplied through YAML
        name = "--" + field.name.replace("_", "-")
        if field.type is bool:
            p.add_argument(name, action=argparse.BooleanOptionalAction, default=argparse.SUPPRESS)
        else:
            kind = int if field.type in (int, int | None) else float if field.type is float else str
            p.add_argument(name, type=kind, default=argparse.SUPPRESS)
    values = vars(p.parse_args(argv))
    path = values.pop("config")
    try:
        cfg = {}
        if path:
            cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
            if not isinstance(cfg, dict):
                raise ValueError("expected a YAML mapping of run settings")
            unknown = cfg.keys() - {f.name for f in fields(Run)}
            if unknown:
                raise ValueError(f"unknown YAML keys: {unknown}")
        cfg.update(values)
        if not cfg.get("task"):
            raise ValueError("provide a YAML file or --task")
        return Run(**cfg)
    except (ValueError, TypeError, OSError, yaml.YAMLError) as exc:
        p.error(str(exc))
