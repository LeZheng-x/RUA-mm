"""End-to-end dexterous visual servo. Public inference only accepts RGB and semantic goal."""

import numpy as np
import torch
from torch import nn

from rl.dexterous.skill import (
    ARMS,
    COLOR_NAMES,
    CONTRACT,
    HEIGHT,
    SHAPES,
    VIEWS,
    WIDTH,
    DexterousGoal,
)


def conv(in_channels, out_channels, stride=2):
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, 3, stride, padding=1, bias=False),
        nn.BatchNorm2d(out_channels),
        nn.SiLU(),
    )


class DexterousGraspPolicy(nn.Module):
    """RGB-only CNN + FiLM(arm, color, shape) + GRU -> [vx, vy, vz, closure]."""

    def __init__(self):
        super().__init__()
        self.arm_emb = nn.Embedding(len(ARMS), 8)
        self.color_emb = nn.Embedding(len(COLOR_NAMES), 8)
        self.shape_emb = nn.Embedding(len(SHAPES), 4)
        goal_dim = 20

        self.encoder = nn.Sequential(conv(3, 16), conv(16, 32), conv(32, 48))
        self.condition = nn.Linear(goal_dim, 96)
        self.fusion = nn.Sequential(conv(48, 48, 1), conv(48, 64), nn.Conv2d(64, 16, 1))
        self.visual = nn.Sequential(
            nn.Linear(len(VIEWS) * 16 * (HEIGHT // 16) * (WIDTH // 16), 192),
            nn.LayerNorm(192),
            nn.SiLU(),
        )
        self.memory = nn.GRU(192 + goal_dim, 160, batch_first=True)
        self.control = nn.Sequential(nn.Linear(160, 64), nn.SiLU(), nn.Linear(64, 4))

    def forward(self, rgb, tokens, hidden=None):
        """B×T×view×H×W×RGB, B×3(arm,color,shape) -> B×T×4 ([vx,vy,vz,closure])."""
        batch, steps = rgb.shape[:2]
        goal = torch.cat(
            [
                self.arm_emb(tokens[:, 0]),
                self.color_emb(tokens[:, 1]),
                self.shape_emb(tokens[:, 2]),
            ],
            dim=-1,
        )
        image = rgb.reshape(-1, HEIGHT, WIDTH, 3).permute(0, 3, 1, 2).float() / 255.0
        features = self.encoder(image)
        gain, bias = self.condition(goal).chunk(2, dim=1)
        features = features.reshape(batch, -1, *features.shape[1:])
        features = features * (1.0 + gain[:, None, :, None, None]) + bias[:, None, :, None, None]
        fused = self.fusion(features.flatten(0, 1))
        z = self.visual(fused.reshape(batch, steps, -1))
        memory, hidden = self.memory(
            torch.cat((z, goal[:, None].expand(-1, steps, -1)), dim=-1), hidden
        )
        raw = self.control(memory)
        return torch.cat([raw[..., :3].tanh(), raw[..., 3:].sigmoid()], dim=-1), hidden

    def start(self, goal: DexterousGoal):
        """Create independent visual history for a new dexterous pick-and-place episode."""
        if self.training:
            raise RuntimeError("use eval() before starting a dexterous grasp")
        device = next(self.parameters()).device
        tokens = torch.tensor([goal.tokens], device=device, dtype=torch.long)
        hidden = None

        @torch.inference_mode()
        def act(rgb, target_goal: DexterousGoal):
            nonlocal hidden
            if target_goal != goal:
                raise ValueError("start a fresh visual history for each goal")
            if rgb.shape != (len(VIEWS), HEIGHT, WIDTH, 3) or rgb.dtype != np.uint8:
                raise ValueError(f"expected uint8 RGB pair of shape {(len(VIEWS), HEIGHT, WIDTH, 3)}")
            frames = torch.as_tensor(rgb, device=device)[None, None]
            output, hidden = self(frames, tokens, hidden)
            return output[0, 0].cpu().numpy()

        return act

    @classmethod
    def load(cls, path):
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        if checkpoint.get("contract") != CONTRACT:
            raise ValueError(
                "incompatible dexterous S0 policy, train one with train_dexterous.py"
            )
        policy = cls()
        policy.load_state_dict(checkpoint["weights"])
        return policy.eval()

    def save(self, path):
        torch.save({"contract": CONTRACT, "weights": self.state_dict()}, path)
