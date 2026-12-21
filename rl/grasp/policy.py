"""End-to-end visual servo. The public inference API only accepts RGB and a goal."""

import numpy as np
import torch
from torch import nn

from rl.grasp.skill import COLORS, CONTRACT, HEIGHT, SHAPES, VIEWS, WIDTH, Target


def conv(in_channels, out_channels, stride=2):
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, 3, stride, padding=1, bias=False),
        nn.BatchNorm2d(out_channels),
        nn.SiLU(),
    )


class GraspPolicy(nn.Module):
    def __init__(self):
        super().__init__()
        self.color = nn.Embedding(len(COLORS), 8)
        self.shape = nn.Embedding(len(SHAPES), 8)
        self.encoder = nn.Sequential(conv(3, 16), conv(16, 32), conv(32, 48))
        self.condition = nn.Linear(16, 96)
        self.fusion = nn.Sequential(conv(48, 48, 1), conv(48, 64), nn.Conv2d(64, 12, 1))
        self.visual = nn.Sequential(
            nn.Linear(len(VIEWS) * 12 * (HEIGHT // 16) * (WIDTH // 16), 160),
            nn.LayerNorm(160),
            nn.SiLU(),
        )
        self.memory = nn.GRU(176, 128, batch_first=True)
        self.control = nn.Sequential(nn.Linear(128, 64), nn.SiLU(), nn.Linear(64, 4))

    def forward(self, rgb, tokens, hidden=None):
        """B×T×view×H×W×RGB, B×2 -> B×T×4. Each episode starts with zero memory."""
        batch, steps = rgb.shape[:2]
        goal = torch.cat([self.color(tokens[:, 0]), self.shape(tokens[:, 1])], dim=-1)
        image = rgb.reshape(-1, HEIGHT, WIDTH, 3).permute(0, 3, 1, 2).float() / 255
        features = self.encoder(image)
        gain, bias = self.condition(goal).chunk(2, dim=1)
        features = features.reshape(batch, -1, *features.shape[1:])
        features = features * (1 + gain[:, None, :, None, None]) + bias[:, None, :, None, None]
        fused = self.fusion(features.flatten(0, 1))
        z = self.visual(fused.reshape(batch, steps, -1))
        memory, hidden = self.memory(
            torch.cat((z, goal[:, None].expand(-1, steps, -1)), -1), hidden
        )
        raw = self.control(memory)
        return torch.cat([raw[..., :3].tanh(), raw[..., 3:].sigmoid()], -1), hidden

    def start(self, goal: Target):
        """Create independent visual history for a new grasp."""
        if self.training:
            raise RuntimeError("use eval() before starting a grasp")
        device = next(self.parameters()).device
        tokens = torch.tensor([goal.tokens], device=device)
        hidden = None

        @torch.inference_mode()
        def act(rgb, target):
            nonlocal hidden
            if target != goal:
                raise ValueError("start a fresh visual history for each target")
            if rgb.shape != (len(VIEWS), HEIGHT, WIDTH, 3) or rgb.dtype != np.uint8:
                raise ValueError("expected overhead and front RGB frames (uint8)")
            frames = torch.as_tensor(rgb, device=device)[None, None]
            output, hidden = self(frames, tokens, hidden)
            return output[0, 0].cpu().numpy()

        return act

    @classmethod
    def load(cls, path):
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        if checkpoint.get("contract") != CONTRACT:
            raise ValueError("incompatible policy, train an RGB servo with train_grasp.py")
        policy = cls()
        policy.load_state_dict(checkpoint["weights"])
        return policy.eval()

    def save(self, path):
        torch.save({"contract": CONTRACT, "weights": self.state_dict()}, path)
