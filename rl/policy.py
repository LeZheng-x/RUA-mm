"""Actor-critic adapter for the PIDD Gaussian student."""

import torch
from torch import nn

from rl.student import (
    CrossModalFusion,
    MM_Gaussian,
    RaycastingEncoder,
    ResidualGaussianPolicy,
    StateEncoder,
)


class Policy(nn.Module):
    def __init__(self, chunk=50):
        super().__init__()
        self.chunk = chunk
        head = ResidualGaussianPolicy(seq_len=18, chunk_size=chunk, action_dim=9)
        self.student = MM_Gaussian(
            StateEncoder(9, 256),
            RaycastingEncoder(),
            StateEncoder(9, 256),
            CrossModalFusion(dropout=0.0),
            head,
            chunk,
            9,
        )
        # Keep the original 9-D encoders, add dynamics and goal orientation context.
        self.dynamics = nn.Sequential(nn.Linear(18, 128), nn.Mish(), nn.Linear(128, 256))
        self.critic = nn.Sequential(
            nn.LayerNorm(256), nn.Linear(256, 256), nn.Mish(), nn.Linear(256, 1)
        )
        for layer in (head.mean_head, head.log_std_head):
            nn.init.orthogonal_(layer.weight, 0.01)
            nn.init.zeros_(layer.bias)
        nn.init.constant_(head.log_std_head.bias, -1.2)
        # Fixed controller clock. The checkpoint's dt_head stays available for import.
        head.dt_head.requires_grad_(False)
        self.eval()  # fixed BN statistics for consistent likelihoods, gradients stay enabled

    def import_student(self, path):
        weights = torch.load(path, map_location="cpu", weights_only=True)
        weights = weights.get("model_state_dict", weights)
        self.student.load_state_dict({k.removeprefix("module."): v for k, v in weights.items()})

    def forward(self, state, goal, image):
        net = self.student
        state_token = net.state_encoder(state[:, :9]) + self.dynamics(state[:, 9:]).unsqueeze(1)
        tokens = net.fusion_network(state_token, net.goal_encoder(goal), net.obs_encoder(image))
        _, mu, log_std, _ = net.gaussian_action_net(tokens)
        dist = torch.distributions.Normal(mu, log_std.clamp(-4, 0.5).exp(), validate_args=False)
        value = self.critic(tokens.mean(1)).squeeze(-1)
        return dist, value


def waypoints(pose, latent, limits):
    """Decode all targets relative to the pose at this decision's start."""
    unit = latent.tanh()
    horizon = torch.arange(1, latent.shape[1] + 1, device=latent.device) * 0.02
    x, y, yaw = unit[:, :, :3].unbind(-1)
    c, s = pose[:, None, 2].cos(), pose[:, None, 2].sin()
    delta = torch.stack(((x * c - y * s) * 0.85, (x * s + y * c) * 0.85, yaw * 1.4), -1)
    delta = torch.cat((delta, unit[:, :, 3:] * 1.6), dim=2)
    targets = pose[:, None, :] + delta * horizon[None, :, None]
    return targets.clamp(*limits.T)
