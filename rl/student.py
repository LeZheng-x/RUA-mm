"""Gaussian student and perception layers from PIDD train/IL/models (LICENSE-PIDD)."""

import itertools

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch import nn
from torch.distributions import Normal
from torchvision.models import resnet18


class ResidualBlock(nn.Module):
    """Standard Pre-Norm residual block: LayerNorm -> FFN -> Residual"""

    def __init__(self, embed_dim: int, ffn_hidden_dim: int):
        super().__init__()
        self.ln = nn.LayerNorm(embed_dim)
        self.ffn = nn.Sequential(
            nn.Linear(embed_dim, ffn_hidden_dim),
            nn.GELU(),
            nn.Linear(ffn_hidden_dim, embed_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.ffn(self.ln(x))


class CrossModalFusion(nn.Module):
    """
    Fuse multi-modal token sequences via self-attention.
    Output preserves the token structure (same feature dimension).

    Input:  any number of tensors, each [B, tokens_i, feat_dim]
    Output: [B, total_tokens, feat_dim]
    """

    def __init__(self, feat_dim: int = 256, num_heads: int = 8, dropout: float = 0.1):
        super().__init__()
        self.norm = nn.LayerNorm(feat_dim)
        self.attn = nn.MultiheadAttention(feat_dim, num_heads, dropout=dropout, batch_first=True)

    def forward(self, *modalities: torch.Tensor) -> torch.Tensor:
        x = torch.cat(modalities, dim=1)  # [B, T_total, feat_dim]
        residual = x
        x = self.norm(x)
        x, _ = self.attn(x, x, x)
        return residual + x  # [B, T_total, feat_dim]


class StateEncoder(nn.Module):
    """
    A generic Multi-Layer Perceptron (MLP) to encode a state vector.

    This module builds a fully connected network with Mish activation functions
    and applies Kaiming He weight initialization, suitable for processing
    flat state vectors into a feature representation.
    """

    def __init__(self, input_dim: int, output_dim: int, hidden_dims: list[int] | None = None):
        """
        Initializes the StateEncoder.

        Args:
            input_dim (int): Dimensionality of the input state vector.
            output_dim (int): Dimensionality of the output encoding vector.
            hidden_dims (List[int]): A list containing the size of each hidden layer.
                                     Defaults to two hidden layers of 256 neurons each.
        """
        if hidden_dims is None:
            hidden_dims = [256, 256]
        super().__init__()

        # Combine all dimensions into a single list for easy layer creation
        all_dims = [input_dim] + hidden_dims + [output_dim]

        layers = []
        # Create layers iteratively
        for in_dim, out_dim in itertools.pairwise(all_dims):
            layers.append(nn.Linear(in_dim, out_dim))
            # Add Mish activation after each layer except the last one
            if out_dim != output_dim:
                layers.append(nn.Mish())

        self.mlp = nn.Sequential(*layers)

        # Apply custom weight initialization
        self.apply(self._init_weights)

    def _init_weights(self, m: nn.Module):
        """Applies Kaiming He initialization to Linear layers."""
        if isinstance(m, nn.Linear):
            # Kaiming init is a good choice for ReLU-like activations such as Mish
            nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
            if m.bias is not None:
                m.bias.data.fill_(0.0)

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        """
        Forward pass for the state encoder.

        Args:
            state (torch.Tensor): The input state tensor with shape (batch_size, input_dim).

        Returns:
            torch.Tensor: The encoded state tensor with shape (batch_size, output_dim).
        """
        return self.mlp(state).unsqueeze(1)


class BEVResNetBackbone(nn.Module):
    """Occupancy BEV encoder: takes pre-built [B, num_slices, H, W] and
    extracts tokens via a ResNet-18 backbone."""

    def __init__(
        self,
        in_channels,
        resolution_height=224,
        resolution_width=224,
        token_grid_size=4,
        final_out_dim=256,
    ):
        super().__init__()
        self.resolution_height = resolution_height
        self.resolution_width = resolution_width

        self.resnet = resnet18(weights=None)
        self.resnet.conv1 = nn.Conv2d(
            in_channels, 64, kernel_size=7, stride=2, padding=3, bias=False
        )

        if dist.is_initialized() and dist.get_world_size() > 1:
            self.resnet = torch.nn.SyncBatchNorm.convert_sync_batchnorm(self.resnet)

        self.resnet.avgpool = nn.Identity()
        self.resnet.fc = nn.Identity()

        self.token_grid_size = token_grid_size
        if token_grid_size is not None:
            self.token_pool = nn.AdaptiveAvgPool2d((token_grid_size, token_grid_size))
        else:
            self.token_pool = nn.Identity()

        self.token_proj = nn.Linear(512, final_out_dim)

    def forward(self, x):
        """Input: [B, num_slices, H, W] binary occupancy BEV."""
        B = x.shape[0]

        x = x + 1e-6

        x = self.resnet.conv1(x)
        x = self.resnet.bn1(x)
        x = self.resnet.relu(x)
        x = self.resnet.maxpool(x)
        x = self.resnet.layer1(x)
        x = self.resnet.layer2(x)
        x = self.resnet.layer3(x)
        x = self.resnet.layer4(x)  # [B, 512, H', W']

        x = self.token_pool(x)
        _, C, H_tok, W_tok = x.shape
        x = x.permute(0, 2, 3, 1).reshape(B, H_tok * W_tok, C)

        x = self.token_proj(x)
        return x


class RaycastingEncoder(nn.Module):
    """1-D circular-CNN encoder for ``(B, num_slices, num_rays)`` range images.

    Z-slices are treated as *input channels* and angular bins as the
    *spatial dimension*.  Circular padding along the angular axis
    respects the 360° wrap-around so that 0° neighbours 359° natively.

    Output shape: ``(B, num_tokens, final_out_dim)`` with
    ``num_tokens = token_grid_size ** 2``, matching the contract of
    :class:`BEVResNetBackbone` so the two can be swapped in the pipeline.
    """

    def __init__(
        self,
        num_slices: int = 30,
        num_rays: int = 180,
        token_grid_size: int = 4,
        final_out_dim: int = 256,
        channels: tuple = (64, 128, 256, 512),
    ):
        super().__init__()
        self.num_tokens = token_grid_size**2

        self.stages = nn.ModuleList()
        in_ch = num_slices

        for out_ch in channels:
            self.stages.append(
                nn.Sequential(
                    nn.Conv1d(
                        in_ch,
                        out_ch,
                        kernel_size=5,
                        stride=2,
                        padding=2,
                        padding_mode="circular",
                        bias=False,
                    ),
                    nn.BatchNorm1d(out_ch),
                    nn.Mish(),
                    nn.Conv1d(
                        out_ch,
                        out_ch,
                        kernel_size=5,
                        stride=1,
                        padding=2,
                        padding_mode="circular",
                        bias=False,
                    ),
                    nn.BatchNorm1d(out_ch),
                    nn.Mish(),
                )
            )
            in_ch = out_ch

        self.ch_out = channels[-1]

        if dist.is_initialized() and dist.get_world_size() > 1:
            self.stages = nn.ModuleList(
                [torch.nn.SyncBatchNorm.convert_sync_batchnorm(s) for s in self.stages]
            )

        self.token_pool = nn.AdaptiveAvgPool1d(self.num_tokens)
        self.token_proj = nn.Linear(self.ch_out, final_out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Args:
            x: Range image of shape ``(B, num_slices, num_rays)``.

        Returns:
            Token tensor of shape ``(B, num_tokens, final_out_dim)``.
        """
        for stage in self.stages:
            x = stage(x)
        # (B, ch_out, L)

        x = self.token_pool(x)  # (B, ch_out, num_tokens)
        x = x.permute(0, 2, 1).contiguous()  # (B, num_tokens, ch_out)
        x = self.token_proj(x)  # (B, num_tokens, final_out_dim)
        return x


class MM_Gaussian(nn.Module):
    def __init__(
        self,
        state_encoder,
        obs_encoder,
        goal_encoder,
        fusion_network,
        gaussian_action_net,
        chunk_size,
        action_dim,
    ):
        super().__init__()

        self.state_encoder = state_encoder
        self.goal_encoder = goal_encoder
        self.obs_encoder = obs_encoder
        self.fusion_network = fusion_network
        self.gaussian_action_net = gaussian_action_net
        self.chunk_size = chunk_size
        self.action_dim = action_dim

    def forward(self, func_name, **kwargs):
        if func_name == "state_encoder":
            output = self.state_encoder(kwargs["state"])
        elif func_name == "goal_encoder":
            output = self.goal_encoder(kwargs["goal_pos"])
        elif func_name == "gaussian_action_net":
            output = self.gaussian_action_net(global_cond=kwargs["global_cond"])
        elif func_name == "obs_encoder":
            output = self.obs_encoder(kwargs["obs"])
        elif func_name == "fusion_network":
            args = [kwargs["state_tokens"], kwargs["goal_tokens"]]
            if kwargs.get("obs_tokens") is not None:
                args.append(kwargs["obs_tokens"])
            output = self.fusion_network(*args)
        else:
            raise NotImplementedError
        return output

    def sample(self, initial_state, goal_pos, obs, determinate=False):
        """Sample actions directly from the Gaussian trajectory distribution."""
        state_cond = self.state_encoder(initial_state)
        goal_cond = self.goal_encoder(goal_pos.squeeze(1))
        if obs is not None:
            obs_cond = self.obs_encoder(obs)
            global_cond = self.fusion_network(state_cond, goal_cond, obs_cond)
        else:
            global_cond = self.fusion_network(state_cond, goal_cond)

        dist, mu, _log_sigma, dt = self.gaussian_action_net(global_cond)
        if determinate:
            action = mu
            entropy = None
        else:
            action = dist.rsample()
            entropy = dist.entropy().sum(-1, keepdim=True)

        return action, entropy, dt


class ResidualGaussianPolicy(nn.Module):
    """Gaussian policy head with self-attention, residual blocks, and dt prediction.

    Mirrors the DDPM noise_pred_net architecture: receives a fused global_cond
    (from CrossModalFusion) in [B, N, feature_dim] token format and outputs
    mean/log_std actions + a positive dt scalar.
    """

    def __init__(
        self,
        feature_dim: int = 256,
        seq_len: int = 3,
        action_dim: int = 9,
        chunk_size: int = 50,
        embed_dim: int = 512,
        ffn_hidden_dim: int = 1024,
        num_blocks: int = 4,
        num_attn_heads: int = 4,
    ):

        super().__init__()
        self.action_dim = action_dim
        self.chunk_size = chunk_size
        self.LOG_STD_MAX = 2
        self.LOG_STD_MIN = -20

        # --- 1. Cross-token attention (mirrors CrossModalFusion style) ---
        self.attn_norm = nn.LayerNorm(feature_dim)
        self.attention = nn.MultiheadAttention(
            embed_dim=feature_dim, num_heads=num_attn_heads, batch_first=True
        )

        # --- 2. Projection & Backbone ---
        self.input_proj = nn.Linear(feature_dim * seq_len, embed_dim)

        self.blocks = nn.ModuleList(
            [ResidualBlock(embed_dim, ffn_hidden_dim) for _ in range(num_blocks)]
        )
        self.final_ln = nn.LayerNorm(embed_dim)

        # --- 3. Output Heads ---
        output_dim = action_dim * chunk_size

        self.mean_head = nn.Linear(embed_dim, output_dim)
        self.log_std_head = nn.Linear(embed_dim, output_dim)
        self.dt_head = nn.Linear(embed_dim, 1)

    def forward(self, global_cond: torch.Tensor):
        """Forward pass.

        Args:
            global_cond: Token tensor from CrossModalFusion, shape [B, seq_len, feature_dim].

        Returns:
            dist:    Normal distribution over actions.
            mean:    Action mean   [B, chunk_size, action_dim].
            log_std: Action log-std [B, chunk_size, action_dim].
            dt:      Positive dt scalar [B, 1].
        """
        B, _N, _ = global_cond.shape

        # 1. Cross-token attention
        residual = global_cond
        x_norm = self.attn_norm(global_cond)
        attn_out, _ = self.attention(x_norm, x_norm, x_norm)
        x = residual + attn_out

        # 2. Flatten & project
        x = x.reshape(B, -1)
        x = self.input_proj(x)

        # 3. Residual backbone
        for block in self.blocks:
            x = block(x)
        x = self.final_ln(x)

        # 4. Action distribution heads
        mean = self.mean_head(x).view(B, self.chunk_size, self.action_dim)
        log_std = self.log_std_head(x).view(B, self.chunk_size, self.action_dim)

        log_std = torch.clamp(log_std, self.LOG_STD_MIN, self.LOG_STD_MAX)
        dist = Normal(mean, torch.exp(log_std))

        # 5. dt Output (Softplus ensures dt > 0 for time interval)
        dt = F.softplus(self.dt_head(x)) + 1e-4  # [B, 1]

        return dist, mean, log_std, dt
