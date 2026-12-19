"""Resolution-Agnostic 4-Model Architecture (No LoRA).

All models use strictly convolutional layers, circular spatial padding, and
AdaptiveAvgPool2d((1, 1))—zero hardcoded (H, W) flattening—so they train on
16x16 grids and run seamlessly on 16x16, 32x32, and 64x64 grids.

Models:
  1. PhysicsProposer `P(clip)` -> z (dim 16) via VAE (mu, log_var).
  2. SymbolicTranslator `P_sym(z)` -> birth/survive op logits & normalized band
     thresholds, with `.to_readable_string(z)`. Can be trained independently
     as a diagnostic probe on frozen `z`.
  3. ForwardCA `F(grid, z)` -> next state using a single 3x3 circular local
     perception conv + FiLM-conditioned 1x1 MLP (exact 1-hop CA receptive field).
     Operates on 1 visible channel + 8 hidden scratchpad channels.
  4. BackwardUNet `B(target_grid, eps, z)` -> predicted state N steps earlier
     (strictly 1 visible channel in [0, 1] so B cannot hide target info inside
     hidden scratchpad channels).
"""

from __future__ import annotations

from typing import List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from data import NUM_OPS, decode_normalized_thresholds, format_rule_string

Z_DIM: int = 16
# Set to 0 for strictly Markovian F (G_t + z fully determine G_{t+1}).
# Raise > 0 later to re-enable persistent hidden scratchpad channels.
HIDDEN_CA_CHANNELS: int = 0


class FiLM(nn.Module):
    """Feature-wise Linear Modulation conditioned on latent rule vector z."""

    def __init__(self, z_dim: int, channels: int):
        super().__init__()
        self.proj = nn.Linear(z_dim, channels * 2)
        # Near-identity initialization for stable early rollouts
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def forward(self, x: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        gamma, beta = self.proj(z).chunk(2, dim=-1)
        gamma = gamma.unsqueeze(-1).unsqueeze(-1)
        beta = beta.unsqueeze(-1).unsqueeze(-1)
        return x * (1.0 + gamma) + beta


class PhysicsProposer(nn.Module):
    """Encodes a trajectory clip [B, T+1, 1, H, W] into latent rule vector z.

    Uses spatial 3x3 circular convs on paired consecutive frames (G_t, G_{t+1},
    delta) plus temporal pooling and AdaptiveAvgPool2d((1, 1)). Notice pairing
    (G_t, G_{t+1}) directly exposes local transition rules independent of grid size!
    """

    def __init__(self, z_dim: int = Z_DIM, base_ch: int = 48):
        super().__init__()
        self.z_dim = z_dim
        # Input per transition: [G_t, G_{t+1}, G_{t+1} - G_t] -> 3 channels
        self.conv1 = nn.Conv2d(3, base_ch, kernel_size=3, padding=1, padding_mode="circular")
        self.conv2 = nn.Conv2d(base_ch, base_ch, kernel_size=3, padding=1, padding_mode="circular")
        self.conv3 = nn.Conv2d(base_ch, base_ch * 2, kernel_size=1)
        self.norm1 = nn.GroupNorm(8, base_ch)
        self.norm2 = nn.GroupNorm(8, base_ch)
        self.pool = nn.AdaptiveAvgPool2d((1, 1))

        feat_dim = base_ch * 2 * 2  # mean + max pooled transition stats
        self.mlp = nn.Sequential(
            nn.Linear(feat_dim, 96),
            nn.SiLU(),
            nn.Linear(96, 64),
            nn.SiLU(),
        )
        self.fc_mu = nn.Linear(64, z_dim)
        self.fc_logvar = nn.Linear(64, z_dim)

    def encode(
        self, clip: torch.Tensor, trans_mask: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return (mu, log_var) for clip [B, T+1, 1, H, W].

        Args:
            clip:       [B, T+1, 1, H, W]
            trans_mask: optional [B, T] float mask (1.0 for valid transitions,
                        0.0 for padded / trimmed tail frames).
        """
        B, Tp1, C, H, W = clip.shape
        T = Tp1 - 1
        g_prev = clip[:, :-1]          # [B, T, 1, H, W]
        g_next = clip[:, 1:]           # [B, T, 1, H, W]
        delta = g_next - g_prev
        pairs = torch.cat([g_prev, g_next, delta], dim=2).reshape(B * T, 3, H, W)

        h = F.silu(self.norm1(self.conv1(pairs)))
        h = F.silu(self.norm2(self.conv2(h)))
        h = F.silu(self.conv3(h))  # [B*T, 2C, H, W]

        avg_seq = self.pool(h).flatten(1).view(B, T, -1)
        max_seq = h.amax(dim=(-2, -1)).view(B, T, -1)

        if trans_mask is not None:
            m = trans_mask.to(avg_seq.dtype).unsqueeze(-1)  # [B, T, 1]
            denom = m.sum(dim=1).clamp(min=1.0)
            h_avg = (avg_seq * m).sum(dim=1) / denom
            h_max = (max_seq * m).sum(dim=1) / denom
        else:
            h_avg = avg_seq.mean(dim=1)
            h_max = max_seq.mean(dim=1)

        stats = self.mlp(torch.cat([h_avg, h_max], dim=-1))

        mu = self.fc_mu(stats)
        log_var = self.fc_logvar(stats).clamp(-6.0, 4.0)
        return mu, log_var

    def reparameterize(self, mu: torch.Tensor, log_var: torch.Tensor) -> torch.Tensor:
        if self.training:
            std = torch.exp(0.5 * log_var)
            return mu + std * torch.randn_like(std)
        return mu

    def forward(
        self, clip: torch.Tensor, trans_mask: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mu, log_var = self.encode(clip, trans_mask=trans_mask)
        z = self.reparameterize(mu, log_var)
        return z, mu, log_var


class SymbolicTranslator(nn.Module):
    """Lightweight 2-layer MLP translating latent rule z -> symbolic band rule."""

    def __init__(self, z_dim: int = Z_DIM, num_ops: int = NUM_OPS, hidden_dim: int = 64):
        super().__init__()
        self.num_ops = num_ops
        self.trunk = nn.Sequential(
            nn.Linear(z_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
        )
        self.birth_head = nn.Linear(hidden_dim, num_ops)
        self.survive_head = nn.Linear(hidden_dim, num_ops)
        self.thresh_head = nn.Linear(hidden_dim, 4)  # [b_low, b_high, s_low, s_high] in [0, 1]

    def forward(self, z: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        h = self.trunk(z)
        birth_logits = self.birth_head(h)
        survive_logits = self.survive_head(h)
        thresholds = torch.sigmoid(self.thresh_head(h))
        return birth_logits, survive_logits, thresholds

    @torch.no_grad()
    def to_readable_string(self, z: torch.Tensor, idx: int = 0) -> str:
        """Translate a latent vector z (shape [D] or [B, D]) to plain English."""
        if z.dim() == 1:
            z = z.unsqueeze(0)
        b_logits, s_logits, thresh = self.forward(z)
        b_op = int(b_logits[idx].argmax().item())
        s_op = int(s_logits[idx].argmax().item())
        b_low, b_high, s_low, s_high = decode_normalized_thresholds(
            b_op, s_op, thresh[idx].detach().cpu().tolist()
        )
        return format_rule_string(b_op, s_op, b_low, b_high, s_low, s_high)

    @torch.no_grad()
    def to_readable_list(self, z: torch.Tensor) -> List[str]:
        return [self.to_readable_string(z, i) for i in range(z.shape[0])]


class ForwardCA(nn.Module):
    """Strictly local 1-hop Neural CA conditioned on frozen z via FiLM.

    Uses a SINGLE 3x3 circular perception conv (plus a parallel 1x1 identity/self
    view) followed by FiLM-modulated 1x1 conv layers, so its receptive field per
    step matches the exact 3x3 CA neighborhood of the symbolic rules.
    """

    def __init__(
        self,
        z_dim: int = Z_DIM,
        hidden_ca_channels: int = HIDDEN_CA_CHANNELS,
        width: int = 64,
    ):
        super().__init__()
        self.hidden_ca_channels = hidden_ca_channels
        self.total_channels = 1 + hidden_ca_channels

        # Strictly 1-hop 3x3 circular perception
        self.perceive = nn.Conv2d(
            self.total_channels, width, kernel_size=3, padding=1, padding_mode="circular"
        )
        self.self_proj = nn.Conv2d(self.total_channels, width, kernel_size=1)

        self.film1 = FiLM(z_dim, width)
        self.pw1 = nn.Conv2d(width, width, kernel_size=1)
        self.film2 = FiLM(z_dim, width)
        self.pw2 = nn.Conv2d(width, width, kernel_size=1)
        self.film3 = FiLM(z_dim, width)
        self.head_vis = nn.Conv2d(width, 1, kernel_size=1)
        if hidden_ca_channels > 0:
            self.head_hid = nn.Conv2d(width, hidden_ca_channels, kernel_size=1)
            nn.init.zeros_(self.head_hid.weight)
            nn.init.zeros_(self.head_hid.bias)
        else:
            self.head_hid = None

    def init_state(self, vis: torch.Tensor) -> torch.Tensor:
        """Attach zero-initialized hidden scratchpad channels to visible grid [B, 1, H, W]."""
        if self.hidden_ca_channels == 0:
            return vis
        B, _, H, W = vis.shape
        hidden = torch.zeros(
            B, self.hidden_ca_channels, H, W, dtype=vis.dtype, device=vis.device
        )
        return torch.cat([vis, hidden], dim=1)

    def forward(self, state: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        """Advance full CA state [B, 1+C_h, H, W] by one step."""
        h = self.perceive(state) + self.self_proj(state)
        h = F.silu(self.film1(h, z))
        h = F.silu(self.film2(self.pw1(h), z))
        h = F.silu(self.film3(self.pw2(h), z))

        next_vis = torch.sigmoid(self.head_vis(h))
        if self.hidden_ca_channels > 0 and self.head_hid is not None:
            prev_hid = state[:, 1:]
            next_hid = prev_hid + 0.5 * torch.tanh(self.head_hid(h))
            return torch.cat([next_vis, next_hid], dim=1)
        return next_vis

    def rollout(
        self, vis_0: torch.Tensor, z: torch.Tensor, steps: int = 8
    ) -> torch.Tensor:
        """Roll forward `steps` from visible grid [B, 1, H, W] (hidden always starts at 0).

        Returns visible trajectory tensor [B, steps+1, 1, H, W].
        """
        state = self.init_state(vis_0)
        frames = [vis_0]
        for _ in range(steps):
            state = self.forward(state, z)
            frames.append(state[:, :1])
        return torch.stack(frames, dim=1)


class _FiLMResBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, z_dim: int):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, padding_mode="circular")
        self.norm1 = nn.GroupNorm(min(8, out_ch), out_ch)
        self.film1 = FiLM(z_dim, out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, padding_mode="circular")
        self.norm2 = nn.GroupNorm(min(8, out_ch), out_ch)
        self.film2 = FiLM(z_dim, out_ch)
        self.skip = nn.Conv2d(in_ch, out_ch, kernel_size=1) if in_ch != out_ch else nn.Identity()

    def forward(self, x: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.film1(self.norm1(self.conv1(x)), z))
        h = self.film2(self.norm2(self.conv2(h)), z)
        return F.silu(h + self.skip(x))


class BackwardUNet(nn.Module):
    """Resolution-agnostic FiLM-conditioned U-Net for one-jump N-step inversion.

    Takes `(target_grid, eps, z)` and outputs STRICTLY 1 visible channel in [0, 1]
    representing the predicted state `G_{t-N}` so it cannot hide information
    inside `F`'s hidden scratchpad channels.
    """

    def __init__(self, z_dim: int = Z_DIM, base_ch: int = 32):
        super().__init__()
        c1, c2, c3 = base_ch, base_ch * 2, base_ch * 4

        self.enc1 = _FiLMResBlock(2, c1, z_dim)   # [target_grid, eps]
        self.enc2 = _FiLMResBlock(c1, c2, z_dim)
        self.bottleneck = _FiLMResBlock(c2, c3, z_dim)

        self.dec2 = _FiLMResBlock(c3 + c2, c2, z_dim)
        self.dec1 = _FiLMResBlock(c2 + c1, c1, z_dim)
        self.out_conv = nn.Conv2d(c1, 1, kernel_size=1)

    @staticmethod
    def _upsample_to(x: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
        return F.interpolate(x, size=ref.shape[-2:], mode="bilinear", align_corners=False)

    def forward(
        self, target_grid: torch.Tensor, eps: torch.Tensor, z: torch.Tensor
    ) -> torch.Tensor:
        x = torch.cat([target_grid, eps], dim=1)
        e1 = self.enc1(x, z)
        e2 = self.enc2(F.avg_pool2d(e1, 2), z)
        b = self.bottleneck(F.avg_pool2d(e2, 2), z)

        d2 = self.dec2(torch.cat([self._upsample_to(b, e2), e2], dim=1), z)
        d1 = self.dec1(torch.cat([self._upsample_to(d2, e1), e1], dim=1), z)
        return torch.sigmoid(self.out_conv(d1))
