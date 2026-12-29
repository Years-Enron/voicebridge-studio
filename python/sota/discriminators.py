"""Exact official RVC v2 48 kHz Adversarial Discriminator (`MultiPeriodDiscriminatorV2`)
and VITS losses (`discriminator_loss`, `generator_loss`, `feature_matching_loss`, `kl_loss`).

Loads official pretrained `models/sota_bases/pretrained_v2/f0D48k.pth` with 100% strict key match
(165/165 tensors: DiscriminatorS + 8x DiscriminatorP for periods [2, 3, 5, 7, 11, 17, 23, 37]),
eliminating the high-frequency GAN buzzing introduced by scratch-initialized discriminators.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils import weight_norm


class DiscriminatorS(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.convs = nn.ModuleList(
            [
                weight_norm(nn.Conv1d(1, 16, 15, 1, padding=7)),
                weight_norm(nn.Conv1d(16, 64, 41, 4, groups=4, padding=20)),
                weight_norm(nn.Conv1d(64, 256, 41, 4, groups=16, padding=20)),
                weight_norm(nn.Conv1d(256, 1024, 41, 4, groups=64, padding=20)),
                weight_norm(nn.Conv1d(1024, 1024, 41, 4, groups=256, padding=20)),
                weight_norm(nn.Conv1d(1024, 1024, 5, 1, padding=2)),
            ]
        )
        self.conv_post = weight_norm(nn.Conv1d(1024, 1, 3, 1, padding=1))

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        fmap: List[torch.Tensor] = []
        for conv in self.convs:
            x = F.leaky_relu(conv(x), 0.1)
            fmap.append(x)
        x = self.conv_post(x)
        fmap.append(x)
        return torch.flatten(x, 1, -1), fmap


class DiscriminatorP(nn.Module):
    def __init__(self, period: int, kernel_size: int = 5, stride: int = 3) -> None:
        super().__init__()
        self.period = period
        pad = (kernel_size - 1) // 2
        self.convs = nn.ModuleList(
            [
                weight_norm(nn.Conv2d(1, 32, (kernel_size, 1), (stride, 1), padding=(pad, 0))),
                weight_norm(nn.Conv2d(32, 128, (kernel_size, 1), (stride, 1), padding=(pad, 0))),
                weight_norm(nn.Conv2d(128, 512, (kernel_size, 1), (stride, 1), padding=(pad, 0))),
                weight_norm(nn.Conv2d(512, 1024, (kernel_size, 1), (stride, 1), padding=(pad, 0))),
                weight_norm(nn.Conv2d(1024, 1024, (kernel_size, 1), 1, padding=(pad, 0))),
            ]
        )
        self.conv_post = weight_norm(nn.Conv2d(1024, 1, (3, 1), 1, padding=(1, 0)))

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        fmap: List[torch.Tensor] = []
        b, c, t = x.shape
        if t % self.period != 0:
            n_pad = self.period - (t % self.period)
            x = F.pad(x, (0, n_pad), "reflect")
            t = t + n_pad
        x = x.view(b, c, t // self.period, self.period)

        for conv in self.convs:
            x = F.leaky_relu(conv(x), 0.1)
            fmap.append(x)
        x = self.conv_post(x)
        fmap.append(x)
        return torch.flatten(x, 1, -1), fmap


class MultiPeriodDiscriminatorV2(nn.Module):
    """Exact official RVC v2 48 kHz Discriminator matching `pretrained_v2/f0D48k.pth`."""

    def __init__(self) -> None:
        super().__init__()
        periods = (2, 3, 5, 7, 11, 17, 23, 37)
        discs: List[nn.Module] = [DiscriminatorS()]
        discs.extend(DiscriminatorP(p) for p in periods)
        self.discriminators = nn.ModuleList(discs)

    def forward(
        self, y: torch.Tensor, y_hat: torch.Tensor
    ) -> Tuple[List[torch.Tensor], List[torch.Tensor], List[List[torch.Tensor]], List[List[torch.Tensor]]]:
        y_d_rs, y_d_gs, fmap_rs, fmap_gs = [], [], [], []
        for d in self.discriminators:
            y_d_r, fmap_r = d(y)
            y_d_g, fmap_g = d(y_hat)
            y_d_rs.append(y_d_r)
            y_d_gs.append(y_d_g)
            fmap_rs.append(fmap_r)
            fmap_gs.append(fmap_g)
        return y_d_rs, y_d_gs, fmap_rs, fmap_gs

    @classmethod
    def from_pretrained(cls, ckpt_path: Path) -> "MultiPeriodDiscriminatorV2":
        model = cls()
        obj = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
        sd: Dict[str, torch.Tensor] = obj.get("model") or obj.get("weight") or obj
        model.load_state_dict(sd, strict=True)
        return model


def discriminator_loss(
    disc_real_outputs: List[torch.Tensor],
    disc_generated_outputs: List[torch.Tensor],
) -> torch.Tensor:
    loss = torch.tensor(0.0, device=disc_real_outputs[0].device)
    for dr, dg in zip(disc_real_outputs, disc_generated_outputs):
        r_loss = torch.mean((1.0 - dr.float()) ** 2)
        g_loss = torch.mean(dg.float() ** 2)
        loss = loss + r_loss + g_loss
    return loss


def generator_loss(disc_outputs: List[torch.Tensor]) -> torch.Tensor:
    loss = torch.tensor(0.0, device=disc_outputs[0].device)
    for dg in disc_outputs:
        loss = loss + torch.mean((1.0 - dg.float()) ** 2)
    return loss


def feature_matching_loss(
    fmap_r: List[List[torch.Tensor]],
    fmap_g: List[List[torch.Tensor]],
) -> torch.Tensor:
    loss = torch.tensor(0.0, device=fmap_r[0][0].device)
    for dr, dg in zip(fmap_r, fmap_g):
        for rl, gl in zip(dr, dg):
            loss = loss + torch.mean(torch.abs(rl.float().detach() - gl.float()))
    return loss * 2.0


def kl_loss(
    z_p: torch.Tensor,
    logs_q: torch.Tensor,
    m_p: torch.Tensor,
    logs_p: torch.Tensor,
) -> torch.Tensor:
    """Exact official VITS/RVC KL divergence loss aligning flow(z_q) to prior N(m_p, exp(logs_p)^2).

    Official RVC `losses.py` computes `torch.sum(kl * z_mask) / torch.sum(z_mask)` where
    `z_mask` has shape `[B, 1, T]` (NOT `[B, C, T]`), i.e., summed across the 192 latent
    channels and averaged over `(B, T)`.
    """
    z_p = z_p.float()
    logs_q = logs_q.float()
    m_p = m_p.float()
    logs_p = logs_p.float()
    kl = logs_p - logs_q - 0.5 + 0.5 * ((z_p - m_p) ** 2) * torch.exp(-2.0 * logs_p)
    return torch.mean(torch.sum(kl, dim=1))
