"""Exact PyTorch implementation of RMVPE (`rmvpe.pt`) with ONNX-safe Mel & Cents decoding.

Loads official `rmvpe.pt` with 100% parameter verification and outputs 100 Hz F0 in Hz [B, F].
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBlockRes(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, momentum: float = 0.01) -> None:
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels, momentum=momentum),
            nn.ReLU(),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels, momentum=momentum),
            nn.ReLU(),
        )
        self.shortcut = nn.Conv2d(in_channels, out_channels, kernel_size=1) if in_channels != out_channels else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.conv(x)
        return out + (self.shortcut(x) if self.shortcut is not None else x)


class ResEncoderBlock(nn.Module):
    def __init__(self, in_c: int, out_c: int, kernel_size: Tuple[int, int] | None, n_blocks: int = 4) -> None:
        super().__init__()
        self.conv = nn.ModuleList([ConvBlockRes(in_c, out_c)])
        for _ in range(n_blocks - 1):
            self.conv.append(ConvBlockRes(out_c, out_c))
        self.pool = nn.AvgPool2d(kernel_size=kernel_size) if kernel_size is not None else None

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor] | torch.Tensor:
        for block in self.conv:
            x = block(x)
        if self.pool is not None:
            return x, self.pool(x)
        return x


class Encoder(nn.Module):
    def __init__(self, in_c: int, out_c: int, n_encoders: int, kernel_size: Tuple[int, int], n_blocks: int = 4) -> None:
        super().__init__()
        self.bn = nn.BatchNorm2d(in_c, momentum=0.01)
        self.layers = nn.ModuleList()
        cur_in = in_c
        cur_out = out_c
        for _ in range(n_encoders):
            self.layers.append(ResEncoderBlock(cur_in, cur_out, kernel_size, n_blocks))
            cur_in = cur_out
            cur_out *= 2

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        skips: List[torch.Tensor] = []
        x = self.bn(x)
        for layer in self.layers:
            t, x = layer(x)
            skips.append(t)
        return x, skips


class Intermediate(nn.Module):
    def __init__(self, in_c: int, out_c: int, n_inters: int = 4, n_blocks: int = 4) -> None:
        super().__init__()
        self.layers = nn.ModuleList([ResEncoderBlock(in_c, out_c, None, n_blocks)])
        for _ in range(n_inters - 1):
            self.layers.append(ResEncoderBlock(out_c, out_c, None, n_blocks))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for layer in self.layers:
            x = layer(x)
        return x


class ResDecoderBlock(nn.Module):
    def __init__(self, in_c: int, out_c: int, stride: Tuple[int, int], n_blocks: int = 4) -> None:
        super().__init__()
        self.conv1 = nn.Sequential(
            nn.ConvTranspose2d(
                in_c,
                out_c,
                kernel_size=(3, 3),
                stride=stride,
                padding=(1, 1),
                output_padding=(1, 1),
                bias=False,
            ),
            nn.BatchNorm2d(out_c, momentum=0.01),
            nn.ReLU(),
        )
        self.conv2 = nn.ModuleList([ConvBlockRes(out_c * 2, out_c)])
        for _ in range(n_blocks - 1):
            self.conv2.append(ConvBlockRes(out_c, out_c))

    def forward(self, x: torch.Tensor, concat: torch.Tensor) -> torch.Tensor:
        x = self.conv1(x)
        x = torch.cat((x, concat), dim=1)
        for block in self.conv2:
            x = block(x)
        return x


class Decoder(nn.Module):
    def __init__(self, in_c: int, n_decoders: int, stride: Tuple[int, int], n_blocks: int = 4) -> None:
        super().__init__()
        self.layers = nn.ModuleList()
        cur_in = in_c
        for _ in range(n_decoders):
            cur_out = cur_in // 2
            self.layers.append(ResDecoderBlock(cur_in, cur_out, stride, n_blocks))
            cur_in = cur_out

    def forward(self, x: torch.Tensor, skips: List[torch.Tensor]) -> torch.Tensor:
        for i, layer in enumerate(self.layers):
            x = layer(x, skips[-1 - i])
        return x


class DeepUnet(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.encoder = Encoder(1, 16, n_encoders=5, kernel_size=(2, 2), n_blocks=4)
        self.intermediate = Intermediate(256, 512, n_inters=4, n_blocks=4)
        self.decoder = Decoder(512, n_decoders=5, stride=(2, 2), n_blocks=4)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x, skips = self.encoder(x)
        x = self.intermediate(x)
        return self.decoder(x, skips)


class BiGRU(nn.Module):
    def __init__(self, in_features: int, hidden_features: int) -> None:
        super().__init__()
        self.gru = nn.GRU(in_features, hidden_features, num_layers=1, batch_first=True, bidirectional=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.gru(x)[0]


def _build_mel_basis_and_dft(
    sr: int = 16000, n_fft: int = 1024, n_mels: int = 128, fmin: float = 30.0, fmax: float = 8000.0
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    # Pure NumPy Slaney-style Mel filterbank + Hann-windowed DFT matrix (zero librosa/stft ONNX issues)
    def hz_to_mel(hz: float) -> float:
        return 2595.0 * math.log10(1.0 + hz / 700.0)

    def mel_to_hz(m: float) -> float:
        return 700.0 * (10.0 ** (m / 2595.0) - 1.0)

    mels = np.linspace(hz_to_mel(fmin), hz_to_mel(fmax), n_mels + 2)
    hz = np.array([mel_to_hz(m) for m in mels], dtype=np.float64)
    fft_freqs = np.linspace(0.0, sr / 2.0, n_fft // 2 + 1)

    mel_fb = np.zeros((n_mels, n_fft // 2 + 1), dtype=np.float32)
    for i in range(n_mels):
        left, center, right = hz[i], hz[i + 1], hz[i + 2]
        up = (fft_freqs - left) / max(center - left, 1e-6)
        down = (right - fft_freqs) / max(right - center, 1e-6)
        enorm = 2.0 / max(right - left, 1e-6)
        mel_fb[i] = np.maximum(0.0, np.minimum(up, down)) * enorm

    win = np.hanning(n_fft + 1)[:-1].astype(np.float64)
    n = np.arange(n_fft, dtype=np.float64)[None, :]
    k = np.arange(n_fft // 2 + 1, dtype=np.float64)[:, None]
    angles = 2.0 * math.pi * k * n / float(n_fft)
    dft_cos = (np.cos(angles) * win[None, :]).astype(np.float32)
    dft_sin = (-np.sin(angles) * win[None, :]).astype(np.float32)
    return (
        torch.from_numpy(mel_fb),
        torch.from_numpy(dft_cos).unsqueeze(1),
        torch.from_numpy(dft_sin).unsqueeze(1),
    )


class RmvpeNet(nn.Module):
    """End-to-end ONNX-exportable RMVPE: audio_16k [B, T16] -> f0_hz [B, T16 / 160]."""

    def __init__(self, threshold: float = 0.03) -> None:
        super().__init__()
        self.threshold = threshold
        self.unet = DeepUnet()
        self.cnn = nn.Conv2d(16, 3, kernel_size=(3, 3), padding=(1, 1))
        self.fc = nn.Sequential(BiGRU(3 * 128, 256), nn.Linear(512, 360), nn.Sigmoid())

        mel_fb, dft_cos, dft_sin = _build_mel_basis_and_dft()
        self.register_buffer("mel_fb", mel_fb)
        self.register_buffer("dft_cos", dft_cos)
        self.register_buffer("dft_sin", dft_sin)
        cents = 20.0 * torch.arange(360, dtype=torch.float32) + 1997.3794084376191
        self.register_buffer("cents_mapping", cents)

    def _compute_log_mel(self, audio_16k: torch.Tensor) -> torch.Tensor:
        # Center-pad for Conv1d DFT with hop=160 so T16=3840 -> 24 frames exactly
        x = F.pad(audio_16k.unsqueeze(1), (432, 432))
        re = F.conv1d(x, self.dft_cos, stride=160)
        im = F.conv1d(x, self.dft_sin, stride=160)
        mag = torch.sqrt(re * re + im * im + 1e-9)
        mel = torch.matmul(self.mel_fb, mag)
        return torch.log(torch.clamp(mel, min=1e-5))  # [B, 128, F]

    def forward(self, audio_16k: torch.Tensor) -> torch.Tensor:
        mel = self._compute_log_mel(audio_16k)  # [B, 128, F]
        n_frames = mel.shape[-1]
        # Pad time axis to multiple of 32 for 5-level U-Net pooling
        pad_t = (32 - (n_frames % 32)) % 32
        if pad_t > 0:
            mel_in = F.pad(mel, (0, pad_t))
        else:
            mel_in = mel

        # RMVPE U-Net expects [B, 1, Time, Mel=128]
        x = mel_in.transpose(1, 2).unsqueeze(1)
        x = self.cnn(self.unet(x)).transpose(1, 2).flatten(2)  # [B, T_pad, 384]
        hidden = self.fc(x)[:, :n_frames, :]  # [B, F, 360]

        # Decode 360-bin pitch salience to Hz (ONNX-clean masked local weighted average around peak)
        max_val, max_idx = torch.max(hidden, dim=-1)  # [B, F]
        bins = torch.arange(360, device=hidden.device, dtype=torch.long).view(1, 1, 360)
        local_mask = (torch.abs(bins - max_idx.unsqueeze(-1)) <= 4).to(hidden.dtype)
        w = hidden * local_mask
        cents = torch.sum(w * self.cents_mapping.view(1, 1, 360), dim=-1) / (torch.sum(w, dim=-1) + 1e-8)
        f0 = 10.0 * torch.pow(2.0, cents / 1200.0)
        voiced = (max_val > self.threshold).to(f0.dtype)
        return f0 * voiced

    @classmethod
    def from_checkpoint(cls, ckpt_path: Path, threshold: float = 0.03) -> "RmvpeNet":
        sd = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
        model = cls(threshold=threshold)
        missing, unexpected = model.load_state_dict(sd, strict=False)
        non_buf_missing = [k for k in missing if k not in ("mel_fb", "dft_cos", "dft_sin", "cents_mapping")]
        if non_buf_missing or unexpected:
            raise RuntimeError(f"RmvpeNet mismatch: missing={non_buf_missing[:8]} unexpected={unexpected[:8]}")
        return model.eval()
