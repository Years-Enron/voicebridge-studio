"""Fairseq-free exact PyTorch implementation of HuBERT / ContentVec-768 for ONNX & TensorRT export.

Loads official `hubert_base.pt` directly via a safe stub unpickler (no broken fairseq dependency!)
and verifies 100% parameter matching.
"""

from __future__ import annotations

import pickle
from pathlib import Path
from typing import Dict

import torch
import torch.nn as nn
import torch.nn.functional as F


class _DummyFairseqObj:
    def __init__(self, *args, **kwargs) -> None:
        pass

    def __setstate__(self, state) -> None:
        if isinstance(state, dict):
            self.__dict__.update(state)


class _FairseqFreeUnpickler(pickle.Unpickler):
    def find_class(self, module: str, name: str):
        if module.startswith(("fairseq", "omegaconf")):
            return _DummyFairseqObj
        return super().find_class(module, name)


class _FairseqFreePickle:
    Unpickler = _FairseqFreeUnpickler
    UnpicklingError = pickle.UnpicklingError

    @staticmethod
    def load(file, **kwargs):
        return _FairseqFreeUnpickler(file).load()


class ConvFeatureExtractor(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        specs = [
            (1, 512, 10, 5, True),
            (512, 512, 3, 2, False),
            (512, 512, 3, 2, False),
            (512, 512, 3, 2, False),
            (512, 512, 3, 2, False),
            (512, 512, 2, 2, False),
            (512, 512, 2, 2, False),
        ]
        self.conv_layers = nn.ModuleList()
        for in_c, out_c, k, s, has_norm in specs:
            if has_norm:
                block = nn.Sequential(
                    nn.Conv1d(in_c, out_c, k, stride=s, bias=False),
                    nn.Identity(),
                    nn.GroupNorm(out_c, out_c, affine=True),
                    nn.GELU(),
                )
            else:
                block = nn.Sequential(
                    nn.Conv1d(in_c, out_c, k, stride=s, bias=False),
                    nn.Identity(),
                    nn.Identity(),
                    nn.GELU(),
                )
            self.conv_layers.append(block)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, T] -> [B, 512, T']
        h = x.unsqueeze(1)
        for layer in self.conv_layers:
            h = layer(h)
        return h


class MultiheadSelfAttention(nn.Module):
    def __init__(self, embed_dim: int = 768, num_heads: int = 12) -> None:
        super().__init__()
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.scale = self.head_dim ** -0.5
        self.q_proj = nn.Linear(embed_dim, embed_dim)
        self.k_proj = nn.Linear(embed_dim, embed_dim)
        self.v_proj = nn.Linear(embed_dim, embed_dim)
        self.out_proj = nn.Linear(embed_dim, embed_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, T, C]
        b, t, c = x.shape
        q = self.q_proj(x).view(b, t, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(b, t, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(b, t, self.num_heads, self.head_dim).transpose(1, 2)
        attn = torch.matmul(q * self.scale, k.transpose(-2, -1))
        attn = F.softmax(attn, dim=-1)
        out = torch.matmul(attn, v).transpose(1, 2).contiguous().view(b, t, c)
        return self.out_proj(out)


class TransformerEncoderLayer(nn.Module):
    def __init__(self, embed_dim: int = 768, ffn_dim: int = 3072, num_heads: int = 12) -> None:
        super().__init__()
        self.self_attn = MultiheadSelfAttention(embed_dim, num_heads)
        self.self_attn_layer_norm = nn.LayerNorm(embed_dim)
        self.fc1 = nn.Linear(embed_dim, ffn_dim)
        self.fc2 = nn.Linear(ffn_dim, embed_dim)
        self.final_layer_norm = nn.LayerNorm(embed_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Post-LN (standard HuBERT base)
        x = self.self_attn_layer_norm(x + self.self_attn(x))
        x = self.final_layer_norm(x + self.fc2(F.gelu(self.fc1(x))))
        return x


class ContentVec768(nn.Module):
    """Exact HuBERT-Base / ContentVec-768 producing 100 Hz (upsampled 2x from 50 Hz) 768-dim features."""

    def __init__(self, output_layer: int = 12) -> None:
        super().__init__()
        self.output_layer = output_layer
        self.feature_extractor = ConvFeatureExtractor()
        self.layer_norm = nn.LayerNorm(512)
        self.post_extract_proj = nn.Linear(512, 768)
        self.pos_conv = nn.Conv1d(768, 768, kernel_size=128, padding=64, groups=16)
        self.encoder_layer_norm = nn.LayerNorm(768)
        self.layers = nn.ModuleList([TransformerEncoderLayer(768, 3072, 12) for _ in range(12)])

    def forward(self, audio_16k: torch.Tensor) -> torch.Tensor:
        # audio_16k: [B, T16] (e.g. 3840 -> pad 160 -> 12 frames @ 50Hz -> upsample 2x -> 24 frames @ 100Hz)
        x = F.pad(audio_16k, (80, 80))
        h = self.feature_extractor(x).transpose(1, 2)  # [B, T50, 512]
        h = self.layer_norm(h)
        h = self.post_extract_proj(h)  # [B, T50, 768]

        # Positional conv (even kernel 128 -> remove last sample to match SamePad)
        pos = self.pos_conv(h.transpose(1, 2))[:, :, :-1]
        h = self.encoder_layer_norm(h + F.gelu(pos.transpose(1, 2)))

        for i, layer in enumerate(self.layers):
            h = layer(h)
            if i + 1 == self.output_layer:
                break

        # Upsample 50 Hz -> 100 Hz to align frame-for-frame with RMVPE and RVC v2 48 kHz Synthesizer
        h_100hz = F.interpolate(h.transpose(1, 2), scale_factor=2.0, mode="nearest").transpose(1, 2)
        return h_100hz

    @classmethod
    def from_fairseq_checkpoint(cls, ckpt_path: Path, output_layer: int = 12) -> "ContentVec768":
        obj = torch.load(str(ckpt_path), map_location="cpu", weights_only=False, pickle_module=_FairseqFreePickle)
        raw_sd: Dict[str, torch.Tensor] = obj["model"] if "model" in obj else obj
        model = cls(output_layer=output_layer)

        mapped: Dict[str, torch.Tensor] = {}
        for k, v in raw_sd.items():
            if k.startswith("feature_extractor.") or k.startswith("layer_norm.") or k.startswith("post_extract_proj."):
                mapped[k] = v
            elif k == "encoder.layer_norm.weight":
                mapped["encoder_layer_norm.weight"] = v
            elif k == "encoder.layer_norm.bias":
                mapped["encoder_layer_norm.bias"] = v
            elif k.startswith("encoder.layers."):
                mapped[k[len("encoder."):]] = v

        # Fuse weight_norm (weight_g, weight_v) on encoder.pos_conv.0 into static Conv1d weight for clean ONNX export
        wg = raw_sd["encoder.pos_conv.0.weight_g"]
        wv = raw_sd["encoder.pos_conv.0.weight_v"]
        norm = torch.norm(wv, dim=(0, 1), keepdim=True) + 1e-12
        mapped["pos_conv.weight"] = wg * (wv / norm)
        mapped["pos_conv.bias"] = raw_sd["encoder.pos_conv.0.bias"]

        missing, unexpected = model.load_state_dict(mapped, strict=False)
        if missing:
            raise RuntimeError(f"ContentVec768 missing keys when loading {ckpt_path}: {missing}")
        if unexpected:
            raise RuntimeError(f"ContentVec768 unexpected keys: {unexpected}")
        return model.eval()
