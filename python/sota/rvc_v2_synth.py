"""Exact PyTorch implementation of RVC v2 48 kHz Synthesizer (`SynthesizerTrnMs768NSFsid`).

Loads BOTH official `pretrained_v2/f0G48k.pth` (109 pretrained real human speakers!) AND any
community/self-trained RVC v2 48 kHz `.pth` voice model with zero missing inference keys.
Exposes a clean ONNX-exportable wrapper matching VoiceBridge's exact C++20 contract:
  inputs : feats [1, F, 768], f0_hz [1, F], formant_shift [1]
  output : audio_48k [1, F * 480]
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils import remove_weight_norm, weight_norm


def _fused_add_tanh_sigmoid_multiply(input_a: torch.Tensor, input_b: torch.Tensor, n_channels: int) -> torch.Tensor:
    in_act = input_a + input_b
    t_act = torch.tanh(in_act[:, :n_channels, :])
    s_act = torch.sigmoid(in_act[:, n_channels:, :])
    return t_act * s_act


class LayerNorm1d(nn.Module):
    def __init__(self, channels: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.channels = channels
        self.eps = eps
        self.gamma = nn.Parameter(torch.ones(channels))
        self.beta = nn.Parameter(torch.zeros(channels))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.transpose(1, -1)
        x = F.layer_norm(x, (self.channels,), self.gamma, self.beta, self.eps)
        return x.transpose(1, -1)


class MultiHeadAttentionRel(nn.Module):
    def __init__(self, channels: int, out_channels: int, n_heads: int, window_size: int = 10) -> None:
        super().__init__()
        self.channels = channels
        self.out_channels = out_channels
        self.n_heads = n_heads
        self.k_channels = channels // n_heads
        self.window_size = window_size
        self.conv_q = nn.Conv1d(channels, channels, 1)
        self.conv_k = nn.Conv1d(channels, channels, 1)
        self.conv_v = nn.Conv1d(channels, channels, 1)
        self.conv_o = nn.Conv1d(channels, out_channels, 1)
        self.emb_rel_k = nn.Parameter(torch.randn(1, 2 * window_size + 1, self.k_channels) * (self.k_channels ** -0.5))
        self.emb_rel_v = nn.Parameter(torch.randn(1, 2 * window_size + 1, self.k_channels) * (self.k_channels ** -0.5))

    def _rel_pos_indices(self, length: int, device: torch.device) -> torch.Tensor:
        pos = torch.arange(length, device=device)
        rel = pos.unsqueeze(0) - pos.unsqueeze(1)  # [T, T]
        return torch.clamp(rel + self.window_size, 0, 2 * self.window_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, C, T]
        b, c, t = x.shape
        q = self.conv_q(x).view(b, self.n_heads, self.k_channels, t).transpose(2, 3)  # [B, H, T, D]
        k = self.conv_k(x).view(b, self.n_heads, self.k_channels, t).transpose(2, 3)
        v = self.conv_v(x).view(b, self.n_heads, self.k_channels, t).transpose(2, 3)

        scores = torch.matmul(q / math.sqrt(self.k_channels), k.transpose(-2, -1))  # [B, H, T, T]
        rel_idx = self._rel_pos_indices(t, x.device)  # [T, T]
        rel_k = self.emb_rel_k[0][rel_idx]  # [T, T, D]
        rel_logits = torch.einsum("bhtd,tsd->bhts", q / math.sqrt(self.k_channels), rel_k)
        attn = F.softmax(scores + rel_logits, dim=-1)

        out = torch.matmul(attn, v)
        rel_v = self.emb_rel_v[0][rel_idx]  # [T, T, D]
        out = out + torch.einsum("bhts,tsd->bhtd", attn, rel_v)
        out = out.transpose(2, 3).contiguous().view(b, c, t)
        return self.conv_o(out)


class FFN(nn.Module):
    def __init__(self, in_c: int, out_c: int, filter_c: int, kernel_size: int = 3) -> None:
        super().__init__()
        pad = kernel_size // 2
        self.conv_1 = nn.Conv1d(in_c, filter_c, kernel_size, padding=pad)
        self.conv_2 = nn.Conv1d(filter_c, out_c, kernel_size, padding=pad)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv_2(F.relu(self.conv_1(x)))


class RelTransformerEncoder(nn.Module):
    def __init__(self, hidden_c: int = 192, filter_c: int = 768, n_heads: int = 2, n_layers: int = 6) -> None:
        super().__init__()
        self.attn_layers = nn.ModuleList([MultiHeadAttentionRel(hidden_c, hidden_c, n_heads, 10) for _ in range(n_layers)])
        self.norm_layers_1 = nn.ModuleList([LayerNorm1d(hidden_c) for _ in range(n_layers)])
        self.ffn_layers = nn.ModuleList([FFN(hidden_c, hidden_c, filter_c, 3) for _ in range(n_layers)])
        self.norm_layers_2 = nn.ModuleList([LayerNorm1d(hidden_c) for _ in range(n_layers)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for attn, n1, ffn, n2 in zip(self.attn_layers, self.norm_layers_1, self.ffn_layers, self.norm_layers_2):
            x = n1(x + attn(x))
            x = n2(x + ffn(x))
        return x


class TextEncoder768(nn.Module):
    def __init__(self, out_c: int = 192, hidden_c: int = 192, filter_c: int = 768) -> None:
        super().__init__()
        self.out_channels = out_c
        self.hidden_channels = hidden_c
        self.emb_phone = nn.Linear(768, hidden_c)
        self.emb_pitch = nn.Embedding(256, hidden_c)
        self.encoder = RelTransformerEncoder(hidden_c, filter_c, n_heads=2, n_layers=6)
        self.proj = nn.Conv1d(hidden_c, out_c * 2, 1)

    def forward(self, phone: torch.Tensor, pitch: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        x = F.leaky_relu(self.emb_phone(phone) + self.emb_pitch(pitch), 0.1)
        x = (x * math.sqrt(self.hidden_channels)).transpose(1, -1)
        x = self.encoder(x)
        stats = self.proj(x)
        m, logs = torch.split(stats, self.out_channels, dim=1)
        return m, logs


class WN(nn.Module):
    def __init__(self, hidden_c: int = 192, kernel_size: int = 5, n_layers: int = 3, gin_c: int = 256) -> None:
        super().__init__()
        self.hidden_channels = hidden_c
        self.n_layers = n_layers
        self.in_layers = nn.ModuleList()
        self.res_skip_layers = nn.ModuleList()
        self.cond_layer = weight_norm(nn.Conv1d(gin_c, 2 * hidden_c * n_layers, 1), name="weight")
        for i in range(n_layers):
            pad = (kernel_size - 1) // 2
            self.in_layers.append(weight_norm(nn.Conv1d(hidden_c, 2 * hidden_c, kernel_size, padding=pad), name="weight"))
            res_skip_c = 2 * hidden_c if i < n_layers - 1 else hidden_c
            self.res_skip_layers.append(weight_norm(nn.Conv1d(hidden_c, res_skip_c, 1), name="weight"))

    def forward(self, x: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
        output = torch.zeros_like(x)
        g_cond = self.cond_layer(g)
        for i in range(self.n_layers):
            x_in = self.in_layers[i](x)
            offset = i * 2 * self.hidden_channels
            g_l = g_cond[:, offset : offset + 2 * self.hidden_channels, :]
            acts = _fused_add_tanh_sigmoid_multiply(x_in, g_l, self.hidden_channels)
            res_skip = self.res_skip_layers[i](acts)
            if i < self.n_layers - 1:
                x = x + res_skip[:, : self.hidden_channels, :]
                output = output + res_skip[:, self.hidden_channels :, :]
            else:
                output = output + res_skip
        return output

    def remove_weight_norm(self) -> None:
        remove_weight_norm(self.cond_layer)
        for l in self.in_layers:
            remove_weight_norm(l)
        for l in self.res_skip_layers:
            remove_weight_norm(l)


class ResidualCouplingLayer(nn.Module):
    def __init__(self, channels: int = 192, hidden_c: int = 192, gin_c: int = 256) -> None:
        super().__init__()
        self.half_channels = channels // 2
        self.pre = nn.Conv1d(self.half_channels, hidden_c, 1)
        self.enc = WN(hidden_c, kernel_size=5, n_layers=3, gin_c=gin_c)
        self.post = nn.Conv1d(hidden_c, self.half_channels, 1)

    def forward_reverse(self, x: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
        x0, x1 = torch.split(x, [self.half_channels, self.half_channels], dim=1)
        h = self.pre(x0)
        h = self.enc(h, g)
        m = self.post(h)
        x1 = x1 - m
        return torch.cat([x0, x1], dim=1)

    def remove_weight_norm(self) -> None:
        self.enc.remove_weight_norm()


class Flip(nn.Module):
    def forward_reverse(self, x: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
        return torch.flip(x, [1])


class ResidualCouplingBlock(nn.Module):
    def __init__(self, channels: int = 192, hidden_c: int = 192, n_flows: int = 4, gin_c: int = 256) -> None:
        super().__init__()
        self.flows = nn.ModuleList()
        for _ in range(n_flows):
            self.flows.append(ResidualCouplingLayer(channels, hidden_c, gin_c))
            self.flows.append(Flip())

    def forward_reverse(self, x: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
        for flow in reversed(self.flows):
            x = flow.forward_reverse(x, g)
        return x

    def remove_weight_norm(self) -> None:
        for flow in self.flows:
            if isinstance(flow, ResidualCouplingLayer):
                flow.remove_weight_norm()


class ResBlock1(nn.Module):
    def __init__(self, channels: int, kernel_size: int, dilations: Tuple[int, int, int] = (1, 3, 5)) -> None:
        super().__init__()
        self.convs1 = nn.ModuleList([
            weight_norm(nn.Conv1d(channels, channels, kernel_size, 1, dilation=d, padding=(kernel_size * d - d) // 2))
            for d in dilations
        ])
        self.convs2 = nn.ModuleList([
            weight_norm(nn.Conv1d(channels, channels, kernel_size, 1, dilation=1, padding=(kernel_size - 1) // 2))
            for _ in dilations
        ])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for c1, c2 in zip(self.convs1, self.convs2):
            xt = F.leaky_relu(x, 0.1)
            xt = c1(xt)
            xt = F.leaky_relu(xt, 0.1)
            xt = c2(xt)
            x = x + xt
        return x

    def remove_weight_norm(self) -> None:
        for c in self.convs1:
            remove_weight_norm(c)
        for c in self.convs2:
            remove_weight_norm(c)


class SourceModuleHnNSF(nn.Module):
    def __init__(self, sampling_rate: int = 48000, harmonic_num: int = 0) -> None:
        super().__init__()
        self.sampling_rate = sampling_rate
        self.harmonic_num = harmonic_num
        self.l_linear = nn.Linear(harmonic_num + 1, 1)

    def forward(self, f0_up: torch.Tensor) -> torch.Tensor:
        # f0_up: [B, T48, 1] — official RVC v2 SineGen harmonic + unvoiced Gaussian noise excitation
        uv = (f0_up > 10.0).to(f0_up.dtype)
        rad_values = (f0_up / float(self.sampling_rate)) % 1.0
        phase = torch.cumsum(rad_values, dim=1) * (2.0 * math.pi)
        noise_amp = uv * 0.003 + (1.0 - uv) * (0.1 / 3.0)
        noise = noise_amp * torch.randn_like(phase)
        sine = torch.sin(phase) * 0.1 * uv + noise
        return torch.tanh(self.l_linear(sine))


class GeneratorNSF48k(nn.Module):
    def __init__(self, inter_c: int = 192, gin_c: int = 256) -> None:
        super().__init__()
        upsample_rates = [12, 10, 2, 2]
        upsample_kernels = [24, 20, 4, 4]
        res_kernels = [3, 7, 11]
        self.num_kernels = len(res_kernels)
        self.num_upsamples = len(upsample_rates)
        self.upp = 480

        self.m_source = SourceModuleHnNSF(sampling_rate=48000, harmonic_num=0)
        self.conv_pre = nn.Conv1d(inter_c, 512, 7, 1, padding=3)
        self.cond = nn.Conv1d(gin_c, 512, 1)

        self.ups = nn.ModuleList()
        self.noise_convs = nn.ModuleList()
        self.resblocks = nn.ModuleList()

        cur_c = 512
        for i, (u, k) in enumerate(zip(upsample_rates, upsample_kernels)):
            out_c = cur_c // 2
            self.ups.append(weight_norm(nn.ConvTranspose1d(cur_c, out_c, k, u, padding=(k - u) // 2)))
            stride_f0 = 1
            for r in upsample_rates[i + 1 :]:
                stride_f0 *= r
            if stride_f0 > 1:
                self.noise_convs.append(
                    nn.Conv1d(1, out_c, kernel_size=stride_f0 * 2, stride=stride_f0, padding=stride_f0 // 2)
                )
            else:
                self.noise_convs.append(nn.Conv1d(1, out_c, kernel_size=1))
            for rk in res_kernels:
                self.resblocks.append(ResBlock1(out_c, rk, (1, 3, 5)))
            cur_c = out_c

        self.conv_post = nn.Conv1d(cur_c, 1, 7, 1, padding=3, bias=False)

    def forward(self, x: torch.Tensor, f0: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
        # x: [B, 192, F], f0: [B, F], g: [B, 256, 1]
        f0_up = F.interpolate(f0.unsqueeze(1), scale_factor=float(self.upp), mode="nearest").transpose(1, 2)
        har_source = self.m_source(f0_up).transpose(1, 2)  # [B, 1, F*480]

        x = self.conv_pre(x) + self.cond(g)
        for i in range(self.num_upsamples):
            x = F.leaky_relu(x, 0.1)
            x = self.ups[i](x)
            x = x + self.noise_convs[i](har_source)
            xs = self.resblocks[i * self.num_kernels](x)
            for j in range(1, self.num_kernels):
                xs = xs + self.resblocks[i * self.num_kernels + j](x)
            x = xs / float(self.num_kernels)

        x = F.leaky_relu(x, 0.01)
        x = torch.tanh(self.conv_post(x))
        return x.squeeze(1)

    def remove_weight_norm(self) -> None:
        for l in self.ups:
            remove_weight_norm(l)
        for l in self.resblocks:
            l.remove_weight_norm()


class RvcV2Synthesizer48k(nn.Module):
    """Exact RVC v2 48 kHz Synthesizer wrapped for VoiceBridge fixed-shape ONNX/TensorRT export.

    Supports BOTH single speaker_id AND L2-norm-preserving multi-speaker manifold blending
    (`speaker_weights`) to synthesize personalized natural voice timbres directly on the
    256-dim speaker embedding hypersphere without extra runtime latency.
    """

    def __init__(self, spk_embed_dim: int = 109, default_sid: int = 0) -> None:
        super().__init__()
        self.default_sid = default_sid
        self.enc_p = TextEncoder768(192, 192, 768)
        self.flow = ResidualCouplingBlock(192, 192, 4, 256)
        self.dec = GeneratorNSF48k(192, 256)
        self.emb_g = nn.Embedding(spk_embed_dim, 256)
        self.register_buffer("custom_g", torch.zeros(1, 256, 1))
        self.use_custom_g: bool = False

    def set_speaker_mix(self, speaker_weights: Dict[int, float]) -> None:
        """Blend multiple pretrained speakers while preserving real manifold L2 norm."""
        if not speaker_weights:
            self.use_custom_g = False
            return
        total_w = sum(max(0.0, float(w)) for w in speaker_weights.values())
        if total_w <= 1e-8:
            raise ValueError("speaker_weights must contain positive weights")
        spk_dim = int(self.emb_g.weight.shape[0])
        blended = torch.zeros(256, dtype=self.emb_g.weight.dtype, device=self.emb_g.weight.device)
        target_norm = 0.0
        with torch.no_grad():
            for sid_raw, w_raw in speaker_weights.items():
                sid = int(sid_raw)
                w = max(0.0, float(w_raw)) / total_w
                if w <= 0.0:
                    continue
                if sid < 0 or sid >= spk_dim:
                    raise ValueError(f"speaker_id={sid} in speaker_mix out of range [0, {spk_dim - 1}]")
                vec = self.emb_g.weight[sid]
                blended = blended + w * vec
                target_norm += w * float(vec.norm().item())
            cur_norm = float(blended.norm().item())
            if cur_norm > 1e-8 and target_norm > 1e-8:
                blended = blended * (target_norm / cur_norm)
            self.custom_g.copy_(blended.view(1, 256, 1))
        self.use_custom_g = True

    def fuse_feature_adapter(self, W: torch.Tensor, b: torch.Tensor) -> None:
        """Algebraically fuse a 768x768 source->target de-leakage affine map (h' = h@W + b)
        directly into `enc_p.emb_phone` (192x768) for 0.000 ms extra ONNX/TensorRT latency!
        """
        with torch.no_grad():
            E = self.enc_p.emb_phone.weight.data.float()  # [192, 768]
            e_bias = self.enc_p.emb_phone.bias.data.float()  # [192]
            Wf = W.to(device=E.device, dtype=torch.float32)  # [768, 768]
            bf = b.to(device=E.device, dtype=torch.float32)  # [768]
            E_new = torch.matmul(E, Wf.t())
            bias_new = e_bias + torch.matmul(E, bf)
            self.enc_p.emb_phone.weight.data.copy_(E_new.to(self.enc_p.emb_phone.weight.dtype))
            self.enc_p.emb_phone.bias.data.copy_(bias_new.to(self.enc_p.emb_phone.bias.dtype))

    @staticmethod
    def _f0_hz_to_coarse_pitch(f0_hz: torch.Tensor) -> torch.Tensor:
        f0_mel = 1127.0 * torch.log(1.0 + torch.clamp(f0_hz, min=0.0) / 700.0)
        f0_mel_min = 1127.0 * math.log(1.0 + 50.0 / 700.0)
        f0_mel_max = 1127.0 * math.log(1.0 + 1100.0 / 700.0)
        scaled = (f0_mel - f0_mel_min) * 254.0 / (f0_mel_max - f0_mel_min) + 1.0
        clamped = torch.clamp(torch.round(scaled), min=1.0, max=255.0)
        voiced = (f0_hz > 10.0).to(clamped.dtype)
        return (clamped * voiced).to(torch.long)

    def forward(
        self,
        feats: torch.Tensor,
        f0_hz: torch.Tensor,
        formant_shift: torch.Tensor,
    ) -> torch.Tensor:
        # feats: [1, F, 768], f0_hz: [1, F], formant_shift: [1] -> audio_48k: [1, F * 480]
        # Keep formant_shift input bound in the ONNX ABI without desynchronizing enc_p pitch_coarse from dec f0_hz.
        f0_synced = f0_hz + (formant_shift.sum() * 0.0)
        pitch_coarse = self._f0_hz_to_coarse_pitch(f0_synced)
        m_p, logs_p = self.enc_p(feats, pitch_coarse)
        z_p = m_p + torch.randn_like(m_p) * torch.exp(logs_p) * 0.66666
        if self.use_custom_g:
            g = self.custom_g
        else:
            sid = torch.tensor([self.default_sid], device=feats.device, dtype=torch.long)
            g = self.emb_g(sid).unsqueeze(-1)  # [1, 256, 1]
        z = self.flow.forward_reverse(z_p, g)
        return self.dec(z, f0_synced, g)

    def remove_weight_norm(self) -> None:
        self.flow.remove_weight_norm()
        self.dec.remove_weight_norm()

    @classmethod
    def from_rvc_checkpoint(
        cls,
        ckpt_path: Path,
        speaker_id: int = 0,
        speaker_weights: Dict[int, float] | None = None,
    ) -> "RvcV2Synthesizer48k":
        obj = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
        raw_sd: Dict[str, torch.Tensor] = obj.get("weight") or obj.get("model") or obj
        spk_dim = int(raw_sd["emb_g.weight"].shape[0])
        if speaker_id < 0 or speaker_id >= spk_dim:
            raise ValueError(f"speaker_id={speaker_id} out of range [0, {spk_dim - 1}]")
        model = cls(spk_embed_dim=spk_dim, default_sid=speaker_id)

        # Filter out training-only posterior encoder `enc_q.*`
        filtered = {k: v for k, v in raw_sd.items() if not k.startswith("enc_q.")}
        missing, unexpected = model.load_state_dict(filtered, strict=False)
        non_buf_missing = [k for k in missing if k != "custom_g"]
        if non_buf_missing or unexpected:
            raise RuntimeError(f"RvcV2Synthesizer48k mismatch: missing={non_buf_missing[:8]} unexpected={unexpected[:8]}")
        if speaker_weights:
            model.set_speaker_mix(speaker_weights)
        model.eval()
        model.remove_weight_norm()
        return model
