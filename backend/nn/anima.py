# https://github.com/Comfy-Org/ComfyUI/blob/master/comfy/text_encoders/anima.py
# https://github.com/Comfy-Org/ComfyUI/blob/master/comfy/ldm/cosmos/predict2.py
# https://github.com/Comfy-Org/ComfyUI/blob/master/comfy/ldm/cosmos/position_embedding.py

# Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# References: https://github.com/nvidia-cosmos/cosmos-predict2

import math
from typing import Final, Optional

import torch
import torch.nn.functional as F
from einops import rearrange, repeat
from einops.layers.torch import Rearrange
from torch import nn
from torchvision.transforms import InterpolationMode, functional

from backend.args import args as cmd_args, dynamic_args
from backend.attention import attention_function
from backend.memory_management import is_device_mps
from backend.operations import (
    main_stream_worker,
    scaled_dot_product_attention,
    weights_manual_cast,
)
from backend.quant_ops import QuantizedTensor, TensorWiseINT8Layout, ck
from backend.utils import pad_to_patch_size

BLOCK_MAPPINGS: Final[dict[tuple[int, int], list[int]]] = {
    (28, 40): [0, 1, 1, 2, 3, 3, 4, 5, 5, 6, 7, 7, 8, 9, 9, 10, 11, 11, 12, 13, 14, 14, 15, 16, 16, 17, 18, 18, 19, 20, 20, 21, 22, 22, 23, 24, 24, 25, 26, 27],
    (28, 52): [0, 1, 1, 1, 2, 3, 3, 3, 4, 5, 5, 5, 6, 7, 7, 7, 8, 9, 9, 9, 10, 11, 11, 11, 12, 13, 14, 14, 14, 15, 16, 16, 16, 17, 18, 18, 18, 19, 20, 20, 20, 21, 22, 22, 22, 23, 24, 24, 24, 25, 26, 27],
    (40, 52): [0, 1, 2, 2, 3, 4, 5, 5, 6, 7, 8, 8, 9, 10, 11, 11, 12, 13, 14, 14, 15, 16, 17, 17, 18, 19, 20, 20, 21, 22, 23, 23, 24, 25, 26, 26, 27, 28, 29, 29, 30, 31, 32, 32, 33, 34, 35, 35, 36, 37, 38, 39],
}


def _fn(x: torch.Tensor, _norm: nn.Module, y: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
    if x.is_cuda and x.ndim == 3 and x.dtype in (torch.bfloat16, torch.float16) and y.dtype == x.dtype and z.dtype == x.dtype and (y.ndim == 1 or (y.ndim == 3 and y.shape[1] == 1)):
        return ck.adaln(x, y, z, _norm.eps)
    return torch.addcmul(z, _norm(x), 1 + y)


def _linear_gated_residual(
    linear: nn.Module,
    x: torch.Tensor,
    residual: torch.Tensor,
    gate: torch.Tensor,
    input_act: Optional[str] = None,
) -> torch.Tensor:
    weight = getattr(linear, "weight", None)
    if (
        gate.ndim == 1
        and x.is_cuda
        and residual.dtype == x.dtype
        and gate.dtype == x.dtype
        and isinstance(weight, QuantizedTensor)
        and weight._layout_cls == "TensorWiseINT8Layout"
        and not getattr(weight._params, "transposed", False)
        and not getattr(linear, "_full_precision_mm", False)
        and not getattr(linear, "forge_force_cast_weights", False)
        and len(getattr(linear, "weight_function", ())) == 0
        and len(getattr(linear, "bias_function", ())) == 0
    ):
        if weight.device == x.device and getattr(linear, "bias", None) is None:
            qdata, scale = TensorWiseINT8Layout.get_plain_tensors(weight)
            out_2d = ck.int8_linear(
                x.reshape(-1, x.shape[-1]),
                qdata,
                scale,
                None,
                x.dtype,
                convrot=getattr(weight._params, "convrot", False),
                convrot_groupsize=getattr(weight._params, "convrot_groupsize", 256),
                input_act=input_act,
                residual=residual.reshape(-1, residual.shape[-1]),
                residual_scale=gate,
            )
            return out_2d.view(residual.shape)

        w_cast, bias, signal = weights_manual_cast(linear, x=None, dtype=weight.dtype, device=x.device, bias_dtype=x.dtype)
        w_cast = w_cast.to(dtype=x.dtype)
        with main_stream_worker(w_cast, bias, signal):
            if isinstance(w_cast, QuantizedTensor):
                qdata, scale = TensorWiseINT8Layout.get_plain_tensors(w_cast)
                out_2d = ck.int8_linear(
                    x.reshape(-1, x.shape[-1]),
                    qdata,
                    scale,
                    bias,
                    x.dtype,
                    convrot=getattr(w_cast._params, "convrot", False),
                    convrot_groupsize=getattr(w_cast._params, "convrot_groupsize", 256),
                    input_act=input_act,
                    residual=residual.reshape(-1, residual.shape[-1]),
                    residual_scale=gate,
                )
                return out_2d.view(residual.shape)

    if input_act == "gelu_tanh":
        x = F.gelu(x)
    out = linear(x)
    return torch.addcmul(residual, gate.to(residual.dtype), out.to(residual.dtype))


# region DiT


class VideoRopePosition3DEmb(nn.Module):
    def __init__(self, head_dim: int, h_extrapolation_ratio: float, w_extrapolation_ratio: float, t_extrapolation_ratio: float):
        super().__init__()

        dim = head_dim
        dim_h = dim // 6 * 2
        dim_w = dim_h
        dim_t = dim - 2 * dim_h
        assert dim == dim_h + dim_w + dim_t

        self.register_buffer(
            "dim_spatial_range",
            torch.arange(0, dim_h, 2)[: (dim_h // 2)].float() / dim_h,
            persistent=False,
        )
        self.register_buffer(
            "dim_temporal_range",
            torch.arange(0, dim_t, 2)[: (dim_t // 2)].float() / dim_t,
            persistent=False,
        )

        self.h_ntk_factor = h_extrapolation_ratio ** (dim_h / (dim_h - 2))
        self.w_ntk_factor = w_extrapolation_ratio ** (dim_w / (dim_w - 2))
        self.t_ntk_factor = t_extrapolation_ratio ** (dim_t / (dim_t - 2))
        self._rope_cache: dict[tuple[int, int, int, torch.device], torch.Tensor] = {}

    def _apply(self, fn):
        self._rope_cache.clear()
        return super()._apply(fn)

    def forward(self, x_B_T_H_W_C: torch.Tensor, device: torch.device) -> torch.Tensor:
        _, T, H, W, _ = x_B_T_H_W_C.shape
        cache_key = (T, H, W, device)
        cached = self._rope_cache.get(cache_key)
        if cached is not None:
            return cached

        h_theta = 10000.0 * self.h_ntk_factor
        w_theta = 10000.0 * self.w_ntk_factor
        t_theta = 10000.0 * self.t_ntk_factor

        h_spatial_freqs = 1.0 / (h_theta ** self.dim_spatial_range.to(dtype=torch.float16, device=device))
        w_spatial_freqs = 1.0 / (w_theta ** self.dim_spatial_range.to(dtype=torch.float16, device=device))
        temporal_freqs = 1.0 / (t_theta ** self.dim_temporal_range.to(dtype=torch.float16, device=device))

        seq = torch.arange(max(H, W, T), dtype=torch.float, device=device)
        half_emb_h = torch.outer(seq[:H].to(device=device), h_spatial_freqs)
        half_emb_w = torch.outer(seq[:W].to(device=device), w_spatial_freqs)

        half_emb_t = torch.outer(seq[:T].to(device=device), temporal_freqs)

        half_emb_h = torch.stack([torch.cos(half_emb_h), -torch.sin(half_emb_h), torch.sin(half_emb_h), torch.cos(half_emb_h)], dim=-1)
        half_emb_w = torch.stack([torch.cos(half_emb_w), -torch.sin(half_emb_w), torch.sin(half_emb_w), torch.cos(half_emb_w)], dim=-1)
        half_emb_t = torch.stack([torch.cos(half_emb_t), -torch.sin(half_emb_t), torch.sin(half_emb_t), torch.cos(half_emb_t)], dim=-1)

        em_T_H_W_D = torch.cat(
            [
                repeat(half_emb_t, "t d x -> t h w d x", h=H, w=W),
                repeat(half_emb_h, "h d x -> t h w d x", t=T, w=W),
                repeat(half_emb_w, "w d x -> t h w d x", t=T, h=H),
            ],
            dim=-2,
        )

        out = rearrange(em_T_H_W_D, "t h w d (i j) -> (t h w) d i j", i=2, j=2).float().unsqueeze(1).unsqueeze(0).contiguous()
        if len(self._rope_cache) >= 8:
            self._rope_cache.pop(next(iter(self._rope_cache)))
        self._rope_cache[cache_key] = out
        return out


class GPT2FeedForward(nn.Module):
    def __init__(self, d_model: int, d_ff: int):
        super().__init__()
        self.activation = nn.GELU()
        self.layer1 = nn.Linear(d_model, d_ff, bias=False)
        self.layer2 = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.layer1(x)
        x = self.activation(x)
        x = self.layer2(x)
        return x

    def forward_gated_residual(self, x: torch.Tensor, residual: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
        h = self.layer1(x)
        return _linear_gated_residual(self.layer2, h, residual, gate, input_act="gelu_tanh")


class SelfCrossAttention(nn.Module):
    def __init__(self, query_dim: int, context_dim: Optional[int] = None, n_heads: int = 8, head_dim: int = 64, dropout: float = 0.0):
        super().__init__()
        self.is_SelfAttn = context_dim is None

        inner_dim = head_dim * n_heads

        self.n_heads = n_heads
        self.head_dim = head_dim
        self.context_dim = context_dim or query_dim

        self.q_proj = nn.Linear(query_dim, inner_dim, bias=False)
        self.q_norm = nn.RMSNorm(self.head_dim, eps=1e-6)

        self.k_proj = nn.Linear(self.context_dim, inner_dim, bias=False)
        self.k_norm = nn.RMSNorm(self.head_dim, eps=1e-6)

        self.v_proj = nn.Linear(self.context_dim, inner_dim, bias=False)
        self.v_norm = nn.Identity()

        self.output_proj = nn.Linear(inner_dim, query_dim, bias=False)
        self.output_dropout = nn.Dropout(dropout) if dropout > 1e-4 else nn.Identity()
        self.has_dropout = dropout > 1e-4

        self.qkv_proj: Optional[nn.Module] = None
        self._cached_kv: Optional[tuple[torch.Tensor, torch.Tensor]] = None

    def _apply(self, fn):
        self._cached_kv = None
        return super()._apply(fn)

    def fuse_qkv(self) -> bool:
        if not self.is_SelfAttn or self.qkv_proj is not None:
            return False
        if self.q_proj is None or self.k_proj is None or self.v_proj is None:
            return False
        if any(getattr(m, "bias", None) is not None for m in (self.q_proj, self.k_proj, self.v_proj)):
            return False

        qw, kw, vw = self.q_proj.weight, self.k_proj.weight, self.v_proj.weight
        if isinstance(qw, QuantizedTensor) and isinstance(kw, QuantizedTensor) and isinstance(vw, QuantizedTensor):
            if not (qw._layout_cls == kw._layout_cls == vw._layout_cls == "TensorWiseINT8Layout"):
                return False
            qp, kp, vp = qw._params, kw._params, vw._params
            if not (qp.convrot == kp.convrot == vp.convrot and qp.convrot_groupsize == kp.convrot_groupsize == vp.convrot_groupsize):
                return False
            if getattr(qp, "transposed", False) or getattr(kp, "transposed", False) or getattr(vp, "transposed", False):
                return False
            if qp.scale.ndim != 2 or kp.scale.ndim != 2 or vp.scale.ndim != 2:
                return False
            qdata = torch.cat((qw._qdata, kw._qdata, vw._qdata), dim=0).contiguous()
            scale = torch.cat((qp.scale, kp.scale, vp.scale), dim=0).contiguous()
            params = TensorWiseINT8Layout.Params(
                scale=scale,
                orig_dtype=qp.orig_dtype,
                orig_shape=tuple(qdata.shape),
                is_weight=True,
                convrot=qp.convrot,
                convrot_groupsize=qp.convrot_groupsize,
            )
            fused_weight = QuantizedTensor(qdata, "TensorWiseINT8Layout", params)
        elif not isinstance(qw, QuantizedTensor) and not isinstance(kw, QuantizedTensor) and not isinstance(vw, QuantizedTensor):
            if not (qw.dtype == kw.dtype == vw.dtype and qw.device == kw.device == vw.device):
                return False
            fused_weight = torch.cat((qw.data, kw.data, vw.data), dim=0).contiguous()
        else:
            return False

        fused_mod = self.q_proj
        fused_mod.out_features = fused_weight.shape[0]
        if hasattr(fused_mod, "_orig_shape"):
            fused_mod._orig_shape = tuple(fused_weight.shape)
        fused_mod.weight = nn.Parameter(fused_weight, requires_grad=False)
        self.qkv_proj = fused_mod
        self.q_proj = None
        self.k_proj = None
        self.v_proj = None
        return True

    def compute_qkv(
        self,
        x: torch.Tensor,
        context: Optional[torch.Tensor] = None,
        rope_emb: Optional[torch.Tensor] = None,
        reuse_kv: bool = False,
        kv_slice: Optional[slice | list[int]] = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B, L, _ = x.shape
        H, D = self.n_heads, self.head_dim

        if self.is_SelfAttn:
            if self.qkv_proj is not None:
                q, k, v = self.qkv_proj(x).chunk(3, dim=-1)
                q = q.reshape(B, L, H, D)
                k = k.reshape(B, L, H, D)
                v = v.reshape(B, L, H, D)
            else:
                q = self.q_proj(x).view(B, L, H, D)
                k = self.k_proj(x).view(B, L, H, D)
                v = self.v_proj(x).view(B, L, H, D)

            if rope_emb is not None:
                q_scale, _, q_offload_stream = weights_manual_cast(self.q_norm, q)
                k_scale, _, k_offload_stream = weights_manual_cast(self.k_norm, k)
                with main_stream_worker(q_scale, None, q_offload_stream), main_stream_worker(k_scale, None, k_offload_stream):
                    q, k = ck.rms_rope_split_half(q, k, rope_emb, q_scale, k_scale, self.q_norm.eps)
            else:
                q = self.q_norm(q)
                k = self.k_norm(k)

            return q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)

        q = self.q_norm(self.q_proj(x).view(B, L, H, D)).transpose(1, 2)
        cached = self._cached_kv
        if reuse_kv and cached is not None and cached[0].dtype == q.dtype and cached[0].device == q.device:
            k_full, v_full = cached
            if kv_slice is None:
                k, v = k_full, v_full
            elif isinstance(kv_slice, slice):
                k, v = k_full[kv_slice], v_full[kv_slice]
            else:
                k, v = k_full[kv_slice].contiguous(), v_full[kv_slice].contiguous()
        else:
            src = x if context is None else context
            if src.dtype != q.dtype:
                src = src.to(q.dtype)
            k = self.k_norm(self.k_proj(src).reshape(B, -1, H, D)).transpose(1, 2).contiguous()
            v = self.v_proj(src).reshape(B, -1, H, D).transpose(1, 2).contiguous()
            if context is not None and kv_slice is None:
                self._cached_kv = (k, v)
        return q, k, v

    def forward(
        self,
        x: torch.Tensor,
        context: Optional[torch.Tensor] = None,
        rope_emb: Optional[torch.Tensor] = None,
        transformer_options: Optional[dict] = {},
        reuse_kv: bool = False,
        kv_slice: Optional[slice | list[int]] = None,
    ) -> torch.Tensor:
        q, k, v = self.compute_qkv(x, context, rope_emb=rope_emb, reuse_kv=reuse_kv, kv_slice=kv_slice)
        result = attention_function(q, k, v, self.n_heads, skip_reshape=True, transformer_options=transformer_options)
        return self.output_dropout(self.output_proj(result))

    def forward_gated_residual(
        self,
        x: torch.Tensor,
        residual: torch.Tensor,
        gate: torch.Tensor,
        context: Optional[torch.Tensor] = None,
        rope_emb: Optional[torch.Tensor] = None,
        transformer_options: Optional[dict] = {},
        reuse_kv: bool = False,
        kv_slice: Optional[slice | list[int]] = None,
    ) -> torch.Tensor:
        q, k, v = self.compute_qkv(x, context, rope_emb=rope_emb, reuse_kv=reuse_kv, kv_slice=kv_slice)
        result = attention_function(q, k, v, self.n_heads, skip_reshape=True, transformer_options=transformer_options)
        if self.has_dropout:
            out = self.output_dropout(self.output_proj(result))
            return torch.addcmul(residual, gate.to(residual.dtype), out.to(residual.dtype))
        return _linear_gated_residual(self.output_proj, result, residual, gate)


class Timesteps(nn.Module):
    def __init__(self, num_channels: int):
        super().__init__()
        self.num_channels = num_channels

    def forward(self, timesteps_B_T: torch.Tensor) -> torch.Tensor:
        assert timesteps_B_T.ndim == 2
        timesteps = timesteps_B_T.flatten().float()
        half_dim = self.num_channels // 2
        exponent = -math.log(10000) * torch.arange(half_dim, dtype=torch.float32, device=timesteps.device)
        exponent = exponent / (half_dim - 0.0)

        emb = torch.exp(exponent)
        emb = timesteps[:, None].float() * emb[None, :]

        sin_emb = torch.sin(emb)
        cos_emb = torch.cos(emb)
        emb = torch.cat([cos_emb, sin_emb], dim=-1)

        return rearrange(emb, "(b t) d -> b t d", b=timesteps_B_T.shape[0], t=timesteps_B_T.shape[1])


class TimestepEmbedding(nn.Module):
    def __init__(self, in_features: int, out_features: int):
        super().__init__()
        self.in_dim = in_features
        self.out_dim = out_features
        self.linear_1 = nn.Linear(in_features, out_features, bias=False)
        self.activation = nn.SiLU()
        self.linear_2 = nn.Linear(out_features, 3 * out_features, bias=False)

    def forward(self, sample: torch.Tensor) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
        emb = self.linear_1(sample)
        emb = self.activation(emb)
        emb = self.linear_2(emb)

        return sample, emb


class PatchEmbed(nn.Module):
    def __init__(self, spatial_patch_size: int, temporal_patch_size: int, in_channels: int = 3, out_channels: int = 768):
        super().__init__()
        self.spatial_patch_size = spatial_patch_size
        self.temporal_patch_size = temporal_patch_size

        self.proj = nn.Sequential(
            Rearrange(
                "b c (t r) (h m) (w n) -> b t h w (c r m n)",
                r=temporal_patch_size,
                m=spatial_patch_size,
                n=spatial_patch_size,
            ),
            nn.Linear(in_channels * spatial_patch_size * spatial_patch_size * temporal_patch_size, out_channels, bias=False),
        )
        self.dim = in_channels * spatial_patch_size * spatial_patch_size * temporal_patch_size

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        assert x.dim() == 5
        _, _, T, H, W = x.shape
        assert H % self.spatial_patch_size == 0 and W % self.spatial_patch_size == 0 and T % self.temporal_patch_size == 0
        x = self.proj(x)
        return x


class FinalLayer(nn.Module):
    def __init__(self, hidden_size: int, spatial_patch_size: int, temporal_patch_size: int, out_channels: int, adaln_lora_dim: int = 256):
        super().__init__()
        self.layer_norm = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.linear = nn.Linear(hidden_size, spatial_patch_size * spatial_patch_size * temporal_patch_size * out_channels, bias=False)
        self.hidden_size = hidden_size
        self.n_adaln_chunks = 2
        self.adaln_lora_dim = adaln_lora_dim
        self.adaln_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(hidden_size, adaln_lora_dim, bias=False),
            nn.Linear(adaln_lora_dim, self.n_adaln_chunks * hidden_size, bias=False),
        )

    def forward(self, x: torch.Tensor, emb_B_T_D: torch.Tensor, adaln_lora_B_T_3D: Optional[torch.Tensor] = None, spatial_hw: int = 1):
        shift_B_T_D, scale_B_T_D = (self.adaln_modulation(emb_B_T_D) + adaln_lora_B_T_3D[:, :, : 2 * self.hidden_size]).chunk(2, dim=-1)
        if x.ndim == 3:
            if shift_B_T_D.shape[0] == 1 and shift_B_T_D.shape[1] == 1:
                shift = shift_B_T_D.view(-1)
                scale = scale_B_T_D.view(-1)
            elif shift_B_T_D.shape[1] == 1:
                shift = shift_B_T_D
                scale = scale_B_T_D
            else:
                shift = shift_B_T_D.repeat_interleave(spatial_hw, dim=1)
                scale = scale_B_T_D.repeat_interleave(spatial_hw, dim=1)
            x = _fn(x, self.layer_norm, scale, shift)
            return self.linear(x)

        shift_B_T_1_1_D = shift_B_T_D.unsqueeze(2).unsqueeze(3)
        scale_B_T_1_1_D = scale_B_T_D.unsqueeze(2).unsqueeze(3)
        x = _fn(x, self.layer_norm, scale_B_T_1_1_D, shift_B_T_1_1_D)
        return self.linear(x)


class Block(nn.Module):
    def __init__(self, x_dim: int, context_dim: int, num_heads: int, mlp_ratio: float = 4.0, adaln_lora_dim: int = 256):
        super().__init__()
        self.x_dim = x_dim
        self.layer_norm_self_attn = nn.LayerNorm(x_dim, elementwise_affine=False, eps=1e-6)
        self.self_attn = SelfCrossAttention(x_dim, None, num_heads, x_dim // num_heads)

        self.layer_norm_cross_attn = nn.LayerNorm(x_dim, elementwise_affine=False, eps=1e-6)
        self.cross_attn = SelfCrossAttention(x_dim, context_dim, num_heads, x_dim // num_heads)

        self.layer_norm_mlp = nn.LayerNorm(x_dim, elementwise_affine=False, eps=1e-6)
        self.mlp = GPT2FeedForward(x_dim, int(x_dim * mlp_ratio))

        self.adaln_modulation_self_attn = nn.Sequential(
            nn.SiLU(),
            nn.Linear(x_dim, adaln_lora_dim, bias=False),
            nn.Linear(adaln_lora_dim, 3 * x_dim, bias=False),
        )
        self.adaln_modulation_cross_attn = nn.Sequential(
            nn.SiLU(),
            nn.Linear(x_dim, adaln_lora_dim, bias=False),
            nn.Linear(adaln_lora_dim, 3 * x_dim, bias=False),
        )
        self.adaln_modulation_mlp = nn.Sequential(
            nn.SiLU(),
            nn.Linear(x_dim, adaln_lora_dim, bias=False),
            nn.Linear(adaln_lora_dim, 3 * x_dim, bias=False),
        )
        self._fp16_fast: bool = False

    def enable_fp16_fast(self) -> bool:
        for p in self.parameters():
            if isinstance(p, QuantizedTensor) or isinstance(p.data, QuantizedTensor):
                return False
            if p.dtype is not torch.bfloat16:
                return False
        self.half()
        self._fp16_fast = True
        return True

    @staticmethod
    def _unpack_mod(mod: torch.Tensor, spatial_hw: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        shift, scale, gate = mod.chunk(3, dim=-1)
        if shift.shape[0] == 1 and shift.shape[1] == 1:
            return shift.view(-1), scale.view(-1), gate.view(-1)
        if shift.shape[1] == 1:
            return shift, scale, gate
        return (
            shift.repeat_interleave(spatial_hw, dim=1),
            scale.repeat_interleave(spatial_hw, dim=1),
            gate.repeat_interleave(spatial_hw, dim=1),
        )

    def _forward_inner(
        self,
        x: torch.Tensor,
        emb_B_T_D: torch.Tensor,
        crossattn_emb: torch.Tensor,
        rope_emb_L_1_1_D: Optional[torch.Tensor] = None,
        adaln_lora_B_T_3D: Optional[torch.Tensor] = None,
        extra_per_block_pos_emb: Optional[torch.Tensor] = None,
        transformer_options: Optional[dict] = {},
        reuse_cross_kv: bool = False,
        kv_slice: Optional[slice | list[int]] = None,
        spatial_hw: int = 1,
    ) -> torch.Tensor:
        compute_dtype = emb_B_T_D.dtype
        if extra_per_block_pos_emb is not None:
            x = x + extra_per_block_pos_emb

        silu_emb = F.silu(emb_B_T_D)
        mod_self = self.adaln_modulation_self_attn[2](self.adaln_modulation_self_attn[1](silu_emb)) + adaln_lora_B_T_3D
        mod_cross = self.adaln_modulation_cross_attn[2](self.adaln_modulation_cross_attn[1](silu_emb)) + adaln_lora_B_T_3D
        mod_mlp = self.adaln_modulation_mlp[2](self.adaln_modulation_mlp[1](silu_emb)) + adaln_lora_B_T_3D

        shift_self, scale_self, gate_self = self._unpack_mod(mod_self, spatial_hw)
        shift_cross, scale_cross, gate_cross = self._unpack_mod(mod_cross, spatial_hw)
        shift_mlp, scale_mlp, gate_mlp = self._unpack_mod(mod_mlp, spatial_hw)

        norm_x = _fn(x, self.layer_norm_self_attn, scale_self, shift_self)
        if norm_x.dtype != compute_dtype:
            norm_x = norm_x.to(compute_dtype)
        x = self.self_attn.forward_gated_residual(
            norm_x,
            x,
            gate_self,
            None,
            rope_emb=rope_emb_L_1_1_D,
            transformer_options=transformer_options,
        )

        norm_x = _fn(x, self.layer_norm_cross_attn, scale_cross, shift_cross)
        if norm_x.dtype != compute_dtype:
            norm_x = norm_x.to(compute_dtype)
        x = self.cross_attn.forward_gated_residual(
            norm_x,
            x,
            gate_cross,
            crossattn_emb,
            rope_emb=rope_emb_L_1_1_D,
            transformer_options=transformer_options,
            reuse_kv=reuse_cross_kv,
            kv_slice=kv_slice,
        )

        norm_x = _fn(x, self.layer_norm_mlp, scale_mlp, shift_mlp)
        if norm_x.dtype != compute_dtype:
            norm_x = norm_x.to(compute_dtype)
        x = self.mlp.forward_gated_residual(norm_x, x, gate_mlp)
        return x

    def forward(
        self,
        x: torch.Tensor,
        emb_B_T_D: torch.Tensor,
        crossattn_emb: torch.Tensor,
        rope_emb_L_1_1_D: Optional[torch.Tensor] = None,
        adaln_lora_B_T_3D: Optional[torch.Tensor] = None,
        extra_per_block_pos_emb: Optional[torch.Tensor] = None,
        transformer_options: Optional[dict] = {},
        reuse_cross_kv: bool = False,
        kv_slice: Optional[slice | list[int]] = None,
        spatial_hw: int = 1,
    ) -> torch.Tensor:
        if (
            self._fp16_fast
            and x.is_cuda
            and x.dtype is torch.bfloat16
            and self.mlp.layer1.weight.dtype is torch.float16
        ):
            orig_dtype = x.dtype
            x_h = x.half()
            emb_h = emb_B_T_D.half()
            adaln_h = adaln_lora_B_T_3D.half() if adaln_lora_B_T_3D is not None else None
            extra_h = extra_per_block_pos_emb.half() if extra_per_block_pos_emb is not None else None
            ctx_h = crossattn_emb if reuse_cross_kv else crossattn_emb.half()
            has_fp16_accum = hasattr(torch.backends.cuda.matmul, "allow_fp16_accumulation")
            prev_fp16_accum = torch.backends.cuda.matmul.allow_fp16_accumulation if has_fp16_accum else False
            if has_fp16_accum and not prev_fp16_accum:
                torch.backends.cuda.matmul.allow_fp16_accumulation = True
            try:
                out_h = self._forward_inner(
                    x_h,
                    emb_h,
                    ctx_h,
                    rope_emb_L_1_1_D=rope_emb_L_1_1_D,
                    adaln_lora_B_T_3D=adaln_h,
                    extra_per_block_pos_emb=extra_h,
                    transformer_options=transformer_options,
                    reuse_cross_kv=reuse_cross_kv,
                    kv_slice=kv_slice,
                    spatial_hw=spatial_hw,
                )
            finally:
                if has_fp16_accum and not prev_fp16_accum:
                    torch.backends.cuda.matmul.allow_fp16_accumulation = prev_fp16_accum
            return out_h.to(orig_dtype)

        return self._forward_inner(
            x,
            emb_B_T_D,
            crossattn_emb,
            rope_emb_L_1_1_D=rope_emb_L_1_1_D,
            adaln_lora_B_T_3D=adaln_lora_B_T_3D,
            extra_per_block_pos_emb=extra_per_block_pos_emb,
            transformer_options=transformer_options,
            reuse_cross_kv=reuse_cross_kv,
            kv_slice=kv_slice,
            spatial_hw=spatial_hw,
        )


class Anima(nn.Module):

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        patch_spatial: int,
        patch_temporal: int,
        model_channels: int = 768,
        concat_padding_mask: bool = True,
        crossattn_emb_channels: int = 1024,
        adaln_lora_dim: int = 256,
        num_blocks: int = 10,
        num_heads: int = 16,
        rope_h_extrapolation_ratio: float = 1.0,
        rope_w_extrapolation_ratio: float = 1.0,
        rope_t_extrapolation_ratio: float = 1.0,
        mlp_ratio: float = 4.0,
    ):
        super().__init__()

        self.in_channels = in_channels
        self.out_channels = out_channels
        self.patch_spatial = patch_spatial
        self.patch_temporal = patch_temporal

        self.pos_embedder = VideoRopePosition3DEmb(
            head_dim=model_channels // num_heads,
            h_extrapolation_ratio=rope_h_extrapolation_ratio,
            w_extrapolation_ratio=rope_w_extrapolation_ratio,
            t_extrapolation_ratio=rope_t_extrapolation_ratio,
        )

        self.t_embedder = nn.Sequential(
            Timesteps(model_channels),
            TimestepEmbedding(model_channels, model_channels),
        )

        in_channels = in_channels + 1 if concat_padding_mask else in_channels
        self.x_embedder = PatchEmbed(
            spatial_patch_size=patch_spatial,
            temporal_patch_size=patch_temporal,
            in_channels=in_channels,
            out_channels=model_channels,
        )

        self.blocks = nn.ModuleList(
            [
                Block(
                    x_dim=model_channels,
                    context_dim=crossattn_emb_channels,
                    num_heads=num_heads,
                    mlp_ratio=mlp_ratio,
                    adaln_lora_dim=adaln_lora_dim,
                )
                for _ in range(num_blocks)
            ]
        )

        self.final_layer = FinalLayer(
            hidden_size=model_channels,
            spatial_patch_size=self.patch_spatial,
            temporal_patch_size=self.patch_temporal,
            out_channels=self.out_channels,
            adaln_lora_dim=adaln_lora_dim,
        )

        self.t_embedding_norm = nn.RMSNorm(model_channels, eps=1e-6)
        self._cached_context: Optional[torch.Tensor] = None
        self._cached_context_keys: Optional[tuple] = None
        self._cached_context_refs: Optional[tuple] = None
        self._cached_context_ranges: Optional[dict[tuple, tuple[int, int]]] = None
        self._cached_context_total_bs: int = 0

    def _apply(self, fn):
        self._cached_context = None
        self._cached_context_keys = None
        self._cached_context_refs = None
        self._cached_context_ranges = None
        self._cached_context_total_bs = 0
        return super()._apply(fn)

    def post_load_optimize(self):
        fused = 0
        for block in self.blocks:
            if block.self_attn.fuse_qkv():
                fused += 1
        if (
            cmd_args.fast_fp16
            and torch.cuda.is_available()
            and any(isinstance(b.mlp.layer1.weight, QuantizedTensor) for b in self.blocks)
        ):
            for block in self.blocks:
                if not isinstance(block.mlp.layer1.weight, QuantizedTensor):
                    block.enable_fp16_fast()
        return fused

    def _resolve_cross_kv_cache(
        self,
        crossattn_emb: torch.Tensor,
        transformer_options: dict,
    ) -> tuple[bool, Optional[slice | list[int]]]:
        cache_key = transformer_options.get("crossattn_cache_key")
        last_kv = self.blocks[-1].cross_attn._cached_kv
        has_block_kv = last_kv is not None and last_kv[0].shape[0] == self._cached_context_total_bs

        if cache_key is not None:
            if has_block_kv and self._cached_context_keys == cache_key:
                return True, None
            if has_block_kv and self._cached_context_ranges is not None and all(k in self._cached_context_ranges for k in cache_key):
                ranges = [self._cached_context_ranges[k] for k in cache_key]
                if len(ranges) == 1:
                    start, end = ranges[0]
                    return True, slice(start, end)
                is_contiguous = all(ranges[idx][1] == ranges[idx + 1][0] for idx in range(len(ranges) - 1))
                if is_contiguous:
                    return True, slice(ranges[0][0], ranges[-1][1])
                indices: list[int] = []
                for start, end in ranges:
                    indices.extend(range(start, end))
                return True, indices

            ranges_map: dict[tuple, tuple[int, int]] = {}
            offset = 0
            for k in cache_key:
                chunk_bs = k[3]
                if k not in ranges_map:
                    ranges_map[k] = (offset, offset + chunk_bs)
                offset += chunk_bs
            self._cached_context_keys = cache_key
            self._cached_context_refs = transformer_options.get("crossattn_cache_refs")
            self._cached_context_ranges = ranges_map
            self._cached_context_total_bs = offset
            self._cached_context = None
            return False, None

        # Fallback path for direct standalone forward() calls without Forge sampling metadata.
        cached = self._cached_context
        if has_block_kv and cached is not None and crossattn_emb.dtype == cached.dtype and crossattn_emb.device == cached.device:
            if crossattn_emb is cached:
                return True, None
            if crossattn_emb.shape == cached.shape and bool(torch.equal(crossattn_emb, cached)):
                return True, None
            if (
                crossattn_emb.shape[0] < cached.shape[0]
                and crossattn_emb.shape[1:] == cached.shape[1:]
                and bool(torch.equal(crossattn_emb, cached[: crossattn_emb.shape[0]]))
            ):
                return True, slice(0, crossattn_emb.shape[0])

        self._cached_context = crossattn_emb.detach().clone()
        self._cached_context_keys = None
        self._cached_context_refs = None
        self._cached_context_ranges = None
        self._cached_context_total_bs = crossattn_emb.shape[0]
        return False, None

    def prepare_embedded_sequence(self, x_B_C_T_H_W: torch.Tensor, padding_mask: Optional[torch.Tensor] = None) -> tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
        if padding_mask is None:
            padding_mask = torch.zeros(x_B_C_T_H_W.shape[0], 1, x_B_C_T_H_W.shape[3], x_B_C_T_H_W.shape[4], dtype=x_B_C_T_H_W.dtype, device=x_B_C_T_H_W.device)
        else:
            padding_mask = functional.resize(padding_mask, list(x_B_C_T_H_W.shape[-2:]), interpolation=InterpolationMode.NEAREST)
        x_B_C_T_H_W = torch.cat([x_B_C_T_H_W, padding_mask.unsqueeze(1).expand(-1, -1, x_B_C_T_H_W.shape[2], -1, -1)], dim=1)
        x_B_T_H_W_D = self.x_embedder(x_B_C_T_H_W)

        return x_B_T_H_W_D, self.pos_embedder(x_B_T_H_W_D, device=x_B_C_T_H_W.device), None

    def unpatchify(self, x_B_T_H_W_M: torch.Tensor) -> torch.Tensor:
        B, T, H, W, _ = x_B_T_H_W_M.shape
        p1 = self.patch_spatial
        p2 = self.patch_spatial
        pt = self.patch_temporal
        C = self.out_channels
        return (
            x_B_T_H_W_M.view(B, T, H, W, p1, p2, pt, C)
            .permute(0, 7, 1, 6, 2, 4, 3, 5)
            .reshape(B, C, T * pt, H * p1, W * p2)
        )

    def forward(self, x: torch.Tensor, timesteps: torch.Tensor, context: torch.Tensor, padding_mask: Optional[torch.Tensor] = None, **kwargs):
        orig_shape = list(x.shape)

        for ref in dynamic_args.ref_latents:
            if x.shape[0] == 2:  # batch_cond_uncond
                ref = torch.cat((ref, ref), dim=0)
            x = torch.cat((x, ref.to(x)), dim=2)

        x = pad_to_patch_size(x, (self.patch_temporal, self.patch_spatial, self.patch_spatial))
        x_B_C_T_H_W = x
        timesteps_B_T = timesteps
        crossattn_emb = context.reshape(context.shape[0], -1, context.shape[-1]) if context.ndim > 3 else context

        x_B_T_H_W_D, rope_emb_L_1_1_D, extra_pos_emb_None = self.prepare_embedded_sequence(x_B_C_T_H_W, padding_mask=padding_mask)
        B, T, H, W, D = x_B_T_H_W_D.shape

        transformer_options = kwargs.get("transformer_options")
        transformer_options = {} if transformer_options is None else transformer_options.copy()

        if timesteps_B_T.ndim == 1:
            timesteps_B_T = timesteps_B_T.unsqueeze(1)
        if timesteps_B_T.shape[0] > 1 and timesteps_B_T.shape[1] == 1:
            if transformer_options.get("uniform_timestep", False) or bool((timesteps_B_T == timesteps_B_T[:1]).all()):
                timesteps_in = timesteps_B_T[:1]
            else:
                timesteps_in = timesteps_B_T
        else:
            timesteps_in = timesteps_B_T

        t_embedding_B_T_D, adaln_lora_B_T_3D = self.t_embedder[1](self.t_embedder[0](timesteps_in).to(x_B_T_H_W_D.dtype))
        t_embedding_B_T_D = self.t_embedding_norm(t_embedding_B_T_D)

        reuse_cross_kv, cross_kv_slice = self._resolve_cross_kv_cache(crossattn_emb, transformer_options)

        # Keep residual stream in fp32 only for fp16 compute_dtype; run blocks in flat 3D (B, L, D).
        x_3d = x_B_T_H_W_D.reshape(B, T * H * W, D)
        if x_3d.dtype is torch.float16:
            x_3d = x_3d.float()

        fbc_handler = transformer_options.get("anima_fbc_handler")
        spatial_hw = H * W
        x_after_b0: Optional[torch.Tensor] = None
        fbc_skipped = False

        for i, block in enumerate(self.blocks):
            transformer_options["block_index"] = i
            x_before = x_3d if (i == 0 and fbc_handler is not None) else None
            x_3d = block(
                x_3d,
                t_embedding_B_T_D,
                crossattn_emb,
                rope_emb_L_1_1_D=rope_emb_L_1_1_D,
                adaln_lora_B_T_3D=adaln_lora_B_T_3D,
                extra_per_block_pos_emb=extra_pos_emb_None,
                transformer_options=transformer_options,
                reuse_cross_kv=reuse_cross_kv,
                kv_slice=cross_kv_slice,
                spatial_hw=spatial_hw,
            )
            if i == 0 and fbc_handler is not None:
                cached_rest = fbc_handler.check_after_first_block(x_3d, x_before, transformer_options)
                if cached_rest is not None:
                    x_3d = x_3d + cached_rest.to(dtype=x_3d.dtype)
                    fbc_skipped = True
                    break
                x_after_b0 = x_3d

        if fbc_handler is not None and not fbc_skipped and x_after_b0 is not None:
            fbc_handler.update_residual(x_3d - x_after_b0, transformer_options)

        if x_3d.dtype != crossattn_emb.dtype:
            x_3d = x_3d.to(crossattn_emb.dtype)
        x_B_T_H_W_O = self.final_layer(x_3d, t_embedding_B_T_D, adaln_lora_B_T_3D=adaln_lora_B_T_3D, spatial_hw=spatial_hw).view(B, T, H, W, -1)
        x_B_C_Tt_Hp_Wp = self.unpatchify(x_B_T_H_W_O)[:, :, : orig_shape[-3], : orig_shape[-2], : orig_shape[-1]]
        return x_B_C_Tt_Hp_Wp


# region LLM


def rotate_half(x):
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def apply_rotary_pos_emb(x, cos, sin, unsqueeze_dim=1):
    cos = cos.unsqueeze(unsqueeze_dim)
    sin = sin.unsqueeze(unsqueeze_dim)
    return torch.addcmul(x * cos, rotate_half(x), sin)


class RotaryEmbedding(nn.Module):
    def __init__(self, head_dim):
        super().__init__()
        self.rope_theta = 10000
        inv_freq = 1.0 / (self.rope_theta ** (torch.arange(0, head_dim, 2, dtype=torch.int64).to(dtype=torch.float) / head_dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    @torch.no_grad()
    def forward(self, x, position_ids):
        inv_freq_expanded = self.inv_freq[None, :, None].float().expand(position_ids.shape[0], -1, 1).to(x.device)
        position_ids_expanded = position_ids[:, None, :].float()

        device_type: str = "cpu" if is_device_mps(x.device) else x.device.type
        with torch.autocast(device_type=device_type, enabled=False):
            freqs = (inv_freq_expanded.float() @ position_ids_expanded.float()).transpose(1, 2)
            emb = torch.cat((freqs, freqs), dim=-1)
            cos = emb.cos()
            sin = emb.sin()

        return cos.to(dtype=x.dtype), sin.to(dtype=x.dtype)


class Attention(nn.Module):
    def __init__(self, query_dim, context_dim, n_heads, head_dim):
        super().__init__()

        inner_dim = head_dim * n_heads
        self.n_heads = n_heads
        self.head_dim = head_dim
        self.query_dim = query_dim
        self.context_dim = context_dim

        self.q_proj = nn.Linear(query_dim, inner_dim, bias=False)
        self.q_norm = nn.RMSNorm(self.head_dim, eps=1e-6)

        self.k_proj = nn.Linear(context_dim, inner_dim, bias=False)
        self.k_norm = nn.RMSNorm(self.head_dim, eps=1e-6)

        self.v_proj = nn.Linear(context_dim, inner_dim, bias=False)

        self.o_proj = nn.Linear(inner_dim, query_dim, bias=False)

    def forward(self, x, mask=None, context=None, position_embeddings=None, position_embeddings_context=None):
        context = x if context is None else context
        input_shape = x.shape[:-1]
        q_shape = (*input_shape, self.n_heads, self.head_dim)
        context_shape = context.shape[:-1]
        kv_shape = (*context_shape, self.n_heads, self.head_dim)

        query_states = self.q_norm(self.q_proj(x).view(q_shape)).transpose(1, 2)
        key_states = self.k_norm(self.k_proj(context).view(kv_shape)).transpose(1, 2)
        value_states = self.v_proj(context).view(kv_shape).transpose(1, 2)

        if position_embeddings is not None:
            assert position_embeddings_context is not None
            cos, sin = position_embeddings
            query_states = apply_rotary_pos_emb(query_states, cos, sin)
            cos, sin = position_embeddings_context
            key_states = apply_rotary_pos_emb(key_states, cos, sin)

        attn_output = scaled_dot_product_attention(query_states, key_states, value_states, attn_mask=mask)

        attn_output = attn_output.transpose(1, 2).reshape(*input_shape, -1).contiguous()
        attn_output = self.o_proj(attn_output)
        return attn_output

    def init_weights(self):
        torch.nn.init.zeros_(self.o_proj.weight)


class TransformerBlock(nn.Module):
    def __init__(self, source_dim, model_dim, num_heads=16, mlp_ratio=4.0, use_self_attn=False, layer_norm=False):
        super().__init__()
        self.use_self_attn = use_self_attn

        if self.use_self_attn:
            self.norm_self_attn = nn.LayerNorm(model_dim) if layer_norm else nn.RMSNorm(model_dim, eps=1e-6)
            self.self_attn = Attention(
                query_dim=model_dim,
                context_dim=model_dim,
                n_heads=num_heads,
                head_dim=model_dim // num_heads,
            )

        self.norm_cross_attn = nn.LayerNorm(model_dim) if layer_norm else nn.RMSNorm(model_dim, eps=1e-6)
        self.cross_attn = Attention(
            query_dim=model_dim,
            context_dim=source_dim,
            n_heads=num_heads,
            head_dim=model_dim // num_heads,
        )

        self.norm_mlp = nn.LayerNorm(model_dim) if layer_norm else nn.RMSNorm(model_dim, eps=1e-6)
        self.mlp = nn.Sequential(nn.Linear(model_dim, int(model_dim * mlp_ratio)), nn.GELU(), nn.Linear(int(model_dim * mlp_ratio), model_dim))

    def forward(self, x: torch.Tensor, context, target_attention_mask=None, source_attention_mask=None, position_embeddings=None, position_embeddings_context=None):
        if self.use_self_attn:
            normed = self.norm_self_attn(x)
            attn_out = self.self_attn(normed, mask=target_attention_mask, position_embeddings=position_embeddings, position_embeddings_context=position_embeddings)
            x.add_(attn_out)

        normed = self.norm_cross_attn(x)
        attn_out = self.cross_attn(normed, mask=source_attention_mask, context=context, position_embeddings=position_embeddings, position_embeddings_context=position_embeddings_context)
        x.add_(attn_out)

        x.add_(self.mlp(self.norm_mlp(x)))
        return x

    def init_weights(self):
        torch.nn.init.zeros_(self.mlp[2].weight)
        self.cross_attn.init_weights()


class LLMAdapter(nn.Module):
    def __init__(self, source_dim=1024, target_dim=1024, model_dim=1024, num_layers=6, num_heads=16, use_self_attn=True, layer_norm=False):
        super().__init__()

        self.embed = nn.Embedding(32128, target_dim)
        self.in_proj = nn.Identity()
        self.rotary_emb = RotaryEmbedding(model_dim // num_heads)
        self.blocks = nn.ModuleList([TransformerBlock(source_dim, model_dim, num_heads=num_heads, use_self_attn=use_self_attn, layer_norm=layer_norm) for _ in range(num_layers)])
        self.out_proj = nn.Linear(model_dim, target_dim)
        self.norm = nn.RMSNorm(target_dim, eps=1e-6)

    def forward(self, source_hidden_states, target_input_ids, target_attention_mask=None, source_attention_mask=None):
        if target_attention_mask is not None:
            target_attention_mask = target_attention_mask.to(torch.bool)
            if target_attention_mask.ndim == 2:
                target_attention_mask = target_attention_mask.unsqueeze(1).unsqueeze(1)

        if source_attention_mask is not None:
            source_attention_mask = source_attention_mask.to(torch.bool)
            if source_attention_mask.ndim == 2:
                source_attention_mask = source_attention_mask.unsqueeze(1).unsqueeze(1)

        x = self.in_proj(self.embed(target_input_ids))
        context = source_hidden_states.to(dtype=x.dtype)
        position_ids = torch.arange(x.shape[1], device=x.device).unsqueeze(0)
        position_ids_context = torch.arange(context.shape[1], device=x.device).unsqueeze(0)
        position_embeddings = self.rotary_emb(x, position_ids)
        position_embeddings_context = self.rotary_emb(x, position_ids_context)
        for block in self.blocks:
            x = block(x, context, target_attention_mask=target_attention_mask, source_attention_mask=source_attention_mask, position_embeddings=position_embeddings, position_embeddings_context=position_embeddings_context)
        return self.norm(self.out_proj(x))
