import logging
import math
from typing import TYPE_CHECKING, Optional

if TYPE_CHECKING:
    from backend.patcher.unet import UnetPatcher

import torch

from backend.logging import setup_logger

logger = logging.getLogger("FirstBlockCache")
setup_logger(logger)


class FirstBlockCacheHandler:
    """Adaptive First-Block Cache (FBC) handler for Anima DiT.

    Monitors the relative L1 change of Block 0's output residual per stream
    (cond / uncond independently, so it composes cleanly with CFG-Cache, NGMS,
    and batched or non-batched CFG). When the accumulated relative residual
    change is below ``threshold`` within the active step window, Blocks 1..N-1
    are skipped and the cached residual from those blocks is reused.
    """

    def __init__(
        self,
        total_steps: int,
        threshold: float = 0.045,
        max_consecutive: int = 1,
        warmup_steps: int = 6,
        end_percent: float = 0.85,
    ):
        self.total_steps = max(1, int(total_steps))
        self.threshold = float(threshold)
        self.max_consecutive = max(1, int(max_consecutive))
        self.warmup_steps = max(1, int(warmup_steps))
        self.end_percent = float(end_percent)

        self.step_idx: int = -1
        self.last_sigma: float = -1.0
        self.total_skips: int = 0
        self.total_evals: int = 0
        self._cached_spatial_shape: Optional[tuple[int, ...]] = None

        self.prev_b0_res: dict[int, torch.Tensor] = {}
        self.cached_rest: dict[int, torch.Tensor] = {}
        self.accum_diff: dict[int, float] = {}
        self.consecutive_skips: dict[int, int] = {}

        self._pending_b0_res: dict[int, torch.Tensor] = {}
        self._pending_streams: list[tuple[int, int, int]] = []

    def reset(self):
        self.step_idx = -1
        self.last_sigma = -1.0
        self.total_skips = 0
        self.total_evals = 0
        self._cached_spatial_shape = None
        self.prev_b0_res.clear()
        self.cached_rest.clear()
        self.accum_diff.clear()
        self.consecutive_skips.clear()
        self._pending_b0_res.clear()
        self._pending_streams.clear()

    @staticmethod
    def _extract_sigma(transformer_options: dict) -> float:
        sigmas = transformer_options.get("sigmas")
        if isinstance(sigmas, torch.Tensor) and sigmas.numel() > 0:
            return float(sigmas.reshape(-1)[0].item())
        if isinstance(sigmas, (int, float)):
            return float(sigmas)
        return -1.0

    def check_after_first_block(
        self,
        x_after_b0: torch.Tensor,
        x_before_b0: torch.Tensor,
        transformer_options: dict,
    ) -> Optional[torch.Tensor]:
        sigma = self._extract_sigma(transformer_options)
        spatial_shape = tuple(x_after_b0.shape[1:])

        if (
            (sigma >= 0.0 and self.last_sigma >= 0.0 and sigma > self.last_sigma + 1e-6)
            or (self._cached_spatial_shape is not None and spatial_shape != self._cached_spatial_shape)
        ):
            self.reset()

        if self.last_sigma < 0.0 or sigma < 0.0 or abs(sigma - self.last_sigma) > 1e-6:
            self.step_idx += 1
            self.last_sigma = sigma
        self._cached_spatial_shape = spatial_shape

        b0_res = x_after_b0 - x_before_b0
        cond_or_uncond = transformer_options.get("cond_or_uncond")
        if not cond_or_uncond:
            cond_or_uncond = [0]

        num_chunks = len(cond_or_uncond)
        total_b = b0_res.shape[0]
        if total_b % num_chunks != 0:
            streams = [(0, 0, total_b)]
        else:
            chunk_bs = total_b // num_chunks
            streams = [(int(flag), i * chunk_bs, (i + 1) * chunk_bs) for i, flag in enumerate(cond_or_uncond)]

        end_step = int(math.ceil(self.total_steps * self.end_percent))
        in_window = self.warmup_steps <= self.step_idx < end_step and self.threshold > 0.0

        can_skip = in_window
        tentative_accum: dict[int, float] = {}
        cur_slices: dict[int, torch.Tensor] = {}

        for stream_id, start, end in streams:
            cur_res = b0_res[start:end]
            cur_slices[stream_id] = cur_res

            prev_res = self.prev_b0_res.get(stream_id)
            cached_r = self.cached_rest.get(stream_id)
            if (
                not can_skip
                or prev_res is None
                or cached_r is None
                or prev_res.shape != cur_res.shape
                or cached_r.shape != cur_res.shape
                or self.consecutive_skips.get(stream_id, 0) >= self.max_consecutive
            ):
                can_skip = False
                continue

            diff_val = (cur_res - prev_res).abs().mean(dtype=torch.float32)
            denom_val = prev_res.abs().mean(dtype=torch.float32).clamp_min(1e-6)
            rel_l1 = (diff_val / denom_val).item()
            acc = self.accum_diff.get(stream_id, 0.0) + rel_l1
            tentative_accum[stream_id] = acc
            if acc >= self.threshold:
                can_skip = False

        if can_skip:
            for stream_id, _, _ in streams:
                self.prev_b0_res[stream_id] = cur_slices[stream_id].detach()
                self.accum_diff[stream_id] = tentative_accum[stream_id]
                self.consecutive_skips[stream_id] = self.consecutive_skips.get(stream_id, 0) + 1
            self.total_skips += 1
            if len(streams) == 1:
                return self.cached_rest[streams[0][0]]
            return torch.cat([self.cached_rest[s] for s, _, _ in streams], dim=0)

        self._pending_b0_res = cur_slices
        self._pending_streams = streams
        return None

    def update_residual(self, rest_res: torch.Tensor, transformer_options: dict):
        self.total_evals += 1
        for stream_id, start, end in self._pending_streams:
            self.cached_rest[stream_id] = rest_res[start:end].detach()
            self.prev_b0_res[stream_id] = self._pending_b0_res[stream_id].detach()
            self.accum_diff[stream_id] = 0.0
            self.consecutive_skips[stream_id] = 0
        self._pending_b0_res.clear()
        self._pending_streams.clear()


class FirstBlockCacheNode:
    @staticmethod
    def patch(
        model: "UnetPatcher",
        total_steps: int,
        threshold: float,
        max_consecutive: int,
        warmup_steps: int,
        end_percent: float,
    ) -> "UnetPatcher":
        handler = FirstBlockCacheHandler(
            total_steps=total_steps,
            threshold=threshold,
            max_consecutive=max_consecutive,
            warmup_steps=warmup_steps,
            end_percent=end_percent,
        )
        m = model.clone()
        m.set_transformer_option("anima_fbc_handler", handler)
        return m
