import logging
import math
from typing import TYPE_CHECKING, Optional

if TYPE_CHECKING:
    from backend.patcher.unet import UnetPatcher

import torch

from backend.logging import setup_logger

logger = logging.getLogger("FirstBlockCache")
setup_logger(logger)


def _compute_extrap_weights(
    u: float,
    history_u: list[float],
    order: int,
    damp1: float = 0.35,
    damp2: float = 0.15,
    max_step_ratio: float = 2.0,
) -> list[float]:
    """Non-uniform Newton/Lagrange extrapolation weights summing to 1.0.

    ``history_u[0]`` is the most recent full-evaluation coordinate (sigma).
    Computing weights in FP64 and combining original BF16/FP16 history tensors
    avoids finite-difference underflow/overflow when step spacing is small.
    """
    n = len(history_u)
    eff_order = min(max(0, int(order)), n - 1)
    if eff_order == 0 or n == 0:
        return [1.0]

    u0 = history_u[0]
    u1 = history_u[1]
    d01 = u0 - u1
    if abs(d01) < 1e-8:
        return [1.0]

    du0 = u - u0
    r1 = du0 / d01
    if abs(r1) > max_step_ratio:
        return [1.0]

    if eff_order == 1:
        a1 = damp1 * r1
        return [1.0 + a1, -a1]

    u2 = history_u[2]
    d12 = u1 - u2
    d02 = u0 - u2
    if abs(d12) < 1e-8 or abs(d02) < 1e-8:
        a1 = damp1 * r1
        return [1.0 + a1, -a1]

    du1 = u - u1
    r2_base = (du0 * du1) / d02
    if abs(r2_base / d01) > max_step_ratio * 2.0 or abs(r2_base / d12) > max_step_ratio * 2.0:
        a1 = damp1 * r1
        return [1.0 + a1, -a1]

    a1 = damp1 * r1
    c2_01 = damp2 * r2_base / d01
    c2_12 = damp2 * r2_base / d12
    return [1.0 + a1 + c2_01, -a1 - (c2_01 + c2_12), c2_12]


def _combine_history(tensors: list[torch.Tensor], weights: list[float]) -> torch.Tensor:
    if len(weights) == 1:
        return tensors[0]
    out = tensors[0] * weights[0]
    for tensor, w in zip(tensors[1:], weights[1:]):
        if w != 0.0:
            out = out + tensor * w
    return out


class FirstBlockCacheHandler:
    """Adaptive First-Block Cache (FBC) handler for Anima DiT with optional
    damped higher-order sigma-space extrapolation.

    Monitors the relative L1 change of Block 0's output residual per stream
    (cond / uncond independently, so it composes cleanly with CFG-Cache, NGMS,
    and batched or non-batched CFG). When the accumulated relative residual
    change is below ``threshold`` within the active step window, Blocks 1..N-1
    are skipped and their residual is reconstructed from cached full-eval
    history using 0th-order reuse or damped 1st/2nd-order Newton extrapolation.
    """

    DAMP1: float = 0.35
    DAMP2: float = 0.15
    DECAY_PER_SKIP: float = 0.5
    MAX_STEP_RATIO: float = 2.0

    def __init__(
        self,
        total_steps: int,
        threshold: float = 0.045,
        max_consecutive: int = 1,
        warmup_steps: int = 6,
        end_percent: float = 0.85,
        order: int = 1,
    ):
        self.total_steps = max(1, int(total_steps))
        self.threshold = float(threshold)
        self.max_consecutive = max(1, int(max_consecutive))
        self.warmup_steps = max(1, int(warmup_steps))
        self.end_percent = float(end_percent)
        self.order = min(2, max(0, int(order)))

        self.step_idx: int = -1
        self.last_sigma: float = -1.0
        self.total_skips: int = 0
        self.total_evals: int = 0
        self._cached_spatial_shape: Optional[tuple[int, ...]] = None

        self.prev_b0_res: dict[int, torch.Tensor] = {}
        # Per-stream full-eval history: [(coord, rest_res), ...], newest at index 0
        self.rest_history: dict[int, list[tuple[float, torch.Tensor]]] = {}
        self.accum_diff: dict[int, float] = {}
        self.consecutive_skips: dict[int, int] = {}

        self._pending_b0_res: dict[int, torch.Tensor] = {}
        self._pending_streams: list[tuple[int, int, int]] = []
        self._pending_coord: float = 0.0

    def reset(self):
        self.step_idx = -1
        self.last_sigma = -1.0
        self.total_skips = 0
        self.total_evals = 0
        self._cached_spatial_shape = None
        self.prev_b0_res.clear()
        self.rest_history.clear()
        self.accum_diff.clear()
        self.consecutive_skips.clear()
        self._pending_b0_res.clear()
        self._pending_streams.clear()
        self._pending_coord = 0.0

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

        coord = float(sigma) if sigma >= 0.0 else float(self.step_idx)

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
            hist = self.rest_history.get(stream_id)
            if (
                not can_skip
                or prev_res is None
                or not hist
                or prev_res.shape != cur_res.shape
                or hist[0][1].shape != cur_res.shape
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
            preds: list[torch.Tensor] = []
            for stream_id, _, _ in streams:
                prev_skips = self.consecutive_skips.get(stream_id, 0)
                self.prev_b0_res[stream_id] = cur_slices[stream_id].detach()
                self.accum_diff[stream_id] = tentative_accum[stream_id]
                self.consecutive_skips[stream_id] = prev_skips + 1

                hist = self.rest_history[stream_id]
                if self.order == 0 or len(hist) < 2:
                    preds.append(hist[0][1])
                else:
                    decay = self.DECAY_PER_SKIP**prev_skips
                    weights = _compute_extrap_weights(
                        coord,
                        [h[0] for h in hist],
                        self.order,
                        damp1=self.DAMP1 * decay,
                        damp2=self.DAMP2 * (decay**2),
                        max_step_ratio=self.MAX_STEP_RATIO,
                    )
                    preds.append(_combine_history([h[1] for h in hist[: len(weights)]], weights))

            self.total_skips += 1
            if len(preds) == 1:
                return preds[0]
            return torch.cat(preds, dim=0)

        self._pending_b0_res = cur_slices
        self._pending_streams = streams
        self._pending_coord = coord
        return None

    def update_residual(self, rest_res: torch.Tensor, transformer_options: dict):
        self.total_evals += 1
        max_hist = max(1, self.order + 1)
        for stream_id, start, end in self._pending_streams:
            t_new = rest_res[start:end].detach()
            hist = self.rest_history.get(stream_id, [])
            if hist and hist[0][1].shape != t_new.shape:
                hist = []
            hist.insert(0, (self._pending_coord, t_new))
            if len(hist) > max_hist:
                hist = hist[:max_hist]
            self.rest_history[stream_id] = hist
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
        order: int = 1,
    ) -> "UnetPatcher":
        handler = FirstBlockCacheHandler(
            total_steps=total_steps,
            threshold=threshold,
            max_consecutive=max_consecutive,
            warmup_steps=warmup_steps,
            end_percent=end_percent,
            order=order,
        )
        m = model.clone()
        m.set_transformer_option("anima_fbc_handler", handler)
        return m
