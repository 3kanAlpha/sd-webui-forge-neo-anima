import logging
import math
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from backend.patcher.unet import UnetPatcher

import torch

from backend.logging import setup_logger

logger = logging.getLogger("CFGCache")
setup_logger(logger)


def _compute_extrap_weights(
    u: float,
    history_u: list[float],
    order: int,
    damp1: float = 0.45,
    damp2: float = 0.20,
    max_step_ratio: float = 2.5,
) -> list[float]:
    """Non-uniform Newton/Lagrange extrapolation weights summing to 1.0."""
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


@dataclass
class CFGCacheState:
    total_steps: int
    interval: int
    start_percent: float
    end_percent: float
    delta_scale: float
    order: int = 1

    step_idx: int = -1
    last_sigma: float = -1.0
    skips_since_full: int = 0
    total_skips: int = 0
    total_full: int = 0
    reusing_uncond: bool = False
    uncond_was_computed: bool = False
    # History of full-CFG denoised guidance deltas: [(sigma, delta), ...], newest at index 0.
    history: list[tuple[float, torch.Tensor]] = field(default_factory=list)

    def reset(self):
        self.step_idx = -1
        self.last_sigma = -1.0
        self.skips_since_full = 0
        self.total_skips = 0
        self.total_full = 0
        self.reusing_uncond = False
        self.uncond_was_computed = False
        self.history.clear()


class CFGCacheNode:
    """Reuse or extrapolate the CFG guidance direction on selected mid-to-late
    steps so the model runs with B=1 (cond only) instead of B=2 (cond + uncond).

    When ``order >= 1``, guidance delta ``(cond_denoised - uncond_denoised)`` is
    extrapolated along the ``sigma`` axis using damped non-uniform Newton/Lagrange
    weights, with automatic decay on multi-step skips (``interval >= 3``).
    ``order == 0`` reproduces legacy 0th-order reuse exactly.

    Composes cleanly with First-Block Cache, Spectrum, RescaleCFG, and NGMS
    (``s_min_uncond`` / ``skip_early_cond``).
    """

    DAMP1_ORDER1: float = 0.45
    DAMP1_ORDER2: float = 0.55
    DAMP2_ORDER2: float = 0.20
    DECAY_PER_SKIP: float = 0.5
    MAX_STEP_RATIO: float = 2.5

    @staticmethod
    def patch(
        model: "UnetPatcher",
        total_steps: int,
        interval: int = 2,
        start_percent: float = 0.25,
        end_percent: float = 0.90,
        delta_scale: float = 1.0,
        order: int = 1,
    ) -> "UnetPatcher":
        state = CFGCacheState(
            total_steps=max(1, int(total_steps)),
            interval=max(2, int(interval)),
            start_percent=float(start_percent),
            end_percent=float(end_percent),
            delta_scale=float(delta_scale),
            order=min(2, max(0, int(order))),
        )

        m = model.clone()
        prev_cfg_fn = m.model_options.get("sampler_cfg_function")

        def pre_cfg(model_obj, cond, uncond, x, timestep, model_options):
            sigma = float(timestep.reshape(-1)[0].item()) if isinstance(timestep, torch.Tensor) and timestep.numel() > 0 else float(timestep)

            if state.last_sigma >= 0.0 and sigma > state.last_sigma + 1e-6:
                state.reset()
            if state.last_sigma < 0.0 or abs(sigma - state.last_sigma) > 1e-6:
                state.step_idx += 1
                state.last_sigma = sigma

            state.reusing_uncond = False
            state.uncond_was_computed = uncond is not None

            if uncond is None:
                return model_obj, cond, uncond, x, timestep, model_options

            start_step = int(math.ceil(state.total_steps * state.start_percent))
            end_step = int(math.ceil(state.total_steps * state.end_percent))
            in_window = start_step <= state.step_idx < end_step

            if (
                in_window
                and state.history
                and state.history[0][1].shape == x.shape
                and state.skips_since_full < (state.interval - 1)
            ):
                state.reusing_uncond = True
                state.uncond_was_computed = False
                state.skips_since_full += 1
                state.total_skips += 1
                return model_obj, cond, None, x, timestep, model_options

            return model_obj, cond, uncond, x, timestep, model_options

        def cfg_fn(args: dict):
            cond = args["cond"]
            uncond = args["uncond"]
            cond_scale = args["cond_scale"]
            cond_denoised = args["cond_denoised"]
            uncond_denoised = args["uncond_denoised"]
            x = args["input"]
            sig_t = args.get("sigma", args.get("timestep", state.last_sigma))
            sigma = float(sig_t.reshape(-1)[0].item()) if isinstance(sig_t, torch.Tensor) and sig_t.numel() > 0 else float(sig_t)

            if state.reusing_uncond and state.history:
                if state.order == 0 or len(state.history) < 2:
                    delta = state.history[0][1].to(device=cond_denoised.device, dtype=cond_denoised.dtype)
                else:
                    hist_u = [h[0] for h in state.history]
                    hist_t = [h[1].to(device=cond_denoised.device, dtype=cond_denoised.dtype) for h in state.history]
                    skip_k = max(0, state.skips_since_full - 1)
                    decay = CFGCacheNode.DECAY_PER_SKIP**skip_k
                    base_d1 = CFGCacheNode.DAMP1_ORDER2 if state.order >= 2 else CFGCacheNode.DAMP1_ORDER1
                    weights = _compute_extrap_weights(
                        sigma,
                        hist_u,
                        state.order,
                        damp1=base_d1 * decay,
                        damp2=CFGCacheNode.DAMP2_ORDER2 * (decay**2),
                        max_step_ratio=CFGCacheNode.MAX_STEP_RATIO,
                    )
                    delta = _combine_history(hist_t[: len(weights)], weights)

                if state.delta_scale != 1.0:
                    delta = delta * state.delta_scale
                eff_uncond_denoised = cond_denoised - delta
                eff_uncond = x - eff_uncond_denoised
                if prev_cfg_fn is not None:
                    wrapped_args = args.copy()
                    wrapped_args["uncond"] = eff_uncond
                    wrapped_args["uncond_denoised"] = eff_uncond_denoised
                    return prev_cfg_fn(wrapped_args)
                return eff_uncond + cond_scale * (cond - eff_uncond)

            if state.uncond_was_computed:
                delta = (cond_denoised - uncond_denoised).detach()
                if state.history and state.history[0][1].shape != delta.shape:
                    state.history.clear()
                state.history.insert(0, (sigma, delta))
                max_hist = max(1, state.order + 1)
                if len(state.history) > max_hist:
                    del state.history[max_hist:]
                state.skips_since_full = 0
                state.total_full += 1

            if prev_cfg_fn is not None:
                return prev_cfg_fn(args)
            return uncond + cond_scale * (cond - uncond)

        m.add_sampler_pre_cfg_function(pre_cfg)
        m.set_model_sampler_cfg_function(cfg_fn)
        return m
