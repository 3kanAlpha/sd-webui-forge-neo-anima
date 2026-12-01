import logging
import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Optional

if TYPE_CHECKING:
    from backend.patcher.unet import UnetPatcher

import torch

from backend.logging import setup_logger

logger = logging.getLogger("CFGCache")
setup_logger(logger)


@dataclass
class CFGCacheState:
    total_steps: int
    interval: int
    start_percent: float
    end_percent: float
    delta_scale: float

    step_idx: int = -1
    last_sigma: float = -1.0
    skips_since_full: int = 0
    total_skips: int = 0
    total_full: int = 0
    reusing_uncond: bool = False
    uncond_was_computed: bool = False
    cached_delta: Optional[torch.Tensor] = None

    def reset(self):
        self.step_idx = -1
        self.last_sigma = -1.0
        self.skips_since_full = 0
        self.total_skips = 0
        self.total_full = 0
        self.reusing_uncond = False
        self.uncond_was_computed = False
        self.cached_delta = None


class CFGCacheNode:
    """Reuse the CFG guidance direction (cond_denoised - uncond_denoised) on
    selected mid-to-late steps so the model runs with B=1 (cond only) instead
    of B=2 (cond + uncond).

    Composes cleanly with First-Block Cache, Spectrum, RescaleCFG, and NGMS
    (``s_min_uncond`` / ``skip_early_cond``).
    """

    @staticmethod
    def patch(
        model: "UnetPatcher",
        total_steps: int,
        interval: int = 2,
        start_percent: float = 0.25,
        end_percent: float = 0.90,
        delta_scale: float = 1.0,
    ) -> "UnetPatcher":
        state = CFGCacheState(
            total_steps=max(1, int(total_steps)),
            interval=max(2, int(interval)),
            start_percent=float(start_percent),
            end_percent=float(end_percent),
            delta_scale=float(delta_scale),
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
                and state.cached_delta is not None
                and state.cached_delta.shape == x.shape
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

            if state.reusing_uncond and state.cached_delta is not None:
                delta = state.cached_delta.to(device=cond_denoised.device, dtype=cond_denoised.dtype)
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
                state.cached_delta = (cond_denoised - uncond_denoised).detach()
                state.skips_since_full = 0
                state.total_full += 1

            if prev_cfg_fn is not None:
                return prev_cfg_fn(args)
            return uncond + cond_scale * (cond - uncond)

        m.add_sampler_pre_cfg_function(pre_cfg)
        m.set_model_sampler_cfg_function(cfg_fn)
        return m
