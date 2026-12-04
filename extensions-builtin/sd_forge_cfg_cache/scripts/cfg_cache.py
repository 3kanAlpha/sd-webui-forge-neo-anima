import gradio as gr
from lib_cfg_cache import CFGCacheNode

from modules import scripts
from modules.infotext_utils import PasteField
from modules.ui_components import InputAccordion

_CFG_CACHE_INFOTEXT_KEYS = (
    "cfg_cache_interval",
    "cfg_cache_start",
    "cfg_cache_end",
    "cfg_cache_scale",
    "cfg_cache_order",
)


class CFGCacheForForge(scripts.Script):
    sorting_priority = 2028

    def title(self):
        return "CFG Cache Integrated"

    def show(self, is_img2img):
        return scripts.AlwaysVisible

    def ui(self, *args, **kwargs):
        with InputAccordion(False, label=self.title()) as enable:
            with gr.Row():
                interval = gr.Slider(
                    minimum=2,
                    maximum=4,
                    value=2,
                    step=1,
                    label="Full CFG Interval",
                    info="2 = run full CFG every 2nd step (highest fidelity); 3-4 = faster",
                )
                delta_scale = gr.Slider(
                    minimum=0.80,
                    maximum=1.10,
                    value=1.00,
                    step=0.05,
                    label="Cached Guidance Scale",
                    info="1.0 = exact cached/extrapolated delta; slightly lower (e.g. 0.95) softens reused guidance",
                )
            with gr.Row():
                start_percent = gr.Slider(
                    minimum=0.05,
                    maximum=0.80,
                    value=0.25,
                    step=0.05,
                    label="Start Caching At",
                    info="Run full CFG for early layout-forming steps",
                )
                end_percent = gr.Slider(
                    minimum=0.50,
                    maximum=1.00,
                    value=0.90,
                    step=0.05,
                    label="Stop Caching At",
                    info="Run full CFG for final detail-refining steps (1.0 = cache until end)",
                )
            with gr.Row():
                order = gr.Slider(
                    minimum=0,
                    maximum=2,
                    value=1,
                    step=1,
                    label="Extrapolation Order",
                    info="0 = reuse last delta (legacy); 1 = damped linear (recommended); 2 = damped quadratic",
                )

        self.infotext_fields = [
            PasteField(
                enable,
                lambda d: any(k in d for k in _CFG_CACHE_INFOTEXT_KEYS),
            ),
            PasteField(interval, "cfg_cache_interval"),
            PasteField(start_percent, "cfg_cache_start"),
            PasteField(end_percent, "cfg_cache_end"),
            PasteField(delta_scale, "cfg_cache_scale"),
            PasteField(
                order,
                lambda d: int(float(d["cfg_cache_order"]))
                if "cfg_cache_order" in d
                else (0 if any(k in d for k in _CFG_CACHE_INFOTEXT_KEYS) else None),
            ),
        ]
        self.paste_field_names = [field.label for field in self.infotext_fields if field.label]

        return [enable, interval, start_percent, end_percent, delta_scale, order]

    def process_before_every_sampling(
        self,
        p,
        enable: bool,
        interval: int = 2,
        start_percent: float = 0.25,
        end_percent: float = 0.90,
        delta_scale: float = 1.00,
        order: int = 1,
        **kwargs,
    ):
        if not enable:
            return

        order_int = min(2, max(0, int(order)))
        unet = p.sd_model.forge_objects.unet
        steps = p.hr_second_pass_steps if getattr(p, "txt2img_upscale", False) else p.steps
        p.sd_model.forge_objects.unet = CFGCacheNode.patch(
            unet,
            total_steps=steps,
            interval=int(interval),
            start_percent=start_percent,
            end_percent=end_percent,
            delta_scale=delta_scale,
            order=order_int,
        )

        p.extra_generation_params["cfg_cache_interval"] = int(interval)
        p.extra_generation_params["cfg_cache_start"] = start_percent
        p.extra_generation_params["cfg_cache_end"] = end_percent
        p.extra_generation_params["cfg_cache_scale"] = delta_scale
        p.extra_generation_params["cfg_cache_order"] = order_int
