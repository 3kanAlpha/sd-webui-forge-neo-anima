import gradio as gr
from lib_fbc import FirstBlockCacheNode

from modules import scripts
from modules.infotext_utils import PasteField
from modules.ui_components import InputAccordion

_FBC_INFOTEXT_KEYS = (
    "fbc_threshold",
    "fbc_max_skips",
    "fbc_warmup",
    "fbc_end",
    "fbc_order",
)


class FirstBlockCacheForForge(scripts.Script):
    sorting_priority = 2027

    def title(self):
        return "First-Block Cache Integrated"

    def show(self, is_img2img):
        return scripts.AlwaysVisible

    def ui(self, *args, **kwargs):
        with InputAccordion(False, label=self.title()) as enable:
            with gr.Row():
                threshold = gr.Slider(
                    minimum=0.0,
                    maximum=0.30,
                    value=0.045,
                    step=0.005,
                    label="Residual Diff Threshold",
                    info="higher = skip more steps (faster, less accurate); lower = higher fidelity",
                )
                max_consecutive = gr.Slider(
                    minimum=1,
                    maximum=4,
                    value=1,
                    step=1,
                    label="Max Consecutive Skips",
                    info="1 = highest fidelity (never skip twice in a row); 2+ = faster",
                )
            with gr.Row():
                warmup_steps = gr.Slider(
                    minimum=1,
                    maximum=24,
                    value=6,
                    step=1,
                    label="Warmup Steps",
                    info="Run all blocks during the first N steps",
                )
                end_percent = gr.Slider(
                    minimum=0.50,
                    maximum=1.00,
                    value=0.85,
                    step=0.05,
                    label="Stop Caching At",
                    info="Run all blocks for the final detail-refining steps",
                )
            with gr.Row():
                order = gr.Slider(
                    minimum=0,
                    maximum=2,
                    value=1,
                    step=1,
                    label="Extrapolation Order",
                    info="0 = reuse last residual (legacy); 1 = damped linear (recommended); 2 = damped quadratic",
                )

        self.infotext_fields = [
            PasteField(
                enable,
                lambda d: any(k in d for k in _FBC_INFOTEXT_KEYS),
            ),
            PasteField(threshold, "fbc_threshold"),
            PasteField(max_consecutive, "fbc_max_skips"),
            PasteField(warmup_steps, "fbc_warmup"),
            PasteField(end_percent, "fbc_end"),
            PasteField(
                order,
                lambda d: int(float(d["fbc_order"]))
                if "fbc_order" in d
                else (0 if any(k in d for k in _FBC_INFOTEXT_KEYS) else None),
            ),
        ]
        self.paste_field_names = [field.label for field in self.infotext_fields if field.label]

        return [enable, threshold, max_consecutive, warmup_steps, end_percent, order]

    def process_before_every_sampling(
        self,
        p,
        enable: bool,
        threshold: float = 0.045,
        max_consecutive: int = 1,
        warmup_steps: int = 6,
        end_percent: float = 0.85,
        order: int = 1,
        **kwargs,
    ):
        if not enable:
            return

        order_int = min(2, max(0, int(order)))
        unet = p.sd_model.forge_objects.unet
        steps = p.hr_second_pass_steps if getattr(p, "txt2img_upscale", False) else p.steps
        p.sd_model.forge_objects.unet = FirstBlockCacheNode.patch(
            unet,
            total_steps=steps,
            threshold=threshold,
            max_consecutive=int(max_consecutive),
            warmup_steps=int(warmup_steps),
            end_percent=end_percent,
            order=order_int,
        )

        p.extra_generation_params["fbc_threshold"] = threshold
        p.extra_generation_params["fbc_max_skips"] = int(max_consecutive)
        p.extra_generation_params["fbc_warmup"] = int(warmup_steps)
        p.extra_generation_params["fbc_end"] = end_percent
        p.extra_generation_params["fbc_order"] = order_int
