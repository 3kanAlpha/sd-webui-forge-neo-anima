"""
Offline mixed-precision INT8 (ConvRot) quantizer for Anima-2.9B checkpoints.

Produces a ComfyUI / Forge Neo compatible `comfy_quant` safetensors file using
`int8_tensorwise` (per-channel / per-row scale + Hadamard ConvRot) for the heavy
compute layers in blocks 1..38 while keeping sensitive layers (Block 0, Block 39,
cross_attn k/v projections, adaln_modulation, embedders, final_layer, llm_adapter)
in original BF16.
"""

import argparse
import json
import os
import re
import time

import torch
from comfy_kitchen.tensor import TensorWiseINT8Layout
from safetensors import safe_open
from safetensors.torch import save_file

QUANT_TARGET_SUFFIXES = (
    "self_attn.q_proj",
    "self_attn.k_proj",
    "self_attn.v_proj",
    "self_attn.output_proj",
    "cross_attn.q_proj",
    "cross_attn.output_proj",
    "mlp.layer1",
    "mlp.layer2",
)

BLOCK_WEIGHT_RE = re.compile(r"^(net\.)?blocks\.(\d+)\.(.+)\.weight$")


def parse_block_set(spec: str) -> set[int]:
    out: set[int] = set()
    for token in spec.split(","):
        token = token.strip()
        if not token:
            continue
        if "-" in token:
            a, b = token.split("-", 1)
            out.update(range(int(a), int(b) + 1))
        else:
            out.add(int(token))
    return out


def make_comfy_quant_tensor(convrot: bool, groupsize: int) -> torch.Tensor:
    conf: dict = {"format": "int8_tensorwise"}
    if convrot:
        conf["convrot"] = True
        conf["convrot_groupsize"] = groupsize
    return torch.tensor(list(json.dumps(conf).encode("utf-8")), dtype=torch.uint8)


def should_quantize(key: str, keep_blocks: set[int], quant_cross_kv: bool, quant_adaln: bool) -> bool:
    m = BLOCK_WEIGHT_RE.match(key)
    if not m:
        return False
    blk_idx = int(m.group(2))
    layer_name = m.group(3)
    if blk_idx in keep_blocks:
        return False
    if layer_name in QUANT_TARGET_SUFFIXES:
        return True
    if quant_cross_kv and layer_name in ("cross_attn.k_proj", "cross_attn.v_proj"):
        return True
    if quant_adaln and layer_name.startswith("adaln_modulation_"):
        return True
    return False


def quantize_checkpoint(
    input_path: str,
    output_path: str,
    *,
    keep_blocks: set[int],
    convrot: bool = True,
    groupsize: int = 256,
    quant_cross_kv: bool = False,
    quant_adaln: bool = False,
):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t0 = time.perf_counter()

    out_sd: dict[str, torch.Tensor] = {}
    quant_count = 0
    bf16_count = 0
    quant_bytes = 0
    bf16_bytes = 0

    comfy_quant_template = make_comfy_quant_tensor(convrot=convrot, groupsize=groupsize)

    with safe_open(input_path, framework="pt", device="cpu") as f:
        metadata = dict(f.metadata() or {})
        metadata["format"] = "pt"
        keys = list(f.keys())

        for key in keys:
            tensor = f.get_tensor(key)
            if should_quantize(key, keep_blocks, quant_cross_kv, quant_adaln) and tensor.ndim == 2:
                w_dev = tensor.to(device=device, dtype=torch.bfloat16)
                qdata, params = TensorWiseINT8Layout.quantize(
                    w_dev,
                    is_weight=True,
                    per_channel=True,
                    convrot=convrot,
                    convrot_groupsize=groupsize,
                )
                prefix = key[: -len("weight")]
                qdata_cpu = qdata.to(device="cpu", dtype=torch.int8).contiguous()
                scale_cpu = params.scale.to(device="cpu", dtype=torch.float32).contiguous()

                out_sd[key] = qdata_cpu
                out_sd[f"{prefix}weight_scale"] = scale_cpu
                out_sd[f"{prefix}comfy_quant"] = comfy_quant_template.clone()

                quant_count += 1
                quant_bytes += qdata_cpu.numel() * qdata_cpu.element_size() + scale_cpu.numel() * scale_cpu.element_size()
                del w_dev, qdata, params
            else:
                out_sd[key] = tensor.contiguous()
                bf16_count += 1
                bf16_bytes += tensor.numel() * tensor.element_size()

    if device.type == "cuda":
        torch.cuda.synchronize()
        torch.cuda.empty_cache()

    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    save_file(out_sd, output_path, metadata=metadata)

    elapsed = time.perf_counter() - t0
    in_gb = os.path.getsize(input_path) / (1024**3)
    out_gb = os.path.getsize(output_path) / (1024**3)
    print(f"Done in {elapsed:.2f}s")
    print(f"  Input : {input_path} ({in_gb:.2f} GB)")
    print(f"  Output: {output_path} ({out_gb:.2f} GB)")
    print(f"  Quantized layers : {quant_count} ({quant_bytes / 1024**2:.1f} MB) [convrot={convrot}, groupsize={groupsize}]")
    print(f"  BF16 kept tensors: {bf16_count} ({bf16_bytes / 1024**2:.1f} MB) [keep_blocks={sorted(keep_blocks)}]")


def main():
    parser = argparse.ArgumentParser(description="Convert Anima-2.9B BF16 checkpoint to mixed-precision INT8 ConvRot")
    parser.add_argument(
        "--input",
        default=r"models\Stable-diffusion\anima29B_v10_bf16.safetensors",
        help="Input BF16 safetensors path",
    )
    parser.add_argument(
        "--output",
        default=r"models\Stable-diffusion\anima29B_v10_int8_convrot.safetensors",
        help="Output mixed-precision INT8 safetensors path",
    )
    parser.add_argument(
        "--keep-blocks",
        default="0,39",
        help="Comma-separated block indices (or ranges like 0-1,39) to keep in BF16",
    )
    parser.add_argument("--groupsize", type=int, default=256, help="ConvRot Hadamard group size (default: 256)")
    parser.add_argument("--no-convrot", action="store_true", help="Disable ConvRot Hadamard rotation")
    parser.add_argument("--quant-cross-kv", action="store_true", help="Also quantize cross_attn k_proj/v_proj")
    parser.add_argument("--quant-adaln", action="store_true", help="Also quantize adaln_modulation linear layers")
    args = parser.parse_args()

    quantize_checkpoint(
        args.input,
        args.output,
        keep_blocks=parse_block_set(args.keep_blocks),
        convrot=not args.no_convrot,
        groupsize=args.groupsize,
        quant_cross_kv=args.quant_cross_kv,
        quant_adaln=args.quant_adaln,
    )


if __name__ == "__main__":
    main()
