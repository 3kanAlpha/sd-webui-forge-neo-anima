# sd-webui-forge-neo for Anima-2.9B

RTX 3070（8GB VRAM / Ampere `sm_86`）向けに、Anima-2.9B の画像生成を出力精度を極力維持したまま軽量化・高速化したフォークです。  
主な変更点は、**混合精度 INT8（ConvRot）量子化**・**Fused QKV**・**Cross-Attention KV（`B=2→B=1` スライス再利用対応）/ 3D RoPE キャッシュ**・`comfy-kitchen` カーネル融合（`ck.adaln` / `ck.int8_linear` / `ck.int8_attention`）・**`First-Block Cache Integrated` / `CFG Cache Integrated`**・`--fast-fp16` 時の Block 0/39 実行時 FP16 化・`Qwen2DVAE` の VRAM 見積もり修正です。

## 量子化モデル作成スクリプトの使い方

元の BF16 チェックポイントから、Forge Neo / ComfyUI 互換の混合精度 INT8（ConvRot）モデルを作成します（元ファイルは変更しません）。

```powershell
.\venv\Scripts\python.exe tools\quantize_anima_int8.py
```

- **デフォルト入力**: `models\Stable-diffusion\anima29B_v10_bf16.safetensors`
- **デフォルト出力**: `models\Stable-diffusion\anima29B_v10_int8_convrot.safetensors`（変換時間: 約 5.4 秒 / 5.44 GB → 3.37 GB）

入出力パスや BF16 維持ブロックを変更する場合の例：

```powershell
.\venv\Scripts\python.exe tools\quantize_anima_int8.py `
  --input models\Stable-diffusion\anima29B_v10_bf16.safetensors `
  --output models\Stable-diffusion\anima29B_v10_int8_convrot.safetensors `
  --keep-blocks 0,39 `
  --groupsize 256
```

- **混合精度の構成**: Block 1〜38 の大型計算層（304 層：`self_attn.{q,k,v,output}_proj`, `cross_attn.{q,output}_proj`, `mlp.{layer1,layer2}`）を INT8 ConvRot 化し、外れ値の大きい Block 0 / 39 全層・`cross_attn.{k,v}_proj`・`adaln_modulation`・入出力層・`llm_adapter` は BF16 のまま維持します。
- **WebUI での利用**: `webui-user.bat` の推奨引数（`--use-ck-attention --cuda-stream --cuda-malloc --pin-shared-memory`）で起動し、Checkpoint に `anima29B_v10_int8_convrot.safetensors` を選択します。ビルトインの `First-Block Cache Integrated`・`CFG Cache Integrated`・`Spectrum Integrated`・`Sparse Attention Integrated` と併用可能です。

## 元モデル（BF16）との速度・精度比較

計測環境: NVIDIA GeForce RTX 3070 (8GB VRAM) / PyTorch 2.14.0+cu130 / `comfy-kitchen 0.2.41` / 1024×1024 (`B=2`, CFG あり) / `--use-ck-attention`

### 40 ブロック全層通し比較（最適化済み `anima.py` 上での BF16 vs 混合精度 INT8 ConvRot）

| 指標 | BF16（元モデル） | 混合精度 INT8 ConvRot | 差分 / 改善 |
|---|---:|---:|---:|
| ファイルサイズ | 5.44 GB | **3.37 GB** | -2.07 GB |
| モデルロード時間 | 3.65 秒 | **1.59 秒** | **2.30x** |
| DiT VRAM 使用量 | 5.19 GB | **3.12 GB** | **-2.07 GB**（スワップ解消） |
| ピーク VRAM | 5.96 GB | **3.89 GB** | **-2.07 GB** |
| 1 ステップ計算時間 | 1346.4 ms | **643.0 ms** | **2.09x** |
| 32 ステップ換算 | 約 43.1 秒 | **約 20.6 秒** | 約 22.5 秒短縮 |
| 出力精度（対 BF16） | 基準 | コサイン類似度 **0.999848** / 相対 L2 誤差 **0.01443** / SQNR **36.81 dB** | — |

※ Cross-Attention KV / 3D RoPE キャッシュによる再現誤差は `0.000000`（完全ロスレス）です。

### 参考：単層（Block 20 実重み）での精度・速度比較（対 FP32 基準、`M=8192`）

| 方式 | MLP1 (`2048→8192`) | MLP2 (`8192→2048`) | SQNR | コサイン類似度 |
|---|---:|---:|---:|---:|
| BF16 | 8.96 ms | 7.41 ms | 55.0–55.6 dB | 0.999998–0.999999 |
| **INT8 ConvRot (`ck.int8_linear`)** | **2.52 ms** | **2.61 ms** | **37.8–41.6 dB** | **0.999917–0.999965** |
| FP8 e4m3（参考・RTX 3070 非ネイティブ） | 6.47 ms | 6.93 ms | 26.1–30.8 dB | 0.998767–0.999587 |

## 追加高速化機能（精度優先）と実測ベンチマーク

既存の混合精度 INT8（ConvRot）チェックポイントをそのまま使いつつ、以下の追加最適化を実装しています（`presets.py` の既定値は変更していません）。

- **コアのロスレス最適化（常時有効・誤差 `0.000000`）**:
  - 毎ステップの GPU→CPU 同期（`timesteps` 一致判定および `torch.equal`）を軽量メタデータ比較へ置換。
  - CFG-Cache / NGMS / Spectrum 併用時の `B=2 → B=1` 遷移でもキャッシュ済み Cross-Attention KV の Cond スライスを再利用し、KV 再計算を全ステップ通して初回 1 回のみに削減。
- **`First-Block Cache Integrated`（新規ビルトイン拡張）**:
  - Block 0 の出力残差の相対 L1 変化が閾値未満のステップだけ Block 1〜39 をスキップし、`sigma` 軸上の弱ダンピング外挿（`Extrapolation Order`: 既定 `1`、`0` で従来の 0 次再利用、`2` で 2 次外挿）で残差を再構成します（Cond / Uncond ストリーム別に管理するため CFG-Cache と併用可能）。infotext 保存・復元対応（`fbc_order` 未記載の過去 infotext は自動で `0` 次互換復元）。
- **`CFG Cache Integrated`（新規ビルトイン拡張）**:
  - 中盤〜終盤の指定区間で CFG ガイダンス差分（`cond_denoised - uncond_denoised`）を `sigma` 軸上の弱ダンピング外挿（`Extrapolation Order`: 既定 `1`、`0` で従来の 0 次再利用、`2` で 2 次外挿）で予測し、Uncond 推論を省いて `B=1`（Cond のみ）で実行します。infotext 保存・復元対応（`cfg_cache_order` 未記載の過去 infotext は自動で `0` 次互換復元）。
- **Block 0 / 39 の実行時 FP16 化（`--fast-fp16` 指定時のみ有効・チェックポイント無変更）**:
  - 起動引数に `--fast-fp16` を追加すると、BF16 維持ブロック（Block 0 / 39）を実行時に FP16＋cuBLAS FP16 累算で処理し、約 1 秒/32 steps 追加短縮します（精度最優先の既定動作では BF16 を維持）。

### 実画像生成ベンチマーク（`Euler` + `SGM Uniform` / 1024×1024）

計測条件: RTX 3070 (8GB) / `anima29B_v10_int8_convrot.safetensors` + `Qwen3-0.6B` + `Qwen2D VAE` / `CFG=4.0`, `Shift=3.0` / 基準は同条件 32 steps（Block 0/39 BF16・キャッシュ無効）の 1024×1024 デコード画像

| 設定（`Euler` + `SGM Uniform`） | DiT 時間 | 速度比 | SSIM | PSNR | MAE (/255) | Latent 類似度 | 備考 |
|---|---:|---:|---:|---:|---:|---:|---|
| ベースライン（32 steps・キャッシュなし） | 20.35 秒 | 1.00x | 1.0000 | ∞ | 0.00 | 1.000000 | 基準 |
| **`FBC` 単独（既定: `thr=0.045, max=1, warmup=6, end=0.85`, 32st）** | **17.59 秒** | **1.16x** | **0.9599** | **29.08 dB** | **3.68** | **0.997676** | **最高精度（5st スキップ）** |
| **`CFG-Cache` 単独（`int=2, 0.25–0.90`, 32st）** | **17.09 秒** | **1.19x** | **0.9189** | **24.23 dB** | **6.09** | **0.990209** | KV 再計算 1 回のみ |
| `CFG-Cache` 単独（`int=2, 0.25–1.00`, 32st） | 16.83 秒 | 1.21x | 0.9178 | 24.21 dB | 6.14 | 0.990142 | 終盤まで適用 |
| **`FBC (既定)` + `CFG-Cache (0.25–0.90)`（32st）** | **15.98 秒** | **1.27x** | **0.9169** | **24.33 dB** | **6.20** | **0.990117** | **精度・速度バランス推奨** |
| `FBC (thr=0.055, w=4, e=0.90)` + `CFG-Cache (0.25–0.90)`（32st） | 13.55 秒 | 1.50x | 0.8485 | 20.54 dB | 11.57 | 0.976433 | 10st スキップ・高速寄り |
| 24 steps 単独（キャッシュなし） | 15.44 秒 | 1.32x | 0.8666 | 21.54 dB | 10.34 | 0.980917 | ステップ削減のみ |
| **24 steps + `CFG-Cache (int=2, 0.25–0.90)`** | **12.97 秒** | **1.57x** | **0.8539** | **20.44 dB** | **11.54** | **0.977986** | **ステップ削減併用** |
| （参考）`--fast-fp16`（Block 0/39 FP16 化のみ, 32st） | 19.33 秒 | 1.07x | 0.9164 | 23.85 dB | 6.28 | 0.990649 | 同セッション基準 20.59 秒比 |

- **精度最優先のおすすめ**: `First-Block Cache Integrated`（既定値: `thr=0.045, max=1, warmup=6, end=0.85`）単体で **SSIM 0.960 / PSNR 29.1 dB** のまま **1.16x**、さらに `CFG Cache Integrated`（既定値: `int=2, 0.25–0.90`）を併用すると **SSIM 0.917 / PSNR 24.3 dB** で **1.27x**（24 steps 単独より高精度かつほぼ同速）。
- **さらなる時短**: `Euler` + `SGM Uniform` の **24 steps** に `CFG Cache Integrated` を併用すると **12.97 秒（1.57x、元 BF16 43.1 秒比で約 3.3x）** まで短縮できます。

---

<h1 align="center">Stable Diffusion WebUI Forge - Neo</h1>

<p align="center"><sup>
[ <b>Neo</b> | <a href="https://github.com/Haoming02/sd-webui-forge-classic/tree/classic#stable-diffusion-webui-forge---classic">Classic</a> ]
</sup></p>

<p align="center"><img src="html\ui.webp" width=768 alt="UI"></p>

<blockquote><i>
<b>Stable Diffusion WebUI Forge</b> is a platform on top of the original <a href="https://github.com/AUTOMATIC1111/stable-diffusion-webui">Stable Diffusion WebUI</a> by <ins>AUTOMATIC1111</ins>, to make development easier, optimize resource management, speed up inference, and study experimental features.<br>
The name "Forge" is inspired by "Minecraft Forge". This project aims to become the Forge of Stable Diffusion WebUI.<br>
<p align="right">- <b>lllyasviel</b><br>
<sup>(paraphrased)</sup></p>
</i></blockquote>

<br>

"**Neo**" mainly serves as an continuation for the "`latest`" version of Forge, which was built on [Gradio](https://github.com/gradio-app/gradio) `4.40.0` before lllyasviel became too busy... Additionally, this fork is focused on optimization and usability, with the main goal of being able to run the latest popular models via an easy-to-use GUI.

> [!Tip]
> [How to Install](#installation)

<br>

## Features [Nov.]
> Most base features of the original [Automatic1111 Webui](https://github.com/AUTOMATIC1111/stable-diffusion-webui) should still function

#### New Features

- [X] Support [Moss-Image](https://huggingface.co/OpenMOSS-Team/MOSS-Image-SFT)
- [X] JSON Builder
- [X] Support **Moss-Image-Edit**
    - require specific [LoRA](https://huggingface.co/chinoll/Moss-Image-Edit)
- [X] Support [Qwen-Image-2.1](https://huggingface.co/Qwen/Qwen-Image-2.1)
- [X] Support [Krea 2](https://huggingface.co/krea/Krea-2-Turbo)
- [X] Support **Krea 2 Identity Edit**
    - require specific [LoRA](https://civitai.com/models/2761113/krea-2-identity-edit)
- [X] Support [Anima 2B](https://huggingface.co/circlestone-labs/Anima) / [Anima 2.9B](https://huggingface.co/Gazingstars123/Anima-2.9B) / [Anima 3.8B](https://huggingface.co/lylogummy/Anima-3.8B)
    - automatically map LoRA / Controllllite for 2.9B & 3.8B
    - `qwen35_4b` adapter requires [Extension](https://github.com/GumGum10/forge-anima-3.8B)
- [X] Support **Anima Edit**
    - require specific [LoRA](https://civitai.com/models/2650553/anima-edit)
- [X] Support [Flux.2-Klein](https://huggingface.co/black-forest-labs/FLUX.2-klein-4B)
    - `4B` / `9B` (**not** `FLUX.2-Dev`)

> [!Note]
> To toggle between `img2img` and `reference` for Models with Edit capability, refer to **Settings/Stable Diffusion**

- [X] Support **Anima RGBA**
    - require specific [LoRA & VAE](https://huggingface.co/localai0301/Anima-RGBA)

> [!Tip]
> Set `img2img_background_color` to `(255, 255, 255)` to support `img2img` for transparent image

- [X] Support [Ernie-Image](https://huggingface.co/baidu/ERNIE-Image)
- [X] Support [PiD 1.5](https://huggingface.co/nvidia/PiD)
    - `sdxl` / `qwen` / `flux1` / `flux2` (**not** `PixelDiT`)
    - use `PiD Integrated` to automatically upscale after generation
- [X] Support [Z-Image](https://huggingface.co/Tongyi-MAI/Z-Image)
- [X] Support [Wan 2.2](https://github.com/Wan-Video/Wan2.2)
    - `14B` (**not** `5B`)
    - use `Refiner` to achieve **High Noise** / **Low Noise** switching

> [!Important]
> To export a video, you need to have **[FFmpeg](https://ffmpeg.org/)** installed

- [X] Support [Mugen](https://huggingface.co/CabalResearch/Mugen)
    - display the `Shift` slider for `xl` preset in **Settings/Presets/XL**
- [X] Support advanced **SDXL** models

> [!Note]
> - **v-prediction:** `state_dict` must include "`v_pred`"
> - **Zero Terminal SNR:** `state_dict` must include "`ztsnr`"
> - **Rectified Flow:** the model must include "`rectified`" in its path *(**e.g.** file name or folder name)*

- [X] Support [Qwen-Image](https://huggingface.co/Qwen/Qwen-Image) / [Qwen-Image-Edit](https://huggingface.co/Qwen/Qwen-Image-Edit-2509)

> [!Note]
> To be detected as an **Edit** model, the model must include both "`qwen`" and "`edit`" in its path *(**e.g.** file name or folder name)*

- [X] Support [Flux Kontext](https://huggingface.co/black-forest-labs/FLUX.1-Kontext-dev)

> [!Note]
> To be detected as a **Kontext** model, the model must include "`kontext`" in its path *(**e.g.** file name or folder name)*

- [X] Implement `ImageStitch Integrated`
    - support multi-image inputs for **Edit** models
    - support FirstLastFrameToVideo for `Wan 2.2`
- [X] Enforce Reference Resize
    - **Edit** models resize image inputs to 1 megapixel by default
    - adjust in **Settings/Stable Diffusion**
- [X] Support [Nunchaku](https://github.com/nunchaku-tech/nunchaku) (`SVDQ`) Models (**Deprecated**)
    - `flux-dev`, `flux-krea`, `flux-kontext`, `qwen-image`, `qwen-image-edit`, `z-image-turbo`
    - only `Flux` and `Qwen` support LoRA currently
    - see [Commandline](#by-neo)
- [X] Support [Lumina-Image-2.0](https://huggingface.co/Alpha-VLLM/Lumina-Image-2.0)
- [X] Support [Chroma1-HD](https://huggingface.co/lodestones/Chroma1-HD)
- [X] Support **MixedPrecision** Models
    - `fp4mixed` / `fp8mixed` / `mxfp8` / `nvfp4` / `fp8_scaled` / `int8_convrot` / `convrot_w4a4` / `asym_w4a8_int8` / `w6a8_int8`
- [X] Support [Flux.2-Small-Decoder](https://huggingface.co/black-forest-labs/FLUX.2-small-decoder/blob/main/full_encoder_small_decoder.safetensors) & [Qwen2D VAE](https://huggingface.co/Anzhc/Qwen2D-VAE/blob/main/Qwen2D_VAE.safetensors)

<br>

> [!Tip]
> Check out [Download Models](https://github.com/Haoming02/sd-webui-forge-classic/wiki/Download-Models) for where to get each model and the accompanying modules

> [!Tip]
> Check out [Inference References](https://github.com/Haoming02/sd-webui-forge-classic/wiki/Inference-References) for how to use each model and the recommended parameters

<br>

- [X] Rewrite Preset System
    - now save the checkpoint/module selection and parameters per each Preset

> [!Note]
> This overrides the `UI Defaults` for the controlled parameters

- [X] Enforce Resolution Steps
    - dimensions must be multiples of `64` by default
    - adjust in **Settings/System**
- [X] Support [uv](https://github.com/astral-sh/uv) package manager
    - drastically speed up installation
    - require **manually** installing [uv](https://github.com/astral-sh/uv/releases)
    - see [Commandline](#by-neo)
- [X] Support [SageAttention](https://github.com/thu-ml/SageAttention), [FlashAttention](https://github.com/Dao-AILab/flash-attention), [ComfyKitchenAttention](https://github.com/Comfy-Org/comfy-kitchen), `fp16_accumulation`
    - see [Commandline](#by-neo)
- [X] Implement [Radial Attention](https://github.com/mit-han-lab/radial-attention)
    - speed up `Wan 2.2`
    - require **manually** installing [SpargeAttn](https://github.com/thu-ml/SpargeAttn)
- [X] Implement [Sol-Attn](https://arxiv.org/abs/2607.24027)
    - speed up inference
- [X] Implement fast `state_dict` switching for Refiner
    - enable in **Settings/Refiner**
- [X] Implement RescaleCFG
    - reduce burnt colors; mainly for `v-pred` checkpoints
    - enable in **Settings/UI Alternatives**
- [X] Implement MaHiRo
    - alternative CFG calculation; improve prompt adherence
    - enable in **Settings/UI Alternatives**
- [X] Implement DeGrid
    - remove VAE artifacts
- [X] Implement [Spectrum](https://github.com/hanjq17/Spectrum)
    - speed up inference
- [X] Implement [Epsilon Scaling](https://github.com/comfyanonymous/ComfyUI/pull/10132)
    - enable in **Settings/Stable Diffusion**
- [X] Implement `torch.compile`
    - speed up inference after compilation
    - require `triton`
- [X] Implement alternative Prompt Box layouts
- [X] Implement tiled `Conv2d` for VAE
    - reduce memory usage; reduce speed
    - see [Commandline](#by-neo)
- [X] Implement full precision calculation for `Mask blur` blending
    - enable in **Settings/img2img**
- [X] Support TAESD / TAEHV live preview for all models
- [X] Support video previews for ExtraNetworks
- [X] Support loading upscalers in `half` precision
    - speed up; reduce quality
    - enable in **Settings/Upscaling**
- [X] Support running tile composition on GPU
    - enable in **Settings/Upscaling**
- [X] Support (short) videos in **Extras** tab
- [X] Add support for `.avif`, `.heif`, and `.jxl` image formats
- [X] Checkpoint cards now also apply preferred Text Encoder & VAE
- [X] Automatically determine the optimal row count for `X/Y/Z Plot`
- [X] Update **LLLite** Controlnet
    - [SDXL](https://huggingface.co/kohya-ss/controlnet-lllite/tree/main) / [Anima](https://huggingface.co/kohya-ss/Anima-LLLite/tree/main)
    - support `MultiDiffusion`
- [X] Support **Union** Controlnet
    - [SDXL](https://huggingface.co/xinsir/controlnet-union-sdxl-1.0) / [Chenkin](https://civitai.com/models/2527960/chenkin-unicontrol-xl)
- [X] Support **Region** Controlnet
    - [Anima](https://huggingface.co/Sen-sou/Anima-LLLite-Regional-Controlnet)
    - use the **Region** mode to create color masks
- [X] Implement **LoRA Control**
    - require **on-the-fly** LoRA
    - require syntax `<lora:name:[w1@t1, w2@t2, ...]>`
    - see [comment](https://github.com/Haoming02/sd-webui-forge-classic/issues/1439#issuecomment-5539099537) for example

#### Removed Features

- [X] SD2
- [X] SD3
- [X] Forge Spaces
- [X] Hypernetworks
- [X] CLIP Interrogator
- [X] Deepbooru Interrogator
- [X] Textual Inversion Training
- [X] Some built-in Extensions
- [X] Some built-in Scripts
- [X] Some Samplers & Schedulers
- [X] Some Compatibility Settings
- [X] Stealth Infotext
- [X] `spandrel-extra-arches` Support
    - manually install the package to use `CodeFormer`
- [X] `bitsandbytes` Support
- [X] `DirectML` Support
- [ ] `Nunchaku` Support

#### Optimizations

- [X] **[Comfy]** Rewrite the Backend *(`memory_management.py`, `ModelPatcher`, `attention.py`, etc.)*
- [X] No longer `git` `clone` any repository on fresh install
- [X] No longer create the UI twice when using `--api`
- [X] No longer install `open-clip`
- [X] No longer reinstall `onnxruntime`
- [X] Fix memory leak when switching checkpoints
- [X] Restore the ability to drag-and-drop images onto `gr.Image` that already contains image
- [X] Speed up launch time
- [X] Speed up model loading
- [X] Improve timer logs
- [X] Remove unused `cmd_args`
- [X] Remove unused `args_parser`
- [X] Remove unused `shared_options`
- [X] Remove legacy codes
- [X] Fix some typos
- [X] Fix automatic `Tiled VAE` fallback
- [X] Fix `Tiling` for SD1 and SDXL
- [X] Pad conditioning for SDXL
- [X] Remove duplicated upscaler codes
- [X] Update [spandrel](https://github.com/chaiNNer-org/spandrel)
    - support new upscaler architectures

> [!Note]
> Put every upscaler (`.pth` / `.safetensors`) inside the `ESRGAN` folder

> [!Tip]
> Check out [OpenModelDB](https://openmodeldb.info/) for where to get upscalers

- [X] Improve `ForgeCanvas`
    - brush adjustments
    - customization
    - deobfuscate
    - eraser
    - hotkeys
    - mobile friendly
- [X] Optimize upscaler logics
- [X] Optimize certain operations in `Spandrel`
- [X] Optimize certain operations for `VAE`
- [X] Speed up model loading
- [X] Streamline model sorting
- [X] Improve color correction
- [X] Improve memory management
- [X] Unload all models on `OutOfMemory`
- [X] Update the implementation for `X/Y/Z Plot`
- [X] Update the implementation for `Soft Inpainting`
- [X] Update the implementation for `MultiDiffusion`
- [X] Update the implementation for `uni_pc` and `LCM` samplers
- [X] Update the implementation of LoRAs
- [X] Streamline Model Refresh
    - clicking refresh in Quicksettings will now also update `Hires. fix`, `Refiner`, and `X/Y/Z Plot` dropdowns
- [X] Revamp settings
    - improve formatting
    - update descriptions
- [X] Revamp extensions
    - improve formatting
    - now pull from 3rd-party index
- [X] Check for Extension updates in parallel
- [X] Move `embeddings` folder into `models` folder
- [X] Infotext Rewrite
    - allow switching Models and Modules
    - save `emphasis` properly
    - correct default values
- [X] ControlNet Rewrite
    - change Units to `gr.Tab`
    - improve `masks` & `buttons`
    - remove multi-inputs, as they are "[misleading](https://github.com/lllyasviel/stable-diffusion-webui-forge/discussions/932)"
- [X] Checkpoint Merger Rewrite
    - update ui
    - support modern models
- [X] Refiner Rewrite
    - update ui
    - improve tooltips
    - implement `Refiner CFG Scale`
- [X] Improve inference speed
- [X] Improve non-Nvidia support
- [X] Lint & Format
- [X] Update `Pillow`
    - faster image processing
- [X] Update `protobuf`
    - faster `insightface` loading
- [X] Update `gguf`
    - support new quant types
- [X] Update to latest PyTorch
    - `torch==2.14.0+cu130`

> [!Note]
> If your GPU does not support the latest PyTorch, manually [install](https://github.com/Haoming02/sd-webui-forge-classic/wiki/Extra-Installations#older-pytorch) older version of PyTorch

- [X] Update some packages to newer versions
- [X] Update recommended Python to `3.13.15`
- [X] many more... :tm:

<br>

## Commandline
> These flags can be added after the `set COMMANDLINE_ARGS=` line in the `webui-user.bat` *(in the same line ; separate each flag with space)*

> [!Tip]
> Use `python launch.py --help` to see all available flags

- `--xformers`: Install the `xformers` package to speed up generation

> [!Warning]
> `xformers` does **not** support `RTX 50s`

- `--port`: Specify a server port to use
    - defaults to `7860`
- `--api`: Enable [API](https://github.com/AUTOMATIC1111/stable-diffusion-webui/wiki/API) access

#### by. Neo

- `--cuda-malloc`: Improve memory allocation
- `--cuda-stream`: Enable async weight offloading
- `--pin-shared-memory`: Improve RAM utilization
- `--expandable-segments`: Enable experimental PyTorch allocator *(may prevent `OutOfMemory` errors on certain platforms)*

<br>

- `--uv`: Replace the `python -m pip` calls with `uv pip` to massively speed up package installation
    - require **uv** to be installed first *(see [Extra Installations](https://github.com/Haoming02/sd-webui-forge-classic/wiki/Extra-Installations))*
- `--uv-symlink`: Same as above; but additionally pass `--link-mode symlink` to the commands
    - significantly reduce installation size (`~7 GB` to `~100 MB`)
- `--uv-local-cache`: Same as above; but additionally set `UV_CACHE_DIR` to a `.uv-cache` folder within WebUI directory
    - speed up installation on non-default drive *(**i.e.** not `C:` on Windows)*
    - allow clean uninstallation by simply deleting the WebUI directory

> [!Important]
> `symlink` means it will directly access the packages from the cache folder instead of copying the packages over ; refrain from clearing the cache when using this option

<br>

- `--model-ref`: Points to a central `models` folder that contains all your models
    - said folder should contain subfolders like `Stable-diffusion`, `Lora`, `VAE`, `ESRGAN`, etc.

> [!Important]
> This simply **replaces** the `models` folder rather than adding on top of it

<br>

- `--forge-ref-a1111-home`: Point to an Automatic1111 installation to load its `models` folders
    - **i.e.** `Stable-diffusion`, `text_encoder`, etc.

- `--forge-ref-comfy-home`: Point to a ComfyUI installation to load its `models` folders
    - **i.e.** `diffusion_models`, `clip`, etc.
- `--forge-ref-comfy-yaml`: Point to the ComfyUI `extra_model_paths.yaml` to load its configurations
    - **i.e.** `base_path`, `checkpoints`, etc.

<br>

- `--sage`: Install the `sageattention` package to speed up generation
    - will also attempt to install `triton` automatically
- `--flash`: Install the `flash_attn` package to speed up generation
- `--nunchaku`: Install the `nunchaku` package to inference SVDQ models

<br>

- `--fast-fp8`: Use the `torch._scaled_mm` function when the model type is `float8_e4m3fn`
- `--fast-fp16`: Enable the `allow_fp16_accumulation` option
- `--autotune`: Enable the `torch.backends.cudnn.benchmark` option
    - this is slower in my experience...
- `--tiled-conv2d`: Replace `Conv2d` ops with tiled variants
    - has greater reduction for **SD1** and **SDXL** VAE; less for **Wan** VAE
    - `64` / `128` / `256` / `512`

<br>

- `--disable-preset`: Remove the specified Preset(s) from the dropdown and settings
- `--sort-preset`: Sort the Preset dropdown alphabetically

<br>

- `--use-ck-attention`: Use the Comfy-Kitchen attention to speed up generation
    - override other attention packages
- `--enable-triton-backend`: Enable the use of Triton backend in `comfy-kitchen`
    - *might* speed up inference
- `--force-w4a8`: Always load `convrot_w4a4` models in `w4a8` format instead
    - improve quality
- `--pynvml`: Use the NVIDIA Management Library to determine the actual amount of free VRAM
    - prevent system freeze when running other programs

<br>

## Installation

0. Install **[git](https://git-scm.com/downloads)**
1. Clone the Repo
    ```bash
    git clone https://github.com/Haoming02/sd-webui-forge-classic sd-webui-forge-neo --branch neo
    ```

2. Setup Python

<br>

<details>
<summary>Recommended Method</summary>

- Install **[uv](https://github.com/astral-sh/uv#installation)**
- Set up **venv**
    ```bash
    cd sd-webui-forge-neo
    uv venv venv --python 3.13 --seed
    ```
- Add the `--uv` flag to `webui-user.bat`

</details>

<br>

<details>
<summary>Deprecated Method</summary>

- Install **[Python 3.13.12](https://www.python.org/downloads/release/python-31312/)**
    - Remember to enable `Add Python to PATH`

</details>

<br>

3. **(Optional)** Configure [Commandline](#commandline)
4. Launch the WebUI via `webui-user.bat`
5. During the first launch, it will automatically install all the requirements
6. Once the installation is finished, the WebUI will start in a browser automatically

<br>

> [!Tip]
> - For **AMD**, refer to <a href="https://github.com/CS1o/Stable-Diffusion-Info/wiki/Webui-Installation-Guides#amd-forge-neo-with-rocm"><ins>CS1o</ins> 's Guide</a>
> - For **Linux** and **macOS**, refer to [Wiki](https://github.com/Haoming02/sd-webui-forge-classic/wiki/Unix)
> - For **Docker** (`Nvidia` / `AMD`), refer to [Docker](docker/)

<br>

> [!Tip]
> Check out [Extra Installations](https://github.com/Haoming02/sd-webui-forge-classic/wiki/Extra-Installations) for how to install `git`, `uv`, and `FFmpeg`

<br>

## Attention Functions

> [!Note]
> The `--xformers`, `--flash`, and `--sage` args are only responsible for installing the packages, **not** whether its respective attention is used *(this also means you can remove them once the packages are successfully installed)*

> [!Caution]
> Do **not** just blindly install all of them <br>
> Nowadays the native PyTorch `scaled_dot_product_attention` is usually as fast, and also more stable

**Forge Neo** tries to import the packages and automatically choose the first available attention function in the following order:

1. `SageAttention`
2. `FlashAttention`
3. `xformers`
4. `PyTorch`
5. `Basic`

> [!Tip]
> To skip a specific attention, add the respective disable arg such as `--disable-sage`

<br>

## Issues & Requests

- **Issues** about removed features will simply be ignored
- **Issues** that is obviously user-error will simply be ignored
- **Issues** regarding **AMD** GPU will simply be ignored
- **Issues** running non-official models will simply be ignored
    - do not just randomly download every single finetune/quant you find
- **Issues** about 3rd-party Extensions will simply be ignored
    - extension should support the UI, not the other way around
- **Issues** caused by [StabilityMatrix](https://github.com/LykosAI/StabilityMatrix) will simply be ignored
    - only open an Issue if you can reproduce it on a clean install following the official [Installation](#installation) instruction

> [!Caution]
> - If you post **NSFW** images/videos, you will immediately be banned
>     - the sole discretion is on me ; if you are unsure, just generate `cats` and `dogs`...

<hr>

> [!Tip]
> Check out the [Wiki](https://github.com/Haoming02/sd-webui-forge-classic/wiki) & [FAQ](https://github.com/Haoming02/sd-webui-forge-classic/issues/414)

<br>

<p align="center">
Special thanks to <b>AUTOMATIC1111</b>, <b>lllyasviel</b>, and <b>comfyanonymous</b>, <b>kijai</b>, <b>city96</b>, <br>
along with the rest of the contributors, <br>
for their invaluable efforts in the open-source image generation community
</p>

<br>

<p align="right">
<sub><i>
Buy me a <a href="https://ko-fi.com/Haoming">Coffee</a> ☕~
</i></sub>
<br>
<sub><i>
<a href="https://paypal.me/hmgamingdonation">PayPal</a> me 💳~
</i></sub>
</p>
