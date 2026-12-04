# Anima-2.9B Inference Speedup Hacks (`upstream/neo` 差分ドキュメント)

このドキュメントは、本リポジトリ（`dev/anima-hack`）において **`upstream/neo` の最新（`1d8acfe7` 時点）との差分** として独自に実装・改変された **Anima-2.9B 推論高速化および軽量化のための新機能・最適化** をまとめた技術リファレンスです。

主なターゲット環境は **NVIDIA RTX 3070（8GB VRAM / Ampere `sm_86`）** であり、出力精度を極力維持したまま、VRAM 逼迫によるスワップの解消とステップ計算の大幅な短縮を実現することを目的としています。

---

## 目次

1. [全体像と変更ファイル一覧](#1-全体像と変更ファイル一覧)
2. [混合精度 INT8（ConvRot）オフライン量子化](#2-混合精度-int8convrotオフライン量子化)
3. [モデルロード後最適化フックと Self-Attention Fused QKV](#3-モデルロード後最適化フックと-self-attention-fused-qkv)
4. [`comfy-kitchen` カーネル融合と DiT 内部演算の効率化](#4-comfy-kitchen-カーネル融合と-dit-内部演算の効率化)
5. [完全ロスレス・キャッシング（3D RoPE / Cross-Attention KV）](#5-完全ロスレスキャッシング3d-rope--cross-attention-kv)
6. [`--fast-fp16` 時の BF16 維持ブロック実行時 FP16 化](#6---fast-fp16-時の-bf16-維持ブロック実行時-fp16-化)
7. [新規ビルトイン拡張によるステップ・計算量削減](#7-新規ビルトイン拡張によるステップ計算量削減)
   - [First-Block Cache Integrated (FBC)](#71-first-block-cache-integrated-fbc)
   - [CFG Cache Integrated](#72-cfg-cache-integrated)
   - [Spectrum Integrated の infotext 復元修正](#73-spectrum-integrated-の-infotext-復元修正)
8. [`torch.compile` 向け Attention カスタム Op 登録](#8-torchcompile-向け-attention-カスタム-op-登録)
9. [`Qwen2DVAE` の VRAM 見積もり修正](#9-qwen2dvae-の-vram-見積もり修正)
10. [起動スクリプトとキャッシュ設定](#10-起動スクリプトとキャッシュ設定)
11. [実測ベンチマークサマリー](#11-実測ベンチマークサマリー)

---

## 1. 全体像と変更ファイル一覧

`upstream/neo` からの独自変更は全 14 ファイルで構成されています。最適化は **「モデル軽量化（量子化）」→「ロード時最適化」→「完全ロスレスな推論コア最適化」→「任意有効化の近似キャッシュ拡張」→「周辺インフラ最適化」** の 5 層に分かれています。

```mermaid
flowchart TD
    A["tools/quantize_anima_int8.py: 混合精度 INT8 ConvRot 量子化"] --> B["backend/loader.py: post_load_optimize() フック"]
    B --> C1["Fused QKV: SelfCrossAttention.fuse_qkv()"]
    B --> C2["Block 0/39 実行時 FP16 化 (--fast-fp16 時のみ)"]
    C1 --> D["Anima DiT 推論コア (ck.adaln / ck.int8_linear 融合・3D フラット実行・RoPE/KV キャッシュ)"]
    C2 --> D
    E["sampling_function.py / condition.py: uniform_timestep・メタデータ KV キャッシュキー"] --> D
    F["CFG Cache Integrated: 中盤〜終盤を B=1 化"] --> E
    G["First-Block Cache Integrated: Block 1〜39 スキップ"] --> D
    H["backend/attention.py: ck.int8_attention / sageattn custom_op 化"] --> D
    I["backend/patcher/vae.py: Qwen2DVAE VRAM 見積もり修正"] --> J["デコード / VRAM 管理安定化"]
```

### 変更ファイル一覧（`upstream/neo..HEAD`）

| ファイル | 種別 | 主な役割 |
|---|---|---|
| `tools/quantize_anima_int8.py` | 新規 | BF16 チェックポイントから混合精度 INT8（ConvRot）モデルを作成するオフライン量子化スクリプト |
| `backend/loader.py` | 改変 | `load_state_dict()` 直後に `model.post_load_optimize()` を呼び出すフックを追加 |
| `backend/nn/anima.py` | 改変 | Fused QKV、`ck.adaln` / `ck.int8_linear` 融合、フラット 3D 実行、3D RoPE / Cross-Attn KV キャッシュ、均一 timestep 縮約、FBC 統合、`--fast-fp16` 対応 |
| `backend/sampling/condition.py` | 改変 | `ConditionCrossAttn.process_cond()` に元テンソルの識別メタデータ（`_source_key` / `_source_tensor`）を付与 |
| `backend/sampling/sampling_function.py` | 改変 | `transformer_options` へ `crossattn_cache_key` / `crossattn_cache_refs` / `uniform_timestep` を伝播 |
| `backend/attention.py` | 改変 | `ck.int8_attention` / `sageattn` を `torch.library.custom_op` 化し `@torch.compiler.disable` を撤去 |
| `backend/patcher/vae.py` | 改変 | `Qwen2DVAE` の `quant_conv` / `post_quant_conv` を `striped` 判定に追加し VRAM 見積もりを適正化 |
| `extensions-builtin/sd_forge_fbc/lib_fbc/__init__.py` | 新規 | ストリーム別管理対応の Adaptive First-Block Cache ロジック |
| `extensions-builtin/sd_forge_fbc/scripts/fbc.py` | 新規 | `First-Block Cache Integrated` WebUI スクリプト・infotext 連携 |
| `extensions-builtin/sd_forge_cfg_cache/lib_cfg_cache/__init__.py` | 新規 | CFG ガイダンス差分キャッシュによる `B=1` 推論ロジック |
| `extensions-builtin/sd_forge_cfg_cache/scripts/cfg_cache.py` | 新規 | `CFG Cache Integrated` WebUI スクリプト・infotext 連携 |
| `extensions-builtin/sd_forge_spectrum/scripts/spectrum.py` | 改変 | infotext からの `Spectrum Integrated` 自動有効化対応 |
| `webui-user.bat` | 改変 | Triton / Inductor キャッシュパス固定と推奨起動引数の設定 |
| `README.md` | 改変 | 使い方・ベンチマーク結果のドキュメント追記 |

---

## 2. 混合精度 INT8（ConvRot）オフライン量子化

- **対象ファイル**: `tools/quantize_anima_int8.py`

### 仕組み
元の BF16 チェックポイントから、ComfyUI / Forge Neo 互換の `comfy_quant` 形式（`TensorWiseINT8Layout`）を用いた混合精度 INT8 safetensors ファイルを生成します（元ファイルは変更しません）。

- **量子化方式**: `comfy_kitchen.tensor.TensorWiseINT8Layout.quantize(..., is_weight=True, per_channel=True, convrot=True, convrot_groupsize=256)`
  - per-channel（行ごと）の `float32` スケールに加え、Hadamard 回転による **ConvRot**（既定グループサイズ `256`）を適用することで、外れ値による量子化誤差を抑制します。
  - 各量子化層には `weight`（`int8`）・`weight_scale`（`float32`）・`comfy_quant`（JSON メタデータ `uint8` テンソル）を出力します。
- **混合精度の設計（既定）**:
  - **INT8 ConvRot 化（304 層）**: Block 1〜38 の大型計算層 8 種
    - `self_attn.{q_proj, k_proj, v_proj, output_proj}`
    - `cross_attn.{q_proj, output_proj}`
    - `mlp.{layer1, layer2}`
  - **BF16 維持**: 精度影響や外れ値が大きい以下の層は元の BF16 を維持
    - Block 0 / Block 39 の全層（`--keep-blocks` で変更可能）
    - `cross_attn.{k_proj, v_proj}`（KV キャッシュにより初回 1 回しか計算しないため計算コストが極めて小さい）
    - `adaln_modulation_*`
    - 入出力層（`x_embedder`, `t_embedder`, `final_layer` など）および `llm_adapter`

### CLI オプション

| オプション | 既定値 | 説明 |
|---|---|---|
| `--input` | `models\Stable-diffusion\anima29B_v10_bf16.safetensors` | 入力 BF16 チェックポイント |
| `--output` | `models\Stable-diffusion\anima29B_v10_int8_convrot.safetensors` | 出力 INT8 ConvRot チェックポイント |
| `--keep-blocks` | `0,39` | BF16 維持するブロック番号（カンマ区切り・範囲指定 `0-1,39` 対応） |
| `--groupsize` | `256` | ConvRot Hadamard グループサイズ |
| `--no-convrot` | `False` | ConvRot 回転を無効化 |
| `--quant-cross-kv` | `False` | `cross_attn.{k_proj, v_proj}` も量子化対象に含める |
| `--quant-adaln` | `False` | `adaln_modulation_*` も量子化対象に含める |

### 効果
- チェックポイントサイズ / DiT VRAM 使用量: **5.44 GB → 3.37 GB**（DiT VRAM **5.19 GB → 3.12 GB**、-2.07 GB で 8GB VRAM 環境のスワップを解消）
- モデルロード時間: **3.65 秒 → 1.59 秒（2.30x）**
- 1 ステップ計算時間（1024×1024, `B=2`）: **1346.4 ms → 643.0 ms（2.09x）**
- 出力精度（対 BF16）: コサイン類似度 **0.999848** / 相対 L2 誤差 **0.01443** / SQNR **36.81 dB**

---

## 3. モデルロード後最適化フックと Self-Attention Fused QKV

- **対象ファイル**: `backend/loader.py`, `backend/nn/anima.py`（`Anima.post_load_optimize`, `SelfCrossAttention.fuse_qkv`）

### `upstream/neo` との差分
- `backend/loader.py` の `load_huggingface_component()` にて、`load_state_dict(model, state_dict)` の直後に `if hasattr(model, "post_load_optimize"): model.post_load_optimize()` を追加。
- `Anima.post_load_optimize()` を新設し、全ブロックの Self-Attention に対して `block.self_attn.fuse_qkv()` を適用。

### 仕組み
- `SelfCrossAttention.fuse_qkv()` は、`is_SelfAttn=True` かつバイアスなしの `q_proj`・`k_proj`・`v_proj` を出力チャネル方向（`dim=0`）に連結し、単一の `self.qkv_proj` に統合します。元の `q_proj` / `k_proj` / `v_proj` 参照は `None` にして解放します。
- **INT8 `QuantizedTensor` 対応**:
  - 3 層すべてが `TensorWiseINT8Layout` であり、`convrot`・`convrot_groupsize` が一致し、非転置・2D per-channel スケールである場合、`_qdata` と `scale` をそれぞれ `dim=0` で結合し、新しい融合 `QuantizedTensor` を構築します。
  - 非量子化（BF16/FP16）ブロックでも `dtype` / `device` が一致すれば同様に重みを連結します。
- 推論時（`compute_qkv()`）は 3 回の独立した Linear 呼び出しを `self.qkv_proj(x).chunk(3, dim=-1)` の 1 回に統合し、カーネル起動回数と入力テンソル `x` のグローバルメモリ読み込みを削減します（完全ロスレス）。

---

## 4. `comfy-kitchen` カーネル融合と DiT 内部演算の効率化

- **対象ファイル**: `backend/nn/anima.py`, `backend/sampling/sampling_function.py`

いずれも既定で常時有効となるコア最適化です。

### 4.1 AdaLN カーネル融合（`ck.adaln`）
- `_fn(x, _norm, y, z)` において、以下を満たす場合に `torch.addcmul(z, _norm(x), 1 + y)` を **`ck.adaln(x, y, z, _norm.eps)`** に置換します。
  - `x.is_cuda`、`x.ndim == 3`、`x.dtype in (bfloat16, float16)`、`y.dtype == z.dtype == x.dtype`
  - `y.ndim == 1` または `(y.ndim == 3 and y.shape[1] == 1)`
- LayerNorm と `(1 + scale) * norm(x) + shift` の変調を単一 CUDA カーネルで実行し、中間テンソルの読み書きを省きます。

### 4.2 INT8 Linear + 活性化 + Gated Residual 加算の融合（`_linear_gated_residual`）
- `SelfCrossAttention.forward_gated_residual()`（`output_proj` + 残差加算）と `GPT2FeedForward.forward_gated_residual()`（`layer2` + `input_act="gelu_tanh"` + 残差加算）を新設。
- 以下の条件をすべて満たす場合、**`ck.int8_linear(..., input_act=..., residual=..., residual_scale=gate)`** を直接呼び出し、活性化・INT8 GEMM・ゲート乗算・残差加算を融合します。
  - `gate.ndim == 1`、`x.is_cuda`、`residual.dtype == gate.dtype == x.dtype`
  - `weight` が非転置の `TensorWiseINT8Layout` `QuantizedTensor`
  - `_full_precision_mm` / `forge_force_cast_weights` が無効、かつ `weight_function` / `bias_function`（LoRA パッチ等）が空
- **ファストパス**: `weight.device == x.device` かつ `bias is None` のときは `weights_manual_cast()` を経由せず直接 `ck.int8_linear()` を実行します。オフロード中やバイアスあり時は `weights_manual_cast()` + `main_stream_worker()` 経由で融合パスを実行します。
- 条件を満たさない層（BF16 層や LoRA 適用時など）は、自動的に従来の `F.gelu` → `linear` → `torch.addcmul` へ安全にフォールバックします。

### 4.3 フラット 3D テンソル `(B, L, D)` 貫通実行と `einops` 削減
- `upstream/neo` では、各ブロックの Self-Attention・Cross-Attention ごとに 5D `(B, T, H, W, D)` ⇔ 3D `(B, T*H*W, D)` の `einops.rearrange` を繰り返していました。
- 改変後は `Anima.forward()` のブロックループ直前で 1 回だけ `x_3d = x_B_T_H_W_D.reshape(B, T * H * W, D)` へ変換し、40 ブロックと `FinalLayer` をすべて 3D テンソルのまま貫通処理します（出力直前のみ `.view(B, T, H, W, -1)` で戻す）。
- 同様に以下の `einops.rearrange` を PyTorch ネイティブ演算（`.view` / `.reshape` / `.permute` / `.transpose`）へ置換し、Python オーバーヘッドを削減しています。
  - `SelfCrossAttention.compute_qkv()`
  - `FinalLayer.forward()`
  - `Block._unpack_mod()`
  - `Anima.unpatchify()`
- `Block._forward_inner()` では、3 つの `adaln_modulation_*` モジュール先頭で個別に呼ばれていた `SiLU(emb_B_T_D)` を `silu_emb = F.silu(emb_B_T_D)` の 1 回に共通化しています。

### 4.4 均一タイムステップ縮約と GPU→CPU 同期回避
- `backend/sampling/sampling_function.py` の `calc_cond_uncond_batch()` にて、`transformer_options["uniform_timestep"] = batch_timestep.shape[0] == 1` を設定。
- `Anima.forward()` は、`uniform_timestep=True` の場合に GPU→CPU 同期を伴う `bool((timesteps_B_T == timesteps_B_T[:1]).all())` を実行せずに `timesteps_in = timesteps_B_T[:1]` へ縮約します（`uniform_timestep` が未設定の単体呼び出し時のみ `.all()` でフォールバック判定）。
- これにより、バッチ内でタイムステップが共通な通常推論（CFG `B=2` など）では以下の二重のメリットが得られます。
  1. `t_embedder`・`t_embedding_norm`・全 40 ブロックの `adaln_modulation_*` の計算量がバッチサイズ 1 分で済む。
  2. `Block._unpack_mod()` と `FinalLayer.forward()` が `shift/scale/gate` を 1D テンソル `(D,)` に潰せるため、前述の `ck.adaln` および `ck.int8_linear(..., residual_scale=gate)` 融合条件（`ndim == 1`）が成立する。

---

## 5. 完全ロスレス・キャッシング（3D RoPE / Cross-Attention KV）

- **対象ファイル**: `backend/nn/anima.py`, `backend/sampling/condition.py`, `backend/sampling/sampling_function.py`
- **精度影響**: 再現誤差 `0.000000`（完全ロスレス）

### 5.1 3D RoPE 埋め込みキャッシュ（`VideoRopePosition3DEmb`）
- `VideoRopePosition3DEmb` に `_rope_cache: dict[tuple[int, int, int, torch.device], torch.Tensor]`（上限 8 エントリ・FIFO 退避）を追加。
- `(T, H, W, device)` が一致する 2 ステップ目以降は、`cos`/`sin`/`repeat`/`rearrange` の再計算を完全にスキップします。
- キャッシュ値は `.float().unsqueeze(1).unsqueeze(0).contiguous()` 済みの状態で保持されるため、ブロック呼び出しごとの reshape コストも削減されます。
- `_apply()` をオーバーライドし、モデルのデバイス移動・キャスト時にキャッシュを自動クリアします。

### 5.2 Cross-Attention KV キャッシュ（同期レス判定 & `B=2 → B=1` スライス再利用）
拡散サンプリング中、テキスト条件 `context` は不変であるにもかかわらず、従来は 40 ブロックすべてで毎ステップ `k_proj`・`k_norm`・`v_proj` を再計算していました。本改変では全ブロックの Cross-Attention で `(k, v)` をキャッシュし、さらに以下の 2 点を実現しています。

1. **メタデータ比較による GPU→CPU 同期レス判定**:
   - `ConditionCrossAttn.process_cond()`（`backend/sampling/condition.py`）で、元の条件テンソル `src` から `_source_key = (id(src), src.data_ptr(), ver, batch_size, tuple(src.shape), src.dtype)` を生成し、GC によるアドレス再利用を防ぐため `_source_tensor = src` も保持します（`is_inference()` 時は `ver = None`、通常テンソルは `src._version` を使用してインプレース書き換えを検知）。
   - `calc_cond_uncond_batch()`（`backend/sampling/sampling_function.py`）が全チャンクのキーと参照を集約し、`transformer_options["crossattn_cache_key"]` / `["crossattn_cache_refs"]` としてモデルへ渡します。
   - `Anima._resolve_cross_kv_cache()` は CPU 側のタプル比較だけでキャッシュヒット判定を行うため、毎ステップの `torch.equal()`（GPU→CPU 同期）が不要になります。
   - Forge のサンプリング経路を通らない単体 `forward()` 呼び出し向けには、`_cached_context` との `torch.equal()` 比較フォールバックも備えています。

2. **部分スライス再利用（`B=2 → B=1` 遷移対応）**:
   - フル CFG（例: `[cond, uncond]` の `B=2`）でキャッシュを作成した際、各チャンクキーに対応するバッチ範囲 `_cached_context_ranges`（例: `cond -> (0, 1)`, `uncond -> (1, 2)`）を記録します。
   - 後続ステップで **CFG-Cache / NGMS / Spectrum** 等によって `B=1`（Cond のみ）へ切り替わっても、要求された全キーが `_cached_context_ranges` 内に存在すれば、該当する `slice`（または非連続時は `list[int]` インデックス）を返してキャッシュ済み `(k, v)` のスライスを再利用します。
   - これにより、バッチサイズが `B=2` と `B=1` の間で行き来しても、**Cross-Attention KV の計算は全ステップを通して初回 1 回のみ**に抑えられます。
   - `Anima._apply()` および `SelfCrossAttention._apply()` により、デバイス移動やキャスト時は安全にキャッシュが破棄されます。

---

## 6. `--fast-fp16` 時の BF16 維持ブロック実行時 FP16 化

- **対象ファイル**: `backend/nn/anima.py`（`Anima.post_load_optimize`, `Block.enable_fp16_fast`, `Block.forward`）

### 仕組み
- 既定動作では精度最優先のため、混合精度 INT8 モデル内の BF16 維持ブロック（Block 0 / Block 39）は BF16 のまま実行されます。
- 起動引数に `--fast-fp16` が指定されており、かつモデルに 1 つ以上の `QuantizedTensor` ブロック（＝混合精度 INT8 モデル）が含まれている場合、`Anima.post_load_optimize()` が非量子化ブロックに対して `block.enable_fp16_fast()` を実行します。
- `enable_fp16_fast()` は対象ブロックの全パラメータが非量子化 BF16 であることを確認した上で、実行時メモリ上でのみ重みを FP16 へ変換します（チェックポイントファイルは変更しません）。
- 推論時（`Block.forward()`）は、対象ブロックの入力を `.half()` に変換し、`torch.backends.cuda.matmul.allow_fp16_accumulation = True`（cuBLAS FP16 累算）を一時的に有効化して `_forward_inner()` を実行後、`finally` で元の累算設定へ戻し、出力を元の `bfloat16` へ戻します。
  - Cross-Attention KV をキャッシュ再利用するステップ（`reuse_cross_kv=True`）では、`crossattn_emb.half()` の不要なキャストも省略します。

### 効果とトレードオフ
- 32 steps あたり約 1 秒追加短縮（20.59 秒 → 19.33 秒 / **1.07x**）。
- 精度影響: 対 BF16 基準で SSIM **0.9164** / PSNR **23.85 dB**。精度を最優先する場合は `--fast-fp16` を付けずに使用します。

---

## 7. 新規ビルトイン拡張によるステップ・計算量削減

精度と速度のバランスを WebUI 上から制御できる 2 つのビルトイン拡張を新規追加しています（いずれも既定では無効、infotext の保存・自動復元に対応、`presets.py` の既定値は無変更）。

### 7.1 First-Block Cache Integrated (FBC)

- **対象ファイル**:
  - `extensions-builtin/sd_forge_fbc/lib_fbc/__init__.py`
  - `extensions-builtin/sd_forge_fbc/scripts/fbc.py`
  - `backend/nn/anima.py`（`Anima.forward()` 内のフック）

#### 仕組み
- `FirstBlockCacheNode.patch()` が `transformer_options["anima_fbc_handler"]` に `FirstBlockCacheHandler` を設定します。
- `Anima.forward()` では、毎ステップ **Block 0（`i == 0`）のみを必ず実行**し、Block 0 の出力残差 `b0_res = x_after_b0 - x_before_b0` を `check_after_first_block()` へ渡します。
- ハンドラは、前回評価時の Block 0 残差 `prev_b0_res` との相対 L1 変化量
  $$\text{rel\_L1} = \frac{\mathrm{mean}(|\text{cur} - \text{prev}|)}{\max(\mathrm{mean}(|\text{prev}|), 10^{-6})}$$
  を算出し、累積変化量 `accum_diff` に加算します。
- 以下の条件をすべて満たす場合、**Block 1〜39 の実行をすべてスキップ**し、直近のフル評価履歴から残差を復元して `x_3d` に加算しループを抜けます。
  1. 現在のステップが有効ウィンドウ内: `warmup_steps <= step_idx < ceil(total_steps * end_percent)` かつ `threshold > 0`
  2. 該当ストリームの `prev_b0_res` と `rest_history` が存在し、形状が一致
  3. 連続スキップ回数 `consecutive_skips < max_consecutive`
  4. 累積相対 L1 変化量 `accum_diff < threshold`
- **高次外挿（`order = 0 / 1 / 2`, 既定 `1`）**:
  - ストリームごとに直近最大 `order + 1` 点のフル評価履歴 `(sigma, rest_res)` を保持します。
  - `order == 0` は直近残差の単純再利用（従来動作と完全互換）。
  - `order >= 1` は `sigma` 軸上の非等間隔 Newton / Lagrange 重み（FP64 計算・重み和 `1.0`）により残差を外挿します。中間隠れ状態の高周波振動によるオーバーシュートを防ぐため、弱ダンピング（`damp1 = 0.35`, `damp2 = 0.15`）・連続スキップ時の減衰（`0.5 ** prev_skips`）・外挿比クランプ（`max_step_ratio = 2.0`）を組み込んでいます。
  - 過去の infotext（`fbc_order` キーなし）を復元した場合は自動的に `order = 0`（従来互換）へフォールバックします。
- **Cond / Uncond ストリーム別管理**:
  - `transformer_options["cond_or_uncond"]` を参照して Cond / Uncond ストリームごとに独立した履歴・累積変化量・連続スキップ数を保持します。
  - これにより、`B=2`（Cond+Uncond）と `B=1`（Cond のみ）が混在する **CFG-Cache / NGMS / 非バッチ CFG と安全に併用可能** です。
- **自動リセット**: sigma 値の増加（新規生成や Hires.fix 開始）または空間解像度の変化を検出すると自動で `reset()` します。

#### UI パラメータと infotext キー

| UI ラベル | infotext キー | 既定値 | 範囲 | 説明 |
|---|---|---:|---|---|
| Residual Diff Threshold | `fbc_threshold` | `0.045` | `0.0`–`0.30` | スキップ判定の累積相対 L1 閾値（大きいほど多くスキップ） |
| Max Consecutive Skips | `fbc_max_skips` | `1` | `1`–`4` | 連続スキップ上限（`1` は最高精度・2 連続スキップなし） |
| Warmup Steps | `fbc_warmup` | `6` | `1`–`24` | 序盤に全ブロックを実行するステップ数 |
| Stop Caching At | `fbc_end` | `0.85` | `0.50`–`1.00` | キャッシュを終了し終盤を全ブロック実行に戻す進捗割合 |
| Extrapolation Order | `fbc_order` | `1` | `0`–`2` | 外挿次数（`0`: 従来の 0 次再利用 / `1`: 弱ダンピング線形外挿・推奨 / `2`: 弱ダンピング 2 次外挿） |

---

### 7.2 CFG Cache Integrated

- **対象ファイル**:
  - `extensions-builtin/sd_forge_cfg_cache/lib_cfg_cache/__init__.py`
  - `extensions-builtin/sd_forge_cfg_cache/scripts/cfg_cache.py`

#### 仕組み
- Forge の `add_sampler_pre_cfg_function(pre_cfg)` と `set_model_sampler_cfg_function(cfg_fn)` を使って CFG 計算をフックします（既存の `sampler_cfg_function` が設定されている場合はラップして呼び出すため、`RescaleCFG` 等とも共存可能）。
- 指定区間（`ceil(total_steps * start_percent) <= step_idx < ceil(total_steps * end_percent)`）において、`interval` ステップごとに 1 回フル CFG（`B=2`: Cond + Uncond）を実行し、ガイダンス差分
  $$\Delta = \text{cond\_denoised} - \text{uncond\_denoised}$$
  を直近最大 `order + 1` 点の履歴 `history: list[tuple[float, Tensor]]` に保存します。
- その間の `interval - 1` ステップでは、`pre_cfg` が `uncond` を `None` に差し替えて DiT を **`B=1`（Cond のみ）** で実行させます。
- `cfg_fn` 側では、保存済みの履歴から現在 `sigma` に対するガイダンス差分 $\hat{\Delta}$ を復元し、等価な Uncond 予測を
  $$\text{eff\_uncond\_denoised} = \text{cond\_denoised} - \text{delta\_scale} \cdot \hat{\Delta}$$
  として通常どおり CFG（またはラップ先の `prev_cfg_fn`）を適用します。
- **高次外挿（`order = 0 / 1 / 2`, 既定 `1`）**:
  - `order == 0` は直近 $\Delta$ の単純再利用（従来動作と完全互換）。
  - `order >= 1` は `sigma` 軸上の非等間隔 Newton / Lagrange 重みにより $\hat{\Delta}$ を外挿します（`order=1`: `damp1 = 0.45`、`order=2`: `damp1 = 0.55, damp2 = 0.20`、`interval >= 3` の 2 ステップ目以降は `0.5` 減衰、外挿比クランプ `2.5`）。
  - 過去の infotext（`cfg_cache_order` キーなし）を復元した場合は自動的に `order = 0`（従来互換）へフォールバックします。
- 前述の **Cross-Attention KV スライス再利用** と組み合わせることで、`B=2 → B=1` に切り替わっても KV 再計算が一切発生しません。また、すでに `uncond is None` のステップ（NGMS 適用中など）は干渉せずそのまま通過します。

#### UI パラメータと infotext キー

| UI ラベル | infotext キー | 既定値 | 範囲 | 説明 |
|---|---|---:|---|---|
| Full CFG Interval | `cfg_cache_interval` | `2` | `2`–`4` | フル CFG を実行する間隔（`2` = 2 ステップに 1 回で最高精度） |
| Cached Guidance Scale | `cfg_cache_scale` | `1.00` | `0.80`–`1.10` | 再利用・外挿するガイダンス差分への係数（`0.95` 等でやや緩和） |
| Start Caching At | `cfg_cache_start` | `0.25` | `0.05`–`0.80` | 序盤の構図形成後にキャッシュを開始する進捗割合 |
| Stop Caching At | `cfg_cache_end` | `0.90` | `0.50`–`1.00` | 終盤の細部仕上げ前にキャッシュを終了する進捗割合 |
| Extrapolation Order | `cfg_cache_order` | `1` | `0`–`2` | 外挿次数（`0`: 従来の 0 次再利用 / `1`: 弱ダンピング線形外挿・推奨 / `2`: 弱ダンピング 2 次外挿） |

---

### 7.3 Spectrum Integrated の infotext 復元修正

- **対象ファイル**: `extensions-builtin/sd_forge_spectrum/scripts/spectrum.py`
- **改変内容**:
  - `self.infotext_fields` の先頭に `enable` チェックボックス用の `PasteField` を追加し、`spec_w` / `spec_m` / `spec_lam` / `spec_window_size` / `spec_flex_window` / `spec_warmup_steps` / `spec_stop_caching_step` のいずれかが存在する場合に自動で有効化されるよう改善。
  - `self.paste_field_names` に `if field.label` フィルタを追加し、ラベルなし `PasteField` による不具合を防止。

---

## 8. `torch.compile` 向け Attention カスタム Op 登録

- **対象ファイル**: `backend/attention.py`

### `upstream/neo` との差分
- `upstream/neo` では `attention_comfy_kitchen_int8` と `attention_sage` に `@torch.compiler.disable` が付与されており、`torch.compile` 実行時にアテンションのたびにグラフブレークが発生していました。
- 改変後は両関数から `@torch.compiler.disable` を削除し、代わりに PyTorch のカスタム Op として登録しています。
  - `comfy_kitchen::int8_attention_op`（`_ck_int8_attn_op` + `_ck_int8_attn_fake`）
  - `sage_attention::sageattn_op`（`_sage_attn_op` + `_sage_attn_fake`）
- いずれも `mutates_args=()`、FakeTensor 実装は `q.new_empty(q.shape)` を返す設計となっており、`--use-ck-attention` または `--sage` 有効時でも `torch.compile` がグラフを分断せずに前後演算を融合・最適化できます。

---

## 9. `Qwen2DVAE` の VRAM 見積もり修正

- **対象ファイル**: `backend/patcher/vae.py`

### `upstream/neo` との差分
Wan 系 3D VAE のメモリ見積もり式における `striped` 判定（単フレーム画像 `shape[2] == 1` のときに軽量係数 `400` / `600` を使用する条件）を以下のように拡張しています。

```python
# Before (upstream/neo)
striped = hasattr(model, "conv1") and hasattr(model, "conv2")

# After
striped = (hasattr(model, "conv1") and hasattr(model, "conv2")) or (hasattr(model, "quant_conv") and hasattr(model, "post_quant_conv"))
```

### 効果
- Anima で使用される `Qwen2DVAE`（`backend/nn/wan_vae_2d.py`）は `conv1`/`conv2` ではなく `quant_conv`/`post_quant_conv` を持つ構造のため、従来は `striped=False` 扱いとなり、単フレーム画像でもエンコード時 **3.75 倍**（`400` → `1500`）・デコード時 **約 3.67 倍**（`600` → `2200`）の過大な VRAM 見積もりになっていました。
- 本修正により、8GB VRAM 環境での不要な DiT オフロードや過剰なタイル処理・VRAM 管理の不安定化を解消しています。

---

## 10. 起動スクリプトとキャッシュ設定

- **対象ファイル**: `webui-user.bat`

### 変更内容
```bat
set "TRITON_CACHE_DIR=%~dp0cache\triton"
set "TORCHINDUCTOR_CACHE_DIR=%~dp0cache\inductor"

set COMMANDLINE_ARGS=--uv-local-cache --cuda-stream --cuda-malloc --use-ck-attention --pin-shared-memory
```

- **キャッシュ永続化**: Triton および TorchInductor のコンパイルキャッシュをリポジトリ配下の `cache\triton` / `cache\inductor` に固定。
- **推奨起動引数**:
  - `--use-ck-attention`: `comfy-kitchen` の INT8 Attention（`ck.int8_attention`）を有効化
  - `--cuda-stream`: 重み転送と計算の非同期オーバーラップを有効化
  - `--cuda-malloc`: PyTorch の `cudaMallocAsync` アロケータを使用
  - `--pin-shared-memory`: 共有メモリのピン留めによる CPU⇔GPU 転送高速化
  - `--uv-local-cache`: `uv` キャッシュをローカル配置

---

## 11. 実測ベンチマークサマリー

計測環境: NVIDIA GeForce RTX 3070 (8GB VRAM) / PyTorch 2.14.0+cu130 / `comfy-kitchen 0.2.41` / 1024×1024 / `--use-ck-attention`

### 11.1 BF16 vs 混合精度 INT8 ConvRot（最適化済み `anima.py` 上での 40 ブロック全層通し）

| 指標 | BF16（元モデル） | 混合精度 INT8 ConvRot | 改善 |
|---|---:|---:|---:|
| ファイルサイズ | 5.44 GB | **3.37 GB** | -2.07 GB |
| モデルロード時間 | 3.65 秒 | **1.59 秒** | **2.30x** |
| DiT VRAM 使用量 | 5.19 GB | **3.12 GB** | **-2.07 GB** |
| ピーク VRAM | 5.96 GB | **3.89 GB** | **-2.07 GB** |
| 1 ステップ計算時間 (`B=2`) | 1346.4 ms | **643.0 ms** | **2.09x** |
| 32 ステップ換算 | 約 43.1 秒 | **約 20.6 秒** | 約 22.5 秒短縮 |
| 出力精度（対 BF16） | 基準 | Cos 類似度 **0.999848** / SQNR **36.81 dB** | — |

### 11.2 追加高速化機能の組み合わせ比較（`Euler` + `SGM Uniform`, 1024×1024, `CFG=4.0`, `Shift=3.0`）

基準: 混合精度 INT8 ConvRot・32 steps・Block 0/39 BF16・拡張キャッシュ無効

| 設定 | DiT 時間 | 速度比（対 INT8 基準） | SSIM | PSNR | MAE (/255) | Latent 類似度 | 備考 |
|---|---:|---:|---:|---:|---:|---:|---|
| ベースライン（32st・キャッシュなし） | 20.35 秒 | 1.00x | 1.0000 | ∞ | 0.00 | 1.000000 | 基準 |
| **`FBC` 単独（既定: `thr=0.045, max=1, w=6, e=0.85`, 32st）** | **17.59 秒** | **1.16x** | **0.9599** | **29.08 dB** | **3.68** | **0.997676** | 最高精度（5st スキップ） |
| **`CFG-Cache` 単独（`int=2, 0.25–0.90`, 32st）** | **17.09 秒** | **1.19x** | **0.9189** | **24.23 dB** | **6.09** | **0.990209** | KV 計算 1 回のみ |
| `CFG-Cache` 単独（`int=2, 0.25–1.00`, 32st） | 16.83 秒 | 1.21x | 0.9178 | 24.21 dB | 6.14 | 0.990142 | 終盤まで適用 |
| **`FBC (既定)` + `CFG-Cache (0.25–0.90)`（32st）** | **15.98 秒** | **1.27x** | **0.9169** | **24.33 dB** | **6.20** | **0.990117** | 精度・速度バランス推奨 |
| `FBC (thr=0.055, w=4, e=0.90)` + `CFG-Cache (0.25–0.90)`（32st） | 13.55 秒 | 1.50x | 0.8485 | 20.54 dB | 11.57 | 0.976433 | 10st スキップ・高速寄り |
| 24 steps 単独（キャッシュなし） | 15.44 秒 | 1.32x | 0.8666 | 21.54 dB | 10.34 | 0.980917 | ステップ削減のみ |
| **24 steps + `CFG-Cache (int=2, 0.25–0.90)`** | **12.97 秒** | **1.57x** | **0.8539** | **20.44 dB** | **11.54** | **0.977986** | 元 BF16 43.1 秒比 **約 3.3x** |
| （参考）`--fast-fp16`（Block 0/39 FP16 化のみ, 32st） | 19.33 秒 | 1.07x | 0.9164 | 23.85 dB | 6.28 | 0.990649 | 同セッション基準 20.59 秒比 |

### 11.3 高次外挿（`order=1/2`）vs 0 次再利用（`order=0`）の 2 シーン比較（1024×1024, 32 steps）

滑らかな昼シーン（SceneA: 教室）と高コントラスト・高周波な夜シーン（SceneB: ネオン夜景）の 2 条件で、同一スキップ数・ほぼ同速のまま画質を比較した実測値です。

| 設定 | SceneA SSIM | SceneA PSNR | SceneB SSIM | SceneB PSNR | 平均 SSIM | 備考 |
|---|---:|---:|---:|---:|---:|---|
| `FBC` 既定 (`0.045, m1, w6`) `order=0` | 0.9194 | 26.21 dB | 0.8958 | 23.70 dB | 0.9076 | 従来 0 次 |
| **`FBC` 既定 (`0.045, m1, w6`) `order=1`（新既定）** | **0.9225** | **26.40 dB** | **0.9069** | **24.36 dB** | **0.9147** | 両シーン全指標改善（`1.2x`） |
| `FBC` 高速 (`0.060, m2, w5`) `order=0` | 0.8611 | 22.13 dB | 0.6775 | 16.98 dB | 0.7693 | 従来 0 次（`1.41x`） |
| **`FBC` 高速 (`0.060, m2, w5`) `order=1`** | **0.8833** | **23.72 dB** | **0.6791** | **17.01 dB** | **0.7812** | SceneA で PSNR `+1.59 dB`（`1.41–1.47x`） |
| `FBC` 高速 (`0.060, m2, w5`) `order=2` | 0.8704 | 23.26 dB | **0.6924** | **17.20 dB** | **0.7814** | 高周波シーンで最も改善 |
| `CFG-Cache` (`int=2, 0.25–0.90`) `order=0` | 0.9036 | 25.61 dB | 0.7963 | 19.44 dB | 0.8499 | 従来 0 次 |
| **`CFG-Cache` (`int=2, 0.25–0.90`) `order=1`（新既定）** | **0.9089** | **25.78 dB** | **0.8087** | **19.66 dB** | **0.8588** | 両シーン全指標改善（`1.2x`） |
| `CFG-Cache` (`int=2, 0.25–0.90`) `order=2` | **0.9156** | **25.75 dB** | 0.7820 | 18.87 dB | 0.8488 | 滑らかシーン向け上位オプション |
