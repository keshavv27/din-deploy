# Qwen3-TTS Experiment History & Findings

Living engineering log for bringing **Qwen3-TTS** (`Qwen3-TTS-12Hz-`*) into `din-deploy` using standard ONNX ops, ONNX Runtime, and the NVIDIA TensorRT-RTX Execution Provider (`NvTensorRTRTXExecutionProvider`).

---

## Environment & Test Hardware

| Field | Value |
| --- | --- |
| Branch | `qwen3-tts` |
| GPU | NVIDIA GeForce RTX 5090 (32 GB VRAM, driver `610.88`) |
| OS | Windows 11 x64 (`10.0.26300`) |
| CUDA Toolkit | `13.5` |
| Repo TRT-RTX SDK / ORT (C++) | TensorRT-RTX `1.7.1.116`, ONNX Runtime `1.29.0` |
| Prototype Python Env (`.venv`) | Python `3.14.10`, `onnxruntime==1.30.0`, `onnxruntime-ep-nv-tensorrt-rtx==0.5.1` (`cu13`), `onnx==1.23.2`, `numpy==2.5.5`, `soundfile==0.14.0`, `tokenizers==0.23.3` |

---

## Experiment 0 — Survey & Standard-Op Audit of Existing Hugging Face ONNX Exports

**Date:** 2026-12-08  
**Goal:** Identify existing community ONNX exports that use **only standard** `ai.onnx` **ops** (no `com.microsoft` contrib ops / external TRT plugins), matching `din-deploy`'s other pipelines (`asr/qwen3`, `asr/whisper`, `asr/rnnt`, `vision/sam2`).

### Candidate Repos Reviewed

| Repo | Variant | Domains / Ops | Notes |
| --- | --- | --- | --- |
| `elbruno/Qwen3-TTS-12Hz-0.6B-CustomVoice-ONNX` | 0.6B CustomVoice (9 preset speakers, FP32) | 100% `ai.onnx` (opset 17/18) | **Selected for first E2E prototype** — no reference audio required; 4 ONNX graphs + `.npy` embeddings + BPE `vocab.json`/`merges.txt`. |
| `onnx-community/Qwen3-TTS-12Hz-0.6B-Base` | 0.6B Base (`cpu_fp32`, `cuda_fp16`, `cpu_int4`) | `ai.onnx` (opset 20 for `tok_decoder.onnx`) | Clean FP16 `tok_decoder.onnx` (static 25-frame shape); its `code_predictor.onnx` is teacher-forced (parity-only, not AR generation). |
| `pltobing/Qwen3-TTS-Streaming-ONNX` | 0.6B Base (FP32, streaming) | `ai.onnx` (opset 20 for `codec_decoder_model.onnx`) | Exposes explicit recurrent KV + conv caches inside `codec_decoder_model.onnx` (`codes: [1, 16, 4]`, 320 ms streaming chunks). |
| `wavekat/Qwen3-TTS-0.6B-Base-ONNX` | 0.6B Base (`fp32`, `int4`) | `ai.onnx` (opset 17/18) | Same Talker/CP/Vocoder structure as `elbruno`, plus `speaker_encoder.onnx` + `tokenizer_encoder.onnx` for ICL voice cloning. |
| `moonbox-dev/Qwen3-TTS-12Hz-1.7B-Base-ONNX` | 1.7B Base (`fp16`, `int8`, `int4`) | Uses `onnxruntime-genai` ModelBuilder (`com.microsoft` contrib ops) | Deferred — uses contrib ops (`GroupQueryAttention`, `SkipLayerNorm`, `MatMulNBits`) not used in `din-deploy`. |

### `elbruno/Qwen3-TTS-12Hz-0.6B-CustomVoice-ONNX` Graph Inventory (`audit_onnx.py`)

| File | Opset | Domains | Nodes | Unique Ops | Inputs → Outputs |
| --- | --- | --- | ---: | ---: | --- |
| `talker_prefill.onnx` | 18 | `ai.onnx` only | 2,588 | 29 | `inputs_embeds[B,S,1024]`, `attention_mask[B,S]`, `position_ids[3,B,S]` → `logits[1,1,3072]`, `hidden_states[1,S,1024]`, 56 per-layer KV tensors |
| `talker_decode.onnx` | 18 | `ai.onnx` only | 2,630 | 29 | `inputs_embeds[B,1,1024]`, `attention_mask[B,T]`, `position_ids[3,B,1]`, stacked `past_keys/values[28,B,8,P,128]` → `logits`, `hidden_states`, stacked `present_keys/values` |
| `code_predictor.onnx` | 17 | `ai.onnx` only | 1,473 | 29 | `inputs_embeds[B,S,1024]`, `generation_steps[1]`, stacked `past_keys/values[5,B,8,P,128]` → `logits[B,S,2048]`, `present_keys/values` (contains `If`) |
| `vocoder.onnx` | 18 | `ai.onnx` only | 1,267 | 42 | `codes[B,16,T]` (INT64) → `waveform[1,1,1920*T]` (FP32) |

---

## Experiment 1 — Strict TensorRT-RTX EP Compatibility (`disable_cpu_ep_fallback=1`)

**Date:** 2026-12-08  
**Command:** `.\.venv\Scripts\python.exe tts/qwen3/prototype/audit_onnx.py`  
**Config:** `ORT_DISABLE_ALL`, `session.disable_cpu_ep_fallback=1` (matching `common/ort_session.cpp`).

### Results

| Graph                      | Profile                                                 | Strict TRT-RTX | Compile Time | Warmup / Median Latency                                   | Key Finding                                                                                                                                                                                  |
| -------------------------- | ------------------------------------------------------- | -------------- | -----------: | --------------------------------------------------------: | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `talker_prefill.onnx`      | Dynamic `S=4..256` (probe `S=16`)                       | **PASS**       | 9.51 s       | 49.4 ms / **9.2 ms**                                      | Compiles cleanly with zero CPU fallback despite 3D MRoPE `position_ids`.                                                                                                                     |
| `talker_decode.onnx`       | Dynamic `P=1..512` (probe `P=16`)                       | **PASS**       | 11.08 s      | 40.0 ms / **30.6 ms** (cold alloc) / **5.8 ms** (in-loop) | Compiles cleanly; dynamic KV forces host↔device KV copies each step and prevents CUDA graphs.                                                                                                |
| `code_predictor.onnx`      | Dynamic `S=1..2`, `P=0..16` (probe `S=2,P=0`)           | **PASS**       | 2.78 s       | 9.8 ms / **2.3 ms** (step 0) / **1.45 ms** (avg step)     | Compiles cleanly even with `If` node and `P=0` empty initial KV!                                                                                                                             |
| `vocoder.onnx` (`elbruno`) | Dynamic `T=1..512` or `T=4..256` or no profile          | **FAIL**       | 1.9–4.0 s    | —                                                         | **TRT-RTX Myelin internal error**: `MyelinCheckException: .\src\compiler\ir\tensor.cpp:864: CHECK_EQ(dim_count(), stride_order().size()) failed. LHS: 4, RHS: 3` (`codeGenerator.cpp:2048`). |
| `vocoder.onnx` (`elbruno`) | **Static** `T=64` (`ORT_DISABLE_ALL`, `cuda_graph=0`)   | **PASS**       | 7.48 s       | 60.5 ms / **34.5 ms**                                     | Static profile completely avoids the Myelin rank-mismatch crash!                                                                                                                             |
| `vocoder.onnx` (`elbruno`) | **Static** `T=64` (`ORT_ENABLE_BASIC`, `cuda_graph=0`)  | **PASS**       | 5.28 s       | 12.2 ms / **7.3 ms**                                      | `ORT_ENABLE_BASIC` (constant folding) yields a **4.7× speedup** (5.12 s audio in 7.3 ms = ~700× RT).                                                                                         |
| `vocoder.onnx` (`elbruno`) | **Static** `T=300` (`ORT_ENABLE_BASIC`, `cuda_graph=1`) | **PASS**       | 5.85 s       | 49.5 ms / **24.4 ms**                                     | **24.0 s of 24 kHz audio in 24.4 ms (~983× real-time)** in one launch!                                                                                                                       |

### Alternative Vocoder Comparison on Strict TRT-RTX

| Export | Precision / Layout | Strict TRT-RTX | Compile Time | Median Latency | Audio / Call | Notes |
| --- | --- | --- | ---: | ---: | ---: | --- |
| `onnx-community` `tok_decoder.onnx` | FP16, static `[1, 25, 16]`, `cuda_graph=1` | **PASS** | 4.92 s | **2.77 ms** | 2.0 s (`48,000` samples) | **~722× real-time**; cleanly verifies FP16 + CUDA graph vocoder path. |
| `pltobing` `codec_decoder_model.onnx` | FP32, stateful `[1, 16, 4]` + 21 cache tensors, `cuda_graph=0` | **PASS** | 6.25 s | **17.4 ms** | 0.32 s (`7,680` samples) | **~18.4× real-time**; proves stateful streaming vocoder works natively on TRT-RTX without chunk seams. |

### Takeaway on Vocoder Myelin Crash

Any dynamic-length `vocoder.onnx` export with the `elbruno` Conv1d/ConvTranspose1d graph topology triggers a Myelin `CHECK_EQ(dim_count(), stride_order().size())` crash (`LHS: 4, RHS: 3`) in TRT-RTX 1.7. Locking `codes` to a **static shape** (`min == opt == max`, e.g., `1x16x300` for offline/chunked or a stateful `1x16x4` graph for streaming) completely avoids the bug and enables CUDA graphs.

---

## Experiment 2 — End-to-End Prototype Synthesis: CPU EP vs. TensorRT-RTX EP

**Date:** 2026-12-08  
**Prompt:** `"Hello! This is a quick prototype of Qwen 3 text to speech running on ONNX Runtime."`  
**Config:** Speaker `ryan`, language `english`, `seed=42`, `temperature=0.9`, `top_k=50`, `top_p=1.0`, `repetition_penalty=1.05`, `elbruno` 0.6B CustomVoice FP32 ONNX.

| Run | Provider | Mode | Vocoder | Frames | Audio (s) | Prefill | Talker Decode | Code Predictor (15×/frame) | Sampling + Embed | Vocoder | **E2E (s)** | **ms/frame** | **RTF** | **Speed vs RT** |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2a | `cpu` (8 thr) | Dual-track | Dynamic | 106 | 8.48 | 46.3 ms | 5.068 s (47.8 ms/f) | 12.618 s (119.0 ms/f) | 0.300 s | 1.276 s | **19.32 s** | 182.3 | 2.278 | 0.44× |
| 2b | `trt-rtx` (strict) | Dual-track | Static 64f CG | 91 | 7.28 | 6.5 ms | 0.526 s (5.78 ms/f) | 1.976 s (21.71 ms/f) | 0.103 s | 0.012 s | **2.63 s** | 28.9 | **0.361** | **2.77×** |
| 2c | `trt-rtx` (strict) | Dual-track | Static 300f CG | 91 | 7.28 | 5.8 ms | 0.534 s (5.86 ms/f) | 1.989 s (21.86 ms/f) | 0.104 s | 0.026 s | **2.66 s** | 29.3 | **0.366** | **2.73×** |
| 2d | `trt-rtx` (strict) | Non-streaming | Static 300f CG | 112 | 8.96 | 6.2 ms | 0.756 s (6.75 ms/f) | 2.431 s (21.70 ms/f) | 0.129 s | 0.026 s | **3.35 s** | 29.9 | **0.374** | **2.67×** |

*All runs hit* `reached_eos=true`*, produced finite waveforms (*`peak_abs` **`0.45–0.68`*,* `rms` **`0.060–0.074`*), and ran with zero CPU EP fallback on* `trt-rtx`*.*

### Latency Breakdown (`trt-rtx`, Run 2c)

1. **Code Predictor (15 steps/frame):** `74.7%` **of E2E time** (`1.989 s`, `1.46 ms/step × 15 = 21.86 ms/frame`).
2. **Talker Decode (1 step/frame):** `20.0%` **of E2E time** (`0.534 s`, `5.86 ms/frame`).
3. **Sampling + NumPy Embeddings:** `3.9%` (`0.104 s`).
4. **Vocoder (24 kHz waveform):** `1.0%` (`0.026 s`).
5. **Talker Prefill:** `0.2%` (`0.006 s`).

---

## Experiment 3 — Numerical Parity & Vocoder Chunking Analysis

**Date:** 2026-12-08  
**Goal:** Verify FP32 CPU vs. TRT-RTX numerical agreement (note: TRT-RTX enables TF32 on Blackwell FP32 GEMMs) and measure vocoder chunk-boundary artifacts.

### Direct Tensor Parity (CPU EP vs. TRT-RTX EP on Identical Inputs)

| Stage | Metric | Value | Status |
| --- | --- | --- | --- |
| `talker_prefill` logits | `max_abs_err` / argmax match | `0.0116` / `True` | Good (TF32 tolerance) |
| `talker_prefill` hidden | `max_abs_err` | `0.0289` | Good |
| `code_predictor` step 0 logits | `max_abs_err` / argmax match | `0.0180` / `True` | Good |
| `vocoder` (64f direct) | `rms_err` / `max_abs_err` | `0.00088` / `0.0403` | Good |

### Vocoder Causality & Chunking Findings (91-frame test vs. single-pass CPU reference)

| Configuration                           | `frames 0..63` RMS | `frames 64..90` RMS          | Overall `max_abs`        | Finding                                                                                                         |
| --------------------------------------- | -----------------: | ---------------------------: | -----------------------: | --------------------------------------------------------------------------------------------------------------- |
| Static `T=128` (right-padded, no split) | —                  | —                            | `0.0113` (RMS `0.00035`) | **Vocoder is strictly causal** — right-padding a static window has zero effect on earlier valid frames.         |
| Static `T=64`, `left_context=16`        | `0.00038`          | `0.0426` (`seam_max=0.0185`) | `1.004`                  | Pre-transformer has a 72-frame sliding window; splitting with small `left_context` causes drift after the seam. |
| Static `T=64`, `left_context=25`        | `0.00038`          | `0.0647` (`seam_max=0.0048`) | `0.899`                  | Better seam continuity (`4×` lower seam error), but still loses >25-frame transformer context.                  |

**Recommendation for** `din-deploy`**:**

* **Offline / short-to-medium utterances (≤ 24 s):** Use static `T=300` (matching upstream `chunk_size=300`) with right-padding → **zero chunk seams**, `24.4 ms` on RTX 5090.
* **Streaming / very long utterances:** Export a **stateful streaming vocoder** (explicit KV + conv caches like `pltobing/codec_decoder_model.onnx` and `NVIDIA/TensorRT-Edge-LLM`) so arbitrarily long utterances decode in small static chunks with **exact** causal continuity.

---

## Experiment 4 — Native `din-deploy` Opset-24 Exporter & Validation (`0.6B-CustomVoice`)

**Date:** 2026-12-08  
**Scripts:** `tts/qwen3/model_export/export_qwen3_tts.py`, `tts/qwen3/model_export/validate_qwen3_tts.py`  
**Checkpoint:** `Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice` (BF16 Talker/CP/embeddings + FP32 12Hz speech tokenizer decoder)  
**Exporter design:** PyTorch `2.14.0` dynamo (`dynamo=True, optimize=True, opset_version=24`), reusing `common/model_export/kv_cache.py` (`FixedKVCache(..., tensor_scatter=True)`). Key export-time cleanups (required because both `Ort::CompileModel` and `OrtRunner` run with `ORT_DISABLE_ALL`):
* Replaced redundant 3D MRoPE scatter in Talker with mathematically identical 1D RoPE (`0.0` PyTorch error), eliminating 56+ `ScatterND` nodes.
* Unified prefill & single-token decode into one `talker.onnx` (`cache_capacity=2048`, `prefill_block=128`) and one `code_predictor.onnx` (`cp_cache_capacity=16`, stacked 15-group `lm_head`).
* Pre-folded `SnakeBeta` (`exp(alpha)`, `1/(exp(beta)+1e-9)`), `EuclideanCodebook` (`embedding_sum / cluster_usage`), and stride-1 `CausalConvNet` `extra_padding=0` in `vocoder.onnx` (794 nodes vs. 1,267 in `elbruno`; 0 `Ceil` ops), plus pure-tensor sliding-window causal attention bias (`window=72`, no `torch.vmap`).
* Exported `tokenizer/tokenizer.json` via HF `Qwen2TokenizerFast` for direct C++ `din::io::Tokenizer` (`ByteBpeJson`) loading.

### Exported Graph Inventory (BF16 Default vs. FP32 CPU)

| File | BF16 Size | FP32 Size | Nodes (BF16) | `Attention` | `TensorScatter` | `ScatterND` / `If` / `Ceil` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `talker.onnx` | 849.2 MB | 1,695.2 MB | 2,070 | 28 | 56 | 0 / 0 / 0 |
| `text_embed.onnx` | 605.5 MB | 1,211.0 MB | 7 | 0 | 0 | 0 / 0 / 0 |
| `vocoder.onnx` (FP32) | 436.3 MB | 436.3 MB | 794 | 0 | 0 | 0 / 0 / 0 |
| `code_predictor.onnx` | 210.6 MB | 420.6 MB | 394 | 5 | 10 | 0 / 0 / 0 |
| `cp_embed.onnx` | 60.0 MB | 120.0 MB | 3 | 0 | 0 | 0 / 0 / 0 |
| `codec_embed.onnx` | 6.0 MB | 12.0 MB | 1 | 0 | 0 | 0 / 0 / 0 |
| **Total** | **2,167.6 MB** | **3,895.2 MB** | — | 33 | 66 | 0 / 0 / 0 |

*(2.54× smaller than `elbruno`'s ~5,500 MB FP32 export; zero `.npy` files; 100% standard `ai.onnx` opset 24.)*

### Numerical Parity vs. PyTorch Reference (Real CustomVoice Prompt)

| Check | BF16 Strict TRT-RTX (`ORT_DISABLE_ALL`, CG=1) vs. PyTorch SDPA BF16 | FP32 CPU EP vs. PyTorch Eager FP32 |
| --- | --- | --- |
| `text_embed` | `max_err=0.0078`, `cos=0.999997` (**PASS**) | `max_err=0.0`, `cos=1.0` (**PASS**) |
| `codec_embed` | `max_err=0.0`, `cos=1.0` (**PASS**) | `max_err=0.0`, `cos=1.0` (**PASS**) |
| `cp_embed` (all 15 groups) | `max_err=0.0`, `cos=1.0` (**PASS**) | `max_err=0.0`, `cos=1.0` (**PASS**) |
| `talker_prefill` logits / argmax | `max_err=0.203`, `rms=0.044`, `cos=0.999968`, argmax **match** (**PASS**) | `max_err=2.0e-5`, `cos=1.0`, argmax **match** (**PASS**) |
| `code_predictor` (all 15 steps) | `max_err=0.375`, **15/15 argmax match** (**PASS**) | `max_err=8.0e-5`, **15/15 argmax match** (**PASS**) |
| `talker_decode` logits / argmax | `max_err=0.531`, `rms=0.140`, `cos=0.999541`, argmax **match** (**PASS**) | `max_err=3.3e-5`, `cos=1.0`, argmax **match** (**PASS**) |
| `vocoder` (32f real codes) | `max_err=0.000202`, `rms=3.5e-5` (**PASS**) | `max_err=0.0`, `rms=0.0` (**PASS**) |

**Additional TRT-RTX finding confirmed:** Even with zero `Ceil` ops and folded `SnakeBeta`/`EuclideanCodebook`, probing `vocoder.onnx` with a dynamic shape (`codes: 1x16x1..300`) still hits TRT-RTX 1.7's `MyelinCheckException (CHECK_EQ(dim_count(), stride_order().size()) LHS: 4, RHS: 3)`. Static `T=300` compiles cleanly in `2.18 s` and runs in **`25.0 ms`** under **`ORT_DISABLE_ALL`** (matching `elbruno` + `ORT_ENABLE_BASIC` without needing any ORT runtime optimization!).

### End-to-End Synthesis Speedup on RTX 5090 (Strict TRT-RTX, `ORT_DISABLE_ALL`, `seed=42`)

| Export / Runtime | Frames (Audio) | Talker Decode | Code Predictor (15×/f) | Vocoder (300f) | **E2E** | **ms/frame** | **RTF** | **Speed vs RT** |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Exp 2c: `elbruno` FP32 dyn KV | 91 (7.28 s) | 5.86 ms/f | 21.86 ms/f | 26.0 ms *(needed `ORT_ENABLE_BASIC`)* | 2.66 s | 29.26 ms | 0.366 | 2.73× |
| **Exp 4: Native opset-24 BF16 `TensorScatter` + CUDA graphs** | **95 (7.60 s)** | **1.93 ms/f** | **6.65 ms/f** | **25.0 ms** *(`ORT_DISABLE_ALL`)* | **0.982 s** | **10.34 ms** | **0.129** | **7.74×** |

*Output saved to `artifacts/qwen3_tts/out_opset24_bf16.wav` (`reached_eos=true`, `finite=true`, `peak_abs=0.6037`, `rms=0.072`).*

---

## Export Design Rationale, Tunable Knobs & Fidelity Guarantees

Every graph transformation in `tts/qwen3/model_export/export_qwen3_tts.py` is intended to be **algebraically equivalent** to upstream `Qwen3TTSForConditionalGeneration` + `Qwen3TTSTokenizerV2Decoder` — no layers are pruned, no weights are quantized by default, and full stochastic sampling (`subtalker_dosample=true`) is preserved.

### Tunable CLI Knobs (`export_qwen3_tts.py`)

| Knob | Values / Default | Purpose | Tradeoff / Fidelity Impact |
| --- | --- | --- | --- |
| `--dtype` | `original` (**default, BF16**), `fp16`, `fp32` | Precision for Talker, Code Predictor, and embedding graphs | `original` (BF16) matches checkpoint native precision (no quantization or upcast). Use `fp32` for CPU EP. |
| `--vocoder-dtype` | `fp32` (**default**), `fp16`, `bf16` | Precision for 12Hz speech tokenizer decoder | `fp32` matches native checkpoint precision. |
| `--cache-capacity` | `256..8192` step `256` (**default `2048`**) | Fixed Talker KV-cache capacity | Utterance length budget (`2048` ≈ 160 s at 12.5 Hz minus prompt; upstream allows up to `8192`). Larger values increase VRAM and padded attention work. |
| `--prefill-block` | `64`, **`128` (default)**, `256` | Static chunk size for Talker prefill | Exact causal math; balances fewer launches for long prompts vs. padding overhead on short prompts. |
| `--vocoder-frames` | `None` (**default: dynamic `1..300`**) or static int | Static vs. dynamic `frames` dim on `vocoder.onnx` | Keeping dynamic `1..300` on disk lets CPU EP run exact lengths while TRT-RTX binds static `300` (24 s, matching upstream `chunk_size=300`) to avoid the Myelin dynamic-shape bug. |
| `--only` | `text_embed`, `codec_embed`, `cp_embed`, `talker`, `code_predictor`, `vocoder` | Re-export a single subgraph | Dev workflow convenience only. |

### Intention & Equivalence Audit of Each Export Transformation

| Transformation | Intention | Equivalence & Verification |
| --- | --- | --- |
| **1D RoPE in Talker** (`_make_1d_talker_attn_forward`) | Eliminate 56+ redundant `ScatterND` nodes from Qwen2-VL 3-axis MRoPE when all 3 axes carry identical 1D positions in TTS. | **Bit-exact identity** (`0.0` PyTorch diff on Q and K; confirmed by upstream docstring). |
| **Fixed KV + `TensorScatter`** (`TtsFixedKVCache`) | Avoid dynamic per-step KV copies, enable static TRT-RTX CUDA graphs, and unify prefill/decode into one `.onnx` (no duplicated weights). | **Exact math** when future slots are masked and KV tensors are zeroed per utterance (`2e-5..8e-5` FP32 error vs. PyTorch `DynamicCache`). |
| **Pre-folded `SnakeBeta` & `EuclideanCodebook`** (`_optimize_vocoder_modules`) | Remove repeated `exp()` and division over frozen weights on every call, required because `Ort::CompileModel` and `OrtRunner` run with `ORT_DISABLE_ALL`. | **Exact constant folding** (`max_err = 4.75e-6` in PyTorch wrapper; **`0.0`** FP32 ONNX error vs. PyTorch). |
| **`extra_padding = 0` on stride-1 `CausalConvNet`** | Remove 50+ nested `Ceil`/`Div` shape chains from dynamic padding arithmetic. | **Exact identity** (`padding = K - 1`, `stride = 1` ⇒ `extra_padding ≡ 0` for all `L >= 1`; **`0.0`** FP32 ONNX error). |
| **Pure-tensor sliding-window bias (`window=72`)** | Replace HF's `torch.vmap`-based `create_sliding_window_causal_mask` which breaks `torch.export`. | **Exact causal window geometry** (`0 <= q - k < 72`; **`0.0`** FP32 ONNX error). |
| **SDPA → opset-24 `Attention` (BF16/FP16); manual math (FP32)** | Match `asr/qwen3`: enable TRT-RTX fused BF16/FP16 attention while keeping FP32 portable on CPU & TRT-RTX. | Same formula, different FP reduction order (`cosine >= 0.9995`, 100% argmax match vs. PyTorch SDPA BF16). |
| **Step-by-step `code_predictor.onnx` (no forced greedy unroll)** | Preserve official `subtalker_dosample=true` sampling behavior rather than silently downgrading residual codebooks to greedy to inflate speed. | **15/15** argmax parity verified; any future unrolled-greedy variant will be benchmarked explicitly as a separate approximation. |

### Caveats to Track Explicitly

* **Mask sentinel `-1e4` vs. `-inf`:** Matches `asr/qwen3` to prevent `0 * (-inf) = NaN` in BF16/FP16 kernels; requires zeroing KV buffers at utterance start so uninitialized `NaN`s cannot leak.
* **Experiment 4 vs. Experiment 2c speedup breakdown:** Gains come from (1) restoring native BF16 instead of `elbruno`'s FP32 upcast, (2) in-place GPU `TensorScatter` + CUDA graphs, and (3) pre-loading the 60 MB `cp_embed` table once instead of 15 tiny Python ORT IPC calls/frame — none alter model math.
* **Vocoder chunking beyond 24 s (`300` frames):** Utterances ≤ 24 s are strictly exact when right-padded (`rms = 0.00035` vs. dynamic CPU). Utterances > 24 s use `chunk=300, left_context=25` matching upstream `chunked_decode`; a stateful streaming vocoder is the clean path if exact 72-frame context across chunk seams is needed.
* **Objective audio quality gate:** Because stochastic sampling diverges on any 1-ULP difference, complement tensor parity with an ASR round-trip WER check once the C++ CLI is wired up.

---

## Experiment 5 — Native C++ Runtime (`din_tts_qwen3` / `din_tts_qwen3_cli`) & `din::io::SaveAudio`

**Date:** 2026-12-08  
**Targets:** `din_tts_qwen3` (static lib), `din_tts_qwen3_cli` (exe), `din_tts_qwen3_unit_test` (CTest)  
**Shared additions:** `din::io::SaveAudio` in `common/io/audio.h/.cpp` using already-vendored `miniaudio` (`ma_encoder`, 16-bit PCM WAV).  
**Runtime details:** Built with MSVC + Ninja (`windows-x64` Release, ORT `1.29.0`, TensorRT-RTX `1.7.1.116`, CUDA `13.5`). Uses `din::common::OrtRunner` (AOT `Ort::CompileModel` EP-context caching + `ORT_DISABLE_ALL` + `disable_cpu_ep_fallback=1`), one shared GPU `Ort::SyncStream`, optional `cudaMemsetAsync` KV zeroing, CUDA graphs on static Talker/CodePredictor/Vocoder sessions, `disable_synchronize_execution_providers=1` during decode, and full upstream stochastic sampling (`tts/qwen3/sampling.h`).

### Benchmarks (RTX 5090, Full Upstream `subtalker_dosample=true` Sampling)

| Run | Provider / Export | Frames (Audio) | Prefill | Talker Decode | Code Predictor (15×/f) | Vocoder | **E2E** | **ms/frame** | **RTF** | **Speed vs RT** |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 5a | C++ `trt-rtx` (BF16, steady-state run 3, `ryan`) | 116 (9.28 s) | 4.1 ms | **1.69 ms/f** (195.7 ms) | **5.36 ms/f** (621.3 ms; `0.36 ms/step`) | **24.8 ms** | **0.849 s** | **7.32 ms** | **0.0915** | **10.93×** |
| 5b | C++ `trt-rtx` (BF16, warm EP-context run 2, `ryan`) | 116 (9.28 s) | 5.9 ms | 1.69 ms/f (196.2 ms) | 5.33 ms/f (618.7 ms) | 26.2 ms | **0.850 s** | **7.33 ms** | **0.0916** | **10.92×** |
| 5c | C++ `cpu` (FP32, `serena`) | 61 (4.88 s) | 187.3 ms | 49.37 ms/f (3.012 s) | 141.32 ms/f (8.621 s) | 676.5 ms | 12.55 s | 205.7 ms | 2.572 | 0.39× |

* **Warm EP-context startup + 2 full syntheses:** `4.26 s` total wall clock (~`2.5 s` to deserialize all 8 TRT-RTX EP contexts & populate embedding tables).
* **End-to-end speedup trajectory (same prompt, RTX 5090):**
  * Exp 2c (`elbruno` FP32 dyn KV, Python): `29.26 ms/frame` (`2.73× RT`)
  * Exp 4 (native opset-24 BF16 `TensorScatter`, Python): `10.34 ms/frame` (`7.74× RT`)
  * **Exp 5 (native opset-24 BF16 `TensorScatter`, C++):** **`7.32 ms/frame` (`10.93× RT`, `28.1×` faster per frame than C++ CPU FP32!)**
* **Unit tests (`din_tts_qwen3_unit_test`):** Passed via `ctest` (`0.01 s`) covering Talker control-token suppression, deduplicated repetition penalty, deterministic seeded top-k/top-p sampling, and 24 kHz PCM16 `SaveAudio`/`LoadAudio` round-trip (`max_err < 1e-4`).
* **Build note (Windows spaces in path):** Upstream `TensorRT-RTX-EP-ABI` `v0.5.0` had an unquoted `-DEF:${CMAKE_SOURCE_DIR}/src/tensorrt_rtx_execution_provider.def` in its `CMakeLists.txt` (line 496), which failed MSVC `link.exe` when the workspace path contains spaces (`Keshav V`). Quoting the path in the fetched build tree resolved linking cleanly.

---

## Experiment 6 — ASR Round-Trip Intelligibility & Pause Analysis (C++ TRT-RTX vs. Official PyTorch)

**Date:** 2026-12-09  
**Script:** `tts/qwen3/eval/asr_roundtrip.py`  
**ASR Verifier:** `openai/whisper-small` (independent recognizer, matching `Arm/qwen3-tts` protocol)  
**Prompt Suite (6 prompts × 2 seeds on C++, 6 prompts × 1 seed on PyTorch CPU reference):** `clean_short`, `pauses_clauses` (5 punctuation boundaries), `pauses_question`, `word_ctx_a` / `word_ctx_b` (same 4 target words in different sentence frames), and `numbers_contractions` (`24 kilohertz`, `16 codebooks`, `9 preset voices`, speaker `serena`).

### Controlled 4-Way Comparison + Sampling Ablations

| Mode | Sampling | Clips | Mean WER | Median WER | Mean CER | EOS Rate | Mean WPS | Mean Internal Pauses | Mean Max Pause |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `pytorch_nonstream` *(upstream default)* | `T=0.9, k=50, p=1.0` | 6 | 14.5% | **0.0%** | 9.7% | 100% | 1.88 | 1.00 | 255.0 ms |
| `cpp_nonstream` (TRT-RTX BF16) | `T=0.9, k=50, p=1.0` | 12 | **12.6%** | **0.0%** | **4.5%** | 100% | 1.96 | **1.50** | **238.3 ms** |
| `pytorch_stream` (`non_streaming=False`) | `T=0.9, k=50, p=1.0` | 6 | 6.2% | **0.0%** | 2.7% | 100% | 1.82 | 0.67 | 170.0 ms |
| `cpp_stream` (TRT-RTX BF16) | `T=0.9, k=50, p=1.0` | 12 | 9.2% | **0.0%** | 3.2% | 100% | 1.87 | 0.92 | 175.8 ms |
| `cpp_nonstream` (lower temp + top-p) | `T=0.7, k=50, p=0.9` | 12 | **8.3%** | **0.0%** | 4.3% | 100% | 1.88 | 1.08 | 186.7 ms |
| `cpp_nonstream` (`--cp-greedy`) | `T=0.9, cp=greedy` | 12 | 9.8% | **0.0%** | 4.1% | 100% | 1.94 | **0.75** | **117.5 ms** |

### Key Diagnostic Findings

1. **Root cause of awkward/missing pauses — `non_streaming_mode` default mismatch (fixed):**
   * Upstream `Qwen3TTSModel.generate_custom_voice()` (`qwen3_tts_model.py:738`) defaults to **`non_streaming_mode = True`** (full text visible in prefill), whereas our initial C++ CLI defaulted to `false` (dual-track streaming: 1 text token per 80 ms frame, blind to upcoming commas/periods).
   * On `pauses_clauses` (5 punctuation marks), `cpp_nonstream` produced all 5 natural clause pauses (`[400, 680, 470, 570, 340] ms`), whereas both `pytorch_stream` (`13.28 s`, `[150] ms`) and `cpp_stream` (`11.20 s`, `[160] ms`) stretched syllables and dropped pauses.
   * **Fix applied:** Changed `SynthesisRequest::non_streaming_mode` default to `true` (matching upstream `generate_custom_voice`), with `--streaming-prompt` to opt into dual-track mode.
2. **C++ TRT-RTX BF16 parity with official PyTorch reference confirmed:**
   * On `pauses_clauses`, `pauses_question`, `word_ctx_a`, and `word_ctx_b` (normal English words in varied contexts), **both PyTorch and C++ achieved `0.0%` WER across 100% of clips**.
   * Both PyTorch and C++ struggled identically on bare ASCII digits (`"16 codebooks"`) when spoken by Chinese-native speaker `serena` (code-switching `"16"` toward Mandarin `"shí-liù"` → Whisper heard `"shizhi codebooks"` on C++ and `"far-sik tho the purse"` on PyTorch), and on OOV tech jargon/acronyms (`"Qwen 3"` → Whisper spelled `"Quinn 3"`, `"Vibe-coded"` / `"TensorRT RTX EP"`). That behavior is intrinsic to the 0.6B CustomVoice checkpoint + `T=0.9` sampling, not a runtime bug.
3. **`--cp-greedy` degrades pause naturalness:** Halved mean internal pauses (`1.50 → 0.75`) and max pause duration (`238 ms → 118 ms`), confirming upstream `subtalker_dosample=true` should remain the default.
4. **Tighter sampling (`--temperature 0.7 --top-p 0.9`):** Reduced mean WER on `cpp_nonstream` (`12.6% → 8.3%`) while preserving full clause pauses (`[660, 640, 290, 660, 810] ms`).

---

## Experiment 7 — `Qwen3-TTS-12Hz-1.7B-CustomVoice` Export, Parity, `--instruct`, and ASR Round-Trip vs. 0.6B

**Date:** 2026-12-10  
**Checkpoint:** `Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice` (`tts_model_size="1b7"`, `talker hidden=2048`, `code_predictor hidden=1024`, `small_to_mtp_projection: Linear(2048 -> 1024, bias=True)`, `supports_instruct=true`)  
**CLI alignment:** Added `--size 0.6B|1.7B` and `--variant custom_voice` to `export_qwen3_tts.py` (mirroring `asr/qwen3/model_export/export_qwen3_asr.py`); the single C++ executable `din_tts_qwen3_cli` auto-detects 0.6B vs. 1.7B and instruction support from `--model-dir/metadata.json` (matching `din_asr_qwen3_cli`, `din_asr_whisper_cli`, `din_sam2_cli`) and adds `--instruct` for style/emotion control.

### Exported Graph Inventory (BF16 Default, Opset 24)

| File | 1.7B BF16 Size | 0.6B BF16 Size | Nodes (1.7B) | `Attention` / `TensorScatter` |
| --- | ---: | ---: | ---: | ---: |
| `talker.onnx` | 2,703.3 MB | 849.2 MB | 2,070 | 28 / 56 |
| `text_embed.onnx` | 609.5 MB | 605.5 MB | 7 | 0 / 0 |
| `vocoder.onnx` (FP32) | 436.3 MB | 436.3 MB | 794 | 0 / 0 |
| `code_predictor.onnx` | 214.6 MB | 210.6 MB | 396 | 5 / 10 |
| `cp_embed.onnx` | 120.0 MB | 60.0 MB | 3 | 0 / 0 |
| `codec_embed.onnx` | 12.0 MB | 6.0 MB | 1 | 0 / 0 |
| **Total** | **4,095.7 MB** | **2,167.6 MB** | — | 33 / 66 |

### Numerical Parity (`validate_qwen3_tts.py --size 1.7B --provider trt-rtx`, Strict `ORT_DISABLE_ALL`, CG=1)

* **`parity_passed: true`** across all 6 graphs vs. PyTorch SDPA BF16 / native FP32 vocoder:
  * `text_embed`: `max_err=0.0078`, `cos=0.999996`; `codec_embed` & `cp_embed`: `max_err=0.0`
  * `talker_prefill`: `logits max_err=0.250`, `cos=0.999923`, argmax **match**
  * `code_predictor` (all 15 steps including `small_to_mtp_projection 2048→1024`): `max_err=0.703`, **15/15 argmax match**
  * `talker_decode`: `logits max_err=0.188`, `cos=0.999961`, argmax **match**
  * `vocoder_32f`: `max_err=3.0e-6`, `rms=1.0e-6`, `cos=0.999667`

### C++ TRT-RTX Performance & ASR Round-Trip Comparison (`1.7B` vs. `0.6B`, RTX 5090)

| Model (C++ `trt-rtx`, BF16, `non_streaming=true`) | Talker Decode | Code Predictor (15×/f) | Vocoder (300f) | **ms/frame** | **RTF** | **Speed vs RT** | **Mean WER** | **Mean CER** | **Mean Pauses / Max** |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `0.6B-CustomVoice` | 1.69 ms/f | 5.36 ms/f | 24.8 ms | **7.32 ms** | 0.0915 | **10.93×** | 12.6% | 4.54% | 1.50 / 238 ms |
| **`1.7B-CustomVoice`** | **2.92 ms/f** | **5.62 ms/f** | **26.1 ms** | **8.99 ms** | **0.1124** | **8.90×** | **7.7%** | **2.53%** | **1.75 / 418 ms** |
| `1.7B-CustomVoice` (`--instruct`) | 2.99 ms/f | 5.79 ms/f | 34.6 ms | **9.38 ms** | 0.1173 | **8.53×** | — | — | — |

* **Qualitative / intelligibility leap:** Across all 12 `1.7B` eval clips (`6 prompts × 2 seeds`), **zero words were mispronounced** — even `serena` on `numbers_contractions` rendered `"24 kilohertz with 16 codebooks and 9 preset voices"` cleanly on both seeds (eliminating 0.6B's Mandarin code-switching on `"16"`). Every residual WER count came purely from Whisper formatting `"Qwen 3"` / `"kHz"` / `"code books"`.
* **Pause & prosody fidelity:** On `pauses_question` (`"Let me pause for a second..."`), 1.7B naturally inserted a ~1 s pause (`1330 ms` / `960 ms`), and hit 4–5 crisp pauses on `pauses_clauses` across both seeds.
* **Sample outputs ready to review:** `artifacts/qwen3_tts/out_1.7b_cpp_trt_rtx.wav`, `artifacts/qwen3_tts/out_1.7b_instruct_calm.wav`, and `artifacts/qwen3_tts/eval_1.7b/cpp_nonstream/*.wav`.

---

## Bottlenecks & Action Plan for Production `din-deploy` Integration

Experiment 5 & 7 deliver **10.93× real-time (`0.6B`)** and **8.90× real-time (`1.7B`)** natively in C++ on RTX 5090 with full upstream sampling (`subtalker_dosample=true`) and zero external plugins. Remaining milestones:

1. **Optional Code Predictor Further Optimization:**
   * `code_predictor` is ~`62%` of 1.7B E2E time (`5.62 ms/frame` across 15 steps). Keeping `cp_embed` lookup inside `code_predictor.onnx` / on-device can cut H2D upload per step without sacrificing sampled Code Predictor quality.
2. **Model & Feature Expansion:**
   * Add `1.7B-VoiceDesign` (`--variant voice_design`, reuses `--instruct` without preset speaker ID).
   * Add `0.6B/1.7B-Base` voice cloning (`speaker_encoder.onnx` + `speech_encoder.onnx`).
   * Add stateful streaming vocoder export (`4–8` frames) + streaming PCM stdout mode (`--stream`) for low-latency incremental playback.
3. **Next Verification Steps:**
   - [x] Build and validate `tts/qwen3/model_export/export_qwen3_tts.py` & `validate_qwen3_tts.py` (opset 24, BF16 + FP32, `TensorScatter`) on `0.6B-CustomVoice` and `1.7B-CustomVoice`.
   - [x] Add `din::io::SaveAudio` (`common/io/audio.h/.cpp`) and build `tts/qwen3/` C++ runtime + `din_tts_qwen3_cli` + `--instruct` + unit tests.
   - [x] Build and run ASR round-trip intelligibility & pause-structure evaluation (`tts/qwen3/eval/asr_roundtrip.py`, Whisper-small) comparing 0.6B vs. 1.7B and C++ vs. official PyTorch.
   - [ ] Update top-level `README.md` supported models table once ready to merge.
