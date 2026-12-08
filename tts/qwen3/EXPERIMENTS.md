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

## Bottlenecks & Action Plan for Production `din-deploy` Integration

The prototype proves Qwen3-TTS already runs at **~2.7× real-time** on TRT-RTX even using unoptimized external FP32 exports, dynamic KV caches, and Python loop overhead. Moving to a first-class `din-deploy` exporter + C++ runtime (`tts/qwen3/`) should unlock a **5–10× additional speedup**:

1. **Eliminate the Code Predictor bottleneck (**`75%` **of current E2E latency):**
   * Export `code_predictor.onnx` in **BF16/FP16** at **opset 24**, either with fixed-capacity `TensorScatter` KV (`capacity=17`) + CUDA graphs on a shared GPU stream, **or** unrolled across all 15 steps (when greedy/on-GPU sampling is acceptable) into **1 static CUDA-graphed dispatch per frame**.
   * Put `codec_embed_sum` in-graph so GPU tensors never bounce to CPU between Code Predictor and Talker.
2. **Unified opset-24 Talker (**`talker.onnx`**, BF16/FP16/FP32):**
   * Mirror `asr/qwen3/model_export/export_qwen3_asr.py` using `common/model_export/kv_cache.py` (`FixedKVCache(..., tensor_scatter=True)`).
   * One ONNX file serves both static prefill and static `seq=1` decode sessions (cutting disk size in half vs. `elbruno`'s duplicated `talker_prefill` + `talker_decode`) with in-place GPU KV aliasing and CUDA graphs.
   * Export `text_embed.onnx` (`text_embedding` + `text_projection`) instead of `.npy` tables.
3. **Vocoder (**`speech_decoder.onnx`**):**
   * Export in FP16/FP32 with static chunk shape (`300` frames offline; stateful `4`–`8` frames for streaming) so TRT-RTX avoids the Myelin dynamic-shape bug and captures CUDA graphs cleanly.
   * Keep `ORT_ENABLE_BASIC` or run ONNX constant folding (`onnxslim` / `torch.export` fold) at export time so `ORT_DISABLE_ALL` in `common/ort_session.cpp` achieves the full `7 ms` / `24 ms` latency.
4. **C++ Runtime & Shared** `common/` **Additions:**
   * Add `din::io::SaveAudio` to `common/io/audio.h/.cpp` using the already-vendored `miniaudio` (`ma_encoder`).
   * Reuse `din::common::OrtRunner`, `din::common::TensorBuffer`, `din::common::Rng` (Philox), and `din::io::Tokenizer` (`ByteBpeJson`).
   * Implement `tts/qwen3/` (`din_tts_qwen3` library + `din_tts_qwen3_cli`).
5. **Next Immediate Verification Steps:**
   - [ ] Add a round-trip ASR intelligibility check (transcribe prototype WAVs with `din_asr_qwen3_cli` or Whisper) and compare CustomVoice dual-track vs. non-streaming + `--cp-greedy` quality.
      [ ] Prototype `tts/qwen3/model_export/export_qwen3_tts.py` (opset 24, BF16/FP16, `TensorScatter`) against official `Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice` and measure the speedup vs. Experiment 2's `29 ms/frame` baseline.
      [ ] Add `din::io::SaveAudio` and initial `tts/qwen3` C++ CLI target.
