# SPDX-License-Identifier: Apache-2.0
"""Prototype Qwen3-TTS 0.6B CustomVoice runner over existing standard-ONNX exports.

Exercises both ONNX Runtime CPU EP and NVIDIA TensorRT-RTX EP (with zero CPU fallback)
to measure baseline performance, identify graph/TRT-RTX issues, and validate audio output
before writing a dedicated din-deploy opset-24 exporter and C++ runtime.
"""

from __future__ import annotations

import argparse
import json
import time
import unicodedata
from pathlib import Path

import numpy as np
import onnxruntime as ort
import soundfile as sf
from tokenizers import Regex, Tokenizer, decoders, models, pre_tokenizers

DEFAULT_REPO_ID = "elbruno/Qwen3-TTS-12Hz-0.6B-CustomVoice-ONNX"
SAMPLE_RATE = 24000
UPSAMPLE_RATE = 1920  # 24000 / 12.5 Hz

# Matches Qwen3 byte-level BPE pre-tokenizer regex in common/io/tokenizer.cpp.
QWEN_PRETOKENIZE_REGEX = (
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)"
    r"|[^\r\n\p{L}\p{N}]?\p{L}+"
    r"|\p{N}"
    r"| ?[^\s\p{L}\p{N}]+[\r\n]*"
    r"|\s*[\r\n]+"
    r"|\s+(?!\S)"
    r"|\s+"
)


def load_qwen_tokenizer(tokenizer_dir: Path) -> Tokenizer:
    tok = Tokenizer(models.BPE.from_file(str(tokenizer_dir / "vocab.json"), str(tokenizer_dir / "merges.txt")))
    tok.pre_tokenizer = pre_tokenizers.Sequence(
        [
            pre_tokenizers.Split(Regex(QWEN_PRETOKENIZE_REGEX), behavior="isolated"),
            pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
        ]
    )
    tok.decoder = decoders.ByteLevel()
    return tok


def encode_text(tokenizer: Tokenizer, text: str) -> list[int]:
    return tokenizer.encode(unicodedata.normalize("NFC", text)).ids


def load_embeddings(embeddings_dir: Path) -> dict:
    data = {
        "config": json.loads((embeddings_dir / "config.json").read_text(encoding="utf-8")),
        "speaker_ids": json.loads((embeddings_dir / "speaker_ids.json").read_text(encoding="utf-8")),
    }
    for name in (
        "text_embedding",
        "text_projection_fc1_weight",
        "text_projection_fc1_bias",
        "text_projection_fc2_weight",
        "text_projection_fc2_bias",
        "talker_codec_embedding",
    ):
        data[name] = np.load(embeddings_dir / f"{name}.npy", mmap_mode="r")
    num_cp = data["config"]["talker"]["num_code_groups"] - 1
    data["cp_codec_embeddings"] = [
        np.load(embeddings_dir / f"cp_codec_embedding_{i}.npy", mmap_mode="r") for i in range(num_cp)
    ]
    return data


def text_project(token_ids: list[int], emb: dict) -> np.ndarray:
    x = np.asarray(emb["text_embedding"][token_ids], dtype=np.float32)
    h = x @ emb["text_projection_fc1_weight"].T + emb["text_projection_fc1_bias"]
    h = h * (1.0 / (1.0 + np.exp(-h)))  # SiLU
    return (h @ emb["text_projection_fc2_weight"].T + emb["text_projection_fc2_bias"]).astype(np.float32)


def sample_token(
    logits: np.ndarray,
    rng: np.random.Generator,
    *,
    temperature: float,
    top_k: int,
    top_p: float,
    greedy: bool = False,
) -> int:
    if greedy or temperature <= 0.0:
        return int(np.argmax(logits))
    scores = logits.astype(np.float64) / temperature
    if 0 < top_k < scores.size:
        idx = np.argpartition(scores, -top_k)[-top_k:]
        masked = np.full_like(scores, -np.inf)
        masked[idx] = scores[idx]
        scores = masked
    scores = scores - np.max(scores)
    probs = np.exp(scores)
    probs /= probs.sum()
    if 0.0 < top_p < 1.0:
        order = np.argsort(probs)[::-1]
        sorted_probs = probs[order]
        cum_before = np.cumsum(sorted_probs) - sorted_probs
        keep = cum_before < top_p
        keep[0] = True
        filtered = np.zeros_like(probs)
        filtered[order[keep]] = sorted_probs[keep]
        probs = filtered / filtered.sum()
    return int(rng.choice(probs.size, p=probs))


def build_custom_voice_prompt(
    tokenizer: Tokenizer,
    emb: dict,
    text: str,
    speaker: str,
    language: str,
    *,
    non_streaming_mode: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build CustomVoice Talker prefill embeddings and trailing_text_hidden.

    Mirrors Qwen3TTSForConditionalGeneration.generate() in modeling_qwen3_tts.py.
    """
    cfg = emb["config"]
    tcfg = cfg["talker"]
    tts = cfg["tts"]
    codec_emb = emb["talker_codec_embedding"]

    speaker_key = speaker.lower()
    if speaker_key not in emb["speaker_ids"]:
        raise ValueError(f"Unknown speaker '{speaker}'. Available: {sorted(emb['speaker_ids'])}")
    speaker_token_id = emb["speaker_ids"][speaker_key]

    lang_key = language.lower()
    if lang_key == "auto":
        language_id = None
    elif lang_key in cfg["language_ids"]:
        language_id = cfg["language_ids"][lang_key]
    else:
        raise ValueError(f"Unknown language '{language}'. Available: auto, {sorted(cfg['language_ids'])}")

    dialect = cfg.get("speaker_dialect", {}).get(speaker_key, False)
    if lang_key in ("chinese", "auto") and dialect:
        language_id = cfg["language_ids"][dialect]

    tts_bos_embed, tts_eos_embed, tts_pad_embed = text_project(
        [tts["tts_bos_token_id"], tts["tts_eos_token_id"], tts["tts_pad_token_id"]],
        emb,
    )

    if language_id is None:
        codec_prefix_ids = [tcfg["codec_nothink_id"], tcfg["codec_think_bos_id"], tcfg["codec_think_eos_id"]]
    else:
        codec_prefix_ids = [
            tcfg["codec_think_id"],
            tcfg["codec_think_bos_id"],
            language_id,
            tcfg["codec_think_eos_id"],
        ]

    codec_input_ids = [*codec_prefix_ids, speaker_token_id, tcfg["codec_pad_id"], tcfg["codec_bos_id"]]
    codec_input_embeds = np.asarray(codec_emb[codec_input_ids], dtype=np.float32)  # [N, H]

    # Role prefix: <|im_start|>assistant\n (3 tokens, text track only)
    role_ids = [tts["im_start_token_id"], *encode_text(tokenizer, "assistant\n")]
    role_embeds = text_project(role_ids, emb)

    # Codec/speaker prefix: [tts_pad * (N - 2), tts_bos] + codec_input_embeds[:-1]
    n_pad = len(codec_input_ids) - 2
    prefix_text = np.vstack([np.repeat(tts_pad_embed[None, :], n_pad, axis=0), tts_bos_embed[None, :]])
    prefix_embeds = prefix_text + codec_input_embeds[:-1]

    text_ids = encode_text(tokenizer, text)
    if not text_ids:
        raise ValueError("Input text tokenized to zero tokens")
    text_embeds = text_project(text_ids, emb)  # [L, H]

    codec_pad_embed = np.asarray(codec_emb[tcfg["codec_pad_id"]], dtype=np.float32)
    codec_bos_embed = np.asarray(codec_emb[tcfg["codec_bos_id"]], dtype=np.float32)

    if non_streaming_mode:
        text_and_eos = np.vstack([text_embeds, tts_eos_embed[None, :]]) + codec_pad_embed[None, :]
        bos_step = (tts_pad_embed + codec_bos_embed)[None, :]
        prefill = np.vstack([role_embeds, prefix_embeds, text_and_eos, bos_step])
        trailing = tts_pad_embed[None, :]
    else:
        # Dual-track streaming mode (default upstream): pair first text token with codec_bos,
        # stream remaining text tokens + tts_eos during autoregressive decode steps.
        first_step = (text_embeds[0] + codec_bos_embed)[None, :]
        prefill = np.vstack([role_embeds, prefix_embeds, first_step])
        if len(text_embeds) > 1:
            trailing = np.vstack([text_embeds[1:], tts_eos_embed[None, :]])
        else:
            trailing = tts_eos_embed[None, :]

    return prefill[None, :, :].astype(np.float32), trailing.astype(np.float32), tts_pad_embed.astype(np.float32)


_TRT_EP_DEVICES = None


def get_trt_devices():
    global _TRT_EP_DEVICES
    if _TRT_EP_DEVICES is None:
        import onnxruntime_ep_nv_tensorrt_rtx as ep

        ep_name = ep.get_ep_name()
        ort.register_execution_provider_library(ep_name, ep.get_library_path())
        devices = [d for d in ort.get_ep_devices() if d.ep_name == ep_name]
        if not devices:
            raise RuntimeError("TensorRT-RTX EP registered, but no GPU was discovered")
        _TRT_EP_DEVICES = devices
    return _TRT_EP_DEVICES


def create_session(
    path: Path,
    provider: str,
    *,
    threads: int = 4,
    ep_options: dict[str, str] | None = None,
    opt_level: ort.GraphOptimizationLevel | None = None,
    strict_trt: bool = True,
) -> ort.InferenceSession:
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = threads
    if provider == "cpu":
        opts.graph_optimization_level = opt_level or ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        return ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])
    if provider == "trt-rtx":
        opts.graph_optimization_level = (
            opt_level if opt_level is not None else ort.GraphOptimizationLevel.ORT_DISABLE_ALL
        )
        if strict_trt:
            opts.add_session_config_entry("session.disable_cpu_ep_fallback", "1")
        devices = get_trt_devices()
        opts.add_provider_for_devices(devices, ep_options or {})
        return ort.InferenceSession(str(path), opts)
    raise ValueError(f"Unsupported provider: {provider}")


def decode_vocoder_chunked(
    vocoder_sess: ort.InferenceSession,
    codes: np.ndarray,
    *,
    static_chunk_frames: int | None,
    left_context: int,
) -> np.ndarray:
    """Decode [1, 16, T] codes to 24 kHz float32 waveform.

    When static_chunk_frames is set (required for TRT-RTX to bypass Myelin dynamic-shape bug
    on elbruno's vocoder.onnx), decodes in fixed-size windows with left context and trims.
    """
    total_frames = codes.shape[2]
    if static_chunk_frames is None:
        return vocoder_sess.run(None, {"codes": codes})[0].reshape(-1).astype(np.float32)

    if left_context >= static_chunk_frames:
        raise ValueError("left_context must be smaller than static_chunk_frames")
    step = static_chunk_frames - left_context
    chunks: list[np.ndarray] = []
    pos = 0
    while pos < total_frames:
        ctx_start = max(0, pos - left_context)
        ctx_len = pos - ctx_start
        valid_new = min(static_chunk_frames - ctx_len, total_frames - pos)
        valid_total = ctx_len + valid_new

        window = np.zeros((1, 16, static_chunk_frames), dtype=np.int64)
        window[:, :, :valid_total] = codes[:, :, ctx_start : ctx_start + valid_total]
        # Repeat last valid frame into padding tail to avoid harsh silence discontinuity
        if valid_total < static_chunk_frames:
            window[:, :, valid_total:] = codes[:, :, ctx_start + valid_total - 1 : ctx_start + valid_total]

        wav = vocoder_sess.run(None, {"codes": window})[0].reshape(-1)
        start_sample = ctx_len * UPSAMPLE_RATE
        end_sample = valid_total * UPSAMPLE_RATE
        chunks.append(wav[start_sample:end_sample])
        pos += valid_new

    return np.concatenate(chunks).astype(np.float32) if chunks else np.zeros(0, dtype=np.float32)


def run_synthesis(args: argparse.Namespace) -> dict:
    model_dir: Path = args.model_dir
    if args.download and not (model_dir / "talker_prefill.onnx").exists():
        from huggingface_hub import snapshot_download

        snapshot_download(args.repo_id, local_dir=str(model_dir))

    t_load0 = time.perf_counter()
    emb = load_embeddings(model_dir / "embeddings")
    tokenizer = load_qwen_tokenizer(model_dir / "tokenizer")
    cfg = emb["config"]
    tcfg = cfg["talker"]
    cpcfg = cfg["code_predictor"]

    cache_root = args.cache_dir
    cache_root.mkdir(parents=True, exist_ok=True)
    max_seq = args.max_seq
    voc_frames = args.vocoder_chunk_frames if args.provider == "trt-rtx" else None

    voc_opt_map = {
        "disable": ort.GraphOptimizationLevel.ORT_DISABLE_ALL,
        "basic": ort.GraphOptimizationLevel.ORT_ENABLE_BASIC,
        "all": ort.GraphOptimizationLevel.ORT_ENABLE_ALL,
    }
    voc_opt = voc_opt_map[args.vocoder_opt]

    t0 = time.perf_counter()
    prefill_sess = create_session(
        model_dir / "talker_prefill.onnx",
        args.provider,
        threads=args.threads,
        ep_options={
            "nv_profile_min_shapes": "inputs_embeds:1x4x1024,attention_mask:1x4,position_ids:3x1x4",
            "nv_profile_opt_shapes": "inputs_embeds:1x32x1024,attention_mask:1x32,position_ids:3x1x32",
            "nv_profile_max_shapes": f"inputs_embeds:1x{max_seq}x1024,attention_mask:1x{max_seq},position_ids:3x1x{max_seq}",
            "enable_cuda_graph": "0",
            "nv_runtime_cache_path": str(cache_root / "talker_prefill"),
        },
    )
    t_prefill_load = time.perf_counter() - t0

    t0 = time.perf_counter()
    decode_sess = create_session(
        model_dir / "talker_decode.onnx",
        args.provider,
        threads=args.threads,
        ep_options={
            "nv_profile_min_shapes": "inputs_embeds:1x1x1024,attention_mask:1x2,position_ids:3x1x1,past_keys:28x1x8x1x128,past_values:28x1x8x1x128",
            "nv_profile_opt_shapes": "inputs_embeds:1x1x1024,attention_mask:1x129,position_ids:3x1x1,past_keys:28x1x8x128x128,past_values:28x1x8x128x128",
            "nv_profile_max_shapes": f"inputs_embeds:1x1x1024,attention_mask:1x{max_seq + 1},position_ids:3x1x1,past_keys:28x1x8x{max_seq}x128,past_values:28x1x8x{max_seq}x128",
            "enable_cuda_graph": "0",
            "nv_runtime_cache_path": str(cache_root / "talker_decode"),
        },
    )
    t_decode_load = time.perf_counter() - t0

    t0 = time.perf_counter()
    cp_sess = create_session(
        model_dir / "code_predictor.onnx",
        args.provider,
        threads=args.threads,
        ep_options={
            "nv_profile_min_shapes": "inputs_embeds:1x1x1024,generation_steps:1,past_keys:5x1x8x0x128,past_values:5x1x8x0x128",
            "nv_profile_opt_shapes": "inputs_embeds:1x1x1024,generation_steps:1,past_keys:5x1x8x8x128,past_values:5x1x8x8x128",
            "nv_profile_max_shapes": "inputs_embeds:1x2x1024,generation_steps:1,past_keys:5x1x8x16x128,past_values:5x1x8x16x128",
            "enable_cuda_graph": "0",
            "nv_runtime_cache_path": str(cache_root / "code_predictor"),
        },
    )
    t_cp_load = time.perf_counter() - t0

    t0 = time.perf_counter()
    voc_ep_opts = {}
    if args.provider == "trt-rtx":
        shape = f"codes:1x16x{voc_frames}"
        voc_ep_opts = {
            "nv_profile_min_shapes": shape,
            "nv_profile_opt_shapes": shape,
            "nv_profile_max_shapes": shape,
            "enable_cuda_graph": "1" if args.vocoder_cuda_graph else "0",
            "nv_runtime_cache_path": str(cache_root / f"vocoder_f{voc_frames}"),
        }
    vocoder_sess = create_session(
        model_dir / "vocoder.onnx",
        args.provider,
        threads=args.threads,
        ep_options=voc_ep_opts,
        opt_level=voc_opt if args.provider == "trt-rtx" else None,
    )
    t_voc_load = time.perf_counter() - t0
    t_total_load = time.perf_counter() - t_load0

    prefill_embeds, trailing_hidden, tts_pad_embed = build_custom_voice_prompt(
        tokenizer,
        emb,
        args.text,
        args.speaker,
        args.language,
        non_streaming_mode=args.non_streaming,
    )

    vocab_size = tcfg["vocab_size"]
    codec_eos = tcfg["codec_eos_token_id"]
    num_layers = tcfg["num_hidden_layers"]
    num_code_groups = tcfg["num_code_groups"]
    cp_layers = cpcfg["num_hidden_layers"]
    cp_kv_heads = cpcfg["num_key_value_heads"]
    cp_head_dim = cpcfg["head_dim"]
    codec_emb = emb["talker_codec_embedding"]
    cp_codec_embs = emb["cp_codec_embeddings"]

    suppress_mask = np.zeros(vocab_size, dtype=bool)
    suppress_mask[vocab_size - 1024 : vocab_size] = True
    suppress_mask[codec_eos] = False

    def synthesize_once(seed: int) -> tuple[np.ndarray, dict]:
        rng = np.random.default_rng(seed)
        t_gen0 = time.perf_counter()

        seq_len = prefill_embeds.shape[1]
        attention_mask = np.ones((1, seq_len), dtype=np.int64)
        position_ids = np.broadcast_to(np.arange(seq_len, dtype=np.int64)[None, None, :], (3, 1, seq_len)).copy()

        tp0 = time.perf_counter()
        prefill_out = prefill_sess.run(
            None,
            {
                "inputs_embeds": prefill_embeds,
                "attention_mask": attention_mask,
                "position_ids": position_ids,
            },
        )
        t_prefill = time.perf_counter() - tp0

        logits = prefill_out[0]
        hidden_states = prefill_out[1]
        kv_outputs = prefill_out[2:]
        past_keys = np.stack([kv_outputs[2 * i] for i in range(num_layers)], axis=0)
        past_values = np.stack([kv_outputs[2 * i + 1] for i in range(num_layers)], axis=0)

        current_pos = seq_len
        generated_tokens: list[int] = []
        all_codes: list[list[int]] = []
        t_talker_decode = 0.0
        t_code_pred = 0.0
        t_sampling_embed = 0.0

        for step in range(args.max_new_tokens):
            if current_pos >= max_seq:
                break
            ts0 = time.perf_counter()
            last_logits = logits[0, -1, :].copy()
            last_logits[suppress_mask] = -np.inf
            if step < 2:
                last_logits[codec_eos] = -np.inf
            if args.repetition_penalty != 1.0 and generated_tokens:
                seen = np.array(generated_tokens, dtype=np.int64)
                vals = last_logits[seen]
                last_logits[seen] = np.where(vals > 0, vals / args.repetition_penalty, vals * args.repetition_penalty)

            code0 = sample_token(
                last_logits,
                rng,
                temperature=args.temperature,
                top_k=args.top_k,
                top_p=args.top_p,
                greedy=args.greedy,
            )
            t_sampling_embed += time.perf_counter() - ts0

            if code0 == codec_eos:
                break
            generated_tokens.append(code0)

            # Inner loop: Code Predictor generates codebooks 1..15
            frame_codes = [code0]
            talker_hidden = hidden_states[0, -1:, :]
            group0_embed = np.asarray(codec_emb[code0], dtype=np.float32)[None, :]
            cp_input = np.concatenate([talker_hidden, group0_embed], axis=0)[None, :, :].astype(np.float32)
            cp_past_k = np.zeros((cp_layers, 1, cp_kv_heads, 0, cp_head_dim), dtype=np.float32)
            cp_past_v = np.zeros((cp_layers, 1, cp_kv_heads, 0, cp_head_dim), dtype=np.float32)

            for g in range(num_code_groups - 1):
                tcp0 = time.perf_counter()
                cp_out = cp_sess.run(
                    None,
                    {
                        "inputs_embeds": cp_input,
                        "generation_steps": np.array([g], dtype=np.int64),
                        "past_keys": cp_past_k,
                        "past_values": cp_past_v,
                    },
                )
                t_code_pred += time.perf_counter() - tcp0
                cp_past_k, cp_past_v = cp_out[1], cp_out[2]
                ts1 = time.perf_counter()
                tok_g = sample_token(
                    cp_out[0][0, -1, :],
                    rng,
                    temperature=args.cp_temperature,
                    top_k=args.cp_top_k,
                    top_p=args.cp_top_p,
                    greedy=args.cp_greedy or args.greedy,
                )
                frame_codes.append(tok_g)
                cp_input = np.asarray(cp_codec_embs[g][tok_g], dtype=np.float32)[None, None, :]
                t_sampling_embed += time.perf_counter() - ts1

            all_codes.append(frame_codes)

            # Prepare next Talker input embedding: sum(all 16 codec embeddings) + trailing text hidden
            ts2 = time.perf_counter()
            next_embed = np.asarray(codec_emb[code0], dtype=np.float32).copy()
            for g in range(num_code_groups - 1):
                next_embed += cp_codec_embs[g][frame_codes[g + 1]]
            if step < trailing_hidden.shape[0]:
                next_embed += trailing_hidden[step]
            else:
                next_embed += tts_pad_embed
            next_embed = next_embed[None, None, :].astype(np.float32)
            decode_mask = np.ones((1, current_pos + 1), dtype=np.int64)
            decode_pos = np.full((3, 1, 1), current_pos, dtype=np.int64)
            t_sampling_embed += time.perf_counter() - ts2

            td0 = time.perf_counter()
            decode_out = decode_sess.run(
                None,
                {
                    "inputs_embeds": next_embed,
                    "attention_mask": decode_mask,
                    "position_ids": decode_pos,
                    "past_keys": past_keys,
                    "past_values": past_values,
                },
            )
            t_talker_decode += time.perf_counter() - td0
            logits, hidden_states, past_keys, past_values = decode_out
            current_pos += 1

        t_ar_total = time.perf_counter() - t_gen0
        num_frames = len(all_codes)
        if num_frames == 0:
            raise RuntimeError("Talker produced 0 audio frames (immediate EOS)")

        codes_arr = np.array(all_codes, dtype=np.int64).T[None, :, :]  # [1, 16, T]
        tv0 = time.perf_counter()
        wav = decode_vocoder_chunked(
            vocoder_sess,
            codes_arr,
            static_chunk_frames=voc_frames,
            left_context=args.vocoder_left_context,
        )
        t_vocoder = time.perf_counter() - tv0
        t_e2e = time.perf_counter() - t_gen0

        audio_sec = len(wav) / SAMPLE_RATE
        metrics = {
            "provider": args.provider,
            "speaker": args.speaker,
            "language": args.language,
            "non_streaming_mode": args.non_streaming,
            "seed": seed,
            "prefill_tokens": int(seq_len),
            "frames_generated": int(num_frames),
            "reached_eos": len(generated_tokens) < args.max_new_tokens and current_pos < max_seq,
            "audio_seconds": round(audio_sec, 3),
            "load_compile_seconds": {
                "total": round(t_total_load, 3),
                "talker_prefill": round(t_prefill_load, 3),
                "talker_decode": round(t_decode_load, 3),
                "code_predictor": round(t_cp_load, 3),
                "vocoder": round(t_voc_load, 3),
            },
            "timings_seconds": {
                "prefill": round(t_prefill, 4),
                "talker_decode": round(t_talker_decode, 4),
                "code_predictor": round(t_code_pred, 4),
                "sampling_and_embed": round(t_sampling_embed, 4),
                "ar_total": round(t_ar_total, 4),
                "vocoder": round(t_vocoder, 4),
                "e2e_total": round(t_e2e, 4),
            },
            "ms_per_frame": {
                "talker_decode": round(t_talker_decode * 1000.0 / num_frames, 2),
                "code_predictor_total_15steps": round(t_code_pred * 1000.0 / num_frames, 2),
                "code_predictor_per_step": round(t_code_pred * 1000.0 / (num_frames * (num_code_groups - 1)), 2),
                "e2e": round(t_e2e * 1000.0 / num_frames, 2),
            },
            "rtf": round(t_e2e / audio_sec, 3) if audio_sec > 0 else None,
            "realtime_x": round(audio_sec / t_e2e, 3) if t_e2e > 0 else None,
            "audio_stats": {
                "samples": int(len(wav)),
                "sample_rate": SAMPLE_RATE,
                "finite": bool(np.isfinite(wav).all()),
                "peak_abs": round(float(np.max(np.abs(wav))), 4),
                "rms": round(float(np.sqrt(np.mean(wav * wav))), 4),
            },
        }
        return wav, metrics

    if args.warmup:
        _, _ = synthesize_once(args.seed)

    wav, metrics = synthesize_once(args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(args.output), wav, SAMPLE_RATE)
    metrics["output_wav"] = str(args.output)
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--text",
        default="Hello! This is a quick prototype of Qwen 3 text to speech running on ONNX Runtime.",
        help="Text to synthesize",
    )
    parser.add_argument("--speaker", default="ryan", help="Preset CustomVoice speaker")
    parser.add_argument("--language", default="english", help="Language name or auto")
    parser.add_argument("--provider", choices=["cpu", "trt-rtx"], default="trt-rtx")
    parser.add_argument("--model-dir", type=Path, default=Path("artifacts/qwen3_tts/elbruno-0.6b-customvoice"))
    parser.add_argument("--repo-id", default=DEFAULT_REPO_ID)
    parser.add_argument("--download", action="store_true", help="Download model from Hugging Face if missing")
    parser.add_argument("--cache-dir", type=Path, default=Path("artifacts/qwen3_tts/trt_cache"))
    parser.add_argument("--output", "-o", type=Path, default=Path("artifacts/qwen3_tts/output.wav"))
    parser.add_argument("--max-new-tokens", type=int, default=200, help="Max 12.5 Hz frames (200 = 16 s)")
    parser.add_argument("--max-seq", type=int, default=512, help="TRT-RTX max sequence length profile")
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--temperature", type=float, default=0.9)
    parser.add_argument("--top-k", type=int, default=50)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--repetition-penalty", type=float, default=1.05)
    parser.add_argument("--greedy", action="store_true", help="Greedy decoding for Talker and Code Predictor")
    parser.add_argument("--cp-temperature", type=float, default=0.9)
    parser.add_argument("--cp-top-k", type=int, default=50)
    parser.add_argument("--cp-top-p", type=float, default=1.0)
    parser.add_argument("--cp-greedy", action="store_true", help="Greedy decoding for Code Predictor only")
    parser.add_argument("--non-streaming", action="store_true", help="Use non-streaming prompt layout")
    parser.add_argument("--vocoder-chunk-frames", type=int, default=300, help="Static chunk frames on TRT-RTX (300 = 24 s)")
    parser.add_argument("--vocoder-left-context", type=int, default=25, help="Left context overlap for chunked vocoder")
    parser.add_argument("--vocoder-opt", choices=["disable", "basic", "all"], default="basic")
    parser.add_argument("--vocoder-cuda-graph", action="store_true", help="Enable CUDA graphs on static vocoder")
    parser.add_argument("--warmup", action="store_true", help="Run one warmup synthesis before timing")
    parser.add_argument("--metrics-out", type=Path, help="Optional JSON metrics file")
    args = parser.parse_args()

    metrics = run_synthesis(args)
    print(json.dumps(metrics, indent=2))
    if args.metrics_out:
        args.metrics_out.parent.mkdir(parents=True, exist_ok=True)
        args.metrics_out.write_text(json.dumps(metrics, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
