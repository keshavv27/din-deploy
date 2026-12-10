# SPDX-License-Identifier: Apache-2.0
"""Validate exported opset-24 Qwen3-TTS ONNX graphs against PyTorch and benchmark TRT-RTX."""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import soundfile as sf
import torch
from transformers import AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from export_qwen3_tts import import_qwen_tts_12hz, resolve_checkpoint  # noqa: E402

_REGISTERED_EP = None
_TRT_DEVICES = None

DTYPE_TO_TORCH = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}
DTYPE_TO_ONNX = {
    "bfloat16": onnx.TensorProto.BFLOAT16,
    "float16": onnx.TensorProto.FLOAT16,
    "float32": onnx.TensorProto.FLOAT,
}
DTYPE_TO_NP = {"bfloat16": np.uint16, "float16": np.float16, "float32": np.float32}


def get_trt_devices():
    global _REGISTERED_EP, _TRT_DEVICES
    if _TRT_DEVICES is None:
        import onnxruntime_ep_nv_tensorrt_rtx as ep

        _REGISTERED_EP = ep.get_ep_name()
        ort.register_execution_provider_library(_REGISTERED_EP, ep.get_library_path())
        _TRT_DEVICES = [d for d in ort.get_ep_devices() if d.ep_name == _REGISTERED_EP]
        if not _TRT_DEVICES:
            raise RuntimeError("TensorRT-RTX EP registered, but no GPU was discovered")
    return _TRT_DEVICES


def make_session(
    path: Path,
    provider: str,
    *,
    threads: int = 4,
    ep_options: dict[str, str] | None = None,
    strict_trt: bool = True,
) -> ort.InferenceSession:
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = threads
    if provider == "cpu":
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        return ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])
    if provider == "trt-rtx":
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
        if strict_trt:
            opts.add_session_config_entry("session.disable_cpu_ep_fallback", "1")
        opts.add_provider_for_devices(get_trt_devices(), ep_options or {})
        return ort.InferenceSession(str(path), opts)
    raise ValueError(f"Unknown provider: {provider}")


def tensor_to_upload_array(t: torch.Tensor, dtype_name: str) -> np.ndarray:
    t = t.detach().cpu().contiguous()
    if t.is_floating_point():
        t = t.to(DTYPE_TO_TORCH[dtype_name])
        if dtype_name == "bfloat16":
            return t.view(torch.uint16).numpy()
        return t.numpy()
    return t.numpy()


def to_cpu_ortvalue(t: torch.Tensor, dtype_name: str) -> ort.OrtValue:
    t = t.detach().cpu().contiguous()
    if t.is_floating_point():
        t = t.to(DTYPE_TO_TORCH[dtype_name])
    return ort.OrtValue.from_dlpack(t)


def alloc_ortvalue(shape: list[int], onnx_type: int, device: str) -> ort.OrtValue:
    return ort.OrtValue.ortvalue_from_shape_and_type(shape, onnx_type, device, 0)


def ortvalue_to_torch(ov: ort.OrtValue) -> torch.Tensor:
    return torch.from_dlpack(ov).cpu().clone()


def compare(actual: torch.Tensor, expected: torch.Tensor, atol: float, min_cosine: float = 0.999) -> dict:
    a = actual.float().cpu()
    b = expected.float().cpu()
    err = float((a - b).abs().max().item())
    rms = float(torch.sqrt(torch.mean((a - b) ** 2)).item())
    b_rms = float(torch.sqrt(torch.mean(b**2)).item())
    denom = float(a.norm() * b.norm())
    cos = float(torch.dot(a.reshape(-1), b.reshape(-1)) / denom) if denom > 0 else 1.0
    cos_ok = True if b_rms < 1e-2 else (cos >= min_cosine)
    return {
        "passed": bool(torch.isfinite(a).all() and torch.isfinite(b).all() and err <= atol and cos_ok),
        "max_abs_error": round(err, 6),
        "rms_error": round(rms, 6),
        "cosine": round(cos, 6),
    }


def audit_graphs(onnx_dir: Path) -> dict:
    summary = {}
    total_mb = 0.0
    for p in sorted(onnx_dir.glob("*.onnx")):
        dp = p.with_suffix(".onnx.data")
        mb = (p.stat().st_size + (dp.stat().st_size if dp.exists() else 0)) / (1024 * 1024)
        total_mb += mb
        m = onnx.load(str(p), load_external_data=False)
        ops = Counter(n.op_type for n in m.graph.node)
        domains = dict(Counter(n.domain or "ai.onnx" for n in m.graph.node))
        summary[p.name] = {
            "size_mb": round(mb, 2),
            "opsets": [(o.domain or "ai.onnx", o.version) for o in m.opset_import],
            "domains": domains,
            "standard_ops_only": set(domains.keys()) == {"ai.onnx"},
            "nodes": len(m.graph.node),
            "Attention": ops["Attention"],
            "TensorScatter": ops["TensorScatter"],
            "ScatterND": ops["ScatterND"],
            "If": ops["If"],
            "Ceil": ops["Ceil"],
        }
    summary["_total_mb"] = round(total_mb, 2)
    return summary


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
    scores -= np.max(scores)
    probs = np.exp(scores)
    probs /= probs.sum()
    if 0.0 < top_p < 1.0:
        order = np.argsort(probs)[::-1]
        sp = probs[order]
        cum_before = np.cumsum(sp) - sp
        keep = cum_before < top_p
        keep[0] = True
        filtered = np.zeros_like(probs)
        filtered[order[keep]] = sp[keep]
        probs = filtered / filtered.sum()
    return int(rng.choice(probs.size, p=probs))


class StaticKvRunner:
    """Runs a unified opset-24 TensorScatter decoder with persistent GPU-aliased KV buffers."""

    def __init__(
        self,
        session: ort.InferenceSession,
        *,
        provider: str,
        dtype_name: str,
        seq_len: int,
        hidden_size: int,
        kv_heads: int,
        head_dim: int,
        num_layers: int,
        capacity: int,
        has_head_index: bool,
        kv_buffers: list[ort.OrtValue],
    ):
        self.session = session
        self.provider = provider
        self.dtype_name = dtype_name
        self.onnx_dtype = DTYPE_TO_ONNX[dtype_name]
        self.seq_len = seq_len
        self.capacity = capacity
        self.has_head_index = has_head_index
        self.device = "cuda" if provider == "trt-rtx" else "cpu"
        self.kv_buffers = kv_buffers

        self.inputs_embeds = alloc_ortvalue([1, seq_len, hidden_size], self.onnx_dtype, self.device)
        self.position_ids = alloc_ortvalue([1, seq_len], onnx.TensorProto.INT64, self.device)
        self.attention_bias = alloc_ortvalue([1, 1, seq_len, capacity], self.onnx_dtype, self.device)
        self.logits_index = alloc_ortvalue([1], onnx.TensorProto.INT64, self.device)
        self.head_index = alloc_ortvalue([1], onnx.TensorProto.INT64, self.device) if has_head_index else None

        self.binding = session.io_binding()
        self.binding.bind_ortvalue_input("inputs_embeds", self.inputs_embeds)
        self.binding.bind_ortvalue_input("position_ids", self.position_ids)
        self.binding.bind_ortvalue_input("attention_bias", self.attention_bias)
        self.binding.bind_ortvalue_input("logits_index", self.logits_index)
        if has_head_index:
            self.binding.bind_ortvalue_input("head_index", self.head_index)

        # Bind small non-KV outputs first (in binding order) to CPU for immediate host access.
        self.non_kv_outputs = [o.name for o in session.get_outputs() if not o.name.startswith("present_")]
        for name in self.non_kv_outputs:
            self.binding.bind_output(name, "cpu")

        for i, buf in enumerate(self.kv_buffers):
            self.binding.bind_ortvalue_input(f"past_{i}", buf)
            self.binding.bind_ortvalue_output(f"present_{i}", buf)

    def run(
        self,
        embeds: torch.Tensor,
        pos_ids: torch.Tensor,
        attn_bias: torch.Tensor,
        logits_idx: int,
        head_idx: int | None = None,
    ) -> list[torch.Tensor]:
        self.inputs_embeds.update_inplace(tensor_to_upload_array(embeds, self.dtype_name))
        self.position_ids.update_inplace(pos_ids.detach().cpu().to(torch.int64).contiguous().numpy())
        self.attention_bias.update_inplace(tensor_to_upload_array(attn_bias, self.dtype_name))
        self.logits_index.update_inplace(np.array([logits_idx], dtype=np.int64))
        if self.has_head_index:
            assert head_idx is not None
            self.head_index.update_inplace(np.array([head_idx], dtype=np.int64))
        self.session.run_with_iobinding(self.binding)
        self.binding.synchronize_outputs()
        all_outs = self.binding.get_outputs()
        # Non-KV outputs precede present_* in graph output order.
        return [ortvalue_to_torch(all_outs[i]) for i in range(len(self.non_kv_outputs))]


class OnnxTtsRunner:
    def __init__(
        self,
        onnx_dir: Path,
        provider: str,
        *,
        threads: int = 4,
        cache_dir: Path | None = None,
        vocoder_frames: int = 300,
        enable_cuda_graph: bool = True,
    ):
        self.onnx_dir = onnx_dir
        self.metadata = json.loads((onnx_dir / "metadata.json").read_text(encoding="utf-8"))
        self.provider = provider
        self.dtype_name = self.metadata["dtype"]
        self.torch_dtype = DTYPE_TO_TORCH[self.dtype_name]
        self.onnx_dtype = DTYPE_TO_ONNX[self.dtype_name]
        self.vocoder_dtype = self.metadata["vocoder_dtype"]
        self.vocoder_frames = self.metadata.get("vocoder_static_frames") or vocoder_frames
        self.tokenizer = AutoTokenizer.from_pretrained(onnx_dir / "tokenizer", local_files_only=True)

        tc = self.metadata["talker_config"]
        cp = self.metadata["code_predictor_config"]
        cap = self.metadata["cache_capacity"]
        pblock = self.metadata["prefill_block"]
        cp_cap = self.metadata["cp_cache_capacity"]
        cg = "1" if enable_cuda_graph else "0"
        cache_root = cache_dir or (onnx_dir / "rt_cache")
        cache_root.mkdir(parents=True, exist_ok=True)

        def ep_opts(name: str, min_s: str, opt_s: str, max_s: str, graph: str = cg) -> dict[str, str]:
            return {
                "nv_profile_min_shapes": min_s,
                "nv_profile_opt_shapes": opt_s,
                "nv_profile_max_shapes": max_s,
                "enable_cuda_graph": graph,
                "nv_runtime_cache_path": str(cache_root / name),
            }

        self.load_seconds: dict[str, float] = {}
        t0 = time.perf_counter()
        self.text_embed = make_session(
            onnx_dir / "text_embed.onnx",
            provider,
            threads=threads,
            ep_options=ep_opts("text_embed", "text_ids:1x1", "text_ids:1x32", "text_ids:1x1024", "0"),
        )
        self.load_seconds["text_embed"] = round(time.perf_counter() - t0, 3)

        t0 = time.perf_counter()
        self.codec_embed = make_session(
            onnx_dir / "codec_embed.onnx",
            provider,
            threads=threads,
            ep_options=ep_opts("codec_embed", "codec_ids:1x1", "codec_ids:1x16", "codec_ids:1x512", "0"),
        )
        self.load_seconds["codec_embed"] = round(time.perf_counter() - t0, 3)

        t0 = time.perf_counter()
        self.cp_embed = make_session(
            onnx_dir / "cp_embed.onnx",
            provider,
            threads=threads,
            ep_options=ep_opts(
                "cp_embed",
                "group_ids:1x1,token_ids:1x1",
                "group_ids:1x1,token_ids:1x1",
                "group_ids:1x32,token_ids:1x32",
                "0",
            ),
        )
        self.load_seconds["cp_embed"] = round(time.perf_counter() - t0, 3)

        def talker_shape(seq: int) -> str:
            return (
                f"inputs_embeds:1x{seq}x{tc['hidden_size']},position_ids:1x{seq},"
                f"attention_bias:1x1x{seq}x{cap},logits_index:1"
            )

        t0 = time.perf_counter()
        t_prefill_sess = make_session(
            onnx_dir / "talker.onnx",
            provider,
            threads=threads,
            ep_options=ep_opts("talker_prefill", talker_shape(pblock), talker_shape(pblock), talker_shape(pblock)),
        )
        self.load_seconds["talker_prefill"] = round(time.perf_counter() - t0, 3)

        t0 = time.perf_counter()
        t_decode_sess = make_session(
            onnx_dir / "talker.onnx",
            provider,
            threads=threads,
            ep_options=ep_opts("talker_decode", talker_shape(1), talker_shape(1), talker_shape(1)),
        )
        self.load_seconds["talker_decode"] = round(time.perf_counter() - t0, 3)

        def cp_shape(seq: int) -> str:
            return (
                f"inputs_embeds:1x{seq}x{tc['hidden_size']},position_ids:1x{seq},"
                f"attention_bias:1x1x{seq}x{cp_cap},logits_index:1,head_index:1"
            )

        t0 = time.perf_counter()
        cp_prefill_sess = make_session(
            onnx_dir / "code_predictor.onnx",
            provider,
            threads=threads,
            ep_options=ep_opts("cp_prefill", cp_shape(2), cp_shape(2), cp_shape(2)),
        )
        self.load_seconds["cp_prefill"] = round(time.perf_counter() - t0, 3)

        t0 = time.perf_counter()
        cp_decode_sess = make_session(
            onnx_dir / "code_predictor.onnx",
            provider,
            threads=threads,
            ep_options=ep_opts("cp_decode", cp_shape(1), cp_shape(1), cp_shape(1)),
        )
        self.load_seconds["cp_decode"] = round(time.perf_counter() - t0, 3)

        t0 = time.perf_counter()
        voc_shape = f"codes:1x{self.metadata['vocoder_config']['num_quantizers']}x{self.vocoder_frames}"
        self.vocoder = make_session(
            onnx_dir / "vocoder.onnx",
            provider,
            threads=threads,
            ep_options=ep_opts(f"vocoder_f{self.vocoder_frames}", voc_shape, voc_shape, voc_shape),
        )
        self.load_seconds["vocoder"] = round(time.perf_counter() - t0, 3)

        # Allocate shared in-place GPU (or CPU) KV caches.
        dev = "cuda" if provider == "trt-rtx" else "cpu"
        self.talker_kv_shape = [1, tc["num_key_value_heads"], cap, tc["head_dim"]]
        self.talker_kv = [
            alloc_ortvalue(self.talker_kv_shape, self.onnx_dtype, dev) for _ in range(2 * tc["num_hidden_layers"])
        ]
        self.talker_kv_zeros = np.zeros(self.talker_kv_shape, dtype=DTYPE_TO_NP[self.dtype_name])

        self.cp_kv_shape = [1, cp["num_key_value_heads"], cp_cap, cp["head_dim"]]
        self.cp_kv = [
            alloc_ortvalue(self.cp_kv_shape, self.onnx_dtype, dev) for _ in range(2 * cp["num_hidden_layers"])
        ]
        self.cp_kv_zeros = np.zeros(self.cp_kv_shape, dtype=DTYPE_TO_NP[self.dtype_name])

        self.talker_prefill = StaticKvRunner(
            t_prefill_sess,
            provider=provider,
            dtype_name=self.dtype_name,
            seq_len=pblock,
            hidden_size=tc["hidden_size"],
            kv_heads=tc["num_key_value_heads"],
            head_dim=tc["head_dim"],
            num_layers=tc["num_hidden_layers"],
            capacity=cap,
            has_head_index=False,
            kv_buffers=self.talker_kv,
        )
        self.talker_decode = StaticKvRunner(
            t_decode_sess,
            provider=provider,
            dtype_name=self.dtype_name,
            seq_len=1,
            hidden_size=tc["hidden_size"],
            kv_heads=tc["num_key_value_heads"],
            head_dim=tc["head_dim"],
            num_layers=tc["num_hidden_layers"],
            capacity=cap,
            has_head_index=False,
            kv_buffers=self.talker_kv,
        )
        self.cp_prefill = StaticKvRunner(
            cp_prefill_sess,
            provider=provider,
            dtype_name=self.dtype_name,
            seq_len=2,
            hidden_size=tc["hidden_size"],
            kv_heads=cp["num_key_value_heads"],
            head_dim=cp["head_dim"],
            num_layers=cp["num_hidden_layers"],
            capacity=cp_cap,
            has_head_index=True,
            kv_buffers=self.cp_kv,
        )
        self.cp_decode = StaticKvRunner(
            cp_decode_sess,
            provider=provider,
            dtype_name=self.dtype_name,
            seq_len=1,
            hidden_size=tc["hidden_size"],
            kv_heads=cp["num_key_value_heads"],
            head_dim=cp["head_dim"],
            num_layers=cp["num_hidden_layers"],
            capacity=cp_cap,
            has_head_index=True,
            kv_buffers=self.cp_kv,
        )

    def clear_talker_kv(self):
        for buf in self.talker_kv:
            buf.update_inplace(self.talker_kv_zeros)

    def clear_cp_kv(self):
        for buf in self.cp_kv:
            buf.update_inplace(self.cp_kv_zeros)

    def run_text_embed(self, ids: torch.Tensor) -> torch.Tensor:
        out = self.text_embed.run_with_ort_values(None, {"text_ids": to_cpu_ortvalue(ids.long(), self.dtype_name)})
        return ortvalue_to_torch(out[0])

    def run_codec_embed(self, ids: torch.Tensor) -> torch.Tensor:
        out = self.codec_embed.run_with_ort_values(None, {"codec_ids": to_cpu_ortvalue(ids.long(), self.dtype_name)})
        return ortvalue_to_torch(out[0])

    def run_cp_embed(self, group_ids: torch.Tensor, token_ids: torch.Tensor) -> torch.Tensor:
        out = self.cp_embed.run_with_ort_values(
            None,
            {
                "group_ids": to_cpu_ortvalue(group_ids.long(), self.dtype_name),
                "token_ids": to_cpu_ortvalue(token_ids.long(), self.dtype_name),
            },
        )
        return ortvalue_to_torch(out[0])

    def make_bias(self, start: int, seq: int, capacity: int) -> torch.Tensor:
        pos = torch.arange(start, start + seq, dtype=torch.int64)
        allowed = torch.arange(capacity, dtype=torch.int64)[None, :] <= pos[:, None]
        bias = torch.zeros((1, 1, seq, capacity), dtype=self.torch_dtype)
        return bias.masked_fill(~allowed[None, None], -1e4)

    def talker_prefill_run(self, embeds: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, int]:
        self.clear_talker_kv()
        pblock = self.metadata["prefill_block"]
        cap = self.metadata["cache_capacity"]
        total = embeds.shape[1]
        logits = last_hidden = None
        for offset in range(0, total, pblock):
            chunk = embeds[:, offset : offset + pblock, :]
            valid = chunk.shape[1]
            padded = torch.zeros((1, pblock, embeds.shape[2]), dtype=self.torch_dtype)
            padded[:, :valid, :] = chunk.to(self.torch_dtype)
            pos = torch.arange(offset, offset + pblock, dtype=torch.int64)[None, :]
            bias = self.make_bias(offset, pblock, cap)
            logits, last_hidden = self.talker_prefill.run(padded, pos, bias, valid - 1)
        return logits, last_hidden, total

    def talker_decode_step(self, embed: torch.Tensor, pos_idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        cap = self.metadata["cache_capacity"]
        pos = torch.tensor([[pos_idx]], dtype=torch.int64)
        bias = self.make_bias(pos_idx, 1, cap)
        logits, last_hidden = self.talker_decode.run(embed.to(self.torch_dtype), pos, bias, 0)
        return logits, last_hidden

    def decode_vocoder(self, codes: np.ndarray, left_context: int = 25) -> np.ndarray:
        total = codes.shape[2]
        chunk_frames = self.vocoder_frames
        upsample = self.metadata["upsample_rate"]
        out_chunks = []
        pos = 0
        while pos < total:
            ctx_start = max(0, pos - left_context)
            ctx_len = pos - ctx_start
            valid_new = min(chunk_frames - ctx_len, total - pos)
            valid_total = ctx_len + valid_new
            win = np.zeros((1, codes.shape[1], chunk_frames), dtype=np.int64)
            win[:, :, :valid_total] = codes[:, :, ctx_start : ctx_start + valid_total]
            if valid_total < chunk_frames:
                win[:, :, valid_total:] = codes[:, :, ctx_start + valid_total - 1 : ctx_start + valid_total]
            wav = self.vocoder.run(None, {"codes": win})[0].reshape(-1)
            out_chunks.append(wav[ctx_len * upsample : valid_total * upsample])
            pos += valid_new
        return np.concatenate(out_chunks).astype(np.float32)

    def synthesize(
        self,
        text: str,
        speaker: str,
        language: str,
        *,
        instruct: str = "",
        seed: int = 42,
        max_new_tokens: int = 200,
        temperature: float = 0.9,
        top_k: int = 50,
        top_p: float = 1.0,
        repetition_penalty: float = 1.05,
        cp_greedy: bool = False,
        non_streaming: bool = True,
    ) -> tuple[np.ndarray, dict]:
        meta = self.metadata
        tc = meta["talker_config"]
        st = meta["special_tokens"]
        num_groups = tc["num_code_groups"]
        cp_cap = meta["cp_cache_capacity"]
        cap = meta["cache_capacity"]

        spk_key = speaker.lower()
        spk_id = meta["speaker_ids"][spk_key]
        lang_key = language.lower()
        lang_id = None if lang_key == "auto" else meta["language_ids"][lang_key]
        dialect = meta["speaker_dialect"].get(spk_key, False)
        if lang_key in ("chinese", "auto") and dialect:
            lang_id = meta["language_ids"][dialect]

        # Build embeddings via ONNX graphs.
        tts_special = self.run_text_embed(
            torch.tensor([[st["tts_bos_token_id"], st["tts_eos_token_id"], st["tts_pad_token_id"]]], dtype=torch.int64)
        )
        tts_bos, tts_eos, tts_pad = tts_special[0, 0], tts_special[0, 1], tts_special[0, 2]

        if lang_id is None:
            codec_prefix = [tc["codec_nothink_id"], tc["codec_think_bos_id"], tc["codec_think_eos_id"]]
        else:
            codec_prefix = [tc["codec_think_id"], tc["codec_think_bos_id"], lang_id, tc["codec_think_eos_id"]]

        codec_ids = [*codec_prefix, spk_id, tc["codec_pad_id"], tc["codec_bos_id"]]
        codec_embeds = self.run_codec_embed(torch.tensor([codec_ids], dtype=torch.int64))[0]

        instruct_parts = []
        if instruct:
            ins_ids = [
                st["im_start_token_id"],
                *self.tokenizer.encode("user\n", add_special_tokens=False),
                *self.tokenizer.encode(instruct, add_special_tokens=False),
                st["im_end_token_id"],
                *self.tokenizer.encode("\n", add_special_tokens=False),
            ]
            instruct_parts.append(self.run_text_embed(torch.tensor([ins_ids], dtype=torch.int64))[0])

        role_ids = [st["im_start_token_id"], *self.tokenizer.encode("assistant\n", add_special_tokens=False)]
        role_embeds = self.run_text_embed(torch.tensor([role_ids], dtype=torch.int64))[0]

        n_pad = len(codec_ids) - 2
        prefix_text = torch.cat([tts_pad[None, :].expand(n_pad, -1), tts_bos[None, :]], dim=0)
        prefix_embeds = prefix_text + codec_embeds[:-1]

        text_ids = self.tokenizer.encode(text, add_special_tokens=False)
        text_embeds = self.run_text_embed(torch.tensor([text_ids], dtype=torch.int64))[0]
        codec_pad_e = codec_embeds[-2]
        codec_bos_e = codec_embeds[-1]

        if non_streaming:
            t_and_eos = torch.cat([text_embeds, tts_eos[None, :]], dim=0) + codec_pad_e[None, :]
            bos_step = (tts_pad + codec_bos_e)[None, :]
            prefill = torch.cat([*instruct_parts, role_embeds, prefix_embeds, t_and_eos, bos_step], dim=0)[None, :, :]
            trailing = tts_pad[None, :]
        else:
            first_step = (text_embeds[0] + codec_bos_e)[None, :]
            prefill = torch.cat([*instruct_parts, role_embeds, prefix_embeds, first_step], dim=0)[None, :, :]
            trailing = torch.cat([text_embeds[1:], tts_eos[None, :]], dim=0) if len(text_embeds) > 1 else tts_eos[None, :]

        # Cache codec and code-predictor embedding tables on host (populated from ONNX graphs)
        # to eliminate 15 tiny Python ORT dispatches per frame during autoregressive synthesis.
        all_codec_table = torch.cat(
            [
                self.run_codec_embed(torch.arange(i, min(i + 512, tc["vocab_size"]), dtype=torch.int64)[None, :])[0]
                for i in range(0, tc["vocab_size"], 512)
            ],
            dim=0,
        )
        cp_vocab = meta["code_predictor_config"]["vocab_size"]
        all_cp_tables = [
            torch.cat(
                [
                    self.run_cp_embed(
                        torch.full((1, min(32, cp_vocab - i)), g, dtype=torch.int64),
                        torch.arange(i, min(i + 32, cp_vocab), dtype=torch.int64)[None, :],
                    )[0]
                    for i in range(0, cp_vocab, 32)
                ],
                dim=0,
            )
            for g in range(num_groups - 1)
        ]

        suppress = np.zeros(tc["vocab_size"], dtype=bool)
        suppress[tc["vocab_size"] - 1024 : tc["vocab_size"]] = True
        suppress[tc["codec_eos_token_id"]] = False

        # Precompute static CP position/bias tensors for steps 0..14.
        cp_pos0 = torch.tensor([[0, 1]], dtype=torch.int64)
        cp_bias0 = self.make_bias(0, 2, cp_cap)
        cp_step_pos = [torch.tensor([[g + 1]], dtype=torch.int64) for g in range(1, num_groups - 1)]
        cp_step_bias = [self.make_bias(g + 1, 1, cp_cap) for g in range(1, num_groups - 1)]

        rng = np.random.default_rng(seed)
        t_gen0 = time.perf_counter()

        tp0 = time.perf_counter()
        logits, last_hidden, cur_pos = self.talker_prefill_run(prefill)
        t_prefill = time.perf_counter() - tp0

        generated: list[int] = []
        all_codes: list[list[int]] = []
        t_talker_dec = 0.0
        t_cp = 0.0
        t_cp_embed = 0.0
        t_sample = 0.0

        for step in range(max_new_tokens):
            if cur_pos >= cap:
                break
            ts0 = time.perf_counter()
            last_logits = logits[0].float().numpy().copy()
            last_logits[suppress] = -np.inf
            if step < 2:
                last_logits[tc["codec_eos_token_id"]] = -np.inf
            if repetition_penalty != 1.0 and generated:
                seen = np.array(generated, dtype=np.int64)
                vals = last_logits[seen]
                last_logits[seen] = np.where(vals > 0, vals / repetition_penalty, vals * repetition_penalty)
            code0 = sample_token(last_logits, rng, temperature=temperature, top_k=top_k, top_p=top_p)
            t_sample += time.perf_counter() - ts0
            if code0 == tc["codec_eos_token_id"]:
                break
            generated.append(code0)

            frame_codes = [code0]
            code0_e = all_codec_table[code0]
            sum_embed = code0_e.clone()

            # Code Predictor inner loop (15 groups) with static TensorScatter KV + CUDA graphs.
            tcp0 = time.perf_counter()
            self.clear_cp_kv()
            cp_in0 = torch.stack([last_hidden[0], code0_e], dim=0)[None, :, :]
            cp_logits = self.cp_prefill.run(cp_in0, cp_pos0, cp_bias0, 1, 0)[0]
            t_cp += time.perf_counter() - tcp0

            ts1 = time.perf_counter()
            tok = sample_token(
                cp_logits[0].float().numpy(),
                rng,
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
                greedy=cp_greedy,
            )
            frame_codes.append(tok)
            t_sample += time.perf_counter() - ts1

            for g in range(1, num_groups - 1):
                te0 = time.perf_counter()
                tok_e = all_cp_tables[g - 1][tok][None, None, :]
                t_cp_embed += time.perf_counter() - te0
                sum_embed = sum_embed + tok_e[0, 0]

                tcp1 = time.perf_counter()
                cp_logits = self.cp_decode.run(tok_e, cp_step_pos[g - 1], cp_step_bias[g - 1], 0, g)[0]
                t_cp += time.perf_counter() - tcp1

                ts2 = time.perf_counter()
                tok = sample_token(
                    cp_logits[0].float().numpy(),
                    rng,
                    temperature=temperature,
                    top_k=top_k,
                    top_p=top_p,
                    greedy=cp_greedy,
                )
                frame_codes.append(tok)
                t_sample += time.perf_counter() - ts2

            # Add final residual group (g = 14) embedding to Talker feedback sum.
            te1 = time.perf_counter()
            last_tok_e = all_cp_tables[num_groups - 2][tok]
            t_cp_embed += time.perf_counter() - te1
            sum_embed = sum_embed + last_tok_e
            all_codes.append(frame_codes)

            next_embed = sum_embed + (trailing[step] if step < trailing.shape[0] else tts_pad)
            td0 = time.perf_counter()
            logits, last_hidden = self.talker_decode_step(next_embed[None, None, :], cur_pos)
            t_talker_dec += time.perf_counter() - td0
            cur_pos += 1

        t_ar = time.perf_counter() - t_gen0
        codes_np = np.array(all_codes, dtype=np.int64).T[None, :, :]
        tv0 = time.perf_counter()
        wav = self.decode_vocoder(codes_np)
        t_voc = time.perf_counter() - tv0
        t_e2e = time.perf_counter() - t_gen0
        n_frames = len(all_codes)
        audio_sec = len(wav) / meta["sample_rate"]

        return wav, {
            "provider": self.provider,
            "dtype": self.dtype_name,
            "vocoder_dtype": self.vocoder_dtype,
            "frames_generated": n_frames,
            "reached_eos": len(generated) < max_new_tokens and cur_pos < cap,
            "audio_seconds": round(audio_sec, 3),
            "load_compile_seconds": self.load_seconds,
            "timings_seconds": {
                "prefill": round(t_prefill, 4),
                "talker_decode": round(t_talker_dec, 4),
                "code_predictor": round(t_cp, 4),
                "cp_embed": round(t_cp_embed, 4),
                "sampling": round(t_sample, 4),
                "ar_total": round(t_ar, 4),
                "vocoder": round(t_voc, 4),
                "e2e_total": round(t_e2e, 4),
            },
            "ms_per_frame": {
                "talker_decode": round(t_talker_dec * 1000.0 / n_frames, 2),
                "code_predictor_15steps": round(t_cp * 1000.0 / n_frames, 2),
                "cp_embed_15steps": round(t_cp_embed * 1000.0 / n_frames, 2),
                "e2e": round(t_e2e * 1000.0 / n_frames, 2),
            },
            "rtf": round(t_e2e / audio_sec, 3),
            "realtime_x": round(audio_sec / t_e2e, 3),
            "audio_stats": {
                "samples": int(len(wav)),
                "sample_rate": meta["sample_rate"],
                "finite": bool(np.isfinite(wav).all()),
                "peak_abs": round(float(np.max(np.abs(wav))), 4),
                "rms": round(float(np.sqrt(np.mean(wav * wav))), 4),
            },
        }


@torch.inference_mode()
def validate_parity(runner: OnnxTtsRunner, ckpt_dir: Path, atol: float, vocoder_atol: float) -> dict:
    Qwen3TTSForConditionalGeneration, _, Qwen3TTSTokenizerV2Model, *_ = import_qwen_tts_12hz()
    ref_dtype = DTYPE_TO_TORCH[runner.dtype_name]
    ref_attn = "eager" if ref_dtype == torch.float32 else "sdpa"
    ref = Qwen3TTSForConditionalGeneration.from_pretrained(
        ckpt_dir, dtype=ref_dtype, attn_implementation=ref_attn
    ).eval()

    meta = runner.metadata
    tc = meta["talker_config"]
    st = meta["special_tokens"]
    checks = {}

    # 1. text_embed
    text_ids = torch.tensor([[st["im_start_token_id"], 77091, 198, 9707, 0]], dtype=torch.int64)
    exp_te = ref.talker.text_projection(ref.talker.model.text_embedding(text_ids))
    act_te = runner.run_text_embed(text_ids)
    checks["text_embed"] = compare(act_te, exp_te, atol)

    # 2. codec_embed
    codec_ids = torch.tensor(
        [
            [
                tc["codec_think_id"],
                tc["codec_think_bos_id"],
                meta["language_ids"]["english"],
                tc["codec_think_eos_id"],
                meta["speaker_ids"]["ryan"],
                tc["codec_pad_id"],
                tc["codec_bos_id"],
            ]
        ],
        dtype=torch.int64,
    )
    exp_ce = ref.talker.model.codec_embedding(codec_ids)
    act_ce = runner.run_codec_embed(codec_ids)
    checks["codec_embed"] = compare(act_ce, exp_ce, atol)

    # 3. cp_embed (all 15 groups)
    g_ids = torch.arange(15, dtype=torch.int64)[None, :]
    t_ids = torch.arange(10, 25, dtype=torch.int64)[None, :]
    exp_cpe = torch.stack([ref.talker.code_predictor.model.codec_embedding[g](t_ids[0, g]) for g in range(15)])[
        None, :, :
    ]
    act_cpe = runner.run_cp_embed(g_ids, t_ids)
    checks["cp_embed"] = compare(act_cpe, exp_cpe, atol)

    # 4. talker prefill + cached decode step using a real CustomVoice prompt
    tts_special = runner.run_text_embed(
        torch.tensor([[st["tts_bos_token_id"], st["tts_eos_token_id"], st["tts_pad_token_id"]]], dtype=torch.int64)
    )
    tts_bos, tts_eos, tts_pad = tts_special[0, 0], tts_special[0, 1], tts_special[0, 2]
    role_ids = [st["im_start_token_id"], *runner.tokenizer.encode("assistant\n", add_special_tokens=False)]
    role_e = runner.run_text_embed(torch.tensor([role_ids], dtype=torch.int64))[0]
    sample_ids = runner.tokenizer.encode("Hello world!", add_special_tokens=False)
    sample_e = runner.run_text_embed(torch.tensor([sample_ids], dtype=torch.int64))[0]
    n_pad = codec_ids.shape[1] - 2
    prefix_e = torch.cat([tts_pad[None].expand(n_pad, -1), tts_bos[None]], dim=0) + act_ce[0, :-1]
    prefill_embeds = torch.cat([role_e, prefix_e, (sample_e[0] + act_ce[0, -1])[None]], dim=0)[None]
    seq = prefill_embeds.shape[1]

    pos3 = torch.arange(seq, dtype=torch.int64).view(1, 1, seq).expand(3, 1, seq).contiguous()
    attn_mask = torch.ones(1, seq, dtype=torch.int64)
    ref_out = ref.talker.model(
        inputs_embeds=prefill_embeds, position_ids=pos3, attention_mask=attn_mask, use_cache=True, return_dict=True
    )
    exp_prefill_hidden = ref_out.last_hidden_state[:, -1, :]
    exp_prefill_logits = ref.talker.codec_head(exp_prefill_hidden)
    act_prefill_logits, act_prefill_hidden, _ = runner.talker_prefill_run(prefill_embeds)
    checks["talker_prefill_logits"] = compare(act_prefill_logits, exp_prefill_logits, atol)
    checks["talker_prefill_hidden"] = compare(act_prefill_hidden, exp_prefill_hidden, atol)
    checks["talker_prefill_argmax_match"] = {
        "passed": int(act_prefill_logits.argmax(-1)) == int(exp_prefill_logits.argmax(-1))
    }

    # 5. code_predictor: prefill (g=0) + 14 decode steps (g=1..14) on real Talker output
    code0 = int(exp_prefill_logits.argmax(-1))
    code0_e = runner.run_codec_embed(torch.tensor([[code0]], dtype=torch.int64))[0, 0]
    cp_mod = ref.talker.code_predictor
    cp_cap = meta["cp_cache_capacity"]
    cp_in0 = torch.stack([exp_prefill_hidden[0], code0_e], dim=0)[None]
    ref_cp0 = cp_mod.model(inputs_embeds=cp_mod.small_to_mtp_projection(cp_in0), use_cache=True, return_dict=True)
    exp_cp0 = cp_mod.lm_head[0](ref_cp0.last_hidden_state[:, -1, :])

    runner.clear_cp_kv()
    act_cp0 = runner.cp_prefill.run(cp_in0, torch.tensor([[0, 1]]), runner.make_bias(0, 2, cp_cap), 1, 0)[0]
    c0 = compare(act_cp0, exp_cp0, atol)
    cp_max_err = c0["max_abs_error"]
    cp_all_passed = c0["passed"]
    cp_argmax_all = int(act_cp0.argmax(-1)) == int(exp_cp0.argmax(-1))
    ref_cp_kv = ref_cp0.past_key_values
    tok = int(exp_cp0.argmax(-1))
    frame_embed = code0_e.clone()
    frame_codes = [code0, tok]
    for g in range(1, 15):
        e_g = runner.run_cp_embed(torch.tensor([[g - 1]], dtype=torch.int64), torch.tensor([[tok]], dtype=torch.int64))
        frame_embed = frame_embed + e_g[0, 0]
        ref_cpg = cp_mod.model(
            inputs_embeds=cp_mod.small_to_mtp_projection(e_g),
            past_key_values=ref_cp_kv,
            use_cache=True,
            return_dict=True,
        )
        ref_cp_kv = ref_cpg.past_key_values
        exp_cpg = cp_mod.lm_head[g](ref_cpg.last_hidden_state[:, -1, :])
        act_cpg = runner.cp_decode.run(e_g, torch.tensor([[g + 1]]), runner.make_bias(g + 1, 1, cp_cap), 0, g)[0]
        c = compare(act_cpg, exp_cpg, atol)
        cp_max_err = max(cp_max_err, c["max_abs_error"])
        cp_all_passed = cp_all_passed and c["passed"]
        cp_argmax_all = cp_argmax_all and (int(act_cpg.argmax(-1)) == int(exp_cpg.argmax(-1)))
        tok = int(exp_cpg.argmax(-1))
        frame_codes.append(tok)
    last_e = runner.run_cp_embed(torch.tensor([[14]], dtype=torch.int64), torch.tensor([[tok]], dtype=torch.int64))[0, 0]
    frame_embed = frame_embed + last_e
    checks["code_predictor_all_15_steps"] = {
        "passed": cp_all_passed and cp_argmax_all,
        "max_abs_error": round(cp_max_err, 6),
        "all_15_argmax_match": cp_argmax_all,
    }

    # 6. talker cached decode step using real summed frame embedding + next trailing text token
    step_embed = (frame_embed + (sample_e[1] if len(sample_e) > 1 else tts_eos))[None, None, :]
    pos3_step = torch.full((3, 1, 1), seq, dtype=torch.int64)
    attn_step = torch.ones(1, seq + 1, dtype=torch.int64)
    ref_step = ref.talker.model(
        inputs_embeds=step_embed,
        position_ids=pos3_step,
        attention_mask=attn_step,
        past_key_values=ref_out.past_key_values,
        use_cache=True,
        return_dict=True,
    )
    exp_dec_hidden = ref_step.last_hidden_state[:, -1, :]
    exp_dec_logits = ref.talker.codec_head(exp_dec_hidden)
    act_dec_logits, act_dec_hidden = runner.talker_decode_step(step_embed, seq)
    checks["talker_decode_logits"] = compare(act_dec_logits, exp_dec_logits, atol)
    checks["talker_decode_hidden"] = compare(act_dec_hidden, exp_dec_hidden, atol)
    checks["talker_decode_argmax_match"] = {
        "passed": int(act_dec_logits.argmax(-1)) == int(exp_dec_logits.argmax(-1))
    }

    # 7. vocoder on repeated real frame codes vs eager PyTorch decoder at native vocoder_dtype
    ref_tok = Qwen3TTSTokenizerV2Model.from_pretrained(
        ckpt_dir / "speech_tokenizer",
        dtype=DTYPE_TO_TORCH[runner.vocoder_dtype],
        attn_implementation="eager",
    ).eval()
    codes = np.tile(np.array(frame_codes, dtype=np.int64)[None, :, None], (1, 1, 32))
    exp_wav = ref_tok.decoder(torch.from_numpy(codes)).reshape(-1)
    act_wav = torch.from_numpy(runner.decode_vocoder(codes))
    checks["vocoder_32f"] = compare(act_wav, exp_wav, vocoder_atol)

    return checks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size", choices=["0.6B", "1.7B"], default="0.6B", help="Default model size for --onnx-dir")
    parser.add_argument("--onnx-dir", type=Path, help="Exported ONNX artifact directory")
    parser.add_argument("--model", help="HF model ID or local checkpoint (defaults to export metadata)")
    parser.add_argument("--provider", choices=["cpu", "trt-rtx"], default="trt-rtx")
    parser.add_argument("--vocoder-frames", type=int, default=300)
    parser.add_argument("--no-cuda-graph", action="store_true")
    parser.add_argument(
        "--atol",
        type=float,
        default=None,
        help="Max abs error tolerance (default: 1.5 for bf16, 0.25 for fp16, 0.05 for fp32; cosine >= 0.999 always checked)",
    )
    parser.add_argument("--vocoder-atol", type=float, default=0.05)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--skip-parity", action="store_true")
    parser.add_argument("--synthesize", action="store_true", help="Run E2E synthesis benchmark and write WAV")
    parser.add_argument(
        "--text",
        default="Hello! This is a quick prototype of Qwen 3 text to speech running on ONNX Runtime.",
    )
    parser.add_argument("--instruct", default="", help="Optional style instruction (1.7B CustomVoice)")
    parser.add_argument("--speaker", default="ryan")
    parser.add_argument("--language", default="english")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cp-greedy", action="store_true")
    parser.add_argument("--streaming-prompt", action="store_true")
    parser.add_argument("--non-streaming", action="store_true")
    parser.add_argument("--warmup", action="store_true")
    parser.add_argument("--output-wav", type=Path)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    if args.onnx_dir is None:
        args.onnx_dir = Path(f"artifacts/qwen3_tts/{args.size.lower()}-customvoice-onnx-bf16")
    if args.output_wav is None:
        args.output_wav = Path(f"artifacts/qwen3_tts/out_{args.size.lower()}_opset24_bf16.wav")

    payload: dict = {"onnx_dir": str(args.onnx_dir), "provider": args.provider}
    payload["audit"] = audit_graphs(args.onnx_dir)
    print("Graph audit:", json.dumps(payload["audit"], indent=2), flush=True)

    runner = OnnxTtsRunner(
        args.onnx_dir,
        args.provider,
        threads=args.threads,
        vocoder_frames=args.vocoder_frames,
        enable_cuda_graph=not args.no_cuda_graph,
    )

    # Also probe whether dynamic vocoder compiles on strict TRT-RTX.
    if args.provider == "trt-rtx" and runner.metadata.get("vocoder_static_frames") is None:
        t0 = time.perf_counter()
        try:
            s_dyn = make_session(
                args.onnx_dir / "vocoder.onnx",
                "trt-rtx",
                ep_options={
                    "nv_profile_min_shapes": "codes:1x16x1",
                    "nv_profile_opt_shapes": "codes:1x16x64",
                    "nv_profile_max_shapes": "codes:1x16x300",
                    "enable_cuda_graph": "0",
                },
            )
            out = s_dyn.run(None, {"codes": np.zeros((1, 16, 32), dtype=np.int64)})
            payload["vocoder_dynamic_trt_probe"] = {
                "passed": True,
                "seconds": round(time.perf_counter() - t0, 2),
                "out_shape": list(out[0].shape),
            }
        except Exception as exc:
            payload["vocoder_dynamic_trt_probe"] = {
                "passed": False,
                "seconds": round(time.perf_counter() - t0, 2),
                "error": str(exc).splitlines()[0],
            }
        print("Vocoder dynamic TRT-RTX probe:", payload["vocoder_dynamic_trt_probe"], flush=True)

    if not args.skip_parity:
        atol = args.atol
        if atol is None:
            atol = {"bfloat16": 1.5, "float16": 0.25, "float32": 0.05}[runner.dtype_name]
        model_src = args.model or runner.metadata["source"]["model"]
        ckpt_dir = resolve_checkpoint(model_src, runner.metadata["source"].get("revision"), None)
        payload["parity"] = validate_parity(runner, ckpt_dir, atol, args.vocoder_atol)
        payload["parity_passed"] = all(v["passed"] for v in payload["parity"].values())

    if args.synthesize:
        non_streaming = not args.streaming_prompt
        if args.warmup:
            runner.synthesize(
                args.text,
                args.speaker,
                args.language,
                instruct=args.instruct,
                seed=args.seed,
                cp_greedy=args.cp_greedy,
                non_streaming=non_streaming,
            )
        wav, metrics = runner.synthesize(
            args.text,
            args.speaker,
            args.language,
            instruct=args.instruct,
            seed=args.seed,
            cp_greedy=args.cp_greedy,
            non_streaming=non_streaming,
        )
        args.output_wav.parent.mkdir(parents=True, exist_ok=True)
        sf.write(str(args.output_wav), wav, runner.metadata["sample_rate"])
        metrics["output_wav"] = str(args.output_wav)
        payload["synthesis"] = metrics

    print(json.dumps(payload, indent=2), flush=True)
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    if not args.skip_parity and not payload["parity_passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
