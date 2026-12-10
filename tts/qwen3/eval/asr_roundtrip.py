# SPDX-License-Identifier: Apache-2.0
"""ASR round-trip intelligibility and pause-structure evaluation for Qwen3-TTS.

Compares our C++ din_tts_qwen3_cli (both non-streaming and dual-track streaming modes)
against upstream PyTorch Qwen3TTSForConditionalGeneration using an independent Whisper
ASR recognizer (default: openai/whisper-small), reporting WER, CER, pause statistics,
speaking rate, and runaway/EOS rates.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf
import torch
from transformers import AutoTokenizer, WhisperForConditionalGeneration, WhisperProcessor

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "model_export"))
from export_qwen3_tts import import_qwen_tts_12hz, resolve_checkpoint  # noqa: E402


@dataclass(frozen=True)
class EvalPrompt:
    prompt_id: str
    text: str
    speaker: str = "ryan"
    language: str = "english"
    category: str = "general"


DEFAULT_PROMPTS: tuple[EvalPrompt, ...] = (
    EvalPrompt(
        "clean_short",
        "Hello! This is Qwen 3 text to speech running locally.",
        speaker="ryan",
        language="english",
        category="baseline",
    ),
    EvalPrompt(
        "pauses_clauses",
        "First, check the configuration. Next, wait a moment, then start the engine; finally, verify the output.",
        speaker="ryan",
        language="english",
        category="pauses",
    ),
    EvalPrompt(
        "pauses_question",
        "Wait, did you hear that? Let me pause for a second, and say it again clearly.",
        speaker="serena",
        language="english",
        category="pauses",
    ),
    EvalPrompt(
        "word_ctx_a",
        "Our benchmark shows that this reliable synthesis architecture works well.",
        speaker="ryan",
        language="english",
        category="word_consistency",
    ),
    EvalPrompt(
        "word_ctx_b",
        "This reliable synthesis architecture performs well in every benchmark we ran.",
        speaker="ryan",
        language="english",
        category="word_consistency",
    ),
    EvalPrompt(
        "numbers_contractions",
        "Don't worry, it's running at 24 kilohertz with 16 codebooks and 9 preset voices.",
        speaker="serena",
        language="english",
        category="numbers",
    ),
)

_NORM_RE = re.compile(r"[^\w\s']", re.UNICODE)


def normalize_text(text: str) -> str:
    text = text.lower().replace("-", " ").replace("—", " ").replace("–", " ")
    text = text.replace("\u2019", "'").replace("\u2018", "'")
    text = _NORM_RE.sub(" ", text)
    return " ".join(text.split())


def edit_distance(ref: list[str], hyp: list[str]) -> int:
    n, m = len(ref), len(hyp)
    dp = list(range(m + 1))
    for i in range(1, n + 1):
        prev = dp[0]
        dp[0] = i
        for j in range(1, m + 1):
            cur = dp[j]
            cost = 0 if ref[i - 1] == hyp[j - 1] else 1
            dp[j] = min(dp[j] + 1, dp[j - 1] + 1, prev + cost)
            prev = cur
    return dp[m]


def compute_wer_cer(reference: str, hypothesis: str) -> dict:
    ref_n = normalize_text(reference)
    hyp_n = normalize_text(hypothesis)
    ref_w = ref_n.split()
    hyp_w = hyp_n.split()
    wer = edit_distance(ref_w, hyp_w) / max(len(ref_w), 1)
    ref_c = list(ref_n.replace(" ", ""))
    hyp_c = list(hyp_n.replace(" ", ""))
    cer = edit_distance(ref_c, hyp_c) / max(len(ref_c), 1)
    return {
        "ref_norm": ref_n,
        "hyp_norm": hyp_n,
        "wer": round(wer, 4),
        "cer": round(cer, 4),
        "ref_words": len(ref_w),
        "hyp_words": len(hyp_w),
    }


def analyze_pauses(wav: np.ndarray, sr: int, min_pause_ms: float = 150.0, db_below_peak: float = 35.0) -> dict:
    """Measure leading/trailing silence and internal pauses (>= min_pause_ms) via 10 ms RMS energy."""
    if wav.size == 0:
        return {
            "duration_s": 0.0,
            "leading_silence_ms": 0.0,
            "trailing_silence_ms": 0.0,
            "internal_pause_count": 0,
            "internal_pauses_ms": [],
            "max_internal_pause_ms": 0.0,
            "silence_ratio": 1.0,
        }
    hop = max(1, int(sr * 0.01))  # 10 ms frames
    win = max(hop, int(sr * 0.025))  # 25 ms window
    n_frames = max(1, (len(wav) - win) // hop + 1)
    rms = np.empty(n_frames, dtype=np.float32)
    for i in range(n_frames):
        seg = wav[i * hop : i * hop + win]
        rms[i] = float(np.sqrt(np.mean(seg * seg) + 1e-12))

    peak_rms = float(np.max(rms))
    thresh = peak_rms * (10.0 ** (-db_below_peak / 20.0))
    silent = rms < max(thresh, 1e-4)

    voiced = np.flatnonzero(~silent)
    if voiced.size == 0:
        dur = len(wav) / sr
        return {
            "duration_s": round(dur, 3),
            "leading_silence_ms": round(dur * 1000.0, 1),
            "trailing_silence_ms": 0.0,
            "internal_pause_count": 0,
            "internal_pauses_ms": [],
            "max_internal_pause_ms": 0.0,
            "silence_ratio": 1.0,
        }

    first_v, last_v = int(voiced[0]), int(voiced[-1])
    leading_ms = first_v * 10.0
    trailing_ms = (n_frames - 1 - last_v) * 10.0

    internal_pauses: list[float] = []
    run = 0
    for idx in range(first_v, last_v + 1):
        if silent[idx]:
            run += 1
        else:
            if run * 10.0 >= min_pause_ms:
                internal_pauses.append(round(run * 10.0, 1))
            run = 0

    return {
        "duration_s": round(len(wav) / sr, 3),
        "leading_silence_ms": round(leading_ms, 1),
        "trailing_silence_ms": round(trailing_ms, 1),
        "internal_pause_count": len(internal_pauses),
        "internal_pauses_ms": internal_pauses,
        "max_internal_pause_ms": max(internal_pauses) if internal_pauses else 0.0,
        "silence_ratio": round(float(np.mean(silent)), 3),
    }


class WhisperTranscriber:
    def __init__(self, model_id: str, download_dir: Path | None = None):
        local = Path(model_id)
        if not local.is_dir():
            from huggingface_hub import snapshot_download

            target = download_dir or Path("artifacts/qwen3_tts/hf_checkpoints") / model_id.replace("/", "--")
            local = Path(snapshot_download(model_id, local_dir=str(target)))
        self.processor = WhisperProcessor.from_pretrained(local)
        self.model = WhisperForConditionalGeneration.from_pretrained(local, dtype=torch.float32).eval()

    @torch.inference_mode()
    def transcribe(self, wav_path: Path, language: str = "english") -> str:
        audio, sr = sf.read(str(wav_path), dtype="float32")
        if audio.ndim > 1:
            audio = audio.mean(axis=1)
        if sr != 16000:
            audio = librosa.resample(audio, orig_sr=sr, target_sr=16000)
        inputs = self.processor(audio, sampling_rate=16000, return_tensors="pt")
        lang = None if language.lower() == "auto" else language.lower()
        forced_ids = self.processor.get_decoder_prompt_ids(language=lang, task="transcribe") if lang else None
        gen_ids = self.model.generate(
            inputs.input_features,
            forced_decoder_ids=forced_ids,
            do_sample=False,
            max_new_tokens=224,
        )
        return self.processor.batch_decode(gen_ids, skip_special_tokens=True)[0].strip()


class PyTorchTtsReference:
    def __init__(self, model_id_or_path: str):
        Qwen3TTSForConditionalGeneration, _, Qwen3TTSTokenizerV2Model, *_ = import_qwen_tts_12hz()
        ckpt_dir = resolve_checkpoint(model_id_or_path, None, None)
        self.model = Qwen3TTSForConditionalGeneration.from_pretrained(
            ckpt_dir, dtype="auto", attn_implementation="sdpa"
        ).eval()
        self.speech_tok = Qwen3TTSTokenizerV2Model.from_pretrained(
            ckpt_dir / "speech_tokenizer", dtype=torch.float32, attn_implementation="eager"
        ).eval()
        self.tokenizer = AutoTokenizer.from_pretrained(ckpt_dir)

    @torch.inference_mode()
    def synthesize(
        self,
        prompt: EvalPrompt,
        out_wav: Path,
        *,
        seed: int,
        non_streaming_mode: bool,
        temperature: float,
        top_k: int,
        top_p: float,
        repetition_penalty: float,
        cp_greedy: bool,
        max_new_tokens: int,
    ) -> dict:
        torch.manual_seed(seed)
        chat = f"<|im_start|>assistant\n{prompt.text}<|im_end|>\n<|im_start|>assistant\n"
        input_ids = self.tokenizer(chat, return_tensors="pt")["input_ids"]
        t0 = time.perf_counter()
        codes_list, _ = self.model.generate(
            input_ids=[input_ids],
            languages=[prompt.language],
            speakers=[prompt.speaker],
            non_streaming_mode=non_streaming_mode,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            repetition_penalty=repetition_penalty,
            subtalker_dosample=not cp_greedy,
            subtalker_temperature=temperature,
            subtalker_top_k=top_k,
            subtalker_top_p=top_p,
        )
        codes = codes_list[0].transpose(0, 1).unsqueeze(0).long()  # [1, 16, T]
        wav = self.speech_tok.decoder.chunked_decode(codes).squeeze().float().cpu().numpy()
        elapsed = time.perf_counter() - t0
        out_wav.parent.mkdir(parents=True, exist_ok=True)
        sf.write(str(out_wav), wav, 24000, subtype="PCM_16")
        n_frames = int(codes.shape[2])
        return {
            "frames_generated": n_frames,
            "reached_eos": n_frames < max_new_tokens,
            "synth_seconds": round(elapsed, 3),
        }


def run_cpp_cli(
    cli_path: Path,
    model_dir: Path,
    ep_cache: Path,
    ep_context: Path,
    prompt: EvalPrompt,
    out_wav: Path,
    *,
    provider: str,
    seed: int,
    non_streaming_mode: bool,
    temperature: float,
    top_k: int,
    top_p: float,
    repetition_penalty: float,
    cp_greedy: bool,
    max_new_tokens: int,
) -> dict:
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        str(cli_path),
        "--text",
        prompt.text,
        "--speaker",
        prompt.speaker,
        "--lang-id",
        prompt.language,
        "--provider",
        provider,
        "--model-dir",
        str(model_dir),
        "--ep-cache",
        str(ep_cache),
        "--ep-context-dir",
        str(ep_context),
        "--output",
        str(out_wav),
        "--seed",
        str(seed),
        "--temperature",
        str(temperature),
        "--top-k",
        str(top_k),
        "--top-p",
        str(top_p),
        "--repetition-penalty",
        str(repetition_penalty),
        "--cp-temperature",
        str(temperature),
        "--cp-top-k",
        str(top_k),
        "--cp-top-p",
        str(top_p),
        "--max-new-tokens",
        str(max_new_tokens),
    ]
    if non_streaming_mode:
        cmd.append("--non-streaming")
    else:
        cmd.append("--streaming-prompt")
    if cp_greedy:
        cmd.append("--cp-greedy")
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode not in (0, 1) or not proc.stdout.strip():
        raise RuntimeError(f"CLI failed (rc={proc.returncode}): {proc.stderr}")
    data = json.loads(proc.stdout)
    return {
        "frames_generated": int(data["frames_generated"]),
        "reached_eos": bool(data["reached_eos"]),
        "synth_seconds": round(float(data["total_seconds"]), 3),
        "rtf": round(float(data["rtf"]), 4),
    }


def summarize_mode(cases: list[dict]) -> dict:
    wers = [c["asr"]["wer"] for c in cases]
    cers = [c["asr"]["cer"] for c in cases]
    eos_rate = sum(1 for c in cases if c["tts"]["reached_eos"]) / max(len(cases), 1)
    wps = [c["words_per_second"] for c in cases if c["words_per_second"] > 0]
    pauses = [c["pauses"]["internal_pause_count"] for c in cases]
    max_p = [c["pauses"]["max_internal_pause_ms"] for c in cases]
    return {
        "clips": len(cases),
        "mean_wer": round(float(np.mean(wers)), 4),
        "median_wer": round(float(np.median(wers)), 4),
        "zero_wer_clips": sum(1 for w in wers if w == 0.0),
        "mean_cer": round(float(np.mean(cers)), 4),
        "eos_rate": round(eos_rate, 3),
        "mean_wps": round(float(np.mean(wps)), 2) if wps else 0.0,
        "mean_internal_pauses": round(float(np.mean(pauses)), 2),
        "mean_max_pause_ms": round(float(np.mean(max_p)), 1),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--modes",
        nargs="+",
        choices=["cpp_nonstream", "cpp_stream", "pytorch_nonstream", "pytorch_stream"],
        default=["cpp_nonstream", "cpp_stream", "pytorch_nonstream", "pytorch_stream"],
        help="Synthesis backends/modes to compare",
    )
    parser.add_argument("--size", choices=["0.6B", "1.7B"], default="0.6B", help="Default model size for paths")
    parser.add_argument("--asr-model", default="openai/whisper-small", help="Whisper HF ID or local path")
    parser.add_argument("--tts-model", help="PyTorch TTS checkpoint (defaults from --size)")
    parser.add_argument(
        "--cpp-cli",
        type=Path,
        default=Path("out/build/windows-x64/bin/Release/din_tts_qwen3_cli.exe"),
    )
    parser.add_argument("--onnx-dir", type=Path, help="Exported ONNX artifact directory (defaults from --size)")
    parser.add_argument("--provider", choices=["trt-rtx", "cpu"], default="trt-rtx")
    parser.add_argument("--ep-cache", type=Path, default=Path("artifacts/qwen3_tts/cpp_rt_cache"))
    parser.add_argument("--ep-context-dir", type=Path, default=Path("artifacts/qwen3_tts/cpp_ep_context"))
    parser.add_argument("--out-dir", type=Path, help="Output eval directory (defaults from --size)")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43])
    parser.add_argument("--temperature", type=float, default=0.9)
    parser.add_argument("--top-k", type=int, default=50)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--repetition-penalty", type=float, default=1.05)
    parser.add_argument("--cp-greedy", action="store_true")
    parser.add_argument("--max-new-tokens", type=int, default=300)
    parser.add_argument("--prompts-file", type=Path, help="Optional JSON list of {prompt_id,text,speaker,language}")
    parser.add_argument("--transcribe-wavs", type=Path, nargs="+", help="Transcribe existing WAV files and exit")
    parser.add_argument("--report", type=Path, help="Output JSON report path (defaults under --out-dir)")
    args = parser.parse_args()

    size_tag = args.size.lower()
    if args.tts_model is None:
        local_ckpt = Path(f"artifacts/qwen3_tts/hf-{size_tag}-customvoice")
        args.tts_model = str(local_ckpt) if local_ckpt.is_dir() else f"Qwen/Qwen3-TTS-12Hz-{args.size}-CustomVoice"
    if args.onnx_dir is None:
        args.onnx_dir = Path(f"artifacts/qwen3_tts/{size_tag}-customvoice-onnx-bf16")
    if args.out_dir is None:
        args.out_dir = Path(f"artifacts/qwen3_tts/eval_{size_tag}")
    if args.report is None:
        args.report = args.out_dir / "asr_roundtrip_report.json"

    print(f"Loading ASR verifier: {args.asr_model}", flush=True)
    asr = WhisperTranscriber(args.asr_model)

    if args.transcribe_wavs:
        for wp in args.transcribe_wavs:
            wav, sr = sf.read(str(wp), dtype="float32")
            txt = asr.transcribe(wp)
            pinfo = analyze_pauses(wav if wav.ndim == 1 else wav.mean(axis=1), sr)
            print(json.dumps({"wav": str(wp), "transcript": txt, "pauses": pinfo}, indent=2))
        return

    if args.prompts_file:
        raw = json.loads(args.prompts_file.read_text(encoding="utf-8"))
        prompts = [EvalPrompt(**item) for item in raw]
    else:
        prompts = list(DEFAULT_PROMPTS)

    pt_ref = None
    if any(m.startswith("pytorch_") for m in args.modes):
        print(f"Loading PyTorch TTS reference: {args.tts_model}", flush=True)
        pt_ref = PyTorchTtsReference(args.tts_model)

    results_by_mode: dict[str, list[dict]] = {}
    for mode in args.modes:
        non_streaming = mode.endswith("_nonstream")
        is_pytorch = mode.startswith("pytorch_")
        mode_cases: list[dict] = []
        print(f"\n=== Running mode: {mode} (non_streaming={non_streaming}) ===", flush=True)
        for prompt in prompts:
            for seed in args.seeds:
                wav_path = args.out_dir / mode / f"{prompt.prompt_id}_s{seed}.wav"
                if is_pytorch:
                    assert pt_ref is not None
                    tts_info = pt_ref.synthesize(
                        prompt,
                        wav_path,
                        seed=seed,
                        non_streaming_mode=non_streaming,
                        temperature=args.temperature,
                        top_k=args.top_k,
                        top_p=args.top_p,
                        repetition_penalty=args.repetition_penalty,
                        cp_greedy=args.cp_greedy,
                        max_new_tokens=args.max_new_tokens,
                    )
                else:
                    tts_info = run_cpp_cli(
                        args.cpp_cli,
                        args.onnx_dir,
                        args.ep_cache,
                        args.ep_context_dir,
                        prompt,
                        wav_path,
                        provider=args.provider,
                        seed=seed,
                        non_streaming_mode=non_streaming,
                        temperature=args.temperature,
                        top_k=args.top_k,
                        top_p=args.top_p,
                        repetition_penalty=args.repetition_penalty,
                        cp_greedy=args.cp_greedy,
                        max_new_tokens=args.max_new_tokens,
                    )

                wav, sr = sf.read(str(wav_path), dtype="float32")
                if wav.ndim > 1:
                    wav = wav.mean(axis=1)
                hyp = asr.transcribe(wav_path, language=prompt.language)
                asr_metrics = compute_wer_cer(prompt.text, hyp)
                pause_metrics = analyze_pauses(wav, sr)
                dur = pause_metrics["duration_s"]
                wps = round(asr_metrics["ref_words"] / dur, 2) if dur > 0 else 0.0
                case = {
                    "prompt_id": prompt.prompt_id,
                    "category": prompt.category,
                    "speaker": prompt.speaker,
                    "language": prompt.language,
                    "seed": seed,
                    "wav": str(wav_path),
                    "reference_text": prompt.text,
                    "asr_transcript": hyp,
                    "asr": asr_metrics,
                    "pauses": pause_metrics,
                    "words_per_second": wps,
                    "tts": tts_info,
                }
                mode_cases.append(case)
                print(
                    f"  [{prompt.prompt_id:20s} s={seed}] WER={asr_metrics['wer']*100:5.1f}% "
                    f"dur={dur:4.2f}s wps={wps:4.2f} pauses={pause_metrics['internal_pauses_ms']} | hyp={hyp!r}",
                    flush=True,
                )
        results_by_mode[mode] = mode_cases

    summary = {mode: summarize_mode(cases) for mode, cases in results_by_mode.items()}
    payload = {
        "asr_model": args.asr_model,
        "tts_model": args.tts_model,
        "provider": args.provider,
        "seeds": args.seeds,
        "sampling": {
            "temperature": args.temperature,
            "top_k": args.top_k,
            "top_p": args.top_p,
            "repetition_penalty": args.repetition_penalty,
            "cp_greedy": args.cp_greedy,
        },
        "summary": summary,
        "cases": results_by_mode,
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n=== Summary ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)
    print(f"Saved full report to {args.report}", flush=True)


if __name__ == "__main__":
    main()
