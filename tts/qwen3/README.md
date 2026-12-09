# Qwen3-TTS

ONNX Runtime text-to-speech inference on CPU or NVIDIA TensorRT RTX, exporting standard opset-24 ONNX graphs.

## Supported models

| Model | Hugging Face ID | Mode |
| --- | --- | --- |
| Qwen3-TTS 0.6B CustomVoice | `Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice` | 9 preset speakers, 10 languages, 24 kHz mono output |

Default export precision matches upstream checkpoints: **BF16** for Talker, Code Predictor, and embedding graphs, and **FP32** for the 12Hz speech tokenizer decoder (vocoder). Use `--dtype fp32` for CPU EP inference.

## Export and validate

Run commands from the repository root; install the export dependencies first:

```bash
pip install -r tts/qwen3/requirements.txt
pip install --no-deps qwen-tts==0.1.1
python tts/qwen3/model_export/export_qwen3_tts.py --output artifacts/qwen3_tts/0.6b-customvoice-onnx-bf16
```

Use `--dtype fp32` (with a separate output directory) for CPU inference, or `--cache-capacity` to change the Talker KV cache length (default `2048` tokens ≈ 160 s at 12.5 Hz).

Validate numerical parity against PyTorch and run an end-to-end synthesis benchmark:

```bash
python tts/qwen3/model_export/validate_qwen3_tts.py --onnx-dir artifacts/qwen3_tts/0.6b-customvoice-onnx-bf16 --provider trt-rtx --synthesize --warmup
```

## Build and run

Follow the [repository build setup](../../README.md). Replace `<build>` and `<build/bin>` with your build and executable directories; append `.exe` on Windows.

```text
cmake --build <build> --config Release --target din_tts_qwen3_cli
<build/bin>/din_tts_qwen3_cli --text "Hello! This is Qwen 3 text to speech." --speaker ryan --lang-id english --model-dir artifacts/qwen3_tts/0.6b-customvoice-onnx-bf16 --output out.wav
```

Accepted `--provider` values are `trt-rtx` (default) and `cpu`. Use `--speaker` (`ryan`, `serena`, `vivian`, `aiden`, `eric`, `dylan`, `uncle_fu`, `ono_anna`, `sohee`), `--lang-id` (`english`, `chinese`, `japanese`, `korean`, `german`, `french`, `russian`, `portuguese`, `spanish`, `italian`, or `auto`), `--seed`, `--temperature`, `--top-k`, `--top-p`, `--repetition-penalty`, and `--streaming-prompt` (default is non-streaming full-text prefill, matching upstream `generate_custom_voice`).

To evaluate round-trip intelligibility (WER/CER) and pause structure against upstream PyTorch using Whisper:

```bash
python tts/qwen3/eval/asr_roundtrip.py --modes cpp_nonstream pytorch_nonstream --seeds 42 43
```

See [EXPERIMENTS.md](EXPERIMENTS.md) for export rationale, TRT-RTX compatibility notes, and benchmark history.
