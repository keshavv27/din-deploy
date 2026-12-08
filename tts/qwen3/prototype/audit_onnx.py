# SPDX-License-Identifier: Apache-2.0
"""Audit Qwen3-TTS ONNX graphs for standard-op compliance and TensorRT-RTX EP compatibility."""

from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort


def register_trt_rtx():
    import onnxruntime_ep_nv_tensorrt_rtx as ep

    ep_name = ep.get_ep_name()
    ort.register_execution_provider_library(ep_name, ep.get_library_path())
    devices = [d for d in ort.get_ep_devices() if d.ep_name == ep_name]
    if not devices:
        raise RuntimeError("TensorRT-RTX EP registered, but no GPU device was discovered")
    return ep_name, devices


def inspect_graph(path: Path) -> dict:
    model = onnx.load(str(path), load_external_data=False)
    opsets = [(o.domain or "ai.onnx", o.version) for o in model.opset_import]
    domains = dict(Counter(n.domain or "ai.onnx" for n in model.graph.node))
    ops = sorted({n.op_type for n in model.graph.node})
    non_standard_domains = [d for d in domains if d != "ai.onnx"]

    def fmt_vi(vi):
        dims = [d.dim_param or d.dim_value for d in vi.type.tensor_type.shape.dim]
        return {
            "name": vi.name,
            "dtype": onnx.TensorProto.DataType.Name(vi.type.tensor_type.elem_type),
            "shape": dims,
        }

    return {
        "file": path.name,
        "opsets": opsets,
        "domains": domains,
        "standard_ops_only": len(non_standard_domains) == 0,
        "node_count": len(model.graph.node),
        "unique_op_count": len(ops),
        "ops": ops,
        "inputs": [fmt_vi(i) for i in model.graph.input],
        "outputs": [fmt_vi(o) for o in model.graph.output],
    }


def benchmark_trt_rtx(
    path: Path,
    devices,
    ep_options: dict[str, str],
    feed: dict[str, np.ndarray],
    *,
    strict: bool = True,
    opt_level: ort.GraphOptimizationLevel = ort.GraphOptimizationLevel.ORT_DISABLE_ALL,
    iters: int = 5,
) -> dict:
    opts = ort.SessionOptions()
    opts.graph_optimization_level = opt_level
    if strict:
        opts.add_session_config_entry("session.disable_cpu_ep_fallback", "1")
    opts.add_provider_for_devices(devices, ep_options)
    t0 = time.perf_counter()
    try:
        sess = ort.InferenceSession(str(path), opts)
        t_compile = time.perf_counter() - t0
        t1 = time.perf_counter()
        out = sess.run(None, feed)
        t_first = (time.perf_counter() - t1) * 1000.0
        runs_ms = []
        for _ in range(iters):
            ts = time.perf_counter()
            out = sess.run(None, feed)
            runs_ms.append((time.perf_counter() - ts) * 1000.0)
        return {
            "passed": True,
            "compile_seconds": round(t_compile, 3),
            "first_run_ms": round(t_first, 2),
            "median_ms": round(float(np.median(runs_ms)), 2),
            "output0_shape": list(out[0].shape),
            "output0_dtype": str(out[0].dtype),
        }
    except Exception as exc:
        return {
            "passed": False,
            "elapsed_seconds": round(time.perf_counter() - t0, 3),
            "error": str(exc).splitlines()[0],
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model-dir",
        type=Path,
        default=Path("artifacts/qwen3_tts/elbruno-0.6b-customvoice"),
        help="Directory containing Qwen3-TTS ONNX files",
    )
    parser.add_argument("--skip-trt", action="store_true", help="Only inspect ONNX metadata without running TRT-RTX")
    parser.add_argument("--report", type=Path, help="Optional JSON report path")
    args = parser.parse_args()

    onnx_files = sorted(args.model_dir.glob("*.onnx"))
    if not onnx_files:
        raise FileNotFoundError(f"No .onnx files found under {args.model_dir}")

    report = {"model_dir": str(args.model_dir), "graphs": {}}
    for path in onnx_files:
        info = inspect_graph(path)
        report["graphs"][path.name] = info
        print(
            f"{path.name}: opsets={info['opsets']}, nodes={info['node_count']}, "
            f"standard_only={info['standard_ops_only']}, inputs={len(info['inputs'])}, outputs={len(info['outputs'])}"
        )

    if not args.skip_trt:
        ep_name, devices = register_trt_rtx()
        report["ep"] = ep_name
        cache_dir = args.model_dir.parent / "trt_audit_cache"
        cache_dir.mkdir(parents=True, exist_ok=True)

        probes = {
            "talker_prefill.onnx": (
                {
                    "nv_profile_min_shapes": "inputs_embeds:1x4x1024,attention_mask:1x4,position_ids:3x1x4",
                    "nv_profile_opt_shapes": "inputs_embeds:1x32x1024,attention_mask:1x32,position_ids:3x1x32",
                    "nv_profile_max_shapes": "inputs_embeds:1x256x1024,attention_mask:1x256,position_ids:3x1x256",
                    "enable_cuda_graph": "0",
                },
                {
                    "inputs_embeds": np.random.randn(1, 16, 1024).astype(np.float32),
                    "attention_mask": np.ones((1, 16), dtype=np.int64),
                    "position_ids": np.broadcast_to(np.arange(16, dtype=np.int64)[None, None, :], (3, 1, 16)).copy(),
                },
            ),
            "talker_decode.onnx": (
                {
                    "nv_profile_min_shapes": "inputs_embeds:1x1x1024,attention_mask:1x2,position_ids:3x1x1,past_keys:28x1x8x1x128,past_values:28x1x8x1x128",
                    "nv_profile_opt_shapes": "inputs_embeds:1x1x1024,attention_mask:1x129,position_ids:3x1x1,past_keys:28x1x8x128x128,past_values:28x1x8x128x128",
                    "nv_profile_max_shapes": "inputs_embeds:1x1x1024,attention_mask:1x513,position_ids:3x1x1,past_keys:28x1x8x512x128,past_values:28x1x8x512x128",
                    "enable_cuda_graph": "0",
                },
                {
                    "inputs_embeds": np.random.randn(1, 1, 1024).astype(np.float32),
                    "attention_mask": np.ones((1, 17), dtype=np.int64),
                    "position_ids": np.full((3, 1, 1), 16, dtype=np.int64),
                    "past_keys": np.random.randn(28, 1, 8, 16, 128).astype(np.float32),
                    "past_values": np.random.randn(28, 1, 8, 16, 128).astype(np.float32),
                },
            ),
            "code_predictor.onnx": (
                {
                    "nv_profile_min_shapes": "inputs_embeds:1x1x1024,generation_steps:1,past_keys:5x1x8x0x128,past_values:5x1x8x0x128",
                    "nv_profile_opt_shapes": "inputs_embeds:1x1x1024,generation_steps:1,past_keys:5x1x8x8x128,past_values:5x1x8x8x128",
                    "nv_profile_max_shapes": "inputs_embeds:1x2x1024,generation_steps:1,past_keys:5x1x8x16x128,past_values:5x1x8x16x128",
                    "enable_cuda_graph": "0",
                },
                {
                    "inputs_embeds": np.random.randn(1, 2, 1024).astype(np.float32),
                    "generation_steps": np.array([0], dtype=np.int64),
                    "past_keys": np.zeros((5, 1, 8, 0, 128), dtype=np.float32),
                    "past_values": np.zeros((5, 1, 8, 0, 128), dtype=np.float32),
                },
            ),
            "vocoder.onnx": (
                {
                    "nv_profile_min_shapes": "codes:1x16x64",
                    "nv_profile_opt_shapes": "codes:1x16x64",
                    "nv_profile_max_shapes": "codes:1x16x64",
                    "enable_cuda_graph": "1",
                },
                {"codes": np.random.randint(0, 2048, (1, 16, 64), dtype=np.int64)},
            ),
        }

        report["trt_rtx_strict"] = {}
        for name, (ep_opts, feed) in probes.items():
            path = args.model_dir / name
            if not path.exists():
                continue
            opts = {**ep_opts, "nv_runtime_cache_path": str(cache_dir / path.stem)}
            res = benchmark_trt_rtx(path, devices, opts, feed, strict=True)
            report["trt_rtx_strict"][name] = res
            print(f"  TRT-RTX strict {name}: {res}")

    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"Saved report to {args.report}")


if __name__ == "__main__":
    main()
