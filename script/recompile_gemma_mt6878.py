#!/usr/bin/env python3
"""
Recompile Gemma-4-E2B-Uncensored slim TFLite model for MediaTek MT6878 (Motorola Edge 2025)
using LiteRT AOT tools.

Workflow:
  1. Optionally convert INT2 weight tensors -> INT8 (MediaTek AOT plugin does not support INT2)
  2. Run aot_compile with SocModel.MT6878 target (MLIR transforms + MediaTek compiler plugin)
  3. Write compiled artifacts to output_dir

Prerequisites (host):
  pip install ai-edge-litert ai-edge-litert-sdk-mediatek
  LD_LIBRARY_PATH must include the SDK host lib dir (libc++.so.1 for libneuron_adapter.so)
  Working directory must contain third_party/neuro_pilot/v8_latest/host/lib/libneuron_adapter.so
    (symlink to the SDK's host lib) so the plugin's Bazel-relative dlopen path resolves.
"""

from __future__ import annotations

import argparse
import importlib.util
import os
import shutil
import subprocess
import sys
from pathlib import Path

# LiteRT AOT imports (verified at import time)
from ai_edge_litert.aot.aot_compile import aot_compile
from ai_edge_litert.aot.vendors.mediatek.target import SocModel, Target

# INT2 -> INT8 conversion (MediaTek plugin does not support INT2 weights)
INT2_CONVERTER = Path(__file__).resolve().parent.parent / "script" / "convert_int2_to_int8.py"


def ensure_int8_model(model_path: Path, force: bool = False) -> Path:
    """
    If the model contains INT2 weight tensors, convert them to INT8 and return
    the path to the converted model. Otherwise return the original path.
    """
    import ai_edge_litert.litert_model.litert_model as lm

    m = lm.Model.load_from_file(str(model_path))
    has_int2 = False
    for si in range(len(m.subgraphs)):
        sg = m.subgraph(si)
        for t in sg.tensors:
            if t.element_type == lm.ElementType.INT2 and t.weights_bytes:
                has_int2 = True
                break
        if has_int2:
            break

    if not has_int2 and not force:
        print(f"[INFO] No INT2 tensors found in {model_path.name}; skipping conversion")
        return model_path

    converted = model_path.with_suffix(".int8.tflite")
    if converted.exists() and not force:
        print(f"[INFO] Using existing INT8-converted model: {converted}")
        return converted

    print(f"[INFO] Converting INT2 tensors -> INT8: {model_path.name} -> {converted.name}")
    total = 0
    for si in range(len(m.subgraphs)):
        sg = m.subgraph(si)
        targets = [t for t in sg.tensors if t.element_type == lm.ElementType.INT2 and t.weights_bytes]
        for t in targets:
            import numpy as np
            packed = np.frombuffer(t.weights_bytes, dtype=np.uint8)
            u = packed.reshape(-1, 4)
            vals = np.stack([u & 3, (u >> 2) & 3, (u >> 4) & 3, (u >> 6) & 3], axis=1).reshape(-1).astype(np.int8).reshape(t.shape)
            name = (t.name or f"int2_{t.index}") + "_int8"
            new = sg.add_tensor(
                shape=list(t.shape), element_type=lm.ElementType.INT8,
                name=name, quantization=t.quantization, weights=vals,
            )
            sg.replace_all_uses(t, new)
            sg.remove_tensor(t)
            total += 1
    data = m.serialize()
    converted.write_bytes(data)
    print(f"[INFO] Converted {total} INT2 tensors to INT8; wrote {converted} ({len(data)} bytes)")
    return converted


def fix_model_io(model_path: Path) -> Path:
    import ai_edge_litert.litert_model.litert_model as lm

    m = lm.Model.load_from_file(str(model_path))
    sg = m.subgraph(0)

    if sg.inputs or sg.outputs:
        print(f"[INFO] Model already has inputs={len(sg.inputs)} outputs={len(sg.outputs)}; skipping I/O fix")
        return model_path

    VOCAB_SIZE = 256000
    inp = sg.add_tensor(shape=[1, 1], element_type=lm.ElementType.INT32, name="input_tokens")
    out = sg.add_tensor(shape=[1, 1, VOCAB_SIZE], element_type=lm.ElementType.FLOAT32, name="output_logits")
    sg.set_inputs([inp])
    sg.set_outputs([out])

    fixed = model_path.with_suffix(".fixed_io.tflite")
    data = m.serialize()
    fixed.write_bytes(data)
    print(f"[INFO] Added I/O tensors: input=input_tokens INT32[1,1], output=output_logits FLOAT32[1,1,{VOCAB_SIZE}]")
    print(f"[INFO] Wrote fixed model to {fixed} ({len(data)} bytes)")
    return fixed


def setup_environment() -> dict:
    """
    Build the subprocess environment for aot_compile:
      - LD_LIBRARY_PATH: SDK host libs (libc++.so.1) + vendor drivers + LiteRT package dir
    Returns the env dict suitable for passing to subprocess or os.environ.
    """
    # Locate the LiteRT package dir (contains libLiteRt.so, libLiteRtWebGpuAccelerator.so, etc.)
    import ai_edge_litert as _litert
    litert_dir = str(Path(_litert.__file__).resolve().parent)

    # SDK host lib dir (libneuron_adapter.so + libc++.so.1)
    try:
        import ai_edge_litert_sdk_mediatek as _sdk
        sdk_host_lib = str(_sdk.path_to_sdk_libs("v8"))
    except Exception:
        # Fallback: look in common locations
        sdk_host_lib = str(
            Path(__file__).resolve().parent.parent / "sdk_libs"
        )

    vendor_dir = str(Path(__file__).resolve().parent.parent / "vendor_drivers")

    parts = [sdk_host_lib, litert_dir, vendor_dir]
    existing = os.environ.get("LD_LIBRARY_PATH", "")
    for p in existing.split(":"):
        if p and p not in parts:
            parts.append(p)

    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = ":".join(parts)
    return env


def run_aot_compile(model_path: Path, output_dir: Path, keep_going: bool = True):
    """Compile .tflite for MediaTek MT6878 via LiteRT AOT."""
    output_dir.mkdir(parents=True, exist_ok=True)

    target = Target(soc_model=SocModel.MT6878)
    print(f"[INFO] Starting AOT compile for {model_path.name} -> {output_dir} (SOC: {target})")

    result = aot_compile(
        input_model=str(model_path),
        output_dir=str(output_dir),
        target=target,
        keep_going=keep_going,
    )
    return result


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Recompile Gemma-4-E2B-Uncensored for MediaTek MT6878 AOT."
    )
    parser.add_argument(
        "--model",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "model" / "gemma-4-E2B-uncensored-slim.tflite",
        help="Path to input .tflite model",
    )
    parser.add_argument(
        "-o", "--output-dir",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "output",
        help="Output directory for compiled AOT artifacts",
    )
    parser.add_argument(
        "--convert-int2",
        action="store_true",
        default=True,
        help="Convert INT2 weight tensors to INT8 before AOT compile (default: on)",
    )
    parser.add_argument(
        "--no-convert-int2",
        action="store_false",
        dest="convert_int2",
        help="Skip INT2 -> INT8 conversion",
    )
    parser.add_argument(
        "--no-keep-going",
        action="store_true",
        help="Stop immediately on unsupported ops instead of continuing",
    )
    args = parser.parse_args()

    model_path = args.model.resolve()
    if not model_path.exists():
        print(f"[ERROR] Model not found: {model_path}", file=sys.stderr)
        return 1

    output_dir = args.output_dir.resolve()

    # Step 1: INT2 -> INT8 conversion if needed
    if args.convert_int2:
        model_path = ensure_int8_model(model_path)

    # Step 1b: Fix missing model I/O (required by MediaTek plugin)
    model_path = fix_model_io(model_path)

    # Step 2: Set up environment (LD_LIBRARY_PATH for NeuronAdapter deps)
    env = setup_environment()
    os.environ.update(env)
    print(f"[INFO] LD_LIBRARY_PATH={env['LD_LIBRARY_PATH'][:120]}...")

    # Step 3: AOT compile
    result = run_aot_compile(model_path, output_dir, keep_going=not args.no_keep_going)

    print(f"[RESULT] {result}")
    if result.models_with_backend:
        print(f"[OK] Compiled model(s) written to: {output_dir}")
        return 0
    else:
        print(f"[FAIL] No backends succeeded. Failed: {result.failed_backends}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
