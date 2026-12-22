#!/usr/bin/env python3
"""
Recompile Gemma-4-E2B-Uncensored for MediaTek MT6878 (Motorola Edge 2025)
using LiteRT AOT tools.

Workflow:
  1. Convert INT2/INT4 weight tensors -> INT8 (MediaTek AOT plugin rejects them)
  2. Fix model I/O if missing (placeholder INT32[1,1] input + FLOAT32[1,1,256000] output)
  3. Run aot_compile with SocModel.MT6878 target
  4. Write compiled artifacts to output_dir

Prerequisites (host):
  pip install ai-edge-litert ai-edge-litert-sdk-mediatek
  LD_LIBRARY_PATH includes SDK host lib dir (libc++.so.1 for libneuron_adapter.so)
  external/neuro_pilot/v8_latest/host/lib/libneuron_adapter.so symlink
"""

from __future__ import annotations

import argparse
import gc
import os
import shutil
import subprocess
import sys
from pathlib import Path

from ai_edge_litert.aot.aot_compile import aot_compile
from ai_edge_litert.aot.vendors.mediatek.target import SocModel, Target


def _convert_tensor_int2(packed, shape):
    import numpy as np
    u = packed.reshape(-1, 4)
    vals = np.stack([u & 3, (u >> 2) & 3, (u >> 4) & 3, (u >> 6) & 3], axis=1)
    return vals.reshape(-1).astype(np.int8).reshape(shape)


def _convert_tensor_int4(packed, shape):
    import numpy as np
    vals = np.empty(packed.size * 2, dtype=np.int8)
    vals[0::2] = packed & 0xF
    vals[1::2] = (packed >> 4) & 0xF
    return vals.reshape(shape)


def ensure_int8_model(model_path: Path, force: bool = False) -> Path:
    """Convert any INT2/INT4 weight tensors to INT8, one tensor at a time.

    Returns the path to the converted model (or original if no INT2/INT4 tensors).
    """
    import ai_edge_litert.litert_model.litert_model as lm
    import numpy as np

    m = lm.Model.load_from_file(str(model_path))

    targets = []
    for si in range(len(m.subgraphs)):
        sg = m.subgraph(si)
        for t in sg.tensors:
            if t.element_type in (lm.ElementType.INT2, lm.ElementType.INT4) and t.weights_bytes:
                targets.append((si, t))

    if not targets and not force:
        print(f"[INFO] No INT2/INT4 tensors found in {model_path.name}; skipping conversion")
        return model_path

    print(f"[INFO] Converting {len(targets)} INT2/INT4 tensors -> INT8: {model_path.name}")

    converted = model_path.with_suffix(".int8.tflite")
    if converted.exists() and not force:
        print(f"[INFO] Using existing INT8-converted model: {converted}")
        return converted

    count = 0
    for si, t in targets:
        sg = m.subgraph(si)  # re-fetch subgraph for this tensor
        packed = np.frombuffer(t.weights_bytes, dtype=np.uint8)
        if t.element_type == lm.ElementType.INT2:
            vals = _convert_tensor_int2(packed, t.shape)
        else:
            vals = _convert_tensor_int4(packed, t.shape)
        name = (t.name or f"int_{t.index}") + "_int8"
        new = sg.add_tensor(
            shape=list(t.shape),
            element_type=lm.ElementType.INT8,
            name=name,
            quantization=t.quantization,
            weights=vals,
        )
        sg.replace_all_uses(t, new)
        sg.remove_tensor(t)  # remove old INT2/INT4 tensor to free its buffer
        count += 1
        if count % 20 == 0:
            gc.collect()
            print(f"  converted {count}/{len(targets)}...", flush=True)

    gc.collect()
    # Add signature for subgraph 0 so prune keeps it, then prune orphaned buffers
    sg0 = m.subgraph(0)
    input_pairs = [(f"input_{i}", t) for i, t in enumerate(sg0.inputs)]
    output_pairs = [(f"output_{i}", t) for i, t in enumerate(sg0.outputs)]
    m.add_signature("serving_default", sg0, input_pairs, output_pairs)
    pruned = m.prune_unreachable_subgraphs()
    print(f"[INFO] Pruned {pruned} unreachable subgraphs", flush=True)
    gc.collect()

    data = m.serialize()
    converted.write_bytes(data)

    # Validate the converted model still loads and has subgraphs
    m2 = lm.Model.load_from_file(str(converted))
    if len(m2.subgraphs) == 0:
        print(f"[WARN] Converted model {converted.name} lost all subgraphs; falling back to original")
        return model_path
    print(f"[INFO] Converted {count} INT2/INT4 tensors to INT8; wrote {converted} ({len(data)} bytes)")
    return converted


def fix_model_io(model_path: Path) -> Path:
    import ai_edge_litert.litert_model.litert_model as lm

    m = lm.Model.load_from_file(str(model_path))
    if len(m.subgraphs) == 0:
        print(f"[WARN] {model_path.name} has no subgraphs; skipping I/O fix")
        return model_path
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
    import ai_edge_litert as _litert
    litert_dir = str(Path(_litert.__file__).resolve().parent)

    try:
        import ai_edge_litert_sdk_mediatek as _sdk
        sdk_host_lib = str(_sdk.path_to_sdk_libs("v8"))
    except Exception:
        sdk_host_lib = str(Path(__file__).resolve().parent.parent / "sdk_libs")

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
        help="Convert INT2/INT4 weight tensors to INT8 before AOT compile (default: on)",
    )
    parser.add_argument(
        "--no-convert-int2",
        action="store_false",
        dest="convert_int2",
        help="Skip INT2/INT4 -> INT8 conversion",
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

    if args.convert_int2:
        model_path = ensure_int8_model(model_path)

    model_path = fix_model_io(model_path)

    env = setup_environment()
    os.environ.update(env)
    print(f"[INFO] LD_LIBRARY_PATH={env['LD_LIBRARY_PATH'][:120]}...")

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
