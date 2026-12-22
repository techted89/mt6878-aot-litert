# MT6878 AOT LiteRT Recompile Pipeline

Compile uncensored Gemma models for MediaTek MT6878 (Dimensity 7300, Motorola Edge 2025) using LiteRT AOT compilation with the NeuroPilot v8 compiler plugin.

## What this does

Runs `ai_edge_litert.aot.aot_compile` with `Target(SocModel.MT6878)` to produce an NPU-optimized `.tflite` for on-device inference on the Motorola Edge 2025.

## Repository layout

```
.github/workflows/aot-recompile.yml   # GitHub Actions CI workflow
script/recompile_gemma_mt6878.py      # Host-side AOT compile script
convert_npu_int2.py                   # INT4/INT2 → INT8 weight converter
requirements.txt                      # Python dependencies
README.md                             # This file
```

## Host-side compilation requirements

The LiteRT MediaTek compiler plugin loads `libneuron_adapter.so` from a Bazel-relative path `external/neuro_pilot/v8_latest/host/lib/`. On the x86_64 host this must be symlinked to the SDK host library:

```
external/neuro_pilot/v8_latest/host/lib/libneuron_adapter.so  ->  SDK data/v8_0_10/host/lib/libneuron_adapter.so
external/neuro_pilot/v8_latest/host/lib/libc++.so.1           ->  SDK data/v8_0_10/host/lib/libc++.so.1
```

Run locally:

```bash
export LD_LIBRARY_PATH=<sdk>/data/v8_0_10/host/lib:<sdk>/ai_edge_litert:vendor_drivers
python script/recompile_gemma_mt6878.py \
  --model model/model.tflite \
  --output-dir output
```

## Alternative uncensored models for MT6878 AOT

These Hugging Face repos ship `.litertlm` / `.tflite` bundles that can be unpacked and compiled with this pipeline:

| Repo | Quant | Size | Notes |
|------|-------|------|-------|
| `brine7302/gemma-4-E2B-abliterated-litert-lm` | INT8 weight-only | 4.9 GB | Full LiteRT package (text+vision+embedder+tokenizer), INT8 — ideal for MT6878 |
| `chenjn168/gemma-4-E2B-it-Uncensored-MAX-litert-lm` | INT8 dynamic | ~1.5–2 GB | INT8 dynamic (`dynamic_wi8_afp32`) |
| `PeppX/gemma-4-e2b-uncensored-litertlm` | INT4 | 2.37 GB | Requires INT4→INT8 conversion first |
| `olekk/gemma-4-E4B-it-abliterated-litert-lm` | wNa8o8 (mixed int4/int8) | — | Abliterated E4B, mixed precision |
| `DuoNeural/Gemma-4-Abliterated-LiteRT` | INT4 | 2.4 GB (E2B) | Abliterated E2B/E4B |
| `jamarag/gemma-4-E2B-it-ultra-uncensored-heretic-litertlm` | INT4 | ~2.5 GB | Heretic abliteration |
| `vrxnell/gemma-4-e2b-uncensored-litertlm` | INT4 | 2.37 GB | Same as PeppX |

**Preferred for MT6878:** `brine7302/gemma-4-E2B-abliterated-litert-lm` — already INT8, no weight conversion needed, full LiteRT bundle.

## Known compilation issues (and workarounds)

1. **NeuronAdapter load path** — plugin loads from `external/neuro_pilot/v8_latest/host/lib/libneuron_adapter.so`. Create the symlink to the SDK host lib before compiling.
2. **Missing model I/O** — the slim artisan_text_decoder model has no subgraph inputs/outputs. `recompile_gemma_mt6878.py` calls `fix_model_io()` to add placeholder `input_tokens` (INT32[1,1]) and `output_logits` (FLOAT32[1,1,vocab]).
3. **INT4/INT2 weights** — NeuroPilot plugin rejects INT4/INT2 tensors. Use `convert_npu_int2.py` to convert to INT8 before compiling, or use an already-INT8 model from the table above.
4. **No compute graph** — if the model is weights-only (no activation ops), the compiler emits a 0-byte `.tflite`. Use a `.litertlm` bundle that contains a real prefill/decode subgraph (e.g. Section3 from an unpacked `.litertlm`).

## GitHub Actions

The workflow at `.github/workflows/aot-recompile.yml` runs on `ubuntu-latest`, installs LiteRT 2.5.0 + MediaTek SDK, downloads a model from a URL, and compiles it for MT6878. Trigger manually via `workflow_dispatch` with `model_url` and `model_name` inputs. Compiled `.tflite` is uploaded as a workflow artifact (7-day retention).

### Required input: a raw `.tflite` URL

The `model_url` input must point to a **raw `.tflite` file** — a valid TFLite flatbuffer with a compute graph. **Do not point it at a `.litertlm` bundle.** All uncensored Gemma models on Hugging Face are published as `.litertlm` bundles (for the LiteRT-LM runtime), which are custom binary containers — not zip archives and not standalone `.tflite` files. Feeding a `.litertlm` to `aot_compile` produces `LiteRtError: Invalid flatbuffer`.

**Working model repos (`.litertlm` — NOT directly compilable):**
- `brine7302/gemma-4-E2B-abliterated-litert-lm` — INT8, 4.9 GB
- `PeppX/gemma-4-e2b-uncensored-litertlm` — INT4, 2.37 GB
- `vrxnell/gemma-4-e2b-uncensored-litertlm` — INT4, 2.37 GB
- `chenjn168/gemma-4-E2B-it-Uncensored-MAX-litert-lm` — INT8 dynamic, ~1.5–2 GB
- `DuoNeural/Gemma-4-Abliterated-LiteRT` — INT4, 2.4 GB (E2B)

To compile one of these, you must first convert the HF checkpoint to `.tflite` using `litert-torch` (see the model cards for export recipes), then host the resulting `.tflite` somewhere accessible by URL (e.g. GitHub Releases, R2, etc.) and pass that URL as `model_url`.

### Example workflow dispatch

```bash
gh workflow run aot-recompile.yml \
  -f model_url="https://example.com/your-model.tflite" \
  -f model_name="gemma-4-e2b-uncensored" \
  -f keep_going="true"
```

## Device files needed (runtime only)

Nothing from the MT6878 device is required for **compilation**. The 127 ARM64 vendor driver `.so` files (`libapu_mdw.so`, `libapusys.so`, `libarmnn.so`, etc.) are device-side only and incompatible with x86_64 — do not place them on `LD_LIBRARY_PATH` for the host compiler.

At runtime on the device, push the compiled `.tflite` plus the NeuroPilot runtime and vendor drivers already present on the Motorola Edge 2025.
