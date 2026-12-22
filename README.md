# MT6878 AOT LiteRT Recompile Pipeline

Compile uncensored Gemma models for MediaTek MT6878 (Dimensity 7300, Motorola Edge 2025) using LiteRT AOT compilation with the NeuroPilot v8 compiler plugin.

## What this does

Runs `ai_edge_litert.aot.aot_compile` with `Target(SocModel.MT6878)` to produce an NPU-optimized `.tflite` for on-device inference on the Motorola Edge 2025.

## Repository layout

```
.github/workflows/aot-recompile.yml   # GitHub Actions CI workflow
script/recompile_gemma_mt6878.py      # Host-side AOT compile script (INT2/INT4→INT8 + I/O fix + AOT compile)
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
python script/recompile_gemma_mt6878.py   --model model/model.tflite   --output-dir output
```

## Alternative uncensored models for MT6878 AOT

These Hugging Face repos ship `.litertlm` bundles that can be unpacked and compiled with this pipeline (the GitHub Actions workflow downloads + unpacks automatically):

| Repo | Quant | Size | Notes |
|------|-------|------|-------|
| `brine7302/gemma-4-E2B-abliterated-litert-lm` | INT8 weight-only | 4.9 GB | Full LiteRT package, INT8 — ideal for MT6878 |
| `chenjn168/gemma-4-E2B-it-Uncensored-MAX-litert-lm` | INT8 dynamic | ~1.5–2 GB | INT8 dynamic (`dynamic_wi8_afp32`) |
| `PeppX/gemma-4-e2b-uncensored-litertlm` | INT4 | 2.37 GB | Requires INT4→INT8 conversion (done in workflow) |
| `olekk/gemma-4-E4B-it-abliterated-litert-lm` | wNa8o8 | — | Abliterated E4B, mixed precision |
| `DuoNeural/Gemma-4-Abliterated-LiteRT` | INT4 | 2.4 GB (E2B) | Abliterated E2B/E4B |
| `jamarag/gemma-4-E2B-it-ultra-uncensored-heretic-litertlm` | INT4 | ~2.5 GB | Heretic abliteration |
| `vrxnell/gemma-4-e2b-uncensored-litertlm` | INT4 | 2.37 GB | Same as PeppX |

**Preferred for MT6878:** `brine7302/gemma-4-E2B-abliterated-litert-lm` — already INT8, no weight conversion needed.

## Known compilation issues (and workarounds)

1. **NeuronAdapter load path** — plugin loads from `external/neuro_pilot/v8_latest/host/lib/libneuron_adapter.so`. Create the symlink to the SDK host lib before compiling.
2. **Missing model I/O** — models without subgraph inputs/outputs get placeholder `input_tokens` (INT32[1,1]) and `output_logits` (FLOAT32[1,1,vocab]) via `fix_model_io()`.
3. **INT4/INT2 weights** — NeuroPilot plugin rejects INT4/INT2 tensors. The workflow converts them to INT8 automatically via `ensure_int8_model()`, or use an already-INT8 model.
4. **No compute graph** — weights-only models emit 0-byte output. Use a `.litertlm` bundle with a real prefill/decode subgraph.

## GitHub Actions

The workflow at `.github/workflows/aot-recompile.yml` runs on `ubuntu-latest`, installs LiteRT 2.5.0 + MediaTek SDK, downloads a model (`.tflite` or `.litertlm`), unpacks `.litertlm` bundles via `litert-lm`, converts INT4/INT2→INT8, fixes model I/O, creates NeuronAdapter symlinks, and compiles for MT6878.

Trigger manually via `workflow_dispatch`:

```bash
gh workflow run aot-recompile.yml   -f model_url="https://huggingface.co/PeppX/gemma-4-e2b-uncensored-litertlm/resolve/main/model.litertlm"   -f model_name="gemma-4-e2b-uncensored"   -f keep_going="true"
```

Compiled `.tflite` is uploaded as a workflow artifact (7-day retention).

## Device files needed (runtime only)

Nothing from the MT6878 device is required for **compilation**. The ARM64 vendor driver `.so` files are device-side only and incompatible with x86_64 — do not place them on `LD_LIBRARY_PATH` for the host compiler.

At runtime on the device, push the compiled `.tflite` plus the NeuroPilot runtime and vendor drivers already present on the Motorola Edge 2025.
