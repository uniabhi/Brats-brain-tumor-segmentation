# PyTorch CPU baseline

This Phase 3 increment measures existing PyTorch checkpoints independently of the
ONNX parity work. It does not train, alter preprocessing, or change the API.

Run from the repository root with the existing environment and authorized local
MRI inputs. Choose a new output directory for every run:

```powershell
conda run -n MLOPS_Vehicle_Prediction python src/benchmark_inference.py --output-dir outputs/verification/cpu_benchmark_new --flair data/phase0_sample/flair.nii --t1ce data/phase0_sample/t1ce.nii
```

Defaults: all four checkpoints, slices 50/66/85/113, batch 1, FP32, one CPU thread,
one inter-op thread, three warm-up passes per slice and ten timed passes per slice.
Inputs use the existing `prepare_slice` preprocessing; checkpoints use strict
loading and evaluation/inference mode. No tumour-pixel filtering is performed.

`benchmark.json` stores environment information, checkpoint hashes, byte sizes,
parameter counts, raw timings, output checks, and errors. `benchmark.csv` contains
one summary row per successful model: mean, median, p95 milliseconds and forward
slices/second. Statistics pool the 40 measured passes per model; p95 uses NumPy's
default linear percentile. Throughput is 1000 divided by mean milliseconds for
batch-one forward passes. Checkpoint bytes include saved training state and are
not a standalone inference model size.

Timing excludes input preparation, file I/O, model loading, validation, argmax,
network requests and mask export. This is one-case forward performance, not
end-to-end latency or a population quality benchmark. No Dice/IoU is computed.
Close competing CPU workloads before running; host load affects results.

Output directories are refused if they already exist. A failed model is recorded
in the JSON errors and yields a nonzero command exit; a partial CSV is not proof
that every model completed. All generated artifacts stay in ignored `outputs/`.

## Matched PyTorch and ONNX Runtime comparison

Export the models first using the [verification command](ONNX_VERIFICATION.md).
Use the resulting ONNX directory, the matching PyTorch checkpoints, and a new
output path for each comparison:

```powershell
conda run -n MLOPS_Vehicle_Prediction python -X utf8 src/compare_backends.py --flair data/phase0_sample/flair.nii --t1ce data/phase0_sample/t1ce.nii --segmentation data/phase0_sample/seg.nii --onnx-dir outputs/verification/phase3_onnx_run2 --output outputs/verification/phase3_matched_new.json
```

Both backends use the same prepared FP32 inputs, batch size 1, one intra-op
thread, and one inter-op thread by default. The command warms up each backend
three times per slice and alternates timing order across ten repeats for each
of four slices. It times the forward call only, with loading, preprocessing,
mask generation, and scoring outside the timed interval.

The quality check processes the entire aligned volume through the shared
reconstruction path and computes WT, TC, and ET Dice and IoU on the original
voxel grid. The report records the count of changed voxels between backends
independently of the scores. The CLI returns 1 if the timed-slice logit or mask
checks fail, or if the reconstructed masks differ. The JSON includes raw timings,
summary statistics, parity diagnostics, and model hashes.

### Matched results from 28 November 2026

The local run used PyTorch 2.14.1+cpu and ONNX Runtime 1.23.2 on Windows
with an AMD Family 23 Model 104 CPU. Each row summarizes 40 timed forward
passes per backend. The median ratio divides PyTorch latency by ONNX latency.

| Model | PyTorch median (ms) | ONNX median (ms) | PyTorch p95 (ms) | ONNX p95 (ms) | Median ratio |
| --- | ---: | ---: | ---: | ---: | ---: |
| U-Net / FLAIR | 224.04 | 140.83 | 274.26 | 171.45 | 1.59× |
| U-Net / FLAIR + T1ce | 231.49 | 146.31 | 265.03 | 169.92 | 1.58× |
| Attention U-Net / FLAIR | 332.47 | 189.42 | 486.46 | 303.61 | 1.76× |
| Attention U-Net / FLAIR + T1ce | 220.66 | 139.94 | 239.72 | 148.56 | 1.58× |

Host activity was uncontrolled. Attention U-Net / FLAIR had the highest
p95 in this run. Use multiple runs on the target machine to estimate typical
latency. The ratios describe forward calls on four slices of one MRI case.

All 16 timed-slice comparisons passed the established logit tolerance and
mask check. Across the complete 240 × 240 × 155 volume, each model produced
zero differing voxels between backends. Both backends therefore recorded
the same region scores for each model against the supplied segmentation.

| Model | WT Dice | TC Dice | ET Dice | WT IoU | TC IoU | ET IoU |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| U-Net / FLAIR | 0.8894 | 0.6188 | 0.5065 | 0.8009 | 0.4481 | 0.3392 |
| U-Net / FLAIR + T1ce | 0.8960 | 0.8592 | 0.8374 | 0.8116 | 0.7531 | 0.7203 |
| Attention U-Net / FLAIR | 0.8765 | 0.5502 | 0.5082 | 0.7801 | 0.3795 | 0.3406 |
| Attention U-Net / FLAIR + T1ce | 0.9021 | 0.8798 | 0.8785 | 0.8216 | 0.7854 | 0.7833 |

These scores describe one labeled volume. The README's historical study
scores use a patient-averaged slice protocol. The detailed report is stored
locally at `outputs/verification/phase3_matched_run1.json`.

## Local baseline recorded 2026-11-28

Source: local `outputs/verification/phase3_cpu_run2/benchmark.csv` and matching
JSON, all four models completed with 40 timed passes each. Python 3.10.19,
PyTorch 2.14.1+cpu, Windows; processor reported as AMD64 Family 23 Model 104,
AuthenticAMD. Defaults above were used with the existing local MRI case.

| Model | Mean ms | Median ms | p95 ms | Forward slices/s |
| --- | ---: | ---: | ---: | ---: |
| U-Net / FLAIR | 105.75 | 101.52 | 125.08 | 9.46 |
| U-Net / FLAIR + T1ce | 105.30 | 101.96 | 128.46 | 9.50 |
| Attention U-Net / FLAIR | 112.11 | 109.93 | 123.93 | 8.92 |
| Attention U-Net / FLAIR + T1ce | 137.84 | 118.23 | 230.00 | 7.25 |

The larger p95 for the last model indicates timing variability; no outliers were
removed. These numbers do not establish a stable speed ranking. Run 1 overlapped
with the test suite, so it is retained locally but not used for this table. Run 2
was executed after the tests finished; other host activity was not controlled.

## End-to-end FastAPI comparison

Both backends served the same synthetic MRI phantom from the README demo
in separate containers on the same Windows Docker Desktop host. Each used a
single worker and one inference thread. The client made sequential loopback
requests and alternated backend order. Per model and backend, one untimed
request warmed each endpoint, followed by five timed slice requests and three
timed volume requests.

| Model | PyTorch slice (ms) | ONNX slice (ms) | PyTorch 13-slice volume (s) | ONNX 13-slice volume (s) |
| --- | ---: | ---: | ---: | ---: |
| U-Net / FLAIR | 199 | 159 | 1.22 | 0.90 |
| U-Net / FLAIR + T1ce | 207 | 192 | 1.28 | 1.02 |
| Attention U-Net / FLAIR | 315 | 222 | 1.55 | 1.18 |
| Attention U-Net / FLAIR + T1ce | 246 | 216 | 1.65 | 1.12 |

Values are median client times from request start through response receipt.
They include multipart transfer, NIfTI preparation, inference, and JSON or
gzip mask serialization. ONNX reduced median response time by about 7–29% for
the slice and 20–32% for the 13-slice volume. Host activity was uncontrolled.
Treat these as local measurements for the synthetic input and repeat on
the target hardware for a typical latency estimate.

For each model, both backends returned identical slice masks, slice scores,
and full-volume mask voxels. The downloads shared the source shape and
affine. A Chrome check also exercised upload, overlay, and mask download
with both backends. Raw timings are recorded in the local ignored file
`outputs/verification/api_backend_comparison.json`.
