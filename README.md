# BraTS Brain Tumor Segmentation

[![CPU tests and Docker smoke check](https://github.com/uniabhi/Brats-brain-tumor-segmentation/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/uniabhi/Brats-brain-tumor-segmentation/actions/workflows/ci.yml)

**NeuroSeg AI** is a research demonstration for brain tumour segmentation on BraTS 2020 MRI scans using PyTorch, U-Net and Attention U-Net. It includes a FastAPI backend and a local browser interface for inspecting predictions.

> For research and education only.

## Web app demo

![NeuroSeg workspace showing uploaded synthetic FLAIR and T1ce files, an axial slice with a predicted tumour overlay, and the downloadable NIfTI mask](docs/media/neuroseg-workspace.png)

<details>
<summary>Watch the upload, prediction, and mask download</summary>

![Animated capture of the NeuroSeg web app. Select synthetic MRI files, run Attention U-Net, compare the prediction with ground truth, and download the 3D segmentation mask.](docs/media/neuroseg-upload-to-mask.gif)

</details>

Both captures show the local FastAPI app running on a computer-generated MRI
phantom. The displayed Dice scores compare one synthetic slice against its
synthetic label. Generate the same inputs and follow the upload walkthrough
with your local checkpoints. [Reproduce the demo](docs/DOCKER.md#reproduce-the-readme-demo)

## Model configurations

| Architecture | MRI input |
| --- | --- |
| U-Net | FLAIR |
| U-Net | FLAIR + T1ce |
| Attention U-Net | FLAIR |
| Attention U-Net | FLAIR + T1ce |

The application uses existing trained checkpoints and 2D axial-slice inference. Full-volume prediction processes every slice and reconstructs a 3D segmentation mask.

## Model performance and results

### Historical research results

The following values come from the original saved evaluation summaries in
`outputs/results/{model_id}_summary.json`, not a new evaluation run. Scores are
means across patients after averaging evaluated 2D slices within each patient.
WT = whole tumour, TC = tumour core, ET = enhancing tumour; higher is better.

| Model | Input | WT Dice | TC Dice | ET Dice | WT IoU | TC IoU | ET IoU |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| U-Net | FLAIR | 0.7922 | 0.6066 | 0.4714 | 0.7028 | 0.5320 | 0.4086 |
| U-Net | FLAIR + T1ce | 0.8067 | **0.7515** | **0.7485** | 0.7236 | **0.6921** | **0.6797** |
| Attention U-Net | FLAIR | 0.7981 | 0.5588 | 0.4773 | 0.7069 | 0.4974 | 0.4285 |
| Attention U-Net | FLAIR + T1ce | **0.8107** | 0.7368 | 0.7399 | **0.7243** | 0.6766 | 0.6688 |

- **Best whole-tumour Dice:** 0.8107 with Attention U-Net and FLAIR + T1ce.
- **Best tumour-core and enhancing-tumour Dice:** 0.7515 and 0.7485 with U-Net and FLAIR + T1ce.
- Adding T1ce increased mean ET Dice by **58.8% for U-Net** and **55.0% for Attention U-Net**, relative to their FLAIR-only scores. These are relative improvements, not percentage-point gains.
- Attention gates did not consistently improve every tumour-region score; the input modalities made a larger difference for TC and ET in these saved results.

**Evaluation limits:** the original pipeline excluded slices with fewer than 50
tumour pixels. These patient-averaged slice scores are not full-volume Dice scores
or official BraTS leaderboard results, and do not comprehensively evaluate
tumour-free slices. The study used one seed and has no documented external clinical
validation. The original result files remain local and ignored by Git; only these
aggregate values are reproduced here. The aggregation is implemented in
[evaluate.py](src/evaluate.py).

### Recorded local CPU inference

These measurements were recorded during local verification on 27 November 2026
using one MRI case, axial slice 66, and 128 x 128 model inputs.

| Model | Input | Median forward time (ms) |
| --- | --- | ---: |
| U-Net | FLAIR | 94.17 |
| U-Net | FLAIR + T1ce | 95.81 |
| Attention U-Net | FLAIR | 122.12 |
| Attention U-Net | FLAIR + T1ce | 113.43 |

Protocol: CPU, one thread, batch size 1, two warm-up passes and five measured
passes; Python 3.10.19 and PyTorch 2.14.1+cpu on Windows. Timings cover model forward
execution only, excluding preprocessing, checkpoint loading, upload and export.
They are single-case measurements, not end-to-end latency or a general hardware
benchmark. No new timing run was performed for this README update.

On a separate tumour-free slice (113), the two U-Nets produced zero predicted
tumour pixels, while Attention U-Net produced 14 with FLAIR and 6 with FLAIR + T1ce
at 128 x 128 resolution. This illustrates possible false positives; it does not
establish population specificity. See [verification details](docs/IMPLEMENTATION_STATUS.md#real-data-follow-up).

All four models now export to ONNX FP32 and pass PyTorch/ONNX Runtime parity on
seven inputs each (three synthetic inputs and four slices from one MRI case).
All tested logits meet `atol=1e-4, rtol=1e-4`, with 100% argmax-mask agreement.
See [ONNX verification](docs/ONNX_VERIFICATION.md) for the export protocol.

In a matched CPU run on four slices of one MRI case, ONNX Runtime reduced
median forward latency by 37–43% across the four configurations. All four
models produced identical PyTorch and ONNX masks across the full labeled volume.
The timings cover forward calls only, and the quality scores describe one case.
See the [CPU benchmark guide](docs/CPU_BENCHMARK.md) for the reproduction command,
p95 latencies, and per-region Dice and IoU.

With ONNX enabled in the app, median response time on the synthetic demo
was 7–29% lower for slice requests and 20–32% lower for full-volume requests.
Both backends returned identical masks for all four models.
[End-to-end API results](docs/CPU_BENCHMARK.md#end-to-end-fastapi-comparison)

### Full-volume evaluation on 55 historical test cases

PyTorch and ONNX produced identical 3D masks in all 220 model–case pairs.
Scores are means across cases and apply to both backends. Times are median
volume processing times from the local two-thread CPU run. ONNX reduced
these times by 23–35% across the four configurations.

| Model | WT Dice | TC Dice | ET Dice | WT IoU | TC IoU | ET IoU | PyTorch (s) | ONNX (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| U-Net / FLAIR | 0.8388 | 0.6241 | 0.3558 | 0.7350 | 0.4754 | 0.2361 | 12.36 | 8.07 |
| U-Net / FLAIR + T1ce | 0.8595 | 0.7842 | 0.6527 | 0.7617 | 0.6774 | 0.5233 | 12.67 | 9.71 |
| Attention U-Net / FLAIR | 0.8213 | 0.5351 | 0.3052 | 0.7132 | 0.3990 | 0.2025 | 13.82 | 9.57 |
| Attention U-Net / FLAIR + T1ce | 0.8466 | 0.7648 | 0.6707 | 0.7465 | 0.6605 | 0.5451 | 13.80 | 10.54 |

[Evaluation protocol and reproduction command](docs/HELD_OUT_EVALUATION.md#full-55-case-evaluation)

## Current functionality

- Local MRI upload in `.nii` or `.nii.gz` format.
- Model selection and interactive slice inspection with segmentation overlays.
- Whole tumour (WT), tumour core (TC), and enhancing tumour (ET) views.
- Slice-level Dice scores when a compatible ground-truth mask is supplied.
- Full-volume inference and NIfTI mask download with original spatial geometry.
- FastAPI endpoints and tests for preprocessing, input validation, and inference.

The local ONNX export, parity checks, and matched CPU comparison are documented
in [Implementation status](docs/IMPLEMENTATION_STATUS.md). The GitHub Actions
workflow builds the Docker targets and runs tests with disposable checkpoints.

## Running locally

For the Linux Docker image, see [Docker setup](docs/DOCKER.md). It uses
read-only mounts for checkpoints and optional demo data.
The app defaults to PyTorch. A separate Docker target runs the same web app
with locally exported models. [Use ONNX Runtime](docs/DOCKER.md#use-onnx-runtime)

Versioned container images are published to GHCR after tagged CI and
registry smoke checks pass. [Docker releases](docs/RELEASE.md)

The repository includes a CloudFormation template for a temporary AWS demo
with Session Manager access and a five-minute countdown. [AWS demo guide](docs/AWS.md)

Model checkpoints and MRI samples are **not included**. A fresh clone requires a suitable Python environment and authorized local checkpoints in `outputs/checkpoints/`. The optional local demo also requires MRI files in `data/phase0_sample/`.

See [Application setup and API guide](app/README.md) for environment details, input requirements, checkpoint requirements, and API examples. A portable dependency lockfile is not yet provided.

With the dependencies and checkpoints available, run from the repository root:

```bash
python -m uvicorn app.api:app --host 127.0.0.1 --port 8765
```

Open the interface at **http://127.0.0.1:8765** or the API documentation at **http://127.0.0.1:8765/docs**.

## Repository structure

```text
app/       FastAPI service and browser interface
src/       Models, preprocessing, training, evaluation, and inference
scripts/   Local launch and verification helpers
tests/     Automated checks
docs/      Implementation evidence and ONNX verification notes
```

## Data and limitations

The dataset archive, original MRI data, trained checkpoints, generated outputs, and dissertation Word/PDF documents are excluded from this repository. Obtain data through authorized sources and follow its access and usage terms.

This is a 2D research pipeline. Slice-level scores are not equivalent to full-volume benchmark results, and local sample checks do not establish clinical reliability. Predictions can contain false positives and segmentation errors.
