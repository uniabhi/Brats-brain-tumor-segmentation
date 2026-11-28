# BraTS Brain Tumor Segmentation

**NeuroSeg AI** is a research demonstration for brain tumour segmentation on BraTS 2020 MRI scans using PyTorch, U-Net and Attention U-Net. It includes a FastAPI backend and a local browser interface for inspecting predictions.

> This is an initial project overview. Packaging and documentation are still in progress. This project is for research and education, not clinical diagnosis.

## Model configurations

| Architecture | MRI input |
| --- | --- |
| U-Net | FLAIR |
| U-Net | FLAIR + T1ce |
| Attention U-Net | FLAIR |
| Attention U-Net | FLAIR + T1ce |

The application uses existing trained checkpoints and 2D axial-slice inference. Full-volume prediction processes every slice and reconstructs a 3D segmentation mask.

## Current functionality

- Local MRI upload in `.nii` or `.nii.gz` format.
- Model selection and interactive slice inspection with segmentation overlays.
- Whole tumour (WT), tumour core (TC), and enhancing tumour (ET) views.
- Slice-level Dice scores when a compatible ground-truth mask is supplied.
- Full-volume inference and NIfTI mask download with original spatial geometry.
- FastAPI endpoints and tests for preprocessing, input validation, and inference.

Local verification and known limitations are recorded in [Implementation status](docs/IMPLEMENTATION_STATUS.md). ONNX export/parity tooling is present, but successful runtime verification and benchmarking remain pending. Docker and CI are also pending.

## Running locally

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
