# NeuroSeg local web application

Start from the repository root in a PowerShell terminal with Conda available:

```powershell
./scripts/start_webapp.ps1
```

Open **http://127.0.0.1:8765**. Keep the terminal running; Ctrl+C stops the service.
Equivalent command:

```powershell
conda run --no-capture-output -n MLOPS_Vehicle_Prediction python -m uvicorn app.api:app --host 127.0.0.1 --port 8765
```

Validated local environment: Python 3.10.19, PyTorch 2.14.1+cpu, NumPy 2.2.6,
OpenCV 5.0.0, NiBabel 5.3.2, FastAPI 0.121.2, Uvicorn 0.38.0,
python-multipart 0.0.20, HTTPX 0.28.1. This records installed versions; a portable
installation lockfile is not yet provided. Original checkpoint files are required
in `outputs/checkpoints/`.

For a Linux container with pinned direct dependencies, see the
[Docker instructions](../docs/DOCKER.md).

## Select the CPU inference backend

The default is PyTorch. To run with ONNX Runtime in the local Conda
environment, install the optional dependency and point the service at your
[verified ONNX exports](../docs/ONNX_VERIFICATION.md). The directory below
is an example. Use the output directory from your own export.

```powershell
conda run -n MLOPS_Vehicle_Prediction python -m pip install -r requirements-onnx-runtime.txt
$env:NEUROSEG_BACKEND = 'onnx'
$env:NEUROSEG_ONNX_DIR = (Resolve-Path .\outputs\verification\phase3_onnx_run2).Path
./scripts/start_webapp.ps1
```

To switch back, stop the service, set `$env:NEUROSEG_BACKEND = 'pytorch'`,
and restart. If no ONNX directory is configured, the app looks in
`outputs/onnx/`. Model files are loaded on the first request and cached
until restart. Each ONNX file must match the model ID and fixed FP32
input/output signature. A missing or incompatible graph returns HTTP 503.

## Try a short demonstration

1. Choose **Local demo**, **U-Net**, **FLAIR + T1ce**, slice **66**, then **Run segmentation**.
2. Compare the original MRI with the prediction. Switch to **Ground truth**, vary
   opacity, and filter **Whole tumour**, **Tumour core**, or **Enhancing tumour**.
3. Read the measured forward time and WT/TC/ET Dice for this resized slice.
4. Switch to **Attention U-Net** and run again. Then inspect slice **113**,
   a tumour-free brain slice with known small Attention U-Net false positives.
5. Read **The research** for label definitions, the experimental comparison and limitations.
6. Choose **Your MRI** to upload `.nii`/`.nii.gz` FLAIR, optional T1ce and ground truth.
   Two-channel models require T1ce. Slice indices start at zero.

The demo reads only the fixed `data/phase0_sample/{flair,t1ce,seg}.nii` files.
It fails clearly if the local sample is absent. There is no externally hosted demo.
No training, external telemetry, remote fonts or cloud inference is invoked.

## API

- `GET /health`: service status and selected backend.
- `GET /models`: four model definitions and file availability for the selected backend.
- `POST /predict`: multipart fields `model_id`, `slice_index`, `flair`, optional
  `t1ce`, optional `segmentation`.
- `POST /demo`: form fields `model_id`, `slice_index`; fixed local sample.
- `POST /predict-volume`: multipart `model_id`, `flair`, optional aligned `t1ce`;
  returns a downloadable `.nii.gz` mask at original dimensions.
- `POST /demo-volume`: form `model_id`; full-volume export of the fixed local sample.
- `GET /docs`: interactive API documentation.

Example with the local sample, using curl.exe in PowerShell:

```powershell
curl.exe http://127.0.0.1:8765/predict -F model_id=unet_flair_t1ce -F slice_index=66 -F flair=@data/phase0_sample/flair.nii -F t1ce=@data/phase0_sample/t1ce.nii -F segmentation=@data/phase0_sample/seg.nii
```

The JSON response contains grayscale display values, an internal-label mask, optional
ground truth and metrics, the checkpoint hash, modalities, geometry and measured times.
Slice JSON includes `backend`, and mask downloads report `X-Inference-Backend`.
In both cases, the checkpoint hash identifies the source PyTorch checkpoint.
ONNX responses read this value from the export metadata.
Internal label 3 corresponds to BraTS label 4. Slice responses do not include a 3D mask;
use the volume endpoints for export.
Forward time excludes preprocessing and checkpoint loading; processing time includes
both, plus any inference-lock wait. First requests may be slower because models load lazily.

Uploads: 40 MiB maximum per file, 128 MiB expanded per gzip file, 121 MiB request-body
limit, 16 million voxels maximum per volume. Only finite, nonempty 3D arrays with
valid affines are accepted. Geometry must match across modalities and labels.
Temporary NIfTI files and multipart upload files are released after requests.
Decoded arrays are request-local; cached CPU models remain resident. No prediction
history is saved. Run bound to localhost; authentication, public hosting and concurrent
production load support are outside this iteration.

## Validation and limits

```powershell
conda run -n MLOPS_Vehicle_Prediction python -m unittest discover -s tests -v
node --check app/web/app.js
```

17 tests passed: original preprocessing/checkpoints, NIfTI input checks, all four models
through the API, geometry/label/size validation and service errors. A live HTTP demo
request with the real sample returned 200. JavaScript syntax checking passed.
Browser automation was unavailable, so rendered desktop/mobile appearance and control
interactions still require manual verification. CSS includes responsive breakpoints.

Dice is computed only when a valid ground-truth label is present, at 128x128 on the
selected slice, using the original metric implementation and its smoothing convention.
It is not a full-volume score. Empty classes can yield a score of 1 when prediction and
target are both empty. No clinical interpretation should be made from these values.
Only two slices from one real case were visually verified during Phase 0.
The local command and volume endpoints support NIfTI export. ONNX, Docker and CI remain pending.

## Local full-volume mask export

From the repository root:

```powershell
conda run -n MLOPS_Vehicle_Prediction python src/volume_inference.py --model unet_flair_t1ce --flair data/phase0_sample/flair.nii --t1ce data/phase0_sample/t1ce.nii --output outputs/volume_mask.nii.gz
```

Choose `unet_flair`, `unet_flair_t1ce`, `attunet_flair`, or `attunet_flair_t1ce`.
Omit `--t1ce` for FLAIR-only models. Existing output files are rejected; use a new
filename. The command processes every axis-2 slice using original preprocessing,
restores the original shape with nearest-neighbour mask resizing, and preserves
the reference affine, qform/sform, voxel spacing and units. Output is uint8 BraTS
labels 0/1/2/4, not the API's internal 0/1/2/3 convention. No reorientation occurs;
inputs must already use the compatible BraTS-style axis convention.

The JSON printed on completion includes checkpoint SHA256, slice count and measured
aggregate CPU forward time (no warm-up; not a comparative benchmark). Total time
includes loading, preprocessing and export. No Dice/IoU is calculated by this command.
Masks stay local.

## Full-volume download in the viewer

Choose the local demo or your MRI inputs, select a model, then click **Run full volume**.
When processing completes, click **Download mask (.nii.gz)**. The download uses BraTS
labels 0/1/2/4 and preserves original dimensions and geometry. The status shows the
model, slice count, aggregate forward time and processing/export time. Volume inference
does not calculate quality scores; ground truth and displayed Dice remain slice-only.
Changing model, source or files clears the previous download. Changing slices does not.

Equivalent request:

```powershell
curl.exe --fail-with-body http://127.0.0.1:8765/predict-volume -F model_id=unet_flair_t1ce -F flair=@data/phase0_sample/flair.nii -F t1ce=@data/phase0_sample/t1ce.nii --output outputs/api_mask.nii.gz
```

Successful responses are `application/gzip` attachments with `Cache-Control: no-store`.
Headers include `X-Model-Id`, `X-Checkpoint-SHA256`, `X-Modalities`,
`X-Label-Convention`, `X-Volume-Shape`, `X-Slices-Processed`, `X-Forward-Ms` and
`X-Processing-Ms`. Processing time includes loading, normalization and export, but
excludes upload decoding and network transfer. Forward time is aggregate CPU forward
time without separate warm-up, not a comparative benchmark.

Existing upload/decompression/geometry limits apply. A busy inference worker returns
409; unavailable checkpoints return 503; inference/export failures return a safe 500.
Volume jobs run synchronously. Closing the tab does not cancel server inference.
Request-local temporary directories are removed before returning the download, including
on export failure; no server artifact history is retained. The browser holds the mask
until inputs change or the page closes. A saved download remains on your computer.

Latest validation: **26 Python tests passed**, zero skipped; both JavaScript files pass
`node --check`. The user subsequently confirmed the desktop viewer checks and successful
`.nii.gz` download, including slices 66/113, overlay controls and clearing stale downloads
when changing models. Automated browser QA was blocked by browser host/URL inspection
failures. Mobile layout and visual inspection of the exported NIfTI itself remain pending.
