# Run NeuroSeg with Docker

Use Docker in Linux container mode. From the repository root in PowerShell:

```powershell
docker build --target production -t neuroseg .
$checkpointDir = (Resolve-Path .\outputs\checkpoints).Path
docker run --rm -p 127.0.0.1:8765:8765 --mount "type=bind,source=$checkpointDir,target=/opt/neuroseg/outputs/checkpoints,readonly" neuroseg
```

Open [the local app](http://127.0.0.1:8765) and choose **Your MRI** to upload
aligned inputs. [The model list](http://127.0.0.1:8765/models) reports which
`<model_id>_best.pth` files are visible from the mount. Restart the container
after replacing a checkpoint so predictions use the new weights.
`GET /health` reports that the service is running. A prediction request
returns HTTP 503 if it cannot load the selected model.

To enable **Local demo**, add a second read-only mount to the run command:

```powershell
$sampleDir = (Resolve-Path .\data\phase0_sample).Path
docker run --rm -p 127.0.0.1:8765:8765 --mount "type=bind,source=$checkpointDir,target=/opt/neuroseg/outputs/checkpoints,readonly" --mount "type=bind,source=$sampleDir,target=/opt/neuroseg/data/phase0_sample,readonly" neuroseg
```

The sample directory needs `flair.nii`, `t1ce.nii`, and `seg.nii`. The image
runs as a non-root user and needs read access to mounted files. Docker sends
source and dependency manifests to the builder. Datasets, archives, checkpoints,
and dissertation files stay on the host.

## Reproduce the README demo

Generate the synthetic MRI files using the same image built above. This command
needs no checkpoint mount and can run offline after the image is built.

```powershell
$demoDir = (New-Item -ItemType Directory -Force .\outputs\demo-inputs).FullName
docker run --rm --network none --mount "type=bind,source=$demoDir,target=/generated" neuroseg python scripts/generate_demo_mri.py --output-dir /generated/phantom
```

The files appear in `outputs/demo-inputs/phantom/`. Choose a new output
subdirectory if you want to generate a second copy. If you already have
NumPy and NiBabel in your Python environment, you can run
`python scripts/generate_demo_mri.py --output-dir outputs/demo-inputs/phantom`
directly.

1. Start the app with the trained checkpoint mount from the first section.
2. Choose **Your MRI**. Select `phantom-flair.nii.gz` for **FLAIR**,
   `phantom-t1ce.nii.gz` for **T1ce**, and `phantom-seg.nii.gz` for **Segmentation**.
3. Select **Attention U-Net**, **FLAIR + T1ce**, and axial slice **6**. Click
   **Run segmentation**, then toggle **Prediction** and **Ground truth**.
4. Click **Run full volume**, then **Download mask (.nii.gz)**. The mask retains
   the phantom's `176 × 192 × 13` shape and spatial geometry.

These inputs are generated from geometry and seeded noise. The prediction
steps still require the original trained checkpoint files. The CLI and the
capture use synthetic labels for the one-slice Dice display.

## Use ONNX Runtime

Export the graphs using the [ONNX verification guide](ONNX_VERIFICATION.md).
Point the read-only mount at the export directory that contains
`unet_flair.onnx`, `unet_flair_t1ce.onnx`, `attunet_flair.onnx`, and
`attunet_flair_t1ce.onnx`. For example, from PowerShell:

```powershell
docker build --target onnx -t neuroseg-onnx .
$onnxDir = (Resolve-Path .\outputs\verification\phase3_onnx_run2).Path
docker run --rm -p 127.0.0.1:8765:8765 --mount "type=bind,source=$onnxDir,target=/opt/neuroseg/outputs/onnx,readonly" neuroseg-onnx
```

Use your own trusted exports. This target selects ONNX Runtime for model
execution and uses the same input preparation and mask export code as the
PyTorch target. The ONNX target needs the exported graphs at runtime.
Check the `backend` field in [`/health`](http://127.0.0.1:8765/health), then
follow the same upload and download steps above.

## Run the same checks as GitHub Actions

```powershell
docker build --target ci -t neuroseg-ci .
docker run --rm --network none neuroseg-ci
```

The test container generates four disposable checkpoints from untrained
models at startup. It runs the existing inference, upload, mask export,
and ONNX smoke tests against synthetic fixtures. The GitHub workflow also
builds the production target and checks the homepage, health endpoint, and
model inventory with no mounted assets. It runs on pushes to `main`,
pull requests targeting `main`, and manual dispatch.
