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
