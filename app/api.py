"""Local CPU slice inference API. Run with uvicorn app.api:app."""
import gzip
import io
import os
import sys
import tempfile
import threading
import time
from functools import lru_cache
from importlib import import_module
from pathlib import Path

import cv2
import nibabel as nib
import numpy as np
import torch
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from config import EXPERIMENTS
from metrics import compute_subregion_metrics
from onnx_inference import OnnxModel
from preprocessing import remap_labels
from verify_checkpoints import load_checkpoint, prepare_slice
from volume_inference import predict_volume, export_mask

BACKEND = os.environ.get('NEUROSEG_BACKEND', 'pytorch').strip().lower()
if BACKEND not in ('pytorch', 'onnx'):
    raise RuntimeError('NEUROSEG_BACKEND must be pytorch or onnx')
if BACKEND == 'onnx':
    try:
        import_module('onnxruntime')
    except ImportError as exc:
        raise RuntimeError('Install requirements-onnx-runtime.txt to use the ONNX backend') from exc
ONNX_DIR = Path(os.environ.get('NEUROSEG_ONNX_DIR', ROOT / 'outputs/onnx'))

app = FastAPI(title='NeuroSeg AI', version='0.1.0', description='Local research-only MRI slice segmentation')
torch.set_num_threads(1)
LOCK = threading.Lock()
MAX_FILE = 40 * 1024 * 1024
MAX_EXPANDED = 128 * 1024 * 1024


class BodyLimit:
    """Bound multipart input before Starlette spools the complete body."""
    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope['type'] != 'http':
            return await self.app(scope, receive, send)
        total = 0
        async def limited():
            nonlocal total
            message = await receive()
            total += len(message.get('body', b''))
            if total > 3 * MAX_FILE + 1024 * 1024:
                raise HTTPException(413, 'Request exceeds 121 MiB limit')
            return message
        await self.app(scope, limited, send)


app.add_middleware(BodyLimit)


def decode_volume(content, filename, *, with_reference=False):
    if not filename or not filename.lower().endswith(('.nii', '.nii.gz')):
        raise HTTPException(422, 'Use a .nii or .nii.gz file')
    if not content or len(content) > MAX_FILE:
        raise HTTPException(413, 'File must be nonempty and at most 40 MiB')
    try:
        if filename.lower().endswith('.gz'):
            with gzip.GzipFile(fileobj=io.BytesIO(content)) as stream:
                content = stream.read(MAX_EXPANDED + 1)
        if len(content) > MAX_EXPANDED:
            raise HTTPException(413, 'Expanded NIfTI exceeds 128 MiB')
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'input.nii'
            path.write_bytes(content)
            image = nib.load(path, mmap=False)
            if len(image.shape) != 3 or not all(image.shape) or np.prod(image.shape, dtype=object) > 16_000_000:
                raise HTTPException(422, 'Expected nonempty 3D MRI with at most 16 million voxels')
            affine = image.affine.copy()
            if not np.isfinite(affine).all() or abs(np.linalg.det(affine[:3, :3])) < 1e-10:
                raise HTTPException(422, 'Invalid spatial affine')
            volume = image.get_fdata(dtype=np.float32)
            if not np.isfinite(volume).all():
                raise HTTPException(422, 'MRI contains non-finite voxels')
            if with_reference:
                # Detach from the request-local file before its directory is removed.
                reference = type(image)(volume, affine, image.header.copy())
                return volume, affine, reference
            return volume, affine
    except HTTPException:
        raise
    except Exception:
        raise HTTPException(422, 'Malformed or incomplete NIfTI file') from None


@lru_cache(maxsize=4)
def cached_model(model_id):
    if BACKEND == 'onnx':
        model = OnnxModel(ONNX_DIR / f'{model_id}.onnx', model_id)
        return model.eval(), {'sha256': model.checkpoint_sha256}
    return load_checkpoint(model_id)


def unavailable_model():
    artifact = 'ONNX model' if BACKEND == 'onnx' else 'Model checkpoint'
    return HTTPException(503, f'{artifact} unavailable or incompatible')


def predict_case(model_id, slice_index, flair, t1ce=None, segmentation=None):
    if model_id not in EXPERIMENTS:
        raise HTTPException(422, 'Unknown model selection')
    spec = EXPERIMENTS[model_id]
    if spec['in_channels'] == 2 and t1ce is None:
        raise HTTPException(422, 'This model requires aligned T1ce')
    if slice_index < 0 or slice_index >= flair[0].shape[2]:
        raise HTTPException(422, f'Slice must be between 0 and {flair[0].shape[2]-1}')
    for other in (t1ce, segmentation):
        if other is not None and (other[0].shape != flair[0].shape or not np.allclose(other[1], flair[1], rtol=0, atol=1e-5)):
            raise HTTPException(422, 'Modalities and labels must have matching shapes and affines')
    if segmentation is not None and not set(np.unique(segmentation[0])) <= {0, 1, 2, 4}:
        raise HTTPException(422, 'Ground truth must use BraTS labels 0,1,2,4')
    volumes = [flair[0]] + ([t1ce[0]] if spec['in_channels'] == 2 else [])
    start = time.perf_counter()
    tensor = prepare_slice(volumes, slice_index)
    with LOCK:
        try:
            model, metadata = cached_model(model_id)
        except Exception:
            raise unavailable_model() from None
        with torch.inference_mode():
            forward_start = time.perf_counter()
            logits = model(tensor)
            elapsed = (time.perf_counter() - forward_start) * 1000
            if tuple(logits.shape) != (1, 4, 128, 128) or not torch.isfinite(logits).all():
                raise HTTPException(500, 'Invalid model output')
            mask = logits.argmax(1)[0].numpy().astype(np.uint8)
    processing_ms = (time.perf_counter() - start) * 1000
    raw = cv2.resize(flair[0][:, :, slice_index], (128, 128), interpolation=cv2.INTER_LINEAR)
    gray = cv2.normalize(raw, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    target, metrics = None, None
    if segmentation is not None:
        target = remap_labels(cv2.resize(segmentation[0][:, :, slice_index], (128, 128), interpolation=cv2.INTER_NEAREST))
        metrics = {region: {key: float(value) for key, value in values.items()}
                   for region, values in compute_subregion_metrics(mask, target).items()}
    return {'model_id': model_id, 'backend': BACKEND, 'checkpoint_sha256': metadata['sha256'],
            'modalities': spec['modalities'],
            'slice': slice_index, 'volume_shape': list(flair[0].shape), 'model_shape': [128, 128],
            'forward_ms': elapsed, 'processing_ms': processing_ms, 'image': gray.tolist(),
            'mask': mask.tolist(), 'ground_truth': target.tolist() if target is not None else None,
            'metrics': metrics, 'label_convention': {'0': 'background', '1': 'NCR/NET', '2': 'edema', '3': 'enhancing tumour (BraTS 4)'},
            'scope': '2D resized slice only; not full-volume evaluation or diagnosis'}


@app.get('/health')
def health():
    return {'status': 'ok', 'device': 'cpu', 'backend': BACKEND, 'scope': 'research-only'}


@app.get('/models')
def models():
    if BACKEND == 'onnx':
        folder, suffix = ONNX_DIR, '.onnx'
    else:
        folder, suffix = ROOT / 'outputs/checkpoints', '_best.pth'
    return [{'id': key, **value, 'available': (folder / f'{key}{suffix}').is_file()}
            for key, value in EXPERIMENTS.items()]


def upload(file, *, with_reference=False):
    return decode_volume(file.file.read(MAX_FILE + 1), file.filename,
                         with_reference=with_reference)


def volume_response(model_id, flair, t1ce=None):
    """Return a request-local gzip mask; no persistent server artifact or token."""
    if model_id not in EXPERIMENTS:
        raise HTTPException(422, 'Unknown model selection')
    spec = EXPERIMENTS[model_id]
    if spec['in_channels'] == 2 and t1ce is None:
        raise HTTPException(422, 'This model requires aligned T1ce')
    if t1ce is not None and (t1ce[0].shape != flair[0].shape or not np.allclose(
            t1ce[1], flair[1], rtol=0, atol=1e-5)):
        raise HTTPException(422, 'Modalities must have matching shapes and affines')
    # Avoid queuing multiple long volume jobs with decoded MRI arrays in memory.
    if not LOCK.acquire(blocking=False):
        raise HTTPException(409, 'Inference is busy. Retry when the current request finishes.')
    start = time.perf_counter()
    try:
        try:
            model, metadata = cached_model(model_id)
        except Exception:
            raise unavailable_model() from None
        volumes = [flair[0]] + ([t1ce[0]] if spec['in_channels'] == 2 else [])
        try:
            mask, forward_ms = predict_volume(model, volumes)
            with tempfile.TemporaryDirectory(prefix='neuroseg-mask-') as folder:
                path = Path(folder) / 'mask.nii.gz'
                export_mask(mask, flair[2], path)
                content = path.read_bytes()
        except Exception:
            raise HTTPException(500, 'Volume inference or mask export failed') from None
    finally:
        LOCK.release()
    return Response(content, media_type='application/gzip', headers={
        'Content-Disposition': f'attachment; filename="{model_id}_mask.nii.gz"',
        'Cache-Control': 'no-store',
        'X-Model-Id': model_id,
        'X-Inference-Backend': BACKEND,
        'X-Checkpoint-SHA256': metadata['sha256'],
        'X-Modalities': ','.join(spec['modalities']),
        'X-Label-Convention': 'BraTS:0,1,2,4',
        'X-Volume-Shape': ','.join(map(str, mask.shape)),
        'X-Slices-Processed': str(mask.shape[2]),
        'X-Forward-Ms': f'{forward_ms:.3f}',
        'X-Processing-Ms': f'{(time.perf_counter() - start) * 1000:.3f}',
    })


@app.post('/predict-volume', response_class=Response,
          responses={200: {'content': {'application/gzip': {}},
                           'description': 'NIfTI mask; provenance and timing in X-* headers'}})
def predict_full_volume(model_id: str = Form(...), flair: UploadFile = File(...),
                        t1ce: UploadFile = File(None)):
    return volume_response(model_id, upload(flair, with_reference=True),
                           upload(t1ce) if t1ce else None)


@app.post('/demo-volume', response_class=Response)
def demo_full_volume(model_id: str = Form('unet_flair_t1ce')):
    if model_id not in EXPERIMENTS:
        raise HTTPException(422, 'Unknown model selection')
    folder = ROOT / 'data/phase0_sample'
    names = EXPERIMENTS[model_id]['modalities']
    if not all((folder / f'{name}.nii').is_file() for name in names):
        raise HTTPException(404, 'Local demo sample unavailable. Upload your own aligned volumes.')
    items = [decode_volume((folder / f'{name}.nii').read_bytes(), f'{name}.nii',
                           with_reference=name == 'flair') for name in names]
    return volume_response(model_id, *items)


@app.post('/predict')
def predict(model_id: str = Form(...), slice_index: int = Form(...), flair: UploadFile = File(...),
            t1ce: UploadFile = File(None), segmentation: UploadFile = File(None)):
    return predict_case(model_id, slice_index, upload(flair), upload(t1ce) if t1ce else None,
                        upload(segmentation) if segmentation else None)


@app.post('/demo')
def demo(model_id: str = Form('unet_flair_t1ce'), slice_index: int = Form(66)):
    folder = ROOT / 'data/phase0_sample'
    if not all((folder / f'{name}.nii').is_file() for name in ('flair', 't1ce', 'seg')):
        raise HTTPException(404, 'Local demo sample unavailable. Upload your own aligned volumes.')
    items = [decode_volume((folder / f'{name}.nii').read_bytes(), f'{name}.nii') for name in ('flair', 't1ce', 'seg')]
    return predict_case(model_id, slice_index, *items)


@app.get('/')
def index():
    return FileResponse(ROOT / 'app/web/index.html')


app.mount('/static', StaticFiles(directory=ROOT / 'app/web'), name='static')
