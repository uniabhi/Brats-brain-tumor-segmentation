"""CPU-only Phase 0 verification. Never trains or modifies checkpoints."""

import argparse
import hashlib
import json
import platform
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from config import BASE_FILTERS, CHECKPOINT_DIR, EXPERIMENTS, IMAGE_SIZE, NUM_CLASSES
from models.attention_unet import AttentionUNet
from models.unet import UNet
from preprocessing import z_score_normalise


def load_checkpoint(model_id, checkpoint_dir=CHECKPOINT_DIR):
    """Load the original architecture strictly, on CPU, with restricted unpickling."""
    spec = EXPERIMENTS[model_id]
    path = Path(checkpoint_dir) / f"{model_id}_best.pth"
    # Historical metadata contains NumPy scalars; never fall back to unrestricted pickle.
    allowed = [np.core.multiarray.scalar, np.dtype,
               type(np.dtype('float32')), type(np.dtype('float64'))]
    with torch.serialization.safe_globals(allowed):
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    state = checkpoint["model_state_dict"]
    cls = UNet if spec["model"] == "unet" else AttentionUNet
    model = cls(in_channels=spec["in_channels"], num_classes=NUM_CLASSES,
                base_filters=BASE_FILTERS).cpu()
    model.load_state_dict(state, strict=True)
    if not all(torch.isfinite(t).all().item() for t in state.values()):
        raise ValueError(f"Non-finite checkpoint tensors: {model_id}")
    model.eval()
    with path.open("rb") as handle:
        digest = hashlib.file_digest(handle, "sha256").hexdigest() if sys.version_info >= (3, 11) else _hash(handle)
    metadata = {
        "model_id": model_id, "path": path.as_posix(), "bytes": path.stat().st_size,
        "sha256": digest, "architecture": cls.__name__, **spec,
        "state_dict_keys": list(state), "epoch": int(checkpoint["epoch"]),
        "training_framework_version": "not stored in checkpoint",
    }
    return model, metadata


def _hash(handle):
    digest = hashlib.sha256()
    for chunk in iter(lambda: handle.read(1024 * 1024), b""):
        digest.update(chunk)
    return digest.hexdigest()


def prepare_slice(volumes, slice_index):
    """Original float32 volume normalization, XY slice, linear resize, NCHW.

    Volumes must already be ordered FLAIR, then optionally T1ce. No tumour filter.
    """
    if len(volumes) not in (1, 2):
        raise ValueError("Expected FLAIR or FLAIR + T1ce")
    shape = np.shape(volumes[0])
    if len(shape) != 3 or not all(shape):
        raise ValueError("Expected nonempty 3D volumes")
    if not 0 <= slice_index < shape[2]:
        raise ValueError("Slice index outside volume")
    channels = []
    for volume in volumes:
        volume = np.asarray(volume, dtype=np.float32)
        if volume.shape != shape or not np.isfinite(volume).all():
            raise ValueError("Volumes must have matching shapes and finite voxels")
        channels.append(z_score_normalise(volume)[:, :, slice_index])
    resized = cv2.resize(np.stack(channels, axis=-1), (IMAGE_SIZE, IMAGE_SIZE),
                         interpolation=cv2.INTER_LINEAR)
    if resized.ndim == 2:
        resized = resized[:, :, None]
    return torch.from_numpy(np.ascontiguousarray(resized.transpose(2, 0, 1))).unsqueeze(0)


def read_volumes(flair, t1ce):
    """Load a local aligned pair without reorientation or resampling."""
    import nibabel as nib
    images = [nib.load(str(path)) for path in (flair, t1ce)]
    if images[0].shape != images[1].shape or not np.allclose(
        images[0].affine, images[1].affine, rtol=0, atol=1e-5
    ):
        raise ValueError("FLAIR and T1ce geometry must match")
    return [image.get_fdata().astype(np.float32) for image in images]


def verify(model, tensor, warmup=2, repeats=5):
    if warmup < 1 or repeats < 1:
        raise ValueError("Warm-up and repeats must be positive")
    timings = []
    with torch.inference_mode():
        for _ in range(warmup):
            model(tensor)
        for _ in range(repeats):
            start = time.perf_counter()
            logits = model(tensor)
            timings.append((time.perf_counter() - start) * 1000)
            if tuple(logits.shape) != (1, 4, IMAGE_SIZE, IMAGE_SIZE):
                raise ValueError("Unexpected output shape")
            if not torch.isfinite(logits).all():
                raise ValueError("Non-finite logits")
        labels = logits.argmax(dim=1).unique().tolist()
    if not set(labels) <= {0, 1, 2, 3}:
        raise ValueError("Unexpected internal labels")
    return {"input_shape": list(tensor.shape), "output_shape": list(logits.shape),
            "finite_logits": True, "internal_labels": labels,
            "forward_ms": timings, "median_forward_ms": float(np.median(timings)),
            "warmup": warmup, "repeats": repeats}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint-dir", type=Path, default=Path(CHECKPOINT_DIR))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--flair", type=Path)
    parser.add_argument("--t1ce", type=Path)
    parser.add_argument("--slice", type=int, default=1)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()
    if bool(args.flair) != bool(args.t1ce):
        parser.error("Supply both --flair and --t1ce to verify all four models")
    if min(args.threads, args.warmup, args.repeats) < 1:
        parser.error("threads, warmup and repeats must be positive")
    torch.set_num_threads(args.threads)
    torch.manual_seed(42)
    synthetic = args.flair is None
    if synthetic:
        rng = np.random.default_rng(42)
        volumes = [rng.uniform(0, 100, (240, 240, 3)).astype(np.float32) for _ in range(2)]
        for volume in volumes:
            volume[:30] = 0
    else:
        volumes = read_volumes(args.flair, args.t1ce)
    report = {"input_kind": "synthetic; not MRI validation" if synthetic else "local NIfTI",
              "phase0_accepted": False, "python": sys.version, "platform": platform.platform(),
              "processor": platform.processor(), "torch": torch.__version__,
              "numpy": np.__version__, "opencv": cv2.__version__, "threads": args.threads,
              "latency_scope": "CPU model forward only; excludes preprocessing and loading",
              "models": [], "errors": {}}
    for model_id, spec in EXPERIMENTS.items():
        try:
            model, metadata = load_checkpoint(model_id, args.checkpoint_dir)
            tensor = prepare_slice(volumes[:spec["in_channels"]], args.slice)
            metadata["prediction"] = verify(model, tensor, args.warmup, args.repeats)
            metadata["zero_input"] = verify(model, torch.zeros_like(tensor), 1, 1)
            report["models"].append(metadata)
            print(f"PASS {model_id}: strict CPU load, finite predictions and zero-input smoke")
            del model
        except Exception as exc:
            report["errors"][model_id] = f"{type(exc).__name__}: {exc}"
            print(f"FAIL {model_id}: {report['errors'][model_id]}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return 1 if report["errors"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
