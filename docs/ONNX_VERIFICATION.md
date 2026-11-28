# ONNX FP32 export and parity

Status: implementation prepared; actual export/runtime verification is blocked until
ONNX dependencies are installed. Do not treat the comparison unit tests as evidence
that the trained models export or match ONNX Runtime.

Run from the repository root in a separate PowerShell window:

```powershell
conda run -n MLOPS_Vehicle_Prediction python -m pip install onnx onnxruntime onnxscript
conda run -n MLOPS_Vehicle_Prediction python src/onnx_verification.py --output-dir outputs/verification/phase3_run1 --flair data/phase0_sample/flair.nii --t1ce data/phase0_sample/t1ce.nii
conda run -n MLOPS_Vehicle_Prediction python -m unittest discover -s tests -v
```

Use a new output directory on each run; existing directories/artifacts are rejected.
All four existing checkpoints load strictly on CPU through the original loader.
No training, architecture edits, quantization or web application backend changes occur.
The output directory contains four `.onnx` files if export succeeds, plus `parity.json`
with versions, checkpoint/model hashes, byte sizes, per-case comparison details and
errors. Exit code 0 means all four model comparisons passed; any error or mismatch
returns 1. Synthetic-only runs are supported by omitting both MRI arguments, but
must not be represented as MRI validation.

## Contract and acceptance criteria

- FP32, opset 18, fixed batch 1 and fixed 128x128 spatial dimensions. Each graph has
  one input named `image`, with 1 or 2 channels, and raw output named `logits` with
  4 channels. FLAIR precedes T1ce. Normalization/resizing remain outside the graph
  and reuse `prepare_slice` unchanged.
- Uses the PyTorch dynamo exporter with embedded weights and ONNX checker validation.
  Checkpoint SHA256 and input/output contracts are included in graph metadata.
- Runs ONNX Runtime explicitly on CPU, one intra-op thread by default and one
  inter-op thread. PyTorch thread count uses the same `--threads` value.
- Predeclared numeric criterion: every logit must satisfy
  `abs(onnx - pytorch) <= 1e-4 + 1e-4 * abs(pytorch)`.
- Both outputs must be finite FP32 with shape `(1,4,128,128)`.
- Argmax masks must agree exactly (100%). Any disagreement fails, even if logits
  meet numeric tolerance. Counts and reference top-two-class margins at changed
  pixels are reported for investigation; discrepancies are not suppressed.
- Inputs: zero, constant and deterministic random tensors; with the local MRI,
  slices 50, 66, 85 and tumour-free slice 113 by default. These are representative
  smoke cases, not population evaluation. `--slices` can select other indices.

The tiny export/runtime integration test explicitly skips if dependencies are missing.
The CLI never reports acceptance when dependencies are absent. Runtime parity on all
four trained models must be run separately using the command above.

No performance improvement or Dice/IoU is claimed. Repeated CPU benchmarks and
labeled quality comparison are the next Phase 3 increment after parity is resolved.

Implementation references: [PyTorch 2.14 ONNX export](https://docs.pytorch.org/docs/2.14/onnx.html)
and [ONNX Runtime Python API](https://onnxruntime.ai/docs/api/python/api_summary.html).
