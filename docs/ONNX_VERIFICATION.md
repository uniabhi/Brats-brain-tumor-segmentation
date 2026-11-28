# ONNX FP32 export and parity

Status: all four trained models exported and passed runtime parity on 2026-11-28.
The local report is `outputs/verification/phase3_onnx_run2/parity.json`:
`passed: true`, no errors, seven cases per model (28 comparisons total).
Each case passed the predeclared logit tolerance and exact argmax-mask agreement.
This is one-case MRI plus synthetic smoke verification, not population validation.

Versions: PyTorch 2.14.1+cpu, NumPy 2.2.6, ONNX 1.23.2, ONNX Runtime 1.23.2,
ONNX Script 0.7.2. Exported graph sizes: U-Net FLAIR 31,133,420 bytes, U-Net paired
31,134,577 bytes, Attention U-Net FLAIR 31,548,829 bytes, Attention U-Net paired
31,549,986 bytes. Models and detailed reports remain local in ignored outputs.

The first attempt failed when Windows console encoding could not print the
exporter's checkmark. Running Python with `-X utf8` resolved that logging issue;
no model, preprocessing, exporter code or acceptance threshold was changed.

Run from the repository root in a separate PowerShell window:

```powershell
conda run -n MLOPS_Vehicle_Prediction python -m pip install onnx onnxruntime onnxscript
conda run -n MLOPS_Vehicle_Prediction python -X utf8 src/onnx_verification.py --output-dir outputs/verification/phase3_new_run --flair data/phase0_sample/flair.nii --t1ce data/phase0_sample/t1ce.nii
conda run -n MLOPS_Vehicle_Prediction python -X utf8 -m unittest discover -s tests -v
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

The suite run after installation had 36 passing tests and zero skips in 29.695
seconds. The [CPU benchmark guide](CPU_BENCHMARK.md) documents the matched
timing protocol and the separate full-volume comparison against ground truth.

Implementation references: [PyTorch 2.14 ONNX export](https://docs.pytorch.org/docs/2.14/onnx.html)
and [ONNX Runtime Python API](https://onnxruntime.ai/docs/api/python/api_summary.html).
