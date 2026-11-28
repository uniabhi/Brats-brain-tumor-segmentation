# Full-volume evaluation on historical test cases

The evaluator uses the same CPU preprocess, segmentation, and native-grid
mask reconstruction as the app. It evaluates the original PyTorch checkpoints
and the corresponding FP32 ONNX exports on the same cases.

## Run locally

The command requires the local BraTS archive, all four historical
`*_patient_results.csv` files, the original checkpoints, and the
[verified ONNX exports](ONNX_VERIFICATION.md). Run from the repository root:

```powershell
conda run --no-capture-output -n MLOPS_Vehicle_Prediction python -X utf8 src/evaluate_cohort.py --archive archive.zip --results-dir outputs/results --onnx-dir outputs/verification/phase3_onnx_run2 --output-dir outputs/verification/heldout_new --cases 3 --seed 42 --threads 1
```

Use a fresh output directory under ignored `outputs/`. Increase `--cases` to
run a larger cohort. You can set `--checkpoint-dir` to override
`outputs/checkpoints`. With the current historical reports, `--cases 55`
selects the entire eligible group after excluding the previous smoke case.
The runtime grows with the number of volumes and models.

## Pause and resume a long run

For a run with a planned stopping point, add `--max-pairs 12` to evaluate
up to 12 new model–case pairs. Repeat the original command with `--resume`
to continue from the next pair. Use the same output directory, case count,
seed, thread count, and input artifacts. Omit `--max-pairs` on the resume
command to run through the end of the cohort.

The evaluator saves each completed pair as a separate JSON file under
`pairs/`. It saves the manifest with the ordered case IDs, archive member
signature, checkpoint and ONNX digests, and environment settings. A lock
prevents two processes from writing to the same run. If a process is stopped
mid-pair, the next invocation repeats that pair. Runs made before the
per-pair format require a new output directory.

## Protocol

- A case must have WT, TC, and ET rows in all four historical test reports.
  The first case in the original U-Net FLAIR report is excluded because it
  supplied the earlier smoke-test volume. Selection samples the sorted
  remaining case IDs without replacement with a fixed seed. These reports
  document historical test membership. Training membership was not
  independently reconstructed.
- Each selected case must have one FLAIR, T1ce, and segmentation file. The
  evaluator checks shape, affine, finite data, and BraTS label values. It
  extracts those three files to a temporary directory per case, then removes
  them after loading. No predicted volumes are saved.
- All axial slices are processed. The evaluator compares mask voxels on the
  original grid and computes WT, TC, and ET Dice and IoU for each case with
  the project's overlap conventions. Reported means weight cases equally.
- Both backends use the same CPU thread count and a batch size of one. Each
  model is warmed up on one synthetic slice. The first backend alternates
  across model and case pairs. Processing time covers normalization, model
  calls, and native-grid reconstruction. Archive extraction, load time,
  scoring, and HTTP transfer are outside that interval. Each case is timed once.

`cohort.json` records the selected IDs and run parameters. Check the number
of `pairs/*.json` files for progress. On completion, `cases.jsonl` combines
the scores, times, and voxel disagreement, and `summary.json` contains
cohort-level counts and metrics. Keep the per-case files and NIfTI data local.

## Three-case pilot

The four historical test tables shared 56 cases. The pilot used seed 42 to
select three of the 55 eligible cases after excluding the earlier smoke case.
Each volume contained 155 axial slices at 240 × 240. The run used one CPU
inference thread per backend on Windows with PyTorch 2.14.1+cpu and ONNX Runtime
1.23.2. The table reports unweighted means over three complete 3D masks and
median processing time per volume.

| Model | WT Dice | TC Dice | ET Dice | WT IoU | TC IoU | ET IoU | PyTorch (s) | ONNX (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| U-Net / FLAIR | 0.8561 | 0.7229 | 0.3539 | 0.7507 | 0.5733 | 0.2237 | 16.53 | 11.76 |
| U-Net / FLAIR + T1ce | 0.8583 | 0.8332 | 0.6240 | 0.7554 | 0.7155 | 0.4590 | 16.72 | 11.50 |
| Attention U-Net / FLAIR | 0.8479 | 0.6707 | 0.3260 | 0.7395 | 0.5049 | 0.1997 | 18.02 | 11.80 |
| Attention U-Net / FLAIR + T1ce | 0.8611 | 0.8134 | 0.6702 | 0.7586 | 0.6902 | 0.5098 | 18.53 | 11.82 |

PyTorch and ONNX matched in all 12 model–case pairs, with zero differing
voxels across 107,136,000 label comparisons. The listed Dice and IoU scores
therefore apply to both backends. ONNX median processing time was 29–36%
lower across configurations in this run.

These are pilot results from three historical test cases. The original
research table uses a different protocol that averages selected 2D slices
within patients. Larger-cohort quality and latency estimates remain open.
