# Implementation status

## Full 55-case evaluation verified (2026-11-28)

The evaluator completed 220 model–case pairs across all 55 eligible
historical test cases. It recorded zero differing mask voxels across
1,964,160,000 comparisons. Recomputed the per-model Dice and IoU means and
the timing medians from the saved pairs and checked them against the final
summary. ONNX median processing time was 23–35% lower on the two-thread
local CPU run. The README and [evaluation guide](HELD_OUT_EVALUATION.md)
contain the aggregate tables and protocol. The scans and results by case
are retained locally.

## Full-volume pilot on historical test cases (2026-11-28)

Added a paired evaluator for local BraTS archive volumes. The four historical
test reports shared 56 cases. The pilot selected three with seed 42 after
excluding the previous smoke case. Each model processed every slice on both
backends. All 12 paired masks matched exactly, and ONNX median volume
processing time was 29–36% lower. The aggregate results and reproduction
command are in the [held-out evaluation guide](HELD_OUT_EVALUATION.md).
The case IDs, scores by case, timing records, and scans stayed local.

## Optional ONNX backend in FastAPI (2026-11-28)

Added startup selection for the ONNX CPU runtime and a Docker target with
the optional dependency. The API exposes the active backend and checks ONNX
model identity, checkpoint hash metadata, and the FP32 slice signature.
The app reuses the preprocessor and full-volume reconstruction pipeline.

The local suite passed 41 tests. Both Docker backends passed the Chrome
upload, overlay, and download flow. All four original checkpoint/export
pairs returned identical masks on the synthetic input. The matched loopback
comparison reported 7–29% lower slice medians and 20–32% lower volume
medians under ONNX. See the [API results](CPU_BENCHMARK.md#end-to-end-fastapi-comparison)
for the timing protocol and scope.

## Responsive viewer verification (2026-11-28)

Stacked the original and predicted slices on screens up to 400 px wide.
On tablets, aligned both images and removed the unused space caused by the
taller upload panel. Added a phone shortcut to the slice explorer and enlarged
the touch controls.

Verified Chrome at 320, 390, 768, and 1328 px with the synthetic MRI inputs and
a trained checkpoint. Checked for horizontal overflow and exercised upload,
prediction, ground truth, region filtering, and overlay opacity. At 390 px,
touch slice selection and full-volume download passed. The downloaded mask
preserved shape, affine, and BraTS labels. Changing models cleared the prior
download link. Phone and tablet testing used Chromium device emulation.

## Phase 5 demo walkthrough (2026-11-28)

Added a reproducible generator for the synthetic inputs shown in the README
screenshot and GIF. Verified offline generation in the Docker image and
checked that the generated voxel arrays match the capture's inputs. With the
trained checkpoint mounted read-only, the container returned a slice overlay
and a full-volume NIfTI mask with the original shape and affine. The generated
volumes and mask remain in ignored local output directories.

## Phase 4 Docker and CI (2026-11-28)

Added a Linux CPU image for the FastAPI demo using Python 3.11, CPU PyTorch,
and pinned direct dependencies. The image runs as a non-root user. Checkpoints
and optional demo MRI are available through read-only host mounts. The Docker
build context uses a source allowlist. The GitHub Actions workflow builds the
test and production targets, runs the full test suite with four disposable
checkpoints, and checks the running production image without data mounts.

Both targets built locally and Docker's build checks passed. The offline test
container passed **37 tests with zero skips**, including the synthetic ONNX
export and runtime check. The production container passed homepage, health,
model inventory, and missing-demo checks without mounts. With both read-only
mounts, a local MRI slice prediction and all four models' NIfTI downloads
passed. The download smoke checks used a two-slice synthetic volume with
the original trained checkpoints and verified output shape, affine, and
label range. Verified the production filesystem and non-root user.

Workflow YAML was checked locally. Follow hosted results in
[GitHub Actions](https://github.com/uniabhi/Brats-brain-tumor-segmentation/actions/workflows/ci.yml).
See the [Docker guide](DOCKER.md) to run the same checks locally.

## Phase 3 completed locally (2026-11-28)

Added `src/compare_backends.py` for paired CPU timings and labeled volume
comparison. It verifies ONNX checkpoint provenance and uses the shared
preprocessing and mask reconstruction code for both backends. A regression
test checks that equal Dice and IoU scores cannot hide differing masks.

The comparison CLI exited 0. All four model configurations passed the 16
timed-slice parity checks and had zero backend mask differences across
8,928,000 voxels per model. ONNX Runtime median forward latency was 37–43%
lower in the matched run, using 40 timed passes per backend and model.
Host activity was uncontrolled, and the scores come from one labeled case.
The [benchmark guide](CPU_BENCHMARK.md) records the protocol, latency table,
and full-volume Dice and IoU. The detailed JSON stays in ignored outputs.

The full test suite passed with 37 tests and zero skips. Docker and CI
remain the next project phase.

## Phase 3: four-model ONNX parity verified (2026-11-28)

Confirmed user-installed ONNX 1.23.2, ONNX Runtime 1.23.2 and ONNX Script 0.7.2
in the existing environment. First export attempt (`phase3_onnx_run1`) failed on
Windows console encoding of the exporter's checkmark. Re-ran the existing CLI
with `python -X utf8`, preserving that failed report and using a new directory.

`outputs/verification/phase3_onnx_run2/parity.json`: **passed true, no errors**;
four FP32 opset-18 models exported, seven comparisons each, 28 total. Each model
passed zero/constant/random inputs and local MRI slices 50/66/85/113. All logits
met the original atol=1e-4/rtol=1e-4, all argmax masks agreed exactly. No criteria,
preprocessing, architecture, or model code changed. This covers smoke cases from
one MRI case, not population validation. Models/reports remain ignored locally.

Reran `python -X utf8 -m unittest discover -s tests -v`: **36 passed, 0 skipped**,
29.695 seconds, exit 0, including the actual ONNX export/runtime integration test.
Updated README, ONNX verification and CPU benchmark documentation; diff check
passed. Phase 3 remains in progress: matched PyTorch/ONNX CPU benchmarks and
labeled quality comparisons remain pending. Desktop Phase 2 acceptance is
unchanged, with mobile visual QA still outstanding.

## Phase 3 increment: repeatable PyTorch CPU baseline (2026-11-28)

Added `src/benchmark_inference.py`, reusing strict checkpoint loading,
`prepare_slice`, and the existing validated forward timing loop. Records all four
models over four MRI slices, raw timings, mean/median/p95, forward throughput,
checkpoint bytes/hash and parameter counts. Existing output directories are
refused; failures yield nonzero exit and explicit report errors. No API,
preprocessing, model architecture or trained weights were changed.

Added four tests for statistics/throughput, invalid timing values, invalid slice
selection, warm-up exclusion and inference mode. Targeted tests: 4 passed.
Full suite: **36 run, 35 passed, 1 skipped**, 11.963 seconds, exit 0. The ONNX
runtime smoke test still skips because onnx/onnxruntime/onnxscript are absent.

Executed the new CLI twice with the local MRI pair, defaults of three warm-ups
and ten timed passes per slice. Run 1 overlapped with tests; repeated after tests
finished and used only `outputs/verification/phase3_cpu_run2` for reporting.
Run 2: all four models completed, 40 measured passes per model, JSON and CSV
checked. Median forward ms: U-Net FLAIR 101.52, U-Net paired 101.96, Attention
FLAIR 109.93, Attention paired 118.23. See `docs/CPU_BENCHMARK.md` for full results,
scope, variability and reproduction command. `git diff --check` passed.

Updated README with a link to the benchmark guide, preserving its historical
single-slice timing table. Outputs remain ignored; no private data was uploaded.
Phase 3 remains in progress: ONNX export/parity, matched ONNX benchmarking and
labeled quality comparisons are pending. Mobile visual QA remains outstanding.

## Phase 3 resumption check (2026-11-28)

Confirmed that the next unfinished core phase is ONNX FP32 export/parity and CPU
benchmarking. Phase 2 desktop acceptance remains as documented below; mobile visual
QA is still outstanding. The root PROJECT_MASTER.md and AGENTS.md are currently
absent; the previously supplied project instructions were retained for this work.

Reran `python -m unittest discover -s tests -v` using the existing
`MLOPS_Vehicle_Prediction` interpreter: **32 tests run, 31 passed, 1 skipped**,
13.284 seconds, exit 0. The skip is the ONNX export/runtime smoke test because
`onnx`, `onnxruntime`, and `onnxscript` are still missing. Existing checkpoint,
API, and volume tests passed; no retraining or preprocessing changes were made.

Attempted workspace-local dependency installation into `.phase0-deps`, including
an explicit PyPI index and isolated pip invocation. Each attempt returned
`No matching distribution found for onnx`; no successful installation or new
export/parity result is claimed. The precise package-index/network cause remains
unresolved. Next: install these dependencies from the user's PowerShell in the
existing environment, then run the documented four-model MRI parity command with
a new output directory. Keep the predeclared numeric/mask criteria unchanged.

## README results update (2026-11-28)

Added four-model historical mean Dice/IoU results from the existing local summary
JSON files to the root README, plus relative ET improvements and previously
recorded single-case CPU timings. Clearly separated historical evaluation from
local inference measurements and documented slice filtering, aggregation, and
false-positive limitations. No private images, per-patient records, checkpoints,
archive, or dissertation documents were added. Checked all 24 rounded score
entries against the summaries and checked the relative improvement calculations;
ran `git diff --check`. Documentation only: no training, evaluation, or runtime
test suite was rerun. ONNX benchmarking and full portfolio work remain pending.

## Initial GitHub overview (2026-11-28)

Added a root `README.md` with the four model configurations, current application
features, local prerequisites, documentation links, and publication exclusions.
Checked relative documentation links and reviewed claims against the existing
application guide and phase log. Documentation-only change; no model or runtime
tests were rerun. Full portfolio documentation, portable packaging, Docker, and CI
remain pending; this overview does not complete Phase 5.

Updated: 2026-11-27 (real-data verification completed). Scope: Phase 0 verified; Phase 1 API and initial web viewer implemented. Research demonstration, not clinical software.

## Initial repository audit (before archive restoration)

- Read PROJECT_MASTER.md and root AGENTS.md completely before implementation.
- Found original training, evaluation, visualization, model definitions, preprocessing,
  four checkpoint files, saved histories, patient-level result tables and figures.
  Existing research results are historical artifacts, not newly reproduced metrics.
- No README, dependency manifest, existing test suite, API, viewer, volume export,
  ONNX pipeline, Dockerfile or CI configuration was found.
- `git status --short` failed: this directory has no Git repository metadata.
  Uncommitted changes cannot be identified through Git. No Git initialization was performed.
- No raw NIfTI or processed sample dataset found. User confirmed deleting the >50 GB
  raw/processed dataset. Old absolute dataset locations in `src/config.py` are stale;
  the referenced raw-data directory does not exist. Paths were not rewritten.
- The default Anaconda Python has a PyTorch DLL initialization failure. Per user
  instruction, subsequent verification uses `MLOPS_Vehicle_Prediction`:
  Python 3.10.19, torch 2.14.1+cpu, NumPy 2.2.6, OpenCV 5.0.0.
- NiBabel and Albumentations are unavailable. An attempted workspace-local dependency
  installation failed because network socket access was denied. No shared environment
  packages were modified. ONNX/ONNX Runtime execution has not been attempted.

## Phase log

| Component | Status | Evidence / remaining work |
| --- | --- | --- |
| Original architectures and preprocessing inspection | Completed | Exact source inspected; contract below |
| Four-checkpoint inventory and strict CPU loading | Completed | All four passed; report contains SHA256, sizes, keys, epoch, architecture |
| Synthetic slice and zero-input inference | Completed | Four models, finite logits, expected shape and valid labels |
| Faithful preprocessing regression tests | Completed | Original array functions reused unchanged; seven tests passed |
| Single-slice CPU timing | Completed | Real MRI: two warm-ups, five repetitions, one CPU thread; results below |
| Authorized MRI prediction and ground-truth visual check | Completed | Aligned sample extracted locally; all four models checked on slices 66 and 113 |
| Phase 0 acceptance | Completed | Four strict loads, real predictions, geometry/labels, visual inspection and timing verified; limitations below |
| Phase 1 API | Completed | Slice prediction and validation for all four configurations; baseline recheck: 17 tests passed |
| Phase 2 volume inference/export and viewer | Completed for desktop demo; mobile QA pending | Four-model volume checks, user-confirmed viewer/download flow, and exported-mask visual review passed; mobile layout not verified |
| Phase 3 ONNX export/parity/benchmarking | In progress; runtime blocked | Export/parity command and comparison tests prepared; dependencies unavailable; no ONNX parity or speedup claims |
| Phases 4–5: Docker/CI, portfolio | Not started | No Dockerfile, CI or root README found |
| Phase 6 optional infrastructure/optimization | Not started | Deferred |
| Phase 7 additional training/GenAI/Kubernetes | Not started | Out of current scope |

## Verified model mapping

All paths are under `outputs/checkpoints/`. Architectures use explicit
`base_filters=32` (class defaults are 64 and must not be used), four output classes,
and the original modules. Checkpoints contain model and optimizer state, epoch,
historical history and best Dice; training framework version is not stored.

| ID | Model / modalities | Filename | Bytes | State keys | Saved epoch | Median forward ms |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| M1 | U-Net / FLAIR | unet_flair_best.pth | 93275222 | 118 | 15 | 90.32 |
| M2 | U-Net / FLAIR,T1ce | unet_flair_t1ce_best.pth | 93285112 | 118 | 39 | 89.20 |
| M3 | Attention U-Net / FLAIR | attunet_flair_best.pth | 94396824 | 190 | 18 | 99.89 |
| M4 | Attention U-Net / FLAIR,T1ce | attunet_flair_t1ce_best.pth | 94403006 | 190 | 19 | 102.09 |

Timing: one CPU thread, batch size one, two warm-ups, five measured forward passes,
synthetic inputs only. Excludes loading and preprocessing. Not a quality benchmark,
speedup claim, or representative MRI performance result. Environment and each repeat
are recorded in `outputs/verification/phase0_synthetic.json` alongside full hashes
and state-dictionary key inventories. Hashes fingerprint current files; no historical
reference hashes were supplied to establish provenance independently.

## Original preprocessing contract

1. Load MRI data and cast to float32. No reorientation or axis transpose before slicing.
2. Normalize each full modality volume independently with mean/std of voxels **> 0**.
   Nonpositive voxels become zero when positive voxels exist. If no positive voxels
   exist, original code returns the unchanged float32 volume, including negatives.
   If std is zero, use 1.0. These original edge behaviors are preserved.
3. Select `volume[:, :, slice_index]` (axis 2). Stack FLAIR then T1ce when required.
4. Resize to 128 by 128 with OpenCV `INTER_LINEAR`; restore the singleton channel
   dropped by OpenCV, then HWC to CHW and add batch dimension: float32 NCHW.
5. No augmentation or tumour-pixel filtering in verification. Original research
   extraction excludes slices with fewer than 50 tumour pixels; that is not an
   inference requirement. Zero-input checks establish execution only, not specificity.
6. Raw model output is logits; argmax over channel axis produces internal 0/1/2/3.
   Original labels map 0/1/2/4 to 0/1/2/3. Inverse mapping is therefore 3 to 4;
   the Phase 2 local command now exports this inverse mapping. WT={1,2,3}, TC={1,3}, ET={3} internally.

Normalization and label remapping were moved verbatim from `dataset.py` to
`preprocessing.py`, with public imports retained in `dataset.py` for existing callers.
SHA256 of the moved function text:
`7c39c7c6da120e4631c92529fe06be6e5f1a609ca550ee482d70335a80459f9f`.
No architecture, training loop, checkpoint or historical result was overwritten.
The full legacy dataset pipeline cannot currently be imported without its missing dependencies.

## Changes and validation

- Added `src/preprocessing.py`: original shared array functions.
- Updated `src/dataset.py`: import those functions at their previous public names.
- Added `src/verify_checkpoints.py`: restricted checkpoint deserialization with a
  narrow NumPy scalar/dtype allowlist for historical metadata, `strict=True`, CPU,
  `eval()`, `inference_mode()`, finite checks, SHA256 inventory and repeated timing.
  No fallback to unrestricted pickle or training. Requires PyTorch safe_globals support.
- Added `tests/test_phase0.py`: normalization edges, label map, full-volume rather
  than per-slice normalization, channel order, deterministic output, shape/dtype,
  invalid input rejection, all four real checkpoint loads and incompatible-channel rejection.
- Added `outputs/verification/phase0_synthetic.json`: actual local run evidence.
- Added this status document.

Executed from repository root in PowerShell:

```powershell
conda run -n MLOPS_Vehicle_Prediction python src/verify_checkpoints.py --output outputs/verification/phase0_synthetic.json
conda run -n MLOPS_Vehicle_Prediction python -m unittest discover -s tests -v
```

Execution used the equivalent direct interpreter path
`C:\Users\uniab\anaconda3\envs\MLOPS_Vehicle_Prediction\python.exe`.
Verification: **4/4 models passed**, command exit 0. Tests: **7 passed, 0 skipped**,
2.552 seconds, command exit 0. No prior test suite existed for a baseline run.
The optional NIfTI reading branch is not yet tested because NiBabel and MRI fixtures
are unavailable. No new Dice/IoU or clinical performance claims are made.

## Real-data follow-up

The user restored `archive.zip` in the project root. It is 4,468,570,941 bytes,
with 2,345 NIfTI entries and approximately 42.8 GB total uncompressed content.
Only three files from one case listed in the saved test-result CSV were extracted
into `data/phase0_sample/`: `flair.nii`, `t1ce.nii`, `seg.nii` (~44.65 MB).
The full archive was not extracted; CRC checking occurred for the selected members,
not for every archive member. No data was uploaded or checkpoints retrained.
The source case was selected from the first row of
`outputs/results/unet_flair_patient_results.csv`; this is historical test-membership
evidence, not an independent reconstruction of the original split.

NiBabel 5.3.2 was installed successfully with `--no-deps` in
`MLOPS_Vehicle_Prediction` after network access became available. Albumentations
remains absent; the full legacy training dataset pipeline was not run.

Verified input shapes: all `(240, 240, 155)`; FLAIR/T1ce/label affines match;
label values are exactly `{0,1,2,4}`. All four models loaded strictly on CPU and
produced finite `(1,4,128,128)` logits using the original preprocessing.
Slice 66 was selected by largest ground-truth tumour area for a reproducible
visual smoke check. Slice 113 was selected as the tumour-free slice with the most
positive FLAIR voxels. This deliberate selection is not an unbiased quality benchmark.

| Model | Median forward latency, slice 66 (ms) | False-positive pixels on slice 113 |
| --- | ---: | ---: |
| U-Net / FLAIR | 94.17 | 0 |
| U-Net / FLAIR+T1ce | 95.81 | 0 |
| Attention U-Net / FLAIR | 122.12 | 14 |
| Attention U-Net / FLAIR+T1ce | 113.43 | 6 |

Timing uses one CPU thread, batch 1, two warm-ups and five repetitions, forward
only. Pixel counts are at model resolution 128x128. Both Attention U-Nets produced
small edema-class false positives on the tumour-free slice. No thresholds or
postprocessing were added to hide these errors. These observations do not estimate
population specificity, Dice, IoU or clinical accuracy.

Visually inspected `outputs/verification/phase0_comparison.png`: predicted tumour
regions occupy the corresponding ground-truth location on slice 66, with visible
boundary and class differences; small Attention U-Net false positives are visible
on slice 113. Display arrays are transposed consistently for viewing only.
Overlay colors: red=internal 1, green=internal 2, blue=internal 3 (BraTS 4).
The preview is a local research artifact, not an authorized public screenshot.

Additional changes:
- Added `scripts/inspect_phase0_sample.py` for repeatable local visual evidence.
- Added `tests/test_nifti_inputs.py` for aligned `.nii`/`.nii.gz` pairs,
  affine mismatch, shape mismatch and malformed NIfTI rejection.
- Generated `outputs/verification/phase0_mri.json`, `phase0_visual_checks.json`
  and `phase0_comparison.png`.
- Updated this status document; existing inference/model code was unchanged.

Executed with the selected environment's direct Python executable:

```powershell
conda run -n MLOPS_Vehicle_Prediction python src/verify_checkpoints.py --flair data/phase0_sample/flair.nii --t1ce data/phase0_sample/t1ce.nii --slice 66 --output outputs/verification/phase0_mri.json
conda run -n MLOPS_Vehicle_Prediction python scripts/inspect_phase0_sample.py --sample-dir data/phase0_sample --output-dir outputs/verification
conda run -n MLOPS_Vehicle_Prediction python -m unittest discover -s tests -v
```

Results: **4/4 real-MRI checkpoint verifications passed**, visual-check script passed,
**9 tests passed, 0 skipped**, 2.480 seconds. Verification and test processes exited 0.
`phase0_mri.json` retains the verifier's conservative `phase0_accepted: false`
placeholder: the command does not automatically perform or certify visual review.
This document records Phase 0 acceptance after that separate review, limited to
one case and the checks above. Full-volume inference and population evaluation
remain pending. Historical library versions were not saved, so bitwise equality
with the original training environment has not been established.

## Phase 1 API and web interface iteration

Implemented a local FastAPI service and a custom responsive HTML/CSS/JavaScript
interface instead of Streamlit, to support the requested visual design without
introducing a separate frontend framework. Original model and preprocessing code
is reused unchanged. Models load lazily, with CPU inference serialized and cached.

Features: health and model inventory; validated slice prediction for all four models;
fixed local demo; FLAIR/T1ce/optional ground-truth upload; slice slider; prediction
and ground-truth views; overlay opacity and WT/TC/ET filters; measured forward timing;
conditional slice Dice; research design, class definitions and historical-result context.
No 3D export controls or fabricated inference results are shown.

Changes: added `app/api.py`, `app/__init__.py`, `app/web/index.html`,
`app/web/style.css`, `app/web/app.js`, `app/README.md`, `scripts/start_webapp.ps1`,
and `tests/test_api.py`; updated `.gitignore` to exclude local data, archive, weights,
outputs and caches. No models, training code or checkpoint contents were changed.

Validation:
- `python -m unittest discover -s tests -v`: **17 passed, 0 skipped**, 6.015 seconds.
  Includes all four real checkpoint models through the API on generated NIfTI inputs,
  malformed/empty/nonfinite/4D files, missing modality, bad model/slice, geometry,
  labels, compressed/expanded limits and unavailable-checkpoint errors.
- Fixed a Windows temporary-file cleanup failure observed by the first API test run:
  disable NiBabel mmap for request-local files. Rerun passed.
- `node --check app/web/app.js`: passed.
- Running Uvicorn on localhost: home/static requests returned 200; `/demo` using
  the real aligned sample and U-Net FLAIR+T1ce slice 66 returned 200 with finite
  predictions, metrics and measured forward time. This is a smoke check, not a benchmark.
- Browser automation failed with **browser access host unavailable**. Desktop/mobile
  rendering and UI interaction QA remain unverified; do not claim visual QA passed.

See `app/README.md` for startup, a six-step demonstration, API requests, exact installed
versions and limits. No external publication was performed. Preview server was stopped
at handoff; use `scripts/start_webapp.ps1` to start it again. The local CPU service has
no authentication and must remain bound to localhost. No full dataset was extracted.

## Phase 2 increment: local full-volume inference and export (2026-11-27)

Read PROJECT_MASTER.md and AGENTS.md completely and inspected the existing API,
preprocessing, checkpoint loader, tests and application README before changes.
The older dependency/missing-data statements above describe the initial audit;
the selected environment now successfully runs NiBabel, PyTorch and the API tests.
There is still no Git metadata or dependency manifest. Albumentations is not needed
by inference; the legacy dataset/training pipeline was not run. No training or upload
was performed, and no existing model, preprocessing or API implementation was changed.

Added `src/volume_inference.py`: a CPU command using the existing strict checkpoint
loader and original normalization. It normalizes each modality once, then constructs
the same 128x128 NCHW tensors as `prepare_slice`, with FLAIR before T1ce. Every axis-2
slice is processed, including empty and tumour-free slices. Discrete predictions are
restored to original XY dimensions with nearest-neighbour interpolation and mapped
to BraTS labels 0/1/2/4. Export retains affine, qform/sform matrices and codes, voxel
sizes and spatial units, and writes uint8 without inherited intensity scaling.
Existing output files are rejected rather than overwritten. This is a local-file
command; the API's upload limits do not apply to this command.

Added `tests/test_volume_inference.py`: exact tensor equality with the original
slice path for both channel configurations, all-slice coverage, nearest-neighbour
label restoration on non-square inputs, `.nii`/`.nii.gz` geometry round-trips with
nontrivial axis orientation and spacing, input/output validation and nonfinite-logit
rejection. Updated `app/README.md` with the local command and remaining integration work.

Validation with `C:/Users/uniab/anaconda3/envs/MLOPS_Vehicle_Prediction/python.exe`:

- Baseline `-m unittest discover -s tests -v`: **17 passed**, 0 skipped, 6.987 s.
- Phase 0 recheck on real sample slice 66: **4/4 passed**, strict CPU loads,
  finite predictions and zero-input checks; `outputs/verification/phase0_recheck.json`.
  The existing verifier's conservative visual-acceptance placeholder remains false;
  this run does not repeat or certify the prior visual review.
- After changes, `-m unittest discover -s tests -v`: **21 passed**, 0 skipped,
  7.953 s, exit 0.
- Ran the new CLI for all four configurations on the local `(240,240,155)` sample:
  **4/4 passed**, 155 slices each, output labels `{0,1,2,4}`, exit 0.
  Local masks: `outputs/verification/phase2/<model_id>.nii.gz`.
  Reloaded every mask and checked shape, affine, qform/sform matrices and codes;
  all passed. Independently predicted slices 66 and 113 using the existing
  `prepare_slice` path and checked exact equality with the restored volume slices
  for every model; all passed. Evidence: `outputs/verification/phase2/roundtrip_checks.json`.
  This is one-case integration evidence, not population quality evaluation or a new
  visual review. The CLI command is documented in `app/README.md`; repeat with new
  output filenames because overwriting is intentionally rejected.
- Environment metadata check: torch 2.14.1, NumPy 2.2.6, opencv-python 5.0.0.93,
  NiBabel 5.3.2, FastAPI 0.121.2. ONNX, ONNX Runtime and Albumentations are not
  installed. ONNX execution will require dependencies in its later phase.

## Next incremental step

Verify desktop/mobile interactions and manually inspect exported masks on multiple slices.
Phase 2 remains in progress until those checks pass. Preserve known false positives;
no thresholds or undocumented postprocessing were added. ONNX, benchmarking,
Docker/CI and portfolio documentation remain later phases.

## Phase 2 increment: API and viewer downloads (2026-11-27)

- Updated `app/api.py`: added `/predict-volume` and `/demo-volume` using the tested
  `predict_volume` and `export_mask` functions and existing cached CPU models. Upload
  validation now optionally retains a detached NIfTI spatial reference; existing slice
  return values and preprocessing remain unchanged. Downloads return gzip bytes,
  provenance/geometry/timing headers and no-store caching. Temporary input and export
  directories are cleaned before response delivery, including export failures. Busy
  volume requests receive 409 rather than queueing behind inference.
- Updated `app/web/index.html`, `app/web/app.js`, `app/web/style.css`; added
  `app/web/volume.js`: full-volume action, browser-local download link, separate measured
  timing/status, busy controls and stale-download invalidation on input changes.
  Existing slice viewer and conditional slice metrics remain available. No volume
  Dice is claimed and no new training, postprocessing or model changes were made.
- Added `tests/test_volume_api.py`: all four real checkpoints on small generated
  NIfTI volumes, downloadable gzip shape/labels/qform/sform/units, invalid inputs,
  file limits, missing models, busy responses, safe errors, demo fixtures and temporary
  directory cleanup on success and export failure. Updated `app/README.md` with API,
  viewer instructions and remaining limitations.
- Baseline: `python -m unittest discover -s tests -v`: **21 passed**, 7.537 s.
  After changes: **26 passed**, 0 skipped, 10.376 s, exit 0. Used the existing
  `MLOPS_Vehicle_Prediction` interpreter. `node --check app/web/app.js` and
  `node --check app/web/volume.js`: passed.
- Local Uvicorn started successfully on `127.0.0.1:8765`. Browser connector reported
  `The browser access host is unavailable`. Native Chrome inspection then stopped
  because Computer Use could not confidently determine the current URL to enforce
  policy. No browser clicks, rendered layout checks or download interaction were
  verified. Phase 2 acceptance remains pending these checks; automated API tests do
  not substitute for visual QA. The server was stopped after the attempted check.

## User-confirmed browser follow-up (2026-11-27)

The user started Uvicorn successfully and supplied logs showing HTTP 200 for the
page, static assets, `/demo` and `/demo-volume`. They then confirmed completing the
requested manual checks: downloading the `.nii.gz` mask, inspecting slices 66 and
113, comparing prediction/ground truth, testing region filters and opacity, and
changing models to clear the previous download link. This is user-reported browser
verification, not an automated browser test. The favicon 404 is cosmetic.

The desktop viewer/download flow is now confirmed. Mobile layout and visual inspection
of the exported NIfTI itself in spatial alignment with the source remain unverified.
Previously executed automated round-trip geometry and slice-equivalence tests passed;
no tests were rerun for this documentation-only follow-up. The user-started server
was left running. Next: finish those remaining visual checks, then start Phase 3 ONNX
FP32 export and PyTorch parity testing.

## Exported-mask review and Phase 3 preparation (2026-11-27)

Reloaded all four saved full-resolution NIfTI masks from `outputs/verification/phase2/`,
checked shape and affine against the original FLAIR, and rendered slices 50, 66, 85
and 113 alongside the MRI and ground truth. Visually reviewed the local artifact
`outputs/verification/phase2/exported_masks_review.png`: predicted regions occupy
the corresponding anatomy with no apparent shift or flip on these slices. Class and
boundary differences are visible; small Attention U-Net false positives remain on
tumour-free slice 113. This is a one-case spatial smoke review, not clinical or
population quality validation. No private image was published. Together with the
earlier geometry/label tests and user-confirmed desktop UI/download checks, this
closes the core Phase 2 desktop acceptance gate. Mobile layout remains unverified
and is retained as an outstanding UI check, not represented as passed.

Added `src/onnx_verification.py`, `tests/test_onnx_verification.py` and
`docs/ONNX_VERIFICATION.md`. The command exports all four original checkpoints to
fixed-shape FP32 opset-18 graphs using the dynamo exporter, checks graphs, and compares
ONNX Runtime CPU outputs to PyTorch on synthetic cases and four local MRI slices.
Before execution, acceptance was set to `atol=1e-4`, `rtol=1e-4`, with exact argmax
mask agreement required. Reports include mismatch counts and changed-pixel margins.
Existing source models, preprocessing, checkpoints and web inference are unchanged.

Runtime blocker: `onnx`, `onnxruntime` and `onnxscript` are absent. Workspace-local
pip installation failed with WinError 10013 (network socket access to PyPI denied);
no cached wheels were available. No successful install or ONNX export is claimed.
The user was given the dependency-install command for their separate PowerShell.
The export/parity command was attempted using the local MRI and exited 1 with a
missing-dependency report at `outputs/verification/phase3_initial/parity.json`;
`passed` is false. Re-run with a new output directory once dependencies are available.

Next: execute actual four-model export/parity, investigate any discrepancy without
loosening thresholds silently, then add reproducible CPU benchmarking and labeled
quality comparisons. Phase 3 is not complete. The user's running web server was
not stopped or modified during this work.
