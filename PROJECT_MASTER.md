# NeuroSeg AI — Project Master Specification and Codex Execution Guide

**Updated:** 2026-11-27  
**Project type:** Computer Vision / Deep Learning / Medical Image Segmentation / MLOps portfolio  
**Primary hiring target:** Computer Vision Engineer / AI-ML Engineer (approximately 2–3 YOE)  
**Status:** Research and four-model training documented; engineering application and deployment NOT YET VERIFIED.  
**Priority:** Ship a credible, reproducible Computer Vision application before optional infrastructure or GenAI.

> **Instructions to Codex:** This file describes goals and known research facts, **not** the actual current repository state. Inspect the repository and run safe checks before changing code. Never claim a feature, test, metric, or deployment exists until verified. Do not blindly generate an entire new codebase or overwrite working project files.

---

## 1. Mission and desired final demo

Build an end-to-end, reproducible **four-model brain tumour MRI segmentation demonstration**:

1. Upload a compatible BraTS-style FLAIR MRI volume and, when required, its aligned T1ce volume (`.nii` / `.nii.gz`).
2. Choose **U-Net** or **Attention U-Net** and **FLAIR-only** or **FLAIR+T1ce**.
3. Perform faithful preprocessing and 2D axial-slice segmentation using one of the **four existing trained checkpoints**.
4. Browse slices interactively, toggle WT / TC / ET mask overlays, and display measured inference time.
5. Export a full-size 3D NIfTI segmentation mask with preserved spatial geometry and documented label encoding.
6. Offer a **FastAPI** inference interface and a lightweight **Streamlit** UI (or adapt an existing UI found in the repo).
7. Verify **ONNX FP32** predictions against PyTorch; measure CPU latency, throughput, model size, and Dice/IoU on appropriately labeled test data.
8. Package with **Docker**, run tests via **GitHub Actions**, and publish an accurate README with screenshots, architecture diagram, reproducible benchmark table, and demo instructions.

**Scope boundary:** Research/engineering demonstration only. NOT a medical device; no diagnosis, prognosis, treatment recommendations, or clinical-readiness claims.

---

## 2. Completed work: documented vs verified

### 2.1 Research and model development — DOCUMENTED IN DISSERTATION

- Dataset: **BraTS 2020**, 369 glioma patient cases; four MRI modalities exist in the dataset (T1, T1ce, T2, FLAIR), but this study uses FLAIR and optionally T1ce.
- Patient-level allocation: **258 train / 55 validation / 56 test**; dissertation reports **257 usable training patients** because one annotation was missing.
- Controlled **2 × 2 factorial comparison** (four trained configurations):

| ID | Architecture | Input | Channels | Training checkpoint |
|---|---|---|---:|---|
| M1 | Standard 2D U-Net | FLAIR | 1 | User reports saved locally; path unverified |
| M2 | Standard 2D U-Net | FLAIR + T1ce | 2 | User reports saved locally; path unverified |
| M3 | 2D Attention U-Net | FLAIR | 1 | User reports saved locally; path unverified |
| M4 | 2D Attention U-Net | FLAIR + T1ce | 2 | User reports saved locally; path unverified |

- Model structure documented: 2D U-Net with four encoder levels, channels approximately 32/64/128/256, 512-channel bottleneck; Attention U-Net adds attention gates to skip connections; four output classes. **Confirm exact module definitions and checkpoint keys in code**.
- Original MRI volume geometry typically **240 × 240 × 155** (BraTS-style); axial 2D slices processed at **128 × 128**. Confirm axis convention, interpolation, intensity normalization, background handling, and reconstruction semantics in actual source.
- Labels documented as BraTS `0,1,2,4` mapped internally to `0,1,2,3`. Verify the precise inverse mapping and WT/TC/ET class definitions before implementation. Standard BraTS convention: WT={1,2,4}, TC={1,4}, ET={4} in original label space.
- Training approach: augmentation, Dice + Cross-Entropy loss, Adam, early stopping, controlled hyperparameters and random seed.
- Evaluation: WT/TC/ET Dice, IoU, sensitivity, specificity; per-patient Wilcoxon signed-rank comparisons and qualitative failure analysis.
- **Reported best whole-tumour Dice = 0.8107.** Adding T1ce produced **approximately 55–59% relative improvement** in enhancing-tumour Dice in the reported comparisons; WT improvement was much smaller. Attention U-Net was **not consistently better** than standard U-Net.
- Caveats: only one seed, 2D rather than 3D training; evaluation excluded slices containing fewer than 50 tumour pixels, so tumour-free slices were not comprehensively evaluated; patient-level results were averaged from slices. **Do not present reported results as official BraTS full-volume leaderboard metrics.** No documented external clinical validation.

### 2.2 Assets and compute — USER-REPORTED, MUST VERIFY

- **All four trained checkpoints are on the user's laptop**; actual paths, filenames, formats (`.pt`/`.pth`), loading compatibility, and file integrity are unknown.
- Original training reportedly took around 11 hours on an RTX 3050 4 GB machine.
- Current local laptop has **no dedicated GPU**.
- User has approximately **30 hours of Kaggle T4 GPU availability**; quota and runtime availability must be confirmed when used.
- Original training/preprocessing/model code may exist locally or in a separate folder; **do not assume** all files are in the repository.
- A previous project outline suggested `config.py`, `dataset.py`, `models/unet.py`, `models/attention_unet.py`, `losses.py`, `metrics.py`, `train.py`, `evaluate.py`, and `run_experiments.py`; **these are candidate filenames, not verified repository paths**.

### 2.3 Engineering features — NOT YET VERIFIED

Checkpoint loading, a production-style API, interactive UI, full-volume export, ONNX parity, quantization, Docker, CI, MLflow, AWS and GenAI integrations **must all be treated as pending until repo inspection proves otherwise**.

---

## 3. Required first action for Codex: inspect and report

Before implementing anything:

1. Inspect `README*`, `AGENTS.md`, dependency files, model definitions, preprocessing code, tests, and checkpoint references; use indexed repository tools (e.g., Graft MCP) when configured, then targeted file reads.
2. Identify Git status and existing uncommitted work; **do not overwrite or delete user changes**.
3. Locate checkpoint files **only within accessible project locations**. If missing, ask the user for local paths or a safe mount method; do not fabricate weights.
4. Identify expected input tensor layout (`NCHW`), normalization, resizing, channel order, model class names, output logits/probabilities, argmax and label mapping.
5. Inspect available BraTS-style sample NIfTI files and label files. Do not download the entire dataset or upload private patient data without permission.
6. Check installed Python, PyTorch, ONNX Runtime, NiBabel, and relevant dependencies. Prefer existing project environment and pinned versions.
7. Run existing tests, if feasible, and record baseline outcomes. Do not claim a pass without running them.
8. Write a short **repository audit**: found / missing / incompatible / unknown, then implement the **next smallest unblocked phase**.

**If architecture or preprocessing is missing, stop and request the relevant original source or a checkpoint-compatible specification before attempting to reconstruct it.** A checkpoint loading without error is necessary but not sufficient to prove faithful inference.

---

## 4. Phase-by-phase implementation roadmap

### Phase 0 — Recover checkpoints and reproduce one prediction [P0, MUST DO]

**Tasks**
- Inventory four checkpoints: paths, sizes, hashes, model identifiers, `state_dict` keys, framework version if known.
- Load each checkpoint with its exact architecture, correct input channel count, and CPU `map_location`.
- Use `model.eval()` and `torch.inference_mode()`; make preprocessing deterministic.
- Confirm sample image dimensions, output shape, finite logits, segmentation label range, and correct class mapping.
- Verify a known test case visually against ground truth when permitted.
- Record baseline single-slice CPU inference latency with warm-up and repeated runs.

**Acceptance:** All four checkpoints load and produce valid predictions on authorized sample data; documented model-to-checkpoint mapping and preprocessing contract.

### Phase 1 — FastAPI inference API [P0, MUST DO]

**Tasks**
- `GET /health` and a model inventory endpoint such as `GET /models`.
- `POST /predict` for validated NIfTI input(s), model selection, and optional slice selection; consider a separate `/predict-volume` endpoint for long-running volumes.
- Validate file type and decompression safety, upload size, dimensionality, finite voxels, required modality pairing, affine/orientation and geometry alignment.
- Reject invalid combinations with clear 4xx errors; avoid arbitrary pickle loading from user uploads.
- Return prediction metadata: model ID/version, input modality, output label convention, measured inference duration, and generated mask artifact reference where appropriate.
- Avoid holding large uploaded volumes indefinitely; clean up temporary files safely.

**Acceptance:** API works for all four configurations; valid/invalid request tests pass; no fabricated metrics.

### Phase 2 — Full-volume NIfTI inference + lightweight viewer [P0, MUST DO]

**Tasks**
- Read `.nii` and `.nii.gz` via NiBabel; handle NIfTI geometry and axis ordering deliberately.
- Run **all axial slices**, including tumour-free slices. Do **not** apply the training/evaluation tumour-pixel threshold at inference time.
- Use the **same training preprocessing** for each slice. Handle resize from original XY dimensions to model 128×128 and restore discrete mask using nearest-neighbour interpolation; avoid interpolation that creates invalid class IDs.
- Reconstruct original volume shape and preserve the reference volume's affine and relevant header geometry.
- Inverse-map internal labels to BraTS label IDs (`0,1,2,4`) only after confirming the original code's mapping.
- Provide an interactive slice slider, original MRI view, color-coded WT/TC/ET overlays, selected model/modality, and measured latency. A simple Streamlit UI is preferred over a complex frontend.
- Show ground-truth overlay and Dice/IoU **only when compatible labels are supplied**.
- Export a downloadable segmentation `.nii.gz` and optionally a preview image.

**Acceptance:** Input/output volume dimensions match; output labels valid; affine/orientation preserved; manual inspection on multiple slices; tumour-free slices tested; all four configurations work.

### Phase 3 — ONNX FP32 export, parity and reproducible benchmarking [P0, MUST DO]

**Tasks**
- Export each architecture/channel configuration with explicit input/output names, opset and fixed or documented dynamic axes.
- Validate ONNX model and run CPU inference using ONNX Runtime.
- Compare PyTorch and ONNX **raw logits and discrete masks** on representative inputs, including edge cases. Define and document numeric tolerance before judging parity; investigate meaningful mask disagreement rather than silently ignoring it.
- Benchmark **PyTorch FP32 vs ONNX FP32** on the **same CPU**, same sample set, batch size and threads; include warm-up and multiple repetitions.
- Record model file size, median/mean/p95 latency, slices/second, environment details, and quality metrics on labeled test samples.
- Put results in a reproducible CSV/Markdown table and README; **do not build a separate benchmark dashboard**.

**Acceptance:** Parity tests pass under documented tolerances, or discrepancy is diagnosed and reported; benchmark script can reproduce numbers. Never invent speedups.

### Phase 4 — Docker, CI and basic robustness [P0, MUST DO]

**Tasks**
- Add a small CPU-oriented Docker image and `.dockerignore`; avoid bundling restricted data or large checkpoints into a public image by default.
- Use a configurable model directory/mounted volume; include pinned dependencies where practical.
- Add GitHub Actions for formatting/linting (if used), unit tests, API tests, and ONNX parity smoke tests using tiny permitted fixtures or synthetic tensors. Tests requiring unavailable checkpoints must be explicitly marked/skipped, not falsely reported green.
- Test malformed NIfTI, missing modality, mismatched geometry, empty input, invalid model selection, and invalid label/shape cases.
- Keep a health endpoint, safe error messages, and basic structured logging. Do not spend the week on load testing, sophisticated rollback, Kubernetes or full observability stacks.

**Acceptance:** Docker builds and starts locally; API health and sample inference work; GitHub Actions pass for the checks they genuinely run.

### Phase 5 — Portfolio README and demonstration [P0, MUST DO]

**Tasks**
- Write a high-quality README: project goal, 2×2 experimental design, four model variants, data provenance, model pipeline, architecture diagram, local quickstart, Docker commands, sample API calls, screenshots, demo GIF/video link if available, evaluation protocol, benchmark table, limitations, and license/permissions.
- Clearly distinguish **dissertation-reported research metrics** from **newly reproduced end-to-end metrics**.
- Include a small, permission-cleared example input or instructions for obtaining public BraTS data; do not commit confidential patient images or restricted weights.
- Provide a 1–2-minute demonstration and honest resume-ready bullets based on completed, tested features.

**Acceptance:** Another developer can follow setup instructions, run tests and understand what is and isn't supported without relying on the author.

### Phase 6 — Optional improvements, only after P0 is complete [P1]

**6A. INT8 quantization:** Try calibrated static quantization on representative, authorized MRI slices **after FP32 ONNX parity passes**. Compare model size, latency and WT/TC/ET Dice; if unsupported, slower, or materially less accurate, document and stop. Dynamic INT8 is not guaranteed to help convolution-heavy U-Nets.

**6B. MLflow:** Register the four existing checkpoints and any optimized artifacts with provenance, hashes, architecture/modality metadata and **historical** evaluation results. Log new benchmarks separately; do not pretend to have rerun training.

**6C. AWS deployment:** Optional last step (e.g., CPU EC2/ECS) only if local Docker is reliable, costs are acceptable and model artifact permissions are clear. Keep cloud configuration and credentials out of Git.

**6D. Kaggle T4:** Use selectively for GPU inference verification, profiling or experiments with clear measurable benefit. GPU access (~30 hours) is **not** a reason to retrain four models unnecessarily. Track GPU time and reserve capacity for debugging.

### Phase 7 — Deferred / out of scope for initial CV portfolio [P2]

- **LangChain / LangGraph / RAG / LLM-as-a-Judge:** Technically possible as an evidence-grounded research/experiment assistant, but deferred to protect the Computer Vision focus and delivery schedule. Do not implement unless the user explicitly reprioritizes.
- **Kubernetes:** Not required for a single-service demo; defer.
- **3D U-Net, more seeds, new training runs:** Defer; prioritize faithful deployment and evaluation of existing models.
- **Dedicated benchmark dashboard UI, advanced load testing, rollback infrastructure, extensive monitoring:** Defer. A README benchmark table, basic validation and tests are sufficient for the initial release.

---

## 5. Recommended repository layout (ADAPT, do not replace existing structure)

```text
neuroseg-ai/
├── PROJECT_MASTER.md
├── README.md
├── pyproject.toml                 # or requirements*.txt; follow existing convention
├── app/
│   ├── api/                       # FastAPI endpoints, schemas, validation
│   └── ui/                        # Streamlit viewer
├── src/neuroseg/
│   ├── models/                    # exact U-Net / Attention U-Net definitions
│   ├── preprocessing/             # NIfTI loading, normalization, resizing
│   ├── inference/                 # checkpoint loader, slice and volume inference
│   ├── postprocessing/            # masks, inverse label map, export
│   └── evaluation/                # Dice/IoU, benchmark utilities
├── scripts/
│   ├── export_onnx.py
│   ├── verify_onnx_parity.py
│   └── benchmark_inference.py
├── tests/                          # unit, integration, parity, NIfTI geometry
├── docs/                           # architecture, screenshots, limitations
├── .github/workflows/ci.yml
├── Dockerfile
├── .dockerignore
└── .gitignore

# Large/restricted files are external by default:
# checkpoints/ (ignored), data/ (ignored), outputs/ (ignored)
```

Use existing package names, layout, test framework and dependency manager when already present. Avoid redundant modules.

---

## 6. Critical engineering invariants

1. **Faithful preprocessing is mandatory.** Never silently replace the original normalization, interpolation, channel order or label mapping with a convenient alternative.
2. **Checkpoints and architectures must match exactly.** No `strict=False` as a workaround without explaining and validating missing/unexpected keys.
3. **No data leakage.** Preserve patient-level split boundaries; do not calibrate quantization on held-out test cases if reporting test performance as independent.
4. **No invented results.** The dissertation's 0.8107 WT Dice and 55–59% relative ET improvement are historical reported findings, not measured deployment benchmarks.
5. **No automatic Dice for unlabeled inputs.** Dice/IoU require a valid ground-truth mask.
6. **No assumption that 2D slice Dice equals 3D whole-volume Dice.** Report new evaluation definitions explicitly.
7. **Preserve geometry.** Restore mask shape and affine/orientation; verify reorientation and transpose operations.
8. **Test tumour-free slices.** They were excluded by the original evaluation criterion and can produce false positives.
9. **No clinical claims.** All outputs are experimental and may be wrong.
10. **No unauthorized publication.** Confirm client/data/checkpoint/code reuse rights before public GitHub or deployment.
11. **Do not run costly training by default.** Prefer CPU for development; use Kaggle GPU only when justified.
12. **Make changes incrementally.** Small diffs, tests, and clear handoff notes after each phase.

---

## 7. Tests and definition of done

**Unit tests:** model selection; channel count; shape and dtype; normalization edge cases; label mapping and inverse; class unions for WT/TC/ET; nearest-neighbour mask resize; invalid NIfTI; mismatched modality geometry; safe upload limits.

**Integration tests:** load each checkpoint; predict one slice; predict full volume; write/read NIfTI output; compare affine and dimensions; test FastAPI endpoint; test Docker smoke path.

**ONNX tests:** export validation; logits tolerance; argmax-mask agreement; benchmarking repeatability. Report actual outcomes and hardware.

**Core completion gate:** A user can run a documented command, upload authorized compatible MRI inputs, select any of four trained configurations, inspect axial overlays, export a geometrically correct 3D mask, and reproduce the basic tests and ONNX comparison.

---

## 8. Execution rules for Codex (important)

- **First response:** Give a concise audit of the actual repository and a prioritized list of missing prerequisites. Then start **Phase 0** if inputs are available.
- **Use existing code:** Refactor carefully; do not replace functioning modules just to match this document.
- **Use Graft MCP first** for indexed code discovery when configured (repository map, symbol lookup, references, file API); inspect exact source ranges afterward. Never assume Graft indexing is current without checking when necessary.
- **Ask only blocking questions:** checkpoint paths, missing model/preprocessing code, missing test NIfTI, permissions, or contradictory tensor conventions.
- **No secrets or PHI:** no real patient data in logs, Git, screenshots or external APIs; no hard-coded cloud keys.
- **Keep a phase log:** maintain `docs/IMPLEMENTATION_STATUS.md` with Completed / In progress / Blocked / Not started, test commands/results, known issues, and next step.
- **Every coding iteration:** summarize files changed, tests actually executed, test outcomes, assumptions and remaining work. Never report a task complete just because code was written.
- **Do not implement P1/P2 features** until P0 passes or the user explicitly changes priorities.

---

## 9. Initial handoff prompt to paste into Codex

> Read `PROJECT_MASTER.md` and `AGENTS.md` first. Inspect the current repository using available Graft MCP tools and targeted file reads. Do not assume the roadmap describes already implemented code. Report what exists, what is missing, and what blocks Phase 0. Preserve existing work and do not retrain models. Then implement the smallest safe next step toward loading all four existing U-Net/Attention U-Net checkpoints with faithful preprocessing. Add or run tests, update `docs/IMPLEMENTATION_STATUS.md`, and tell me exactly which files changed and what to run next. Ask me for checkpoint paths or missing original source files only if they are not accessible.

---

## 10. Source, provenance and uncertainty

- Research design and reported results: summarized from the previously supplied dissertation, **“Deep Learning-Based Brain Tumour Segmentation from MRI: A Comparative Study of U-Net and Attention U-Net with Single- and Multi-Modal Input.”**
- Four local checkpoints, laptop/GPU availability: user-reported; not independently inspected.
- FastAPI, Streamlit, ONNX, Docker, GitHub Actions and optional tools: proposed engineering plan, **not verified existing features**.
- The dissertation document identifies its own academic author; do not automatically claim dissertation authorship, academic affiliation, independent development or publication rights for the portfolio owner.

**End of specification.**
