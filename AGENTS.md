
# AGENTS.md — Brain Tumour Segmentation

## Project Context
Read PROJECT_MASTER.md before making changes.

This project uses BraTS 2020 MRI data and four trained
PyTorch segmentation configurations:
- U-Net with FLAIR
- U-Net with FLAIR + T1ce
- Attention U-Net with FLAIR
- Attention U-Net with FLAIR + T1ce

The trained checkpoints already exist. Do not retrain
models unless explicitly requested.

## Working Rules
1. Inspect the repository before writing code.
2. Reuse existing implementations and preprocessing.
3. Do not overwrite working code unnecessarily.
4. Implement one pending phase at a time.
5. Write clean, modular, maintainable Python.
6. Add tests for new functionality.
7. Run relevant tests after modifications.
8. Explain changes and report test results.
9. Never invent model metrics or benchmark results.
10. Do not upload private data or checkpoints.

## Development Priorities
1. Checkpoint loading and inference verification.
2. FastAPI prediction endpoints.
3. Full-volume NIfTI inference and mask export.
4. Interactive MRI visualization and model comparison.
5. ONNX export and PyTorch parity testing.
6. CPU/GPU benchmarking.
7. Docker and GitHub Actions.
8. README, screenshots and demo.

## Optional Features
- INT8 quantization
- MLflow
- AWS deployment

## Deferred Features
- Kubernetes
- LangChain / LangGraph / RAG
- LLM-as-a-Judge
- Additional model training

## Completion Requirements
For each phase:
- Implement the required functionality.
- Add appropriate tests.
- Run available checks.
- Document remaining issues.
- Update docs/IMPLEMENTATION_STATUS.md.

Do not claim a feature works unless it has been tested.
