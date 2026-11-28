FROM python:3.11-slim-bookworm AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1
WORKDIR /opt/neuroseg

COPY requirements-runtime.txt ./
RUN python -m pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch==2.14.1 \
    && python -m pip install --no-cache-dir -r requirements-runtime.txt \
    && python -m pip check

COPY app/ app/
COPY src/ src/
COPY scripts/generate_demo_mri.py scripts/

USER 10001:10001
EXPOSE 8765
HEALTHCHECK --interval=10s --timeout=5s --start-period=20s --retries=3 \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8765/health', timeout=3).close()"]
CMD ["python", "-m", "uvicorn", "app.api:app", "--host", "0.0.0.0", "--port", "8765"]

FROM runtime AS ci

USER root
COPY requirements-test.txt requirements-onnx-runtime.txt ./
RUN python -m pip install --no-cache-dir -r requirements-test.txt \
    && python -m pip check \
    && install -d -o 10001 -g 10001 outputs/checkpoints
COPY tests/ tests/
USER 10001:10001
HEALTHCHECK NONE
CMD ["sh", "-c", "python tests/create_synthetic_checkpoints.py && python -m unittest discover -s tests -v"]

FROM runtime AS onnx

USER root
COPY requirements-onnx-runtime.txt ./
RUN python -m pip install --no-cache-dir -r requirements-onnx-runtime.txt \
    && python -m pip check
ENV NEUROSEG_BACKEND=onnx
USER 10001:10001

FROM runtime AS production
