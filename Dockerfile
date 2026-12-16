# syntax=docker/dockerfile:1
# Source pins correspond to Intel's v0.26.0 release for the 1.24.1 driver stack.
ARG GAUDI_BASE=vault.habana.ai/gaudi-docker/1.24.1/ubuntu24.04/habanalabs/pytorch-installer-2.11.0:latest
FROM python:3.12-slim AS codec
WORKDIR /codec
COPY runtime.py runtime.lock.json ./
RUN python runtime.py

FROM ${GAUDI_BASE}
SHELL ["/bin/bash", "-euo", "pipefail", "-c"]
ARG CORE=568afb3a13806beb53bb2e6bd518269357b237c0
ARG PLUGIN=b059f9c95d6a07f19eb00aa06d1ec8b87b296437
ENV OMPI_MCA_btl_vader_single_copy_mechanism=none PT_HPU_LAZY_MODE=0 \
    VLLM_ENABLE_V1_MULTIPROCESSING=0 VLLM_NO_USAGE_STATS=1 PIP_NO_CACHE_DIR=1 \
    PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /build
RUN apt-get update && apt-get install -y --no-install-recommends git ca-certificates && rm -rf /var/lib/apt/lists/* && \
    git clone --depth 1 --branch v0.26.0 https://github.com/vllm-project/vllm.git core && \
    git clone --depth 1 --branch v0.26.0 https://github.com/vllm-project/vllm-gaudi.git plugin && \
    test "$(git -C core rev-parse HEAD)" = "$CORE" && test "$(git -C plugin rev-parse HEAD)" = "$PLUGIN" && \
    cd core && sed '/^torch/d' requirements/build/cuda.txt >/tmp/build.txt && \
    python3 -m pip install -r /tmp/build.txt && \
    VLLM_TARGET_DEVICE=empty python3 -m pip install --no-build-isolation . 'transformers==5.14.1' 'fastapi==0.135.3' && \
    cd ../plugin && VLLM_TARGET_DEVICE=hpu python3 -m pip install --no-build-isolation . && \
    python3 -m pip install --no-deps --extra-index-url https://download.pytorch.org/whl/cpu 'torchaudio==2.11.0' && \
    python3 -m pip install 'httpx==0.29.0' 'jinja2==3.1.6' 'uvicorn==0.58.0' && \
    cd / && rm -rf /build && useradd --create-home --uid 10001 inference
WORKDIR /opt/gaudi
COPY --from=codec /codec/ ./
COPY backend.py capture.py hpu.py server.py qualify.py replay.py ./
ENV HOME=/home/inference HF_HUB_OFFLINE=1 MODEL_DIR=/model MODEL_NAME=Qwen/Qwen3-8B
USER 10001
RUN python3 -c 'import runtime; runtime.verify(runtime.ROOT)'
ENTRYPOINT ["python3"]
CMD ["-m","uvicorn","server:app_factory","--factory","--host","0.0.0.0","--port","8000","--workers","1","--no-access-log"]
