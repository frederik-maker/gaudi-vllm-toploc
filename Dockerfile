# syntax=docker/dockerfile:1
# Intel 1.24.1-482, vLLM 0.26.0, ptupstream 2.11.0, Ubuntu 24.04, linux/amd64.
FROM python:3.12-slim AS codec
WORKDIR /codec
COPY runtime.py runtime.lock.json ./
RUN python runtime.py && chmod -R a+rX /codec

FROM intel/gaudi-vllm:1.24.1-482-vllm-0.26.0-ptupstream-2.11.0-ubuntu24.04@sha256:510cbfa7fd849d0eb0e99b8adecd7626893c02da237b9042321d05352a32d5fe
USER root
WORKDIR /opt/gaudi
ENV OMPI_MCA_btl_vader_single_copy_mechanism=none PT_HPU_LAZY_MODE=0 \
    VLLM_ENABLE_V1_MULTIPROCESSING=0 VLLM_NO_USAGE_STATS=1 VLLM_HOST_IP=127.0.0.1 PIP_NO_CACHE_DIR=1 \
    PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
RUN python3 -m pip install 'transformers==5.14.1' 'fastapi==0.135.3' 'httpx==0.29.0' 'jinja2==3.1.6' 'uvicorn==0.58.0' && \
    python3 -c 'from importlib.metadata import version as v; assert v("vllm") in ("0.26.0","0.26.0+empty") and v("vllm-gaudi").split("+")[0]=="0.26.0" and v("torch").split("+")[0]=="2.11.0", "unexpected Intel runtime"' && \
    mkdir -p /tmp/gaudi-home && chmod 1777 /tmp/gaudi-home
COPY --from=codec /codec/ ./
COPY --chmod=644 backend.py capture.py catalog.py models.lock.json hpu.py server.py qualify.py replay.py replica_pool.py pool_check.py tensor_capture.py native_tp.py ./
ENV HOME=/tmp/gaudi-home HABANA_LOGS=/tmp/gaudi-home/logs HF_HUB_OFFLINE=1 MODEL_DIR=/model MODEL_NAME=Qwen/Qwen3-8B
USER 10001
RUN python3 -c 'import runtime; runtime.verify(runtime.ROOT)'
ENTRYPOINT ["python3"]
CMD ["-m","uvicorn","server:app_factory","--factory","--host","0.0.0.0","--port","8000","--workers","1","--no-access-log"]
