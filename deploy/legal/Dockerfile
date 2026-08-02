# Legal appliance — on-prem web application. Build from the repo root:
#   docker build -f deploy/legal/Dockerfile -t legal-appliance .
FROM python:3.11-slim
WORKDIR /app

# Compile llama.cpp with AVX-512 (Zen4) kernels — the generic wheel is AVX2-only. Fail the build
# if AVX-512 isn't actually enabled.
RUN apt-get update && apt-get install -y --no-install-recommends build-essential cmake git \
    && rm -rf /var/lib/apt/lists/*
COPY deploy/legal/requirements-legal.txt /app/requirements-legal.txt
ENV FORCE_CMAKE=1 \
    CMAKE_ARGS="-DGGML_NATIVE=OFF -DGGML_AVX2=ON -DGGML_FMA=ON -DGGML_F16C=ON -DGGML_AVX512=ON -DGGML_AVX512_VNNI=ON -DGGML_AVX512_BF16=ON"
RUN pip install --no-cache-dir -r requirements-legal.txt --no-binary llama-cpp-python
# Report the SIMD the build actually compiled in, and fail only if the operator demanded AVX-512.
#
# This used to `assert 'AVX512 = 1'` unconditionally, which turned a performance preference into a
# deployment blocker: the image would not build at all on hardware without AVX-512 — most pre-Zen4
# AMD, older Xeon E5, and many cloud instance types. Measured on the dev box, AVX-512 is worth
# +33% prefill and −4% decode (docs/optimization/2026-07-29-avx512-and-budget.md): substantial,
# and not a functional requirement. A customer with an AVX2-only server should get a working
# appliance and a warning, not a failed build.
ARG REQUIRE_AVX512=0
RUN python -c "\
import os, sys, llama_cpp; \
s = llama_cpp.llama_print_system_info(); s = s.decode() if isinstance(s, bytes) else s; \
has = 'AVX512 = 1' in s; \
print('[build] llama.cpp SIMD:', s.strip()); \
print('[build] AVX-512:', 'enabled' if has else 'NOT available - expect ~33%% slower prefill'); \
sys.exit(0 if has or os.environ.get('REQUIRE_AVX512') != '1' else 'AVX-512 required but not available')\
"

COPY ramcrusher /app/ramcrusher
COPY calc /app/calc
COPY service /app/service
COPY integrations /app/integrations

ENV PYTHONUNBUFFERED=1 RAG_THREADS=4
# Model (read-only volume), data (rw: SQLite + uploads), optional intake share are mounted at runtime.
# Model + one of upload/intake supply documents; nothing leaves the container.
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=180s --retries=3 \
    CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/health').status==200 else 1)"
CMD ["python", "-m", "uvicorn", "integrations.legal.webapp_entry:app", "--host", "0.0.0.0", "--port", "8000"]
