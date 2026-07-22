# RAM Crusher RAG service (generic, single-tenant). Build from the repo root:
#   docker build -f service/Dockerfile -t ram-crusher-rag .
# For a customer-specific deployment (own DB schema, own persona), see
# integrations/<customer>/Dockerfile instead -- this image has no customer
# knowledge baked in; documents arrive via POST /documents at runtime.
FROM python:3.11-slim
WORKDIR /app

# llama-cpp-python compiles llama.cpp; FORCE a source build with AMD Zen4 AVX-512 kernels
# (NOW-1). pip's prebuilt wheel is generic AVX2-only (we verified our dev box reports no
# AVX512), which leaves Zen4's hand-tuned tinyBLAS matmul — up to ~10x prompt-eval — unused.
# --no-binary llama-cpp-python + FORCE_CMAKE compiles it here with the flags below.
RUN apt-get update && apt-get install -y --no-install-recommends build-essential cmake git \
    && rm -rf /var/lib/apt/lists/*
COPY service/requirements.txt /app/service/requirements.txt
ENV FORCE_CMAKE=1 \
    CMAKE_ARGS="-DGGML_NATIVE=OFF -DGGML_AVX2=ON -DGGML_FMA=ON -DGGML_F16C=ON -DGGML_AVX512=ON -DGGML_AVX512_VNNI=ON -DGGML_AVX512_BF16=ON"
RUN pip install --no-cache-dir -r service/requirements.txt --no-binary llama-cpp-python
# Verify AVX512 is actually compiled in (fail the build if not):
RUN python -c "import llama_cpp; s=llama_cpp.llama_print_system_info(); s=s.decode() if isinstance(s,bytes) else s; assert 'AVX512 = 1' in s, 'AVX-512 NOT enabled: '+s; print('AVX-512 build OK')"

COPY ramcrusher /app/ramcrusher
COPY calc /app/calc
COPY service /app/service

ENV PYTHONUNBUFFERED=1 RAG_THREADS=4
# Model + index are provided at runtime via a mounted volume + RAG_* env
# (RAG_MODEL_PATH, RAG_PG_DSN, RAG_RAM_BUDGET_GB, RAG_MODEL=qwen2.5-3b|qwen2.5-7b).
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=120s --retries=3 \
    CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/health').status==200 else 1)"
CMD ["python", "-m", "uvicorn", "service.entry:app", "--host", "0.0.0.0", "--port", "8000"]
