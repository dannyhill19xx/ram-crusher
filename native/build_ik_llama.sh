#!/bin/sh
# Build ik_llama.cpp — the CPU-focused llama.cpp fork — on a box with only `zig`.
#
# WHY THIS FORK. Measured 2026-08-07 on the dev box (Tiger Lake 4c/8t), llama-bench, -r 2,
# GigaChat3.1-10B-A1.8B, against the official AVX-512 mainline build in D:\llamacpp:
#
#                        prefill pp512      decode tg32
#     fork    / IQ3_M        73.65             7.35
#     mainline/ IQ3_M        12.65             7.80        <- 5.8x on prefill
#     fork    / Q4_K_M       69.12            16.03
#     mainline/ Q4_K_M       40.94            18.64        <- 1.7x on prefill
#
# Prefill is ~97% of a document's wall-clock here, so this is the dominant term. End to end
# through the fork's server, three legal questions with a shared prefix, correct clause citations
# in all three: first request 21.5 s against 96.3 s in-process on mainline (4.5x), warm requests
# 3.7-4.0 s against 4.6-4.8 s.
#
# It also OVERTURNS a finding this repository adopted the day before. Mainline measurements said
# IQ3_M was 2.8x SLOWER than Q4_K_M and the 8 GB profile therefore paid for its memory saving in
# speed. Under the fork's IQK kernels IQ3_M is the FASTER of the two (73.65 vs 69.12): the penalty
# was a property of mainline's i-quant kernels, not of the format. Whoever re-measures the
# deployment profiles must do it per RUNTIME, not per quantisation.
#
# Decode is the one axis where mainline wins (6% on IQ3_M, 14% on Q4_K_M). It loses anyway on the
# workload we actually run.
#
# RE-RUN THROUGH THE PROJECT'S OWN HARNESS on 2026-08-09 (`bench sweep --engine native
# --llama-bench-bin ...`, threads=4,6,8, 3 repeats each), which is the version of this measurement
# that had to survive a gate rather than my say-so. Both runs came back
# `contaminated = True` -- on 486 and 398 load samples, so a real verdict rather than the
# single-sample rumour the gate used to emit -- because this box was running an editor, a browser,
# a VPN and Defender throughout. Absolute numbers from a contaminated run are not trustworthy.
#
# The RATIO is, because contention hits both binaries and the per-repeat samples do not overlap:
#
#     fork,     prefill t/s:   47.43  56.76  65.97
#     mainline, prefill t/s:   11.51  10.76  10.79
#
# The fork's WORST sample is 4.1x mainline's BEST. Nothing about box noise produces that gap.
#
# Two things the harness settled for free: the fork's prefill optimum is threads=6 and its decode
# optimum threads=4, which is exactly what deploy/legal/.env.example ships (RAG_THREADS=4,
# RAG_THREADS_BATCH=6) -- arrived at independently, on a different day, by a different route.
#
#   ZIG=/d/toolchain/zig-x86_64-windows-0.16.0/zig.exe sh native/build_ik_llama.sh
#
# TWO GOTCHAS, both cost an hour the first time:
#
#  1. `lld-link: undefined symbol: __cpu_model`. common/sampling.cpp and examples/imatrix use
#     __builtin_cpu_supports(), which needs libgcc's __cpu_model; zig's lld does not provide it.
#     Patched below to a compile-time constant, which is correct because this build pins -march.
#  2. The server answers HTTP 500 on /v1/chat/completions until you pass --jinja. GigaChat's GGUF
#     template does tool rendering and the fork's default parser refuses it. The log says so
#     ("try using --jinja"); the 500 alone does not.
set -e
ZIG="${ZIG:?set ZIG to a zig executable — https://ziglang.org/download/}"
SRC="${SRC:-/d/ik_llama}"
WRAP="${WRAP:-/d/toolchain/wrap}"      # NO SPACES in this path
# -march is pinned rather than GGML_NATIVE=ON: ggml's own ARCH_FLAGS logic expects MSVC and
# silently resolves to EMPTY under zig's clang, so -DGGML_AVX512=ON alone compiles a baseline
# binary and the comparison above would have been unfair to the fork.
ARCH="${ARCH:--march=tigerlake -mtune=tigerlake}"

[ -d "$SRC" ] || git clone --depth 1 https://github.com/ikawrakow/ik_llama.cpp.git "$SRC"

mkdir -p "$WRAP"
ZW=$(cygpath -w "$ZIG" 2>/dev/null || echo "$ZIG")
for t in cc c++ ar ranlib; do
  printf '@echo off\r\n"%s" %s %%*\r\n' "$ZW" "$t" > "$WRAP/z-$t.cmd"
done

python - "$SRC" <<'PY'
import pathlib, sys
src = pathlib.Path(sys.argv[1])
for f in ("common/sampling.cpp", "examples/imatrix/imatrix.cpp"):
    p = src / f
    t = p.read_text(encoding="utf-8")
    for feat, macro in (("avx2", "AVX2"), ("fma", "FMA")):
        t = t.replace(f'__builtin_cpu_supports("{feat}")',
                      f'(\n#if defined(__{macro}__)\n        true\n#else\n        false\n#endif\n    )')
    p.write_text(t, encoding="utf-8")
print("patched __builtin_cpu_supports -> compile-time constants")
PY

cmake --fresh -S "$SRC" -B "$SRC/build" -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_C_COMPILER="$WRAP/z-cc.cmd" -DCMAKE_CXX_COMPILER="$WRAP/z-c++.cmd" \
  -DCMAKE_AR="$WRAP/z-ar.cmd" -DCMAKE_RANLIB="$WRAP/z-ranlib.cmd" \
  -DCMAKE_C_FLAGS="$ARCH" -DCMAKE_CXX_FLAGS="$ARCH" \
  -DGGML_NATIVE=OFF -DGGML_OPENMP=OFF -DLLAMA_CURL=OFF \
  -DGGML_AVX=ON -DGGML_AVX2=ON -DGGML_AVX512=ON -DGGML_AVX512_VBMI=ON -DGGML_AVX512_VNNI=ON \
  -DGGML_IQK_MUL_MAT=ON -DGGML_IQK_FLASH_ATTENTION=ON \
  -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_SERVER=ON -DBUILD_SHARED_LIBS=OFF

grep -q -- "-march=" "$SRC/build/build.ninja" || { echo "FATAL: -march never reached the compile line"; exit 1; }

cmake --build "$SRC/build" --target llama-server llama-bench -j 4

echo "built: $SRC/build/bin/llama-server.exe"
echo "run:   '$SRC/build/bin/llama-server.exe' -m <model.gguf> -c 4096 -t 4 -tb 6 --jinja --port 8181"
echo "then:  RAG_LLM_BACKEND=llama-server RAG_LLM_URL=http://127.0.0.1:8181"
