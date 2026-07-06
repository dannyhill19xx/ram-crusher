#!/bin/sh
# Build llama.cpp FROM SOURCE on a box that has only `zig` (no MSVC/gcc/clang,
# no cmake preinstalled) — the toolchain this project targets. Verified on
# Windows 11, 16 GB, GPU-less: produces a working llama-cli.exe that runs the
# real Qwen2.5 GGUFs (0.5B answered a needle correctly at ~66 tok/s).
#
# The trick: `zig` bundles clang + lld + llvm-ar/ranlib. cmake needs each tool
# as a single executable, so we wrap `zig cc/c++/ar/ranlib` as launchers, and
# turn OFF -march=native (GGML_NATIVE=OFF) so cmake picks a portable ISA set.
#
#   pip install cmake ninja          # cmake + ninja (no system install needed)
#   ZIG=/path/to/zig LLAMA_CPP=/path/to/llama.cpp sh native/build_llamacpp.sh
#
# Why this matters: it retires the "the in-graph llama.cpp port is blocked on
# this hardware" claim. llama.cpp BUILDS AND RUNS here. What remains for the
# RAM Crusher hot path is the query-aware select-then-gather KV op itself (see
# docs/superpowers/specs/native-kv-offload.md) — a coding task on a proven
# platform, not a toolchain problem.
set -e
ZIG="${ZIG:-zig}"
LLAMA_CPP="${LLAMA_CPP:?set LLAMA_CPP to a llama.cpp checkout (git clone --depth 1 https://github.com/ggml-org/llama.cpp)}"
WRAP="${WRAP:-$HOME/.zig-cmake}"      # where the compiler wrappers go (NO SPACES in the path!)
mkdir -p "$WRAP"

case "$(uname -s 2>/dev/null)" in
  *NT*|*MINGW*|*MSYS*|*CYGWIN*)  # Windows: cmake/ninja invoke .cmd wrappers
    ZW=$(cygpath -w "$ZIG" 2>/dev/null || echo "$ZIG")
    for t in cc c++ ar ranlib; do
      f="$WRAP/z-$t.cmd"
      printf '@echo off\r\n"%s" %s %%*\r\n' "$ZW" "$t" > "$f"
    done
    CC="$WRAP/z-cc.cmd"; CXX="$WRAP/z-c++.cmd"; AR="$WRAP/z-ar.cmd"; RL="$WRAP/z-ranlib.cmd" ;;
  *)                              # Linux/macOS: sh wrappers
    for t in cc c++ ar ranlib; do
      f="$WRAP/z-$t"; printf '#!/bin/sh\nexec "%s" %s "$@"\n' "$ZIG" "$t" > "$f"; chmod +x "$f"
    done
    CC="$WRAP/z-cc"; CXX="$WRAP/z-c++"; AR="$WRAP/z-ar"; RL="$WRAP/z-ranlib" ;;
esac

cmake -S "$LLAMA_CPP" -B "$LLAMA_CPP/build" -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_C_COMPILER="$CC" -DCMAKE_CXX_COMPILER="$CXX" \
  -DCMAKE_AR="$AR" -DCMAKE_RANLIB="$RL" \
  -DGGML_NATIVE=OFF -DGGML_OPENMP=OFF -DLLAMA_CURL=OFF \
  -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_TOOLS=ON \
  -DBUILD_SHARED_LIBS=OFF
cmake --build "$LLAMA_CPP/build" --target llama-cli -j 8
echo "built: $LLAMA_CPP/build/bin/llama-cli"
echo "smoke: '$LLAMA_CPP/build/bin/llama-cli' -m <model.gguf> -st --no-display-prompt --temp 0 -n 16 -p 'The code is 91473. What is the code? Number only.'"
