#!/bin/sh
# Build the RAM Crusher native kernel (query-aware sparse attention over a paged
# KV cache) to a shared library. Needs a C compiler; we use `zig cc` — a
# self-contained, cross-platform C compiler (no MSVC/mingw setup).
#   winget install zig.zig      # Windows
#   apt install zig / brew install zig   # Linux / macOS
#
# Produces native/ramcrusher_kv.dll (Windows) — tests/test_native_kv.py then
# parity-checks it against ramcrusher/kvpages.py. Run from the native/ dir.
set -e
CC="${CC:-zig cc}"
case "$(uname -s 2>/dev/null)" in
  *NT*|*MINGW*|*MSYS*|*CYGWIN*) OUT=ramcrusher_kv.dll; EXTRA="" ;;
  *)                            OUT=libramcrusher_kv.so; EXTRA="-fPIC" ;;
esac
$CC -shared -O2 $EXTRA -o "$OUT" ramcrusher_kv.c
echo "built $OUT"
