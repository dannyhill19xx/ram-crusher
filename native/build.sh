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
  *NT*|*MINGW*|*MSYS*|*CYGWIN*) KV=ramcrusher_kv.dll; CORE=ramcrusher.dll; EXTRA="" ;;
  *)                            KV=libramcrusher_kv.so; CORE=libramcrusher.so; EXTRA="-fPIC" ;;
esac
$CC -shared -O2 $EXTRA -o "$KV"   ramcrusher_kv.c   # the KV-page top-k kernel (parity-tested)
$CC -shared -O2 $EXTRA -o "$CORE" ramcrusher.c      # the coarse extern-C core (drives the JVM SDK)
echo "built $KV and $CORE"
