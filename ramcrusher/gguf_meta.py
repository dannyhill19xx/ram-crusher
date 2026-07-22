"""Lightweight, dependency-free GGUF header reader.

Reads only the metadata key/value section + tensor-info section of a local
GGUF file (never the multi-GB tensor data) to recover the model's true layer
topology. Needed because hybrid architectures (e.g. Qwen3.5 "qwen35": Bonsai-27B
is 64 blocks, 16 classic-attention + 48 Gated-DeltaNet/SSM) don't have a single
uniform n_layers the way a plain dense model does -- calc.ram_crusher_model's
ModelProfile needs n_attn_layers and kv_state_bytes to size the budget correctly
(see ramcrusher/budget.py).

Format reference: https://github.com/ggml-org/ggml/blob/master/docs/gguf.md
"""
import re
import struct
from collections import Counter
from dataclasses import dataclass

_SCALAR_FMT = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "B",
               10: "Q", 11: "q", 12: "d"}
_SCALAR_SIZE = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}

# GGML_TYPE dtype sizes needed to size a recurrent (SSM/DeltaNet) state buffer;
# llama.cpp keeps the SSM state in F32 regardless of the model's weight quant.
_SSM_STATE_DTYPE_BYTES = 4.0

HEADER_READ_BYTES = 64 * 1024 * 1024   # generous: covers metadata (incl. tokenizer
                                        # vocab) + tensor-info for any model seen so far


class _TruncatedGGUF(Exception):
    pass


class _Reader:
    def __init__(self, buf):
        self.buf = buf
        self.pos = 0

    def read(self, n):
        if self.pos + n > len(self.buf):
            raise _TruncatedGGUF(f"need {n} bytes at {self.pos}, have {len(self.buf)}")
        b = self.buf[self.pos:self.pos + n]
        self.pos += n
        return b

    def u32(self):
        return struct.unpack("<I", self.read(4))[0]

    def u64(self):
        return struct.unpack("<Q", self.read(8))[0]

    def gstr(self):
        n = self.u64()
        return self.read(n).decode("utf-8", errors="replace")

    def value(self, vtype):
        if vtype == 8:
            return self.gstr()
        if vtype == 9:
            elem_type = self.u32()
            count = self.u64()
            return [self.value(elem_type) for _ in range(count)]
        fmt, sz = _SCALAR_FMT[vtype], _SCALAR_SIZE[vtype]
        return struct.unpack("<" + fmt, self.read(sz))[0]


@dataclass
class GGUFTopology:
    architecture: str
    n_layers: int                 # total transformer blocks (block_count)
    n_attn_layers: int             # blocks with a classic growing KV cache
    n_kv_heads: int
    head_dim: int
    kv_state_bytes: float          # fixed SSM/DeltaNet state, 0.0 if none (dense model)
    is_hybrid: bool


def _read_header(path, max_bytes=HEADER_READ_BYTES):
    with open(path, "rb") as f:
        buf = f.read(max_bytes)
    r = _Reader(buf)
    magic = r.read(4)
    if magic != b"GGUF":
        raise ValueError(f"not a GGUF file (magic={magic!r}): {path}")
    r.u32()                     # version
    tensor_count = r.u64()
    kv_count = r.u64()

    meta = {}
    try:
        for _ in range(kv_count):
            key = r.gstr()
            vtype = r.u32()
            meta[key] = r.value(vtype)
    except _TruncatedGGUF:
        pass   # ran out of header budget mid-metadata (e.g. huge tokenizer vocab);
               # whatever we already parsed (arch/dims/ssm.*) is still usable

    tensor_names = []
    try:
        for _ in range(tensor_count):
            name = r.gstr()
            n_dims = r.u32()
            for _ in range(n_dims):
                r.u64()          # dim
            r.u32()               # ggml type
            r.u64()               # offset
            tensor_names.append(name)
    except _TruncatedGGUF:
        pass   # header budget exhausted before the tensor-info list finished;
               # layer counts below may be partial -- caller should widen
               # HEADER_READ_BYTES if `tensor_names` looks short vs tensor_count

    return meta, tensor_names, tensor_count


def read_topology(path, max_bytes=HEADER_READ_BYTES) -> GGUFTopology:
    """Parse a local GGUF file's header only (bounded read, no full-weight
    load) and recover the layer topology a ModelProfile needs, including the
    attention/SSM split for hybrid architectures."""
    meta, tensor_names, tensor_count = _read_header(path, max_bytes)

    arch = meta.get("general.architecture", "unknown")
    n_layers = int(meta.get(f"{arch}.block_count", 0))
    n_kv_heads = int(meta.get(f"{arch}.attention.head_count_kv",
                              meta.get(f"{arch}.attention.head_count", 0)))
    head_dim = int(meta.get(f"{arch}.rope.dimension_count", 0))

    # attention layers: blocks with a `blk.N.attn_q` tensor (classic Q proj).
    # SSM/DeltaNet layers: blocks with a `blk.N.ssm_out` tensor. On a dense
    # model there are no ssm_out tensors and n_attn_layers falls back to
    # counting attn_q blocks (== n_layers).
    attn_blocks = {int(m.group(1)) for n in tensor_names
                   if (m := re.match(r"blk\.(\d+)\.attn_q(\.weight)?$", n))}
    ssm_blocks = {int(m.group(1)) for n in tensor_names
                  if (m := re.match(r"blk\.(\d+)\.ssm_out(\.weight)?$", n))}
    # fused qkv (attn_qkv) is how this GGUF format names some attention blocks
    # in models that don't split q/k/v -- fall back to it if attn_q found none
    if not attn_blocks:
        attn_blocks = {int(m.group(1)) for n in tensor_names
                       if (m := re.match(r"blk\.(\d+)\.attn_qkv(\.weight)?$", n))
                       and int(m.group(1)) not in ssm_blocks}

    is_hybrid = bool(ssm_blocks)
    n_attn_layers = len(attn_blocks) if (attn_blocks or ssm_blocks) else n_layers

    kv_state_bytes = 0.0
    if is_hybrid:
        state_size = float(meta.get(f"{arch}.ssm.state_size", 0))
        inner_size = float(meta.get(f"{arch}.ssm.inner_size", 0))
        conv_kernel = float(meta.get(f"{arch}.ssm.conv_kernel", 0))
        # per-layer recurrent buffer ~= SSM state matrix + conv1d state,
        # kept in F32 by llama.cpp regardless of weight quantization.
        # ESTIMATE (not verified against llama.cpp's actual allocator) --
        # good enough to size a never-swap budget, not a byte-exact claim.
        per_layer = (inner_size * state_size + conv_kernel * inner_size) * _SSM_STATE_DTYPE_BYTES
        kv_state_bytes = per_layer * len(ssm_blocks)

    return GGUFTopology(architecture=arch, n_layers=n_layers or len(attn_blocks | ssm_blocks),
                        n_attn_layers=n_attn_layers, n_kv_heads=n_kv_heads,
                        head_dim=head_dim, kv_state_bytes=kv_state_bytes,
                        is_hybrid=is_hybrid)
