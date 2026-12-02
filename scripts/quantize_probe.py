#!/usr/bin/env python3
"""How much does it cost to store a trained model in fewer bits? (docs/DESIGN.md, "Space: precision".)

    scripts/quantize_probe.py MODEL_DIR OUT_DIR SCHEME [TENSOR_NAME_PART,...]

Rewrites a single-node model directory (`cluster.txt`, `node0/node.txt`, `node0/weights.bin`) with every 2-D weight matrix ROUNDED to SCHEME and expanded back to float32 - exactly the
numbers a node would compute with if it kept the compact format and expanded each value on the fly (conversion bf16 -> fp32 is a shift and block dequantisation is an exact product,
so a node that did that would produce these bits). 1-D tensors (norm gains, biases) stay float32. The optional last argument lists name fragments of tensors to leave alone.

SCHEME (bits per weight, scales included):  fp32 32 | fp16 16 | bf16 16 | q8_b32 8.5 | q6_b32 6.5 | q5_b32 5.5 | q4_b32 4.5 | q4_b128 4.125 | q3_b32 3.5 | q2_b32 2.5
  qN_bB = symmetric N-bit integers with one float16 scale per block of B consecutive values (the scale is amax / (2^(N-1) - 1) of the block), like llama.cpp's Q8_0 / Q4_0 family.

Measure what the rounding costs on held-out text with the model's own evaluation (a run of one step at learning rate 0 changes nothing and prints the held-out loss):

    for s in fp32 bf16 q8_b32 q4_b32; do
      scripts/quantize_probe.py MODEL /tmp/q_$s $s && build/swarmllm train /tmp/q_$s --data CORPUS --steps 1 --lr 0 --batch 1 --val-windows 512 --log-every 100000 2>&1 | grep held-out | tail -1
    done

Needs numpy (this is a measuring tool, not part of the program; the swarmllm executable has no such dependency).
"""
import os
import shutil
import struct
import sys

import numpy as np


def bf16(x):
    """float32 -> bfloat16 (round to nearest even) -> float32."""
    u = x.view(np.uint32).astype(np.uint64)
    bias = ((u >> 16) & 1) + 0x7FFF
    return (((u + bias) & 0xFFFF0000).astype(np.uint32)).view(np.float32)


def block(x, bits, bsz):
    """Symmetric `bits`-bit integers, one float16 scale per `bsz` consecutive values; returns the dequantised float32 array."""
    flat = x.reshape(-1)
    n = flat.size
    pad = (-n) % bsz
    if pad:
        flat = np.concatenate([flat, np.zeros(pad, np.float32)])
    b = flat.reshape(-1, bsz)
    qmax = 2 ** (bits - 1) - 1
    qmin = -2 ** (bits - 1)
    scale = np.abs(b).max(axis=1, keepdims=True) / max(qmax, 1)
    scale = scale.astype(np.float16).astype(np.float32)
    scale[scale == 0] = 1.0
    q = np.clip(np.rint(b / scale), qmin, qmax)
    return (q * scale).astype(np.float32).reshape(-1)[:n].reshape(x.shape)


SCHEMES = {
    "fp32": lambda x: x,
    "fp16": lambda x: x.astype(np.float16).astype(np.float32),
    "bf16": bf16,
    "q8_b32": lambda x: block(x, 8, 32),
    "q6_b32": lambda x: block(x, 6, 32),
    "q5_b32": lambda x: block(x, 5, 32),
    "q4_b32": lambda x: block(x, 4, 32),
    "q4_b128": lambda x: block(x, 4, 128),
    "q3_b32": lambda x: block(x, 3, 32),
    "q2_b32": lambda x: block(x, 2, 32),
}


def main():
    if len(sys.argv) < 4 or sys.argv[3] not in SCHEMES:
        sys.exit(__doc__ + "\nschemes: " + " ".join(SCHEMES))
    src, dst, scheme = sys.argv[1], sys.argv[2], sys.argv[3]
    keep = set(sys.argv[4].split(",")) if len(sys.argv) > 4 else set()
    os.makedirs(dst + "/node0", exist_ok=True)
    shutil.copy(src + "/cluster.txt", dst + "/cluster.txt")
    shutil.copy(src + "/node0/node.txt", dst + "/node0/node.txt")
    raw = bytearray(open(src + "/node0/weights.bin", "rb").read())
    assert raw[:8] == b"TINYLLM1", "not a swarmllm weights file"
    n = struct.unpack_from("<Q", raw, 8)[0]
    fn = SCHEMES[scheme]
    changed = total = 0
    for i in range(n):   # the tensor table: 104 bytes per entry after the 32-byte header (name[64], ndim, dims[4], offset, bytes)
        off = 32 + 104 * i
        name = bytes(raw[off:off + 64]).split(b"\0")[0].decode()
        ndim = struct.unpack_from("<I", raw, off + 64)[0]
        shape = struct.unpack_from("<4I", raw, off + 68)[:ndim]
        offset, nbytes = struct.unpack_from("<2Q", raw, off + 88)
        arr = np.frombuffer(raw, dtype="<f4", count=nbytes // 4, offset=offset).reshape(shape).copy()
        total += arr.size
        if ndim >= 2 and not any(k in name for k in keep):
            changed += arr.size
            raw[offset:offset + nbytes] = fn(arr).astype("<f4").tobytes()
    open(dst + "/node0/weights.bin", "wb").write(bytes(raw))
    print("%s: %d of %d values rounded to %s" % (os.path.basename(dst.rstrip("/")), changed, total, scheme))


if __name__ == "__main__":
    main()
