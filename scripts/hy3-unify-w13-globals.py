#!/usr/bin/env python3
"""Unify gate/up (w1/w3) weight_global_scale per expert in Hy3-NVFP4 shards.

vLLM's fused w13 NVFP4 kernel applies ONE global scale per expert (gate's,
shard 0). This checkpoint (qstream) quantized gate/up independently (ratio
0.51..1.92) -> up_proj dequantizes with the wrong global. Fix offline, exactly:

For each expert where g_gate != g_up:
    new global for up := g_gate
    up local scales (fp8 e4m3) *= (g_gate / g_up)  [keeps w = fp4*local/global constant]
Rescaling is done in fp32 with round-to-nearest e4m3 re-encode, clamped to
e4m3 range. In-place shard rewrite (offsets unchanged - same dtypes/sizes).
Creates <shard>.bak-w13 ONLY if BACKUP=1 (default 0: 99 shards, disk cost).
Idempotent: after first run all pairs match and nothing rewrites.
"""
import glob, json, os, struct, sys
import numpy as np

D = os.path.expanduser(sys.argv[1] if len(sys.argv) > 1 else "~/models-hy3")
BACKUP = os.environ.get("BACKUP", "0") == "1"

# ---- e4m3 codec via 256-entry LUT (bit pattern -> float) ----
def e4m3_to_f32(b):
    s = -1.0 if b & 0x80 else 1.0
    e = (b >> 3) & 0xF
    m = b & 0x7
    if e == 0xF and m == 0x7:
        return float("nan")
    if e == 0:
        return s * m * 2.0**-9          # subnormal
    return s * (1 + m / 8.0) * 2.0 ** (e - 7)

DEC = np.array([e4m3_to_f32(i) for i in range(256)], dtype=np.float32)
# encode: nearest LUT entry (positive half only; scales are positive)
POS = np.array([(i, DEC[i]) for i in range(128) if not np.isnan(DEC[i])])
POS_BITS = POS[:, 0].astype(np.uint8)
POS_VALS = POS[:, 1].astype(np.float32)
ORDER = np.argsort(POS_VALS)
SV, SB = POS_VALS[ORDER], POS_BITS[ORDER]

def encode_e4m3(x):
    x = np.clip(x, 0.0, 448.0)
    idx = np.searchsorted(SV, x)
    idx = np.clip(idx, 1, len(SV) - 1)
    lo, hi = SV[idx - 1], SV[idx]
    pick_hi = (x - lo) > (hi - x)
    return np.where(pick_hi, SB[idx], SB[idx - 1]).astype(np.uint8)

fixed = skipped = 0
for shard in sorted(glob.glob(os.path.join(D, "model-*-of-*.safetensors"))):
    with open(shard, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(n))
    base = 8 + n
    gates = [k for k in hdr if k.endswith("gate_proj.weight_global_scale") and ".experts." in k]
    if not gates:
        continue
    work = []
    with open(shard, "rb") as f:
        for kg in gates:
            ku = kg.replace("gate_proj", "up_proj")
            ks = ku.replace("weight_global_scale", "weight_scale")
            if ku not in hdr or ks not in hdr:
                continue  # up scale tensor in another shard - handle via pass 2 if ever seen
            f.seek(base + hdr[kg]["data_offsets"][0]); g_gate = struct.unpack("<f", f.read(4))[0]
            f.seek(base + hdr[ku]["data_offsets"][0]); g_up = struct.unpack("<f", f.read(4))[0]
            if g_up == 0 or abs(g_gate / g_up - 1.0) < 1e-6:
                skipped += 1
                continue
            work.append((ku, ks, g_gate, g_up))
    if not work:
        continue
    if BACKUP and not os.path.exists(shard + ".bak-w13"):
        import shutil; shutil.copy(shard, shard + ".bak-w13")
    with open(shard, "r+b") as f:
        for ku, ks, g_gate, g_up in work:
            ratio = g_gate / g_up
            off = hdr[ks]["data_offsets"]
            f.seek(base + off[0])
            raw = np.frombuffer(f.read(off[1] - off[0]), dtype=np.uint8)
            vals = DEC[raw] * ratio
            f.seek(base + off[0])
            f.write(encode_e4m3(vals).tobytes())
            f.seek(base + hdr[ku]["data_offsets"][0])
            f.write(struct.pack("<f", g_gate))
            fixed += 1
    print(f"{os.path.basename(shard)}: fixed {len(work)}")
print(f"DONE: {fixed} up_proj rescaled, {skipped} already matched")
