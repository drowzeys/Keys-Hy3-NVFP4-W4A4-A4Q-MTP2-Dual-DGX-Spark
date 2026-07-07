#!/usr/bin/env python3
"""Convert kodelow/Hy3-NVFP4-W4A16 -> W4A4 (dynamic-local activation quant).

What it does (in-place on a local checkpoint dir):
 1. Scans all shard headers for expert `*.{gate,up,down}_proj.weight_global_scale`
    tensors and synthesizes a sibling `*.input_global_scale` F32[1] = 1.0 for each.
    (kNvfp4Dynamic = runtime local group-16 fp8 scales + static per-tensor global.
     global=1.0 => no clipping below act amax 2688; e4m3 scale range covers the
     observed 2..4800 amax span from real W4A4 checkpoints with mild coarseness
     only at the very quiet end. Override with SCALE env if quality tests say so.)
 2. Writes them into one new shard `model-input-scales.safetensors`.
 3. Adds entries to model.safetensors.index.json.
 4. Patches config.json quantization_config.config_groups.group_0 with
    input_activations {fp4, tensor_group/16, symmetric, dynamic:"local"} so the
    vLLM compressed-tensors dispatcher takes the W4A4 path
    (CompressedTensorsW4A4Nvfp4MoEMethod, use_a16=False) and the nvfp4 oracle can
    select the flashinfer-cutlass NVFP4 MoE backend instead of marlin.
Idempotent: re-running skips work already done. Backups: config.json.bak-a16,
index .bak-a16.
"""
import glob, json, os, struct, sys

D = os.path.expanduser(sys.argv[1] if len(sys.argv) > 1 else "~/models-hy3")
SCALE = float(os.environ.get("SCALE", "1.0"))
NEW_SHARD = "model-input-scales.safetensors"

# 1. collect expert weight_global_scale names from all shard headers
names = []
for shard in sorted(glob.glob(os.path.join(D, "model-*-of-*.safetensors"))):
    with open(shard, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(n))
    for k in hdr:
        if ".experts." in k and k.endswith("proj.weight_global_scale"):
            names.append(k.replace("weight_global_scale", "input_global_scale"))
names = sorted(set(names))
if not names:
    sys.exit("no expert weight_global_scale tensors found — download incomplete?")
print(f"synthesizing {len(names)} input_global_scale tensors (value {SCALE})")

# 2. write new shard (pure safetensors format: u64 header-len + json + data)
hdr = {}
for i, k in enumerate(names):
    hdr[k] = {"dtype": "F32", "shape": [1], "data_offsets": [i * 4, i * 4 + 4]}
hj = json.dumps(hdr, separators=(",", ":")).encode()
pad = (8 - len(hj) % 8) % 8  # 8-byte align like stock writers
hj += b" " * pad
with open(os.path.join(D, NEW_SHARD), "wb") as f:
    f.write(struct.pack("<Q", len(hj)))
    f.write(hj)
    f.write(struct.pack("<f", SCALE) * len(names))
print(f"wrote {NEW_SHARD} ({(8 + len(hj) + 4*len(names))/1e6:.1f} MB)")

# 3. patch index
idx_path = os.path.join(D, "model.safetensors.index.json")
if os.path.exists(idx_path):
    idx = json.load(open(idx_path))
    if not os.path.exists(idx_path + ".bak-a16"):
        os.rename(idx_path, idx_path + ".bak-a16")
    added = 0
    for k in names:
        if idx["weight_map"].get(k) != NEW_SHARD:
            idx["weight_map"][k] = NEW_SHARD
            added += 1
    idx.get("metadata", {}).setdefault("total_size", 0)
    idx["metadata"]["total_size"] = idx["metadata"].get("total_size", 0) + 4 * added
    json.dump(idx, open(idx_path, "w"), indent=2)
    print(f"index patched (+{added} entries)")
else:
    print("WARNING: no index json found (yet) — re-run after download completes")

# 4. patch config quantization_config
cfg_path = os.path.join(D, "config.json")
cfg = json.load(open(cfg_path))
g0 = cfg["quantization_config"]["config_groups"]["group_0"]
if "input_activations" not in g0 or g0["input_activations"] is None:
    if not os.path.exists(cfg_path + ".bak-a16"):
        import shutil
        shutil.copy(cfg_path, cfg_path + ".bak-a16")
    g0["input_activations"] = {
        "num_bits": 4,
        "type": "float",
        "strategy": "tensor_group",
        "group_size": 16,
        "symmetric": True,
        "dynamic": "local",
    }
    json.dump(cfg, open(cfg_path, "w"), indent=2)
    print("config.json: input_activations added (W4A4 dynamic-local)")
else:
    print("config.json already W4A4")
print("DONE — W4A4 conversion complete")
