#!/usr/bin/env python3
"""Convert Hy3 compressed-tensors NVFP4 checkpoint -> modelopt format
for NVIDIA vLLM 26.06 (whose CT dispatcher lacks FP4 MoE).

Verified against 26.06's modelopt.py loader:
  CT name                          -> modelopt name       value transform
  *.experts.E.P.weight_packed      -> *.weight            bytes unchanged (uint8 fp4-packed)
  *.experts.E.P.weight_scale       -> *.weight_scale      unchanged (fp8 block scales)
  *.experts.E.P.weight_global_scale-> *.weight_scale_2    x -> 1/x  (CT encode-form vs modelopt decode-form)
  *.experts.E.P.input_global_scale -> *.input_scale       x -> 1/x  (ours are 1.0 -> 1.0)
  everything else                  -> unchanged
Config: strip CT quantization_config from config.json; emit legacy
hf_quant_config.json {"quantization": {"quant_algo": "NVFP4", ...}} with
exclude_modules translated from the CT ignore list.

Usage: python3 hy3-ct2modelopt.py <src_dir> <dst_dir>
Streams shard-by-shard; needs src size free at dst. ~20 min on NVMe.
"""
import glob, json, os, shutil, struct, sys

SRC = os.path.expanduser(sys.argv[1])
DST = os.path.expanduser(sys.argv[2])
os.makedirs(DST, exist_ok=True)
BUF = 64 * 1024 * 1024

def map_name(n):
    if ".experts." not in n:
        return n, None
    if n.endswith(".weight_packed"):
        return n[: -len("weight_packed")] + "weight", None
    if n.endswith(".weight_global_scale"):
        return n[: -len("weight_global_scale")] + "weight_scale_2", "inv"
    if n.endswith(".input_global_scale"):
        return n[: -len("input_global_scale")] + "input_scale", "inv"
    return n, None  # weight_scale and anything else unchanged

index = {"metadata": {"total_size": 0}, "weight_map": {}}
shards = sorted(glob.glob(os.path.join(SRC, "*.safetensors")))
for shard in shards:
    base = os.path.basename(shard)
    with open(shard, "rb") as f:
        hlen = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hlen))
        data_start = 8 + hlen
        meta = hdr.pop("__metadata__", None)
        new_hdr, inversions = {}, []
        for name, m in hdr.items():
            nn, op = map_name(name)
            new_hdr[nn] = m
            if op == "inv":
                inversions.append((m["data_offsets"][0], m["data_offsets"][1]))
            index["weight_map"][nn] = base
        if meta is not None:
            new_hdr["__metadata__"] = meta
        hj = json.dumps(new_hdr, separators=(",", ":")).encode()
        pad = (8 - len(hj) % 8) % 8
        hj += b" " * pad
        # stream out: new header + identical data blob (patch scalars after)
        with open(os.path.join(DST, base), "wb") as out:
            out.write(struct.pack("<Q", len(hj)))
            out.write(hj)
            f.seek(data_start)
            while True:
                chunk = f.read(BUF)
                if not chunk:
                    break
                out.write(chunk)
    # patch inverted scalars in the new shard
    if inversions:
        with open(os.path.join(DST, base), "r+b") as out:
            nds = 8 + len(hj)
            for off0, off1 in inversions:
                if off1 - off0 != 4:
                    raise RuntimeError(f"expected f32 scalar, got {off1-off0}B in {base}")
                out.seek(nds + off0)
                (v,) = struct.unpack("<f", out.read(4))
                out.seek(nds + off0)
                out.write(struct.pack("<f", 1.0 / v if v != 0 else 0.0))
    sz = os.path.getsize(os.path.join(DST, base))
    index["metadata"]["total_size"] += sz
    print(f"{base}: ok ({len(inversions)} scalars inverted)", flush=True)

json.dump(index, open(os.path.join(DST, "model.safetensors.index.json"), "w"))

# config.json: drop CT quant block (modelopt detection via hf_quant_config.json)
cfg = json.load(open(os.path.join(SRC, "config.json")))
cfg.pop("quantization_config", None)
json.dump(cfg, open(os.path.join(DST, "config.json"), "w"), indent=2)

json.dump(
    {
        "producer": {"name": "modelopt", "version": "ct-converted"},
        "quantization": {
            "quant_algo": "NVFP4",
            "kv_cache_quant_algo": None,
            "group_size": 16,
            "exclude_modules": [
                "lm_head",
                "model.embed_tokens",
                "*self_attn*",
                "*shared_mlp*",
                "*router*",
                "*eh_proj*",
                "model.layers.*.mlp.down_proj",
                "model.layers.*.mlp.gate_proj",
                "model.layers.*.mlp.up_proj",
            ],
        },
    },
    open(os.path.join(DST, "hf_quant_config.json"), "w"),
    indent=2,
)

# copy the small sidecars
for f in os.listdir(SRC):
    if f.endswith((".json", ".jinja", ".txt", ".py")) and f not in (
        "config.json", "model.safetensors.index.json",
    ) and not f.startswith("model-") and "bak" not in f:
        shutil.copy(os.path.join(SRC, f), os.path.join(DST, f))
print("CONVERT_DONE", flush=True)
