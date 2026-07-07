#!/usr/bin/env python3
"""GSM8K spot-eval (N problems) against Hy3 serve — judges W4A4 + scale-fix quality.
Usage: python3 hy3-gsm8k.py [N=50]
Reads gsm8k from the local HF cache (offline). Extracts final number, compares.
"""
import json, os, re, sys, threading, urllib.request

URL = os.environ.get("HY3_URL", "http://10.100.10.1:8000")
MODEL = "hy3-nvfp4-a4q"
N = int(sys.argv[1]) if len(sys.argv) > 1 else 50

os.environ["HF_DATASETS_OFFLINE"] = "1"
from datasets import load_dataset
ds = load_dataset("openai/gsm8k", "main", split="test").select(range(N))

def gold(ans):
    return ans.split("####")[-1].strip().replace(",", "")

def ask(q, out, i):
    body = {"model": MODEL, "max_tokens": 768, "temperature": 0.0,
            "messages": [{"role": "user", "content": q + "\n\nThink step by step, then give the final numeric answer after '####'."}]}
    r = urllib.request.Request(URL + "/v1/chat/completions",
        data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(r, timeout=600) as resp:
            txt = json.loads(resp.read())["choices"][0]["message"]["content"]
        m = re.findall(r"####\s*\$?(-?[\d,\.]+)", txt) or re.findall(r"(-?[\d,]+(?:\.\d+)?)", txt)
        out[i] = m[-1].replace(",", "").rstrip(".") if m else "NONE"
    except Exception as e:
        out[i] = f"ERR:{e}"

out = {}
threads = []
for i, row in enumerate(ds):
    th = threading.Thread(target=ask, args=(row["question"], out, i))
    th.start(); threads.append(th)
    if len(threads) % 4 == 0:  # cap in-flight at 4 (MAXSEQ)
        for t in threads: t.join()
        threads = []
for t in threads: t.join()

correct = sum(1 for i, row in enumerate(ds) if out.get(i) == gold(row["answer"]))
errs = sum(1 for v in out.values() if str(v).startswith("ERR"))
print(f"GSM8K: {correct}/{N} = {correct/N:.1%}  (errors: {errs})")
for i in list(range(min(3, N))):
    print(f"  ex{i}: got {out.get(i)} want {gold(ds[i]['answer'])}")
