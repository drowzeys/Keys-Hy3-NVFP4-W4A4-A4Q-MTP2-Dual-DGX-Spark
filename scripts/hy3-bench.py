#!/usr/bin/env python3
"""Hy3 TP=2 bench battery. Usage:
  python3 hy3-bench.py coherence
  python3 hy3-bench.py single [max_tokens]
  python3 hy3-bench.py conc 1 2 4 8          # concurrency sweep (true tokens via usage)
  python3 hy3-bench.py ctx 8000 48000 96000  # TTFT context sweep (approx token counts)
Target: http://10.100.10.1:8000 (override HY3_URL)
"""
import json, os, sys, time, threading, urllib.request

URL = os.environ.get("HY3_URL", "http://10.100.10.1:8000")
MODEL = "hy3-nvfp4-a4q"

def req(messages, max_tokens=128, stream=False, temperature=0.9, top_p=1.0):
    body = {"model": MODEL, "messages": messages, "max_tokens": max_tokens,
            "temperature": temperature, "top_p": top_p, "stream": stream}
    if stream:
        body["stream_options"] = {"include_usage": True}
    r = urllib.request.Request(URL + "/v1/chat/completions",
        data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    return urllib.request.urlopen(r, timeout=3600)

def stream_one(messages, max_tokens, out):
    t0 = time.time()
    ttft = None; toks = 0; text = []
    with req(messages, max_tokens, stream=True) as resp:
        for line in resp:
            line = line.decode().strip()
            if not line.startswith("data: ") or line == "data: [DONE]":
                continue
            d = json.loads(line[6:])
            if d.get("choices") and d["choices"][0].get("delta", {}).get("content"):
                if ttft is None: ttft = time.time() - t0
                text.append(d["choices"][0]["delta"]["content"])
            if d.get("usage"):
                toks = d["usage"]["completion_tokens"]
    out.append({"ttft": ttft, "toks": toks, "dur": time.time() - t0, "text": "".join(text)})

def coherence():
    tests = [
        "What is the capital of France? Answer in one sentence.",
        "Write a haiku about mountains.",
        "What is 17 * 23? Show your work briefly.",
    ]
    ok = 0
    for t in tests:
        out = []
        stream_one([{"role": "user", "content": t}], 200, out)
        r = out[0]
        print(f"\nQ: {t}\nA ({r['toks']} tok, ttft {r['ttft']:.2f}s): {r['text'][:300]}")
        if r["toks"] > 5 and "!!!!" not in r["text"]: ok += 1
    print(f"\nCOHERENCE: {ok}/{len(tests)} pass")

def single(max_tokens=512):
    out = []
    stream_one([{"role": "user", "content": "Explain how a transformer neural network works, in detail."}], max_tokens, out)
    r = out[0]
    gen_dur = r["dur"] - (r["ttft"] or 0)
    print(f"single-stream: {r['toks']} tok in {gen_dur:.1f}s decode = {r['toks']/gen_dur:.2f} tok/s (ttft {r['ttft']:.2f}s)")

def conc(levels):
    prompts = ["Write a detailed essay about the history of computing.",
               "Explain quantum entanglement to a graduate student.",
               "Describe the plot of a mystery novel set in Kyoto.",
               "Explain the rules of cricket in detail.",
               "Write a technical overview of TCP congestion control.",
               "Describe the geology of the Himalayas.",
               "Explain how vaccines work at the cellular level.",
               "Write about the economics of renewable energy."]
    for c in levels:
        out = []; threads = []
        t0 = time.time()
        for i in range(c):
            th = threading.Thread(target=stream_one,
                args=([{"role": "user", "content": prompts[i % len(prompts)]}], 256, out))
            th.start(); threads.append(th)
            time.sleep(0.3)  # stagger
        for th in threads: th.join()
        wall = time.time() - t0
        total = sum(r["toks"] for r in out)
        per = [r["toks"]/(r["dur"]-(r["ttft"] or 0)) for r in out if r["dur"] > (r["ttft"] or 0)]
        print(f"C{c}: agg {total/wall:.1f} tok/s wall | per-req mean {sum(per)/len(per):.1f} tok/s | {total} toks in {wall:.1f}s")

def ctx(sizes):
    filler = ("The quick brown fox jumps over the lazy dog. " * 20 + "\n")
    for n in sizes:
        # ~4 chars/token heuristic; build prompt near n tokens
        chars = int(n * 3.6)
        prompt = filler * (chars // len(filler) + 1)
        prompt = prompt[:chars] + "\n\nQuestion: how many words in the last sentence above? Answer briefly."
        out = []
        stream_one([{"role": "user", "content": prompt}], 32, out)
        r = out[0]
        print(f"ctx ~{n}: TTFT {r['ttft']:.2f}s ({r['toks']} out tok)")

if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "coherence"
    if cmd == "coherence": coherence()
    elif cmd == "single": single(int(sys.argv[2]) if len(sys.argv) > 2 else 512)
    elif cmd == "conc": conc([int(x) for x in sys.argv[2:]] or [1, 2, 4])
    elif cmd == "ctx": ctx([int(x) for x in sys.argv[2:]] or [8000, 24000])
