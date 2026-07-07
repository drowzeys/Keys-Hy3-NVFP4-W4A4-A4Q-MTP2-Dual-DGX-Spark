# Results — incumbent stack (aeon 0.24 + A4Q), 2026-07-07

Config: TP=2 (2× DGX Spark GB10, 200G RoCE), W4A4 flashinfer-cutlass, nvfp4 KV,
A4Q=1, util 0.85, BTOK 2048, max_model_len 262144, hy_v3 parsers, enforce-eager.

## Quality
- Coherence: 3/3 (facts / verse / arithmetic-with-working)
- GSM8K-50 (temp 0): **92.0% (46/50, 0 errors)** — see gsm8k.txt

## Speed (eager)
| Mode | single-stream | notes |
|---|---|---|
| no MTP | 11.70 tok/s | TTFT 0.25s warm (single-eager baseline, 32K smoke serve) |
| MTP k=2 | **18.78 tok/s** | +61%; acceptance 56% of drafts, ~2.1 tok/step |

Concurrency (no MTP, 32K smoke serve): C1 11.6 / C2 21.8 / C4 32.8 tok/s aggregate.
Concurrency (MTP k=2): see conc.txt. Memory: weights 84.5G/node, KV pool 393,760 tok.

## TTFT context sweep (A4Q on, eager; prefix caching ENABLED — treat as optimistic;
re-measure with --no-enable-prefix-caching for absolutes)
| ctx | TTFT |
|---|---|
| 8K | 4.6s |
| 48K | 32.0s |
| 96K | 66.2s |
| 192K | 210.9s |
| 250K | 181.1s (cache-assisted — shared filler prefix) |

Further probes (EAGER=0 compiled, MTP k-sweep, A4Q on/off A/B, challenger stacks)
land in this directory as they complete.
