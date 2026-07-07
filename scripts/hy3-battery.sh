#!/bin/bash
# Hy3 incumbent full battery — runs unattended, results to ~/hy3-results/
set -uo pipefail
R=~/hy3-results; mkdir -p $R
URL=http://10.100.10.1:8000

echo "[$(date +%T)] waiting for API..." | tee $R/battery.log
until curl -sm3 $URL/v1/models 2>/dev/null | grep -q hy3; do sleep 10; done
echo "[$(date +%T)] API UP — battery start" | tee -a $R/battery.log

run() { local L=$1; echo "=== $L [$(date +%T)] ===" | tee -a $R/battery.log; shift; "$@" 2>&1 | tee $R/$L.txt | tail -3; }

run coherence  python3 ~/hy3-bench.py coherence
run single     python3 ~/hy3-bench.py single 512
run gsm8k      python3 ~/hy3-gsm8k.py 50
run conc       python3 ~/hy3-bench.py conc 1 2 4 8
run ctx        python3 ~/hy3-bench.py ctx 8000 48000 96000 192000 250000

# MTP acceptance from rank0 metrics
curl -sm10 $URL/metrics 2>/dev/null | grep -E "spec_decode|accepted" > $R/mtp-metrics.txt
echo "[$(date +%T)] BATTERY_COMPLETE" | tee -a $R/battery.log
