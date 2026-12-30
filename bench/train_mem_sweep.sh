#!/bin/bash
# Largest trainable model per memory budget: grows each configuration's size until its peak RSS passes CAP MB
# (default 1600), one JSON line per run into OUT. Engines: vanilla (examples/train_mem) and PyTorch (bench/train_mem.py).
# usage: bench/train_mem_sweep.sh OUT [CAP] [THREADS] [PYTHON] [ONLY]   (ONLY: run just the sweeps whose line matches)
OUT=$1; CAP=${2:-1600}; T=${3:-4}; PY=${4:-python3}
V=${VANILLA_TRAIN_MEM:-target/release/examples/train_mem}
run() { # $1 engine, rest: args; prints peak or "fail"
  local e=$1; shift
  local line
  if [ "$e" = vanilla ]; then line=$($V "$@" --steps 2 --threads $T 2>/dev/null | tail -1); else line=$($PY bench/train_mem.py "$@" --steps 2 --threads $T 2>/dev/null | tail -1); fi
  if [ -z "$line" ]; then echo "{\"framework\": \"$e\", \"args\": \"$*\", \"failed\": true}" >> $OUT; echo fail; return; fi
  echo "$line" >> $OUT
  echo "$line" | sed -E 's/.*"peak_mb": ([0-9.]+).*/\1/'
}
ONLY=${5:-}
sweep() { # $1 engine, $2 model, $3 "sizes", rest: batch opt flags
  local e=$1 m=$2 sizes=$3; shift 3
  if [ -n "$ONLY" ] && ! echo "$e $m $*" | grep -qE "$ONLY"; then return; fi
  for s in $sizes; do
    p=$(run $e $m $s "$@")
    echo "$e $m $s $* -> $p MB" >&2
    [ "$p" = fail ] && break
    awk -v p=$p -v c=$CAP 'BEGIN { exit !(p > c) }' && break
  done
}
MLP="1024 1536 2048 3072 4096 5120 6144 7168 8192 9216 10240"
WRN="1 2 3 4 5 6 7 8 10 12 14 16"
sweep pytorch mlp "$MLP" 64 sgd
sweep pytorch mlp "$MLP" 64 adafactor
sweep vanilla mlp "$MLP" 64 adam
sweep vanilla mlp "$MLP" 64 adam --fused
sweep vanilla mlp "$MLP" 64 sgd --fused
sweep vanilla mlp "$MLP" 64 adafactor --fused
sweep pytorch mlp "$MLP" 64 adam
sweep pytorch mlp "$MLP" 64 adamw
sweep vanilla mlp "$MLP" 64 adamw --fused
sweep pytorch wrn "$WRN" 64 adam
sweep pytorch wrn "$WRN" 64 adam --ckpt
sweep vanilla wrn "$WRN" 64 adam
sweep vanilla wrn "$WRN" 64 adam --fused --ckpt
sweep pytorch wrn "$WRN" 64 adamw --ckpt
sweep vanilla wrn "$WRN" 64 adamw --fused --ckpt
sweep vanilla wrn "$WRN" 64 adafactor --fused --ckpt
