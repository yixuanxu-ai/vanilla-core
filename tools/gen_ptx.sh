#!/bin/sh
# Regenerate src/kernels/cuda/ops.ptx from ops.cu (needs nvcc; users never do: the PTX is checked in).
# The PTX is retargeted to ISA 6.0 / sm_50, then checked by ptxas for sm_50 and sm_61, so it loads on drivers from 396 on
# and runs on every GPU from Maxwell on (the driver JIT-compiles it for the GPU it finds).
set -e
cd "$(dirname "$0")/../src/kernels/cuda"
nvcc -ptx -arch=compute_50 -O3 ops.cu -o ops.ptx.tmp 2>&1 | grep -v "deprecated" >&2 || true
{
  echo "// Generated from ops.cu by tools/gen_ptx.sh. Do not edit."
  sed -e 's/^\.version .*/.version 6.0/' -e 's/^\.target .*/.target sm_50/' -e '/^\/\//d' ops.ptx.tmp
} > ops.ptx
rm ops.ptx.tmp
for a in sm_50 sm_61; do ptxas -arch=$a ops.ptx -o /dev/null; done
echo "ops.ptx: $(grep -c '^\.visible \.entry' ops.ptx) kernels, ISA 6.0, checked by ptxas for sm_50 and sm_61"
