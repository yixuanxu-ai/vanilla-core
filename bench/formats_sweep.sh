#!/bin/sh
# Accuracy of every weight format on real photos, plain rounding vs calibrated (GPTQ).
#   sh bench/formats_sweep.sh REAL_DIR VN_BINARY > results.txt
# REAL_DIR from bench/real.py (images.vt, calib.vt, MODEL.onnx, MODEL.torch.vt).
R=$1; VN=$2; T=${3:-4}
mkdir -p "$R/q"
for m in resnet18 resnet50 mobilenet_v2 mobilenet_v3_large efficientnet_b0 regnet_y_400mf; do
  [ -f "$R/$m.vn" ] || "$VN" convert "$R/$m.onnx" "$R/$m.vn" >/dev/null
  for q in f32 f16 q8 q4 q2 q1 q8g q4g q2g q1g; do
    f="$R/$m.vn"
    case $q in
      f32) ;;
      *g) f="$R/q/$m.$q.vn"; "$VN" quantize "$R/$m.vn" "$f" "${q%g}" --calib "$R/calib.vt" --threads "$T" >/dev/null 2>&1 ;;
      *) f="$R/q/$m.$q.vn"; "$VN" quantize "$R/$m.vn" "$f" "$q" --threads "$T" >/dev/null ;;
    esac
    "$VN" eval "$f" "$R/images.vt" "$R/$m.torch.vt" --threads "$T" | python3 -c "
import json, os, sys
d = json.loads(sys.stdin.read())
print(f\"$m $q {os.path.getsize('$f')/1e6:.1f}MB top1 {d['top1']:.1f} agree {d['top1_agree_torch']:.1f} top5 {d['torch_top1_in_top5']:.1f}\", flush=True)"
  done
done
