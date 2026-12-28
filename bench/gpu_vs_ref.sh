# vanilla-core's GPU executor on the inputs and float64 references bench/gpu_rivals.py wrote (REFS dir), one JSON line each
REFS=${1:?refs dir}
for m in bench/out/gate/pedestrians.onnx:3,320,320 bench/out/zoo/resnet18.onnx:3,224,224 bench/out/zoo/resnet50.onnx:3,224,224 bench/out/zoo/mobilenet_v2.onnx:3,224,224 bench/out/zoo/regnet_y_400mf.onnx:3,224,224 bench/out/zoo/densenet121.onnx:3,224,224 bench/out/zoo/mnasnet1_0.onnx:3,224,224 bench/out/zoo/mobilenet_v3_small.onnx:3,224,224 bench/out/zoo/efficientnet_b0.onnx:3,224,224 bench/out/zoo/squeezenet1_1.onnx:3,224,224; do
  f=${m%%:*}; s=${m##*:}; n=$(basename $f .onnx)
  for b in 1 8; do
    if [ -f $REFS/$n-b$b.in.f32 ]; then extra="--input $REFS/$n-b$b.in.f32 --ref $REFS/$n-b$b.ref.f64"; else extra=""; fi
    timeout 600 ./target/release/examples/vn cuda $f $b,$s --seconds ${SECONDS_PER:-2} $extra 2>&1 | tail -1
  done
done
