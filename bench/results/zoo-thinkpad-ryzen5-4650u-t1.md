threads=1 batch=1 rounds=3 onnxruntime 1.32.0

| model | vanilla-core (ms) | onnxruntime (ms) | speedup |
|---|---:|---:|---:|
| alexnet | 52.19 | 33.39 | 0.64x |
| densenet121 | 154.88 | 81.35 | 0.53x |
| efficientnet_b0 | 34.44 | 23.68 | 0.69x |
| mnasnet1_0 | 19.40 | 10.75 | 0.55x |
| mobilenet_v2 | 27.14 | 12.61 | 0.46x |
| mobilenet_v3_large | 18.47 | 11.37 | 0.62x |
| mobilenet_v3_small | 6.50 | 6.11 | 0.94x |
| regnet_y_400mf | 21.07 | 14.42 | 0.68x |
| resnet18 | 72.96 | 56.09 | 0.77x |
| resnet50 | 177.58 | 101.13 | 0.57x |
| squeezenet1_1 | 20.89 | 9.63 | 0.46x |
