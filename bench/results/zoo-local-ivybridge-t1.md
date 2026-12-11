threads=1 batch=1 rounds=3 onnxruntime 1.32.0

| model | vanilla-core (ms) | onnxruntime (ms) | speedup |
|---|---:|---:|---:|
| alexnet | 73.05 | 50.86 | 0.70x |
| densenet121 | 193.78 | 147.84 | 0.76x |
| efficientnet_b0 | 45.85 | 40.73 | 0.89x |
| mnasnet1_0 | 23.06 | 18.65 | 0.81x |
| mobilenet_v2 | 22.52 | 19.82 | 0.88x |
| mobilenet_v3_large | 17.95 | 15.62 | 0.87x |
| mobilenet_v3_small | 6.16 | 5.30 | 0.86x |
| regnet_y_400mf | 25.49 | 23.61 | 0.93x |
| resnet18 | 102.17 | 83.39 | 0.82x |
| resnet50 | 235.71 | 195.34 | 0.83x |
| squeezenet1_1 | 28.04 | 18.18 | 0.65x |
| vgg11_bn | 483.50 | 376.38 | 0.78x |
