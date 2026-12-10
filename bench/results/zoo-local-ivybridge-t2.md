threads=2 batch=1 rounds=3 onnxruntime 1.32.0

| model | vanilla-core (ms) | onnxruntime (ms) | speedup |
|---|---:|---:|---:|
| alexnet | 41.75 | 35.84 | 0.86x |
| densenet121 | 117.82 | 86.80 | 0.74x |
| efficientnet_b0 | 27.83 | 25.16 | 0.90x |
| mnasnet1_0 | 13.65 | 10.78 | 0.79x |
| mobilenet_v2 | 13.68 | 12.44 | 0.91x |
| mobilenet_v3_large | 11.23 | 10.05 | 0.89x |
| mobilenet_v3_small | 4.01 | 3.68 | 0.92x |
| regnet_y_400mf | 15.46 | 14.21 | 0.92x |
| resnet18 | 56.86 | 45.11 | 0.79x |
| resnet50 | 132.45 | 105.95 | 0.80x |
| squeezenet1_1 | 16.61 | 10.47 | 0.63x |
| vgg11_bn | 263.84 | 220.74 | 0.84x |
