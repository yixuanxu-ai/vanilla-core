# Weight formats on real photos (local Ivy Bridge, 2026-12-11)

1000 Imagenette validation photos, pretrained torchvision ImageNet models, 1000-way top-1.
`agree` = same top-1 as PyTorch fp32. `g` = calibrated (GPTQ) on 128 Imagenette *training*
photos. Produced by `bench/real.py` + `bench/formats_sweep.sh`.

| model | format | file | top-1 % | agree % | torch top-1 in top-5 % |
|---|---|---:|---:|---:|---:|
| resnet18 | f32 | 46.7MB | 64.8 | 100.0 | 100.0 |
| resnet18 | f16 | 23.4MB | 64.8 | 100.0 | 100.0 |
| resnet18 | q8 | 12.4MB | 65.1 | 99.1 | 100.0 |
| resnet18 | q4 | 7.6MB | 64.0 | 91.2 | 99.8 |
| resnet18 | q2 | 4.8MB | 28.7 | 32.8 | 58.1 |
| resnet18 | q1 | 3.4MB | 0.0 | 0.0 | 0.0 |
| resnet18 | q8 (calibrated) | 12.4MB | 64.9 | 99.8 | 100.0 |
| resnet18 | q4 (calibrated) | 7.6MB | 64.9 | 96.2 | 100.0 |
| resnet18 | q2 (calibrated) | 4.8MB | 59.9 | 79.0 | 95.6 |
| resnet18 | q1 (calibrated) | 3.4MB | 0.0 | 0.1 | 0.2 |
| resnet50 | f32 | 102.1MB | 79.4 | 100.0 | 100.0 |
| resnet50 | f16 | 51.1MB | 79.4 | 100.0 | 100.0 |
| resnet50 | q8 | 27.2MB | 79.7 | 98.3 | 100.0 |
| resnet50 | q4 | 17.0MB | 71.0 | 83.0 | 98.0 |
| resnet50 | q2 | 11.1MB | 0.0 | 0.0 | 0.9 |
| resnet50 | q1 | 8.2MB | 0.0 | 0.0 | 0.0 |
| resnet50 | q8 (calibrated) | 27.2MB | 79.2 | 99.7 | 100.0 |
| resnet50 | q4 (calibrated) | 17.0MB | 78.2 | 95.5 | 100.0 |
| resnet50 | q2 (calibrated) | 11.1MB | 51.5 | 58.5 | 81.6 |
| resnet50 | q1 (calibrated) | 8.2MB | 0.0 | 0.0 | 0.1 |
| mobilenet_v2 | f32 | 14.0MB | 64.7 | 100.0 | 100.0 |
| mobilenet_v2 | f16 | 7.4MB | 64.7 | 99.8 | 100.0 |
| mobilenet_v2 | q8 | 4.0MB | 64.7 | 94.5 | 100.0 |
| mobilenet_v2 | q4 | 3.0MB | 38.8 | 48.8 | 74.4 |
| mobilenet_v2 | q2 | 2.5MB | 0.0 | 0.0 | 0.1 |
| mobilenet_v2 | q1 | 2.2MB | 0.0 | 0.0 | 0.0 |
| mobilenet_v2 | q8 (calibrated) | 4.0MB | 64.6 | 98.1 | 100.0 |
| mobilenet_v2 | q4 (calibrated) | 3.0MB | 58.5 | 78.3 | 96.8 |
| mobilenet_v2 | q2 (calibrated) | 2.5MB | 2.1 | 2.2 | 6.3 |
| mobilenet_v2 | q1 (calibrated) | 2.2MB | 9.6 | 8.9 | 9.2 |
| mobilenet_v3_large | f32 | 21.9MB | 71.6 | 100.0 | 100.0 |
| mobilenet_v3_large | f16 | 11.4MB | 71.6 | 100.0 | 100.0 |
| mobilenet_v3_large | q8 | 6.1MB | 71.6 | 96.6 | 100.0 |
| mobilenet_v3_large | q4 | 4.3MB | 49.5 | 58.6 | 84.6 |
| mobilenet_v3_large | q2 | 3.2MB | 0.0 | 0.0 | 0.3 |
| mobilenet_v3_large | q1 | 2.7MB | 0.0 | 0.0 | 0.0 |
| mobilenet_v3_large | q8 (calibrated) | 6.1MB | 71.3 | 98.3 | 100.0 |
| mobilenet_v3_large | q4 (calibrated) | 4.3MB | 67.4 | 88.0 | 99.0 |
| mobilenet_v3_large | q2 (calibrated) | 3.2MB | 12.4 | 12.8 | 22.3 |
| mobilenet_v3_large | q1 (calibrated) | 2.7MB | 0.0 | 0.0 | 4.2 |
| efficientnet_b0 | f32 | 21.1MB | 77.0 | 100.0 | 100.0 |
| efficientnet_b0 | f16 | 11.2MB | 77.0 | 99.8 | 100.0 |
| efficientnet_b0 | q8 | 6.1MB | 75.9 | 96.4 | 100.0 |
| efficientnet_b0 | q4 | 4.3MB | 53.7 | 63.2 | 86.3 |
| efficientnet_b0 | q2 | 3.3MB | 0.0 | 0.0 | 0.1 |
| efficientnet_b0 | q1 | 2.8MB | 0.0 | 0.0 | 0.1 |
| efficientnet_b0 | q8 (calibrated) | 6.1MB | 76.8 | 99.2 | 100.0 |
| efficientnet_b0 | q4 (calibrated) | 4.3MB | 75.0 | 91.9 | 99.9 |
| efficientnet_b0 | q2 (calibrated) | 3.3MB | 30.7 | 35.6 | 55.9 |
| efficientnet_b0 | q1 (calibrated) | 2.8MB | 0.0 | 0.0 | 0.0 |
| regnet_y_400mf | f32 | 17.4MB | 71.3 | 100.0 | 100.0 |
| regnet_y_400mf | f16 | 9.3MB | 71.3 | 100.0 | 100.0 |
| regnet_y_400mf | q8 | 5.0MB | 71.5 | 97.8 | 100.0 |
| regnet_y_400mf | q4 | 3.2MB | 63.9 | 72.8 | 92.5 |
| regnet_y_400mf | q2 | 2.2MB | 0.0 | 0.0 | 0.1 |
| regnet_y_400mf | q1 | 1.6MB | 0.0 | 0.0 | 0.0 |
| regnet_y_400mf | q8 (calibrated) | 5.0MB | 71.2 | 98.7 | 100.0 |
| regnet_y_400mf | q4 (calibrated) | 3.2MB | 69.8 | 89.5 | 99.5 |
| regnet_y_400mf | q2 (calibrated) | 2.2MB | 31.7 | 36.8 | 61.6 |
| regnet_y_400mf | q1 (calibrated) | 1.6MB | 0.0 | 0.3 | 0.3 |
