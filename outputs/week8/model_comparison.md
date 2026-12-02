# Сравнение моделей на 15 классах (`data/processed15/test`, 225 снимков)

| Модель | Архитектура | Эпоха | Val Loss | Test Accuracy | Ошибок | Test Loss | Macro-P | Macro-R | Macro-F1 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| GestureCNN (20 ep) | `GestureCNN` | 20 | 1.0520 | 64.00% (144/225) | 81 | 1.0761 | 0.6511 | 0.6400 | 0.6279 |
| GestureCNN (80 ep, aug) | `GestureCNN` | 77 | 0.6478 | 77.33% (174/225) | 51 | 0.5972 | 0.7831 | 0.7733 | 0.7734 |
| MobileNetV3Small (image-only) | `MobileNetV3Small` | 15 | 0.3418 | 89.33% (201/225) | 24 | 0.3600 | 0.9048 | 0.8933 | 0.8948 |
| Fusion v1 (код до исправлений) | `MobileNetLandmarkFusion` | 13 | 0.1541 | 96.00% (216/225) | 9 | 0.1674 | 0.9628 | 0.9600 | 0.9593 |
| Fusion v2 (fusion_final) | `MobileNetLandmarkFusion` | 19 | 0.1205 | 96.44% (217/225) | 8 | 0.1642 | 0.9654 | 0.9644 | 0.9642 |
| Fusion v2 (--without-landmarks) | `MobileNetLandmarkFusion` | 19 | — | 85.33% (192/225) | 33 | 0.4809 | 0.8722 | 0.8533 | 0.8543 |
