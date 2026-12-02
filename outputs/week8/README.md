# Итоговые артефакты недели 8 (`outputs/week8/`)

Все таблицы и графики воспроизводятся одной командой:

```bash
uv run python -m deeplearning.report --smoke --benchmark
```

Скрипт пересчитывает метрики всех 15-классовых моделей с нуля по `data/processed15/test` и сверяет их с сохранёнными `test_metrics.json` (любое расхождение вызывает ошибку). Повторный запуск без `--benchmark` даёт побайтово идентичные таблицы.

## Состав файлов

- **`summary.json`** — единая сводка всех итоговых таблиц недели 8.
- **`model_comparison.csv` / `model_comparison.md`** — сравнение моделей на 15 классах (`225` test-снимков): `GestureCNN` (20 ep и 80 ep + aug), `MobileNetV3Small` (`mobilenet_15`), `Fusion v1` (`mobilenet_landmark_fusion_15`), `Fusion v2` (`fusion_final`) и inference-time masking ablation (`--without-landmarks`).
- **`per_class_metrics.csv` / `per_class_metrics.md`** — precision, recall и F1 по каждому из 15 классов (`cnn15_aug_long`, `mobilenet_15`, `fusion_final`).
- **`confusion_matrix_final.csv` / `confusion_matrix_final_normalized.csv`** — абсолютная и нормированная по строкам матрицы ошибок `fusion_final`.
- **`error_pairs.csv` / `error_pairs.md`** — направленные пары ошибок (`mobilenet_15` vs `fusion_final`).
- **`landmark_subsets.csv`** — точность на подмножествах test с найденными (`212`) и отсутствующими (`13`) landmarks.
- **`landmark_coverage.csv`** — покрытие `data/processed15/landmarks_cache.json` по сплитам и по классам.
- **`experiments_plan.md`** — план экспериментов 3c, зафиксированный до запуска обучения.
- **`experiments.json`** — полные результаты 5-конфиговой сетки, 3-seed подтверждения (`ddof=1`), проверки повторяемости MPS и последующих проверок чувствительности (`post_hoc_sensitivity_checks`).
- **`experiments_summary.csv` / `experiments_summary.md`** — читаемые таблицы экспериментов, парного сравнения `v1`/`v2` и 3-seed `mean ± std (ddof=1)`.
- **`history_6class.csv` / `history_6class.md`** — отдельная историческая таблица 6-классовых прогонов недель 3–6 из `outputs/history/` (**другой test-набор, 270 фото**).
- **`smoothing_scenarios.json` / `smoothing_scenarios.md`** — 6 детерминированных сценариев проверки `PredictionSmoother` и `FALLBACK_VISUAL`.
- **`smoke_detector_pipeline.json` / `smoke_detector_pipeline.md`** — проверка работоспособности конвейера «детектор → crop → классификатор» на 15 тестовых снимках (не оценка точности).
- **`benchmark_live.json` / `benchmark_live.md`** — замеры задержки по стадиям (медиана, разброс медиан, p95 мс) и диапазона пропускной способности конвейера (кадров/с): прогрев 30 кадров + 3 независимых повтора по 200 кадров.
- **`final_fusion_ablation_no_landmarks/`** — артефакты inference-time masking ablation (`--without-landmarks`) для `fusion_final`.
- **`four_fusion_preview.png` / `.json` / `_crop.png`** — пример работы полного live-конвейера на тестовом фото класса `four`.
- **`gestures15_examples.png`** — сетка примеров всех 15 классов датасета.
- **`plots/`** — итоговые графики:
  - `model_comparison.png`
  - `per_class_f1.png`
  - `confusion_matrix_final.png`
  - `learning_curves_final.png`
  - `modality_dropout_grid.png`
