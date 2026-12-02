# Распознавание 15 статических жестов руки по веб-камере

Учебный ML-проект на Python 3.12 (`uv`, PyTorch, torchvision, MediaPipe, OpenCV) для распознавания 15 статических жестов руки в реальном времени. Основная модель — `MobileNetLandmarkFusion`: визуальный бэкбон `MobileNetV3-Small` (`224×224×3 → 576 → 1024`) объединён с 21 нормализованной ключевой точкой кисти MediaPipe (`landmark_branch`: `42 → 64 → 64`) и классифицирует жест с временным сглаживанием, проверкой стабильности, однократными реакциями и визуальным fallback при потере ориентиров.

## Итоговые результаты (`data/processed15/test`, 225 снимков, 15 классов)

| Модель | Архитектура | Val Loss | Test Accuracy | Ошибок | Macro-F1 |
|---|---|---:|---:|---:|---:|
| `w8_cnn15_s42` (20 ep, протокол нед. 3) | `GestureCNN` | 1.0520 | 64.00% (144/225) | 81 | 0.6279 |
| `w8_cnn15_aug_long_s123` (80 ep, +аугм.) | `GestureCNN` | 0.6478 | 77.33% (174/225) | 51 | 0.7734 |
| `mobilenet_15` (image-only) | `MobileNetV3Small` | 0.3418 | 89.33% (201/225) | 24 | 0.8948 |
| `mobilenet_landmark_fusion_15` (v1, код до исправлений) | `MobileNetLandmarkFusion` | 0.1541 | 96.00% (216/225) | 9 | 0.9593 |
| **`fusion_final` (v2, по умолчанию)** | **`MobileNetLandmarkFusion`** | **0.1205** | **96.44% (217/225)** | **8** | **0.9642** |
| `fusion_final` (`--without-landmarks`, абляция) | `MobileNetLandmarkFusion` | — | 85.33% (192/225) | 33 | 0.8543 |

- **Поставляемый чекпоинт (`fusion_final`):** `96.44%` (`217/225`), `Macro-F1 = 0.9642`. Оценка по 3 seed (`42, 123, 2025`, выборочное `ddof=1`): **`95.85% ± 0.68%`**, `Macro-F1 = 0.9583 ± 0.0068`.
- **`v1` vs `v2`:** на test различие составляет 1 снимок (`216/225` vs `217/225`, в пределах шума); `v2` выбрана моделью по умолчанию, так как воспроизводится текущим кодом и выигрывает по `val_loss` на всех трёх seed (`0.1314 ± 0.0098` против `0.1579 ± 0.0144`).
- **Пропускная способность конвейера** (`outputs/week8/benchmark_live.json`, `Apple M4 Pro`, 3×200 кадров): на полных кадрах веб-камеры `1920×1080` с рукой (`200/200`) при классификаторе на `mps` — **45.3–47.3 кадров/с** (`21.50 мс` медиана: детектор `9.01 мс`, crop `3.78 мс`, классификатор `8.29 мс`; без ожидания захвата камеры). Программный конвейер быстрее веб-камеры (`~30 кадр/с`), поэтому узкое место в live-режиме — сама камера; замер охватывает стадии детектор, crop и классификатор, отрисовка интерфейса и сглаживание в него не входят, поэтому частота кадров окна live-приложения может быть ниже. Для справки на кропах `test-фото` (`256×256`, с рукой `192/200`): `120.6–122.6 кадров/с` на `mps` (классификатор `6.02 мс`) и `12.2–12.7 кадров/с` на `cpu` (классификатор `74.91 мс`; на macOS детектор MediaPipe всегда работает на GPU/Metal).
- Подробные таблицы, графики и первоисточники — в [`outputs/week8/README.md`](outputs/week8/README.md).

## Быстрый старт

Нужны [`uv`](https://docs.astral.sh/uv/) и Python `3.12+` (`uv` скачает его сам). Проект разрабатывался и проверялся на macOS (Apple Silicon); на Linux и Windows запуск не проверялся.

Веса моделей и изображения датасета не хранятся в git: они лежат в [релизе `v1.0`](https://github.com/darklezzzz/hand-gesture-recognition/releases/tag/v1.0).

```bash
git clone https://github.com/darklezzzz/hand-gesture-recognition.git
cd hand-gesture-recognition

# веса (models/) и датасет (data/processed15/{train,val,test})
curl -LO https://github.com/darklezzzz/hand-gesture-recognition/releases/download/v1.0/models.zip
curl -LO https://github.com/darklezzzz/hand-gesture-recognition/releases/download/v1.0/dataset.zip
unzip -o models.zip && unzip -o dataset.zip

uv sync                 # зависимости
uv run deeplearning     # live-распознавание с веб-камеры (Q/Esc — выход, S — снимок)
```

На macOS при первом запуске разрешите терминалу доступ к камере.

Для одной только live-демонстрации достаточно `models.zip`.

## Как проверить результаты

```bash
# тесты
uv run python -m unittest discover -s tests -v

# целостность чекпоинтов (SHA-256)
uv run python -m deeplearning.inspect_models

# итоговая модель на test: ожидается 217/225 = 96.44%
uv run python -m deeplearning.evaluate --output /tmp/eval_demo

# абляция без ключевых точек: ожидается 192/225 = 85.33%
uv run python -m deeplearning.evaluate --without-landmarks --output /tmp/eval_ablation

# проверка датасета и разбиения
for s in train val test; do uv run python -m deeplearning.dataset check --root data/processed15/$s; done
uv run python -m deeplearning.data

# весь конвейер (детектор → crop → классификатор) на одном фото
uv run deeplearning --image data/processed15/test/four/hagrid_50a0342d-b72c-493e-8cf5-1f58cbbc8a81.png --output /tmp/demo_four.png

# пересчёт таблиц и графиков (перезаписывает файлы в outputs/week8/)
uv run python -m deeplearning.report
```

Цифры получены на Apple M4 Pro; на другом оборудовании возможны небольшие расхождения.

## Воспроизведение обучения

Итоговая модель `models/fusion_final/best.pt` (`SOURCE.json` → `w8_fusion_ctrl_p07_s123`) обучается командой (параметры из `outputs/w8_fusion_ctrl_p07_s123/config.json`):

```bash
uv run python -m deeplearning.train \
  --architecture MobileNetLandmarkFusion --class-set fifteen --root data/processed15 \
  --init-checkpoint models/mobilenet_15/best.pt --transfer-mode frozen \
  --visual-modality-dropout 0.7 --augmentation --epochs 20 --batch-size 32 \
  --learning-rate 0.001 --weight-decay 0.0001 --patience 5 --seed 123 --run-name w8_fusion_ctrl_p07_s123
```

Команде нужен чекпоинт `models/mobilenet_15/best.pt` из `models.zip`; параметры всех прогонов записаны в `outputs/<run>/config.json`. Отчётные таблицы и графики пересчитывает `uv run python -m deeplearning.report` (с флагами `--smoke --benchmark` обновляет также проверку конвейера и 3×200 замеры).

## Структура репозитория (карта кода)

- `src/deeplearning/config.py` — пути, списки классов (6 и 15), дефолтные гиперпараметры и статусы `LANDMARK_STATUSES`.
- `src/deeplearning/model.py` — `GestureCNN`, `preprocessing_for` и фабрика моделей.
- `src/deeplearning/transfer.py` — `MobileNetV3Small`, `MobileNetLandmarkFusion` (`visual_head`, `landmark_branch`, `classifier`) и `visual_modality_dropout`.
- `src/deeplearning/hand_detection.py` — `MediaPipeHandDetector`, кэш `landmarks_cache.json` и изотропное масштабирование `scale_landmarks_to_pixels`.
- `src/deeplearning/data.py` — `DataLoader`, аугментации (включая синхронный горизонтальный flip фото и landmarks), контроль утечек.
- `src/deeplearning/dataset.py` — проверка целостности, разбиение без утечек, превью датасета.
- `src/deeplearning/download_dataset.py` — загрузка подвыборки HaGRID и квадратных кропов рук (`raw15` / `processed15`).
- `src/deeplearning/training.py` — цикл эпох, ранний останов, сохранение/загрузка чекпоинтов.
- `src/deeplearning/train.py` — CLI обучения с записью `config.json`, `history.json`, `git_commit` и `platform`.
- `src/deeplearning/evaluate.py` — оценка чекпоинта на test, `--without-landmarks` абляция, `predict_image`.
- `src/deeplearning/metrics.py` — precision/recall/F1, confusion matrix, анализ ошибок и экспорт CSV/JSON/PNG.
- `src/deeplearning/inference.py` — инференс-обёртка `GesturePredictor` (однократная загрузка, `inference_mode`).
- `src/deeplearning/smoothing.py` — `PredictionSmoother`: скользящее среднее, стабильность, однократные реакции и сброс по `NO_HAND`.
- `src/deeplearning/ui.py` — рендеринг окна OpenCV (бокс, скелет кисти, статусы, top-k шкалы, реакция).
- `src/deeplearning/live.py` — `FrameProcessor` и CLI live-приложения (`--image`, `--output`, `--headless`, `--max-frames`, `--download-detector`).
- `src/deeplearning/inspect_models.py` — read-only инвентаризация всех чекпоинтов в `models/` с проверкой SHA-256.
- `src/deeplearning/diagnostics.py` — диагностика окружения (Python, PyTorch, MPS/CUDA, OpenCV, камера).
- `src/deeplearning/report/` — пакет воспроизводимой отчётности (`tables.py`, `plots.py`, `scenarios.py`, `benchmark.py`, `__main__.py`).

## Модели в `models/`

| Каталог | Классов | Назначение |
|---|---:|---|
| `fusion_final/` | 15 | **Итоговая модель по умолчанию** (`v2`, `w8_fusion_ctrl_p07_s123`, `SOURCE.json`) |
| `mobilenet_landmark_fusion_15/` | 15 | Исторический ориентир `Fusion v1` (код до исправлений, `216/225`) |
| `mobilenet_15/` | 15 | Image-only ориентир `MobileNetV3Small` (warm-start, `201/225`) |
| `w8_cnn15_aug_long_s123/` | 15 | Лучший по val прогон `GestureCNN` (80 эпох + аугментация, `174/225`) |
| `w8_cnn15_s42/` | 15 | `GestureCNN` по протоколу недели 3 (20 эпох без аугментации, `144/225`) |
| `baseline/`, `augmented/`, `mobilenet_frozen/`, `mobilenet_finetune/` | 6 | Исторические 6-классовые чекпоинты недель 3–6 (другой test, 270 фото) |
| `mediapipe/hand_landmarker.task` | — | Детектор кисти и 21 ориентира MediaPipe |

## Данные и лицензия HaGRID

Набор `data/processed15` содержит 1 500 кропов рук (`256×256` PNG, 15 классов × 100 фото, разбиение `70 / 15 / 15` строго по `subject_id`: `1 050` train, `225` val, `225` test) из **HaGRID** (A. Kapitanov et al., [arXiv:2206.08219](https://arxiv.org/abs/2206.08219), [github.com/hukenovs/hagrid](https://github.com/hukenovs/hagrid)). Изображения распространяются по оригинальной публичной лицензии HaGRID — текст сохранён в [`data/sources/hagrid/LICENSE.txt`](data/sources/hagrid/LICENSE.txt). Кропы в `dataset.zip` — изменённые (вырезанные и уменьшенные) изображения HaGRID и распространяются на тех же условиях. Подробности и кэш ориентиров (`89.73%` покрытие) описаны в [`data/DATASET.md`](data/DATASET.md).

## Ограничения и что проверить при аудите


- **Домен:** метрики получены на статических кропах HaGRID (`225` фото test), а не на живой веб-камере; точность в живом режиме количественно не измерялась.
- **Размер выборки и повторное использование test:** 15 снимков на класс в test (один снимок = `0.44 п.п.`); test просматривался в ходе прошлых недель.
- **Двухэтапность и 2D-проекция:** качество зависит от детектора MediaPipe; используются 2D-координаты `(x, y)` без глубины `z`.
- **Абляция `--without-landmarks`:** на test даёт `85.33%` (ниже image-only `89.33%`); это inference-time masking ablation, причина снижения не установлена.
- **Выбор модели:** часть проверок чувствительности выполнена post-hoc; протокол и порядок экспериментов — в [`outputs/week8/experiments_plan.md`](outputs/week8/experiments_plan.md).
- **История git:** репозиторий опубликован одним коммитом, поэтому хеши `git_commit` в JSON-файлах прогонов в нём не находятся. Абсолютные пути в этих файлах относятся к машине, где шло обучение.
- **Тесты без артефактов:** на чистом клоне без весов и изображений часть тестов пропускается (`skipped`).

Замечания и результаты аудита удобно оставлять в [Issues](https://github.com/darklezzzz/hand-gesture-recognition/issues).

## Лицензия

Код распространяется по лицензии [MIT](LICENSE). Она не распространяется на изображения HaGRID: для них действует [их собственная лицензия](data/sources/hagrid/LICENSE.txt).
