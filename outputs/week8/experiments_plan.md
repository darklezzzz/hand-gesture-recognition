# План экспериментов недели 8 (зафиксирован до запуска обучения)

- **Замороженный коммит кода `src/`:** `f62d3e8` (`git_dirty: false`)
- **Платформа / устройство:** `Darwin arm64` (Apple Silicon), PyTorch `MPS`
- **Датасет:** `data/processed15` (`1 050` train / `225` val / `225` test, 15 классов, `seed=42`)
- **Кэш ориентиров:** `data/processed15/landmarks_cache.json` (`1 346 / 1 500`, SHA-256 не меняется)
- **Ограничение бюджета по времени:** до 15 минут суммарно на MPS.

## 1. Базовая CNN с нуля на 15 классах (`w8_cnn15_*`)

Цель: сравнить все три архитектуры (`GestureCNN`, `MobileNetV3Small`, `MobileNetLandmarkFusion`) на одном и том же 15-классовом наборе из 225 test-снимков.

- **Архитектура:** `GestureCNN` (с нуля, без предобучения, без аугментаций — гиперпараметры недели 3).
- **Гиперпараметры:** `epochs=20`, `learning_rate=1e-3`, `batch_size=32`, `weight_decay=1e-4`, `patience=5`, `image_size=128`.
- **Seeds:** сначала `seed=42` (`w8_cnn15_s42`). Если длительность одной прогонки `< 3 минут`, дополнительно запускаются `seed=123` (`w8_cnn15_s123`) и `seed=2025` (`w8_cnn15_s2025`) для расчёта `mean ± std` по validation.

## 2. Сетка экспериментов для `MobileNetLandmarkFusion` (5 конфигов ≤ 6)

Все конфиги используют исправленный код (4a: modality dropout только при `has_landmarks=1`, без рескейла; 4b: один `Dropout(0.2)` + `nn.Identity()`), warm-start из `models/mobilenet_15/best.pt`, `epochs=20`, `batch_size=32`, `learning_rate=1e-3`, `weight_decay=1e-4`, `patience=5`, `--augmentation`, `image_size=224`.

| ID | Run prefix | `transfer_mode` | `visual_modality_dropout` | Доп. параметры | Назначение |
|---|---|---|---|---|---|
| C1 | `w8_fusion_ctrl_p07` | `frozen` | `0.7` | — | **КОНТРОЛЬ:** параметры старой v1 под исправленным кодом |
| C2 | `w8_fusion_p00` | `frozen` | `0.0` | — | Без modality dropout |
| C3 | `w8_fusion_p03` | `frozen` | `0.3` | — | Умеренный modality dropout |
| C4 | `w8_fusion_p05` | `frozen` | `0.5` | — | Средний modality dropout |
| C5 | `w8_fusion_ft_bestp` | `finetune` | лучший `p` среди C1–C4 по `val_loss` | `warmup_epochs=3`, `backbone_lr=1e-4` | Частичная разморозка последних 3 блоков |

## 3. Критерий выбора, правило ничьей и проверка на 3 seed

1. **Отбор по сетке (C1–C5):** строго по минимальному `val_loss` на `seed=42`. Набор `test` на этом этапе не открывается.
2. **Правило ничьей:** если разница `val_loss` между двумя конфигами `< 1e-4`, выбирается конфиг с более высокой `val_accuracy`; при равенстве — более простая модель (меньше обучаемых параметров, т.е. `frozen` предпочтительнее `finetune`).
3. **Проверка на 3 seed (`42`, `123`, `2025`):**
   - Прогоняются 3 seed для **лучшего конфига** и для **КОНТРОЛЯ C1** (`w8_fusion_ctrl_p07`).
   - Считаются `mean ± std` по `val_loss` и `val_accuracy`.
4. **Проверка воспроизводимости MPS:** один повторный прогон контроля на `seed=42` (`w8_fusion_ctrl_p07_s42_rep`) с записью точной дельты `val_loss` в `outputs/week8/experiments.json`.

## 4. Критерий принятия новой модели `v2` как итоговой

Прежний чекпоинт `models/mobilenet_landmark_fusion_15/best.pt` (`v1`, `val_loss = 0.1541`, `val_accuracy = 95.56%`, обучен на коммите `7557f41` до правки 4a) остаётся нетронутым. Новая модель `v2` принимается как итоговая **только если одновременно выполняются условия**:

1. `mean val_loss` лучшего конфига на 3 seed ниже `mean val_loss` контроля `C1` более чем на `std` (или, если победил сам `C1`, его `mean val_loss < 0.1541 - std`);
2. `mean val_accuracy` не ниже контроля `C1` и не ниже `0.9556`;
3. Выбранный чекпоинт (по минимальному `val_loss`) имеет `val_loss < 0.1541` и `val_accuracy >= 0.9556`.

Если условия не выполняются, итоговой моделью остаётся `mobilenet_landmark_fusion_15` (`v1`), а все результаты сетки честно документируются в `outputs/week8/experiments.json` и отчёте.

## 5. Финальная оценка на `test`

После завершения выбора по `val` выполняется **однократный** запуск `evaluate` на `data/processed15/test` для финальных кандидатов (`w8_cnn15_s42` и лучшего fusion-кандидата), результаты сохраняются в `outputs/week8/`.
