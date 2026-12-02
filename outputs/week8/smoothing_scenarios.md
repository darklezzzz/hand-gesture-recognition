# Детерминированная проверка сглаживания и реакций (`PredictionSmoother` / `FrameProcessor`)

| Сценарий | Ожидаемое | Получено | Статус |
|---|---|---|---|
| Стабильный жест (8 кадров four @ 0.92) | is_stable=True с 3-го кадра, ровно 1 reaction_triggered | stable_frame=3 (four), triggers=1 | OK |
| Мерцание между жестами (four/three через кадр) | is_stable=False, 0 реакций | any_stable=False, triggers=0 | OK |
| Рука пропала на 1 кадр (< NO_HAND_RESET_FRAMES=2) | История очищается, но повторная реакция на тот же жест заблокирована (0 triggers) | retriggers=0, final_stable=True | OK |
| Рука пропала на 2 кадра (>= NO_HAND_RESET_FRAMES=2) | Блокировка снята, новая реакция разрешена (1 trigger) | retriggers=1 | OK |
| Низкая уверенность (4 кадра @ 0.45 < 0.70) | smoothed_status=UNKNOWN, stable_label=UNKNOWN, 0 реакций | status=UNKNOWN, label=UNKNOWN | OK |
| FALLBACK_VISUAL (рука найдена, landmarks=None, 3 кадра) | landmark_status=FALLBACK_VISUAL, визуальная классификация работает и стабилизируется | landmark_status=FALLBACK_VISUAL, stable=open_palm, triggered=True | OK |
