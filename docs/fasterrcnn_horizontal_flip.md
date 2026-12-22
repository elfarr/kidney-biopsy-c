# Эксперимент с горизонтальным отражением

## Единственное изменение

[Конфиг эксперимента](../configs/fasterrcnn_horizontal_flip.json) наследует закреплённый [конфиг baseline](../configs/fasterrcnn_baseline.json) с SHA-256 `e49b502a6105b6307d36260ef3d333d2eb8a9151e3a62cfefeafee1328509fb8`. Единственный изменённый параметр обучения — `horizontal_flip_probability: 0.5`. Для каждого обучающего патча отражаются изображение и x-координаты рамок. Аугментация не применяется при диагностике после обучения и на validation.

Сохраняются модель Faster R-CNN MobileNetV3 Large 320 FPN, все 57 train-случаев и 912 подготовленных патчей, seed 42, 5 эпох, оптимизатор, размер батча и все остальные параметры baseline. Checkpoint и журнал эксперимента записываются отдельно: `results/fasterrcnn_horizontal_flip/model.pt` и `docs/fasterrcnn_horizontal_flip.log`.

Проверка порога как альтернативы на сохранённых validation-предсказаниях показала компромисс: повышение с 0,4 до 0,45 уменьшает ложные срабатывания объединённого класса с 9 077 до 6 607, но снижает recall с 0,3671 до 0,3003. Поэтому в этом опыте пороги оценки остаются прежними; проверяется только эффект отражения.

## Запуск

Из корня репозитория после подготовки [обучающих патчей](training_examples.md) и установки [окружения baseline](fasterrcnn_baseline.md):

```powershell
.\.venv-train\Scripts\python.exe -X utf8 scripts/train_fasterrcnn_baseline.py --config configs/fasterrcnn_horizontal_flip.json --run-dir results/reproductions/flip_1
.\.venv-train\Scripts\python.exe -X utf8 scripts/evaluate_fasterrcnn_validation.py --config configs/fasterrcnn_horizontal_flip_validation.json --training-run-dir results/reproductions/flip_1 --output-dir results/reproductions/flip_1_validation
```

Обучение и полная оценка 12 validation-случаев завершены 16 декабря 2026 года. Checkpoint SHA-256: `b3a33f28f02515591d8ce295d2d26ea5717b4284842152b6af18109da069a521`. [Таблица сравнения](fasterrcnn_comparison.md) показывает небольшое снижение главного FROC: `0,067637 → 0,066286`; baseline остаётся основной версией.

Проверка реализации: синтетический патч с рамкой `[4, 10, 20, 30]` после отражения ширины 128 даёт `[108, 10, 124, 30]`; метка класса сохраняется. При выключенной аугментации патч и рамка остаются исходными.
