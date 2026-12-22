# Faster R-CNN baseline на 57 случаях MONKEY

## Зафиксированный запуск

Фактическая модель — `torchvision` Faster R-CNN с MobileNetV3 Large 320 FPN и весами COCO V1. Детектор выдаёт два класса: `lymphocytes` (1) и `monocytes` (2); класс 0 — фон. Это согласованная замена запланированного Detectron2 Faster R-CNN X-101 FPN для доступной Windows-среды. Поэтому численные результаты нельзя считать воспроизведением архитектуры X-101 из туториала MONKEY.

[Конфиг](../configs/fasterrcnn_baseline.json) фиксирует seed 42, пять эпох, batch size 1, SGD (`lr=0.001`, momentum 0.9, weight decay 0.0005), замороженный backbone, CUDA AMP, параметры RPN и размер входа 320 × 320. Исходные патчи 128 × 128 при 0,5 мкм/пиксель берутся через MONKEY `BatchIterator` из [всех 57 случаев train](../configs/training_full.json), по 16 патчей на случай. Как в официальном адаптере MONKEY, обрезанные рамки со стороной менее 4 пикселей исключаются перед обучением. При обучении `torchvision` масштабирует патчи до 320 × 320 и автоматически преобразует координаты рамок. Validation и test в обучение не входят.

## Повторный запуск

Из корня репозитория в PowerShell. Новый прогон записывается в отдельный каталог; полный путь от чистого клона, включая оценщик, приведён в [README](../README.md#повторение-обучения-и-оценки):

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-baseline.txt
.\.venv\Scripts\python.exe -X utf8 scripts/prepare_train_split.py --concurrency 4 --workers-per-slide 8
.\.venv\Scripts\python.exe -X utf8 scripts/prepare_training_examples.py --config configs/training_full.json

python -m venv .venv-train
.\.venv-train\Scripts\python.exe -m pip install -r requirements-fasterrcnn.txt --index-url https://download.pytorch.org/whl/cu132 --extra-index-url https://pypi.org/simple
.\.venv-train\Scripts\python.exe -X utf8 scripts/train_fasterrcnn_baseline.py --config configs/fasterrcnn_baseline.json --run-dir results/reproductions/baseline_1
```

Подготовка слайдов возобновляет неполные загрузки, сверяет S3 ETag и проверяет координаты аннотаций. Подготовка патчей повторно использует архивы только при совпадении настроек, исходных файлов и SHA-256 архива. Скрипт обучения отвергает неполные архивы: он проверяет точный список 57 train ID, хеш закреплённого split и наличие 912 патчей.

Зафиксированный исходный запуск находится в `results/fasterrcnn_baseline/summary.json` и `results/fasterrcnn_baseline/model.pt`, его журнал — в [`fasterrcnn_baseline.log`](fasterrcnn_baseline.log). Исходный checkpoint сохранён через Git LFS. Приведённая команда сохраняет новый checkpoint, сводку и журнал в `results/reproductions/baseline_1/`. Исходные TIFF, патчи и новые запуски остаются в игнорируемых Git каталогах.

## Что означают метрики

`train_loss` — средняя сумма четырёх потерь Faster R-CNN за эпоху на 912 обучающих патчах. После обучения скрипт делает инференс на первом патче каждого из 57 обучающих случаев и считает precision/recall отдельно по классам и по объединению `inflammatory-cells`. Для сопоставления центров используются радиусы 4 мкм для лимфоцитов и 5 мкм для моноцитов и объединённого класса; пороги confidence строго больше 0,4 и 0,9. Эти показатели служат диагностикой на **train** и не являются независимой оценкой качества. Официальный FROC требует инференса в ROI целых слайдов на закреплённых validation/test случаях и отдельного запуска оценщика MONKEY.

## Результат запуска 6 декабря 2026 года

Загрузка завершилась с `ready_after=57/57`, без ошибок. Подготовлено 912 патчей. В исходных архивах 5 735 рамок лимфоцитов и 4 594 рамки моноцитов; после фильтра рамок меньше 4 пикселей модель обучалась на 5 280 и 4 315 рамках соответственно. CUDA GPU — NVIDIA GeForce RTX 4060; PyTorch `2.15.0+cu132`, torchvision `0.29.2+cu132`. Пять эпох заняли 215,1 с. Checkpoint сохранён, его SHA-256 совпадает со сводкой; повторная загрузка весов и инференс одного патча прошли успешно.

| Эпоха | Средняя train loss |
| ---: | ---: |
| 1 | 0,929251 |
| 2 | 0,834628 |
| 3 | 0,806536 |
| 4 | 0,783035 |
| 5 | 0,767163 |

Диагностика на **57 train патчах**, по одному из каждого случая:

| Класс | Порог `score >` | TP | FP | FN | Precision | Recall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Лимфоциты | 0,4 | 120 | 69 | 240 | 0,635 | 0,333 |
| Моноциты | 0,4 | 75 | 157 | 199 | 0,323 | 0,274 |
| Все воспалительные клетки | 0,4 | 177 | 244 | 457 | 0,420 | 0,279 |
| Лимфоциты | 0,9 | 1 | 0 | 359 | 1,000 | 0,003 |
| Моноциты | 0,9 | 0 | 0 | 274 | 0,000 | 0,000 |
| Все воспалительные клетки | 0,9 | 1 | 0 | 633 | 1,000 | 0,002 |

При пороге 0,9 предсказаний почти нет: precision 1,000 у лимфоцитов и объединённого класса основана на **одном** верном обнаружении. Для выбора порога и вывода о качестве нужны отдельные validation случаи; test остаётся нетронутым. Подробные значения и хеши находятся в [логе](fasterrcnn_baseline.log) и `results/fasterrcnn_baseline/summary.json`.
