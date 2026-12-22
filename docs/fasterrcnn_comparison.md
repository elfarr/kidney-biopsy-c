# Сравнение baseline и горизонтального отражения

## Условия

Обе версии Faster R-CNN MobileNetV3 Large 320 FPN обучены на одних 57 train-случаях и 912 подготовленных патчах, 5 эпох, seed 42. В [улучшенном конфиге](../configs/fasterrcnn_horizontal_flip.json) изменена только вероятность горизонтального отражения обучающего патча: с 0 до 0,5. Изображение и рамки отражаются вместе.

Оценка выполнена исходным оценщиком MONKEY на одних 12 validation-случаях. Сверены идентификаторы случаев, SHA-256 разметки каждого класса, размеры TIFF, размеры и площади ROI, число фрагментов каждого слайда, split и коммит оценщика. Тестовые случаи не использовались. Δ ниже — значение версии с отражением минус baseline; значения округлены до четырёх знаков.

## Таблица метрик

| Класс | Метрика | Baseline | Отражение | Δ |
| --- | --- | ---: | ---: | ---: |
| Все воспалительные клетки | FROC ↑ | 0,0676 | 0,0663 | −0,0014 |
| Все воспалительные клетки | Precision, score > 0,4 | 0,2751 | 0,2648 | −0,0103 |
| Все воспалительные клетки | Recall, score > 0,4 | 0,3671 | 0,3680 | +0,0009 |
| Все воспалительные клетки | Precision, score > 0,9 | 0,7000 | 0,9286 | +0,2286 |
| Все воспалительные клетки | Recall, score > 0,9 | 0,0052 | 0,0014 | −0,0038 |
| Лимфоциты | FROC ↑ | 0,1512 | 0,1566 | +0,0054 |
| Лимфоциты | Precision, score > 0,4 | 0,4685 | 0,4893 | +0,0208 |
| Лимфоциты | Recall, score > 0,4 | 0,3599 | 0,3266 | −0,0333 |
| Лимфоциты | Precision, score > 0,9 | 0,8714 | 0,9286 | +0,0571 |
| Лимфоциты | Recall, score > 0,9 | 0,0099 | 0,0021 | −0,0078 |
| Моноциты | FROC ↑ | 0,0438 | 0,0446 | +0,0008 |
| Моноциты | Precision, score > 0,4 | 0,1283 | 0,1265 | −0,0018 |
| Моноциты | Recall, score > 0,4 | 0,3097 | 0,3500 | +0,0403 |
| Моноциты | Precision, score > 0,9 | 0,0000 | 0,0000 | 0,0000 |
| Моноциты | Recall, score > 0,9 | 0,0000 | 0,0000 | 0,0000 |

При основном пороге `score > 0,4` у объединённого класса baseline дал 3 444 верных обнаружения, 9 077 ложных и 5 937 пропусков. Версия с отражением дала **3 452 верных, 9 585 ложных и 5 929 пропусков**: на восемь дополнительных верных обнаружений приходится 508 дополнительных ложных.

**Вывод:** для главной задачи обнаружения всех воспалительных клеток отражение не улучшило выбранный FROC (`0,067637 → 0,066286`). FROC отдельных классов немного вырос, но precision объединённого класса снизился. По этому одному запуску baseline остаётся основной версией. Значение precision при 0,9 у новой версии основано только на 13 верных обнаружениях и одном ложном при почти нулевом recall. Это сравнение одного seed на внутреннем validation; неопределённость между повторными запусками не измерялась.

[Отдельная проверка разделения лимфоцитов и моноцитов](classification_metrics.md) показывает матрицу предсказанных классов среди уже обнаруженных воспалительных клеток.

## Артефакты и повторение

- Baseline: [отчёт](fasterrcnn_validation.md), checkpoint SHA-256 `44b95c92fadac59620390addbd2d866fe978f5e8521a5786dafb5db2f172cc3f`, официальный `metrics.json` SHA-256 `f8e3be2aff7bbefc33617b53623cb6b4e5a2e64de454d29c10af8bfa3452444c`.
- Отражение: [конфиг обучения](../configs/fasterrcnn_horizontal_flip.json), [конфиг оценки](../configs/fasterrcnn_horizontal_flip_validation.json), [журнал обучения](fasterrcnn_horizontal_flip.log), [журнал оценки](fasterrcnn_horizontal_flip_validation.log), checkpoint SHA-256 `b3a33f28f02515591d8ce295d2d26ea5717b4284842152b6af18109da069a521`, официальный `metrics.json` SHA-256 `80c579cf2181f1e14e2b402f00cc3a991db2f3e58a7dd1e29beca34df921a5f9`.

Из корня репозитория в PowerShell:

```powershell
.\.venv-train\Scripts\python.exe -X utf8 scripts/train_fasterrcnn_baseline.py --config configs/fasterrcnn_horizontal_flip.json --run-dir results/reproductions/flip_1
.\.venv-train\Scripts\python.exe -X utf8 scripts/evaluate_fasterrcnn_validation.py --config configs/fasterrcnn_horizontal_flip_validation.json --training-run-dir results/reproductions/flip_1 --output-dir results/reproductions/flip_1_validation
```

Полные машинные результаты находятся в `results/fasterrcnn_validation/summary.json` и `results/fasterrcnn_horizontal_flip_validation/summary.json`.
