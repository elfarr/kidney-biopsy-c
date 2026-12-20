# Метрики Faster R-CNN на validation

Обученный [baseline](fasterrcnn_baseline.md) проверяется на всех 12 случаях `validation` из [закреплённого разделения](../configs/splits/monkey_public_v1.json). Случаи `train` и `test` не входят в оценку. Используется сохранённый checkpoint SHA-256 `44b95c92fadac59620390addbd2d866fe978f5e8521a5786dafb5db2f172cc3f` без дообучения.

## Результат

Полный прогон 12/12 случаев завершён 12 декабря 2026 года. Таблица получена исходным оценщиком MONKEY; значения округлены до четырёх знаков. FROC — средняя чувствительность при 10, 20, 50, 100, 200 и 300 ложных обнаружениях на мм².

| Класс | FROC ↑ | Precision, score > 0,4 | Recall, score > 0,4 | Precision, score > 0,9 | Recall, score > 0,9 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Все воспалительные клетки | 0,0676 | 0,2751 | 0,3671 | 0,7000 | 0,0052 |
| Лимфоциты | 0,1512 | 0,4685 | 0,3599 | 0,8714 | 0,0099 |
| Моноциты | 0,0438 | 0,1283 | 0,3097 | 0,0000 | 0,0000 |

При пороге 0,4 у объединённого класса: 9 381 размеченная клетка, 3 444 верных обнаружения, 9 077 ложных срабатываний и 5 937 пропусков. Подробный [разбор ошибок](error_analysis.md) показывает, какие фрагменты стоит использовать для следующего улучшения. Исходные числа и предсказания сохранены в `results/fasterrcnn_validation/`; SHA-256 официального `metrics.json`: `f8e3be2aff7bbefc33617b53623cb6b4e5a2e64de454d29c10af8bfa3452444c`.

## Метод

[Скрипт](../scripts/evaluate_fasterrcnn_validation.py) скачивает каждый PAS CPG TIFF по очереди с проверкой S3 ETag. Он покрывает все размеченные ROI перекрывающимися фрагментами 128 × 128 пикселей при 0,5 мкм/пиксель. Шаг сетки равен 75% размера фрагмента; каждое предсказание сохраняется только в принадлежащей фрагменту области перекрытия и внутри ROI. Центр предсказанной рамки переводится из пикселей слайда в миллиметры с закреплённым масштабом `0.24199951445730394` мкм/пиксель. Данные разметки в миллиметрах берутся непосредственно из публичного MONKEY `annotations/json_mm/`.

Итоговые FROC, precision и recall при `score > 0.4` и `score > 0.9` считает исходный `evaluation/evaluate.py` MONKEY, коммит [`39ac881a`](https://github.com/computationalpathologygroup/monkey-challenge/tree/39ac881a2877e5f3ecab99b1ae6993bbe38f837b/evaluation). Радиусы сопоставления: 4 мкм для лимфоцитов, 5 мкм для моноцитов и объединённого класса. Оценка относится к размеченным ROI целых слайдов, а не к обучающим патчам. Это внутреннее validation-разделение публичного тренировочного набора, не официальный test челленджа.

## Повторный запуск

Из корня репозитория в PowerShell после [обучения baseline](fasterrcnn_baseline.md):

```powershell
.\.venv-train\Scripts\python.exe -m pip install -r requirements-validation.txt
.\.venv-train\Scripts\python.exe -X utf8 scripts/evaluate_fasterrcnn_validation.py --config configs/fasterrcnn_validation.json
```

[Конфиг](../configs/fasterrcnn_validation.json) фиксирует split, хеш checkpoint, масштаб, размер фрагмента, перекрытие и минимальную уверенность для FROC. Каждый успешно обработанный слайд сохраняет предсказания и разметку в `results/fasterrcnn_validation/`; сам TIFF удаляется из временного validation-кэша для экономии диска. Повторный запуск проверяет хеши предсказаний и пропускает готовые случаи. Подробный журнал находится в [`fasterrcnn_validation.log`](fasterrcnn_validation.log), машинный результат официального оценщика — в `results/fasterrcnn_validation/official_output/metrics.json`.
