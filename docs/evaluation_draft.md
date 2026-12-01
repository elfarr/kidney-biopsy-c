# Формат предсказаний и черновик сопоставления точек MONKEY

Источник: официальный [`3_inference.ipynb`](https://github.com/computationalpathologygroup/monkey-challenge/blob/39ac881a2877e5f3ecab99b1ae6993bbe38f837b/algorithm-tutorial/3_inference.ipynb), [`utils/wsdetectron2.py`](https://github.com/computationalpathologygroup/monkey-challenge/blob/39ac881a2877e5f3ecab99b1ae6993bbe38f837b/algorithm-tutorial/utils/wsdetectron2.py) и [`evaluation/evaluate.py`](https://github.com/computationalpathologygroup/monkey-challenge/blob/39ac881a2877e5f3ecab99b1ae6993bbe38f837b/evaluation/evaluate.py), коммит `39ac881a`. Код модели выдаёт рамки (`pred_boxes`), оценки уверенности (`scores`) и классы (`pred_classes`). Обёртка из туториала берёт **центры рамок** и преобразует их в координаты всего слайда. Финальный файл для каждого класса — JSON типа `Multiple points`, например `detected-lymphocytes.json`:

```json
{
  "name": "lymphocytes",
  "type": "Multiple points",
  "version": {"major": 1, "minor": 0},
  "points": [
    {"name": "Point 0", "point": [1.9021, 12.3260, 0.24199951445730394], "probability": 0.8}
  ]
}
```

Первые два числа в `point` — `(x, y)` в **миллиметрах** в системе координат слайда; третье число, записанное в примере туториала, не используется официальной функцией сопоставления. `probability` — уверенность детекции. Файлы нужны отдельно для `lymphocytes`, `monocytes` и `inflammatory-cells`; объединённый класс оценивается как отдельный выход. Экспертный JSON имеет такие же поля `name`, `type`, `points`, но не требует `probability`; для полной оценки он также содержит `rois` и `area_rois`. Сам файл предсказаний не содержит ID случая: официальный `predictions.json` связывает имя входного WSI с каталогом результатов конкретного запуска. Черновой скрипт принимает этот ID явно и проверяет имя файла экспертной разметки.

Единицы нужно проверять по источнику файла. В локальном `data/sample/annotations/D_P000019_lymphocytes.json` и публичном `annotations/json_pixel/` первая точка — `[7860, 50934]` **пикселей**. В публичном [`json_mm`](https://monkey-training.s3.amazonaws.com/annotations/json_mm/D_P000019_lymphocytes.json) для неё записано примерно `[1.902116, 12.326003]` **мм**. TIFF этого случая сообщает 0,24199951445730394 мкм/пиксель; пересчёт: `мм = пиксели × мкм/пиксель / 1000`. Включённый в официальный репозиторий демонстрационный `evaluation/ground_truth/A_P000001_lymphocytes.json` содержит координаты порядка десятков тысяч, хотя `evaluate.py` работает с `GT_MM = True`; без проверки единиц использовать его как готовые миллиметры нельзя.

## Черновой скрипт

[`scripts/evaluate_predictions.py`](../scripts/evaluate_predictions.py) принимает **один случай и один класс**. Единицы GT и предсказаний задаются явно; при наличии пикселей нужен подтверждённый масштаб уровня 0. Пример для локального пиксельного GT и вывода официального inference-ноутбука в мм:

```powershell
.\.venv\Scripts\python.exe scripts/evaluate_predictions.py `
  --ground-truth data/sample/annotations/D_P000019_lymphocytes.json `
  --predictions path/to/detected-lymphocytes.json `
  --case-id D_P000019 --class lymphocytes --gt-unit pixel --pred-unit mm `
  --spacing-um 0.24199951445730394 `
  --output results/evaluation_draft/D_P000019_lymphocytes.json
```

Скрипт сопоставляет каждую экспертную точку с ближайшим предсказанием в радиусе **0,004 мм** для лимфоцитов и **0,005 мм** для моноцитов и объединённого класса. Предсказание может стать TP только один раз. Если ближайшее предсказание уже занято, другая экспертная точка остаётся FN: второе ближайшее не проверяется, как в официальном коде. Остальные предсказания — FP. Для порогов 0,4 и 0,9 скрипт считает precision и recall с условием `probability > threshold`. В детальный JSON записываются индексы совпавших, пропущенных и лишних точек, расстояния и уверенности.

Проверка черновика: четыре **синтетических** предсказания, составленных из первых двух точек реального GT `D_P000019`, дали 2 TP, 2 FP и 102 FN для 104 экспертных точек. Дополнительно проверены повтор около одной точки, конкуренция двух экспертных точек за одно предсказание, пустые предсказания и строгое сравнение с порогом уверенности. Эти числа не характеризуют модель.

Скрипт пока не вычисляет FROC и не запускает официальный оценщик: для этого нужны предсказания по всем размеченным ROI целых слайдов, площади ROI и объединение результатов нескольких случаев. Локальный baseline на патчах из предыдущего шага сохраняет только счётчики, а не JSON с координатами всего слайда; его результаты нельзя напрямую подать в этот скрипт.
