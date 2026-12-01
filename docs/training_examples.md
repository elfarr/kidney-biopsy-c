# Подготовка двухклассовых обучающих фрагментов MONKEY

[Скрипт](../scripts/prepare_training_examples.py) берёт PAS CPG и полигональные XML-аннотации через `wholeslidedata.BatchIterator`. Конфигурация выборки и патча основана на закреплённом [`2_training.ipynb`](https://github.com/computationalpathologygroup/monkey-challenge/blob/39ac881a2877e5f3ecab99b1ae6993bbe38f837b/algorithm-tutorial/2_training.ipynb) MONKEY (коммит `39ac881a`, SHA-256 ноутбука проверяется кодом). В исходном туториале загружаются только лимфоциты; скрипт включает также моноциты и сохраняет оба класса в исходном формате загрузчика. Detectron2 для этого шага не нужен.

## Запуск

Из корня репозитория в PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-baseline.txt
.\.venv\Scripts\python.exe scripts/prepare_monkey_sample.py --sample-id D_P000003 --data-dir data/inspection/D_P000003
.\.venv\Scripts\python.exe scripts/prepare_monkey_sample.py --sample-id D_P000019 --data-dir data/sample
.\.venv\Scripts\python.exe scripts/prepare_training_examples.py --config configs/training_examples.json
```

Если два случая уже подготовлены, команды создания окружения, установки и загрузки можно пропустить. [Конфиг](../configs/training_examples.json) фиксирует seed 42, два случая из train, по 16 батчей размером 1, патч 128 × 128 пикселей при 0,5 мкм/пиксель. Загрузчик использует `tiffslide` и один процесс. Центры патчей выбираются из размеченных ROI. Скрипт проверяет, что каждый ID входит в `train` из [закреплённого разделения](../configs/splits/monkey_public_v1.json), и отказывает при попытке добавить validation или test.

## Выходной формат

Файлы `results/training_examples/<case_id>.npz` содержат:

- `images`: RGB `uint8`, форма `[N, 128, 128, 3]`;
- `targets`: массив загрузчика MONKEY формы `[N, 1000, 6]`; активная строка — `[x0, y0, x1, y1, class_id, confidence]`, координаты рамки локальны для патча, пустые строки заполнены нулями;
- `sample_points`: точки выбора патчей, возвращённые загрузчиком.

Коды классов в `targets`: 1 — `lymphocytes`, 2 — `monocytes`; `ROI` имеет код 0 и не сохраняется как объект детекции. Адаптер `WholeSlideDetectron2Iterator` официальной библиотеки при передаче в Detectron2 вычитает 1 из кода класса и отбрасывает рамки со стороной менее 4 пикселей. Сохранённые здесь `targets` остаются в исходном формате `BatchIterator`; прямой ввод этих массивов в Detectron2 требует такого преобразования.

`results/training_examples/summary.json` хранит хеш конфига и разделения, коммит и хеш официального ноутбука, версии библиотек, размеры массивов, число рамок по классам и хеши выходных файлов. Каталог `results/` игнорируется Git.

## Проверенный пробный запуск

1 декабря 2026 года код выполнен на двух случаях train:

| Случай | Патчи | Лимфоциты | Моноциты | SHA-256 первого патча |
| --- | ---: | ---: | ---: | --- |
| `D_P000003` | 16 | 194 | 97 | `e13fc06d52fce9837863886be9f7f7865daadd78e9b849fc2bb428438b850d38` |
| `D_P000019` | 16 | 17 | 44 | `4a4bdd8f51a67f95e38eec5f92e9f8e620a097ed247ca84abf2bb32f0155aaf9` |

Итого подготовлено 32 патча, 211 рамок лимфоцитов и 141 рамка моноцитов. [Проверочный PNG](../results/training_examples/D_P000003_first_patch_preview.png) показывает наложение рамок двух классов на первый патч. Эти фрагменты подтверждают подготовку данных; модель на них ещё не обучалась.
