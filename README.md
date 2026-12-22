# Анализ воспалительных изменений в биоптатах трансплантированной почки

## Цель проекта

Разработать исследовательский прототип на основе компьютерного зрения,
который обнаруживает воспалительные клетки и различает лимфоциты и моноциты
в размеченных областях интереса на изображениях биоптатов трансплантированной почки.

## Область исследования

В работе используются изображения PAS-окрашенных биоптатов и точечные
экспертные аннотации из набора MONKEY.

Результатом работы прототипа будут координаты обнаруженных клеток,
предсказанный класс клетки и визуализация результата на изображении.

## Ограничения

- Прототип предназначен для исследовательской работы и не является
  медицинским диагностическим инструментом.
- Оценка проводится в размеченных областях интереса, а не на всей площади
  каждого стекла.
- В работе не реализуется автоматическая постановка диагноза или расчёт
  всех оценок по классификации Banff.
- Результат зависит от состава и качества открытого набора данных MONKEY.

## Датасет MONKEY

MONKEY содержит изображения биопсий трансплантированной почки,
окрашенные PAS и IHC, а также точечные аннотации лимфоцитов и моноцитов.
Закреплённый в проекте снимок публичного хранилища содержит 81 PAS CPG слайд из четырёх центров.

- [Страница датасета в AWS Open Data](https://registry.opendata.aws/monkey/)
- [Страница MONKEY Challenge](https://monkey.grand-challenge.org/)
- [Официальные туториалы и код оценки](https://github.com/computationalpathologygroup/monkey-challenge)
- [Отчёт о запуске официального туториала](docs/monkey_tutorial_run.md)
- [Формат предсказаний и черновик сопоставления с экспертными точками](docs/evaluation_draft.md)
- [Первый запуск официального оценщика и таблица метрик](docs/official_eval_first_metrics.md)
- [Черновик методики baseline](docs/methodology.md)
- [Структура S3 и локальной папки `data/`](docs/data_structure.md)
- [Таблица соответствия случаев и сканов](docs/scan_mapping.md)
- [Списки train/validation/test по случаям](configs/splits/monkey_public_v1.json) и [правило разделения](docs/case_splits.md)
- [Число меток по случаям и дисбаланс классов](docs/class_statistics.md)
- [Faster R-CNN baseline: 57 train случаев, метрики и журнал запуска](docs/fasterrcnn_baseline.md)
- [Faster R-CNN: метрики на 12 validation-случаях](docs/fasterrcnn_validation.md)
- [Разбор пропусков и ложных срабатываний](docs/error_analysis.md)
- [Эксперимент: горизонтальное отражение обучающих патчей](docs/fasterrcnn_horizontal_flip.md)
- [Сравнение baseline и эксперимента на 12 validation-случаях](docs/fasterrcnn_comparison.md)
- [Метрики и матрица ошибок лимфоцит/моноцит](docs/classification_metrics.md)
- [Промежуточный результат с хешами артефактов](docs/interim_result.md)
- [Черновик раздела «Эксперименты»](docs/experiments_draft.md)
- [Проверка файлов и числа случаев](docs/data_structure.md#проверка-локального-набора)

### Лицензия

В реестре AWS для датасета указана лицензия
[CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/).
При использовании данных необходимо указывать источник; лицензия ограничивает
коммерческое использование и требует распространять адаптированные материалы
на тех же условиях.

### Доступ к данным

Список объектов в публичном S3-хранилище можно просмотреть через AWS CLI.
Аккаунт AWS для доступа не нужен:

```bash
aws s3 ls --no-sign-request s3://monkey-training/
```

### Подготовка и проверка одного образца

В PowerShell из корня проекта:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe scripts/prepare_monkey_sample.py
```

Сценарий загружает образец `D_P000019` (TIFF около 137 МБ), создаёт `data/sample/training.yml` с действительными путями и сохраняет сравнение изображения с аннотациями в `results/monkey_sample/`. Повторный запуск использует уже скачанный слайд. Для этого этапа не нужны AWS-аккаунт, Detectron2 и ASAP.

### Первый батч базового примера

После подготовки образца:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-baseline.txt
.\.venv\Scripts\python.exe scripts/run_monkey_baseline.py
```

Команда создаёт один батч из официальной конфигурации с `tiffslide` вместо ASAP и сохраняет патч, рамку и хеши в `results/baseline_one_case/`. Параметры и результат описаны в [отчёте о первом воспроизводимом запуске](docs/baseline_one_case.md).

Пробный алгоритм поиска тёмных ядер запущен на 32 патчах двух случаев. Конфигурация, команда и лог находятся в [отчёте о небольшой выборке](docs/baseline_small_run.md).

### Просмотр аннотаций

[Ноутбук для проверки трёх ROI на двух PAS-слайдах](notebooks/inspect_annotations.ipynb) показывает изображение и наложение меток рядом. Зависимости для его запуска перечислены в `requirements-inspection.txt`; PNG сохраняются в игнорируемом каталоге `results/annotation_inspection/`.

[Сравнение аннотаций и предсказаний в трёх ROI](notebooks/compare_predictions.ipynb) показывает точки простого baseline на тех же PAS-слайдах и допускает подстановку JSON-предсказаний обученной модели. PNG сохраняются в `results/prediction_comparison/`.

## Повторение обучения и оценки

Команды ниже выполняются в PowerShell из корня репозитория. Проверенное окружение: Windows, Python 3.13, NVIDIA GPU с CUDA, Git и доступ к публичному S3 MONKEY. Потребуется место для 57 обучающих PAS TIFF; `data/`, `.venv*` и новые запуски в `results/reproductions/` не входят в Git. Зафиксированные checkpoint и сводки исходных запусков хранятся в Git LFS и Git соответственно. Подготовка данных и первый запуск скачивают изображения, исходный код оценщика и начальные веса модели.

### 1. Данные и обучающие патчи

```powershell
python --version
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-baseline.txt
.\.venv\Scripts\python.exe -X utf8 scripts/prepare_train_split.py --concurrency 4 --workers-per-slide 8
.\.venv\Scripts\python.exe -X utf8 scripts/prepare_training_examples.py --config configs/training_full.json
```

[Разделение](configs/splits/monkey_public_v1.json) закрепляет 57 train, 12 validation и 12 test случаев. Подготовка должна завершиться 57 готовыми train-случаями и 912 патчами. При повторном запуске загрузчики проверяют сохранённые файлы и продолжают неполные загрузки. Установку и подготовку можно пропустить, если соответствующие окружение и архивы уже есть.

### 2. Окружение модели и официальный оценщик

```powershell
python -m venv .venv-train
.\.venv-train\Scripts\python.exe -m pip install -r requirements-fasterrcnn.txt --index-url https://download.pytorch.org/whl/cu132 --extra-index-url https://pypi.org/simple
.\.venv-train\Scripts\python.exe -m pip install -r requirements-validation.txt
New-Item -ItemType Directory -Force results | Out-Null
git -c http.sslBackend=openssl clone https://github.com/computationalpathologygroup/monkey-challenge.git results/official-git
git -C results/official-git checkout 39ac881a2877e5f3ecab99b1ae6993bbe38f837b
```

Последние две команды нужны один раз, когда `results/official-git/` отсутствует. Скрипт оценки проверяет коммит и SHA-256 исходного `evaluation/evaluate.py`. Перед обучением можно проверить окружение командой `.\.venv-train\Scripts\python.exe -m pip check`.

### 3. Новый запуск baseline и validation

```powershell
.\.venv-train\Scripts\python.exe -X utf8 scripts/train_fasterrcnn_baseline.py --config configs/fasterrcnn_baseline.json --run-dir results/reproductions/baseline_1
.\.venv-train\Scripts\python.exe -X utf8 scripts/evaluate_fasterrcnn_validation.py --config configs/fasterrcnn_validation.json --training-run-dir results/reproductions/baseline_1 --output-dir results/reproductions/baseline_1_validation
```

Имя `baseline_1` можно заменить на новое имя запуска. Каталог для обучения должен ещё не существовать. Checkpoint, его SHA-256, seed, конфиг и журнал сохраняются в `results/reproductions/baseline_1/`; validation-сводка, предсказания, официальный `metrics.json` и журнал — в `results/reproductions/baseline_1_validation/`. Скрипт оценки берёт хеш **нового** checkpoint из сводки обучения, проверяет его и использует неизменённые split, геометрию ROI и оценщик из закреплённого конфига. Повтор той же команды оценки продолжает готовые случаи. Успешный прогон имеет `status: completed`, 57 train-случаев, 912 патчей и 12 validation-случаев; test не используется.

Проверка итоговых сводок в PowerShell:

```powershell
$trainRun = Get-Content results/reproductions/baseline_1/summary.json -Raw | ConvertFrom-Json
$validationRun = Get-Content results/reproductions/baseline_1_validation/summary.json -Raw | ConvertFrom-Json
$trainRun.status, $trainRun.train_cases, $trainRun.train_patches
$validationRun.status, $validationRun.cases.Count, $validationRun.metrics.'inflammatory-cells'.froc_score
```

Первые три значения должны быть `completed`, `57`, `912`; вторая строка начинается с `completed`, `12`, затем показывает FROC нового запуска.

Конфиги [`fasterrcnn_baseline.json`](configs/fasterrcnn_baseline.json) и [`fasterrcnn_validation.json`](configs/fasterrcnn_validation.json) описывают зафиксированный исходный эксперимент. Поскольку checkpoint также содержит время выполнения, его файловый SHA-256 при новом обучении может отличаться даже при том же seed. Отдельные каталоги `results/reproductions/` сохраняют приведённые в [промежуточной сводке](docs/interim_result.md) checkpoint и метрики. Числа нового запуска следует читать из его `summary.json` и сравнивать с [таблицей исходного запуска](docs/fasterrcnn_comparison.md).

Проверка инструкции 22.12.2026: подготовка дала 57 случаев и 912 патчей; обучение в `results/reproductions/baseline_20261222/` завершилось с `status: completed`. Оценка в `results/reproductions/baseline_20261222_validation/` обработала все 12 validation-случаев, официальный оценщик завершился успешно; FROC для `inflammatory-cells` составил `0.0647763209`. Повтор команды оценки прочитал все 12 случаев из кеша и дал тот же SHA-256 `metrics.json`: `e69b20d4409d39f4f0e15fce9943d1e38381b7865b0f8a500921e9872cff3478`. Эти каталоги игнорируются Git и служат проверкой воспроизводимости процедуры; результат нового обучения может численно отличаться от исходного.

Для повтора варианта с единственным изменением — горизонтальным отражением — используются те же подготовленные данные и окружение:

```powershell
.\.venv-train\Scripts\python.exe -X utf8 scripts/train_fasterrcnn_baseline.py --config configs/fasterrcnn_horizontal_flip.json --run-dir results/reproductions/flip_1
.\.venv-train\Scripts\python.exe -X utf8 scripts/evaluate_fasterrcnn_validation.py --config configs/fasterrcnn_horizontal_flip_validation.json --training-run-dir results/reproductions/flip_1 --output-dir results/reproductions/flip_1_validation
```

## Сохранённые результаты декабря

В репозитории находятся [таблица официальных метрик](docs/december_validation_metrics.csv), [график сравнения](docs/figures/december_validation_comparison.png), [визуальный разбор предсказаний](docs/figures/fasterrcnn_prediction_review.png), конфиги, код, журналы и отчёты. Таблица и график построены из закреплённых файлов `metrics.json` командой:

```powershell
.\.venv\Scripts\python.exe -X utf8 scripts/export_december_results.py
```

Checkpoint выбранного baseline и варианта с отражением сохранены через Git LFS по исходным путям `results/fasterrcnn_baseline/model.pt` и `results/fasterrcnn_horizontal_flip/model.pt`. Они позволяют демонстрировать обе закреплённые версии без повторного обучения. После клонирования получите веса командой `git lfs pull`; Git LFS должен быть установлен. Исходные PAS TIFF, обучающие патчи, предсказания по случаям и повторные запуски остаются локальными.
