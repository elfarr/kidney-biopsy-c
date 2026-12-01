# Структура данных MONKEY

Публичный набор данных хранится в S3-бакете `s3://monkey-training/`.

## Каталоги

```text
monkey-training/
├── annotations/
│   ├── json_pixel/       # аннотации в координатах пикселей
│   ├── json_mm/          # аннотации в координатах миллиметров
│   └── xml/              # аннотации для ASAP
├── images/
│   ├── tissue-masks/     # бинарные маски ткани, TIFF
│   ├── pas-cpg/          # PAS, профиль сканирования CPG
│   ├── pas-diagnostic/   # PAS, диагностический профиль
│   ├── pas-original/     # исходный PAS-скан
│   └── ihc/              # IHC двойная окраска
├── metadata/
│   └── context-information.xlsx
└── ReadMe.txt
```

## Изображения

### PAS

PAS-изображения находятся в трёх вариантах сканирования:

- `images/pas-cpg/` — основной вариант. Именно на этих изображениях были созданы аннотации.
- `images/pas-diagnostic/` — скан в диагностическом профиле.
- `images/pas-original/` — скан, полученный в исходном центре.

Остальные PAS-изображения зарегистрированы относительно варианта `pas-cpg`. Идентификатор образца обычно входит в имя файла, например `A_P000001`.

Наличие вариантов для каждого ID и точные правила именования приведены в [таблице «случай — сканы»](scan_mapping.md).

### IHC

`images/ihc/` содержит изображения с двойной иммуногистохимической окраской:

- моноциты — красный сигнал;
- лимфоциты — коричневый сигнал.

IHC-изображения предназначены для визуализации клеточных типов. Координаты основных аннотаций задаются на PAS CPG.

### Маски ткани

`images/tissue-masks/` содержит бинарные TIFF-маски областей интереса. Маска не является PAS- или IHC-изображением.

Пример:

```text
images/tissue-masks/D_P000012_mask.tif
```

## Аннотации

Аннотации находятся в каталоге `annotations/` и описывают воспалительные клетки:

- `*_monocytes.json` — моноциты;
- `*_lymphocytes.json` — лимфоциты;
- `*_inflammatory-cells.json` — воспалительные клетки в совокупности.

Форматы:

- `annotations/json_pixel/` — координаты в пикселях изображения;
- `annotations/json_mm/` — координаты в миллиметрах;
- `annotations/xml/` — XML-файлы, совместимые с ASAP.

Аннотации сопоставляются с образцами по общему идентификатору в имени файла. Например, `A_P000020_lymphocytes.json` относится к образцу `A_P000020`.

## Метаданные

Файл `metadata/context-information.xlsx` содержит сведения о качестве данных, именах образцов, диагнозах и других характеристиках. Дополнительные пояснения находятся на листе `explanations`.

## Локальная организация данных

Корневой каталог `data/` предназначен только для локальных копий исходных данных, кэша и производных файлов. Он целиком исключён правилом `data/` в [`.gitignore`](../.gitignore); скрипты и описание структуры остаются в Git. Не следует добавлять изображения через `git add -f`.

Уже используемый минимальный набор для одного случая имеет такую структуру:

```text
data/
└── sample/
    ├── images/D_P000019_PAS_CPG.tif
    ├── annotations/
    │   ├── D_P000019.xml
    │   ├── D_P000019_lymphocytes.json
    │   └── D_P000019_monocytes.json
    ├── annotations_polygon/D_P000019_polygon.xml
    ├── _official/                 # кэш закреплённых исходников туториала
    └── training.yml              # создаётся скриптом; содержит локальные пути
```

Команда `.\.venv\Scripts\python.exe scripts/prepare_monkey_sample.py` из корня проекта создаёт этот набор и проверяет файлы; `scripts/run_monkey_baseline.py` читает именно `data/sample/training.yml`. Изображения и аннотации не нужно переносить вручную, чтобы повторить проверенный запуск. Превью и результаты запуска сохраняются отдельно в `results/`, который тоже исключён из Git.

Если потребуется больше случаев, использовать отдельное `data/monkey/raw/` с **относительными путями S3 без изменений**, например `data/monkey/raw/images/pas-cpg/<case>_PAS_CPG.tif`, `data/monkey/raw/annotations/json_pixel/<case>_lymphocytes.json`, `data/monkey/raw/annotations/json_mm/`, `data/monkey/raw/annotations/xml/` и `data/monkey/raw/metadata/`. Преобразованные аннотации и другие промежуточные данные размещать в `data/monkey/derived/`, не смешивая их с исходниками. Пару изображения и разметки определять по общему идентификатору случая; для пиксельных координат брать PAS CPG, а единицы JSON проверять по каталогу `json_pixel` или `json_mm`. `data/monkey/` — схема для дальнейшего расширения, а текущие скрипты автоматизируют только `data/sample/`.

Проверить защиту от случайного добавления можно командой `git check-ignore -v data/sample/images/D_P000019_PAS_CPG.tif`; пустой вывод `git ls-files data` означает, что данные не отслеживаются Git.

### Проверка локального набора

Из корня проекта, после установки `requirements.txt`:

```powershell
.\.venv\Scripts\python.exe scripts/check_dataset.py --expected-cases 1
.\.venv\Scripts\python.exe scripts/check_dataset.py --layout raw --expected-cases 80
```

Первая команда проверяет фактический `data/sample/`. Вторая предназначена для полностью загруженного зеркала `data/monkey/raw/`; число 80 нужно указывать только если именно столько случаев ожидается в вашей локальной копии. Скрипт считает ID по именам файлов, требует для каждого случая PAS CPG TIFF, XML и JSON для лимфоцитов и моноцитов, проверяет чтение TIFF/XML/JSON и границы пиксельных координат. При отсутствии файла, неверном формате или несовпадении `--expected-cases` он возвращает код 1. Другие варианты PAS, IHC, маски и метаданные в минимальный комплект не входят.

### Чтение одного случая в Python

Функции в [`scripts/load_case.py`](../scripts/load_case.py) читают размер слайда, небольшой участок TIFF и точечные аннотации в пиксельных координатах. Из корня проекта:

```python
from pathlib import Path
from scripts.load_case import image_size, load_case_patch, load_pixel_points

root = Path("data/sample")
slide = root / "images/D_P000019_PAS_CPG.tif"
size = image_size(slide)
all_lymphocytes = load_pixel_points(
    root / "annotations/D_P000019_lymphocytes.json",
    expected_class="lymphocytes",
    dimensions=size,
)
image, labels = load_case_patch(root, "D_P000019", 9728, 51200, 512, 512)
print(size, len(all_lymphocytes), image.size, {name: len(points) for name, points in labels.items()})
```

Результат для подготовленного случая: `(42240, 66560)`, 104 лимфоцита на слайде, участок `(512, 512)`, на нём 7 лимфоцитов и 10 моноцитов. Координаты в `labels` отсчитываются от левого верхнего угла участка; `load_pixel_points` возвращает координаты всего слайда. Используется уровень 0 PAS CPG и JSON из `json_pixel` или `data/sample/annotations`; JSON из `json_mm` требует отдельного перевода единиц. В память загружается только запрошенный участок TIFF.

## Просмотр файлов

- TIFF можно открыть в Fiji/ImageJ, QuPath или совместимом просмотрщике.
- JSON можно открыть в VS Code или другом текстовом редакторе.
- XML можно загрузить в ASAP.
- XLSX открывается в Excel или LibreOffice Calc.

