# Проверка официального туториала MONKEY по подготовке и загрузке данных

Дата: 8 ноября 2026 года. Среда: Windows, Python 3.13.1.

Проверены официальные ноутбуки [1_data_prep.ipynb](https://github.com/computationalpathologygroup/monkey-challenge/blob/39ac881a2877e5f3ecab99b1ae6993bbe38f837b/algorithm-tutorial/1_data_prep.ipynb) и [2_training.ipynb](https://github.com/computationalpathologygroup/monkey-challenge/blob/39ac881a2877e5f3ecab99b1ae6993bbe38f837b/algorithm-tutorial/2_training.ipynb), коммит `39ac881a`. Первый готовит аннотации и YAML для загрузчика. Второй создаёт `WholeSlideDetectron2Iterator` и читает батчи. Обучение модели не запускалось.

## Что сработало

| Шаг | Результат |
| --- | --- |
| Получение исходников | ZIP официального репозитория с `codeload.github.com` скачан и распакован в игнорируемый Git каталог `results/monkey-challenge-main/`. |
| Доступ к данным | Из публичного `s3://monkey-training/` без AWS-ключей загружен `annotations/xml/D_P000019.xml` (57 004 байта). Для `images/pas-cpg/D_P000019_PAS_CPG.tif` получены HTTP 200 и размер 136 812 764 байта. |
| Установка библиотеки | `wholeslidedata==0.1.0` и зависимости установлены в локальную `.venv` из ZIP исходников. Импорт `wholeslidedata` и `yaml` прошёл. |
| Преобразование аннотаций | Официальная `utils.dot2polygon.dot2polygon` успешно обработала `D_P000019.xml` после замены путей примера. Получено 104 полигона лимфоцитов, 177 полигонов моноцитов и исходный полигон ROI. Результат: `results/tutorial_run/data/annotations_polygon/D_P000019_polygon.xml`. |
| Создание YAML | Функция `folders_to_yml` из ноутбука выполнилась. При отсутствии полного WSI она напечатала `no match found: D_P000019` и создала `training: []`. |

## Ошибки и ограничения

1. Команда `git clone` для официального репозитория и точная команда ноутбука `pip3 install git+https://github.com/DIAGNijmegen/pathology-whole-slide-data@main` завершились ошибкой Git/Windows: `schannel: AcquireCredentialsHandle failed: SEC_E_NO_CREDENTIALS (0x8009030E)`. Загрузка ZIP обошла эту проблему.
2. В чистой копии ноутбука шаг `os.mkdir('./data/annotations_polygon')` дал `FileNotFoundError`: родительского каталога `data/` нет. Его нужно создать заранее.
3. Следующий шаг ноутбука жёстко ссылается на `./data/annotations/DI_S02_P000001_combined.xml`. В локальной копии файла нет; в публичном бакете по `annotations/xml/DI_S02_P000001_combined.xml` получен HTTP 404. При запуске без изменения пути возник `FileNotFoundError`.
4. Пример `algorithm-tutorial/configs/training_sample.yml` указывает `A_P000001.tif`, тогда как в публичном бакете файл называется `A_P000001_PAS_CPG.tif` (HTTP 404 и 200 соответственно). В `folders_to_yml` ожидается суффикс `_PAS_CPG.tif`; для подготовленного `D_P000019_polygon.xml` функция нашла бы пару только после полной загрузки слайда в `data/images/`.
5. Импорт `WholeSlideDetectron2Iterator` из второго ноутбука остановился на `ModuleNotFoundError: No module named 'torch'`. Импорт `multiresolutionimageinterface`, который нужен выбранному в ноутбуке backend `asap`, тоже дал `ModuleNotFoundError`. Проверка установки `detectron2` по ссылке из ноутбука с `pip install --dry-run` дала `Could not find a version that satisfies the requirement detectron2`. Создать официальный итератор и прочитать батч не удалось.

При первом запуске загрузку WSI остановили после 20 971 520 из 136 812 764 байт. Недокачанный файл был помечен `.partial` и не использовался как готовый TIFF.

## Исправления и повторный запуск

- Ошибка Git обойдена без изменения глобальных настроек: `git -c http.sslBackend=openssl clone --depth 1 https://github.com/computationalpathologygroup/monkey-challenge.git results/official-git` успешно получил коммит `39ac881a`.
- Добавлен [сценарий подготовки образца](../scripts/prepare_monkey_sample.py). Он создаёт каталоги, берёт действительные имена из публичного S3, продолжает прерванную загрузку по HTTP Range, проверяет S3 ETag, запускает официальный `dot2polygon.py` из закреплённого коммита и создаёт YAML с существующими путями. Для проверки загрузки изображения он читает фрагмент TIFF через `tifffile` и накладывает пиксельные JSON-аннотации.
- После установки [зависимостей](../requirements.txt) команда `.\.venv\Scripts\python.exe scripts/prepare_monkey_sample.py` завершилась успешно. Слайд `D_P000019_PAS_CPG.tif` загружен целиком (136 812 764 байта); multipart ETag `6587dd4bafd38221558038846e0c0f31-17` совпал с вычисленным по локальному файлу.
- Создан `data/sample/training.yml` с одной существующей парой XML/TIFF. Повторный запуск официальной функции `folders_to_yml` напечатал `match found: D_P000019` и также создал конфигурацию с одной парой.
- Прочитан фрагмент слайда размером 512 × 512 пикселей; все 104 координаты лимфоцитов и 177 координат моноцитов попадают в границы TIFF. Просмотр с наложением сохранён в `results/monkey_sample/D_P000019_comparison.png`.

Каталоги `data/`, `results/` и `.venv/` игнорируются Git; в репозитории хранятся сценарий и инструкции.

## Вывод

Загрузка реального WSI, преобразование аннотаций, создание непустого YAML и чтение фрагмента теперь работают в этом проекте. Дополнительно получен [первый воспроизводимый батч на одном случае](baseline_one_case.md) через `wholeslidedata` и `tiffslide`. Исходный `WholeSlideDetectron2Iterator` из второго ноутбука по-прежнему не запускается в этой среде из-за отсутствующих `torch`, `detectron2` и ASAP binding. Обучение модели остаётся отдельной задачей.
