# Первый запуск официального оценщика MONKEY

Дата: 19 ноября 2026 года. Запущен исходный `evaluation/evaluate.py` официального репозитория, коммит `39ac881a2877e5f3ecab99b1ae6993bbe38f837b` (SHA-256 после нормализации переводов строк: `ebb490d08ab15e580e39eb8be662449d5537c5e164cd2efac57830fe08011f8e`). Сценарий [`run_official_eval_examples.py`](../scripts/run_official_eval_examples.py) подставляет локальные каталоги вместо контейнерных `/input`, `/output`, `/opt/ml/input/data/ground_truth` и выполняет единственное задание последовательно. Формулы официального оценщика не менялись.

Официальный комплект `evaluation/test/` содержит `predictions.json` для `A_P000001` и три файла `detected-*.json` **нулевой длины**. Чтобы проверить полный расчёт, рабочая копия в `results/official_eval_examples/` заполнена **синтетическими** предсказаниями: каждая 20-я экспертная точка со сдвигом +0,001 мм по X, чередующейся уверенностью 0,95/0,6 и ещё три далёкие ложные точки. Экспертные точки из приложенного примера переведены из пикселей в миллиметры множителем `0,24199951445730394 / 1000`, поскольку в исходном JSON координаты имеют порядок десятков тысяч, а в оценщике установлено `GT_MM = True`. Площадь ROI оставлена в квадратных пикселях для формулы самого оценщика.

## Таблица первых метрик

| Класс | Экспертных точек | Синтетических предсказаний | FROC | Precision >0,4 | Recall >0,4 | Precision >0,9 | Recall >0,9 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Лимфоциты | 498 | 28 | 0,0502 | 0,9259 | 0,0502 | 0,9286 | 0,0261 |
| Моноциты | 623 | 35 | 0,0514 | 0,9412 | 0,0514 | 0,9412 | 0,0257 |
| Воспалительные клетки | 1121 | 60 | 0,0508 | 0,9661 | 0,0508 | 0,9667 | 0,0259 |

Это **проверка работоспособности оценщика**, а не результат модели: предсказания созданы из экспертных точек. `A_P000001` — пример из официального тестового каталога оценщика; он не является независимым тестовым случаем нашего разбиения. По одному случаю нельзя судить о качестве детекции или делать сравнение с leaderboard.

Официальные файлы результата: [`metrics.json`](../results/official_eval_examples/output/metrics.json) и [`monkey-evaluation-details.json`](../results/official_eval_examples/output/monkey-evaluation-details.json); входы и [лог](../results/official_eval_examples/run.log) находятся рядом. Каталог `results/` не добавляется в Git. Два запуска дали одинаковый SHA-256 `metrics.json`: `cea3fd6ef1d34952a42860ccc39007ecf22453974fe92ac129c8acd15583fe8a`.

## Повторить

Нужен закреплённый официальный репозиторий в `results/official-git/` и локальное окружение Python 3.13:

```powershell
git -c http.sslBackend=openssl clone https://github.com/computationalpathologygroup/monkey-challenge.git results/official-git
git -C results/official-git checkout 39ac881a2877e5f3ecab99b1ae6993bbe38f837b
.\.venv\Scripts\python.exe -m pip install -r requirements-evaluation.txt
.\.venv\Scripts\python.exe scripts/run_official_eval_examples.py
```

Если копия репозитория уже есть на нужном коммите, первые две команды не нужны. В этой среде использованы MONAI 1.3.2, PyTorch 2.15.0+cpu, NumPy 2.5.4 и SciPy 1.18.1. Официальный `evaluation/requirements.txt` закрепляет более старый PyTorch 2.3.1; локально выбран доступный для Python 3.13 пакет. Docker daemon здесь недоступен, поэтому проверен вызов официального Python-кода, а не сборка контейнера.
