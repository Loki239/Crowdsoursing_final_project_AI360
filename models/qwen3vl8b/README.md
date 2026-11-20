# Рамки Qwen3-VL-8B

Модель [mlx-community/Qwen3-VL-8B-Instruct-4bit](https://huggingface.co/mlx-community/Qwen3-VL-8B-Instruct-4bit) (4-битная MLX-версия Qwen3-VL-8B-Instruct) запускается локально на Mac через [mlx-vlm](https://github.com/Blaizzy/mlx-vlm). Обучения нет: модель получает фото и текстовый запрос и отвечает JSON-списком рамок.

Запрос:

> Find every adult butterfly and every adult moth in this image (each individual insect separately). Do not include caterpillars, pupae, eggs, or other insects. Output a JSON list like `[{"bbox_2d": [x1, y1, x2, y2], "label": "butterfly"}]`, with a tight box around each insect including its wings and body. If there are none, output [].

Декодирование жадное (`temperature=0`), `max_tokens=512`. Фото поворачиваются по EXIF и уменьшаются до 1600 px по длинной стороне. Qwen3-VL отдаёт координаты в сетке 0..1000 относительно кадра. Мы делим их на 1000 и сохраняем в общем формате проекта: нормализованные `left`, `top`, `width`, `height`. Все рамки относятся к классу `butterfly`. Пустой `boxes` означает, что бабочек нет.

## Запуск

Требуются Python 3.12 и Mac на Apple Silicon. Модели нужно около 6 ГБ памяти, на M5 уходит примерно 4 с на фото.

```bash
uv venv --python 3.12 .venv && uv pip install --python .venv/bin/python mlx-vlm pillow torch torchvision
# если HF качает медленно, скачайте модель в несколько потоков:
.venv/bin/python models/qwen3vl8b/fast_hf_download.py mlx-community/Qwen3-VL-8B-Instruct-4bit models_cache/qwen3vl8b 48

# 1. наша выборка (400 фото из data/photos.csv) — для сравнения с эталоном
.venv/bin/python models/qwen3vl8b/download.py models/qwen3vl8b/team_photos.jsonl /tmp/bf_team
.venv/bin/python models/qwen3vl8b/qwen_detect.py --model models_cache/qwen3vl8b \
    --data models/qwen3vl8b/team_photos.jsonl --images /tmp/bf_team --out models/qwen3vl8b/results/predictions.jsonl

# 2. экзамен курса (data/exam/dataset.jsonl) -> файл для Контеста
.venv/bin/python models/qwen3vl8b/download.py data/exam/dataset.jsonl /tmp/bf_exam
.venv/bin/python models/qwen3vl8b/qwen_detect.py --model models_cache/qwen3vl8b \
    --data data/exam/dataset.jsonl --images /tmp/bf_exam --out models/qwen3vl8b/results/exam_raw.jsonl
.venv/bin/python models/qwen3vl8b/make_submission.py --template data/exam/submission-template.jsonl \
    --pred models/qwen3vl8b/results/exam_raw.jsonl --out models/qwen3vl8b/results/exam_submission.jsonl
```

При повторном запуске уже обработанные фото пропускаются.

## Оценка

[`evaluate.py`](evaluate.py) считает Precision, Recall и F1 при IoU ≥ 0,5. Он принимает рамки в формате `left/top/width/height` или `[x1, y1, x2, y2]`. На каждом фото пары «предсказание — эталон» перебираются по убыванию IoU, и каждая рамка используется не более одного раза (жадное сопоставление). Если у рамок есть `score`, дополнительно выводится AP@0,5.

```bash
python3 models/qwen3vl8b/evaluate.py --gt data/role4_reference/annotations.jsonl --pred qwen.jsonl
```

Эталон — [разметка после ревью](../../data/role4_reference/annotations.jsonl): 397 фото, 268 рамок, 169 пустых кадров.

<!-- RESULTS -->
## Результаты

На 397 фото эталона: Precision 0,740, Recall 0,937, F1 0,827 (TP 251, FP 88, FN 17). 86 из 169 пустых кадров остались без рамок, 301 из 397 фото размечены полностью верно. Сравнение со всеми моделями — в [models/README.md](../README.md).

Файлы в [results/](results/): `predictions.jsonl` — наша выборка, `metrics.txt` — метрики, `exam_raw.jsonl` — сырой ответ модели на экзаменационных фото, `exam_submission.jsonl` — файл для Контеста в формате шаблона курса.

## Исправление технического обрыва на экзамене

20 ноября повторно обработано только фото `97701`. Исходный ответ оборвался на лимите 512 токенов внутри JSON; прежний fallback-парсер извлёк из него 15 рамок и ошибочно записал `error: null`.

Повтор выполнен той же моделью `mlx-community/Qwen3-VL-8B-Instruct-4bit`, с прежним промптом и подготовкой изображения, `temperature=0` и увеличенным лимитом `--max-tokens 2048`. Модель автоматически вернула `[]`; генерация завершилась по стоп-токену (`finish_reason=stop`, 2 токена ответа). Координаты вручную не редактировались. Веса закреплены на ревизии `defcdea7cc7a4b0858fea563cbbce171d328e457`; версии нового окружения записаны отдельно, поскольку версии исходного запуска не были сохранены.

В `exam_raw.jsonl` и `exam_submission.jsonl` заменена только запись `97701`; остальные 399 строк побайтно сохранены. Итоговый submission содержит 400 уникальных ID в порядке шаблона, 247 рамок и ни одной ошибки обработки. Все 400 сырых ответов теперь разбираются как завершённый JSON. Прогон на командной выборке и метрики выше не изменялись.

Исходный и повторный ответы, подготовленное изображение, хеши файлов, версии окружения и команды воспроизведения находятся в [results/retries/97701/](results/retries/97701/RUN.txt). Новый парсер требует полный JSON, сохраняет некорректный ответ как ошибку и не извлекает из него частичные рамки. По умолчанию лимит остаётся 512; для технического повтора используется отдельный выходной файл и `--max-tokens 2048`.

Проверка парсера: `python -m unittest discover -s models/qwen3vl8b -p 'test_response_parser.py' -v`.
