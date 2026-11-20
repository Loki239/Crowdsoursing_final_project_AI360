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
Прогон Qwen3-VL-8B ещё идёт. Метрики уже имеющихся в `main` прогонов на том же эталоне:

| Модель | Precision | Recall | F1 | Пустые кадры без рамок |
| --- | ---: | ---: | ---: | ---: |
| Qwen3-VL-2B (`qwen.jsonl`) | 0,732 | 0,948 | 0,826 | 80 / 169 |
| Grounding DINO tiny, порог 0,35 (`dino_t035.jsonl`) | 0,558 | 0,910 | 0,692 | 25 / 169 |
| Grounding DINO tiny, порог 0,25 (`dino_t025.jsonl`) | 0,444 | 0,925 | 0,601 | 3 / 169 |
