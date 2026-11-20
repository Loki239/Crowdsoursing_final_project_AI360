#!/bin/bash
# Сравнение всех моделей на эталоне после ревью (IoU >= 0.5). Запускать из корня репозитория.
# Предсказания OWLv2 и SAM 3.1 берутся из ветки canonica1/owlv2-butterflies.
set -eu
GT=data/role4_reference/annotations.jsonl
EV=models/qwen3vl8b/evaluate.py
TMP=$(mktemp -d)
git show origin/canonica1/owlv2-butterflies:models/owlv2/results/predictions.jsonl > $TMP/owlv2.jsonl
git show origin/canonica1/owlv2-butterflies:models/sam31/results/predictions.jsonl > $TMP/sam31.jsonl

row() { name=$1; f=$2; shift 2
  echo "== $name"; python3 $EV --gt $GT --pred $f "$@" | grep -E '^(TP|Precision|Recall|F1|AP|empty)'; }

row "Qwen3-VL-8B" models/qwen3vl8b/results/predictions.jsonl
row "Qwen3-VL-2B" qwen.jsonl
row "SAM 3.1 (порог 0.5)" $TMP/sam31.jsonl
for t in 0.1 0.3 0.5; do row "OWLv2 (порог $t)" $TMP/owlv2.jsonl --min-score $t; done
for t in 0.35 0.5 0.6; do row "Grounding DINO tiny (порог $t)" dino_raw.jsonl --min-score $t; done
