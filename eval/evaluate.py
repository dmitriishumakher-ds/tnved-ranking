#!/usr/bin/env python3
"""Оценка ранжирования на размеченном вручную dev-наборе.

    python eval/evaluate.py --predictions out/predictions.csv

Метрики:
  recall@k — доля деклараций, у которых верный код попал в первые k позиций.
             Главная метрика: сдаём десять кодов, важен сам факт попадания.
  MRR      — 1/позиция верного кода, усреднённая. Показывает, насколько
             высоко система его ставит, а не только факт попадания.
  acc@1    — доля точных попаданий в первую позицию.
  heading@k — попадание верной товарной позиции (первые 4 знака кода).
             Разделяет два разных типа ошибок: "промахнулись группой" и
             "нашли группу, но перепутали сиблингов".
"""

from __future__ import annotations

import argparse
import collections
import csv
import json
from pathlib import Path


def load_labels(path: Path) -> dict[str, str]:
    labels: dict[str, str] = {}
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split("\t")
            labels[parts[0]] = parts[1]
    return labels


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--predictions", default="out/predictions.csv", type=Path)
    parser.add_argument("--labels", default="eval/dev_labels.tsv", type=Path)
    parser.add_argument("--regulations", default="data/regulations.jsonl", type=Path)
    parser.add_argument("--errors", action="store_true", help="показать промахи")
    args = parser.parse_args()

    labels = load_labels(args.labels)
    codes = {
        row["regulation_id"]: row["code"]
        for row in (json.loads(l) for l in open(args.regulations, encoding="utf-8"))
    }

    ranked: dict[str, list[str]] = collections.defaultdict(list)
    with open(args.predictions, encoding="utf-8") as handle:
        for row in sorted(csv.DictReader(handle), key=lambda r: int(r["rank"])):
            ranked[row["declaration_id"]].append(row["regulation_id"])

    positions: list[int | None] = []
    head_positions: list[int | None] = []
    misses: list[tuple[str, str, list[str]]] = []

    for declaration_id, gold in labels.items():
        predicted = ranked.get(declaration_id, [])
        position = predicted.index(gold) + 1 if gold in predicted else None
        positions.append(position)

        gold_head = codes[gold][:4]
        head_position = next(
            (i + 1 for i, r in enumerate(predicted) if codes[r][:4] == gold_head), None
        )
        head_positions.append(head_position)
        if position is None or position > 3:
            misses.append((declaration_id, gold, predicted[:5]))

    total = len(positions)

    def recall_at(k: int, values: list[int | None]) -> float:
        return sum(1 for p in values if p is not None and p <= k) / total

    mrr = sum(1.0 / p for p in positions if p is not None) / total

    print(f"dev-набор: {total} размеченных деклараций")
    print(f"  acc@1      {recall_at(1, positions):.3f}")
    print(f"  recall@3   {recall_at(3, positions):.3f}")
    print(f"  recall@5   {recall_at(5, positions):.3f}")
    print(f"  recall@10  {recall_at(10, positions):.3f}")
    print(f"  MRR        {mrr:.3f}")
    print(f"  heading@1  {recall_at(1, head_positions):.3f}")
    print(f"  heading@10 {recall_at(10, head_positions):.3f}")

    if args.errors and misses:
        print("\nпромахи (верный код ниже 3-й позиции):")
        for declaration_id, gold, top in misses:
            print(f"  {declaration_id} ждём {gold} ({codes[gold]}), получили {top}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
