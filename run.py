#!/usr/bin/env python3
"""Ранжирование регуляций ТН ВЭД по тексту таможенной декларации.

    python run.py --data ./data --out ./out

Работает офлайн. Нейросетевые компоненты подключаются, если доступны веса
моделей; иначе пайплайн отрабатывает на лексической части и сообщает об этом.
"""

from __future__ import annotations

import os

# Обязательно до импорта transformers: иначе библиотека при каждом
# запуске ходит в сеть проверять обновления моделей, а условие задания
# требует работы без сети. Без этого на машине без интернета запуск
# тратит минуты на таймауты HTTP-запросов.
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import argparse
import csv
import logging
import sys
import time
from pathlib import Path

import numpy as np

from src.corpus import load_declarations, load_regulations
from src.knowledge import TnvedTree
from src.retrievers import (
    BM25Retriever,
    CharTfidfRetriever,
    CrossEncoderReranker,
    DenseRetriever,
    reciprocal_rank_fusion,
)
from src.scoring import RuleScorer, combine, zscore

TOP_K = 10
RERANK_DEPTH = 20

# Веса и глубина gating подобраны по dev-набору (eval/dev_labels.tsv) грубой
# сеткой. Оптимум оказался широким плато, поэтому взяты круглые значения из
# его середины, а не точка максимума: на 33 размеченных декларациях разница
# в одну декларацию — это 0.03 метрики, и вылизывать её было бы подгонкой.
WEIGHTS = {
    "retrieval": 1.0,
    "heading": 0.3,
    "subheading": 0.2,
    "attributes": 0.5,
    "constraints": 0.4,
}
GATE_TOP = 10
# Слабая нормализация по длине: формулировки номенклатуры сильно разной
# длины, и штраф за длину отбрасывал подробные (а значит, более специфичные)
# описания. На dev-наборе b=0.4 против b=0.75 дало MRR 0.741 против 0.733.
BM25_B = 0.4

LOG = logging.getLogger("tnved")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="./data", type=Path)
    parser.add_argument("--out", default="./out", type=Path)
    parser.add_argument(
        "--no-dense",
        action="store_true",
        help="отключить плотный поиск и реранкер (только лексика)",
    )
    parser.add_argument(
        "--no-rerank",
        action="store_true",
        help="плотный поиск без кросс-энкодера (для замера вклада реранкера)",
    )
    parser.add_argument("--dense-model", default="intfloat/multilingual-e5-base")
    parser.add_argument("--reranker-model", default="BAAI/bge-reranker-v2-m3")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args(argv)


def build_predictions(
    declaration_ids: list[str],
    regulation_ids: list[str],
    final: np.ndarray,
    top_k: int = TOP_K,
) -> list[dict]:
    """Формирует строки выдачи и гарантирует корректность формата.

    Требования задания: ровно top_k уникальных регуляций на декларацию,
    ранги 1..top_k без повторов, score — конечное число. Сортировка стабильная
    с детерминированным разрешением ничьих по regulation_id, поэтому выдача
    воспроизводима от запуска к запуску.
    """
    rows: list[dict] = []
    for i, declaration_id in enumerate(declaration_ids):
        scores = np.nan_to_num(final[i], nan=-1e9, posinf=1e9, neginf=-1e9)
        order = sorted(
            range(len(regulation_ids)),
            key=lambda j: (-float(scores[j]), regulation_ids[j]),
        )[:top_k]
        for rank, j in enumerate(order, start=1):
            rows.append(
                {
                    "declaration_id": declaration_id,
                    "rank": rank,
                    "regulation_id": regulation_ids[j],
                    "score": round(float(scores[j]), 6),
                }
            )
    return rows


def validate(rows: list[dict], declaration_ids: list[str], known: set[str]) -> None:
    """Жёсткая проверка формата: лучше упасть здесь, чем получить ноль за формат."""
    by_declaration: dict[str, list[dict]] = {}
    for row in rows:
        by_declaration.setdefault(row["declaration_id"], []).append(row)

    missing = set(declaration_ids) - set(by_declaration)
    if missing:
        raise ValueError(f"нет предсказаний для деклараций: {sorted(missing)[:5]}")

    for declaration_id, items in by_declaration.items():
        if len(items) != TOP_K:
            raise ValueError(f"{declaration_id}: {len(items)} строк вместо {TOP_K}")
        ranks = sorted(item["rank"] for item in items)
        if ranks != list(range(1, TOP_K + 1)):
            raise ValueError(f"{declaration_id}: ранги не 1..{TOP_K}")
        regulations = {item["regulation_id"] for item in items}
        if len(regulations) != TOP_K:
            raise ValueError(f"{declaration_id}: повторяющиеся regulation_id")
        unknown = regulations - known
        if unknown:
            raise ValueError(f"{declaration_id}: неизвестные ID {sorted(unknown)}")
        for item in items:
            score = item["score"]
            if not isinstance(score, float) or score != score or abs(score) == float("inf"):
                raise ValueError(f"{declaration_id}: недопустимый score {score}")


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        datefmt="%H:%M:%S",
    )
    np.random.seed(args.seed)
    started = time.time()

    LOG.info("читаю справочник ТН ВЭД")
    tree = TnvedTree.from_dump(args.data / "tnved_knowledge.txt")
    LOG.info("узлов в справочнике: %d", len(tree.by_code))

    regulations = load_regulations(args.data / "regulations.jsonl", tree)
    declarations = load_declarations(args.data / "declarations.jsonl")
    LOG.info("регуляций: %d, деклараций: %d", len(regulations), len(declarations))

    # Два представления регуляции как два независимых взгляда на документ:
    # "ядро" — текст самого кода, "ядро + контекст" — плюс путь по иерархии.
    # Первое точнее для узких формулировок, второе вытягивает случаи, где в
    # декларации использована родовая лексика ("лесоматериалы", "напиток").
    # Замер на dev-наборе: по отдельности MRR 0.705 и 0.741, вместе 0.742.
    core_docs = [r.core for r in regulations]
    full_docs = [r.text(context_weight=1) for r in regulations]
    queries = [d.text() for d in declarations]

    LOG.info("строю лексические индексы (2 представления x 2 ретривера)")
    matrices = [
        BM25Retriever(core_docs, b=BM25_B).scores(queries),
        CharTfidfRetriever(core_docs).scores(queries),
        BM25Retriever(full_docs, b=BM25_B).scores(queries),
        CharTfidfRetriever(full_docs).scores(queries),
    ]
    weights = [1.0, 0.7, 1.0, 0.7]
    documents = full_docs

    if not args.no_dense:
        try:
            LOG.info("подключаю плотный поиск: %s", args.dense_model)
            matrices.append(DenseRetriever(documents, args.dense_model).scores(queries))
            weights.append(1.0)
        except Exception as error:  # noqa: BLE001 - деградируем осознанно
            LOG.warning("плотный поиск недоступен (%s), работаю на лексике", error)

    fused = reciprocal_rank_fusion(matrices, weights)

    LOG.info("считаю атрибутивные и числовые поправки")
    attr, cons = RuleScorer(regulations).score(declarations)
    final = combine(fused, regulations, attr, cons, WEIGHTS, gate_top=GATE_TOP)

    if not args.no_dense and not args.no_rerank:
        try:
            LOG.info("реранкер: %s (глубина %d)", args.reranker_model, RERANK_DEPTH)
            reranker = CrossEncoderReranker(args.reranker_model)
            final = apply_reranker(final, reranker, queries, documents)
        except Exception as error:  # noqa: BLE001
            LOG.warning("реранкер недоступен (%s), пропускаю этап", error)

    declaration_ids = [d.declaration_id for d in declarations]
    regulation_ids = [r.regulation_id for r in regulations]
    rows = build_predictions(declaration_ids, regulation_ids, final)
    validate(rows, declaration_ids, set(regulation_ids))

    args.out.mkdir(parents=True, exist_ok=True)
    target = args.out / "predictions.csv"
    with open(target, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=["declaration_id", "rank", "regulation_id", "score"]
        )
        writer.writeheader()
        writer.writerows(rows)

    LOG.info("готово: %s (%d строк) за %.1f с", target, len(rows), time.time() - started)
    return 0


def apply_reranker(
    final: np.ndarray,
    reranker: CrossEncoderReranker,
    queries: list[str],
    documents: list[str],
    depth: int = RERANK_DEPTH,
) -> np.ndarray:
    """Пересчитывает оценки для top-depth кандидатов каждой декларации.

    Оценки реранкера смешиваются с оценками первого этапа, а не заменяют их:
    кросс-энкодер точнее в деталях, но обучен на общедоменных данных и не
    знает специфики номенклатуры, поэтому полностью доверять ему рискованно.
    """
    updated = final.copy()
    for i, query in enumerate(queries):
        candidates = np.argsort(-final[i])[:depth]
        raw = reranker.score_pairs(query, [documents[j] for j in candidates])
        block = zscore(raw[None, :])[0]
        updated[i, candidates] = final[i, candidates] + 0.8 * block
    return updated


if __name__ == "__main__":
    sys.exit(main())
