"""Ретриверы. Все реализуют один протокол, чтобы их можно было честно
сравнивать между собой и складывать в ансамбль.

Нейросетевые компоненты (плотный поиск и кросс-энкодер) опциональны: если
sentence-transformers или веса моделей недоступны, пайплайн печатает
предупреждение и работает на лексической части. Это сделано намеренно —
условие запуска требует работы без сети, и решение не должно падать из-за
отсутствия кэша моделей.
"""

from __future__ import annotations

import os
from typing import Protocol

import numpy as np
from rank_bm25 import BM25Okapi
from sklearn.feature_extraction.text import TfidfVectorizer

from .textproc import char_ngrams, tokenize


class Retriever(Protocol):
    name: str

    def scores(self, queries: list[str]) -> np.ndarray:
        """Матрица (n_queries, n_documents) с оценками релевантности."""


class BM25Retriever:
    """Лексический baseline: BM25 по леммам."""

    name = "bm25"

    def __init__(self, documents: list[str], k1: float = 1.2, b: float = 0.6) -> None:
        self._tokenized = [tokenize(doc) for doc in documents]
        self._model = BM25Okapi(self._tokenized, k1=k1, b=b)

    def scores(self, queries: list[str]) -> np.ndarray:
        return np.vstack([self._model.get_scores(tokenize(q)) for q in queries])


class CharTfidfRetriever:
    """Косинус по символьным 4-граммам.

    Дополняет BM25 там, где он бессилен: латиница в названиях, единицы
    измерения, слитные написания, редкие термины, которых нет в словаре
    лемматизатора (породы древесины, названия веществ).
    """

    name = "char_tfidf"

    def __init__(self, documents: list[str], ngram: int = 4) -> None:
        self._vectorizer = TfidfVectorizer(
            analyzer=lambda text: char_ngrams(text, ngram),
            min_df=2,
            sublinear_tf=True,
        )
        self._matrix = self._vectorizer.fit_transform(documents)

    def scores(self, queries: list[str]) -> np.ndarray:
        query_matrix = self._vectorizer.transform(queries)
        return (query_matrix @ self._matrix.T).toarray()


class DenseRetriever:
    """Плотный поиск на многоязычной модели-энкодере.

    Модель кладётся локально на этапе подготовки среды; во время запуска
    сеть не используется (HF_HUB_OFFLINE=1).
    """

    name = "dense"

    def __init__(
        self,
        documents: list[str],
        model_name: str = "intfloat/multilingual-e5-base",
        batch_size: int = 32,
        max_chars: int = 1200,
    ) -> None:
        from sentence_transformers import SentenceTransformer

        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        self._model = SentenceTransformer(model_name)
        self._batch_size = batch_size
        self._max_chars = max_chars
        # Префиксы passage:/query: обязательны для семейства e5.
        passages = [f"passage: {doc[:max_chars]}" for doc in documents]
        self._matrix = self._model.encode(
            passages,
            batch_size=batch_size,
            normalize_embeddings=True,
            show_progress_bar=False,
        )

    def scores(self, queries: list[str]) -> np.ndarray:
        encoded = self._model.encode(
            [f"query: {q[: self._max_chars]}" for q in queries],
            batch_size=self._batch_size,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return encoded @ self._matrix.T


class CrossEncoderReranker:
    """Кросс-энкодер поверх кандидатов первого этапа.

    Считает не косинус независимых векторов, а совместное представление пары
    "запрос-документ", поэтому улавливает уточняющие детали, на которых
    бай-энкодер спотыкается. Дорогой, поэтому применяется только к top-k.
    """

    name = "reranker"

    def __init__(
        self,
        model_name: str = "BAAI/bge-reranker-v2-m3",
        batch_size: int = 32,
        max_chars: int = 1000,
    ) -> None:
        from sentence_transformers import CrossEncoder

        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        self._model = CrossEncoder(model_name, max_length=512)
        self._batch_size = batch_size
        self._max_chars = max_chars

    def score_pairs(self, query: str, documents: list[str]) -> np.ndarray:
        pairs = [(query[: self._max_chars], doc[: self._max_chars]) for doc in documents]
        return np.asarray(
            self._model.predict(pairs, batch_size=self._batch_size, show_progress_bar=False),
            dtype=float,
        )


# ----------------------------------------------------------------------


def rank_positions(score_matrix: np.ndarray) -> np.ndarray:
    """Ранги документов (1 — лучший) по каждой строке оценок."""
    order = np.argsort(-score_matrix, axis=1, kind="stable")
    ranks = np.empty_like(order)
    rows = np.arange(score_matrix.shape[0])[:, None]
    ranks[rows, order] = np.arange(1, score_matrix.shape[1] + 1)[None, :]
    return ranks


def reciprocal_rank_fusion(
    matrices: list[np.ndarray], weights: list[float] | None = None, k: int = 60
) -> np.ndarray:
    """RRF: складываем 1/(k+rank) вместо самих оценок.

    Выбран вместо взвешенной суммы сознательно. Шкалы у BM25 (неограниченная),
    косинуса (0..1) и кросс-энкодера (логиты) несопоставимы, а нормировать их
    без размеченной выборки не на чем — любая калибровка была бы подгонкой на
    глаз. RRF работает с порядком, а не с величиной, поэтому не требует
    калибровки и устойчив к выбросам одного из ретриверов.
    """
    if weights is None:
        weights = [1.0] * len(matrices)
    fused = np.zeros_like(matrices[0], dtype=float)
    for matrix, weight in zip(matrices, weights):
        fused += weight / (k + rank_positions(matrix))
    return fused
