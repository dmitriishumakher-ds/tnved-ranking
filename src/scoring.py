"""Итоговая оценка релевантности.

Три слагаемых поверх ансамбля ретриверов:

1. Структурный приор по иерархии ТН ВЭД.
   Товар относится ровно к одной товарной позиции. В выданных данных 83 из
   104 позиций представлены ровно тремя кодами-сиблингами. Значит, если
   несколько кодов одной позиции получили высокие оценки независимо друг от
   друга, это самостоятельное свидетельство в пользу позиции — сильнее, чем
   один высокий скор у одиночного кода. А поскольку сдавать надо десять
   кодов, а сиблингов у позиции три, уверенно определённая позиция почти
   гарантирует попадание верного кода в выдачу.

2. Атрибутивное согласие ("мороженый" против "свежий", "б/у" против "новый").
3. Числовые ограничения ("более 1000 см3" при объёме 1998 см3).

Слагаемые 2 и 3 работают там, где и лексика, и эмбеддинги слабы: они
различают формулировки, отличающиеся одним словом-квантором, но задающие
разные коды.
"""

from __future__ import annotations

import numpy as np

from .corpus import Declaration, Regulation
from .textproc import (
    attribute_score,
    attributes,
    constraint_score,
    constraints,
    values,
)


def zscore(matrix: np.ndarray) -> np.ndarray:
    """Построчная стандартизация: приводим шкалы к сопоставимому виду."""
    mean = matrix.mean(axis=1, keepdims=True)
    std = matrix.std(axis=1, keepdims=True)
    return (matrix - mean) / np.where(std < 1e-9, 1.0, std)


def hierarchy_prior(
    base: np.ndarray,
    regulations: list[Regulation],
    level: str = "heading",
    top_n: int = 2,
) -> np.ndarray:
    """Оценка группы = среднее по её лучшим top_n кодам, разнесённое на всех.

    Берём не сумму (иначе крупные группы выигрывают только за размер) и не
    максимум (тогда приор ничего не добавляет к самому коду), а среднее по
    нескольким лучшим представителям.
    """
    groups: dict[str, list[int]] = {}
    for index, regulation in enumerate(regulations):
        key = getattr(regulation, level)
        groups.setdefault(key, []).append(index)

    prior = np.zeros_like(base, dtype=float)
    for indices in groups.values():
        block = base[:, indices]
        n = min(top_n, block.shape[1])
        best = np.sort(block, axis=1)[:, -n:].mean(axis=1)
        prior[:, indices] = best[:, None]
    return prior


class RuleScorer:
    """Атрибутивные и числовые поправки. Считаются один раз при инициализации."""

    def __init__(self, regulations: list[Regulation]) -> None:
        # Атрибуты берём только из ядра: контекст (путь по номенклатуре)
        # содержит формулировки родителей и даёт ложные срабатывания.
        self._attributes = [attributes(r.core) for r in regulations]
        self._constraints = [constraints(r.core) for r in regulations]

    def score(self, declarations: list[Declaration]) -> tuple[np.ndarray, np.ndarray]:
        attr = np.zeros((len(declarations), len(self._attributes)))
        cons = np.zeros_like(attr)
        for i, declaration in enumerate(declarations):
            text = declaration.text()
            decl_attributes = attributes(text)
            decl_values = values(text)
            for j, reg_attributes in enumerate(self._attributes):
                attr[i, j] = attribute_score(decl_attributes, reg_attributes)
            for j, reg_constraints in enumerate(self._constraints):
                cons[i, j] = constraint_score(decl_values, reg_constraints)
        return attr, cons


def gate_mask(base: np.ndarray, top_n: int) -> np.ndarray:
    """Маска правдоподобных кандидатов: top_n по оценке ретриверов.

    Нужна, потому что правила работают на совпадении единиц измерения, а
    единицы общие для всей номенклатуры. Без маски декларация с "чистота
    99,3 мас.%" получает бонус от регуляции про сыр с "содержанием жира не
    более 40 мас.%": ограничение формально выполнено, товары не имеют
    ничего общего. Правила — инструмент различения сиблингов, а не поиска,
    поэтому применяются только там, где поиск уже нашёл что-то похожее.
    """
    ranks = np.argsort(np.argsort(-base, axis=1, kind="stable"), axis=1)
    return ranks < top_n


def combine(
    fused: np.ndarray,
    regulations: list[Regulation],
    attr: np.ndarray,
    cons: np.ndarray,
    weights: dict[str, float],
    gate_top: int = 40,
    use_hierarchy: bool = True,
    use_rules: bool = True,
) -> np.ndarray:
    """Линейная комбинация нормированных компонент.

    Веса заданы вручную и намеренно грубо: размеченной выборки для их
    подбора нет, а тонкая настройка на 33 размеченных вручную декларациях
    была бы переобучением под собственную разметку. Порядок величин
    обоснован ролью компонент: ансамбль ретриверов — основа, иерархия —
    заметная поправка, правила — тонкая доводка среди сиблингов.
    """
    base = zscore(fused)
    total = weights["retrieval"] * base

    if use_hierarchy:
        total = total + weights["heading"] * hierarchy_prior(
            base, regulations, level="heading"
        )
        total = total + weights["subheading"] * hierarchy_prior(
            base, regulations, level="subheading"
        )

    if use_rules:
        mask = gate_mask(base, gate_top)
        total = total + weights["attributes"] * attr * mask
        total = total + weights["constraints"] * cons * mask

    return total
