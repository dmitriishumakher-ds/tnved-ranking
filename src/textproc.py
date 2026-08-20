"""Нормализация русского текста и извлечение структурированных признаков.

Два уровня обработки:

1. Лексический — лемматизация для BM25. Декларации написаны капсом и в
   именительном/родительном падежах вперемешку, номенклатура — в своём
   канцелярском стиле, поэтому без лемматизации совпадений мало.

2. Атрибутивный — то, чем реально различаются коды-сиблинги внутри одной
   товарной позиции: бинарные признаки ("мороженый", "бывший в употреблении",
   "в рамках квоты") и числовые ограничения ("с рабочим объёмом более
   1000 см3"). Эмбеддинги такие вещи различают плохо: "более 1000 см3" и
   "не более 1000 см3" почти одинаковы в векторном пространстве.
"""

from __future__ import annotations

import functools
import re
import unicodedata

import pymorphy3

_MORPH = pymorphy3.MorphAnalyzer()

_STOP = {
    "и", "или", "в", "на", "с", "из", "для", "по", "не", "от", "до", "к", "а",
    "но", "их", "его", "ее", "как", "то", "же", "либо", "том", "числе", "г",
    "шт", "мм", "см", "кг", "м", "л", "прочий", "прочее", "прочая", "прочие",
    "который", "также", "быть", "этот", "тот", "весь", "оно", "она", "они",
}

_TOKEN = re.compile(r"[а-яёa-z0-9]+", re.IGNORECASE)


def normalize(text: str | None) -> str:
    if not text:
        return ""
    text = unicodedata.normalize("NFKC", str(text)).lower()
    text = text.replace("ё", "е")
    # В дампе встречается "см?" вместо "см3" — восстанавливаем.
    text = re.sub(r"(см|м|дм)\s*\?", r"\g<1>3", text)
    text = re.sub(r"(\d),(\d)", r"\1.\2", text)
    return text


@functools.lru_cache(maxsize=200_000)
def _lemma(word: str) -> str:
    return _MORPH.parse(word)[0].normal_form


def tokenize(text: str | None, lemmatize: bool = True) -> list[str]:
    tokens = _TOKEN.findall(normalize(text))
    out: list[str] = []
    for token in tokens:
        if token.isdigit() and len(token) > 4:
            continue  # длинные числа — это партии и артикулы, шума больше пользы
        lemma = _lemma(token) if lemmatize and not token.isdigit() else token
        if lemma in _STOP or len(lemma) < 2:
            continue
        out.append(lemma)
    return out


def char_ngrams(text: str | None, n: int = 4) -> list[str]:
    """Символьные n-граммы — устойчивы к падежам, опечаткам и латинице."""
    clean = re.sub(r"\s+", " ", normalize(text)).strip()
    if len(clean) < n:
        return [clean] if clean else []
    return [clean[i : i + n] for i in range(len(clean) - n + 1)]


# ----------------------------------------------------------------------
# Бинарные атрибуты

# Каждый атрибут — пара (шаблон "да", шаблон "нет"). Проверяется симметрично
# и в декларации, и в тексте регуляции; совпадение поощряется, противоречие
# штрафуется. Ни один атрибут не привязан к конкретному коду — это осознанно,
# иначе решение переобучится на выданную выборку.
_ATTRIBUTES: dict[str, tuple[str, str]] = {
    "frozen": (r"морожен|заморожен", r"свеж|охлажден"),
    "chilled": (r"охлажден", r"морожен|заморожен"),
    "used": (r"бывш\w*\s+в\s+употреблении|\bб/у\b|подержан", r"\bнов\w+"),
    "quota": (r"квот", r""),
    "retail": (r"розничн", r"нерасфасован|навалом|наливом"),
    "knitted": (r"трикотажн|вязан", r"ткан\w+\s+(?!маш)"),
    "women": (r"женск", r"мужск"),
    "men": (r"мужск", r"женск"),
    "boneless": (r"обвален", r"на\s+кости|необвален"),
    "on_bone": (r"на\s+кости|необвален", r"\bобвален"),
    "steel_cord": (r"стальн\w*\s+трос|металлокорд", r"текстильн\w*\s+армир"),
    "whole": (r"не\s+разделенн|целые\s+тушки|целые", r"части\s+тушек|разделанн"),
    "industrial": (r"промышленн", r"бытов\w+|домашн\w*\s+использ"),
    "dosed": (r"дозированн|блистер|таблетк|капсул", r""),
    "pure": (r"чистопородн|чист\w*\s+вид", r"смесь|смешанн"),
    "planed": (r"строган|шлифован", r"нешлифован|необработан"),
    "alcoholic": (r"спирт|алкогол|креп\w*\s+\d", r"безалкогольн"),
}

_COMPILED = {
    name: (re.compile(pos) if pos else None, re.compile(neg) if neg else None)
    for name, (pos, neg) in _ATTRIBUTES.items()
}


def attributes(text: str | None) -> dict[str, bool]:
    """Возвращает только те атрибуты, которые в тексте явно утверждаются."""
    clean = normalize(text)
    found: dict[str, bool] = {}
    for name, (pos, neg) in _COMPILED.items():
        if pos is not None and pos.search(clean):
            found[name] = True
        elif neg is not None and neg.search(clean):
            found[name] = False
    return found


def attribute_score(decl: dict[str, bool], reg: dict[str, bool]) -> float:
    """+1 за согласие, -1 за прямое противоречие. Отсутствие — нейтрально."""
    score = 0.0
    for name, decl_value in decl.items():
        if name not in reg:
            continue
        score += 1.0 if decl_value == reg[name] else -1.0
    return score


# ----------------------------------------------------------------------
# Числовые ограничения

_UNITS = {
    "см3": "volume_cm3",
    "куб.см": "volume_cm3",
    "cm3": "volume_cm3",
    "об.%": "abv",
    "об. %": "abv",
    "мас.%": "mass_pct",
    "мас. %": "mass_pct",
    "%": "pct",
    "мм": "mm",
    "квт": "kw",
    "кг": "kg",
    "л": "l",
    "мг": "mg",
}

_UNIT_ALT = "|".join(sorted((re.escape(u) for u in _UNITS), key=len, reverse=True))

# Единицы, по которым числовые ограничения реально различают коды.
#
# Замер на dev-наборе: с полным набором единиц числовые правила ухудшали
# MRR с 0.728 до 0.638. Причина — "кг", "мас.%" и "%" встречаются почти в
# каждой декларации как масса партии или чистота вещества, и формально
# удовлетворяют ограничениям вроде "в упаковках нетто-массой не более 1 кг"
# у совершенно посторонних товаров. Объём цилиндров, крепость и мощность
# такой омонимии не имеют: они появляются только там, где действительно
# задают код.
_DISCRIMINATIVE = {"volume_cm3", "abv", "kw"}

# "с рабочим объемом цилиндров двигателя более 1000 см3"
_CONSTRAINT = re.compile(
    r"(?P<op>не\s+более|не\s+менее|более|менее|свыше|выше|ниже|от|до)\s+"
    r"(?P<value>\d+(?:\.\d+)?)\s*(?P<unit>" + _UNIT_ALT + r")",
)

_VALUE = re.compile(r"(?P<value>\d+(?:\.\d+)?)\s*(?P<unit>" + _UNIT_ALT + r")")

_OPS = {
    "более": "gt", "свыше": "gt", "выше": "gt", "от": "ge",
    "менее": "lt", "ниже": "lt", "до": "le",
    "не более": "le", "не менее": "ge",
}


def constraints(text: str | None) -> list[tuple[str, str, float]]:
    """Ограничения вида (единица, оператор, значение) из текста номенклатуры."""
    clean = normalize(text)
    out: list[tuple[str, str, float]] = []
    for match in _CONSTRAINT.finditer(clean):
        unit = _UNITS[match.group("unit")]
        op = _OPS.get(match.group("op").strip())
        if op is None or unit not in _DISCRIMINATIVE:
            continue
        out.append((unit, op, float(match.group("value"))))
    return out


def values(text: str | None) -> dict[str, list[float]]:
    """Числовые характеристики товара из декларации."""
    clean = normalize(text)
    # Сначала вырезаем сами ограничения, чтобы не спутать их с фактами.
    clean = _CONSTRAINT.sub(" ", clean)
    out: dict[str, list[float]] = {}
    for match in _VALUE.finditer(clean):
        unit = _UNITS[match.group("unit")]
        if unit not in _DISCRIMINATIVE:
            continue
        out.setdefault(unit, []).append(float(match.group("value")))
    return out


def _satisfies(value: float, op: str, bound: float) -> bool:
    return {
        "gt": value > bound,
        "ge": value >= bound,
        "lt": value < bound,
        "le": value <= bound,
    }[op]


def constraint_score(
    decl_values: dict[str, list[float]],
    reg_constraints: list[tuple[str, str, float]],
) -> float:
    """+1 за выполненное ограничение, -1 за нарушенное, 0 если не проверить."""
    score = 0.0
    for unit, op, bound in reg_constraints:
        observed = decl_values.get(unit)
        if not observed:
            continue
        # Достаточно, чтобы ограничению удовлетворяло хотя бы одно значение:
        # в описании может быть несколько чисел в одних единицах.
        score += 1.0 if any(_satisfies(v, op, bound) for v in observed) else -1.0
    return score
