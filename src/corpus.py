"""Построение текстовых представлений документов и запросов.

Ключевое решение — что класть в текст регуляции и с каким весом.

Поле `notes` из regulations.jsonl НЕ используется. Обоснование в данных:
на 360 регуляций там всего 93 уникальных значения, все обрезаны ровно на
1000 символов, и они не соответствуют своим кодам (у регуляции с кодом
8407 34 в notes лежат примечания к позициям 8471, 8482, 8415). Это
примечания уровня группы, приклеенные к записям без выравнивания. Для
различения кодов внутри одной группы они бесполезны, а как источник
случайных совпадений — вредны: 12 регуляций группы 84 получили бы общий
блок текста и стали бы неразличимы для лексического поиска.

Вместо notes контекст берётся из справочника ТН ВЭД: полный путь кода от
раздела к листу. Этот текст выровнен по коду по построению.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from .knowledge import TnvedTree


@dataclass
class Regulation:
    regulation_id: str
    code: str
    # Ядро: то, что описывает именно этот код.
    core: str
    # Контекст: путь по номенклатуре, повторяет формулировки родителей.
    context: str

    @property
    def chapter(self) -> str:
        return self.code[:2]

    @property
    def heading(self) -> str:
        return self.code[:4]

    @property
    def subheading(self) -> str:
        return self.code[:6]

    def text(self, context_weight: int = 1) -> str:
        return " ".join([self.core] + [self.context] * context_weight)


@dataclass
class Declaration:
    declaration_id: str
    goods: str
    extension: str
    direction: str
    country: str

    def text(self) -> str:
        return f"{self.goods} {self.extension}"


def load_regulations(path: str | Path, tree: TnvedTree) -> list[Regulation]:
    out: list[Regulation] = []
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            code = row["code"]

            canonical = tree.canonical_name(code)
            explanation = (row.get("explanation") or "")[:400]
            # Каноническое имя дублируем: это самая точная и компактная
            # формулировка кода, она должна весить больше служебного текста.
            core_parts = [canonical, canonical, row["description"], explanation]

            path_texts = tree.path_texts(code)
            # Раздел (первый элемент) — слишком общий, даёт ложные совпадения
            # между несвязанными товарами одного раздела.
            context = " ".join(path_texts[1:]) if len(path_texts) > 1 else ""

            out.append(
                Regulation(
                    regulation_id=row["regulation_id"],
                    code=code,
                    core=" ".join(p for p in core_parts if p),
                    context=context,
                )
            )
    return out


def load_declarations(path: str | Path) -> list[Declaration]:
    out: list[Declaration] = []
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            out.append(
                Declaration(
                    declaration_id=row["declaration_id"],
                    goods=row.get("G31_1") or "",
                    extension=row.get("desc_extention") or "",
                    direction=row.get("G011") or "",
                    country=row.get("G34") or "",
                )
            )
    return out
