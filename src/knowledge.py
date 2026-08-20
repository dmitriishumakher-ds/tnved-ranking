"""Разбор справочного дампа ТН ВЭД в иерархию код -> путь.

Формат дампа (блок "ИЕРАРХИЯ ТН ВЭД"):

    I | ЖИВЫЕ ЖИВОТНЫЕ; ПРОДУКТЫ ЖИВОТНОГО ПРОИСХОЖДЕНИЯ (01-05)
      01 | ЖИВЫЕ ЖИВОТНЫЕ
        0101 | Лошади, ослы, мулы и лошаки живые:
           | - лошади:
            0101210000 | - - чистопородные племенные [Лошади ... живые]

Уровень вложенности задаётся отступом. Узлы без кода (пустое поле слева от
"|") — это промежуточные "дефисные" уровни номенклатуры, они несут текст,
который относится ко всем потомкам, поэтому в путь их включаем.

Текст в квадратных скобках в конце строки — каноническое краткое наименование
кода. Оно самое ценное для сопоставления: это самодостаточная формулировка,
не требующая контекста родителя.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

# "  0101210000 | - - чистопородные племенные животные [Лошади ...]"
_LINE = re.compile(r"^(?P<indent>\s*)(?P<code>[0-9IVXL]*)\s*\|\s*(?P<text>.*)$")
_BRACKET = re.compile(r"\[(?P<name>[^\[\]]+)\]\s*$")
_DASHES = re.compile(r"^[\s\u2013\u2014-]+")


@dataclass
class Node:
    code: str
    text: str
    canonical: str
    depth: int
    parent: "Node | None" = None
    children: list["Node"] = field(default_factory=list)

    def path(self) -> list["Node"]:
        chain: list[Node] = []
        node: Node | None = self
        while node is not None:
            chain.append(node)
            node = node.parent
        return list(reversed(chain))


def _clean(text: str) -> tuple[str, str]:
    """Возвращает (текст без канонического имени, каноническое имя)."""
    canonical = ""
    match = _BRACKET.search(text)
    if match:
        canonical = match.group("name").strip()
        text = text[: match.start()]
    text = _DASHES.sub("", text).strip().rstrip(":").strip()
    return text, canonical


class TnvedTree:
    """Иерархия ТН ВЭД с доступом по коду и по префиксам кода."""

    def __init__(self) -> None:
        self.by_code: dict[str, Node] = {}
        self.roots: list[Node] = []

    @classmethod
    def from_dump(cls, path: str | Path) -> "TnvedTree":
        tree = cls()
        stack: list[Node] = []
        started = False

        with open(path, encoding="utf-8") as handle:
            for raw in handle:
                line = raw.rstrip("\n")
                if not started:
                    # Блоки РАЗДЕЛ/ИЕРАРХИЯ повторяются; ждём первую строку с "|".
                    if "|" not in line:
                        continue
                    started = True
                if "|" not in line:
                    continue
                match = _LINE.match(line)
                if not match:
                    continue

                depth = len(match.group("indent"))
                code = match.group("code").strip()
                text, canonical = _clean(match.group("text"))
                if not text and not canonical and not code:
                    continue

                while stack and stack[-1].depth >= depth:
                    stack.pop()
                parent = stack[-1] if stack else None

                node = Node(
                    code=code, text=text, canonical=canonical, depth=depth, parent=parent
                )
                if parent is not None:
                    parent.children.append(node)
                else:
                    tree.roots.append(node)
                stack.append(node)

                # Римские цифры разделов не индексируем как коды товаров.
                if code and code.isdigit():
                    tree.by_code.setdefault(code, node)

        return tree

    # ------------------------------------------------------------------
    # Доступ

    def lookup(self, code: str) -> Node | None:
        """Точное совпадение, иначе самый длинный префикс кода."""
        node = self.by_code.get(code)
        if node is not None:
            return node
        for length in range(len(code) - 1, 1, -1):
            node = self.by_code.get(code[:length])
            if node is not None:
                return node
        return None

    def path_texts(self, code: str) -> list[str]:
        """Тексты всех предков кода, от раздела к листу, без дублей."""
        node = self.lookup(code)
        if node is None:
            return []
        out: list[str] = []
        for item in node.path():
            for chunk in (item.text, item.canonical):
                chunk = chunk.strip()
                if chunk and chunk not in out:
                    out.append(chunk)
        return out

    def canonical_name(self, code: str) -> str:
        node = self.lookup(code)
        if node is None:
            return ""
        # Ближайшее непустое каноническое имя вверх по цепочке.
        for item in reversed(node.path()):
            if item.canonical:
                return item.canonical
        return node.text

    def chapter_title(self, code: str) -> str:
        node = self.by_code.get(code[:2])
        return node.text if node else ""

    def heading_title(self, code: str) -> str:
        node = self.by_code.get(code[:4])
        return node.text if node else ""
