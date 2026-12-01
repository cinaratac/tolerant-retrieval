"""Trie (önek ağacı) tabanlı otomatik tamamlama.

Her düğüm, alt ağacındaki en yüksek ağırlığı (``best``) tutar. Top-k
tamamlama, bu değeri öncelik olarak kullanan bir **en-iyi-önce arama**
(best-first search, max-heap) ile yapılır: önek düğümüne inildikten sonra
yalnızca en umut verici dallar açılır. Böylece maliyet alt ağacın boyutuna
değil, k ve önek uzunluğuna bağlıdır -> milisaniye altı yanıt.
"""
from __future__ import annotations

import heapq
from itertools import count
from typing import Iterable


class _Node:
    __slots__ = ("children", "weight", "best", "word")

    def __init__(self) -> None:
        self.children: dict[str, _Node] = {}
        self.weight = 0       # bu düğümde biten kelimenin ağırlığı (0 = kelime yok)
        self.best = 0         # alt ağaçtaki en büyük ağırlık
        self.word: str | None = None


class Trie:
    def __init__(self, items: Iterable[tuple[str, int]] = ()):
        self.root = _Node()
        self.size = 0
        self.n_nodes = 1
        for word, weight in items:
            self.insert(word, weight)

    def insert(self, word: str, weight: int) -> None:
        if weight <= 0:
            raise ValueError("ağırlık pozitif olmalı")
        node = self.root
        node.best = max(node.best, weight)
        for ch in word:
            nxt = node.children.get(ch)
            if nxt is None:
                nxt = node.children[ch] = _Node()
                self.n_nodes += 1
            node = nxt
            if weight > node.best:
                node.best = weight
        if node.word is None:
            self.size += 1
        node.word = word
        node.weight = weight
        # Not: aynı kelime daha düşük ağırlıkla yeniden eklenirse 'best' değerleri
        # üst sınır olarak kalır; arama doğruluğu bozulmaz (yalnızca biraz yavaşlar).

    def _find(self, prefix: str) -> _Node | None:
        node = self.root
        for ch in prefix:
            node = node.children.get(ch)
            if node is None:
                return None
        return node

    def __contains__(self, word: str) -> bool:
        node = self._find(word)
        return node is not None and node.word is not None

    def complete(self, prefix: str, k: int = 10) -> list[tuple[str, int]]:
        """Öneki ``prefix`` olan en ağır k kelimeyi azalan ağırlıkla döndürür."""
        start = self._find(prefix)
        if start is None:
            return []
        tie = count()
        heap: list[tuple[int, int, bool, object]] = [(-start.best, next(tie), False, start)]
        out: list[tuple[str, int]] = []
        while heap and len(out) < k:
            neg, _, is_word, item = heapq.heappop(heap)
            if is_word:
                out.append((item, -neg))  # type: ignore[arg-type]
                continue
            node: _Node = item  # type: ignore[assignment]
            if node.word is not None:
                heapq.heappush(heap, (-node.weight, next(tie), True, node.word))
            for child in node.children.values():
                heapq.heappush(heap, (-child.best, next(tie), False, child))
        return out


def naive_complete(sorted_by_weight: list[tuple[str, int]], prefix: str, k: int = 10):
    """Referans: ağırlığa göre sıralı listeyi baştan tarar."""
    out = []
    for w, c in sorted_by_weight:
        if w.startswith(prefix):
            out.append((w, c))
            if len(out) == k:
                break
    return out
