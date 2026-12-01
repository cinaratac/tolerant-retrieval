"""k-Gram İndeksi (k = 2, 3, ...).

Her terim ``$`` ile sınırlanır (``$kitap$``) ve k-gramlarına ayrılır
(k=3: ``$ki, kit, ita, tap, ap$``). Her k-gram için o k-gramı içeren
terimlerin sıralı kimlik listesi tutulur.

Kullanım alanları:
1. Joker sorgu: desen parçalarının k-gramlarının listeleri kesiştirilir,
   ardından yanlış pozitifler regex son filtresiyle elenir
   (ör. ``red*`` -> ``$re AND red`` kesişimi ``retired`` terimini de getirir).
2. Yazım düzeltme: sorgu terimiyle ortak k-gram sayısından Jaccard katsayısı
   hesaplanır ve eşik üstündeki terimler aday olur.
"""
from __future__ import annotations

import re
from collections import defaultdict
from typing import Iterable

from .text import wildcard_to_regex

BOUNDARY = "$"


def kgrams(term: str, k: int) -> list[str]:
    """Sınırlandırılmış terimin k-gramlarını (tekrarsız, sıralı) döndürür."""
    t = BOUNDARY + term + BOUNDARY
    if len(t) <= k:
        return [t]
    return sorted({t[i:i + k] for i in range(len(t) - k + 1)})


class KGramIndex:
    def __init__(self, terms: Iterable[str], k: int = 3):
        if k < 2:
            raise ValueError("k en az 2 olmalı")
        self.k = k
        self.terms: list[str] = sorted(set(terms))
        index: dict[str, list[int]] = defaultdict(list)
        self.gram_counts: list[int] = []
        for tid, term in enumerate(self.terms):
            grams = kgrams(term, k)
            self.gram_counts.append(len(grams))
            for g in grams:
                index[g].append(tid)  # tid artan sırada eklenir -> liste sıralı
        self.index: dict[str, list[int]] = dict(index)

    def __len__(self) -> int:
        return len(self.terms)

    @property
    def n_postings(self) -> int:
        return sum(len(v) for v in self.index.values())

    # ------------------------------------------------------------------ joker
    def _pattern_grams(self, pattern: str) -> list[str]:
        padded = BOUNDARY + pattern + BOUNDARY
        grams: set[str] = set()
        for piece in re.split(r"[*?]", padded):
            for i in range(len(piece) - self.k + 1):
                grams.add(piece[i:i + self.k])
        return sorted(grams)

    def lookup(self, pattern: str) -> list[str]:
        """Desene uyan terimleri alfabetik sırada döndürür."""
        grams = self._pattern_grams(pattern)
        if not grams:
            # Desen k-gram üretmeyecek kadar kısa (ör. k=3 için "a*"): tam tarama.
            candidates = range(len(self.terms))
        else:
            lists = []
            for g in grams:
                lst = self.index.get(g)
                if not lst:
                    return []
                lists.append(lst)
            lists.sort(key=len)
            acc = set(lists[0])
            for lst in lists[1:]:
                acc.intersection_update(lst)
                if not acc:
                    return []
            candidates = sorted(acc)
        rx = wildcard_to_regex(pattern)
        return [self.terms[t] for t in candidates if rx.match(self.terms[t])]

    # ------------------------------------------------------- yazım düzeltme
    def jaccard_candidates(
        self, term: str, threshold: float = 0.3, max_len_diff: int | None = 3
    ) -> list[tuple[str, float]]:
        """Jaccard(kgram(term), kgram(aday)) >= threshold olan adaylar (azalan)."""
        grams = kgrams(term, self.k)
        overlap: dict[int, int] = defaultdict(int)
        for g in grams:
            for tid in self.index.get(g, ()):
                overlap[tid] += 1
        n = len(grams)
        out = []
        for tid, common in overlap.items():
            cand = self.terms[tid]
            if max_len_diff is not None and abs(len(cand) - len(term)) > max_len_diff:
                continue
            jac = common / (n + self.gram_counts[tid] - common)
            if jac >= threshold:
                out.append((cand, jac))
        out.sort(key=lambda x: -x[1])
        return out


def linear_scan(terms: list[str], pattern: str) -> list[str]:
    """Referans (baseline): tüm sözlüğü regex ile tarar."""
    rx = wildcard_to_regex(pattern)
    return [t for t in terms if rx.match(t)]
