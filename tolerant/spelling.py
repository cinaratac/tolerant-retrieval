"""'Bunu mu demek istediniz?' yazım düzeltme motoru.

Aday üretimi (birleşim):
1. k-Gram (k=3) Jaccard katsayısı >= eşik olan terimler,
2. Aynı Soundex kodunu taşıyan terimler (Türkçe uyarlamalı),
3. ASCII-katlama eşleşmeleri ("ogrenci" -> "öğrenci").

Puanlama (gürültülü kanal modelinin basitleştirilmiş log-uzayı hali):

    skor(w) = log P(w) - λ · mesafe(q, w) + μ · log(1 + bigram(önceki, w))

* P(w): terimin koleksiyon frekansından gelen dil modeli olasılığı,
* mesafe: (isteğe bağlı Türkçe ağırlıklı / Damerau) düzenleme mesafesi,
* bigram: bir önceki sorgu kelimesiyle birlikte geçme sayısı (bağlam).
"""
from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Mapping, Sequence

from .edit_distance import edit_distance
from .kgram import KGramIndex
from .soundex import PhoneticIndex
from .text import ascii_fold


@dataclass
class SpellConfig:
    max_dist: float = 2.0
    jaccard_threshold: float = 0.25
    dist_weight: float = 4.0          # λ
    context_weight: float = 1.0       # μ
    min_count: int = 2                # bu frekansın altı "bilinmeyen" sayılır
    transpositions: bool = True       # Damerau (yer değiştirme = 1 işlem)
    turkish_weights: bool = True      # ı/i, ş/s ... değişimi 0.5 maliyet
    use_soundex: bool = True
    use_folding: bool = True
    use_context: bool = True
    # "Baskın varyant" kuralı: derlemde birkaç kez yanlış yazılmış "karari",
    # aynı ASCII karşılığa sahip "kararı" en az bu kat daha sık ise hata sayılır.
    dominance_ratio: float = 20.0
    dominance_max_freq: int = 50


@dataclass
class Suggestion:
    term: str
    score: float
    distance: float
    freq: int
    sources: list[str] = field(default_factory=list)


class SpellCorrector:
    def __init__(
        self,
        freqs: Mapping[str, int],
        kgram: KGramIndex,
        phonetic: PhoneticIndex | None = None,
        bigrams: Mapping[str, Mapping[str, int]] | None = None,
        config: SpellConfig | None = None,
    ):
        self.freqs = freqs
        self.kgram = kgram
        self.phonetic = phonetic
        self.bigrams = bigrams or {}
        self.config = config or SpellConfig()
        self.total = sum(freqs.values())
        folded: dict[str, list[str]] = defaultdict(list)
        for term in kgram.terms:
            folded[ascii_fold(term)].append(term)
        self.folded = dict(folded)

    def is_dominated(self, term: str) -> bool:
        """Terim, Türkçe karakterli çok daha sık bir varyantın hatalı yazımı mı?"""
        c = self.config
        if not c.use_folding:
            return False
        f = self.freqs.get(term, 0)
        if f >= c.dominance_max_freq:
            return False
        return any(other != term and self.freqs.get(other, 0) >= c.dominance_ratio * max(f, 1)
                   for other in self.folded.get(ascii_fold(term), ()))

    def is_known(self, term: str) -> bool:
        return self.freqs.get(term, 0) >= self.config.min_count and not self.is_dominated(term)

    def candidates(self, term: str) -> dict[str, list[str]]:
        c = self.config
        out: dict[str, list[str]] = defaultdict(list)
        for cand, _ in self.kgram.jaccard_candidates(term, c.jaccard_threshold):
            out[cand].append("kgram")
        if c.use_soundex and self.phonetic is not None:
            for cand in self.phonetic.lookup(term):
                out[cand].append("soundex")
        if c.use_folding:
            for cand in self.folded.get(ascii_fold(term), ()):
                out[cand].append("ascii")
        return out

    def suggest(self, term: str, k: int = 5, prev: str | None = None) -> list[Suggestion]:
        c = self.config
        results = []
        for cand, sources in self.candidates(term).items():
            if cand == term:
                continue
            dist = edit_distance(term, cand, transpositions=c.transpositions,
                                 turkish_weights=c.turkish_weights, max_dist=c.max_dist)
            if dist > c.max_dist:
                continue
            freq = self.freqs.get(cand, 0)
            if freq < c.min_count or self.is_dominated(cand):
                continue
            score = math.log(freq / self.total) - c.dist_weight * dist
            if c.use_context and prev:
                score += c.context_weight * math.log1p(self.bigrams.get(prev, {}).get(cand, 0))
            results.append(Suggestion(cand, score, dist, freq, sources))
        results.sort(key=lambda s: -s.score)
        return results[:k]

    def correct_tokens(self, tokens: Sequence[str]) -> tuple[list[str], list[int]]:
        """Bilinmeyen terimleri düzeltir. (düzeltilmiş tokenler, değişen indeksler)."""
        out = list(tokens)
        changed = []
        for i, tok in enumerate(tokens):
            if self.is_known(tok) or not tok.isalpha():
                continue
            prev = out[i - 1] if i > 0 else None
            sugg = self.suggest(tok, k=1, prev=prev)
            if sugg:
                out[i] = sugg[0].term
                changed.append(i)
        return out, changed
