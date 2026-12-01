"""Ters İndeks ve Okapi BM25 sıralaması.

Joker genişletmesi ve yazım düzeltmesi bir sorgu terimini birden fazla
sözlük terimine dönüştürebilir. Bu terimler bir **terim grubu** (eşanlamlı
operatörü, Lucene ``SynonymQuery`` mantığı) olarak puanlanır:

    tf_grup(d) = Σ tf(t, d)        df_grup = |∪ postings(t)|

Böylece ``bilgi*`` gibi yüzlerce terime açılan bir desen, skoru tek başına
şişirmez; grup tek bir sorgu terimi gibi davranır.
"""
from __future__ import annotations

import heapq
import math
from collections import Counter, defaultdict
from typing import Iterable, Sequence


class InvertedIndex:
    def __init__(self) -> None:
        self.postings: dict[str, dict[int, int]] = defaultdict(dict)
        self.doc_len: dict[int, int] = {}
        self.cf: Counter[str] = Counter()  # koleksiyon frekansı
        self.avgdl = 0.0

    @property
    def n_docs(self) -> int:
        return len(self.doc_len)

    def add(self, doc_id: int, tokens: Sequence[str]) -> None:
        self.doc_len[doc_id] = len(tokens)
        for term, tf in Counter(tokens).items():
            self.postings[term][doc_id] = tf
            self.cf[term] += tf

    def finalize(self) -> None:
        self.postings = dict(self.postings)  # type: ignore[assignment]
        self.avgdl = sum(self.doc_len.values()) / max(1, self.n_docs)

    def df(self, term: str) -> int:
        return len(self.postings.get(term, ()))

    def idf(self, df: int) -> float:
        # BM25 (Lucene) IDF: her zaman pozitif.
        n = self.n_docs
        return math.log(1 + (n - df + 0.5) / (df + 0.5))

    def search(
        self,
        groups: Iterable[Sequence[str]],
        top_k: int = 10,
        k1: float = 1.2,
        b: float = 0.75,
    ) -> list[tuple[int, float]]:
        """Her grup bir sorgu terimidir; grubun terimleri tf/df bakımından birleştirilir."""
        scores: dict[int, float] = defaultdict(float)
        for group in groups:
            tf_group: dict[int, int] = defaultdict(int)
            for term in group:
                for doc, tf in self.postings.get(term, {}).items():
                    tf_group[doc] += tf
            if not tf_group:
                continue
            idf = self.idf(len(tf_group))
            for doc, tf in tf_group.items():
                norm = k1 * (1 - b + b * self.doc_len[doc] / self.avgdl)
                scores[doc] += idf * tf * (k1 + 1) / (tf + norm)
        return heapq.nlargest(top_k, scores.items(), key=lambda x: x[1])
