"""Hata toleranslı arama motoru: tüm bileşenleri bir araya getirir.

Sorgu işleme hattı:
    sorgu -> tokenize_query
          -> her token için:
               joker ise  -> Permuterm / k-Gram ile terim genişletme
               bilinmiyorsa -> yazım düzeltme ("Bunu mu demek istediniz?")
               değilse    -> olduğu gibi
          -> terim grupları üzerinde BM25
          -> dinamik, vurgulu snippet üretimi
"""
from __future__ import annotations

import pickle
import time
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Sequence

from .corpus import Document
from .inverted_index import InvertedIndex
from .kgram import KGramIndex, linear_scan
from .permuterm import PermutermIndex
from .soundex import PhoneticIndex
from .spelling import SpellConfig, SpellCorrector
from .text import STOPWORDS, is_wildcard, tokenize, tokenize_query
from .trie import Trie

WILDCARD_BACKENDS = ("permuterm", "kgram2", "kgram3", "scan")
MAX_EXPANSION = 300  # Bir joker en fazla bu kadar terime açılır (en sık olanlar).


@dataclass
class TokenInfo:
    token: str
    kind: str  # exact | wildcard | corrected | unknown | stopword
    terms: list[str] = field(default_factory=list)
    n_matches: int = 0
    suggestions: list[str] = field(default_factory=list)


@dataclass
class Hit:
    doc_id: int
    score: float
    title: str
    category: str
    snippet: list[tuple[str, bool]]  # (metin parçası, vurgulu mu)


@dataclass
class SearchResponse:
    query: str
    tokens: list[TokenInfo]
    hits: list[Hit]
    total_hits: int
    did_you_mean: str | None
    corrected_used: bool
    timings_ms: dict[str, float]

    def to_dict(self) -> dict:
        return asdict(self)


class TolerantSearchEngine:
    def __init__(self, docs: Sequence[Document], spell_config: SpellConfig | None = None,
                 min_dict_count: int = 2, verbose: bool = False):
        t0 = time.perf_counter()
        self.docs = {d.doc_id: d for d in docs}
        self.index = InvertedIndex()
        bigram_counts: Counter[tuple[str, str]] = Counter()
        for d in docs:
            toks = tokenize(d.text)
            self.index.add(d.doc_id, toks)
            bigram_counts.update(zip(toks, toks[1:]))
        self.index.finalize()
        self.cf = self.index.cf
        vocab = list(self.cf)
        # Yazım düzeltme ve otomatik tamamlama sözlüğü: tek seferlik (hapax) terimler
        # çoğunlukla derlemdeki yazım hatalarıdır, öneri olarak sunulmaz.
        dict_terms = [t for t, c in self.cf.items() if c >= min_dict_count]

        self.bigrams: dict[str, dict[str, int]] = defaultdict(dict)
        for (a, b), c in bigram_counts.items():
            if c >= 2:
                self.bigrams[a][b] = c
        self.bigrams = dict(self.bigrams)
        del bigram_counts
        t1 = time.perf_counter()

        self.permuterm = PermutermIndex(vocab)
        self.kgram2 = KGramIndex(vocab, k=2)
        self.kgram3 = KGramIndex(vocab, k=3)
        t2 = time.perf_counter()

        self.spell_kgram = KGramIndex(dict_terms, k=3)
        self.phonetic = PhoneticIndex(dict_terms, turkish=True)
        self.speller = SpellCorrector(self.cf, self.spell_kgram, self.phonetic,
                                      self.bigrams, spell_config or SpellConfig(min_count=min_dict_count))
        self.trie = Trie((t, self.cf[t]) for t in dict_terms if not self.speller.is_dominated(t))
        t3 = time.perf_counter()
        self.build_times = {"inverted_index_s": t1 - t0, "wildcard_indexes_s": t2 - t1,
                            "spell_and_trie_s": t3 - t2}
        if verbose:
            print(f"{len(docs)} doküman, {len(vocab)} terim, {len(dict_terms)} sözlük terimi; "
                  f"inşa süreleri: {self.build_times}")

    # ------------------------------------------------------------ kalıcılık
    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(self, f, protocol=pickle.HIGHEST_PROTOCOL)

    @staticmethod
    def load(path: str | Path) -> "TolerantSearchEngine":
        with open(path, "rb") as f:
            return pickle.load(f)

    # ------------------------------------------------------------------ joker
    def wildcard(self, pattern: str, backend: str = "permuterm") -> list[str]:
        if backend == "permuterm":
            return self.permuterm.lookup(pattern)
        if backend == "kgram2":
            return self.kgram2.lookup(pattern)
        if backend == "kgram3":
            return self.kgram3.lookup(pattern)
        if backend == "scan":
            return linear_scan(self.permuterm.terms, pattern)
        raise ValueError(f"bilinmeyen joker altyapısı: {backend}")

    # ----------------------------------------------------- otomatik tamamlama
    def autocomplete(self, query: str, k: int = 10) -> list[dict]:
        """Son kelimeyi tamamlar; önceki kelimeyle birlikte geçen (bigram)
        tamamlamalar öne alınır. Tam sorgu metinleri döndürür."""
        stripped = query.rstrip()
        toks = tokenize_query(query)
        if not toks or query != stripped or is_wildcard(toks[-1]):
            # Boşlukla biten sorguda sonraki kelimeyi bigram'lardan öner.
            if toks and query != stripped and toks[-1] in self.bigrams:
                nxt = sorted(self.bigrams[toks[-1]].items(), key=lambda x: -x[1])[:k]
                head = " ".join(toks)
                return [{"text": f"{head} {w}", "completion": w, "score": c, "source": "bigram"}
                        for w, c in nxt]
            return []
        prefix, prev = toks[-1], (toks[-2] if len(toks) > 1 else None)
        head = " ".join(toks[:-1])
        seen: set[str] = set()
        out: list[dict] = []
        if prev and prev in self.bigrams:
            ctx = [(w, c) for w, c in self.bigrams[prev].items() if w.startswith(prefix)]
            ctx.sort(key=lambda x: -x[1])
            for w, c in ctx[: k // 2]:
                seen.add(w)
                out.append({"completion": w, "score": c, "source": "bigram"})
        for w, c in self.trie.complete(prefix, k):
            if len(out) >= k:
                break
            if w not in seen:
                out.append({"completion": w, "score": c, "source": "trie"})
        for item in out:
            item["text"] = f"{head} {item['completion']}".strip()
        return out

    # ------------------------------------------------------------------ arama
    def analyze(self, query: str, backend: str = "permuterm",
                auto_correct: bool = True) -> tuple[list[TokenInfo], list[list[str]], str | None]:
        tokens = tokenize_query(query)
        infos: list[TokenInfo] = []
        corrected_tokens = list(tokens)
        any_correction = False
        for i, tok in enumerate(tokens):
            if is_wildcard(tok):
                terms = self.wildcard(tok, backend)
                terms_sorted = sorted(terms, key=lambda t: -self.cf[t])
                infos.append(TokenInfo(tok, "wildcard", terms_sorted[:MAX_EXPANSION], len(terms)))
            elif tok in STOPWORDS:
                infos.append(TokenInfo(tok, "stopword", [tok], self.index.df(tok)))
            elif self.speller.is_known(tok) or not tok.isalpha():
                infos.append(TokenInfo(tok, "exact", [tok], self.index.df(tok)))
            else:
                prev = corrected_tokens[i - 1] if i > 0 else None
                sugg = self.speller.suggest(tok, k=5, prev=prev)
                if sugg:
                    any_correction = True
                    corrected_tokens[i] = sugg[0].term
                    terms = [sugg[0].term] if auto_correct else [tok]
                    infos.append(TokenInfo(tok, "corrected", terms, self.index.df(terms[0]),
                                           [s.term for s in sugg]))
                else:
                    infos.append(TokenInfo(tok, "unknown", [tok], self.index.df(tok)))
        did_you_mean = " ".join(corrected_tokens) if any_correction else None
        groups = [ti.terms for ti in infos if ti.kind != "stopword" and ti.terms]
        if not groups:  # yalnızca durak kelimelerden oluşan sorgu
            groups = [ti.terms for ti in infos if ti.terms]
        return infos, groups, did_you_mean

    def search(self, query: str, top_k: int = 10, backend: str = "permuterm",
               auto_correct: bool = True, k1: float = 1.2, b: float = 0.75) -> SearchResponse:
        t0 = time.perf_counter()
        infos, groups, did_you_mean = self.analyze(query, backend, auto_correct)
        t1 = time.perf_counter()
        ranked = self.index.search(groups, top_k=max(top_k, 1000), k1=k1, b=b)
        t2 = time.perf_counter()
        highlight = {t for g in groups for t in g}
        hits = []
        for doc_id, score in ranked[:top_k]:
            d = self.docs[doc_id]
            hits.append(Hit(doc_id, round(score, 4), d.title, d.category,
                            make_snippet(d.text, highlight)))
        t3 = time.perf_counter()
        return SearchResponse(
            query=query, tokens=infos, hits=hits, total_hits=len(ranked),
            did_you_mean=did_you_mean, corrected_used=bool(did_you_mean and auto_correct),
            timings_ms={"analyze": (t1 - t0) * 1e3, "rank": (t2 - t1) * 1e3,
                        "snippet": (t3 - t2) * 1e3, "total": (t3 - t0) * 1e3},
        )

    def stats(self) -> dict:
        return {
            "documents": self.index.n_docs,
            "vocabulary": len(self.permuterm.terms),
            "dictionary": len(self.spell_kgram.terms),
            "permuterm_rotations": self.permuterm.n_rotations,
            "kgram2_grams": len(self.kgram2.index),
            "kgram3_grams": len(self.kgram3.index),
            "trie_nodes": self.trie.n_nodes,
            "avg_doc_len": round(self.index.avgdl, 1),
            "build_times_s": {k: round(v, 2) for k, v in self.build_times.items()},
        }


def make_snippet(text: str, terms: set[str], window: int = 30) -> list[tuple[str, bool]]:
    """Dinamik snippet: eşleşen terimleri en yoğun içeren ``window`` kelimelik
    pencereyi seçer (kayan pencere, O(n)) ve eşleşmeleri işaretler."""
    words = text.split()
    if not words:
        return []
    marks = []
    for w in words:
        toks = tokenize(w)
        marks.append(bool(toks) and any(t in terms for t in toks))
    if len(words) <= window:
        start = 0
    else:
        cur = sum(marks[:window])
        best, start = cur, 0
        for i in range(window, len(words)):
            cur += marks[i] - marks[i - window]
            if cur > best:
                best, start = cur, i - window + 1
    end = min(len(words), start + window)
    parts: list[tuple[str, bool]] = []
    if start > 0:
        parts.append(("… ", False))
    buf: list[str] = []
    for w, m in zip(words[start:end], marks[start:end]):
        if m:
            if buf:
                parts.append((" ".join(buf) + " ", False))
                buf = []
            parts.append((w, True))
            parts.append((" ", False))
        else:
            buf.append(w)
    if buf:
        parts.append((" ".join(buf), False))
    if end < len(words):
        parts.append((" …", False))
    return parts
