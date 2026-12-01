"""Permuterm İndeksi.

Her terim ``$`` sonlandırıcısı eklenerek tüm dönüşümleriyle (rotation) saklanır:
``hello`` -> ``hello$, ello$h, llo$he, lo$hel, o$hell, $hello``.

Joker sorgu, ``*`` sona gelecek şekilde döndürülür ve sıralı anahtar
listesinde ikili arama (bisect) ile önek araması yapılır:

* ``X``      -> ``X$``          (tam eşleşme)
* ``X*``     -> ``$X*``
* ``*X``     -> ``X$*``
* ``*X*``    -> ``X*``
* ``X*Y``    -> ``Y$X*``
* ``X*Y*Z``  -> ``Z$X*`` + regex son filtresi (ortadaki ``Y`` için)

``?`` karakteri arama sırasında ``*`` gibi ele alınır, ardından regex ile
tek karakter koşulu doğrulanır.
"""
from __future__ import annotations

from bisect import bisect_left
from typing import Iterable, Sequence

from .text import wildcard_to_regex

END = "$"
_HIGH = "\U0010ffff"


class PermutermIndex:
    def __init__(self, terms: Iterable[str]):
        self.terms: list[str] = sorted(set(terms))
        pairs = []
        for tid, term in enumerate(self.terms):
            t = term + END
            for i in range(len(t)):
                pairs.append((t[i:] + t[:i], tid))
        pairs.sort()
        # Paralel diziler: bisect için anahtarlar, eşleşen terim kimlikleri.
        self.keys: list[str] = [k for k, _ in pairs]
        self.tids: list[int] = [t for _, t in pairs]

    def __len__(self) -> int:
        return len(self.terms)

    @property
    def n_rotations(self) -> int:
        return len(self.keys)

    def _prefix(self, prefix: str) -> set[int]:
        lo = bisect_left(self.keys, prefix)
        hi = bisect_left(self.keys, prefix + _HIGH, lo)
        return set(self.tids[lo:hi])

    @staticmethod
    def rotate_query(pattern: str) -> str:
        """Joker deseni permuterm arama anahtarına çevirir (son ``*`` atılır).

        Birden fazla joker varsa dış parça (``Z$X``) kullanılır; dış parça
        yalnızca ``$`` ise (ör. ``*X*``) en uzun iç parça (``X``) anahtar olur.
        Her iki durumda da kalan koşullar regex son filtresiyle doğrulanır.
        """
        q = pattern.replace("?", "*") + END
        first, last = q.find("*"), q.rfind("*")
        if first == -1:
            return q
        outer = q[last + 1:] + q[:first]
        inner = max(q[first + 1:last].split("*"), key=len) if last > first else ""
        return inner if len(inner) >= len(outer) else outer

    def lookup(self, pattern: str) -> list[str]:
        """Desene uyan sözlük terimlerini alfabetik sırada döndürür."""
        if "*" not in pattern and "?" not in pattern:
            key = pattern + END
            i = bisect_left(self.keys, key)
            return [pattern] if i < len(self.keys) and self.keys[i] == key else []
        tids = self._prefix(self.rotate_query(pattern))
        candidates: Sequence[str] = [self.terms[t] for t in sorted(tids)]
        # Tek '*' ve '?' içermeyen desenlerde rotasyon zaten kesin sonuç verir.
        if pattern.count("*") > 1 or "?" in pattern:
            rx = wildcard_to_regex(pattern)
            candidates = [t for t in candidates if rx.match(t)]
        return list(candidates)
