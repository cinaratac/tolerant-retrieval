"""Düzenleme mesafesi (Edit Distance) — dinamik programlama.

* ``levenshtein``: klasik ekleme/silme/değiştirme mesafesi (birim maliyet).
* ``edit_distance``: genelleştirilmiş sürüm; isteğe bağlı olarak
  - yer değiştirme (transposition, Damerau / OSA) desteği,
  - Türkçe karakter çiftleri (ı/i, ş/s, ğ/g, ü/u, ö/o, ç/c) için düşük
    değiştirme maliyeti,
  - ``max_dist`` ile erken çıkış (satır minimumu eşiği aşarsa hesaplamayı keser).
"""
from __future__ import annotations

# Türkçe klavyede/yazımda sık karıştırılan harf çiftleri.
TURKISH_PAIRS = frozenset(
    {("ı", "i"), ("i", "ı"), ("ş", "s"), ("s", "ş"), ("ğ", "g"), ("g", "ğ"),
     ("ü", "u"), ("u", "ü"), ("ö", "o"), ("o", "ö"), ("ç", "c"), ("c", "ç")}
)
TURKISH_SUB_COST = 0.5


def levenshtein_matrix(a: str, b: str) -> list[list[int]]:
    """Tam DP tablosunu döndürür (rapor/görselleştirme amaçlı)."""
    m, n = len(a), len(b)
    d = [[0] * (n + 1) for _ in range(m + 1)]
    for i in range(m + 1):
        d[i][0] = i
    for j in range(n + 1):
        d[0][j] = j
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            cost = 0 if a[i - 1] == b[j - 1] else 1
            d[i][j] = min(d[i - 1][j] + 1,        # silme
                          d[i][j - 1] + 1,        # ekleme
                          d[i - 1][j - 1] + cost)  # değiştirme / eşleşme
    return d


def levenshtein(a: str, b: str, max_dist: int | None = None) -> int:
    """Birim maliyetli Levenshtein mesafesi; O(|a|·|b|) zaman, O(|b|) bellek."""
    return int(edit_distance(a, b, max_dist=max_dist))


def edit_distance(
    a: str,
    b: str,
    *,
    transpositions: bool = False,
    turkish_weights: bool = False,
    max_dist: float | None = None,
) -> float:
    """Genelleştirilmiş düzenleme mesafesi.

    ``max_dist`` verilirse ve mesafe bu değeri kesin olarak aşıyorsa
    ``max_dist + 1`` döner (aday elemede hız kazancı sağlar).
    """
    if a == b:
        return 0
    if max_dist is not None and abs(len(a) - len(b)) > max_dist:
        return max_dist + 1
    m, n = len(a), len(b)
    if m == 0:
        return n
    if n == 0:
        return m

    prev2: list[float] | None = None
    prev = [float(j) for j in range(n + 1)]
    for i in range(1, m + 1):
        cur = [float(i)] + [0.0] * n
        ca = a[i - 1]
        row_min = cur[0]
        for j in range(1, n + 1):
            cb = b[j - 1]
            if ca == cb:
                sub = 0.0
            elif turkish_weights and (ca, cb) in TURKISH_PAIRS:
                sub = TURKISH_SUB_COST
            else:
                sub = 1.0
            best = min(prev[j] + 1.0, cur[j - 1] + 1.0, prev[j - 1] + sub)
            if (transpositions and prev2 is not None and i > 1 and j > 1
                    and ca == b[j - 2] and a[i - 2] == cb):
                best = min(best, prev2[j - 2] + 1.0)
            cur[j] = best
            if best < row_min:
                row_min = best
        if max_dist is not None and row_min > max_dist:
            return max_dist + 1
        prev2, prev = prev, cur
    result = prev[n]
    return int(result) if result.is_integer() else result
