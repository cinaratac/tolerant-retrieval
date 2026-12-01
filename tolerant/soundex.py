"""Soundex fonetik kodlaması (klasik + Türkçe uyarlaması).

Klasik Soundex (Russell, 1918):
1. İlk harf korunur.
2. Diğer harfler rakamlara çevrilir:
   b f p v -> 1 · c g j k q s x z -> 2 · d t -> 3 · l -> 4 · m n -> 5 · r -> 6
   ünlüler, h, w, y -> 0 (atlanır)
3. Ardışık aynı rakamlar teke indirilir, sıfırlar atılır, 4 karaktere tamamlanır.

Türkçe uyarlaması:
* ç, ş -> 2 (c, s ile aynı grup), ğ -> 0 (çoğunlukla sessiz/uzatma),
  ı, ö, ü -> 0 (ünlü).
* İlk harf ASCII'ye katlanır (ş -> s, ç -> c, ö -> o ...), böylece Türkçe
  karakter kullanılmadan yazılmış "sehir" ile "şehir" aynı kodu alır.
"""
from __future__ import annotations

from collections import defaultdict
from typing import Iterable

from .text import ascii_fold

_GROUPS = {
    "1": "bfpv",
    "2": "cgjkqsxzçş",
    "3": "dt",
    "4": "l",
    "5": "mn",
    "6": "r",
}
_CODE = {ch: d for d, letters in _GROUPS.items() for ch in letters}
_SEPARATORS_CLASSIC = set("hw")  # Klasik kuralda h/w aynı kodları ayırmaz.


def soundex(word: str, turkish: bool = True, length: int = 4) -> str:
    if not word:
        return ""
    w = word.lower()
    first = ascii_fold(w[0]) if turkish else w[0]
    code = _CODE.get(w[0], "0")
    digits = []
    last = code
    for ch in w[1:]:
        if turkish and ch == "ğ":
            continue  # yumuşak g: sessiz, ayırıcı da değil
        d = _CODE.get(ch, "0")
        if ch in _SEPARATORS_CLASSIC:
            continue
        if d != "0" and d != last:
            digits.append(d)
        last = d
    return (first.upper() + "".join(digits) + "0" * length)[:length]


class PhoneticIndex:
    """Soundex kodu -> terim listesi."""

    def __init__(self, terms: Iterable[str], turkish: bool = True):
        self.turkish = turkish
        index: dict[str, list[str]] = defaultdict(list)
        for t in terms:
            if t.isalpha():
                index[soundex(t, turkish)].append(t)
        self.index = dict(index)

    def lookup(self, term: str) -> list[str]:
        return self.index.get(soundex(term, self.turkish), [])
