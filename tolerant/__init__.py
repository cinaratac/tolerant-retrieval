"""Tolerant Retrieval: joker sorgu, yazım düzeltme ve otomatik tamamlama
destekli hata toleranslı arama motoru kütüphanesi."""
from .edit_distance import edit_distance, levenshtein, levenshtein_matrix
from .kgram import KGramIndex, kgrams
from .permuterm import PermutermIndex
from .soundex import PhoneticIndex, soundex
from .spelling import SpellConfig, SpellCorrector
from .trie import Trie

__all__ = [
    "edit_distance", "levenshtein", "levenshtein_matrix", "KGramIndex", "kgrams",
    "PermutermIndex", "PhoneticIndex", "soundex", "SpellConfig", "SpellCorrector", "Trie",
]
