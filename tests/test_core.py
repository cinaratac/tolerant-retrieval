import random
import string

import pytest

from tolerant.corpus import Document
from tolerant.edit_distance import edit_distance, levenshtein, levenshtein_matrix
from tolerant.engine import TolerantSearchEngine, make_snippet
from tolerant.kgram import KGramIndex, kgrams, linear_scan
from tolerant.permuterm import PermutermIndex
from tolerant.soundex import soundex
from tolerant.text import ascii_fold, tokenize, tokenize_query, tr_lower
from tolerant.trie import Trie, naive_complete

TERMS = ["bilgi", "bilgisayar", "bilgisistemi", "bilginin", "sistem", "algoritma", "algoritmalar",
         "algoritmik", "hello", "help", "yellow", "a", "ab", "türkiye", "türkçe", "redmond", "retired"]


# ----------------------------------------------------------------- text
def test_turkish_lowercase():
    assert tr_lower("IŞIK İstanbul") == "ışık istanbul"
    assert tokenize("Koray_Aydın, İSTANBUL'da!") == ["koray", "aydın", "istanbul", "da"]
    assert tokenize_query("Bilgi* sist?m") == ["bilgi*", "sist?m"]
    assert ascii_fold("öğrenci şçı") == "ogrenci sci"


# ------------------------------------------------------- edit distance
@pytest.mark.parametrize("a,b,d", [("kitten", "sitting", 3), ("", "abc", 3), ("abc", "abc", 0),
                                   ("flaw", "lawn", 2), ("algoritma", "algortima", 2)])
def test_levenshtein(a, b, d):
    assert levenshtein(a, b) == d
    assert levenshtein_matrix(a, b)[-1][-1] == d


def test_damerau_and_turkish_weights():
    assert edit_distance("algoritma", "algortima", transpositions=True) == 1
    assert edit_distance("ogrenci", "öğrenci", turkish_weights=True) == 1.0
    assert edit_distance("sağlik", "sağlık", turkish_weights=True) == 0.5


def test_max_dist_early_exit():
    assert levenshtein("abcdefgh", "zzzzzzzz", max_dist=2) == 3
    assert levenshtein("abc", "abcdefgh", max_dist=2) == 3


def test_levenshtein_random_matches_matrix():
    rng = random.Random(0)
    for _ in range(200):
        a = "".join(rng.choices("abc", k=rng.randint(0, 7)))
        b = "".join(rng.choices("abc", k=rng.randint(0, 7)))
        assert levenshtein(a, b) == levenshtein_matrix(a, b)[-1][-1]


# ----------------------------------------------------- wildcard indexes
PATTERNS = ["bilgi*", "*sistem*", "bilgi*sistem*", "algoritm?", "*ma", "a*", "*", "h*lo",
            "türk*e", "re*d", "red*", "?", "b?lg*", "yok*", "bilgi"]


@pytest.mark.parametrize("pattern", PATTERNS)
def test_wildcard_backends_agree_with_scan(pattern):
    expected = linear_scan(sorted(set(TERMS)), pattern) if any(c in pattern for c in "*?") \
        else ([pattern] if pattern in TERMS else [])
    assert PermutermIndex(TERMS).lookup(pattern) == expected
    for k in (2, 3):
        assert KGramIndex(TERMS, k=k).lookup(pattern) == expected


def test_wildcard_random_fuzz():
    rng = random.Random(1)
    terms = ["".join(rng.choices("abcd", k=rng.randint(1, 6))) for _ in range(300)]
    pi, k2, k3 = PermutermIndex(terms), KGramIndex(terms, 2), KGramIndex(terms, 3)
    vocab = sorted(set(terms))
    for _ in range(300):
        pat = "".join(rng.choices("abcd*?", k=rng.randint(1, 5)))
        exp = linear_scan(vocab, pat) if any(c in pat for c in "*?") else ([pat] if pat in vocab else [])
        assert pi.lookup(pat) == exp, pat
        assert k2.lookup(pat) == exp, pat
        assert k3.lookup(pat) == exp, pat


def test_permuterm_rotations():
    pi = PermutermIndex(["hello"])
    assert pi.keys == sorted(["hello$", "ello$h", "llo$he", "lo$hel", "o$hell", "$hello"])
    assert PermutermIndex.rotate_query("X*Y") == "Y$X"
    assert PermutermIndex.rotate_query("*X") == "X$"
    assert PermutermIndex.rotate_query("X*") == "$X"


def test_kgrams_and_jaccard():
    assert kgrams("ay", 3) == ["$ay", "ay$"]
    idx = KGramIndex(TERMS, 3)
    cands = dict(idx.jaccard_candidates("algoritam", threshold=0.3))
    assert "algoritma" in cands


# ------------------------------------------------------------ soundex
def test_soundex():
    assert soundex("robert", turkish=False) == "R163"
    assert soundex("rupert", turkish=False) == "R163"
    assert soundex("tymczak", turkish=False) == "T522"
    assert soundex("şehir") == soundex("sehir")
    assert soundex("doğru") == soundex("doru")


# -------------------------------------------------------------- trie
def test_trie_topk_matches_naive():
    rng = random.Random(2)
    words = {"".join(rng.choices(string.ascii_lowercase[:5], k=rng.randint(1, 6))): rng.randint(1, 1000)
             for _ in range(2000)}
    trie = Trie(words.items())
    ranked = sorted(words.items(), key=lambda x: -x[1])
    for prefix in ["", "a", "ab", "abc", "e", "zz"]:
        got = trie.complete(prefix, 10)
        exp = naive_complete(ranked, prefix, 10)
        assert [c for _, c in got] == [c for _, c in exp]
        assert all(w.startswith(prefix) for w, _ in got)


# ------------------------------------------------------------- engine
DOCS = [
    Document(0, "ekonomi", "Merkez Bankası faiz kararını açıkladı. Faiz oranları sabit kaldı.", "ekonomi"),
    Document(1, "spor", "Galatasaray Fenerbahçe derbisinde futbolcular sahaya çıktı. Futbol heyecanı.", "spor"),
    Document(2, "teknoloji", "Yeni algoritma bilgisayar sistemlerini hızlandırıyor. Algoritma testleri.", "teknoloji"),
    Document(3, "ekonomi", "Faiz faiz faiz enflasyon ve merkez bankası bankası kararı", "ekonomi"),
    Document(4, "spor", "Futbol ligi başladı, futbolcular hazır. Galatasaray kazandı.", "spor"),
]


@pytest.fixture(scope="module")
def engine():
    return TolerantSearchEngine(DOCS, min_dict_count=1)


def test_engine_exact_search(engine):
    r = engine.search("faiz")
    assert {h.doc_id for h in r.hits} == {0, 3}
    assert r.did_you_mean is None


def test_engine_wildcard_search(engine):
    r = engine.search("futbol*")
    assert {h.doc_id for h in r.hits} == {1, 4}
    tok = r.tokens[0]
    assert tok.kind == "wildcard" and set(tok.terms) == {"futbol", "futbolcular"}


def test_engine_spelling(engine):
    r = engine.search("algortima")
    assert r.did_you_mean == "algoritma"
    assert r.hits and r.hits[0].doc_id == 2
    r2 = engine.search("algortima", auto_correct=False)
    assert r2.hits == []


def test_engine_autocomplete(engine):
    texts = [x["text"] for x in engine.autocomplete("gal")]
    assert texts[0] == "galatasaray"
    assert engine.autocomplete("merkez b")[0]["text"] == "merkez bankası"


def test_snippet_highlights():
    parts = make_snippet("a b c faiz d e", {"faiz"})
    assert ("faiz", True) in parts
    assert "".join(p for p, _ in parts).split() == "a b c faiz d e".split()
