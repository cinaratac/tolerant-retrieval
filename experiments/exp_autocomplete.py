"""Deney 3 — Trie tabanlı otomatik tamamlamanın gecikmesi.

Kullanıcı yazarken her tuş vuruşunda öneri istenir. Test sorguları, sözlük
terimlerinden frekansa orantılı örneklenip 1–6 harflik öneklere bölünür
(gerçek yazma davranışını taklit eder). Karşılaştırma:
* Trie + en-iyi-önce arama (top-10),
* Naif yöntem: frekansa göre sıralı sözlüğü baştan tarama,
* Uçtan uca engine.autocomplete (bigram bağlamı dahil, 2 kelimelik girdiler).
"""
from __future__ import annotations

import gc
import random
import statistics
import time
import tracemalloc

from common import RESULTS, percentile, plt, save_json

from build_index import get_engine
from tolerant.trie import Trie, naive_complete


def lat(fn, *args, repeat=3):
    best = float("inf")
    for _ in range(repeat):
        t = time.perf_counter()
        fn(*args)
        best = min(best, time.perf_counter() - t)
    return best * 1e3


def main(n: int = 2000, seed: int = 7):
    rng = random.Random(seed)
    eng = get_engine()
    words = [(w, c) for w, c in eng.cf.items() if eng.speller.is_known(w)]
    ranked = sorted(words, key=lambda x: -x[1])

    gc.collect()
    tracemalloc.start()
    t = time.perf_counter()
    trie = Trie(words)
    build_s = time.perf_counter() - t
    trie_bytes, _ = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    population, weights = zip(*words)
    sampled = rng.choices(population, weights=weights, k=n)
    prefixes = [w[:rng.randint(1, min(6, len(w)))] for w in sampled]

    trie_ms = [lat(trie.complete, p, 10) for p in prefixes]
    naive_ms = [lat(naive_complete, ranked, p, 10, repeat=1) for p in prefixes[:500]]
    # Eşit ağırlıklı kelimelerin sırası farklı olabilir; ağırlık dizileri karşılaştırılır.
    mismatch = sum([c for _, c in trie.complete(p, 10)] != [c for _, c in naive_complete(ranked, p, 10)]
                   for p in prefixes[:500])

    by_len = {}
    for p, ms in zip(prefixes, trie_ms):
        by_len.setdefault(len(p), []).append(ms)

    # 2 kelimelik girdiler: "önceki_kelime önek" (bigram bağlamı)
    bigram_inputs = []
    keys = [k for k in eng.bigrams if len(eng.bigrams[k]) >= 3]
    for _ in range(500):
        a = rng.choice(keys)
        b = rng.choice(list(eng.bigrams[a]))
        bigram_inputs.append(f"{a} {b[:rng.randint(1, min(4, len(b)))]}")
    e2e_ms = [lat(eng.autocomplete, s, 10) for s in bigram_inputs]

    def stats(xs):
        return {"p50_ms": percentile(xs, 50), "p95_ms": percentile(xs, 95), "p99_ms": percentile(xs, 99),
                "mean_ms": statistics.mean(xs), "max_ms": max(xs)}

    out = {"dictionary_terms": len(words), "trie_nodes": trie.n_nodes, "trie_bytes": trie_bytes,
           "build_s": build_s, "n_prefixes": n, "trie": stats(trie_ms), "naive": stats(naive_ms),
           "engine_bigram": stats(e2e_ms), "naive_vs_trie_mismatch": mismatch,
           "by_prefix_len": {k: stats(v) for k, v in sorted(by_len.items())},
           "share_under_1ms": sum(x < 1 for x in trie_ms) / len(trie_ms)}
    save_json("autocomplete.json", out)
    for k in ("trie", "naive", "engine_bigram"):
        print(k, {a: round(b, 4) for a, b in out[k].items()})
    print(f"Trie: {trie.n_nodes} düğüm, {trie_bytes / 2**20:.1f} MB, %{out['share_under_1ms'] * 100:.1f} < 1 ms, "
          f"uyuşmazlık={mismatch}")

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9, 3.4))
    a1.hist([x * 1000 for x in trie_ms], bins=50, color="#1f4e8c")
    a1.axvline(percentile(trie_ms, 99) * 1000, color="#9a5b00", ls="--", lw=1)
    a1.text(percentile(trie_ms, 99) * 1000, a1.get_ylim()[1] * 0.9, " p99", color="#9a5b00", fontsize=8)
    a1.set_xlabel("Yanıt süresi (µs)")
    a1.set_ylabel("Önek sayısı")
    a1.set_title(f"Trie top-10 tamamlama ({n} önek)")
    ls = sorted(by_len)
    a2.plot(ls, [statistics.median(by_len[l]) * 1000 for l in ls], "o-", color="#1f4e8c", label="Trie (medyan)")
    naive_by = {}
    for p, ms in zip(prefixes[:500], naive_ms):
        naive_by.setdefault(len(p), []).append(ms)
    a2.plot(sorted(naive_by), [statistics.median(naive_by[l]) * 1000 for l in sorted(naive_by)], "s--",
            color="#9a5b00", label="Naif tarama (medyan)")
    a2.set_yscale("log")
    a2.set_xlabel("Önek uzunluğu (harf)")
    a2.set_ylabel("µs (log)")
    a2.set_title("Önek uzunluğuna göre gecikme")
    a2.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(RESULTS / "autocomplete_latency.png")
    plt.close(fig)


if __name__ == "__main__":
    main()
