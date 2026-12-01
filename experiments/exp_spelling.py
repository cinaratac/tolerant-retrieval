"""Deney 2 — Gürültülü (yazım hatalı) sorgularda yazım düzeltmenin Recall@10 kazanımı.

Test kümesi (bilinen-öğe / known-item araması):
* Rastgele bir doküman seçilir; dokümanı en iyi ayırt eden 8 terimden (en yüksek
  tf·idf, uzunluk >= 5, durak kelime değil) rastgele 2'si sorgu olur.
  Hedef = o doküman.
* Sorgudaki her kelime bir yazım hatasıyla bozulur (zor senaryo; ilk denemede
  3 kelimelik ve kısmen bozulmuş sorgularda Recall@10 tüm koşullarda ~1.0'a
  doyduğu için ayırt edici değildi).
  Hata tipleri: Türkçe karakter kaybı (ş->s), klavye komşusu değiştirme,
  silme, ekleme, yer değiştirme (transposition).

Koşullar (ablation):
  temiz          — bozulmamış sorgu (üst sınır)
  gürültülü      — düzeltme yok (alt sınır)
  C1 temel       — 3-gram Jaccard + Levenshtein + frekans
  C2 +Damerau    — yer değiştirmeyi tek işlem sayar
  C3 +Türkçe     — ı/i, ş/s... için 0.5 maliyet + ASCII katlama adayları
  C4 tam         — + Türkçe Soundex adayları + bigram bağlamı

Metrikler: Recall@10 (hedef doküman ilk 10'da mı), MRR@10, temiz sorgunun
ilk 10 sonucuyla örtüşme (Overlap@10), kelime düzeltme doğruluğu,
yanlış düzeltme oranı, ortalama analiz süresi. 5 farklı tohum (seed) ile
100'er sorgu -> ortalama ± standart sapma.
"""
from __future__ import annotations

import math
import random
import statistics
import time
from dataclasses import replace

from common import RESULTS, plt, save_json

from build_index import get_engine
from tolerant.spelling import SpellConfig, SpellCorrector
from tolerant.text import STOPWORDS, ascii_fold, tokenize

ROWS = ["qwertyuıopğü", "asdfghjklşi", "zxcvbnmöç"]
NEIGHBORS: dict[str, str] = {}
for row in ROWS:
    for i, ch in enumerate(row):
        NEIGHBORS[ch] = (row[i - 1] if i > 0 else "") + (row[i + 1] if i + 1 < len(row) else "")
ERROR_TYPES = ["türkçe-karakter", "değiştirme", "silme", "ekleme", "yer-değiştirme"]

BASE = SpellConfig()
CONDITIONS = {
    "C1 temel": replace(BASE, transpositions=False, turkish_weights=False, use_soundex=False,
                        use_folding=False, use_context=False),
    "C2 +Damerau": replace(BASE, transpositions=True, turkish_weights=False, use_soundex=False,
                           use_folding=False, use_context=False),
    "C3 +Türkçe": replace(BASE, transpositions=True, turkish_weights=True, use_soundex=False,
                          use_folding=True, use_context=False),
    "C4 tam": BASE,
}


def corrupt(word: str, etype: str, rng: random.Random) -> str:
    if etype == "türkçe-karakter":
        idx = [i for i, c in enumerate(word) if ascii_fold(c) != c]
        if idx:
            i = rng.choice(idx)
            return word[:i] + ascii_fold(word[i]) + word[i + 1:]
        etype = "değiştirme"
    i = rng.randrange(1, len(word))  # ilk harf çoğunlukla doğru yazılır
    if etype == "değiştirme":
        nb = NEIGHBORS.get(word[i]) or "aeiou"
        return word[:i] + rng.choice(nb) + word[i + 1:]
    if etype == "silme":
        return word[:i] + word[i + 1:]
    if etype == "ekleme":
        nb = NEIGHBORS.get(word[i]) or word[i]
        return word[:i] + rng.choice(nb) + word[i:]
    # yer değiştirme
    i = rng.randrange(1, len(word) - 1)
    if word[i] == word[i + 1]:
        return corrupt(word, "silme", rng)
    return word[:i] + word[i + 1] + word[i] + word[i + 2:]


def make_queries(eng, n: int, rng: random.Random):
    idx = eng.index
    doc_ids = list(eng.docs)
    queries = []
    while len(queries) < n:
        d = rng.choice(doc_ids)
        toks = tokenize(eng.docs[d].text)
        tf = {}
        for t in toks:
            tf[t] = tf.get(t, 0) + 1
        cands = [(t, c * idx.idf(idx.df(t))) for t, c in tf.items()
                 if len(t) >= 5 and t.isalpha() and t not in STOPWORDS and eng.cf[t] >= 5
                 and eng.speller.is_known(t)]
        if len(cands) < 3:
            continue
        cands.sort(key=lambda x: -x[1])
        # En ayırt edici 8 terimden rastgele 2'si; her kelime bozulur (zor senaryo).
        clean = [t for t, _ in rng.sample(cands[:8], 2)]
        flags = [True] * len(clean)
        noisy, types = [], []
        for w, f in zip(clean, flags):
            if f:
                et = rng.choice(ERROR_TYPES)
                nw = corrupt(w, et, rng)
                if nw == w:
                    nw = corrupt(w, "silme", rng)
                    et = "silme"
                noisy.append(nw)
                types.append(et)
            else:
                noisy.append(w)
                types.append(None)
        queries.append({"doc": d, "clean": clean, "noisy": noisy, "types": types})
    return queries


def evaluate(eng, queries, config: SpellConfig | None, use_clean=False, correct=True):
    if config is not None:
        eng.speller = SpellCorrector(eng.cf, eng.spell_kgram, eng.phonetic, eng.bigrams, config)
    hits, rr, overlap, times = 0, 0.0, [], []
    fixed = corrupted = false_fix = clean_tokens = 0
    per_type: dict[str, list[int]] = {t: [0, 0] for t in ERROR_TYPES}
    for q in queries:
        text = " ".join(q["clean"] if use_clean else q["noisy"])
        t = time.perf_counter()
        resp = eng.search(text, top_k=10, auto_correct=correct)
        times.append((time.perf_counter() - t) * 1e3)
        ranked = [h.doc_id for h in resp.hits]
        if q["doc"] in ranked:
            hits += 1
            rr += 1 / (ranked.index(q["doc"]) + 1)
        overlap.append(len(set(ranked) & set(q["gold_top10"])) / max(1, len(q["gold_top10"])))
        if use_clean:
            continue
        final = [ti.terms[0] if ti.terms else ti.token for ti in resp.tokens]
        for orig, noisy, et, got in zip(q["clean"], q["noisy"], q["types"], final):
            if et is None:
                clean_tokens += 1
                false_fix += got != orig
            else:
                corrupted += 1
                ok = got == orig
                fixed += ok
                per_type[et][0] += ok
                per_type[et][1] += 1
    n = len(queries)
    return {"recall@10": hits / n, "mrr@10": rr / n, "overlap@10": statistics.mean(overlap),
            "token_accuracy": fixed / corrupted if corrupted else None,
            "false_correction_rate": false_fix / clean_tokens if clean_tokens else None,
            "mean_ms": statistics.mean(times),
            "per_type": {k: (v[0] / v[1] if v[1] else None, v[1]) for k, v in per_type.items()}}


def main(n_queries: int = 100, seeds=(1, 2, 3, 4, 5)):
    eng = get_engine()
    original = eng.speller
    runs = []
    for seed in seeds:
        rng = random.Random(seed)
        queries = make_queries(eng, n_queries, rng)
        eng.speller = original
        for q in queries:
            q["gold_top10"] = [h.doc_id for h in eng.search(" ".join(q["clean"]), top_k=10).hits]
        res = {"temiz": evaluate(eng, queries, BASE, use_clean=True),
               "gürültülü": evaluate(eng, queries, BASE, correct=False)}
        for name, cfg in CONDITIONS.items():
            res[name] = evaluate(eng, queries, cfg)
        runs.append({"seed": seed, "results": res, "sample": queries[:8]})
        print(f"seed {seed}: " + "  ".join(f"{k}={v['recall@10']:.2f}" for k, v in res.items()))

    names = list(runs[0]["results"])
    summary = {}
    for name in names:
        summary[name] = {}
        for m in ("recall@10", "mrr@10", "overlap@10", "token_accuracy", "false_correction_rate", "mean_ms"):
            vals = [r["results"][name][m] for r in runs if r["results"][name][m] is not None]
            if vals:
                summary[name][m] = {"mean": statistics.mean(vals),
                                    "std": statistics.stdev(vals) if len(vals) > 1 else 0.0}
    per_type = {}
    for name in CONDITIONS:
        per_type[name] = {}
        for et in ERROR_TYPES:
            ok = sum((r["results"][name]["per_type"][et][0] or 0) * r["results"][name]["per_type"][et][1] for r in runs)
            tot = sum(r["results"][name]["per_type"][et][1] for r in runs)
            per_type[name][et] = {"accuracy": ok / tot if tot else None, "n": tot}

    # λ (mesafe ağırlığı) taraması — tam konfigürasyon, tohum 1
    rng = random.Random(seeds[0])
    queries = make_queries(eng, n_queries, rng)
    eng.speller = original
    for q in queries:
        q["gold_top10"] = [h.doc_id for h in eng.search(" ".join(q["clean"]), top_k=10).hits]
    sweep = []
    for lam in (0.5, 1, 2, 3, 4, 6, 8, 12):
        r = evaluate(eng, queries, replace(BASE, dist_weight=lam))
        sweep.append({"lambda": lam, "recall@10": r["recall@10"], "token_accuracy": r["token_accuracy"]})
        print(f"λ={lam}: recall={r['recall@10']:.2f} acc={r['token_accuracy']:.2f}")
    eng.speller = original

    out = {"n_queries": n_queries, "seeds": list(seeds), "summary": summary, "per_type": per_type,
           "lambda_sweep": sweep, "sample_queries": [
               {k: q[k] for k in ("doc", "clean", "noisy", "types")} for q in runs[0]["sample"]]}
    save_json("spelling.json", out)
    plot(out)
    for name, s in summary.items():
        print(f"{name:12s} R@10={s['recall@10']['mean']:.3f}±{s['recall@10']['std']:.3f} "
              f"MRR={s['mrr@10']['mean']:.3f} acc={s.get('token_accuracy', {}).get('mean', float('nan')):.3f} "
              f"ms={s['mean_ms']['mean']:.1f}")


def plot(d):
    s = d["summary"]
    names = list(s)
    colors = ["#2f7a43", "#b54a4a", "#9fb6d6", "#6f93c4", "#3f6eaa", "#1f4e8c"]
    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    ys = [s[n]["recall@10"]["mean"] for n in names]
    es = [s[n]["recall@10"]["std"] for n in names]
    bars = ax.bar(names, ys, yerr=es, capsize=3, color=colors[:len(names)], width=0.6)
    for b_, y in zip(bars, ys):
        ax.text(b_.get_x() + b_.get_width() / 2, y + 0.03, f"{y:.2f}", ha="center", fontsize=9)
    ax.set_ylim(0, 1.1)
    ax.set_ylabel("Recall@10")
    ax.set_title(f"Gürültülü sorgularda Recall@10 ({d['n_queries']} sorgu × {len(d['seeds'])} tohum)")
    fig.tight_layout()
    fig.savefig(RESULTS / "spelling_recall.png")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    conds = list(d["per_type"])
    types = ERROR_TYPES
    w = 0.8 / len(conds)
    for i, c in enumerate(conds):
        ys = [d["per_type"][c][t]["accuracy"] or 0 for t in types]
        ax.bar([x + (i - (len(conds) - 1) / 2) * w for x in range(len(types))], ys, w, label=c,
               color=colors[2 + i])
    ax.set_xticks(range(len(types)), types)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Kelime düzeltme doğruluğu")
    ax.set_title("Hata tipine göre düzeltme doğruluğu")
    ax.legend(fontsize=8, ncols=4, loc="upper center", bbox_to_anchor=(0.5, -0.12), frameon=False)
    fig.tight_layout()
    fig.savefig(RESULTS / "spelling_by_error_type.png")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(5.5, 3.4))
    lam = [r["lambda"] for r in d["lambda_sweep"]]
    ax.plot(lam, [r["recall@10"] for r in d["lambda_sweep"]], "o-", label="Recall@10", color="#1f4e8c")
    ax.plot(lam, [r["token_accuracy"] for r in d["lambda_sweep"]], "s--", label="Kelime doğruluğu", color="#9a5b00")
    ax.set_xscale("log")
    ax.set_xticks(lam, [str(x) for x in lam])
    ax.set_xlabel("λ (mesafe cezası ağırlığı)")
    ax.set_title("λ duyarlılık analizi")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(RESULTS / "spelling_lambda.png")
    plt.close(fig)


if __name__ == "__main__":
    main()
