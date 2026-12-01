"""Deney 1 — Permuterm vs. k-Gram: bellek tüketimi ve joker sorgu yanıt süresi.

Ölçülenler:
* Her indeksin RAM kullanımı (tracemalloc) ve "RAM şişme oranı"
  (indeks belleği / ham sözlük belleği),
* 6 desen tipinde (X*, *X, X*Y, *X*, X?Y, X*Y*Z) medyan/p95 yanıt süresi,
* Sonuç kümelerinin doğrusal tarama ile birebir aynı olup olmadığı (doğruluk),
* Sözlük büyüdükçe bellek ve sürenin ölçeklenmesi.
"""
from __future__ import annotations

import gc
import random
import statistics
import sys
import time
import tracemalloc

from common import COLORS, LABELS, RESULTS, percentile, plt, save_json, time_call

from build_index import get_engine
from tolerant.kgram import KGramIndex, linear_scan
from tolerant.permuterm import PermutermIndex

BACKENDS = ["permuterm", "kgram3", "kgram2", "scan"]
TYPES = ["X*", "*X", "X*Y", "*X*", "X?Y", "X*Y*Z"]


def vocab_bytes(terms) -> int:
    return sys.getsizeof(terms) + sum(sys.getsizeof(t) for t in terms)


def measure_build(cls, terms, **kw):
    gc.collect()
    tracemalloc.start()
    t = time.perf_counter()
    idx = cls(terms, **kw)
    dt = time.perf_counter() - t
    current, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return idx, current, peak, dt


def make_patterns(terms, n_per_type, rng):
    pool = [t for t in terms if t.isalpha() and len(t) >= 7]
    pats = {ty: [] for ty in TYPES}
    for ty in TYPES:
        while len(pats[ty]) < n_per_type:
            w = rng.choice(pool)
            if ty == "X*":
                p = w[:3] + "*"
            elif ty == "*X":
                p = "*" + w[-4:]
            elif ty == "X*Y":
                p = w[:2] + "*" + w[-3:]
            elif ty == "*X*":
                i = rng.randint(1, len(w) - 4)
                p = "*" + w[i:i + 3] + "*"
            elif ty == "X?Y":
                i = rng.randint(1, len(w) - 2)
                p = w[:i] + "?" + w[i + 1:]
            else:  # X*Y*Z
                p = w[:2] + "*" + w[3:5] + "*" + w[-2:]
            pats[ty].append(p)
    return pats


def main(n_per_type: int = 50, seed: int = 42):
    rng = random.Random(seed)
    eng = get_engine()
    terms = sorted(eng.permuterm.terms)
    base = vocab_bytes(terms)
    print(f"Sözlük: {len(terms)} terim, ham bellek {base / 2**20:.1f} MB")

    # ---------------------------------------------------------- bellek
    builders = {"permuterm": (PermutermIndex, {}), "kgram3": (KGramIndex, {"k": 3}),
                "kgram2": (KGramIndex, {"k": 2})}
    memory, indexes = {}, {}
    for name, (cls, kw) in builders.items():
        idx, cur, peak, dt = measure_build(cls, terms, **kw)
        indexes[name] = idx
        memory[name] = {"bytes": cur, "peak_bytes": peak, "build_s": dt,
                        "inflation": cur / base,
                        "entries": idx.n_rotations if name == "permuterm" else idx.n_postings}
        print(f"  {name:10s} {cur / 2**20:7.1f} MB  şişme x{cur / base:5.2f}  inşa {dt:.2f} sn")

    # --------------------------------------------------- yanıt süresi
    patterns = make_patterns(terms, n_per_type, rng)
    fns = {"permuterm": indexes["permuterm"].lookup, "kgram3": indexes["kgram3"].lookup,
           "kgram2": indexes["kgram2"].lookup, "scan": lambda p: linear_scan(terms, p)}
    latency = {b: {} for b in BACKENDS}
    mismatches = 0
    result_sizes = {}
    for ty, pats in patterns.items():
        for b in BACKENDS:
            ts = [time_call(fns[b], p, repeat=3 if b == "scan" else 5) for p in pats]
            latency[b][ty] = {"median_ms": statistics.median(ts), "mean_ms": statistics.mean(ts),
                              "p95_ms": percentile(ts, 95)}
        sizes = []
        for p in pats:
            ref = fns["scan"](p)
            sizes.append(len(ref))
            for b in ("permuterm", "kgram3", "kgram2"):
                if fns[b](p) != ref:
                    mismatches += 1
                    print("UYUŞMAZLIK", b, p)
        result_sizes[ty] = statistics.mean(sizes)
        print(f"  {ty:6s} " + "  ".join(f"{b}={latency[b][ty]['median_ms']:.3f}ms" for b in BACKENDS))

    # ----------------------------------------------------- ölçekleme
    scaling = []
    flat = [p for ps in patterns.values() for p in ps]
    for frac in (0.1, 0.25, 0.5, 0.75, 1.0):
        sub = sorted(rng.sample(terms, int(len(terms) * frac)))
        row = {"n_terms": len(sub), "vocab_bytes": vocab_bytes(sub)}
        for name, (cls, kw) in builders.items():
            idx, cur, _, dt = measure_build(cls, sub, **kw)
            row[name + "_bytes"] = cur
            row[name + "_ms"] = statistics.mean(time_call(idx.lookup, p, repeat=3) for p in flat[::3])
        row["scan_ms"] = statistics.mean(time_call(linear_scan, sub, p, repeat=1) for p in flat[::6])
        scaling.append(row)
        print(f"  ölçek {len(sub):6d}: " + ", ".join(f"{k}={v:.3g}" for k, v in row.items() if k.endswith("_ms")))

    out = {"n_terms": len(terms), "vocab_bytes": base, "memory": memory, "latency": latency,
           "patterns_per_type": n_per_type, "mean_result_size": result_sizes,
           "mismatches_vs_scan": mismatches, "scaling": scaling,
           "examples": {ty: ps[:5] for ty, ps in patterns.items()}}
    save_json("wildcard.json", out)
    plot(out)
    print(f"Doğrusal taramayla uyuşmazlık: {mismatches}")


def plot(d):
    # Bellek
    fig, ax = plt.subplots(figsize=(6, 3.4))
    names = ["permuterm", "kgram3", "kgram2"]
    mb = [d["memory"][n]["bytes"] / 2**20 for n in names]
    bars = ax.bar([LABELS[n] for n in names], mb, color=[COLORS[n] for n in names], width=0.55)
    ax.axhline(d["vocab_bytes"] / 2**20, color="#555", ls="--", lw=1)
    ax.text(0.5, d["vocab_bytes"] / 2**20, "ham sözlük", va="bottom", ha="center", fontsize=8, color="#555")
    for b_, n in zip(bars, names):
        ax.text(b_.get_x() + b_.get_width() / 2, b_.get_height(),
                f"{b_.get_height():.1f} MB\n×{d['memory'][n]['inflation']:.1f}", ha="center", va="bottom", fontsize=8)
    ax.set_ylabel("RAM (MB)")
    ax.set_title(f"İndeks bellek tüketimi ({d['n_terms']:,} terim)".replace(",", "."))
    ax.set_ylim(0, max(mb) * 1.25)
    fig.tight_layout()
    fig.savefig(RESULTS / "wildcard_memory.png")
    plt.close(fig)

    # Yanıt süresi (log ölçek)
    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    w = 0.2
    for i, b in enumerate(BACKENDS):
        ys = [d["latency"][b][t]["median_ms"] for t in TYPES]
        ax.bar([x + (i - 1.5) * w for x in range(len(TYPES))], ys, w, label=LABELS[b], color=COLORS[b])
    ax.set_xticks(range(len(TYPES)), TYPES)
    ax.set_yscale("log")
    ax.set_ylabel("Medyan yanıt süresi (ms, log)")
    ax.set_title("Joker sorgu yanıt süresi — desen tipine göre")
    ax.legend(fontsize=8, ncols=4, loc="upper center", bbox_to_anchor=(0.5, -0.12), frameon=False)
    fig.tight_layout()
    fig.savefig(RESULTS / "wildcard_latency.png")
    plt.close(fig)

    # Ölçekleme
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9, 3.4))
    xs = [r["n_terms"] / 1000 for r in d["scaling"]]
    for n in ["permuterm", "kgram3", "kgram2"]:
        a1.plot(xs, [r[n + "_bytes"] / 2**20 for r in d["scaling"]], "o-", color=COLORS[n], label=LABELS[n])
    a1.plot(xs, [r["vocab_bytes"] / 2**20 for r in d["scaling"]], "o--", color="#777", label="Ham sözlük")
    a1.set_xlabel("Sözlük boyutu (bin terim)")
    a1.set_ylabel("RAM (MB)")
    a1.set_title("Bellek ölçeklenmesi")
    a1.legend(fontsize=8)
    for n in BACKENDS:
        a2.plot(xs, [r[n + "_ms"] for r in d["scaling"]], "o-", color=COLORS[n], label=LABELS[n])
    a2.set_yscale("log")
    a2.set_xlabel("Sözlük boyutu (bin terim)")
    a2.set_ylabel("Ortalama yanıt süresi (ms, log)")
    a2.set_title("Yanıt süresi ölçeklenmesi")
    a2.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(RESULTS / "wildcard_scaling.png")
    plt.close(fig)


if __name__ == "__main__":
    main()
