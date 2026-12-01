"""Derlemi yükler, arama motorunu kurar ve data/cache/engine.pkl dosyasına kaydeder.

Kullanım:  python build_index.py [--limit N]
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

from tolerant.corpus import load_ttc4900
from tolerant.engine import TolerantSearchEngine

ROOT = Path(__file__).resolve().parent
CACHE = ROOT / "data" / "cache" / "engine.pkl"


def get_engine(rebuild: bool = False, verbose: bool = True) -> TolerantSearchEngine:
    if CACHE.exists() and not rebuild:
        t = time.perf_counter()
        eng = TolerantSearchEngine.load(CACHE)
        if verbose:
            print(f"Önbellekten yüklendi ({time.perf_counter() - t:.1f} sn)")
        return eng
    docs = load_ttc4900()
    eng = TolerantSearchEngine(docs, verbose=verbose)
    eng.save(CACHE)
    return eng


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()
    t = time.perf_counter()
    eng = TolerantSearchEngine(load_ttc4900(limit=args.limit), verbose=True)
    if args.limit is None:
        eng.save(CACHE)
        print(f"Kaydedildi: {CACHE}")
    print(eng.stats())
    print(f"Toplam {time.perf_counter() - t:.1f} sn")
