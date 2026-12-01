from __future__ import annotations

import json
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
RESULTS = ROOT / "results"
RESULTS.mkdir(exist_ok=True)

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402,F401

plt.rcParams.update({"figure.dpi": 130, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.alpha": 0.25, "font.size": 10})
COLORS = {"permuterm": "#1f4e8c", "kgram3": "#2f7a43", "kgram2": "#8aa83c", "scan": "#9a5b00"}
LABELS = {"permuterm": "Permuterm", "kgram3": "3-Gram", "kgram2": "2-Gram", "scan": "Doğrusal tarama"}


def time_call(fn, *args, repeat: int = 5) -> float:
    """Fonksiyonun medyan çalışma süresi (ms)."""
    ts = []
    for _ in range(repeat):
        t = time.perf_counter()
        fn(*args)
        ts.append((time.perf_counter() - t) * 1e3)
    return statistics.median(ts)


def percentile(xs, p):
    xs = sorted(xs)
    if not xs:
        return float("nan")
    i = min(len(xs) - 1, max(0, round(p / 100 * (len(xs) - 1))))
    return xs[i]


def save_json(name: str, data) -> Path:
    path = RESULTS / name
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    return path
