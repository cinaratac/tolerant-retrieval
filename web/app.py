"""FastAPI web arayüzü.

Çalıştırma:  python -m uvicorn web.app:app --port 8000
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from build_index import get_engine  # noqa: E402
from tolerant.engine import WILDCARD_BACKENDS  # noqa: E402

engine = get_engine()
app = FastAPI(title="Hata Toleranslı Arama Motoru")
STATIC = Path(__file__).resolve().parent / "static"
app.mount("/static", StaticFiles(directory=STATIC), name="static")


@app.get("/")
def index():
    return FileResponse(STATIC / "index.html")


@app.get("/api/search")
def search(q: str = Query(..., max_length=200), backend: str = "permuterm",
           auto_correct: bool = True, k: int = Query(10, ge=1, le=50)):
    if backend not in WILDCARD_BACKENDS:
        raise HTTPException(400, f"backend şunlardan biri olmalı: {WILDCARD_BACKENDS}")
    return engine.search(q, top_k=k, backend=backend, auto_correct=auto_correct).to_dict()


@app.get("/api/autocomplete")
def autocomplete(q: str = Query("", max_length=200), k: int = Query(10, ge=1, le=20)):
    t = time.perf_counter()
    items = engine.autocomplete(q, k)
    return {"items": items, "time_ms": (time.perf_counter() - t) * 1e3}


@app.get("/api/wildcard")
def wildcard(pattern: str = Query(..., max_length=60), backend: str = "permuterm"):
    if backend not in WILDCARD_BACKENDS:
        raise HTTPException(400, f"backend şunlardan biri olmalı: {WILDCARD_BACKENDS}")
    t = time.perf_counter()
    terms = engine.wildcard(pattern.lower(), backend)
    dt = (time.perf_counter() - t) * 1e3
    terms.sort(key=lambda w: -engine.cf[w])
    return {"pattern": pattern, "backend": backend, "count": len(terms), "time_ms": dt,
            "terms": [{"term": w, "cf": engine.cf[w]} for w in terms[:100]]}


@app.get("/api/spell")
def spell(term: str = Query(..., max_length=60)):
    t = time.perf_counter()
    sugg = engine.speller.suggest(term.lower(), k=8)
    return {"term": term, "known": engine.speller.is_known(term.lower()),
            "time_ms": (time.perf_counter() - t) * 1e3,
            "suggestions": [s.__dict__ for s in sugg]}


@app.get("/api/stats")
def stats():
    return engine.stats()
