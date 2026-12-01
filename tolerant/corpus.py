"""Derlem yükleyiciler (TTC4900 Türkçe haber derlemi ve düz metin klasörleri)."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from .text import clean

DEFAULT_TTC4900 = Path(__file__).resolve().parent.parent / "data" / "raw" / "ttc4900.parquet"


@dataclass(frozen=True)
class Document:
    doc_id: int
    title: str
    text: str
    category: str = ""


def _make_title(text: str, n_words: int = 9) -> str:
    words = text.split()
    title = " ".join(words[:n_words])
    return title + (" …" if len(words) > n_words else "")


def load_ttc4900(path: str | Path = DEFAULT_TTC4900, limit: int | None = None) -> list[Document]:
    """TTC4900 parquet dosyasını okur (7 kategori, 4.900 haber)."""
    import pyarrow.parquet as pq

    table = pq.read_table(path)
    meta = json.loads(table.schema.metadata[b"huggingface"])
    names = meta["info"]["features"]["category"]["names"]
    categories = table.column("category").to_pylist()
    texts = table.column("text").to_pylist()
    docs: list[Document] = []
    for i, (cat, raw) in enumerate(zip(categories, texts)):
        if limit is not None and i >= limit:
            break
        # Derlemde varlık adları "koray_aydın" biçiminde; okunurluk için boşluğa çevir.
        text = clean(raw).replace("_", " ")
        docs.append(Document(doc_id=i, title=_make_title(text), text=text, category=names[int(cat)]))
    return docs


def load_text_folder(folder: str | Path, pattern: str = "*.txt") -> list[Document]:
    """Bir klasördeki her .txt dosyasını bir doküman olarak yükler."""
    docs = []
    for i, path in enumerate(sorted(Path(folder).glob(pattern))):
        text = clean(path.read_text(encoding="utf-8", errors="replace"))
        docs.append(Document(doc_id=i, title=path.stem, text=text, category=path.parent.name))
    return docs
