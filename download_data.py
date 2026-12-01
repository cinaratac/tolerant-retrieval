"""TTC4900 Türkçe haber derlemini Hugging Face'ten indirir (~5,5 MB).

Kullanım:  python download_data.py
"""
import urllib.request
from pathlib import Path

URL = "https://huggingface.co/datasets/savasy/ttc4900/resolve/main/ttc4900/train-00000-of-00001.parquet"
DEST = Path(__file__).resolve().parent / "data" / "raw" / "ttc4900.parquet"

if __name__ == "__main__":
    DEST.parent.mkdir(parents=True, exist_ok=True)
    if DEST.exists():
        print(f"Zaten mevcut: {DEST}")
    else:
        print(f"İndiriliyor: {URL}")
        urllib.request.urlretrieve(URL, DEST)
        print(f"Kaydedildi: {DEST} ({DEST.stat().st_size / 2**20:.1f} MB)")
