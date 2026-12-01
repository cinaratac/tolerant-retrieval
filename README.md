# Hata Toleranslı Arama Motoru (Tolerant Retrieval)

**Proje 1.3:** Joker karakter (wildcard), yazım düzeltme ve otomatik tamamlama destekli Türkçe arama motoru.
Ders: Akıllı Bilgi Erişim Sistemleri ve Metin Analitiği.

Tüm temel algoritmalar (Permuterm, k-Gram, Levenshtein/Damerau, Soundex, Trie, BM25) **sıfırdan** yazılmıştır.
Hazır bir arama ya da NLP kütüphanesi kullanılmaz.

## Kurulum

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Veri: [TTC4900](https://huggingface.co/datasets/savasy/ttc4900) Türkçe haber derlemi (4.900 haber, 7 kategori).
Derlemi indirmek için:

```powershell
.venv\Scripts\python.exe download_data.py
```

## Kullanım

| Komut | Açıklama |
|---|---|
| `.venv\Scripts\python.exe build_index.py` | İndeksleri kurar ve `data/cache/engine.pkl` dosyasına kaydeder (~20 sn) |
| `.venv\Scripts\python.exe -m uvicorn web.app:app --port 8000` | Web arayüzü: http://127.0.0.1:8000 |
| `.venv\Scripts\python.exe -m pytest -q` | 34 birim testi |
| `.venv\Scripts\python.exe run_experiments.py` | 3 deneyi çalıştırır, sonuçları `results/` klasörüne yazar (~5 dk) |

## Proje yapısı

```
tolerant/                 Python kütüphanesi
  text.py                 Türkçe küçük harf (I/İ), tokenizer, ASCII katlama, durak kelimeler
  corpus.py               TTC4900 / .txt klasörü yükleyicileri
  permuterm.py            Permuterm indeksi (rotasyon + bisect önek araması)
  kgram.py                k-Gram indeksi (joker sorgu + Jaccard aday üretimi)
  edit_distance.py        Levenshtein DP, Damerau (OSA), Türkçe ağırlıklı mesafe, erken çıkış
  soundex.py              Klasik ve Türkçe uyarlamalı Soundex + fonetik indeks
  trie.py                 Trie + en-iyi-önce top-k otomatik tamamlama
  spelling.py             "Bunu mu demek istediniz?" motoru (gürültülü kanal skoru)
  inverted_index.py       Ters indeks + BM25 (terim grubu / eşanlamlı operatörü)
  engine.py               Sorgu işleme hattı, dinamik snippet, otomatik tamamlama
web/                      FastAPI + tek sayfalık arayüz (Arama · Joker Lab · Yazım Düzeltme)
experiments/              Bellek-hız-doğruluk deneyleri
results/                  Deney çıktıları (JSON + PNG grafikler)
tests/                    pytest birim testleri
RAPOR.md / RAPOR.pdf      Teknik analiz raporu
```

Hazırlayan: Çınar Atakul (2309111176)

## Sorgu sözdizimi

- `futbol*`, `*bakanlığı`, `türk*ye`, `bilgi*sistem*`: `*` sıfır veya daha fazla karakter yerine geçer
- `depr?m`: `?` tam olarak bir karakter yerine geçer
- `merkz bankasi`: bilinmeyen kelimeler otomatik düzeltilir; orijinal sorgu tek tıkla yeniden aranabilir
