# Hata Toleranslı Arama Motoru: Joker Sorgu, Yazım Düzeltme ve Otomatik Tamamlama

**Teknik Proje Raporu:** Akıllı Bilgi Erişim Sistemleri ve Metin Analitiği, Proje 1.3

**Hazırlayan:** Çınar Atakul (2309111176), bireysel proje

---

## Modüller ve Sorumluluklar

Proje bireysel olarak yürütüldüğünden tüm modüllerin sorumlusu Çınar Atakul'dur.

| Modül | Dosyalar | Sorumlu |
|---|---|---|
| Türkçe metin ön işleme ve derlem yükleme | `tolerant/text.py`, `tolerant/corpus.py` | Çınar Atakul |
| Permuterm ve k-Gram joker indeksleri | `tolerant/permuterm.py`, `tolerant/kgram.py` | Çınar Atakul |
| Düzenleme mesafesi ve Soundex | `tolerant/edit_distance.py`, `tolerant/soundex.py` | Çınar Atakul |
| Yazım düzeltme motoru | `tolerant/spelling.py` | Çınar Atakul |
| Trie otomatik tamamlama | `tolerant/trie.py` | Çınar Atakul |
| Ters indeks, BM25 ve arama motoru | `tolerant/inverted_index.py`, `tolerant/engine.py` | Çınar Atakul |
| Web arayüzü | `web/app.py`, `web/static/index.html` | Çınar Atakul |
| Testler ve deneyler | `tests/`, `experiments/` | Çınar Atakul |

---

## Özet

Bu çalışmada kullanıcı sorgularındaki yazım hatalarına, eksik yazımlara ve joker karakterlere (`*`, `?`) dayanıklı bir Türkçe arama motoru geliştirildi. Sistem TTC4900 haber derlemi (4.900 haber, 107.689 farklı terim) üzerinde çalışıyor. Sistemin bileşenleri şunlar: (i) Permuterm ve k-Gram (k = 2, 3) joker indeksleri, (ii) Levenshtein/Damerau düzenleme mesafesi, Jaccard katsayısı ve Türkçeye uyarlanmış Soundex'i birleştiren bir "Bunu mu demek istediniz?" motoru, (iii) Trie tabanlı, milisaniye altında yanıt veren otomatik tamamlama, (iv) BM25 sıralaması ve dinamik snippet üretimi.

Deneylerden çıkan başlıca sonuçlar:

- Permuterm, `*X*` dışındaki desenlerde 3-Gram indeksinden **5–20 kat daha hızlı** joker yanıtı veriyor; buna karşılık bellekte **12,3 kat şişme** oluşuyor (3-Gram'da bu oran 1,7).
- Tüm kelimeleri bozulmuş 2 kelimelik sorgularda yazım düzeltme Recall@10 değerini **0,00'dan 0,96'ya** çıkarıyor.
- Otomatik tamamlamanın p99 gecikmesi **0,11 ms**.

## 1. Giriş

Gerçek kullanıcı sorguları çoğu zaman "temiz" değildir. Kullanıcılar Türkçe karakter kullanmadan yazar ("ogrenci"), harfleri karıştırır ("algortima"), kelimeyi yarım bırakır ya da bir kelimenin tüm çekimlerini aramak ister ("ekonomi*"). Klasik bir ters indeks bu sorguların tamamında sıfır sonuç döndürür. Bu projede, *Introduction to Information Retrieval* (Manning, Raghavan, Schütze, 2008) kitabının 3. bölümündeki "tolerant retrieval" teknikleri sıfırdan kodlandı ve Türkçenin özelliklerine göre uyarlandı. Ardından bellek, hız ve doğruluk açısından karşılaştırmalı olarak değerlendirildi.

## 2. Teorik Arka Plan

**Permuterm İndeksi.** Her terime `$` sonlandırıcısı eklenir ve terimin bütün rotasyonları saklanır (`hello$`, `ello$h`, …, `$hello`). Bir `X*Y` sorgusu, `*` sona gelecek biçimde `Y$X*` haline döndürülür. Böylece sorgu, sıralı rotasyon listesi üzerinde ikili aramayla (O(log R)) yapılan tek bir önek aramasına indirgenir. Birden çok `*` içeren desenlerde (`X*Y*Z`) dış parça (`Z$X`) aranır, ortadaki koşul ise son filtreyle doğrulanır.

**k-Gram İndeksi.** `$` ile sınırlandırılmış terimin k-gramları (`$ki, kit, ita, tap, ap$`) için terim kimliklerinden oluşan gönderim listeleri tutulur. Joker sorgu, desen parçalarının k-gram listelerinin kesişimiyle çözülür. Kesişim yanlış pozitif verebilir (`red*` → `retired`), bu yüzden regex tabanlı bir son filtre zorunludur. Aynı indeks, yazım düzeltmede Jaccard katsayısı J(A, B) = |A ∩ B| / |A ∪ B| ile aday üretmek için de kullanılır.

**Düzenleme Mesafesi.** Levenshtein mesafesi, ekleme, silme ve değiştirme işlemlerinin en küçük sayısıdır. O(|a|·|b|) zamanlı dinamik programlamayla hesaplanır. Uygulamada üç genişletme var:

- **Damerau (OSA):** Bitişik iki harfin yer değiştirmesi tek işlem sayılır.
- **Türkçe ağırlıklı mesafe:** ı/i, ş/s, ğ/g, ü/u, ö/o, ç/c değişimleri 0,5 maliyetlidir.
- **Erken çıkış:** Satır minimumu eşiği aşarsa hesaplama kesilir.

**Soundex.** Kelimeyi ilk harf ve 3 rakamdan oluşan fonetik bir koda dönüştürür. Türkçe uyarlamasında ç ve ş, c/s grubuna eklendi. ğ sessiz kabul edildi. İlk harf ASCII'ye katlandığı için "şehir" ve "sehir" aynı kodu (S600) alır.

**Gürültülü kanal puanı.** Bir aday kelime w şu formülle puanlanır:

skor(w) = log P(w) − λ·d(q, w) + μ·log(1 + bigram(önceki, w))

Burada P(w), terimin derlemdeki frekansından gelen dil modeli olasılığıdır; d(q, w) düzenleme mesafesidir.

**Trie.** Her düğüm, alt ağacındaki en yüksek frekansı (`best`) saklar. Top-k tamamlama, bu değeri öncelik olarak kullanan bir max-heap ile en-iyi-önce arama şeklinde yapılır. Böylece maliyet alt ağacın büyüklüğünden bağımsız hale gelir.

## 3. Sistem Mimarisi

```
sorgu ─► Türkçe tokenizer (I→ı, İ→i; * ve ? korunur)
       ├─ joker token  ──► Permuterm | 3-Gram | 2-Gram | tarama ──► terim grubu (≤300 terim)
       ├─ bilinmeyen   ──► 3-Gram Jaccard ∪ Soundex ∪ ASCII katlama ──► DP mesafe ──► skor ──► düzeltme
       └─ bilinen      ──► kendisi
     ─► BM25 (k1 = 1,2, b = 0,75; grup içi tf toplanır, df = birleşim)
     ─► dinamik snippet (en çok eşleşme içeren 30 kelimelik kayan pencere, <mark> vurgusu)
```

**Tasarım kararları:**

1. **Terim grubu (synonym) operatörü.** `ekonomi*` 44 terime açılır. Bu terimler ayrı ayrı toplanırsa joker içeren sorgular haksız biçimde yüksek puan alır. Bunun yerine grup tek bir sorgu terimi gibi puanlanır: tf değerleri toplanır, df ise gönderim listelerinin birleşimi olarak hesaplanır.
2. **Sözlük filtresi.** Derlemde yalnızca bir kez geçen terimler (hapax) büyük oranda derlemin kendi yazım hatalarıdır. Bu yüzden öneri sözlüğüne alınmadılar (sözlük: 62.992 terim).
3. **Baskın varyant kuralı.** "karari" derlemde birkaç kez geçtiği için ilk sürümde "bilinen kelime" sayılıyor ve düzeltilmiyordu. Kural şu: bir terim nadirse (frekansı 50'den az) ve aynı ASCII karşılığa sahip başka bir varyant ondan en az 20 kat daha sıksa ("kararı"), terim hatalı yazım kabul edilir. Bu Türkçeye özgü bir sorundur ve İngilizce odaklı literatürde karşılığı yoktur.
4. **Bağlamlı otomatik tamamlama.** Gerçek bir sorgu günlüğü bulunmadığından popülerlik ölçüsü olarak terimin derlemdeki frekansı kullanıldı. Bir önceki kelimeyle birlikte geçme sayısı (bigram) bulunan tamamlamalar öne alınır: "galatasaray f" girdisi "fenerbahçe" önerisini getirir.

Web arayüzü (FastAPI + tek sayfa) üç sekmeden oluşur:

- **Arama:** canlı otomatik tamamlama, "bunu mu demek istediniz?" uyarısı, token çözümleme etiketleri ve süre dökümü.
- **Joker Laboratuvarı:** aynı desen 4 yöntemle çözülür, süreler yan yana gösterilir.
- **Yazım Düzeltme:** adaylar, mesafeleri, frekansları, puanları ve hangi kaynaktan geldikleri listelenir.

## 4. Deney Düzeni

| Deney | Veri | Ölçüm |
|---|---|---|
| D1: Joker indeksleri | 107.689 terimlik sözlük; 6 desen tipi × 50 rastgele desen | tracemalloc ile RAM; medyan yanıt süresi (5 tekrar); doğrusal taramayla birebir sonuç karşılaştırması; sözlüğün %10–100'ü üzerinde ölçekleme |
| D2: Yazım düzeltme | 100 gürültülü sorgu × 5 tohum (500 sorgu) | Recall@10, MRR@10, Overlap@10, kelime düzeltme doğruluğu, gecikme |
| D3: Otomatik tamamlama | Frekansa orantılı örneklenmiş 2.000 önek (1–6 harf) | p50/p95/p99 gecikme, naif taramayla karşılaştırma |

**Gürültülü sorgu üretimi (D2).** Rastgele seçilen bir haberi en iyi ayırt eden 8 terimden (tf·idf) rastgele 2'si sorgu yapılır; hedef o haberdir (bilinen-öğe araması). Her kelimeye 5 hata tipinden biri uygulanır:

- Türkçe karakter kaybı (ş→s),
- Türkçe Q klavyesinde komşu tuşla değiştirme,
- silme,
- ekleme,
- yer değiştirme.

İlk denemede 3 kelimelik ve kısmen bozulmuş sorgular kullanıldı. Bu ayarda Recall@10 her koşulda 0,99–1,00'e ulaştı, yani yöntemleri birbirinden ayırt edemedi. Bu nedenle test kümesi zorlaştırıldı.

Ablasyon koşulları:

- **C1:** 3-Gram Jaccard + Levenshtein + frekans
- **C2:** C1 + Damerau
- **C3:** C2 + Türkçe ağırlıklar + ASCII katlama
- **C4:** C3 + Soundex + bigram bağlamı

## 5. Bulgular

### 5.1 Bellek ve hız: Permuterm ile k-Gram (D1)

| İndeks | Girdi sayısı | RAM | Şişme oranı | İnşa süresi |
|---|---|---|---|---|
| Ham sözlük | 107.689 terim | 8,6 MB | ×1,0 | — |
| Permuterm | 1.097.112 rotasyon | 106,3 MB (tepe 173,9 MB) | **×12,3** | 8,1 sn |
| 3-Gram | 986.692 gönderim | 14,7 MB | ×1,7 | 2,9 sn |
| 2-Gram | 1.067.556 gönderim | 13,4 MB | ×1,5 | 2,7 sn |

![Bellek](results/wildcard_memory.png)

Medyan yanıt süresi (ms):

| Desen | Örnek | Ort. sonuç sayısı | Permuterm | 3-Gram | 2-Gram | Doğrusal tarama |
|---|---|---|---|---|---|---|
| `X*` | `dağ*` | 209 | **0,023** | 0,131 | 0,550 | 57,6 |
| `*X` | `*ımız` | 425 | **0,072** | 0,585 | 2,410 | 66,0 |
| `X*Y` | `ta*yor` | 12,6 | **0,006** | 0,116 | 1,407 | 56,9 |
| `*X*` | `*arp*` | 962 | 0,371 | **0,374** | 0,743 | 66,4 |
| `X?Y` | `ho?geldi` | 1,0 | **0,015** | 0,207 | 2,044 | 56,4 |
| `X*Y*Z` | `gö*ül*si` | 5,9 | **0,027** | 0,132 | 1,650 | 57,5 |

![Yanıt süresi](results/wildcard_latency.png)

**Doğruluk.** 300 desenin tamamında üç indeks de doğrusal taramayla **birebir aynı** terim kümesini döndürdü (0 uyuşmazlık). Ayrıca birim testlerde rastgele üretilmiş 300 desen üzerinde de doğrulandı.

**Ölçekleme.** Sözlük 10 bin terimden 107 bin terime çıktığında bellek her üç indekste doğrusal büyüdü. Permuterm'in yanıt süresi 0,02 ms'den 0,17 ms'ye, 3-Gram'ınki 0,04 ms'den 0,54 ms'ye çıktı; doğrusal tarama ise 6 ms'den 61 ms'ye yükseldi.

![Ölçekleme](results/wildcard_scaling.png)

### 5.2 Yazım düzeltmenin Recall@10 kazanımı (D2)

| Koşul | Recall@10 | MRR@10 | Overlap@10 | Kelime doğruluğu | Gecikme |
|---|---|---|---|---|---|
| Temiz sorgu (üst sınır) | 0,998 ± 0,004 | 0,897 | 1,000 | — | 10,6 ms |
| Gürültülü, düzeltme yok | 0,000 ± 0,000 | 0,000 | 0,002 | 0,000 | 10,8 ms |
| C1 temel | 0,920 ± 0,016 | 0,729 | 0,810 | 0,804 | 18,1 ms |
| C2 + Damerau | 0,934 ± 0,023 | 0,756 | 0,842 | 0,837 | 18,6 ms |
| C3 + Türkçe | 0,938 ± 0,028 | 0,765 | 0,846 | 0,843 | 18,9 ms |
| **C4 tam** | **0,960 ± 0,021** | **0,793** | **0,888** | **0,887** | 20,8 ms |

![Recall](results/spelling_recall.png)

Hata tipine göre kelime düzeltme doğruluğu (500 sorgu, 1.000 kelime):

| Hata tipi | n | C1 | C2 | C3 | C4 |
|---|---|---|---|---|---|
| Türkçe karakter | 188 | 0,88 | 0,88 | **0,93** | 0,93 |
| Değiştirme | 191 | 0,91 | 0,91 | 0,91 | 0,91 |
| Silme | 199 | 0,75 | 0,75 | 0,74 | 0,73 |
| Ekleme | 209 | 0,98 | 0,98 | 0,98 | 0,98 |
| Yer değiştirme | 213 | 0,52 | 0,67 | 0,67 | **0,88** |

![Hata tipi](results/spelling_by_error_type.png)

**λ duyarlılığı.** λ < 2 olduğunda sistem sık geçen ama uzak kelimeleri tercih ediyor; λ = 0,5'te kelime doğruluğu 0,65'e düşüyor. λ ≥ 4 için sonuçlar doygunluğa ulaşıyor (Recall@10 = 0,99, doğruluk = 0,91). Varsayılan değer λ = 4 seçildi.

![Lambda](results/spelling_lambda.png)

### 5.3 Otomatik tamamlama gecikmesi (D3)

| Yöntem | p50 | p95 | p99 | En kötü |
|---|---|---|---|---|
| Trie + en-iyi-önce (top-10) | **0,031 ms** | 0,081 ms | **0,106 ms** | 0,159 ms |
| Naif tarama (sıralı sözlük) | 1,04 ms | 28,3 ms | 35,5 ms | 79,0 ms |
| Uçtan uca (bigram bağlamı dahil) | 0,076 ms | 0,159 ms | 0,184 ms | 0,327 ms |

Trie'de 151.250 düğüm var ve 37,2 MB yer kaplıyor. Sorguların **%100'ü 1 ms'nin altında** yanıtlandı. Naif yöntemle sonuçlar birebir aynı (0 uyuşmazlık). Tek harflik öneklerde gecikme en yüksek (medyan 0,10 ms), 6 harflik öneklerde en düşük (0,02 ms). Naif taramada ise tablo tersine dönüyor: nadir öneklerde sözlüğün neredeyse tamamı taranıyor.

![Otomatik tamamlama](results/autocomplete_latency.png)

## 6. Tartışma

**Permuterm mi, k-Gram mı?** Permuterm, tek `*` içeren desenleri hiçbir son filtreye ihtiyaç duymadan tek bir ikili aramayla çözüyor; bu yüzden X*Y ve X?Y desenlerinde 3-Gram'dan 14–20 kat daha hızlı. Bunun bedeli bellek. Girdi sayıları neredeyse aynı (1,10 M rotasyona karşı 0,99 M gönderim), ama permuterm her rotasyonu ayrı bir dize olarak saklıyor (Python'da ortalama yaklaşık 60 bayt). k-Gram ise yalnızca paylaşılan tamsayı kimliklerine işaretçi tutuyor (8 bayt). Bu yüzden şişme oranı 12,3'e karşı 1,7. Tek istisna `*X*` deseni: dış parça boş olduğu için permuterm de iç parça üzerinden aday çıkarıp filtrelemek zorunda kalıyor ve iki yöntem eşitleniyor.

2-Gram, 3-Gram'dan daha az bellek kullanıyor ama 2–13 kat daha yavaş. Türkçe alfabede 2-gram sayısı az (1.277), dolayısıyla her gönderim listesi çok uzun ve kesişim pahalı. Önerimiz şöyle: bellek kısıtı yoksa permuterm, kısıtlıysa 3-Gram kullanılmalı.

**Yazım düzeltme.** En büyük kazanç yer değiştirme hatalarında görülüyor: doğruluk C1'de 0,52, C4'te 0,88. Damerau mesafesi, "algortima" kelimesini 2 işlem yerine 1 işlemle düzelttiği için doğruluğu 0,67'ye çıkarıyor. Asıl sıçramayı ise Soundex getiriyor. Yer değiştirme üç trigramı birden bozduğu için doğru kelime çoğu zaman Jaccard eşiğinin altında kalıyor ve **aday listesine hiç girmiyor**. Ünsüz iskeleti değişmediği için Soundex bu kelimeyi aday listesine geri ekliyor. Bu sonuç, aday üretiminin (recall) aday sıralaması kadar önemli olduğunu gösteriyor. Türkçe karakter hatalarında da ASCII katlama ve 0,5 maliyet doğruluğu 0,88'den 0,93'e çıkarıyor.

**Sınırlılıklar.**

1. **Silme en zor hata tipi** (0,73). Sondan eklemeli Türkçede bir harf silmek çoğu zaman *başka geçerli bir kelime* üretiyor: "seçimlere" kelimesinden harf silinince "seçimler" çıkıyor. Bu, gerçek-kelime hatasıdır (real-word error). Bağlam modeli (bigram) bu hatayı kısmen çözebilir, ancak sistem bilinen kelimeleri düzeltmediği için tam çözüm daha güçlü bir dil modeli gerektirir.
2. Gürültü sentetik olarak üretildi; gerçek bir sorgu günlüğüyle doğrulama yapılması gerekiyor.
3. Otomatik tamamlamada "popülerlik" ölçüsü, sorgu günlüğü değil derlemdeki frekans.
4. Yazım düzeltme arama gecikmesini yaklaşık 10 ms artırıyor (10,6 ms'den 20,8 ms'ye). Bu sürenin çoğunu Python'da yazılmış DP döngüsü oluşturuyor; Cython ya da bit-paralel (Myers) algoritmasıyla kısaltılabilir.
5. Bellek ölçümleri Python nesne ek yükünü içeriyor; aynı yapılar C/C++'ta çok daha küçük olur. Ancak indeksler arasındaki göreli fark değişmez.

## 7. Sonuç

Projede istenen tüm bileşenler sıfırdan kodlandı ve 34 birim testiyle doğrulandı. Bunların arasında rastgele üretilmiş desenlerle naif yönteme karşı yapılan karşılaştırmalar da var. Sistem 4.900 haberlik bir derlemde joker sorguları 0,4 ms'nin altında yanıtlıyor. Yazım hatalı sorgularda Recall@10 değerini 0'dan 0,96'ya çıkarıyor. Tamamlama önerilerini ise bağlam dahil p99 0,2 ms'nin altında üretiyor. Türkçeye yapılan uyarlamalar (I/İ kuralı, ASCII katlama, baskın varyant kuralı, Türkçe Soundex, ağırlıklı mesafe) ölçülebilir katkı sağladı.

## Kaynaklar

1. C. D. Manning, P. Raghavan, H. Schütze. *Introduction to Information Retrieval*. Cambridge University Press, 2008. Bölüm 3: Dictionaries and tolerant retrieval.
2. V. I. Levenshtein. Binary codes capable of correcting deletions, insertions, and reversals. *Soviet Physics Doklady*, 10(8), 1966.
3. F. J. Damerau. A technique for computer detection and correction of spelling errors. *Communications of the ACM*, 7(3), 1964.
4. M. D. Kernighan, K. W. Church, W. A. Gale. A spelling correction program based on a noisy channel model. *COLING*, 1990.
5. S. E. Robertson, H. Zaragoza. The Probabilistic Relevance Framework: BM25 and Beyond. *Foundations and Trends in IR*, 3(4), 2009.
6. TTC4900 Türkçe Metin Sınıflandırma Derlemi. https://huggingface.co/datasets/savasy/ttc4900

---

**Ek: Yeniden üretim.** `python build_index.py && python run_experiments.py` komutları tüm tabloları ve grafikleri yeniden üretir. Tohumlar sabittir (D1: 42, D2: 1–5, D3: 7).
