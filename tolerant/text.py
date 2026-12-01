"""Türkçe metin ön işleme: küçük harfe çevirme, temizlik, tokenization.

Türkçede ``str.lower()`` doğru çalışmaz: "I" -> "ı" ve "İ" -> "i" olmalıdır.
Bu modül bu kuralları ve sorgu tarafında joker karakterleri (``*``, ``?``)
koruyan ayrı bir tokenizer sağlar.
"""
from __future__ import annotations

import re

# Türkçe büyük/küçük harf kuralları (I/İ problemi).
_TR_UPPER_TO_LOWER = str.maketrans({"I": "ı", "İ": "i"})

# Şapkalı harfleri sadeleştir (â -> a vb.); sözlüğü gereksiz yere büyütmesinler.
_CIRCUMFLEX = str.maketrans({"â": "a", "î": "i", "û": "u"})

# Türkçe karakterlerin ASCII karşılıkları: "öğrenci" -> "ogrenci".
# Kullanıcıların en sık yaptığı "hata" Türkçe karakter kullanmamaktır.
_ASCII_FOLD = str.maketrans({"ç": "c", "ğ": "g", "ı": "i", "ö": "o", "ş": "s", "ü": "u"})

# cp1252 kontrol karakterleri (derlemde bozuk tırnaklar olarak geçiyor).
_CONTROL = re.compile(r"[\x00-\x1f\x7f-\x9f]")

TURKISH_LETTERS = "abcçdefgğhıijklmnoöprsştuüvyzqwx"
_TOKEN = re.compile(r"[a-zçğıöşü0-9]+")
_QUERY_TOKEN = re.compile(r"[a-zçğıöşü0-9*?]+")

# Kısa, el ile derlenmiş Türkçe durak kelime listesi.
STOPWORDS = frozenset(
    """
    acaba ama ancak artık aslında az bana bazı belki ben beni benim bile bir biraz birçok birkaç
    biri birisi birşey biz bize bizi bizim bu buna bunda bundan bunlar bunları bunların bunu bunun
    burada çok çünkü da daha dahi de defa değil diğer diye dolayı en fakat gibi göre hem hep hepsi
    her hiç için ile ise işte kadar ki kim kimse mi mı mu mü nasıl ne neden nerede nereye niye o
    olan olarak oldu olduğu olduğunu olmak olması olup on ona ondan onlar onları onların onu onun
    orada öyle sadece sanki şey siz size sizi sizin son sonra şu şuna şunu tarafından tüm üzere
    var ve veya ya yani yine yok zaten
    """.split()
)


def tr_lower(text: str) -> str:
    """Türkçe kurallarına uygun küçük harfe çevirme."""
    return text.translate(_TR_UPPER_TO_LOWER).lower().translate(_CIRCUMFLEX)


def ascii_fold(term: str) -> str:
    """Türkçe karakterleri ASCII karşılıklarına indirger."""
    return term.translate(_ASCII_FOLD)


def clean(text: str) -> str:
    """Kontrol karakterlerini ve fazla boşlukları temizler."""
    return " ".join(_CONTROL.sub(" ", text).split())


def tokenize(text: str) -> list[str]:
    """Doküman metnini terimlere ayırır (alt çizgiler ve noktalama ayırıcıdır)."""
    return _TOKEN.findall(tr_lower(text))


def tokenize_query(query: str) -> list[str]:
    """Sorgu tokenizer'ı: ``*`` ve ``?`` joker karakterlerini korur."""
    return _QUERY_TOKEN.findall(tr_lower(query))


def is_wildcard(token: str) -> bool:
    return "*" in token or "?" in token


def wildcard_to_regex(pattern: str) -> re.Pattern[str]:
    """``bilgi*sistem*`` gibi bir deseni tam eşleşen bir regex'e çevirir."""
    parts = []
    for ch in pattern:
        if ch == "*":
            parts.append(".*")
        elif ch == "?":
            parts.append(".")
        else:
            parts.append(re.escape(ch))
    return re.compile("^" + "".join(parts) + "$")
