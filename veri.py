import gzip
import json
import random
import re
import string
from pathlib import Path

KLASOR = Path(__file__).parent
VERI = KLASOR / "data"
CEVAP_YOK = "Metinde cevap yok."


def kucuk(s):
    # python lower() I harfini i yapiyor, turkcede dogrusu noktasiz i
    return s.replace("I", "ı").replace("İ", "i").lower()


def xquad_yukle(seed=0):
    # turkce-anlamsal-arama ile ayni bolme: makaleye gore, seed 0, yarisi ayar yarisi test
    makaleler = json.loads((VERI / "xquad.tr.json").read_text(encoding="utf-8"))["data"]
    sira = list(range(len(makaleler)))
    random.Random(seed).shuffle(sira)
    ayar_mak = set(sira[: len(sira) // 2])

    paragraflar, sorular = [], []
    for mi, mak in enumerate(makaleler):
        taraf = "ayar" if mi in ayar_mak else "test"
        for p in mak["paragraphs"]:
            pid = len(paragraflar)
            paragraflar.append({"id": pid, "makale": mak["title"], "taraf": taraf,
                                "metin": p["context"].replace("﻿", " ").strip()})
            for q in p["qas"]:
                sorular.append({"id": q["id"], "soru": q["question"].strip(),
                                "cevap": q["answers"][0]["text"].strip(),
                                "makale": mak["title"], "taraf": taraf, "paragraf": pid})
    return paragraflar, sorular


def squad_tr_yukle(bolum):
    ad = VERI / f"squad-tr-{bolum}-v1.0.0.json.gz"
    veri = json.load(gzip.open(ad, "rt", encoding="utf-8"))["data"]
    ornekler = []
    for mak in veri:
        for p in mak["paragraphs"]:
            metin = p["context"]
            for q in p["qas"]:
                if q["is_impossible"]:
                    ornekler.append({"id": q["id"], "soru": q["question"].strip(), "metin": metin,
                                     "cevap": None, "bas": -1})
                    continue
                c = q["answers"][0]
                # ceviride kayan cevaplari almiyorum, bert icin konum lazim
                if metin[c["answer_start"]:c["answer_start"] + len(c["text"])] != c["text"]:
                    continue
                bosluk = len(c["text"]) - len(c["text"].lstrip())
                ornekler.append({"id": q["id"], "soru": q["question"].strip(), "metin": metin,
                                 "cevap": c["text"].strip(), "bas": c["answer_start"] + bosluk})
    return ornekler


def istem(soru, metinler):
    # egitimde ve degerlendirmede ayni sablon
    if not metinler:
        return ("Soruyu kısa cevapla. Bilmiyorsan sadece \"Bilmiyorum.\" yaz.\n\n"
                f"Soru: {soru}")
    if len(metinler) == 1:
        govde = metinler[0]
    else:
        govde = "\n\n".join(f"[{i + 1}] {m}" for i, m in enumerate(metinler))
    return ("Aşağıdaki metne göre soruyu kısa cevapla. Cevabı metinden aynen al. "
            f"Metinde cevap yoksa sadece \"{CEVAP_YOK}\" yaz.\n\n"
            f"Metin:\n{govde}\n\nSoru: {soru}")


def sohbet(tok, soru, metinler):
    return tok.apply_chat_template([{"role": "user", "content": istem(soru, metinler)}],
                                   tokenize=False, add_generation_prompt=True, enable_thinking=False)


def egitim_kumesi(tok=None, n_cevapli=4500, n_cevapsiz=1500, max_uzunluk=512, seed=0):
    # uc model de ayni 6000 ornekle egitiliyor, model seed'i bunu degistirmiyor
    hepsi = squad_tr_yukle("train")
    rng = random.Random(seed)
    rng.shuffle(hepsi)
    secilen, atilan = [], 0
    sayac = {True: 0, False: 0}
    hedef = {True: n_cevapli, False: n_cevapsiz}
    for o in hepsi:
        var = o["cevap"] is not None
        if sayac[var] >= hedef[var]:
            continue
        if tok is not None:
            hedef_metin = o["cevap"] if var else CEVAP_YOK
            uzunluk = len(tok(sohbet(tok, o["soru"], [o["metin"]]) + hedef_metin + "<|im_end|>",
                              add_special_tokens=False).input_ids)
            if uzunluk > max_uzunluk:
                atilan += 1
                continue
        secilen.append(o)
        sayac[var] += 1
        if sayac[True] >= n_cevapli and sayac[False] >= n_cevapsiz:
            break
    rng.shuffle(secilen)
    return secilen, atilan


def dogrulama_kumesi(n=300, seed=0):
    hepsi = squad_tr_yukle("dev")
    random.Random(seed).shuffle(hepsi)
    return hepsi[:n]


# olcutler squad degerlendirme betigine benziyor, turkce kucuk harf ile
NOKTALAMA = set(string.punctuation) | {"’", "‘", "“", "”", "«", "»", "…", "–", "—"}


def normal(s):
    s = kucuk(s)
    s = "".join(" " if ch in NOKTALAMA else ch for ch in s)
    return " ".join(s.split())


def kesme_normal(s):
    # ozel isim ve sayilardaki kesme ekini atiyorum: istanbul'da -> istanbul, 1990'larin -> 1990
    s = re.sub(r"(\w)['’]\w+", r"\1", kucuk(s))
    return normal(s)


RET_KALIPLARI = ["metinde cevap yok", "cevap yok", "bilmiyorum", "metinde yok", "belirtilmemiş",
                 "bilgi yok", "yer almıyor", "bulunmuyor"]


def ret_mi(tahmin):
    n = normal(tahmin)
    return n == "" or any(k in n for k in RET_KALIPLARI)


def f1(tahmin, gercek):
    t, g = normal(tahmin).split(), normal(gercek).split()
    if not t or not g:
        return float(t == g)
    ortak = {}
    for w in t:
        ortak[w] = min(t.count(w), g.count(w))
    n = sum(ortak.values())
    if n == 0:
        return 0.0
    p, r = n / len(t), n / len(g)
    return 2 * p * r / (p + r)


def puanla(tahmin, gercek):
    if ret_mi(tahmin):
        return {"em": 0.0, "f1": 0.0, "em_kesme": 0.0, "ret": 1.0}
    return {"em": float(normal(tahmin) == normal(gercek)), "f1": f1(tahmin, gercek),
            "em_kesme": float(kesme_normal(tahmin) == kesme_normal(gercek)), "ret": 0.0}


if __name__ == "__main__":
    p, s = xquad_yukle()
    for taraf in ["ayar", "test"]:
        print(taraf, len({x["makale"] for x in p if x["taraf"] == taraf}), "makale",
              sum(x["taraf"] == taraf for x in p), "paragraf", sum(x["taraf"] == taraf for x in s), "soru")
    tr = squad_tr_yukle("train")
    print("squad-tr train hizali", len(tr), "cevapsiz", sum(o["cevap"] is None for o in tr))
