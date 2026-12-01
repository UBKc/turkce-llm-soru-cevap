import json

import numpy as np

from veri import KLASOR, normal, puanla, xquad_yukle

KOSULLAR = ["kapali", "altin", "rag", "yanlis"]


def baglamlar(sorular, paragraflar, kosul):
    arama = json.loads((KLASOR / "sonuclar" / "arama.json").read_text(encoding="utf-8"))
    metin = [p["metin"] for p in paragraflar]
    if kosul == "kapali":
        return [[] for _ in sorular]
    if kosul == "altin":
        return [[metin[s["paragraf"]]] for s in sorular]
    if kosul == "rag":
        return [[metin[j] for j in arama[s["id"]]["rag"]] for s in sorular]
    return [[metin[arama[s["id"]]["yanlis"]]] for s in sorular]


def ozetle(sorular, baglam, tahminler, kosul):
    satirlar = []
    for s, b, t in zip(sorular, baglam, tahminler):
        p = puanla(t, s["cevap"])
        # sadakat: cevap verilen metinde birebir geciyor mu
        p["metinde"] = float(bool(b) and not p["ret"] and normal(t) in normal(" ".join(b)))
        satirlar.append(p)
    o = {k: float(np.mean([x[k] for x in satirlar])) for k in satirlar[0]}
    cevaplanan = [x for x in satirlar if not x["ret"]]
    o["metinde"] = float(np.mean([x["metinde"] for x in cevaplanan])) if cevaplanan else 0.0
    o["n"] = len(satirlar)
    return o, satirlar


def temizle(s):
    # satirlari birlestirip "Cevap:" on ekini atiyorum; butun llm'lere ayni islem
    # once ilk satiri aliyordum, ayar tarafinda cevabin ikinci satirda kaldigi ornekler cikti
    s = " ".join(x.strip() for x in s.splitlines() if x.strip())
    if s.lower().startswith("cevap:"):
        s = s[6:].strip()
    return s


def kaydet(ad, taraf, tahminler, ekstra=None, sinir=0, klasor=None):
    klasor = klasor or KLASOR / "sonuclar"
    paragraflar, sorular = xquad_yukle()
    sorular = [s for s in sorular if s["taraf"] == taraf]
    if sinir:
        sorular = sorular[:sinir]
    sonuc, detay = {}, {}
    for kosul, t in tahminler.items():
        o, satir = ozetle(sorular, baglamlar(sorular, paragraflar, kosul), [x["tahmin"] for x in t], kosul)
        sonuc[kosul] = o
        detay[kosul] = [dict(x, **y) for x, y in zip(t, satir)]
        print(f"{ad} {taraf} {kosul:7s} EM {o['em']:.4f} F1 {o['f1']:.4f} EM(kesme) {o['em_kesme']:.4f} "
              f"ret {o['ret']:.4f} metinde {o['metinde']:.4f}", flush=True)
    if ekstra:
        sonuc.update(ekstra)
    (klasor / "tahmin").mkdir(parents=True, exist_ok=True)
    (klasor / "tahmin" / f"{ad}_{taraf}.json").write_text(
        json.dumps(detay, ensure_ascii=False, indent=0), encoding="utf-8")
    (klasor / f"olcut_{ad}_{taraf}.json").write_text(
        json.dumps(sonuc, ensure_ascii=False, indent=1), encoding="utf-8")
    return sonuc


if __name__ == "__main__":
    # kurallar degisirse kaydedilmis ham ciktilardan yeniden puanliyorum, modeli tekrar calistirmadan
    import sys
    from pathlib import Path
    klasor = Path(sys.argv[1]) if len(sys.argv) > 1 else KLASOR / "sonuclar"
    for yol in sorted((klasor / "tahmin").glob("*.json")):
        ad, taraf = yol.stem.rsplit("_", 1)
        d = json.loads(yol.read_text(encoding="utf-8"))
        eski = klasor / f"olcut_{ad}_{taraf}.json"
        ekstra = {k: v for k, v in json.loads(eski.read_text(encoding="utf-8")).items() if k not in KOSULLAR}
        if not ad.startswith("bert"):
            for liste in d.values():
                for x in liste:
                    x["tahmin"] = temizle(x["ham"])
        tahminler = {k: [{a: x[a] for a in x if a in ("id", "ham", "fark", "tahmin")} for x in v] for k, v in d.items()}
        kaydet(ad, taraf, tahminler, ekstra, klasor=klasor)
