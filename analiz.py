import json
import re

import matplotlib.pyplot as plt
import numpy as np
from transformers import AutoTokenizer

from veri import KLASOR, istem, kucuk, normal, puanla, xquad_yukle

SONUC = KLASOR / "sonuclar"
MODELLER = [
    ("BERTurk çıkarımsal", ["bert_s0", "bert_s1"]),
    ("Qwen3-0.6B sıfır atış", ["qwen06_sifir"]),
    ("Qwen3-1.7B sıfır atış", ["qwen17_sifir"]),
    ("Qwen3-0.6B + LoRA", ["qwen06_lora_s0", "qwen06_lora_s1"]),
    ("Qwen3-1.7B + QLoRA", ["qwen17_qlora_s0", "qwen17_qlora_s1"]),
]


def oku(ad, taraf="test"):
    yol = SONUC / f"olcut_{ad}_{taraf}.json"
    return json.loads(yol.read_text(encoding="utf-8")) if yol.exists() else None


def detay(ad):
    return json.loads((SONUC / "tahmin" / f"{ad}_test.json").read_text(encoding="utf-8"))


def soru_turu(s):
    s = kucuk(s)
    if re.search(r"\bkaç\b|ne kadar|yüzde", s):
        return "sayı (kaç, ne kadar)"
    if re.search(r"ne zaman|hangi yıl|hangi tarih|yılında|hangi yüzyıl|hangi ay", s):
        return "zaman"
    if re.search(r"\bkim(in|e|i|den|le|ler)?\b", s):
        return "kişi (kim)"
    if re.search(r"nerede|nereye|nereden|neresi|hangi şehir|hangi ülke", s):
        return "yer"
    if re.search(r"neden|niçin|niye|nasıl", s):
        return "neden / nasıl"
    return "diğer (ne, hangi)"


def ek_farki(tahmin, gercek):
    t, g = normal(tahmin).split(), normal(gercek).split()
    return any(len(a) >= 4 and len(b) >= 4 and a[:4] == b[:4] for a in t for b in g)


def ana_tablo():
    tablo = {}
    for etiket, adlar in MODELLER:
        satirlar = [oku(a) for a in adlar if oku(a)]
        if not satirlar:
            continue
        r = {}
        for kosul, olcutler in [("kapali", ["f1", "ret"]), ("altin", ["em", "f1", "em_kesme", "ret", "metinde"]),
                                ("rag", ["em", "f1", "ret"]), ("yanlis", ["ret", "metinde"])]:
            for o in olcutler:
                degerler = [s[kosul][o] for s in satirlar if kosul in s]
                if degerler:
                    r[f"{kosul}_{o}"] = [float(np.mean(degerler)), float(np.std(degerler)), degerler]
        hiz = SONUC / f"hiz_{adlar[0]}.json"
        if hiz.exists():
            h = json.loads(hiz.read_text(encoding="utf-8"))
            r["ms"], r["vram_gb"] = h["ms"], h["vram_gb"]
        elif "ms" in satirlar[0]:
            r["ms"] = satirlar[0]["ms"]
        tablo[etiket] = r
    return tablo


def analiz(sorular, paragraflar):
    arama = json.loads((SONUC / "arama.json").read_text(encoding="utf-8"))
    soru = {s["id"]: s for s in sorular}
    sonuc = {}
    for ad in ["bert_s0", "qwen17_sifir", "qwen17_qlora_s0", "qwen06_lora_s0"]:
        d = detay(ad)
        a = {}
        turler = {}
        for x in d["altin"]:
            turler.setdefault(soru_turu(soru[x["id"]]["soru"]), []).append(x["f1"])
        a["soru_turu"] = {t: [len(v), float(np.mean(v))] for t, v in sorted(turler.items())}
        kismi = [x for x in d["altin"] if not x["ret"] and x["em"] == 0 and x["f1"] > 0]
        uzun = sum(len(normal(x["tahmin"]).split()) > len(normal(soru[x["id"]]["cevap"]).split()) for x in kismi)
        a["kismi"] = {"n": len(kismi), "kesme_ile_dogru": sum(x["em_kesme"] for x in kismi), "daha_uzun": uzun,
                      "daha_kisa_ya_da_esit": len(kismi) - uzun}
        # f1 sifir ama ayni koke benzeyen kelime var: karbon / karbonun gibi, turkce ekler yuzunden
        sifir = [x for x in d["altin"] if not x["ret"] and x["f1"] == 0]
        a["sifir_ama_ek_farki"] = [len(sifir), sum(ek_farki(x["tahmin"], soru[x["id"]]["cevap"]) for x in sifir)]
        # rag: arama mi kacirdi, uretim mi
        altin = {x["id"]: x for x in d["altin"]}
        icinde = [x for x in d["rag"] if soru[x["id"]]["paragraf"] in arama[x["id"]]["rag"]]
        disinda = [x for x in d["rag"] if soru[x["id"]]["paragraf"] not in arama[x["id"]]["rag"]]
        birinci = [x for x in d["rag"] if arama[x["id"]]["rag"][0] == soru[x["id"]]["paragraf"]]
        a["rag"] = {"altin_ilk3te": [len(icinde), float(np.mean([x["f1"] for x in icinde]))],
                    "altin_ilk3_disinda": [len(disinda), float(np.mean([x["f1"] for x in disinda])) if disinda else None],
                    "altin_birinci": [len(birinci), float(np.mean([x["f1"] for x in birinci]))],
                    "altinda_dogru_ragda_yanlis": sum(altin[x["id"]]["em"] == 1 and x["em"] == 0 for x in d["rag"]),
                    "altinda_yanlis_ragda_dogru": sum(altin[x["id"]]["em"] == 0 and x["em"] == 1 for x in d["rag"])}
        cevap = [x for x in d["yanlis"] if not x["ret"]]
        a["yanlis"] = {"cevap_verdi": len(cevap), "metinden": sum(x["metinde"] for x in cevap),
                       "gercek_cevaba_yakin": sum(x["f1"] >= 0.5 for x in cevap)}
        if "kapali" in d:
            k = [x for x in d["kapali"] if not x["ret"]]
            a["kapali"] = {"cevap_verdi": len(k), "dogru_em": sum(x["em"] for x in k),
                           "f1_cevaplananlarda": float(np.mean([x["f1"] for x in k])) if k else None}
        sonuc[ad] = a

    b = {x["id"]: x["em"] for x in detay("bert_s0")["altin"]}
    q = {x["id"]: x["em"] for x in detay("qwen17_qlora_s0")["altin"]}
    sonuc["ayrisma_em"] = {"ikisi_dogru": sum(b[i] and q[i] for i in b), "sadece_bert": sum(b[i] and not q[i] for i in b),
                           "sadece_qwen17_qlora": sum(q[i] and not b[i] for i in b),
                           "ikisi_yanlis": sum(not b[i] and not q[i] for i in b)}
    return sonuc


def kapali_talimat():
    # model talimati aynen tekrar edince icindeki "Bilmiyorum" yuzunden reddetme sayiliyor, onlari ayiriyorum
    talimat = istem("", []).split("\n")[0]
    sonuc = {}
    for etiket, adlar in MODELLER[1:]:
        r = {}
        for ad in adlar:
            d = detay(ad)["kapali"]
            ret, tekrar = int(sum(x["ret"] for x in d)), sum(x["tahmin"] == talimat for x in d)
            r[ad] = {"ret": ret, "talimat_tekrari": tekrar, "talimatsiz_ret": (ret - tekrar) / len(d)}
        r["ortalama"] = float(np.mean([v["talimatsiz_ret"] for v in r.values()]))
        sonuc[etiket] = r
    return sonuc


def token_ortalama():
    # hiz olcumundeki 100 soru (ilk 5 isinma), bitis token'i dahil; iki qwen3'un tokenizer'i ayni
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B")
    return {ad: float(np.mean([len(tok(x["ham"], add_special_tokens=False).input_ids) + 1 for x in detay(ad)["altin"][5:105]]))
            for ad in ["qwen06_sifir", "qwen17_sifir", "qwen06_lora_s0", "qwen17_qlora_s0"]}


def ornekler(sorular, paragraflar):
    soru = {s["id"]: s for s in sorular}
    d = {ad: detay(ad) for ad in ["bert_s0", "qwen17_sifir", "qwen17_qlora_s0"]}
    satir = []
    for kosul in ["altin", "yanlis"]:
        satir.append(f"===== {kosul} =====")
        for i in range(0, 555, 37):
            x = d["qwen17_qlora_s0"][kosul][i]
            s = soru[x["id"]]
            satir.append(f"soru: {s['soru']}\n  gercek: {s['cevap']}\n  bert: {d['bert_s0'][kosul][i]['tahmin']!r}"
                         f"\n  1.7B sifir: {d['qwen17_sifir'][kosul][i]['tahmin']!r}\n  1.7B qlora: {x['tahmin']!r}")
    (SONUC / "ornekler.txt").write_text("\n".join(satir), encoding="utf-8")


def bert_egri(sorular):
    # bert'in bos cevap esigini degistirince altin f1 ile yanlis paragrafta reddetme nasil degisiyor
    # ana tablodaki esik ayar tarafinda secildi, bu egri sadece dengeyi gostermek icin
    gercek = {s["id"]: s["cevap"] for s in sorular}
    egri = []
    for t in [-4, -3, -2, -1, 0, 1, 2, 3, 4, 6, 1e9]:
        satir = {"esik": t}
        for kosul in ["altin", "rag", "yanlis"]:
            f1s, rets = [], []
            for ad in ["bert_s0", "bert_s1"]:
                d = detay(ad)[kosul]
                p = [puanla("" if x["fark"] > t else x["ham"], gercek[x["id"]]) for x in d]
                f1s.append(np.mean([x["f1"] for x in p]))
                rets.append(np.mean([x["ret"] for x in p]))
            satir[f"{kosul}_f1"], satir[f"{kosul}_ret"] = float(np.mean(f1s)), float(np.mean(rets))
        egri.append(satir)
    return egri


def denge_grafigi(tablo, egri):
    # x: yanlis paragrafta reddetme, y: altin paragraf f1; sag ust kose iyi
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot([e["yanlis_ret"] for e in egri], [e["altin_f1"] for e in egri], color="#2a78d6", linewidth=2,
            marker="o", markersize=5, label="BERTurk, eşik değişince")
    # etiketler cizgiyle cakismasin diye her birinin yerini elle verdim
    esik_yeri = {-4: (6, -14), 0: (8, 4), 4: (6, -14), 1e9: (6, -14)}
    for e in egri:
        if e["esik"] in esik_yeri:
            ad = "eşik yok" if e["esik"] == 1e9 else f"eşik {e['esik']:g}"
            ax.annotate(ad, (e["yanlis_ret"], e["altin_f1"]), textcoords="offset points", xytext=esik_yeri[e["esik"]],
                        fontsize=8, color="#52514e")
    b = tablo["BERTurk çıkarımsal"]
    ax.plot(b["yanlis_ret"][0], b["altin_f1"][0], "o", markersize=12, markerfacecolor="none",
            markeredgecolor="#2a78d6", markeredgewidth=2)
    ax.annotate("ayarda seçilen eşik\n(ana tablodaki BERTurk)", (b["yanlis_ret"][0], b["altin_f1"][0]),
                textcoords="offset points", xytext=(-14, -30), ha="right", fontsize=8, color="#52514e",
                arrowprops={"arrowstyle": "-", "color": "#b8b7b1", "linewidth": 0.8})
    model_yeri = {"Qwen3-1.7B + QLoRA": ((8, 4), "left"), "Qwen3-0.6B + LoRA": ((-70, -50), "right"),
                  "Qwen3-1.7B sıfır atış": ((-10, -14), "right"), "Qwen3-0.6B sıfır atış": ((8, 4), "left")}
    ilk = True
    for etiket, r in tablo.items():
        if etiket.startswith("BERTurk") or "yanlis_ret" not in r:
            continue
        x, y = r["yanlis_ret"][0], r["altin_f1"][0]
        ax.plot(x, y, "o", color="#eb6834", markersize=9, markeredgecolor="white", markeredgewidth=2,
                label="Qwen3 modelleri" if ilk else None)
        ilk = False
        yer, hiza = model_yeri.get(etiket, ((8, 4), "left"))
        ok = {"arrowstyle": "-", "color": "#b8b7b1", "linewidth": 0.8} if abs(yer[0]) > 20 else None
        ax.annotate(etiket, (x, y), textcoords="offset points", xytext=yer, ha=hiza, fontsize=9, color="#0b0b0b",
                    arrowprops=ok)
    ax.set_xlabel("Yanlış paragrafta doğru reddetme", color="#52514e")
    ax.set_ylabel("Altın paragrafta F1", color="#52514e")
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(0, 0.8)
    ax.grid(color="#e4e3df", linewidth=0.8)
    ax.set_axisbelow(True)
    for k in ["top", "right"]:
        ax.spines[k].set_visible(False)
    ax.spines["left"].set_color("#b8b7b1")
    ax.spines["bottom"].set_color("#b8b7b1")
    ax.tick_params(colors="#52514e", length=0)
    ax.legend(frameon=False, loc="lower left", fontsize=9)
    fig.tight_layout()
    fig.savefig(SONUC / "denge.png", dpi=150, facecolor="white")


def grafik(tablo):
    # her olcut ayri panel, hepsi 0-1 arasi oran; tek eksen, tek renk, model adlari solda
    paneller = [("altin_f1", "Altın paragraf: F1"), ("rag_f1", "RAG (ilk 3 paragraf): F1"),
                ("yanlis_ret", "Yanlış paragraf: doğru reddetme")]
    adlar = list(tablo)[::-1]
    fig, eksen = plt.subplots(1, 3, figsize=(13, 3.8), sharey=True)
    for ax, (anahtar, baslik) in zip(eksen, paneller):
        deger = [tablo[a][anahtar][0] if anahtar in tablo[a] else 0 for a in adlar]
        hata = [tablo[a][anahtar][1] if anahtar in tablo[a] else 0 for a in adlar]
        # hata cubugu sadece iki seed'i olan modellerde, std iki seed arasindaki fark
        ax.barh(range(len(adlar)), deger, height=0.55, color="#2a78d6",
                xerr=[h if h > 0 else np.nan for h in hata], error_kw={"ecolor": "#52514e", "elinewidth": 1, "capsize": 2})
        for y, v in enumerate(deger):
            ax.text(v + 0.035, y, f"{v:.3f}", va="center", fontsize=9, color="#0b0b0b")
        ax.set_xlim(0, 1.12)
        ax.set_title(baslik, fontsize=11, color="#0b0b0b", loc="left")
        ax.grid(axis="x", color="#e4e3df", linewidth=0.8)
        ax.set_axisbelow(True)
        for k in ["top", "right", "left"]:
            ax.spines[k].set_visible(False)
        ax.spines["bottom"].set_color("#b8b7b1")
        ax.tick_params(colors="#52514e", length=0)
    eksen[0].set_yticks(range(len(adlar)))
    eksen[0].set_yticklabels(adlar, fontsize=10, color="#0b0b0b")
    fig.tight_layout()
    fig.savefig(SONUC / "karsilastirma.png", dpi=150, facecolor="white")


def main():
    paragraflar, sorular = xquad_yukle()
    test = [s for s in sorular if s["taraf"] == "test"]
    tablo = ana_tablo()
    for etiket, r in tablo.items():
        print(f"{etiket:24s} " + " ".join(f"{k}={v[0]:.4f}" for k, v in r.items() if isinstance(v, list)))
    a = analiz(test, paragraflar)
    print(json.dumps(a, ensure_ascii=False, indent=1))
    egri = bert_egri(test)
    for e in egri:
        print(" ".join(f"{k}={v:.3f}" for k, v in e.items()))
    ornekler(test, paragraflar)
    grafik(tablo)
    denge_grafigi(tablo, egri)
    (SONUC / "analiz.json").write_text(json.dumps({"tablo": tablo, "analiz": a, "bert_egri": egri,
                                                   "kapali_talimat": kapali_talimat(), "token_ortalama": token_ortalama()},
                                                  ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
