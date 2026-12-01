import argparse
import random
import statistics
import time

import numpy as np
import torch
from transformers import AutoModelForQuestionAnswering, AutoTokenizer, get_linear_schedule_with_warmup

from olcum import baglamlar, kaydet
from veri import KLASOR, egitim_kumesi, puanla, xquad_yukle

AD = "dbmdz/bert-base-turkish-cased"
MAKS, KAYMA, CEVAP_MAKS = 384, 128, 30


def ozellikler(tok, ornekler):
    enc = tok([o["soru"] for o in ornekler], [o["metin"] for o in ornekler], truncation="only_second",
              max_length=MAKS, stride=KAYMA, return_overflowing_tokens=True, return_offsets_mapping=True,
              padding="max_length")
    bas, son = [], []
    for i, ofs in enumerate(enc["offset_mapping"]):
        o = ornekler[enc["overflow_to_sample_mapping"][i]]
        seq = enc.sequence_ids(i)
        ilk = seq.index(1)
        sonuncu = len(seq) - 1 - seq[::-1].index(1)
        # cevapsiz soru ya da cevabin bu pencerede olmamasi: [CLS] konumu
        if o["cevap"] is None or not (ofs[ilk][0] <= o["bas"] and ofs[sonuncu][1] >= o["bas"] + len(o["cevap"])):
            bas.append(0)
            son.append(0)
            continue
        cb, cs = o["bas"], o["bas"] + len(o["cevap"])
        s = ilk
        while s <= sonuncu and ofs[s][0] <= cb:
            s += 1
        e = sonuncu
        while e >= ilk and ofs[e][1] >= cs:
            e -= 1
        bas.append(s - 1)
        son.append(e + 1)
    return enc, bas, son


@torch.no_grad()
def cevapla(model, tok, soru, metinler):
    # her paragrafi ayri pencere olarak veriyorum, en iyi araligi hepsinin icinden seciyorum
    enc = tok([soru] * len(metinler), metinler, truncation="only_second", max_length=MAKS, stride=KAYMA,
              return_overflowing_tokens=True, return_offsets_mapping=True, padding="longest", return_tensors="pt")
    eslesme = enc.pop("overflow_to_sample_mapping").tolist()
    ofs = enc.pop("offset_mapping").tolist()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        out = model(**{k: v.cuda() for k, v in enc.items()})
    bl = out.start_logits.float().cpu().numpy()
    sl = out.end_logits.float().cpu().numpy()
    bos = min(bl[i, 0] + sl[i, 0] for i in range(len(bl)))
    en_iyi, cevap = -1e9, ""
    for i in range(len(bl)):
        seq = enc.sequence_ids(i)
        for b in np.argsort(-bl[i])[:20]:
            for e in np.argsort(-sl[i])[:20]:
                if seq[b] != 1 or seq[e] != 1 or e < b or e - b + 1 > CEVAP_MAKS:
                    continue
                if bl[i, b] + sl[i, e] > en_iyi:
                    en_iyi = bl[i, b] + sl[i, e]
                    cevap = metinler[eslesme[i]][ofs[i][b][0]:ofs[i][e][1]]
    return cevap, float(bos - en_iyi)


def kosul_calistir(model, tok, sorular, paragraflar, kosul):
    b = baglamlar(sorular, paragraflar, kosul)
    return [cevapla(model, tok, s["soru"], m) for s, m in zip(sorular, b)]


def esik_sec(sorular, altin, yanlis):
    # bos cevap esigini ayar tarafinda seciyorum: altin f1 ile yanlis paragrafta reddetmenin ortalamasi
    adaylar = sorted({f for _, f in altin} | {f for _, f in yanlis})
    en_iyi, esik = -1.0, 0.0
    for t in adaylar[::max(1, len(adaylar) // 400)] + [0.0]:
        f1 = np.mean([puanla("" if f > t else c, s["cevap"])["f1"] for s, (c, f) in zip(sorular, altin)])
        ret = np.mean([f > t for _, f in yanlis])
        if (f1 + ret) / 2 > en_iyi:
            en_iyi, esik = (f1 + ret) / 2, t
    return esik


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epoch", type=int, default=3)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--sadece_degerlendir", action="store_true")
    ap.add_argument("--klasor", default="sonuclar")
    a = ap.parse_args()
    klasor = KLASOR / a.klasor
    random.seed(a.seed)
    torch.manual_seed(a.seed)
    ad = f"bert_s{a.seed}"

    tok = AutoTokenizer.from_pretrained(AD)
    if a.sadece_degerlendir:
        model = AutoModelForQuestionAnswering.from_pretrained(KLASOR / "model" / ad).cuda()
        degerlendir(model, tok, ad, klasor, {})
        return

    # llm'lerle ayni 6000 ornek, secim qwen tokenizer'inin 512 sinirina gore yapildi
    egitim, _ = egitim_kumesi(AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B"))
    enc, bas, son = ozellikler(tok, egitim)
    n = len(bas)
    print(f"{len(egitim)} ornek, {n} pencere", flush=True)
    girdi = {k: torch.tensor(enc[k]) for k in ["input_ids", "token_type_ids", "attention_mask"]}
    bas, son = torch.tensor(bas), torch.tensor(son)

    model = AutoModelForQuestionAnswering.from_pretrained(AD).cuda()
    mikro, biriktir = 8, 2
    adim_say = a.epoch * ((n + mikro * biriktir - 1) // (mikro * biriktir))
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
    plan = get_linear_schedule_with_warmup(opt, int(0.1 * adim_say), adim_say)
    t0 = time.time()
    kayiplar = []
    model.train()
    for ep in range(a.epoch):
        sira = torch.randperm(n)
        for m in range(0, n, mikro):
            idx = sira[m:m + mikro]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = model(**{k: v[idx].cuda() for k, v in girdi.items()},
                            start_positions=bas[idx].cuda(), end_positions=son[idx].cuda())
            (out.loss / biriktir).backward()
            kayiplar.append(out.loss.item())
            if (m // mikro + 1) % biriktir == 0 or m + mikro >= n:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                plan.step()
                opt.zero_grad(set_to_none=True)
        print(f"epoch {ep + 1} kayip {np.mean(kayiplar[-200:]):.4f} {(time.time() - t0) / 60:.1f} dk", flush=True)
    sure = (time.time() - t0) / 60
    vram = torch.cuda.max_memory_allocated() / 2**30
    model.save_pretrained(KLASOR / "model" / ad)
    degerlendir(model, tok, ad, klasor, {"egitim_dk": sure, "egitim_vram_gb": vram, "pencere": n,
                                         "kayip": kayiplar[::10]})


def degerlendir(model, tok, ad, klasor, ekstra):
    model.eval()
    paragraflar, sorular = xquad_yukle()
    ayar = [s for s in sorular if s["taraf"] == "ayar"]
    test = [s for s in sorular if s["taraf"] == "test"]
    a_altin = kosul_calistir(model, tok, ayar, paragraflar, "altin")
    a_yanlis = kosul_calistir(model, tok, ayar, paragraflar, "yanlis")
    esik = esik_sec(ayar, a_altin, a_yanlis)
    print(f"esik {esik:.3f}", flush=True)

    def tahmin(liste, ids):
        return [{"id": i, "ham": c, "fark": f, "tahmin": "" if f > esik else c} for i, (c, f) in zip(ids, liste)]

    kaydet(ad, "ayar", {"altin": tahmin(a_altin, [s["id"] for s in ayar]),
                        "yanlis": tahmin(a_yanlis, [s["id"] for s in ayar])}, {"esik": esik}, klasor=klasor)
    sonuc = {}
    for kosul in ["altin", "rag", "yanlis"]:
        sonuc[kosul] = tahmin(kosul_calistir(model, tok, test, paragraflar, kosul), [s["id"] for s in test])

    # batch 1 hiz, altin paragraf, ilk 5 isinma
    b = baglamlar(test, paragraflar, "altin")
    sureler = []
    for i in range(105):
        torch.cuda.synchronize()
        t = time.perf_counter()
        cevapla(model, tok, test[i]["soru"], b[i])
        torch.cuda.synchronize()
        if i >= 5:
            sureler.append((time.perf_counter() - t) * 1000)
    ekstra.update({"esik": esik, "ms": statistics.median(sureler)})
    kaydet(ad, "test", sonuc, ekstra, klasor=klasor)
    print(f"bitti, {statistics.median(sureler):.1f} ms/soru", flush=True)


if __name__ == "__main__":
    main()
