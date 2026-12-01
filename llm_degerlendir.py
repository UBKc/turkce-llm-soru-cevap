import argparse
import statistics
import time

import torch
from peft import PeftModel
from transformers import AutoTokenizer, GenerationConfig

from llm_egitim import model_yukle
from olcum import KOSULLAR, baglamlar, kaydet, temizle
from veri import KLASOR, sohbet, xquad_yukle


@torch.no_grad()
def uret(model, tok, istemler, ayar, butce=8192):
    kod = [tok(x, add_special_tokens=False).input_ids for x in istemler]
    sira = sorted(range(len(kod)), key=lambda i: len(kod[i]))
    ciktilar = [None] * len(kod)
    i = 0
    while i < len(sira):
        # token butcesine gore batch, uzun istemlerde 4 gb'yi asmasin
        j = i + 1
        while j < len(sira) and len(kod[sira[j]]) * (j - i + 1) <= butce and j - i < 32:
            j += 1
        idx = sira[i:j]
        L = max(len(kod[k]) for k in idx)
        ids = torch.full((len(idx), L), tok.pad_token_id, dtype=torch.long)
        mask = torch.zeros((len(idx), L), dtype=torch.long)
        for b, k in enumerate(idx):
            ids[b, L - len(kod[k]):] = torch.tensor(kod[k])
            mask[b, L - len(kod[k]):] = 1
        out = model.generate(input_ids=ids.to(model.device), attention_mask=mask.to(model.device), generation_config=ayar)
        for b, k in enumerate(idx):
            ciktilar[k] = tok.decode(out[b, L:], skip_special_tokens=True)
        i = j
    return ciktilar


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-0.6B")
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--ad", required=True)
    ap.add_argument("--dort_bit", action="store_true")
    ap.add_argument("--taraf", default="test")
    ap.add_argument("--kosullar", default=",".join(KOSULLAR))
    ap.add_argument("--hiz", type=int, default=0)
    ap.add_argument("--sinir", type=int, default=0)
    ap.add_argument("--klasor", default="sonuclar")
    ap.add_argument("--birlestir", action="store_true")
    a = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(a.model)
    model = model_yukle(a.model, a.dort_bit)
    if a.adapter:
        model = PeftModel.from_pretrained(model, KLASOR / "model" / a.adapter)
        if a.birlestir:
            # lora katmanlari ayri calisinca her token'da ek is cikiyor, hiz icin agirliklara gomuyorum
            model = model.merge_and_unload()
    model.eval()
    ayar = GenerationConfig(max_new_tokens=48, do_sample=False, pad_token_id=tok.pad_token_id,
                            eos_token_id=[tok.convert_tokens_to_ids("<|im_end|>"), tok.eos_token_id])

    paragraflar, sorular = xquad_yukle()
    sorular = [s for s in sorular if s["taraf"] == a.taraf]
    if a.sinir:
        sorular = sorular[:a.sinir]

    if a.hiz:
        # batch 1, ilk 5 isinma, sonra ortanca; altin paragraf kosulu
        b = baglamlar(sorular, paragraflar, "altin")
        sureler = []
        torch.cuda.reset_peak_memory_stats()
        for i in range(a.hiz + 5):
            torch.cuda.synchronize()
            t = time.perf_counter()
            uret(model, tok, [sohbet(tok, sorular[i]["soru"], b[i])], ayar)
            torch.cuda.synchronize()
            if i >= 5:
                sureler.append((time.perf_counter() - t) * 1000)
        print(f"{a.ad} ortanca {statistics.median(sureler):.1f} ms, en yuksek vram "
              f"{torch.cuda.max_memory_allocated() / 2**30:.2f} GB", flush=True)
        (KLASOR / "sonuclar" / f"hiz_{a.ad}{'_birlesik' if a.birlestir else ''}.json").write_text(
            f'{{"ms": {statistics.median(sureler):.2f}, "vram_gb": {torch.cuda.max_memory_allocated() / 2**30:.3f}, '
            f'"n": {len(sureler)}}}', encoding="utf-8")
        return

    tahminler = {}
    for kosul in a.kosullar.split(","):
        b = baglamlar(sorular, paragraflar, kosul)
        t = time.time()
        ham = uret(model, tok, [sohbet(tok, s["soru"], m) for s, m in zip(sorular, b)], ayar)
        print(f"{kosul}: {len(ham)} soru {time.time() - t:.0f} sn", flush=True)
        tahminler[kosul] = [{"id": s["id"], "ham": h, "tahmin": temizle(h)} for s, h in zip(sorular, ham)]
    kaydet(a.ad, a.taraf, tahminler, sinir=a.sinir, klasor=KLASOR / a.klasor)


if __name__ == "__main__":
    main()
