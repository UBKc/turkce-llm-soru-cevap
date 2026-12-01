import argparse
import json
import math
import random
import time

import torch
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, get_linear_schedule_with_warmup

from veri import CEVAP_YOK, KLASOR, dogrulama_kumesi, egitim_kumesi, sohbet

KATMANLAR = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def model_yukle(ad, dort_bit):
    if dort_bit:
        q = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                               bnb_4bit_compute_dtype=torch.bfloat16)
        return AutoModelForCausalLM.from_pretrained(ad, quantization_config=q, dtype=torch.bfloat16, device_map="cuda")
    return AutoModelForCausalLM.from_pretrained(ad, dtype=torch.bfloat16, device_map="cuda")


def kodla(tok, o):
    p = tok(sohbet(tok, o["soru"], [o["metin"]]), add_special_tokens=False).input_ids
    c = tok((o["cevap"] if o["cevap"] is not None else CEVAP_YOK) + "<|im_end|>", add_special_tokens=False).input_ids
    return p, c


def gruplar(kodlar, mikro, rng):
    # benzer uzunluklari ayni gruba koyuyorum, dolgu az olsun diye
    sira = list(range(len(kodlar)))
    rng.shuffle(sira)
    mikrolar = []
    for i in range(0, len(sira), mikro * 16):
        parca = sorted(sira[i:i + mikro * 16], key=lambda j: len(kodlar[j][0]) + len(kodlar[j][1]))
        mikrolar += [parca[k:k + mikro] for k in range(0, len(parca), mikro)]
    rng.shuffle(mikrolar)
    return mikrolar


def kayip_hesapla(model, kodlar, idx, pad):
    # sola dolgu: cevaplar hep sonda kaliyor, cikis katmanini sadece son K konumda calistiriyorum
    # yoksa 151 bin kelimelik logit tensoru tek basina 4 gb'yi dolduruyor
    seqs = [kodlar[i][0] + kodlar[i][1] for i in idx]
    clen = [len(kodlar[i][1]) for i in idx]
    L = max(len(s) for s in seqs)
    K = max(clen) + 1
    ids = torch.full((len(seqs), L), pad, dtype=torch.long)
    mask = torch.zeros((len(seqs), L), dtype=torch.long)
    for b, s in enumerate(seqs):
        ids[b, L - len(s):] = torch.tensor(s)
        mask[b, L - len(s):] = 1
    ids, mask = ids.cuda(), mask.cuda()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        out = model(input_ids=ids, attention_mask=mask, logits_to_keep=K, use_cache=False)
    logit = out.logits[:, :-1].float()
    hedef = ids[:, L - K + 1:].clone()
    for b, n in enumerate(clen):
        hedef[b, :K - 1 - n] = -100
    return F.cross_entropy(logit.reshape(-1, logit.size(-1)), hedef.reshape(-1), ignore_index=-100)


@torch.no_grad()
def dogrulama_kaybi(model, kodlar, pad):
    model.eval()
    sira = sorted(range(len(kodlar)), key=lambda j: len(kodlar[j][0]))
    top, n = 0.0, 0
    for i in range(0, len(sira), 4):
        idx = sira[i:i + 4]
        top += kayip_hesapla(model, kodlar, idx, pad).item() * len(idx)
        n += len(idx)
    model.train()
    return top / n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-0.6B")
    ap.add_argument("--ad", required=True)
    ap.add_argument("--dort_bit", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--mikro", type=int, default=4)
    ap.add_argument("--biriktir", type=int, default=4)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--n_cevapli", type=int, default=4500)
    ap.add_argument("--n_cevapsiz", type=int, default=1500)
    ap.add_argument("--deneme", type=int, default=0)
    a = ap.parse_args()

    torch.manual_seed(a.seed)
    rng = random.Random(a.seed)
    tok = AutoTokenizer.from_pretrained(a.model)
    pad = tok.pad_token_id

    egitim, atilan = egitim_kumesi(tok, a.n_cevapli, a.n_cevapsiz)
    dogru = dogrulama_kumesi()
    e_kod = [kodla(tok, o) for o in egitim]
    d_kod = [kodla(tok, o) for o in dogru]
    print(f"egitim {len(egitim)} ornek (512 tokeni gecen {atilan} atildi), dogrulama {len(dogru)}", flush=True)

    model = model_yukle(a.model, a.dort_bit)
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    model = get_peft_model(model, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05,
                                             target_modules=KATMANLAR, task_type="CAUSAL_LM"))
    model.print_trainable_parameters()

    mikrolar = gruplar(e_kod, a.mikro, rng)
    adim_say = math.ceil(len(mikrolar) / a.biriktir)
    if a.deneme:
        mikrolar = mikrolar[:a.deneme * a.biriktir]
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=a.lr, weight_decay=0.0)
    plan = get_linear_schedule_with_warmup(opt, int(0.05 * adim_say), adim_say)

    gecmis, dogrulamalar = [], []
    kontrol = {round(adim_say * k / 4) for k in (1, 2, 3, 4)}
    torch.cuda.reset_peak_memory_stats()
    model.train()
    bas = time.time()
    biriken, adim = 0.0, 0
    for m, idx in enumerate(mikrolar):
        kayip = kayip_hesapla(model, e_kod, idx, pad) / a.biriktir
        kayip.backward()
        biriken += kayip.item()
        if (m + 1) % a.biriktir == 0 or m + 1 == len(mikrolar):
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
            opt.step()
            plan.step()
            opt.zero_grad(set_to_none=True)
            adim += 1
            gecmis.append(biriken)
            biriken = 0.0
            if adim % 10 == 0:
                gecen = time.time() - bas
                print(f"adim {adim}/{adim_say} kayip {sum(gecmis[-10:]) / 10:.4f} "
                      f"{gecen / adim:.2f} sn/adim vram {torch.cuda.max_memory_allocated() / 2**30:.2f} GB", flush=True)
            if adim in kontrol and not a.deneme:
                d = dogrulama_kaybi(model, d_kod, pad)
                dogrulamalar.append({"adim": adim, "kayip": d})
                print(f"  dogrulama kaybi {d:.4f}", flush=True)

    sure = time.time() - bas
    vram = torch.cuda.max_memory_allocated() / 2**30
    print(f"bitti {sure / 60:.1f} dk, en yuksek vram {vram:.2f} GB", flush=True)
    if a.deneme:
        return
    model.save_pretrained(KLASOR / "model" / a.ad)
    (KLASOR / "sonuclar").mkdir(exist_ok=True)
    (KLASOR / "sonuclar" / f"egitim_{a.ad}.json").write_text(json.dumps({
        "model": a.model, "dort_bit": a.dort_bit, "seed": a.seed, "ornek": len(egitim), "atilan": atilan,
        "etkin_batch": a.mikro * a.biriktir, "lr": a.lr, "adim": adim, "dakika": sure / 60, "vram_gb": vram,
        "kayip": gecmis, "dogrulama": dogrulamalar}, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
