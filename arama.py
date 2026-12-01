import json

import numpy as np
import torch
from sentence_transformers import CrossEncoder, SentenceTransformer

from veri import KLASOR, normal, xquad_yukle

# turkce-anlamsal-arama'daki en iyi hat: e5-base ilk 20, bge-reranker ile yeniden siralama
ADAY = 20
RAG_K = 3


def main():
    paragraflar, sorular = xquad_yukle()
    metinler = [p["metin"] for p in paragraflar]

    e5 = SentenceTransformer("intfloat/multilingual-e5-base", device="cuda")
    e5.half()
    belge = e5.encode(["passage: " + m for m in metinler], batch_size=32,
                      normalize_embeddings=True, convert_to_numpy=True)
    soru = e5.encode(["query: " + s["soru"] for s in sorular], batch_size=64,
                     normalize_embeddings=True, convert_to_numpy=True)
    ilk = np.argsort(-(soru @ belge.T), axis=1, kind="stable")[:, :ADAY]
    del e5
    torch.cuda.empty_cache()

    rer = CrossEncoder("BAAI/bge-reranker-v2-m3", device="cuda", max_length=512)
    rer.model.half()
    kayit = {}
    for s, aday in zip(sorular, ilk):
        p = rer.predict([(s["soru"], metinler[j]) for j in aday], batch_size=ADAY)
        sira = [int(j) for j in aday[np.argsort(-p, kind="stable")]]
        # yanlis paragraf: cevabi icermeyen en ust siradaki paragraf, uydurma testi icin
        cevap = normal(s["cevap"])
        yanlis = next(j for j in sira if j != s["paragraf"] and cevap not in normal(metinler[j]))
        kayit[s["id"]] = {"sira": sira, "rag": sira[:RAG_K], "yanlis": yanlis}

    for taraf in ["ayar", "test"]:
        ss = [s for s in sorular if s["taraf"] == taraf]
        r1 = np.mean([kayit[s["id"]]["sira"][0] == s["paragraf"] for s in ss])
        rk = np.mean([s["paragraf"] in kayit[s["id"]]["rag"] for s in ss])
        ayni = np.mean([paragraflar[kayit[s["id"]]["yanlis"]]["makale"] == s["makale"] for s in ss])
        print(f"{taraf}: R@1 {r1:.4f}  R@{RAG_K} {rk:.4f}  yanlis paragraf ayni makaleden {ayni:.3f}")

    (KLASOR / "sonuclar").mkdir(exist_ok=True)
    (KLASOR / "sonuclar" / "arama.json").write_text(json.dumps(kayit, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
