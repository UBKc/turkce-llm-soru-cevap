# Türkçe Soru-Cevap: Küçük LLM'lere LoRA ve QLoRA İnce Ayarı

*Answer generation for Turkish RAG: Qwen3 0.6B and 1.7B fine-tuned with LoRA / QLoRA on a 4 GB laptop GPU (6,000 SQuAD-TR examples, 23-40 minutes each) and compared with an extractive BERTurk model trained on the same data, on XQuAD-tr. With the correct paragraph, F1 goes from 0.28 (zero-shot 1.7B) to 0.64 (1.7B QLoRA); at the same refusal rate on paragraphs that do not contain the answer, BERTurk reaches about 0.52. Fine-tuning also made the models answer more often when given no context at all.*

Önceki projemde ([turkce-anlamsal-arama](https://github.com/UBKc/turkce-anlamsal-arama)) RAG'in arama adımını ölçmüştüm: soruya cevap olan paragrafı bulmak. Bu projede ikinci adıma geçtim: bulunan metinden cevabı üretmek. Küçük açık kaynak dil modellerini (Qwen3 0.6B ve 1.7B) 4 GB'lık dizüstü ekran kartımda LoRA ve QLoRA ile ince ayarladım ve klasik yöntemle, yani metinden cevap aralığını seçen BERTurk modeliyle karşılaştırdım. Cevap verilen metinde yokken modelin "yok" deyip demediğini, yani uydurup uydurmadığını da ayrıca ölçtüm.

## Veri

- **Eğitim: [SQuAD-TR](https://github.com/boun-tabi/squad-tr)** (Boğaziçi Üniversitesi TABILAB). SQuAD 2.0'ın Türkçe'ye makine çevirisi: 104.791 soru, 43.498'i cevapsız (cevabı paragrafta olmayan sorular). Çeviride cevabın yeri kayan 496 soruyu attım.
  - İçinden seed 0 ile **4.500 cevaplı + 1.500 cevapsız = 6.000 örnek** seçtim. Üç model de aynı 6.000 örnekle eğitildi.
  - İstemle birlikte 512 token'ı geçen 333 örneği atladım, yerine sıradakiler girdi.
  - Eğitim sırasında kaybı izlemek için SQuAD-TR doğrulama kümesinden 300 örnek ayırdım. Bu küme SQuAD 2.0'ın doğrulama kümesinin çevirisi, içinde XQuAD ile ortak birkaç soru var. Bu kaybı sadece izledim, hiçbir seçimde kullanmadım.
- **Ayar ve test: [XQuAD](https://github.com/google-deepmind/xquad)** Türkçe bölümü (240 paragraf, 1.190 soru, profesyonel çeviri). Önceki projeyle aynı bölmeyi kullandım: makaleye göre, seed 0.
  - Ayar tarafı: 24 makale, 635 soru. BERTurk'ün "cevap yok" eşiğini burada seçtim, LLM çıktılarını temizleme kuralını burada kontrol ettim.
  - Test tarafı: 24 makale, 555 soru. Sadece en sonda kullandım.
  - XQuAD, SQuAD v1.1'in doğrulama kümesinden geliyor; SQuAD-TR eğitimi SQuAD 2.0'ın eğitim kümesinden. İkisi çakışmıyor.

### Dört koşul

Her model aynı 555 test sorusunu dört farklı durumda cevapladı:

| Koşul | Modele verilen metin | Neyi ölçüyor |
|---|---|---|
| Kapalı kitap | hiçbir şey | RAG olmadan modelin kendi bilgisi ne kadar |
| Altın paragraf | cevabın geçtiği doğru paragraf | sadece okuma becerisi |
| RAG | arama hattının getirdiği ilk 3 paragraf | uçtan uca sistem |
| Yanlış paragraf | soruya benzeyen ama cevabı içermeyen paragraf | uydurma: doğru davranış "Metinde cevap yok." demek |

- **Arama hattı (`arama.py`):** Önceki projenin en iyi yöntemlerinden biri. multilingual-e5-base ile 240 paragraf arasından ilk 20 aday, sonra bge-reranker-v2-m3 ile yeniden sıralama. Test tarafında doğru paragraf %96,8 soruda birinci sırada, %99,5 soruda ilk 3'te.
- **Yanlış paragraf:** Reranker sıralamasında, doğru paragraf dışında kalan ve cevabı (küçük harf, noktalamasız) içermeyen en üstteki paragraf. Test sorularının %66'sında bu paragraf aynı makaleden geliyor, yani konu olarak soruya çok yakın. Cevap bu paragrafta başka kelimelerle geçiyorsa model haklı olarak cevap verebilir; bu yüzden doğru reddetme oranı gerçeğinden biraz düşük görünebilir.

## Yöntemler

- **BERTurk çıkarımsal (`bert_qa.py`):** [dbmdz/bert-base-turkish-cased](https://huggingface.co/dbmdz/bert-base-turkish-cased) üstüne soru-cevap başlığı. Cevabı üretmiyor, metindeki başlangıç ve bitiş token'ını seçiyor.
  - SQuAD 2.0 usulü: cevapsız sorularda hedef [CLS] token'ı. Tahminde "cevap yok" skoru en iyi aralığın skorunu bir eşikten fazla geçerse boş cevap veriyor. Eşiği ayar tarafında, altın paragraf F1'i ile yanlış paragrafta reddetme oranının ortalamasını en büyük yapacak şekilde seçtim.
  - 384 token pencere, 128 kayma, AdamW 3e-5, %10 ısınma + lineer azalma, etkin batch 16, bf16, 3 epoch.
  - RAG koşulunda her paragrafı ayrı okuyup en iyi aralığı hepsinin içinden seçiyor.
- **Qwen3 sıfır atış:** [Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B) ve [Qwen3-1.7B](https://huggingface.co/Qwen/Qwen3-1.7B), sadece talimatla, düşünme modu kapalı. 1.7B'yi 4 GB'a sığdırmak için 4-bit (NF4) yükledim; sıfır atışta da QLoRA'da da aynı 4-bit model var.
- **Qwen3-0.6B + LoRA ve Qwen3-1.7B + QLoRA (`llm_egitim.py`):**
  - Bütün attention ve MLP katmanlarına LoRA: r = 16, alpha = 32, dropout 0,05. Eğitilen parametre 0.6B'de 10,1 milyon (%1,7), 1.7B'de 17,4 milyon (%1,0); `llm_egitim.py` başlarken yazdırıyor.
  - Kayıp sadece cevap token'larında. Cevapsız sorularda hedef "Metinde cevap yok."
  - AdamW 2e-4, %5 ısınma + lineer azalma, etkin batch 16 (4 x 4 gradyan biriktirme), bf16, gradient checkpointing, 1 epoch (375 adım).
  - Kendi PyTorch döngüm. Hugging Face Trainer kullanmadım.
  - Bellek için bir ayrıntı: Qwen3'ün kelime dağarcığı 151 bin. Batch 4 ve 512 token için bütün konumların çıktısı bf16'da 0,6 GB, kayıp için float'a çevrilince 1,2 GB tutuyor. Sola dolgu yaptım (cevaplar hep sonda kalsın diye) ve çıkış katmanını sadece son birkaç konumda çalıştırdım (`logits_to_keep`).
  - Her model seed 0 ve seed 1 ile iki kez eğitildi. Veri aynı, LoRA başlangıcı ve örnek sırası farklı.

İstem şablonu, eğitimde ve testte aynı:

```
Aşağıdaki metne göre soruyu kısa cevapla. Cevabı metinden aynen al. Metinde cevap yoksa sadece "Metinde cevap yok." yaz.

Metin:
<paragraf>   (RAG'de: [1] ... [2] ... [3] ...)

Soru: <soru>
```

Kapalı kitapta metin yok, talimat "Bilmiyorsan sadece "Bilmiyorum." yaz." oluyor. Çıktının satırlarını birleştirip başındaki "Cevap:" kısmını atıyorum; bütün LLM'lere aynı işlem. Bu kuralı ve reddetme kalıplarını ayar tarafının çıktılarına bakarak kontrol ettim. Cevap üretimi greedy, en fazla 48 token.

### Ölçüler

- **EM ve F1:** SQuAD'ın ölçüleri. Karşılaştırmadan önce Türkçe küçük harf (I → ı), noktalama boşluğa çevriliyor. EM birebir aynılık, F1 kelime örtüşmesi.
- **Kesme toleranslı EM:** Özel isim ve sayılardaki kesme ekini atınca birebir aynı mı ("İstanbul'da" = "İstanbul", "1990'ların" = "1990").
- **Reddetme:** Cevap boşsa ya da "cevap yok", "bilmiyorum" gibi kalıplar içeriyorsa model reddetmiş sayılıyor. Altın paragrafta reddetme yanlış, yanlış paragrafta doğru.
- **Metinden:** Reddetmeyen cevapların yüzde kaçı verilen metinde birebir geçiyor. Çıkarımsal model için hep 1; LLM'in metinden kopyalamak yerine kendisi bir şey yazıp yazmadığını gösteriyor.
- **Süre:** Batch 1, altın paragraf, 100 sorunun ortancası (ilk 5 ısınma), ekran kartında.

## Sonuçlar

Test tarafı, 555 soru. İki seed ile eğitilen modellerde iki seed'in ortalaması (tek tek değerler aşağıda).

| Model | Altın EM | Altın F1 | Kesme toleranslı EM | RAG EM | RAG F1 | Yanlış paragrafta doğru reddetme | Altında yanlış reddetme | Kapalı kitapta reddetme |
|---|---|---|---|---|---|---|---|---|
| BERTurk çıkarımsal | 0,299 | 0,429 | 0,353 | 0,296 | 0,426 | 0,886 | 0,411 | — |
| Qwen3-0.6B sıfır atış | 0,009 | 0,162 | 0,009 | 0,004 | 0,076 | 0,638 | 0,297 | 0,975 |
| Qwen3-1.7B sıfır atış | 0,119 | 0,280 | 0,137 | 0,115 | 0,272 | **0,926** | 0,360 | **1,000** |
| Qwen3-0.6B + LoRA | 0,346 | 0,519 | 0,403 | 0,332 | 0,497 | 0,708 | 0,192 | 0,807 |
| **Qwen3-1.7B + QLoRA** | **0,450** | **0,638** | **0,516** | **0,425** | **0,591** | 0,745 | **0,145** | 0,577 |

"Yanlış paragrafta doğru reddetme" ve "kapalı kitapta reddetme" yüksek olsun istenir, "altında yanlış reddetme" düşük. Kapalı kitapta F1 bütün modellerde 0,03'ün altında, yani modeller bu soruların cevabını kendi bilgisiyle bilmiyor.

Kapalı kitap sütununda modelin talimatı aynen tekrar ettiği cevaplar da reddetme sayılıyor. Onları saymayınca 1.7B QLoRA 0,577 yerine 0,515 (seed 0 / 1: 0,483 / 0,548), 0.6B LoRA 0,807 yerine 0,799 oluyor; sıfır atış modellerde değişmiyor.

![modellerin karşılaştırması](sonuclar/karsilastirma.png)

**İki seed:**

| Model | Altın EM | Altın F1 | RAG F1 | Yanlış paragrafta doğru reddetme | Kapalı kitapta reddetme |
|---|---|---|---|---|---|
| BERTurk (seed 0 / 1) | 0,297 / 0,301 | 0,423 / 0,434 | 0,410 / 0,442 | 0,879 / 0,892 | — |
| Qwen3-0.6B + LoRA (seed 0 / 1) | 0,355 / 0,337 | 0,526 / 0,511 | 0,496 / 0,498 | 0,723 / 0,694 | 0,854 / 0,760 |
| Qwen3-1.7B + QLoRA (seed 0 / 1) | 0,467 / 0,432 | 0,650 / 0,626 | 0,597 / 0,585 | 0,735 / 0,755 | 0,557 / 0,596 |

**BERTurk'ün eşiği değişince:** Tablodaki BERTurk satırı, ayar tarafında seçilen eşikle (seed 0'da -2,59, seed 1'de -2,61). Bu eşik modeli temkinli yaptı: doğru paragrafta bile soruların %41'inde "cevap yok" diyor. Tek bir denge noktası BERTurk'ü olduğundan kötü gösterebileceği için, kayıtlı skorlardan farklı eşiklerle yeniden hesapladım (iki seed'in ortalaması, test tarafı):

| Eşik | Altın F1 | Altında yanlış reddetme | RAG F1 | Yanlış paragrafta doğru reddetme |
|---|---|---|---|---|
| -4 | 0,364 | 0,523 | 0,373 | 0,921 |
| -2 | 0,454 | 0,368 | 0,445 | 0,866 |
| 0 | 0,514 | 0,246 | 0,495 | 0,768 |
| 1 | 0,545 | 0,185 | 0,514 | 0,698 |
| 2 | 0,563 | 0,143 | 0,519 | 0,633 |
| 4 | 0,591 | 0,080 | 0,531 | 0,474 |
| eşik yok (hiç reddetmiyor) | 0,616 | 0 | 0,534 | 0 |

![F1 ile reddetme arasındaki denge](sonuclar/denge.png)

Grafikte sağ üst köşe iyi: hem doğru paragrafta cevap veriyor hem yanlış paragrafta reddediyor. Qwen3-1.7B + QLoRA, BERTurk'ün eğrisinin üstünde kalıyor. Aynı reddetme seviyesinde (yaklaşık 0,75) BERTurk'ün F1'i yaklaşık 0,52, QLoRA'nınki 0,638. Qwen3-0.6B + LoRA ise eğrinin biraz altında: 0,708 reddetmede F1'i 0,519, BERTurk'ünki yaklaşık 0,54. Bu eğriyi test tarafında çizdim, yani karşılaştırma için; ana tablodaki eşik ayar tarafında seçildi.

**Soru türüne göre altın paragraf F1'i** (seed 0). Türleri soru kelimesine bakarak kabaca ayırdım:

| Soru türü | Soru | BERTurk | Qwen3-1.7B sıfır atış | Qwen3-0.6B + LoRA | Qwen3-1.7B + QLoRA |
|---|---|---|---|---|---|
| zaman | 59 | 0,639 | 0,356 | 0,702 | 0,813 |
| sayı (kaç, ne kadar) | 61 | 0,491 | 0,249 | 0,757 | 0,764 |
| yer | 21 | 0,369 | 0,350 | 0,419 | 0,681 |
| diğer (ne, hangi) | 335 | 0,385 | 0,281 | 0,484 | 0,627 |
| kişi (kim) | 52 | 0,456 | 0,260 | 0,442 | 0,539 |
| neden / nasıl | 27 | 0,244 | 0,151 | 0,374 | 0,517 |

**Hız ve bellek** (RTX 3050 Ti Laptop 4 GB, batch 1, altın paragraf, 100 sorunun ortancası):

| Model | Soru başına | Ortalama üretilen token (bitiş dahil) | Çıkarımda en yüksek VRAM | Eğitim süresi | Eğitimde en yüksek VRAM |
|---|---|---|---|---|---|
| BERTurk çıkarımsal | 14,5 ms (seed 0) | — | ölçmedim | 8,3 / 7,8 dk | 3,05 GB |
| Qwen3-0.6B sıfır atış | 1.393,5 ms | 24,4 | 1,23 GB | — | — |
| Qwen3-1.7B sıfır atış (4-bit) | 756,6 ms | 14,8 | 1,38 GB | — | — |
| Qwen3-0.6B + LoRA | 684,5 ms (birleştirince 550,2 ms) | 6,8 | 1,26 GB | 23,4 dk (seed 1) | 1,72 GB |
| Qwen3-1.7B + QLoRA | 818,5 ms | 6,3 | 1,44 GB | 40,5 / 40,0 dk | 2,08 GB |

LLM'lerde süre büyük ölçüde üretilen token sayısına bağlı: 0.6B sıfır atış cümle kurduğu için en yavaşı. İnce ayarlı modellerde LoRA katmanları ayrı çalışıyor ve her token'a ek iş katıyor; 0.6B'de ağırlıklara gömünce (birleştirince) süre düşüyor. 1.7B'yi 4-bit olduğu için birleştirmedim, kayıpsız olmuyor. 0.6B LoRA'nın seed 0 eğitimi 30,8 dakika sürdü ama bunun yaklaşık 7 dakikası benim hatamdan (aşağıda); gerçek süre seed 1'deki 23,4 dakika.

Analizin geri kalanı (`sonuclar/analiz.json`), Qwen3-1.7B + QLoRA seed 0 için:

- **RAG kaybı aramadan değil.** Doğru paragraf 555 sorunun 552'sinde ilk 3'te; kalan 3 soru zaten kayıp. Ama altın paragrafta doğru (EM) olup RAG'de yanlış olan 37 soru var, tersi 18. Yani F1'deki 0,65 → 0,60 düşüşün büyük kısmı modelin üç paragraf arasında karışmasından geliyor.
- **Yanlış paragrafta uydurduğunda metinden alıyor.** 555 sorunun 147'sinde reddetmedi; bu cevapların 142'si verilen (yanlış) paragrafta birebir geçiyor, sadece 8'i gerçek cevaba yakın (F1 ≥ 0,5). Yani kendi bilgisinden değil, metinde soruya benzeyen bir yeri cevap diye seçiyor.
- **Kapalı kitapta uydurma arttı.** Sıfır atış 1.7B, metin verilmeyince her soruda "Bilmiyorum" diyordu. İnce ayardan sonra 246 soruya cevap verdi, sadece 3'ü doğru. 0.6B'de de aynı yön: kapalı kitapta reddetme 0,975'ten 0,807'ye indi. Üstelik ince ayarlı modellerde reddetme sayılan cevapların bir kısmı gerçek bir "Bilmiyorum" değil, model talimatı aynen tekrar ediyor ("Soruyu kısa cevapla. Bilmiyorsan sadece "Bilmiyorum." yaz."). 1.7B QLoRA'da seed 0'daki 309 reddetmenin 41'i, seed 1'deki 331'in 27'si böyle. Bunları saymayınca iki seed'in ortalaması 0,577'den 0,515'e iniyor, yani düşüş tablodakinden büyük.
- **EM, Türkçe eklere sert.** 156 cevap EM'i kaçırıp F1 aldı. 37'si kesme ekini atınca doğru oluyor ("1990'ların" / "1990"). 120'si kelime sayısı olarak gerçek cevaptan kısa ya da aynı uzunlukta: model çoğunlukla cevabın sadece özünü veriyor. F1'i 0 olan 64 cevabın 13'ünde ilk 4 harfi aynı bir kelime var ("karbon" / "karbonun" gibi), yani kelime düzeyindeki F1 bile Türkçe'de eksik puan veriyor.
- **BERTurk ile hata örtüşmesi (altın paragraf, EM):** ikisi de doğru 137, sadece QLoRA doğru 122, sadece BERTurk doğru 28, ikisi de yanlış 268.

## Çıkardığım sonuçlar

- **Küçük modelde ince ayar şart.** Talimatla çalışan küçük modeller işi yapamadı: 0.6B kısa cevap yerine cümle kuruyor (F1 0,162), 1.7B ise doğru paragrafta bile soruların %36'sında "cevap yok" diyor (F1 0,280). 6.000 örnek ve 23-40 dakikalık eğitimle F1 0,519'a ve 0,638'e çıktı. Cevapların %97-98'i artık metinde birebir geçiyor.
- **QLoRA, 1.7B modeli 4 GB'a sığdırdı ve fark büyük.** Eğitimde en yüksek bellek 2,08 GB. 0.6B'den 1.7B'ye geçmek altın paragraf F1'ini yaklaşık 12 puan, RAG F1'ini 9 puan artırdı; iki seed arasındaki farktan (LLM'lerde F1'de en çok 2,4 puan) çok daha büyük.
- **Aynı veriyle 1.7B QLoRA, BERTurk'ten iyi; ama karşılaştırma eşiğe bağlı.** BERTurk'ün eşiğini kaldırınca (hiç reddetmeyince) altın F1'i 0,616, QLoRA'nın iki seed'i 0,650 ve 0,626. Bu fark seed farkıyla aynı büyüklükte, tek başına "daha iyi" demeye yetmez. Asıl fark reddetmeyle birlikte bakınca çıkıyor: yanlış paragrafların yaklaşık %75'ini reddettiği noktada BERTurk'ün F1'i 0,52 civarında, QLoRA'nınki 0,638.
- **BERTurk yaklaşık 40-55 kat hızlı.** Soru başına 14,5 ms'ye karşı 550-820 ms. Sadece metinden aralık çıkarmak gerekiyorsa ve yanıt süresi önemliyse BERTurk hâlâ mantıklı bir seçim. LLM'in avantajı doğruluk ve "cevap yok" davranışını aynı modelle öğrenebilmesi. Süreleri Hugging Face'in `generate` fonksiyonuyla ölçtüm; vLLM gibi bir sunucuyla LLM süreleri daha düşük olur (tahminim).
- **İnce ayar, uydurmayı bir yerde azaltırken başka yerde artırdı.** Sıfır atış 1.7B çok temkinliydi: yanlış paragrafların %93'ünü ve kapalı kitap sorularının hepsini reddetti, ama doğru paragrafta da çok reddetti. İnce ayardan sonra doğru paragrafta reddetme %36'dan %15'e indi; bedeli, yanlış paragrafta reddetmenin %93'ten %75'e, kapalı kitapta %100'den %58'e (talimat tekrarları sayılmayınca %52'ye) düşmesi. Eğitimde her soruya bir paragraf eşlik ettiği için model "metin yoksa da bir şey söyle" alışkanlığı kazandı (tahminim). Eğitime metinsiz "Bilmiyorum" örnekleri eklemek bunu düzeltebilir; denemedim.
- **RAG'de kayıp aramadan değil, okumadan.** Arama doğru paragrafı soruların %99,5'inde ilk 3'e getiriyor, ama QLoRA'nın F1'i altın paragrafa göre 4-5 puan düşüyor. Eğitimde modele hep tek paragraf gösterdim; birkaç alakasız paragrafla eğitmek bu farkı kapatabilir. Eğitim süresini yaklaşık 1,7 katına çıkaracağı için (tahminim) yapmadım.
- **Türkçe'de EM sert bir ölçü.** Kesme ekini atınca QLoRA'nın EM'i 0,450'den 0,516'ya çıkıyor. "karbon" ile "karbonun" gibi kökü aynı kelimeler F1'de bile ayrı sayılıyor. Bu yüzden F1'i ana ölçü olarak okudum.
- **İkinci eğitim burada işe yaradı.** 1.7B QLoRA'nın iki seed'i arasında altın EM'de 3,4, F1'de 2,4 puan fark var. Tek seed'le BERTurk'ün eşiksiz hali ile QLoRA arasındaki farkı olduğundan net gösterirdim.
- **Test seti küçük.** 555 soruda 0,01'lik fark yaklaşık 5-6 soru demek.

## Yaptığım hatalar

- **Eğitim sürerken değerlendirme kodunu ekran kartında denedim.** İki iş aynı 4 GB'ı paylaşınca eğitim adım başına 3,5 saniyeden yaklaşık 12 saniyeye çıktı. Denemeyi durdurdum; 0.6B LoRA'nın seed 0 eğitimi bu yüzden 23 yerine 30,8 dakika sürdü. Sonuçlar etkilenmedi, sadece süre.
- **Cevap temizleme kuralını önce "ilk satırı al" diye yazmıştım.** Ayar tarafında 1.7B sıfır atışın 1.270 cevabının 7'sinde asıl cevap ikinci satırdaydı ("...grup:" ve alt satırda "Paleoklimatologlar"). Kuralı "satırları birleştir" yaptım ve bütün çıktıları kayıtlı ham metinden yeniden puanladım (`python olcum.py`). Test sonuçlarına bakmadan, ayar tarafında değiştirdim.
- **BERTurk'ün eşiğini seçerken F1 ile reddetmeye eşit ağırlık verdim.** Bu modeli fazla temkinli yaptı (doğru paragrafta %41 reddetme) ve tablodaki BERTurk satırını olduğundan kötü gösteriyor. Eşik eğrisini test sonuçlarını gördükten sonra ekledim; ana tablodaki eşiği değiştirmedim.
- **Hızı ilk ölçtüğümde LoRA katmanlarını birleştirmemiştim.** 0.6B'de birleştirince süre 684,5 ms'den 550,2 ms'ye indi; ikisini de tabloya yazdım. 1.7B'yi 4-bit olduğu için birleştirmedim.
- **Soru türünü kelimeye bakarak ayırdım.** "Hangi yıl" gibi sorular "zaman"a, geri kalan "hangi" soruları "diğer"e düşüyor; tablo kaba bir döküm.

## Yaptığım kontroller

- **Veri sızıntısı:** XQuAD-tr ile SQuAD-TR eğitim verisi arasında ortak makale başlığı, ortak soru kimliği, ilk 200 karakteri aynı paragraf ve birebir aynı soru metni sayısı: hepsi 0.
- **Puanlama:** EM, F1 ve reddetmeyi `veri.py`'yi kullanmayan ayrı bir betikle yeniden hesapladım. Bütün sonuçlar aynı çıktı. Tek fark XQuAD-tr'nin kendisinden: bir cevapta bozuk kodlanmış bir karakter var, iki betik onu farklı bölüyor (1 soru, ortalamada 0,00005).
- **Belirlilik:** 1.7B QLoRA seed 0'ı altın paragraf koşulunda, BERTurk seed 0'ı bütün koşullarda ikinci kez çalıştırdım (`sonuclar/tekrar/`). 555 tahminin hepsi birebir aynı.
- **Ağırlıklar:** LoRA dosyalarının doğru temel modele bağlı olduğunu ve seed 0 ile seed 1 dosyalarının farklı olduğunu kontrol ettim.
- **Göz kontrolü:** Dört koşuldan rastgele 28 test cevabını gerçek cevapla yan yana okudum; kodda bir hata görmedim, Türkçe ek sorunu buradan çıktı.

## Dosyalar

| Dosya | Ne işe yarıyor |
|---|---|
| `veri_indir.py` | XQuAD Türkçe ve SQuAD-TR dosyalarını indiriyor |
| `veri.py` | okuma, bölme, eğitim örneklerinin seçimi, istem şablonu, EM / F1 |
| `arama.py` | e5-base + yeniden sıralama ile RAG paragrafları ve yanlış paragraf seçimi |
| `llm_egitim.py` | LoRA / QLoRA ince ayarı (düz PyTorch döngüsü) |
| `llm_degerlendir.py` | Qwen3 modellerinin cevap üretimi, dört koşul, hız ölçümü |
| `bert_qa.py` | BERTurk çıkarımsal soru-cevap: eğitim, eşik seçimi, değerlendirme |
| `olcum.py` | koşulların metinleri, puanlama, kayıtlı çıktılardan yeniden puanlama |
| `analiz.py` | ana tablo, soru türü, RAG ve uydurma analizi, örnekler, grafik |
| `sonuclar/` | ölçüler, her sorunun tahmini (`tahmin/`), eğitim kayıpları, analiz |
| `sonuclar/tekrar/` | belirlilik kontrolü: 1.7B QLoRA seed 0 (altın paragraf) ve BERTurk seed 0 ikinci kez |
| `sonuclar/ornekler.txt` | test sorularından örnek cevaplar |

## Çalıştırma

```
pip install torch --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
python veri_indir.py
python arama.py
python llm_egitim.py --model Qwen/Qwen3-0.6B --ad qwen06_lora_s0 --seed 0
python llm_egitim.py --model Qwen/Qwen3-0.6B --ad qwen06_lora_s1 --seed 1
python llm_egitim.py --model Qwen/Qwen3-1.7B --dort_bit --ad qwen17_qlora_s0 --seed 0
python llm_egitim.py --model Qwen/Qwen3-1.7B --dort_bit --ad qwen17_qlora_s1 --seed 1
python bert_qa.py --seed 0
python bert_qa.py --seed 1
python llm_degerlendir.py --model Qwen/Qwen3-0.6B --ad qwen06_sifir
python llm_degerlendir.py --model Qwen/Qwen3-1.7B --dort_bit --ad qwen17_sifir
python llm_degerlendir.py --model Qwen/Qwen3-0.6B --adapter qwen06_lora_s0 --ad qwen06_lora_s0
python llm_degerlendir.py --model Qwen/Qwen3-0.6B --adapter qwen06_lora_s1 --ad qwen06_lora_s1
python llm_degerlendir.py --model Qwen/Qwen3-1.7B --dort_bit --adapter qwen17_qlora_s0 --ad qwen17_qlora_s0
python llm_degerlendir.py --model Qwen/Qwen3-1.7B --dort_bit --adapter qwen17_qlora_s1 --ad qwen17_qlora_s1
python analiz.py
```

- İlk satır PyTorch'un ekran kartı (CUDA) sürümünü kuruyor; Windows'ta sadece `requirements.txt` ile kurulunca işlemci sürümü geliyor. `arama.py`, `llm_egitim.py`, `llm_degerlendir.py` ve `bert_qa.py` ekran kartı olmadan çalışmıyor.
- Ayar tarafı için `--taraf ayar --kosullar altin,yanlis,kapali`, hız için `--hiz 100` (LoRA'yı birleştirmek için ayrıca `--birlestir`) ekleniyor.
- Eğitim ve değerlendirmeyi aynı anda çalıştırmayın; 4 GB'lık kartta ikisi birden sığmıyor.
- Modeller ilk çalıştırmada Hugging Face'ten iniyor: Qwen3-0.6B 1,5 GB, Qwen3-1.7B 4,1 GB. LoRA ağırlıkları (40 MB ve 70 MB) ve BERTurk modelleri (her biri yaklaşık 440 MB) `model/` klasörüne kaydediliyor; lisans yüzünden GitHub'a koymadım.
- Windows'ta çıktıyı dosyaya yönlendirirken `PYTHONUTF8=1` gerekiyor.

## Lisans

Kod MIT.

- **SQuAD-TR:** CC BY-NC-ND 4.0 (ticari olmayan kullanım, türetme yok). Bu yüzden veriyi ve bu veriyle eğitilmiş LoRA ağırlıklarını repoya koymadım; veri `veri_indir.py` ile kaynağından indiriliyor. Boğaziçi'nin TULAP kaydında lisans CC BY-SA 4.0 yazıyor, ben daha kısıtlı olanı esas aldım.
- **XQuAD:** CC BY-SA 4.0, veriyi repoya koymadım. Sadece `sonuclar/ornekler.txt`'deki sorular ve cevaplar ile `sonuclar/` altındaki tahminlerde metinden aynen alınan cevaplar XQuAD'dan alıntı, onlar da CC BY-SA 4.0.
- **Modeller:** Qwen3 Apache-2.0, BERTurk MIT, multilingual-e5 MIT, bge-reranker-v2-m3 Apache-2.0.
