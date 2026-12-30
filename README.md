# Endüstriyel Anomali Tespiti (PatchCore, MVTec AD)

*PatchCore implemented from scratch in PyTorch and evaluated on all 15 MVTec AD categories on my RTX 3050 Ti. Trained on defect-free images only. Mean image AUROC 0.988, mean pixel AUROC 0.979 (paper reports about 0.99 / 0.98 with similar settings). Around 20 ms per image on a laptop GPU.*

Fabrikalarda hatalı ürün örneği çok azdır; çiziği, kırığı ya da lekeyi önceden tek tek etiketlemek de mümkün değildir. Bu yüzden bu projede model **sadece sağlam ürünleri görüyor** ve ondan farklı duran her şeyi anomali sayıyor. Hiç görmediği kusur türlerini de bulabiliyor.

Yöntem olarak [PatchCore](https://arxiv.org/abs/2106.08265)'u (Roth ve ark., CVPR 2022) seçtim. Hazır bir kütüphane kullanmak yerine kendim yazdım (`patchcore.py`, yaklaşık 80 satır), çünkü yöntemin her adımını anlamak istedim.

![örnekler](sonuclar/ornekler.png)

*Soldan sağa: test görüntüsü, gerçek kusur maskesi ve modelin anomali haritası. Her kategoride, hatalı test görüntüleri arasından skoru ortanca olanı seçtim; en kolay örneği göstermek yanıltıcı olurdu. Renk ölçeği her görüntüde ayrı.*

## Nasıl çalışıyor

1. **Özellik çıkarma:** ImageNet'te eğitilmiş WideResNet-50'nin `layer2` ve `layer3` katmanlarından yama özelliklerini alıyorum. `layer4`'ü almıyorum; o katman ImageNet sınıflarına fazla özelleşmiş, ince kusurları kaçırıyor.
2. **Komşuluk:** Her yamaya 3x3 ortalama ile komşularını da katıyorum. Böylece tek bir piksel değil, küçük bir bölge temsil ediliyor.
3. **Hafıza bankası:** Bütün sağlam eğitim görüntülerinin yamalarını bir bankada topluyorum. Örneğin fındıkta bu 306 bin yama ediyor.
4. **Coreset:** Banka çok büyük olduğu için greedy coreset ile %10'a indiriyorum. Her adımda bankaya, seçilenlere en uzak yamayı ekliyorum; böylece az yamayla bütün çeşitliliği kapsıyorum. Hız için mesafeleri önce rastgele izdüşümle 128 boyuta indirip hesaplıyorum.
5. **Test:** Test görüntüsündeki her yamanın bankadaki en yakın komşusuna uzaklığı, o yamanın anomali skoru. Bu skorları büyütüp Gauss filtresinden geçirince anomali haritası çıkıyor. Görüntünün skoru haritanın en büyük değeri.

Ortada eğitilen bir ağ yok, sadece özellik çıkarıp saklıyorum. Bir kategoriyi hazırlamak 9 ile 256 saniye arası sürdü.

## Sonuçlar

Tümü RTX 3050 Ti Laptop GPU'da. Görüntü AUROC "hatalı mı?" sorusuna, piksel AUROC "kusur nerede?" sorusuna cevap veriyor.

| Kategori | Görüntü AUROC | Piksel AUROC | Eğitim görüntüsü | Test görüntüsü | Çıkarım (ms) |
|---|---|---|---|---|---|
| bottle | 1,000 | 0,983 | 209 | 83 | 18,5 |
| cable | 0,999 | 0,986 | 224 | 150 | 23,5 |
| capsule | 0,977 | 0,987 | 219 | 132 | 22,5 |
| carpet | 0,990 | 0,988 | 280 | 117 | 24,0 |
| grid | 0,980 | 0,978 | 264 | 78 | 20,2 |
| hazelnut | 1,000 | 0,984 | 391 | 110 | 26,7 |
| leather | 1,000 | 0,990 | 245 | 124 | 22,6 |
| metal_nut | 0,999 | 0,986 | 220 | 115 | 18,1 |
| pill | 0,946 | 0,976 | 267 | 167 | 20,8 |
| screw | 0,962 | 0,989 | 320 | 160 | 22,4 |
| tile | 0,985 | 0,952 | 230 | 117 | 20,0 |
| toothbrush | 0,994 | 0,987 | 60 | 42 | 12,1 |
| transistor | 1,000 | 0,977 | 213 | 100 | 21,5 |
| wood | 0,991 | 0,937 | 247 | 79 | 22,1 |
| zipper | 0,995 | 0,983 | 240 | 151 | 19,2 |
| **Ortalama** | **0,988** | **0,979** | | | |

Makale aynı ayarlarla (WideResNet-50, 224 piksel, 3x3 yama, %10 coreset) yaklaşık 0,99 görüntü ve 0,98 piksel AUROC veriyor. Benim sonucum biraz altında. Farkın muhtemel sebepleri:
- Kanalları 1024'e indirmeyi makaledeki gibi her katman için ayrı ayrı yapmadım.
- Görüntü skoru için makaledeki yeniden ağırlıklandırmayı uygulamadım, sadece en büyük değeri aldım.

## Çıkardığım sonuçlar

- **En zor kategoriler hap (0,946) ve vida (0,962).** Kusur türü bazında baktım (`kusur_turleri.py`). En zor tür haptaki **çatlak (0,846)**, ardından ızgaradaki yapışkan (0,905), fayanstaki gri çizgi (0,919) ve haptaki renk kusuru (0,926) geliyor. Bunların ortak noktası, kusurun çevresinden çok az farklı durması: ince bir çatlak ya da hafif bir renk değişimi, yama özelliklerinde sağlam yüzeye çok yakın kalıyor. Vidalar ise her görüntüde farklı açıyla duruyor. Tahminim şu: bankada her açı yeterince yer almayınca sağlam bir vidanın sıra dışı bir açısı da anomali gibi görünüyor. Görseldeki vida örneğinde arka plandaki gürültü buna işaret ediyor olabilir, ama bunu ayrıca test etmedim.
- **Ahşap ve fayansta piksel AUROC düşük (0,937 ve 0,952), ama görüntü AUROC yüksek.** Model kusurlu görüntüyü buluyor, ama kusurun sınırlarını piksel düzeyinde o kadar iyi çıkaramıyor. Bu iki doku kategorisinde anomali haritası, Gauss filtresi ve 28x28'den büyütme yüzünden kusurun dışına taşıyor olabilir.
- **Sadece 60 sağlam görüntüyle bile çalışıyor.** Diş fırçasında 60 eğitim görüntüsüyle 0,994 aldı. Az veriyle başlanabilmesi gerçek bir fabrika için önemli bir avantaj.
- **Eşik seçmedim.** AUROC eşikten bağımsız bir ölçü. Gerçek bir hatta kullanmak için kategori başına, kaç hatayı kaçırmaya razı olunduğuna göre bir eşik seçmek gerekir.

## Dosyalar

| Dosya | Ne işe yarıyor |
|---|---|
| `patchcore.py` | PatchCore: özellik çıkarma, coreset, skor |
| `calistir.py` | 15 kategoride sırayla çalıştırıp AUROC ve süreleri kaydediyor |
| `gorsel.py` | örnek görseli çiziyor |
| `kusur_turleri.py` | her kusur türü için ayrı AUROC |
| `veri_indir.py` | MVTec AD arşivlerini kategori kategori indirip `data/mvtec` altına açıyor |
| `sonuclar/` | kategori bazında sonuçlar ve özet |

## Çalıştırma

```
pip install -r requirements.txt
python veri_indir.py
python calistir.py
python calistir.py --kategoriler screw pill
python gorsel.py
python kusur_turleri.py
```

Veri seti yaklaşık 5 GB. MVTec'in sitesi şu an Python'dan gelen indirme isteğini geri çeviriyor (403). Bu durumda arşivleri [indirme sayfasından](https://www.mvtec.com/company/research/datasets/mvtec-ad/downloads) tarayıcıyla `data/` klasörüne indirip `veri_indir.py`'yi yeniden çalıştırmak yeterli; arşivleri açıyor, sonra siliyor.

Ekran kartı yoksa işlemcide de çalışır ama yavaş olur. Ekran kartıyla çalıştırmak için Windows'ta `requirements.txt`'ten **önce** PyTorch'un CUDA sürümünü kurmak gerekiyor:

```
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
```

## Lisans

Kod MIT. MVTec AD veri seti CC BY-NC-SA 4.0 lisanslı, yani sadece ticari olmayan kullanım için. Veri setini repoya koymadım, `sonuclar/ornekler.png` içindeki görüntüler veri setinden.
