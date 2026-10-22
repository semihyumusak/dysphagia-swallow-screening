# Disfaji Tarama – Ön Çalışma (boyun gerinim sensörü + temas mikrofonu)

[IEEE DataPort veri seti](https://ieee-dataport.org/documents/multimodal-dataset-swallowing-and-non-swallowing-signals-dysphagia-research-elder-care)
(DOI: 10.21227/jq4m-eg32; Zhang ve ark., HKPolyU) üzerinde iki ön görev için kod iskeleti:

| Görev | Birim | Etiket | Doğrulama |
|---|---|---|---|
| A. Yutma vs yutma-dışı (öksürük, konuşma, ünlüler) | deneme | görev adı | katılımcıya göre ayrılmış 5-kat CV |
| B. Disfaji vs disfaji-yok | katılımcı (yutma denemeleri ortalaması) | terapist etiketi | katılımcıya göre ayrılmış, katmanlı CV |

## Durum (dürüst özet)
- **Gerçek veri ile henüz sonuç YOK.** Veri seti IEEE DataPort girişi/aboneliği gerektiriyor; indirilemedi.
- Kod, **sentetik veri** ile uçtan uca test edildi (`pytest`). Sentetik sonuçların klinik anlamı yoktur.
- `configs/schema.yaml` içindeki sütun adları ve gerinim örnekleme hızı **varsayımdır**; gerçek dosyalara göre düzeltilmelidir.

## Kullanım
```bash
pip install -r requirements.txt
# 1) Veriyi indirip açın (örn. data/ altına), yapıyı görün:
PYTHONPATH=src python -m dysphagia inspect --data data/
# 2) configs/schema.yaml'ı düzenleyin, sonra:
PYTHONPATH=src python -m dysphagia run --data data/ --out results/
# Boru hattı testi (sentetik):
PYTHONPATH=src python -m pytest
```
Çıktı: `results/features.csv`, `results/metrics.json`.

## Bilinen sınırlamalar
- 96 kişi, 3 bakımevi, tek ülke → küçük örneklem; B görevinde CI'lar geniş olacaktır.
- Özellikler deneme bazlıdır; `event_annotations.json` ile olay-düzeyi (tek yutma) analizi sonraki adımdır.
- Disfaji etiketi terapist değerlendirmesidir; VFSS/FEES altın standart değildir (etiket gürültüsü).
- Kişi-bağımsız doğrulama şart; deneme bazlı rastgele bölme sızıntı yapar (kodda `StratifiedGroupKFold`).

Gerçek hastalarda kullanım yol haritası: [docs/ROADMAP.md](docs/ROADMAP.md)

## Açık veri ile ek çalışma: Zenodo 4539695 (HRCA, CC BY 4.0)
248 disfajili hasta, 3 144 yutma; **sağlıklı kontrol ve hasta-düzeyi etiket yok**, bu yüzden disfaji sınıflandırması yapılamaz. Yapılanlar:

1. **Yutma olayı tespiti** (`python -m dysphagia zenodo --data data/zenodo`): 0,4 sn pencere, 4 kanal (mikrofon + 3 eksen ivme), HistGradientBoosting, katılımcıya göre 5-kat CV. Pencere AUROC 0,84 (%95 GA 0,82–0,85); olay düzeyinde (eşik 0,6) duyarlılık 0,92, kesinlik 0,57. Kesinlik düşük: yanlış alarmlar fazla. Bu ön sonuçtur, hiperparametre ayarı veya sinir ağı denenmedi. Ayrıntı: `docs/figures/zenodo_metrics.json`.
2. **Yutmaların kümelenmesi** (`scripts/cluster_swallows.py`): `docs/figures/swallow_clusters.png`, `swallow_clusters_by_subject.png`.
   Yorum: silhouette 0,21 (zayıf). Kümeler çoğunlukla toplam sinyal enerjisine (kanal kazancı/temas) göre ayrışıyor; klinik bir yutma tipine karşılık geldiği **gösterilmedi**. Aynı katılımcının yutmaları bir arada kümeleniyor, yani katılımcı/oturum etkisi baskın.

### Kişi içi normalizasyonlu kümeleme (`--center`)
Her katılımcının özellik ortalaması çıkarıldı (≥3 yutması olanlar; 1.774 yutma). Katılımcı kimliğini tahmin eden kNN doğruluğu **0,33 → 0,03** düştü (rastgele ≈ 0,008), yani katılımcı etkisi büyük ölçüde giderildi. Sonuç: silhouette 0,17, en iyi k=2; gömme tek bir sürekli bulut ve ayrım yalnızca "kişinin ortalamasının üstünde/altında enerji". Yani bu özelliklerle **ayrık yutma kümeleri yok**; görünen yapı katılımcı/sensör farkıydı. Görseller: `docs/figures/swallow_clusters_centered.png`, `..._by_subject_centered.png`.
Komut: `python scripts/cluster_swallows.py data/zenodo results --center`

### Spektrogram özellikli kümeleme (`scripts/cluster_swallows_spectro.py`)
Yutma başına süre-normalize log-spektrogram (4 kanal × 16×24), kişi içi merkezleme, PCA(30) + k-means. Katılımcı kimliği kNN doğruluğu 0,04 (etki giderilmiş). En iyi k=3 ama silhouette yalnızca **0,13** (önceki özelliklerden de düşük). Küme ortalamaları görsel olarak birbirine çok benzer; en küçük küme (K0, n=118) sağ kenarda parlak bir sütun gösteriyor, yani büyük olasılıkla kenar/filtre artefaktı, fizyolojik bir yutma tipi değil. Sonuç: bu veriyle de ayrık yutma kümesi kanıtlanamadı. Görseller: `docs/figures/swallow_cluster_spectra.png`, `swallow_clusters_spectro.png`.

### Yutma paterni haritası: aday "atipik" yutmalar (`scripts/cluster_explore.py`)
Her yutma için kanal başına zarf (Hilbert) özellikleri: tepe konumu, genlik, tepe sayısı, yayvanlık, kurtosis, kanallar arası gecikme. Kişi içi merkezleme, ardından GMM. k, görünüşe göre değil **bootstrap kararlılığına (ARI)** göre seçildi: k=2, ARI 0,82 (k≥4'te ≤0,35).

![Yutma paterni haritası](docs/figures/swallow_pattern_map.png)

| Küme | n | Patern |
|---|---|---|
| Tipik | 698 | A-P/S-I ivmesinde tek, erken, keskin tepe; yüksek genlik |
| Aday atipik | 1 075 | Düşük genlik, yayvan, çok tepeli; sonda ikinci bir enerji artışı (olası parçalı yutma / ek temizleme yutkunması) |

Bu ayrım hiyoid-larinks hareketinin azalması ve parçalı yutma gibi disfajide bildirilen özelliklerle **uyumlu bir hipotez**. Ama:
- Veride VFSS/PAS (aspirasyon) etiketi yok; kümelerin klinik riskle ilişkisi **doğrulanmadı**.
- İki küme sürekli bir dağılımın iki ucu; silhouette düşük (~0,05). Net ayrık gruplar yok.
- Genlik kişi içinde normalize edildi: "kişinin kendi ortalamasına göre zayıf yutma" anlamına gelir.
- Tüm katılımcılar disfajili; sağlıklı karşılaştırma yok. Katılımcı başına atipik oranı medyan 0,65 (IQR 0,38–0,80).

Doğrulama yolu: IEEE (terapist etiketli) veride atipik oranın disfaji grubunda yüksek olup olmadığını test etmek; uzun vadede PAS etiketli VFSS ile.

## Sade özet: grafikler ne söylüyor?
(`python scripts/cluster_explore.py data/zenodo results` → `python scripts/plain_figures.py data/zenodo results docs/figures`)

**1. İki tür yutma var.** Boyna takılan sensör, gırtlağın yutma sırasındaki hareketini ölçüyor. Bazı yutmalarda tek, güçlü bir hareket görülüyor (mavi). Bazılarında ise hareket zayıf ve birkaç küçük parçaya bölünmüş (turuncu).
![Örnek yutmalar](docs/figures/plain_1_ornek_yutmalar.png)

**2. Fark güç ve parçalanmada, süre aynı.** Atipik yutmalar, kişinin kendi ortalamasına göre yaklaşık %30 daha zayıf (%87'ye karşı %124) ve bir hareket tepesi daha fazla (3'e karşı 2). Yutma süreleri neredeyse eşit.
![Grup farkları](docs/figures/plain_2_grup_farklari.png)

**3. Hastaların çoğunda atipik yutmalar ağırlıkta.** 209 hastanın %38'inde yutmaların dörtte üçünden fazlası atipik.
![Hasta bazında](docs/figures/plain_3_hasta_bazinda.png)

**Önemli uyarı:** Bu iki grubu bilgisayar etiket olmadan buldu. "Atipik" grubun gerçekten daha riskli olduğu (ör. aspirasyon) **kanıtlanmadı**: veride röntgen/aspirasyon etiketi yok ve tüm katılımcılar zaten disfaji hastası. Bu bir hipotez; IEEE verisi (sağlıklı + disfajili) ile test edilecek.
