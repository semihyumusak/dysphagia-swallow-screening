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
