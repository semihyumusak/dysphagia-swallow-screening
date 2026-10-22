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
