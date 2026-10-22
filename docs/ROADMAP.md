# Gerçek Hastalarda Kullanım Yol Haritası

Hedef: bakımevi/klinikte **tarama ve izlem aracı** (tanı değil) – aspirasyon riski olan kişileri VFSS/FEES'e yönlendirmek.

## Faz 0 – Veri seti ile temel (0–2 ay)
- Veriyi indir, şemayı doğrula, A ve B görevlerini çalıştır; güven aralıkları ve katılımcı-bağımsız doğrulama raporla.
- Olay-düzeyi analiz: `event_annotations.json` ile tek yutmaları segmentle (süre, hyoid hareketi, iki kanal gecikmesi, ses evresi).
- Ablasyon: yalnız gerinim / yalnız ses / birleşik. Kıvam (IDDSI 4/2/0) etkisi.
- Tuzaklar: bakımevi/cihaz (site) etkisi; yaş-cinsiyet karıştırıcıları; yutma-dışı görevlerle sahte ayrım.
- Çıktı: ön yayın/preprint, açık kod.

## Faz 1 – Dış doğrulama ve gerçek-dünya sağlamlığı (2–8 ay)
- Farklı bakımevi/kurumdan **tamamen ayrı kohort** (site-bağımsız test). Leave-one-site-out.
- Altın standartla etiketleme: VFSS/FEES (Penetration-Aspiration Scale), klinik ölçekler (EAT-10, GUSS, su yutma testi).
- Örneklem planı: hedef duyarlılık/özgüllük için CI genişliğinden hesapla (tipik olarak yüzlerce katılımcı).
- Alan kayması: sensör yerleşimi, boyun çevresi, cilt, gürültü; ölçüm protokolü SOP'si ve kalite kontrol (sinyal kalitesi reddi).

## Faz 2 – Model olgunlaştırma (4–10 ay)
- Derin modeller (1D-CNN/Transformer, self-supervised ön eğitim) yalnızca yeterli veri ile; basit modelle kıyasla.
- Kalibrasyon, belirsizlik, eşik seçimi (tarama için yüksek duyarlılık), "belirsiz → uzmana yönlendir" çıkışı.
- Açıklanabilirlik: terapistin anlayacağı biyobelirteçler (yutma süresi, gecikme, tekrar).
- Gömülü/gerçek zamanlı çıkarım (yutma olayı algılama) – düşük güç cihaz.

## Faz 3 – Etik, mevzuat, güvenlik (paralel, baştan başla)
- Etik kurul onayı, bilgilendirilmiş onam (bilişsel bozukluğu olanlarda vasi/yasal temsilci süreci).
- KVKK / GDPR: ses kaydı kimliklendirici olabilir → anonimleştirme, yerelde işleme, saklama politikası.
- Tıbbi cihaz yazılımı (SaMD) sınıflandırması: AB MDR / TİTCK, ABD FDA; ISO 13485, IEC 62304, ISO 14971 risk yönetimi, IEC 62366 kullanılabilirlik.
- Yanlış-negatif riski: araç "güvenli yutuyor" mesajı vermemeli; yalnızca "uzman değerlendirmesi öner".

## Faz 4 – Prospektif klinik çalışma (10–24 ay)
- Gözlemsel, prospektif, çok merkezli tanısal doğruluk çalışması (STARD / TRIPOD+AI raporlama).
- Klinisyen iş akışına entegrasyon: terapist yardımcı tarama; sonuçlar klinik karar yerine geçmez.
- Birincil sonuç: VFSS/FEES'e göre duyarlılık/özgüllük; ikincil: sevk süresi, pnömoni/hastane yatışı, kullanılabilirlik, kabul edilebilirlik.
- Sonrasında (kanıt varsa) uzunlamasına izlem: kişinin kendi başlangıcına göre değişim (inme, Parkinson, demans rehabilitasyonu).

## Karar noktaları
| Kapı | Ölçüt (örnek) |
|---|---|
| Faz 0 → 1 | Katılımcı-bağımsız AUROC ≥ 0.80, alt CI > 0.70, site etkisi yönetilebilir |
| Faz 1 → 4 | Dış kohortta duyarlılık ≥ 90% (tarama), özgüllük ≥ 60%, kalibrasyon kabul edilebilir |
| Faz 4 sonrası | Düzenleyici başvuru ve klinik kullanım planı |
