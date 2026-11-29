# Yapay Zekâ Destekli Diş Röntgeni Analizi — Proje Devir Notu

**Durum:** 29 Kasım 2026 itibarıyla deney dosyalarının ve raporlarının teslim paketi  
**Amaç:** Bitirme projesinin son gelişim/sonuç raporunu hazırlayacak ekip arkadaşına dosyaları, model seçim kararını ve deneylerin sınırlılıklarını aktarmak.  
**Temel karar:** Aynı Kaggle test kümesindeki sonuçlara göre **30 epoch modeli**, bu pakette karşılaştırılan modeller arasında genel mAP50 ve Cavity AP50 bakımından en iyi seçenektir. Daha uzun eğitim denemesi bu ölçütleri iyileştirmemiştir.

> **Kısa özet:** Başlangıçta yalnızca Kaggle verisiyle dört sınıflı YOLOv8 modeli eğitildi. Daha sonra Kaggle + DENTEX birleşik veri setinde 10 ve 30 epoch deneyleri yapıldı; 30 epoch önemli iyileşme sağladı. Son olarak **100 epoch üst sınırıyla başlatılan**, erken durdurma nedeniyle **70 epoch çalışan**, **en iyi ağırlığı 50. epoch'ta seçilen** uzun eğitim denemesi yapıldı. Bu model, ortak Kaggle testinde 30 epoch modelinin gerisinde kaldı. Buradaki "50. epoch modeli" ifadesi **bağımsız, sıfırdan başlatılmış tam 50 epoch eğitimi** anlamına gelmez. Üretilen eğitim geçmişi ve sayısal kayıtlar değiştirilmemelidir.

## 1. Önce hangi dosyalara bakılmalı?

1. **`models/cavity_30epoch/weights/best.pt`** — Ana model olarak seçilen 30 epoch ağırlıkları; ZIP **içinde mevcut**.
2. **`reports/100epoch_experiment/05_model_comparison.csv`** — İlk, 10, 30 ve uzun eğitim denemesi için aynı Kaggle testindeki dört modelin genel metrikleri.
3. **`reports/100epoch_experiment/06_class_comparison.csv`** — Dört modelin dört sınıfa göre Precision, Recall, AP50 ve mAP50-95 değerleri.
4. **`reports/100epoch_experiment/04_new_model_summary.json`** — Uzun eğitim denemesinin en iyi modeline ait yeni test sonuçları.
5. **`reports/dentex_comparison_v5_3/comparison.json`** — Başlangıç ve 30 epoch modellerinin bağımsız DENTEX test karşılaştırması.
6. **`notebooks/main_model_v5_5_esik_analizi.ipynb`** — 30 epoch modeline ait en kapsamlı analiz/validation eşik denemeleri.
7. **`docs/BitirmeProjesiRaporFinal.pdf`** — Önceden hazırlanmış, ilk model ile 30 epoch aşamasına kadar olan gelişimi belgeleyen rapor. **Daha uzun eğitim denemesini kapsamaz; son raporda bu deney ayrıca anlatılmalıdır.**

## 2. Klasör ve dosya haritası

```text
dis-rontgeni-analizi/
├── README.md                          ← Bu devir notu
├── requirements.txt                   ← Python paketleri
├── docs/
│   └── BitirmeProjesiRaporFinal.pdf   ← Önceki ilk–30 epoch karşılaştırma raporu
├── models/
│   ├── cavity_30epoch/
│   │   ├── weights/
│   │   │   ├── best.pt                ← ANA MODEL; en iyi checkpoint
│   │   │   └── last.pt                ← 30 epoch çalışmasının son checkpoint'i
│   │   ├── args.yaml                 ← Eğitim parametreleri ve özgün dosya yolları
│   │   ├── results.csv / results.png ← Epoch bazlı eğitim kayıtları
│   │   ├── Box*.png                  ← PR, F1, Precision, Recall eğrileri
│   │   ├── confusion_matrix*.png     ← Karışıklık matrisleri
│   │   └── train_batch* / val_batch* ← Eğitim/doğrulama örnek görselleri
│   └── fixed_kaggle_30epoch/          ← 30 epoch için Kaggle test değerlendirme görselleri
├── notebooks/
│   ├── main_model.ipynb
│   ├── main_model_v5_3_dentex_karsilastirma.ipynb
│   ├── main_model_v5_4_hata_analizi.ipynb
│   ├── main_model_v5_5_esik_analizi.ipynb
│   └── main_model_50_epoch.ipynb
├── scripts/                           ← Veri hazırlama, test ve analiz Python betikleri
└── reports/
    ├── 100epoch_experiment/           ← Uzun eğitim denemesi ve dört model karşılaştırması
    ├── dentex_comparison_v5_3/       ← Bağımsız DENTEX test karşılaştırması
    ├── cavity_error_v5_4/            ← Yanlış pozitif/kaçırılan çürük örnekleri
    ├── cavity_threshold_v5_5/        ← Eşik, TP/FP/FN ve F1 analizleri
    ├── cavity_valid_thresholds_v5_2/ ← Validation üzerinde eşik taraması
    ├── data_quality_v5_2/            ← Etiket kalitesi kontrolü
    ├── dentex_audit_v5_1/            ← DENTEX veri/JSON envanteri
    ├── dentex_test_v5/               ← DENTEX test değerlendirmesi
    └── kaggle_test_counts_v5/        ← Kaggle sınıf bazlı TP/FP/FN analizleri
```

**ZIP'teki sınırlamalar:** Başlangıç modelinin `dentex_start_best.pt` ağırlığı, uzun eğitim denemesinin `runs_100epoch/.../best.pt` ağırlığı ve ham Kaggle/DENTEX eğitim-test görüntüleri pakette **yoktur**. Buna karşılık **30 epoch modelinin `best.pt` dosyası gerçekten pakettedir.** Bazı JSON/YAML/notebook hücrelerinde eski Windows mutlak yolları bulunur; bunlar başka bilgisayarda doğrudan geçerli değildir. `fixed_kaggle_30epoch` klasöründe görseller bulunur, ayrı ağırlık dosyası bulunmaz. `notebooks/.ipynb_checkpoints/` ve `scripts/__pycache__/` gibi klasörler otomatik yedek/önbellektir; akademik sonuç kaynağı değildir.

## 3. Notebook'ların görevi

| Dosya | Ne içerir? | Rapor yazarken kullanımı |
|---|---|---|
| `notebooks/main_model.ipynb` | İlk veri hazırlama, birleştirme, model eğitimi ve temel analiz akışı | İlk geliştirme/altyapı adımları |
| `notebooks/main_model_v5_3_dentex_karsilastirma.ipynb` | 30 epoch denemesi bölümü, Kaggle ve bağımsız DENTEX karşılaştırmaları | 30 epoch modelinin elde edilmesi ve dış test |
| `notebooks/main_model_v5_4_hata_analizi.ipynb` | v5.3 üzerine çürük yanlış pozitif, kaçırılan örnek ve validation eşik incelemesi | Sınırlılıklar ve hata analizi |
| `notebooks/main_model_v5_5_esik_analizi.ipynb` | En kapsamlı 30 epoch analizleri; confidence, TP/FP/FN, precision/recall/F1 ve örnek görseller | 30 epoch modelinin ayrıntılı değerlendirmesi |
| `notebooks/main_model_50_epoch.ipynb` | Uzun eğitimden seçilen **50. epoch checkpoint'i** için grafikler ve dört model karşılaştırması | 30 epoch'tan sonraki denemeyi belgeleme |

**Dikkat:** Notebook'ların bazılarında geçmişten kalan **eğitim başlatan hücreler** vardır. **Rapor çıkarmak için bunları yeniden çalıştırmayın.** Kayıtlı CSV/JSON/PNG çıktılarını okuyun. Notebook çıktısı ile `reports/` içindeki yapılandırılmış kayıt çelişirse ilgili deneyin kayıt dosyalarını ve kullanılan ağırlıkları birlikte kontrol edin.

## 4. Deneylerin kronolojisi ve bulgular

Model mimarisi dört sınıflı **YOLOv8** olarak korunmuştur: **Implant, Fillings, Impacted Tooth, Cavity**. Daha önce planlanan beşinci sınıf ve YOLO11/YOLO26 karşılaştırması bu dosyalarla gerçekleştirilmiş çalışma olarak sunulmamalıdır.

### 4.1 Ortak Kaggle testi — genel sonuçlar

Bütün satırlar aynı **73 görüntülük Kaggle sabit testine** dayanmaktadır. Aşağıdaki veriler `reports/100epoch_experiment/05_model_comparison.csv` dosyasından alınmıştır. Değerler yüzde olarak yuvarlanmıştır.

| Aşama | Eğitim verisi / açıklama | Genel mAP50 | Genel mAP50–95 | Precision | Recall |
|---|---|---:|---:|---:|---:|
| İlk model | Kaggle | **%72,39** | %48,86 | %69,53 | %70,35 |
| 10 epoch | Kaggle + DENTEX | **%75,38** | %52,15 | %74,80 | %67,08 |
| **30 epoch** | **Kaggle + DENTEX** | **%82,52** | **%56,92** | **%78,11** | **%76,73** |
| Uzun eğitim — en iyi 50. epoch | 100 epoch hedefli, 70'te erken durdurulan deneme | **%78,69** | %53,51 | %76,45 | %72,31 |

30 epoch'tan uzun eğitim denemesine geçişte **genel mAP50 yaklaşık 3,83 yüzde puan düşmüştür.** Bu, bu testte bir iyileşme görülmediğini gösterir. **Daha uzun eğitim her koşulda daha kötüdür** veya **kesin overfitting vardır** sonucu çıkartılmamalıdır.

### 4.2 Araştırmanın ana hedefi: çürük (Cavity)

Kaynak: `reports/100epoch_experiment/06_class_comparison.csv`.

| Aşama | Cavity AP50 | Cavity mAP50–95 | Cavity Precision | Cavity Recall |
|---|---:|---:|---:|---:|
| İlk model | %28,87 | %18,53 | %40,20 | %40,91 |
| 10 epoch | %34,95 | %24,36 | %51,78 | %27,27 |
| **30 epoch** | **%57,24** | **%38,55** | **%56,65** | **%54,55** |
| Uzun eğitim — en iyi 50. epoch | **%43,20** | %28,28 | %53,21 | %36,19 |

30 epoch modeliyle karşılaştırıldığında uzun eğitim denemesinde **Cavity AP50 14,04 yüzde puan**, **Cavity Recall yaklaşık 18,35 yüzde puan** düşmüştür. Bu nedenle son rapor için en güçlü sonuç **30 epoch checkpoint'i** olarak korunmuştur.

### 4.3 Bağımsız DENTEX testi

Kaynak: `reports/dentex_comparison_v5_3/comparison.json`. DENTEX testinde **250 görüntü**, **747 Cavity** ve **221 Impacted Tooth** referans kutusu değerlendirilmiştir. Burada implant ve dolgu etiketleri eksik olduğundan dört sınıflı genel performans raporlanmaz.

| Sınıf, AP50 | İlk model | 30 epoch |
|---|---:|---:|
| Cavity | %7,72 | **%34,94** |
| Impacted Tooth | %52,14 | **%91,80** |

Bu sonuçlar Kaggle testinin AP yöntemiyle doğrudan sayısal olarak eşdeğer değildir; **aynı DENTEX değerlendirme protokolündeki** gelişimi gösterir. `reports/100epoch_experiment/16_dentex_test.json` içinde uzun eğitim denemesinin DENTEX sonuçları da kayıtlıdır; raporda karşılaştırma yapılırsa eşdeğer protokol ve ölçütler ayrıca doğrulanmalıdır.

## 5. Akademik yorumda mutlaka belirtilmesi gerekenler

- **Veri genişletme + eğitim süresi bir arada değişti:** İlk model ile birleşik veri üzerinde eğitilen modellerin farkı yalnızca epoch'a bağlanamaz. Başlangıç eğitimindeki donanım ve batch ayarları da farklıydı; kontrollü bir ablasyon deneyi yapılmadı.
- **Küçük Cavity test örneklemi:** Sabit Kaggle testindeki 473 tekil referans kutusunun **yalnızca 22'si Cavity** sınıfındadır. Bir eşleşme bile Recall'u yaklaşık 4,55 yüzde puan değiştirebilir. Kaynak testteki birebir tekrar eden anotasyonlar değerlendirme kopyasında ayıklanmıştır.
- **Etiket uyumsuzluğu:** Kaggle ve DENTEX çürük anotasyonlarının anatomik/geometrik kapsamı farklı olabilir. DENTEX'in bazı sınıfları eksik etiketlidir ve implant/dolgu için otomatik etiket adayları kullanılmıştır.
- **Yanlış pozitifler:** DENTEX 30 epoch Cavity sabit eşik (`conf=0,25`) incelemesinde yüksek Recall'a karşılık fazla yanlış pozitif vardır; bu sonuç klinik başarı olarak sunulmamalıdır.
- **Eşik seçimi:** `reports/cavity_threshold_v5_5/` ve `reports/cavity_valid_thresholds_v5_2/` içinde yer alan validation eşik incelemeleri açıklanabilir; test kümesi üzerinde eşik seçilmiş gibi yazılmamalıdır.
- **Önceki raporun kapsamı:** PDF ilk, 10 ve 30 epoch gelişimini anlatır. Uzun eğitim denemesi sonradan yapılmıştır; PDF'nin sayıları geriye dönük değiştirilmemelidir.
- **Klinik sınır:** Bu sistem klinik teşhis aracı değil, eğitim/araştırma amaçlı bir karar destek prototipidir. Veri seti lisansları yayımlama/paylaşım öncesinde resmî kaynaktan doğrulanmalıdır.

## 6. Son rapor için önerilen kısa anlatım

> Çalışmada dört sınıflı YOLOv8 modeli başlangıçta Kaggle Dental Radiography, daha sonra Kaggle + DENTEX birleşik verileriyle değerlendirilmiştir. Sabit 73 görüntülük Kaggle testinde genel mAP50 ilk modelde %72,39, 10 epoch modelinde %75,38 ve 30 epoch modelinde %82,52 olarak ölçülmüştür. Özellikle çürük AP50 değeri %28,87'den %57,24'e yükselmiştir. Sonraki uzun eğitim denemesi 100 epoch üst sınırıyla başlatılmış, 70. epoch'ta erken durdurulmuş ve 50. epoch'taki en iyi ağırlıklar kullanılmıştır. Bu modelde genel mAP50 %78,69'a, çürük AP50 %43,20'ye gerilemiştir. Böylece bu test protokolünde 30 epoch modelinin daha başarılı olduğu görülmüş; daha uzun eğitim süresinin tek başına performans iyileşmesini garanti etmediği anlaşılmıştır. Sonuçlar sınırlı çürük örneklemi ve iki veri setinin etiketleme farklılıkları gözetilerek yorumlanmalıdır.

## 7. Çalışmayı devam ettirecek kişiye teknik not

- Python bağımlılıkları `requirements.txt` dosyasındadır: `pip install -r requirements.txt`. Uyumlu CUDA/PyTorch kurulumu ayrıca gerekebilir.
- Paketteki tek doğrudan kullanılabilir, çalışması seçilen ağırlık: **`models/cavity_30epoch/weights/best.pt`**. Örnek Python kullanımı:

  ```python
  from ultralytics import YOLO
  model = YOLO('models/cavity_30epoch/weights/best.pt')
  # Tahmin için anonim / kullanımı izinli görüntü yolu:
  # result = model.predict('ornek_rontgen.jpg', imgsz=512)
  ```

- Orijinal `args.yaml` ve `run_info.json` içinde **başka bilgisayara ait mutlak Windows yolları** var. Bunlar paket içindeki gerçek göreli yollar değildir; kopyalama sonrası yeniden düzenlenmelidir.
- Yeni eğitim gerekmiyorsa en güvenli yaklaşım mevcut `reports/` JSON/CSV dosyaları ve PNG grafikleriyle raporu hazırlamaktır.
- Orijinal eğitim ve testleri bütünüyle yeniden üretmek için ZIP'te bulunmayan **veri setleri, önceki ağırlıklar ve ortam/yol ayarları** ayrıca sağlanmalıdır.

---

**Dosya bütünlüğü notu:** Bu README, teslim edilen ZIP'in gerçek içeriği ve eşlik eden `BitirmeProjesiRaporFinal.pdf` esas alınarak hazırlanmıştır. Raporlardaki "100epoch" klasör adı deneyin başlangıç hedefini belirtir; **en iyi modelin 50. epoch'tan seçildiği ve eğitimin 70. epoch'ta durduğu gerçeği değiştirilmemelidir.**
