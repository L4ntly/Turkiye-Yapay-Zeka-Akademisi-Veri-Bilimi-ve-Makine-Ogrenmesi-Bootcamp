# Meme Kanseri Sınıflandırması (Breast Cancer Classification)

## Projenin Amacı

Bu proje, ince iğne biyopsi (FNA) görüntülerinden hesaplanan hücre çekirdeği özelliklerine bakarak tümörün iyi huylu mu (**B = Benign**) yoksa kötü huylu mu (**M = Malignant**) olduğunu tahmin etmeyi amaçlayan bir makine öğrenmesi uygulamasıdır. Hedef değişken `diagnosis` sütunudur ve problem **ikili sınıflandırma** problemidir.

Proje kapsamında aşağıdaki adımlar uygulanmaktadır:

1. **Veri İnceleme:** `breast_cancer.csv` veri setinin boyutunun, sınıf dağılımının, veri tiplerinin ve temel istatistiklerinin incelenmesi.
2. **Eksik Değer Kontrolü:** Veri setinde eksik değer bulunmadığının doğrulanması.
3. **Öznitelik Üretme (Feature Extraction):** `perimeter_radius_ratio` ve `area_radius_ratio` olmak üzere iki yeni oran özniteliği oluşturulması.
4. **Kodlama (Encoding):** `diagnosis` hedef değişkeninin Label Encoding ile sayısal forma çevrilmesi (`B = 0`, `M = 1`); `id` sütununun özelliklerden çıkarılması.
5. **Aykırı Değer Kontrolü:** IQR yöntemiyle aykırı değerlerin incelenmesi; değerlerin çoğunlukla kötü huylu tümörlerde ve doğal dağılım heterojenliğinden kaynaklandığı görüldüğü için silme veya sınırlandırma uygulanmaması.
6. **Veri Bölme & Ölçeklendirme:** Verinin %60 eğitim (train), %20 doğrulama (validation) ve %20 test kümelerine ayrılması; sayısal değişkenlere yalnızca eğitim kümesi üzerinden `StandardScaler` uygulanması.
7. **Öznitelik Seçimi:** Hedef ile korelasyonu `|r| >= 0.30` olan özniteliklerin seçilmesi (32 öznitelikten 26'sı korundu).
8. **Modelleme & Değerlendirme:** Logistic Regression, SVM ve Random Forest modellerinin eğitilmesi, validation F1-score'una göre en iyi modelin seçilmesi, SVM için Grid Search ile hiperparametre ayarlama yapılması ve test seti üzerinde değerlendirme yapılması.

## Proje Dosyaları

- `breast_cancer_classification.py`: Veri inceleme, ön işleme, öznitelik üretme, model eğitimi, karşılaştırma ve değerlendirme betiği.
- `breast_cancer.csv`: Ham veri seti (569 satır, 32 sütun; `id`, 30 hücre çekirdeği özelliği ve `diagnosis` hedefi). Veri seti Kaggle'dan alınmıştır: [Breast Cancer Dataset](https://www.kaggle.com/datasets/yasserh/breast-cancer-dataset)
- `requirements.txt`: Gerekli Python kütüphaneleri (`pandas`, `scikit-learn`).

## Nasıl Çalıştırılır?

1. (İsteğe bağlı) Sanal ortam oluşturun ve aktif edin:
   ```bash
   python -m venv .venv
   # Windows (PowerShell):
   .\.venv\Scripts\Activate.ps1
   # Linux / macOS:
   source .venv/bin/activate
   ```
2. Gerekli kütüphaneleri yükleyin:
   ```bash
   pip install -r requirements.txt
   ```
3. `breast_cancer.csv` dosyasının `breast_cancer_classification.py` ile aynı klasörde olduğundan emin olun ve betiği çalıştırın:
   ```bash
   python breast_cancer_classification.py
   ```

## Sonuçlar ve Kısa Yorum

Validation (doğrulama) seti üzerinde modellerin F1-score'ları (seçim ölçütü):

- **SVM (RBF kernel):** `0.977` *(Seçilen Model)*
- **Logistic Regression:** `0.966`
- **Random Forest:** `0.965`

Seçilen SVM üzerinde yapılan Grid Search sonucunda en iyi parametreler `C=10` ve `gamma="scale"` olarak bulunmuştur (CV F1-score: `0.968`).

Ayarlanmış **SVM** modelinin test seti performansı:

- **Accuracy:** `0.965`
- **Precision:** `0.932`
- **Recall:** `0.976`
- **F1-score:** `0.953`
- **Confusion Matrix:** `[[69, 3], [1, 41]]`

**Kısa Sonuç Yorumu:**
Validation sonuçlarına göre en yüksek F1-score'u (`0.977`) **SVM** modeli elde etmiştir. Sınıflar dengesiz olduğu (357 iyi huylu / 212 kötü huylu) ve kötü huylu bir tümörün gözden kaçırılması kritik olduğu için model seçimi accuracy yerine F1-score'a göre yapılmıştır. Ayarlanmış SVM, test setindeki 42 kötü huylu tümörden 41'ini doğru tespit etmiş; yalnızca 1 kötü huylu tümörü kaçırmış ve 3 iyi huylu tümörü hatalı şekilde kötü huylu olarak sınıflandırmıştır. Korelasyon sonuçlarına göre `concave points`, `perimeter`, `radius` ve `area` değişkenlerinin özellikle `mean` ve `worst` değerleri belirgin rol oynamıştır. Bununla birlikte test kümesinin yalnızca 114 kayıttan oluşması, verilerin tek bir kaynaktan gelmesi ve özellikler arasındaki yüksek korelasyon, sonuçların genellenebilirliğini ve tekil özellik etkilerinin kesin ayrıştırılmasını sınırlamaktadır.
