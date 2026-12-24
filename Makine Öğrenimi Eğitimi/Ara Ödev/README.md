# Müşteri Ayrılma (Churn) Tahmini

## Projenin Amacı

Bu proje, bir şirketin müşteri verilerini kullanarak müşterilerin hizmeti bırakıp bırakmayacağını (**churn**: `0 = kalır`, `1 = ayrılır`) tahmin etmeyi amaçlayan bir makine öğrenmesi uygulamasıdır.

Proje kapsamında aşağıdaki adımlar uygulanmaktadır:

1. **Veri İnceleme:** `musteri_churn.csv` veri setinin boyutunun, sınıf dağılımının ve eksik değerlerin incelenmesi.
2. **Veri Ön İşleme:** Eksik sayısal değerlerin medyan, eksik kategorik değerlerin mod ile doldurulması.
3. **Öznitelik Üretme (Feature Extraction):** `destek_talebi_sayisi` üzerinden `destek_talebi_var_mi?` ikili (binary) özniteliğinin oluşturulması.
4. **Kodlama (Encoding):** `uyelik_tipi` için Label Encoding, `sehir` için One-Hot Encoding uygulanması.
5. **Veri Bölme & Ölçeklendirme:** Verinin %60 eğitim (train), %20 doğrulama (validation) ve %20 test kümelerine ayrılması; sayısal değişkenlere `StandardScaler` uygulanması.
6. **Modelleme & Değerlendirme:** Logistic Regression, K-Nearest Neighbors (KNN) ve Decision Tree modellerinin eğitilmesi, validation doğruluğuna göre en iyi modelin seçilmesi ve test seti üzerinde değerlendirilmesi.

## Proje Dosyaları

- `churn_tahmini.py`: Veri ön işleme, model eğitimi ve değerlendirme betiği.
- `musteri_churn.csv`: Ham müşteri veri seti (750 satır, 7 sütun).
- `musteri_churn_processed.csv`: Eksik değerleri doldurulmuş ve yeni öznitelik eklenmiş işlenmiş veri seti.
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
3. `musteri_churn.csv` dosyasının `churn_tahmini.py` ile aynı klasörde olduğundan emin olun ve betiği çalıştırın:
   ```bash
   python churn_tahmini.py
   ```

## Sonuçlar ve Kısa Yorum

Validation (doğrulama) seti üzerinde modellerin doğruluk (Accuracy) skorları:

- **KNN (`n_neighbors=11`):** `0.727` *(Seçilen Model)*
- **Logistic Regression:** `0.713`
- **Decision Tree (`max_depth=3`):** `0.607`

Seçilen **KNN** modelinin test seti performansı:

- **Accuracy:** `0.707`
- **Precision:** `0.625`
- **Recall:** `0.667`
- **F1-score:** `0.645`
- **Confusion Matrix:** `[[66, 24], [20, 40]]`

**Kısa Sonuç Yorumu:**
Validation sonuçlarına göre en yüksek doğruluğu (`0.727`) **KNN** modeli elde etmiştir. Sayısal değişkenlere standartlaştırma (`StandardScaler`) uygulanması, mesafe temelli çalışan KNN algoritmasının benzer müşteri profillerini daha sağlıklı gruplamasına katkı sağlamıştır. Test setinde elde edilen `%70.7` doğruluk ve `0.645` F1-skoru, modelin ayrılacak müşterileri yakalamada (`Recall: 0.667`) dengeli bir başlangıç performansı sunduğunu göstermektedir.
