# 1.

"""
Breast Cancer Classification

Amaç:
    veri inceleme, veri ön işleme, öznitelik mühendisliği, 
    model eğitimi, model karşılaştırma, çapraz doğrulama, 
    hiperparametre ayarlama ve sonuç yorumlama adımlarını 
    temiz ve anlaşılır bir Python projesi olarak tamamlamaktır.

Kullanılan kütüphaneler:
    - pandas: veri okuma ve işleme
    - scikit-learn: ön işleme, veri bölme, modeller (Logistic Regression,
      KNN) ve değerlendirme metrikleri

Çalıştırma adımları:
    1. pip install -r requirements.txt
    2. breast_cancer.csv dosyasını bu dosyayla aynı klasöre koyun.
    3. python breast_cancer_classification.py

"""

# Kütüphaneleri içeri aktar
import pandas as pd
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)


# Breast Cancer Wisconsin (Diagnostic) veri seti, meme tümöründen alınan
# ince iğne biyopsi (FNA) görüntüsünden hesaplanan hücre çekirdeği
# özelliklerini (yarıçap, doku, çevre, alan vb.) içerir.


# Çözülen problem: Sınıflandırma. Model, bu özelliklere bakarak tümörün
# iyi huylu mu (B = Benign) yoksa kötü huylu mu (M = Malignant) olduğunu
# tahmin eder. Yani hedef değişken "diagnosis" sütunudur.

# 2. Veri setini oku
df = pd.read_csv("breast_cancer.csv")


# 3. Veri setini inceleme
print("İlk 5 Satır:\n", df.head())
print("=" * 90)
print("Satır-Sütun:", df.shape)  # (569, 32)
print("=" * 90)
print("Diagnosis Dağılımı (B = iyi huylu, M = kötü huylu):")  # B: 357, M: 212
print(df["diagnosis"].value_counts())
print("Veri Tipleri:", df.dtypes)  # sadece 'diagnosis' -> object
print("Temel İstatistikler: \n", df.describe())


# 4. Hedef değişkeni belirleme
# Hedef değişken (target): "diagnosis" sütunu
#   - B = Benign (iyi huylu)
#   - M = Malignant (kötü huylu)



# Problem tipi: Sınıflandırma
# Çünkü hedef değişken sürekli bir sayı değil, birbirinden farklı
# iki kategorik değerden (B / M) oluşmaktadır. Regresyon olsaydı
# fiyat, sıcaklık vb. gibi sürekli bir değeri tahmin ederdik.

hedef_sütun = "diagnosis"
y = df[hedef_sütun]

print("=" * 90)
print("Hedef değişken:", hedef_sütun)
print("Sınıflar:", y.unique().tolist())
print("Problem tipi: Sınıflandırma (ikili sınıflandırma)")


# 5. Eksik değer kontrolü
print(f"Eksik Veri Sayısı: {df.isnull().sum()}")


# 6. Feature Extraction
df["perimeter_radius_ratio"] = (
    df["perimeter_mean"] / df["radius_mean"]
)

df["area_radius_ratio"] = (
    df["area_mean"] / (df["radius_mean"] ** 2)
)


# 7. Kategorik değişkenleri uygun encoding yöntemiyle sayısal forma dönüştürün. -> sadece 'diagnosis' sütunu
# Hedef değişkeni (diagnosis) Label Encoding ile sayısala çevir.
# LabelEncoder sınıfları alfabetik sıraya koyar: B = 0, M = 1

le = LabelEncoder()
y = le.fit_transform(df[hedef_sütun])

print("Encoding Sonrası Sınıflar:", le.classes_.tolist(), "(B=0, M=1)")
print("Hedef Dağılımı:") 
print(pd.Series(y).value_counts().sort_index())

# Özellik matrisi X: id ve diagnosis(hedef) hariç tüm sütunlar
X = df.drop(columns=["id", hedef_sütun])
print("X Boyutu:", X.shape)



# 8. Aykırı Değerlerin Kontrolü
aykiri_sonuclari = {}

for sütun in X.columns:
    q1 = X[sütun].quantile(0.25)
    q3 = X[sütun].quantile(0.75)
    
    iqr = q3 - q1
    
    alt_sinir = q1 - 1.5 * iqr
    ust_sinir = q3 + 1.5 * iqr
    
    aykiri_sayisi = (
        (X[sütun] < alt_sinir) |
        (X[sütun] > ust_sinir)
    ).sum()
    
    aykiri_sonuclari[sütun] = {
        "Alt Sınır": alt_sinir,
        "Üst Sınır": ust_sinir,
        "Aykırı Sayısı": aykiri_sayisi,
        "Aykırı Oranı (%)": round(aykiri_sayisi / len(X) * 100, 2) 
    }
    
aykiri_df = pd.DataFrame(aykiri_sonuclari).T
aykiri_df = aykiri_df.sort_values("Aykırı Sayısı", ascending=False)

print("Aykırı Değer Özeti (en çok aykırı değer içeren sütunlar üstte):")
print(aykiri_df.head(10))

"""
Yorum: 
    "Aykırı değerler hata değil, dağılımın sağa çarpık olmasından kaynaklanıyor;
    özellikle '_se' ve 'worst' özelliklerinde heterojenlik doğal. Büyük değerler
    çoğunlukla kötü huylu tümörlerde görüldüğü için silme/sınırlandırma uygulanmadı,
    değerler olduğu gibi bırakıldı."
"""


# 9. Veriyi train (%60), validasyon (%20) ve test (%20) kümelerine ayır
X_train_val, X_test, y_train_val, y_test = train_test_split(
    X , y, test_size=0.2, random_state=42, stratify=y
)

X_train, X_val, y_train, y_val = train_test_split(
    X_train_val, y_train_val, test_size=0.25, random_state=42, stratify=y_train_val
)

print("=" * 60)
print(f"X_train: {X_train.shape}")  # (341, 32)
print(f"X_val: {X_val.shape}")  # (114, 32)
print(f"X_test: {X_test.shape}")  # (114, 32)


sayisal_sütunlar = X.columns.tolist()
print(sayisal_sütunlar)  # 32 adet

# 10. Sayısal özelliklerde standardization 
standart_scaler = StandardScaler()

X_train_standard = X_train.copy()
X_val_standard = X_val.copy()
X_test_standard = X_test.copy()

X_train_standard[sayisal_sütunlar] = standart_scaler.fit_transform(
    X_train[sayisal_sütunlar]
)

X_val_standard[sayisal_sütunlar] = standart_scaler.transform(
    X_val[sayisal_sütunlar]
)


X_test_standard[sayisal_sütunlar] = standart_scaler.transform(
    X_test[sayisal_sütunlar]
)


print("=" * 60)
print(f"X_train_standard:\n{X_train_standard.head()}")


# 11. Korelasyon Analizi
# hedef(y_train) ile korelasyon
korelasyonlar = {}

for sütun in X_train_standard.columns:
    iliski = X_train_standard[sütun].corr(
        pd.Series(y_train, index=X_train_standard.index)
    )
    
    korelasyonlar[sütun] = iliski
    print(f"{sütun}: Korelasyon: {iliski:.2f}")
    
secilen_sütunlar = [
    sütun for sütun, deger in korelasyonlar.items()
    if abs(deger) >= 0.30
]

print("Seçilen öznitelik sayısı:", len(secilen_sütunlar))

X_train_standard = X_train_standard[secilen_sütunlar]
X_val_standard = X_val_standard[secilen_sütunlar]
X_test_standard = X_test_standard[secilen_sütunlar]

print("=" * 60)
print(f"X_train_standard:\n{X_train_standard.head()}")



# 12. Modellerin oluşturulması ve eğitilmesi (ölçeklenmiş veri ile)
# a) Logistic Regression 
log_reg = LogisticRegression(C=1.0, max_iter=100)
log_reg.fit(X_train_standard, y_train)


# b) SVM Modeli
svm = SVC(kernel="rbf", C=1.0, gamma="scale", random_state=42)
svm.fit(X_train_standard, y_train)



# c) Random Forest modelinin oluşturulması
random_forest_clf = RandomForestClassifier(n_estimators=200, max_depth=8, random_state=42)
random_forest_clf.fit(X_train_standard, y_train)


# 13. Validation sonuçlarına göre modelleri karşılaştırma
log_reg_val_pred = log_reg.predict(X_val_standard)
svm_val_pred = svm.predict(X_val_standard)
random_forest_val_pred = random_forest_clf.predict(X_val_standard)

models = {
    "Logistic Regression": log_reg_val_pred,
    "SVM": svm_val_pred,
    "Random Forest": random_forest_val_pred
}

results = {}

for model_name, y_pred in models.items():
    accuracy = accuracy_score(y_val, y_pred)
    precision = precision_score(y_val, y_pred)
    recall = recall_score(y_val, y_pred)
    f1 = f1_score(y_val, y_pred)
    
    results[model_name] = {
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1": f1
    }
    
    print("="*60)
    print(model_name)
    print(f"Accuracy:  {accuracy}")
    print(f"Precision: {precision}")
    print(f"Recall:    {recall}")
    print(f"F1-score:  {f1}")
    

best_model_name = max(results, key=lambda model: results[model]["F1"])

print("="*60)
print("F1-Score'a göre en iyi model:", best_model_name)


# 14. Grid Search ile hiperparametre ayarlama
param_grid = {
    "C": [0.1, 1, 10],
    "gamma": ["scale", 0.01, 0.1]
}

grid_search = GridSearchCV(
    estimator=SVC(kernel="rbf", random_state=42),
    param_grid=param_grid,
    cv=5,
    scoring="f1",
    n_jobs=-1
)

grid_search.fit(X_train_standard, y_train)
print("="*60)
print("En İyi Parametreler:", grid_search.best_params_)
print(f"En İyi CV F1-Score:, {grid_search.best_score_:.3f}")

best_model = grid_search.best_estimator_


# 15. En iyi modeli 'test verisi' üzerinde değerlendirme
test_pred = best_model.predict(X_test_standard)

print("="*60)
print("Confusion Matrix:\n", confusion_matrix(y_test, test_pred))
print(f"Accuracy: {accuracy_score(y_test, test_pred):.3f}")
print(f"Precision: {precision_score(y_test, test_pred):.3f}")
print(f"Recall: {recall_score(y_test, test_pred):.3f}")
print(f"F1 Score: {f1_score(y_test, test_pred):.3f}")



# 16. Model sonucu yorum
"""
    Validation sonuçlarına göre SVM, F1-score açısından en iyi model olmuştur (~0.977).
    Logistic Regression (~0.966), Random Forest ise (~0.965) F1 değeri üretmiştir. 
    SVM üzerinde yapılan Grid Search sonucunda C=10 ve gamma="scale" parametreleri seçilmiştir.
    
    Ayarlanmış SVM, test kümesinde (0.965) accuracy, (0.932) precision, (0.976) recall ve 
    (0.953) F1-score elde etmiştir. Model, 42 kötü huylu tümörden 41'ini doğru tespit etmiş; 
    yalnızca 1 kötü huylu tümörü kaçırmış ve 3 iyi huylu tümörü hatalı şekilde kötü huylu olarak sınıflandırmıştır.
    
    Özellik ilişkilerine göre 'concave points', 'perimeter', 'radius' ve 'area' değişkenleri; 
    özellikle bunların 'mean' ve 'worst' değerleri daha belirgin rol oynamıştır. 

    Bununla birlikte test kümesinin yalnızca 114 kayıt içermesi ve verilerin tek bir kaynaktan gelmesi, 
    sonuçların genellenebilirliğini sınırlamaktadır. Ayrıca özellikler arasında yüksek korelasyon bulunması, 
    her bir özelliğin bireysel etkisinin kesin olarak ayrıştırılmasını zorlaştırmaktadır.
"""





