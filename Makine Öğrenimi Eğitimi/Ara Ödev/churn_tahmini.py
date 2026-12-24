
# 1. Docstring
"""
Müşteri Ayrılma (Churn) Tahmini - Makine Öğrenmesi Ara Ödevi

Amaç:
    Müşteri verilerini kullanarak müşterinin ayrılıp ayrılmayacağını
    (0 = kalır, 1 = ayrılır) tahmin etmek. Veri inceleme, ön işleme,
    öznitelik üretme, train-validation-test bölme, model eğitimi ve
    değerlendirme adımlarını uygulamak.

Kullanılan kütüphaneler:
    - pandas: veri okuma ve işleme
    - scikit-learn: ön işleme, veri bölme, modeller (Logistic Regression,
      KNN) ve değerlendirme metrikleri

Çalıştırma adımları:
    1. pip install -r requirements.txt
    2. musteri_churn.csv dosyasını bu dosyayla aynı klasöre koyun.
    3. python churn_tahmini.py
"""

import pandas as pd
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)


# 2. Veri setini oku
df = pd.read_csv("musteri_churn.csv")

# 3. Veri inceleme
print("İlk 5 Satır:\n ", df.head())
print("="*90)
print("Satır-Sütun:", df.shape)
print("="*90)
print("Churn Dağılımı:")
print(df["churn"].value_counts())



# 4. Eksik değer kontrolü
print("=" * 60)
print("Doldurma Öncesi Eksik Değerler:\n", df.isnull().sum())



# Hedef değişkeni (churn) sayisal sütunlar listesinden çıkart
sayisal_sütunlar = df.select_dtypes(include=["int64","float64"]).columns.tolist()
sayisal_sütunlar.remove("churn")
"""['yas', 'gelir', 'abonelik_suresi', 'destek_talebi_sayisi']"""

# kategorik sütunlar
kategorik_sütunlar = df.select_dtypes(include=["object","category"]).columns.tolist()
"""['sehir', 'uyelik_tipi']"""


# Kopya oluştur
df_temiz = df.copy()


# Eksik sayisal değerleri medyan ile doldur
for sütun in sayisal_sütunlar:
    medyan_degeri = df_temiz[sütun].median()
    df_temiz[sütun] = df_temiz[sütun].fillna(medyan_degeri)


# Eksik kategorik değerleri mod ile doldur
for sütun in kategorik_sütunlar:
    mod_degeri = df_temiz[sütun].mode()[0]
    df_temiz[sütun] = df_temiz[sütun].fillna(mod_degeri)


print("Doldurma Sonrası Eksik Değerler:") 
print(df_temiz.isnull().sum())


# 5. Feature Extraction
df_temiz["destek_talebi_var_mi?"] = (
    df_temiz["destek_talebi_sayisi"] > 0
).astype(int)


# 6. Hedef değişken (y) ve özelliklerin (X) ayrılması + Encoding
X = df_temiz.drop(columns=["churn"])
y = df_temiz["churn"]



# 'uyelik_tipi' için Label Encoding (alfabetik: Premium=0, Standart=1, Temel=2)
le = LabelEncoder()  



X["uyelik_tipi"] = le.fit_transform(
    X["uyelik_tipi"]
)
print("=" * 60)
print("Üyelik Tipi Sınıfları:", le.classes_)



# 'sehir' için One-Hot Encoding 
X = pd.get_dummies( 
    X,
    columns=["sehir"],
    drop_first=True,
    dtype=int
)


# 7. Veriyi train (%60), validasyon (%20) ve test (%20) kümelerine ayır
X_train_val, X_test, y_train_val, y_test = train_test_split(
    X , y, test_size=0.2, random_state=42, stratify=y
)

X_train, X_val, y_train, y_val = train_test_split(
    X_train_val, y_train_val, test_size=0.25, random_state=42, stratify=y_train_val
)

print("=" * 60)
print(f"X_train: {X_train.shape}")
print(f"X_val: {X_val.shape}")
print(f"X_test: {X_test.shape}")


# 8. sayısal özelliklerde standardization 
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


# 9. Modellerin oluşturulması ve eğitilmesi
# a) Logistic Regression (ölçeklenmiş veri ile)
log_reg = LogisticRegression(penalty="l2", C=1, max_iter=100)
log_reg.fit(X_train_standard, y_train)


# b) KNN
knn = KNeighborsClassifier(n_neighbors=11)
knn.fit(X_train_standard, y_train)


# c) Decision Tree
tree_clf = DecisionTreeClassifier(criterion="gini", max_depth=3, random_state=42)
tree_clf.fit(X_train_standard, y_train)



# 10. Validation tahminleri ve karşılaştırma
log_reg_val_pred = log_reg.predict(X_val_standard)
knn_val_pred = knn.predict(X_val_standard)
tree_val_pred = tree_clf.predict(X_val)


log_reg_acc = accuracy_score(y_val, log_reg_val_pred)
knn_acc = accuracy_score(y_val, knn_val_pred)
tree_acc = accuracy_score(y_val, tree_val_pred)

print(f"Logistic Regression accuracy: {log_reg_acc:.3f}")
print(f"KNN accuracy: {knn_acc:.3f}")
print(f"Tree accuracy: {tree_acc:.3f}")


if log_reg_acc >= knn_acc and log_reg_acc >= tree_acc:
    print("Seçilen model: Logistic Regression")
    y_test_pred = log_reg.predict(X_test_standard)
elif knn_acc >= tree_acc:
    print("Seçilen Model: KNN")
    y_test_pred = knn.predict(X_test_standard)
else:
    print("Seçilen model: Decision Tree")
    y_test_pred = tree_clf.predict(X_test)
    
    
    
# 11. Test Seti Sonuçları
conf_matrix = confusion_matrix(y_test, y_test_pred)
print(f"Confusion Matrix: \n{conf_matrix}")
print(f"Accuracy: {accuracy_score(y_test, y_test_pred):.3f}")
print(f"Precision: {precision_score(y_test, y_test_pred)}")
print(f"Recall: {recall_score(y_test, y_test_pred):.3f}")
print(f"F1-score: {f1_score(y_test, y_test_pred):.3f}")




# 12. Kısa Model Değerlendirme Yorumu
print("\nDEĞERLENDİRME YORUMU:")
if log_reg_acc >= knn_acc and log_reg_acc >= tree_acc:
    print(
        f"""
        Validation sonuçlarına göre Logistic Regression ({log_reg_acc:.3f}) 
        en iyi performansı gösterdi. Veri setinin boyutu (750 satır) ve özellik 
        sayısı (8 sütun) görece düşük olduğundan, ölçeklenmiş verilerle 
        doğrusal karar sınırı kuran bu model daha dengeli ve genellenebilir 
        bir sonuç vermiş olabilir.
        """
    )
elif knn_acc >= tree_acc:
    print(
        f"""
        Validation sonuçlarına göre KNN ({knn_acc:.3f}) en iyi performansı gösterdi.
        Sayısal değişkenlere standartlaştırma uygulanması mesafe temelli çalışan KNN'in
        benzer müşteri profillerini daha sağlıklı gruplamasını sağlamış olabilir.
        """
    )
    
else:
    print(
        f"""
        Validation sonuçlarına göre Decision Tree ({tree_acc:.3f}) en iyi performansı gösterdi.
        Müşteri ayrılma davranışı doğrusal olmayan kural ve eşik değerlerine (ör. destek talebi,
        abonelik süresi gibi) bağlı olduğunda ağaç tabanlı model bu ilişkileri daha iyi yakalamış olabilir.        
        """
    )
    
    

df_temiz.to_csv("musteri_churn_processed.csv", index=False)
print("Güncellenmiş Veri Seti Kaydedildi!")




